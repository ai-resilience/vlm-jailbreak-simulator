"""Inference-only Qwen3-VL geometry reuse, preserving the installed HF arithmetic.

The processor already supplies CPU token/grid metadata. Calculate the original
3D RoPE indices there, then transfer the complete result once. For SDPA/eager
vision attention, keep grid/cu_seqlens metadata on CPU to avoid scalar CUDA
reads in every image/layer. Cache only image-independent position embeddings.
"""
from collections import OrderedDict
from contextlib import contextmanager
import copy
import hashlib
from pathlib import Path
import time
from types import MethodType

IMPLEMENTATION_SHA256 = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
_MISSING = object()


class Qwen3Geometry:
    def __init__(self, model, cache_bytes=64 * 1024 * 1024):
        import transformers
        self.model, self.core, self.visual = model, model.model, model.model.visual
        self.supported = (transformers.__version__ == '4.57.1'
                          and getattr(model.config, 'model_type', '') == 'qwen3_vl')
        self.original_rope = self.core.get_rope_index
        self.original_image_features = self.core.get_image_features
        self.original_rotary = self.visual.rot_pos_emb
        self.original_interpolate = self.visual.fast_pos_embed_interpolate
        self.original_patch = self.visual.patch_embed.forward
        self.patch_verified, self.patch_enabled = False, True
        self.patch_verification = None
        self.cache, self.cache_bytes, self.cache_limit = OrderedDict(), 0, cache_bytes
        self.grid_map, self.report = {}, {}
        self.events = []
        self.source_sha256 = hashlib.sha256(Path(__import__(
            type(self.core).__module__, fromlist=['__file__']).__file__).read_bytes()).hexdigest()

    def _event_start(self, device):
        import torch
        if device.type != 'cuda':
            return None
        start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        start.record()
        return start, end

    def _event_end(self, name, events):
        if events is not None:
            events[1].record()
            self.events.append((name, *events))

    def finish_profile(self):
        # batch_decode has already transferred output IDs to CPU; avoid a new synchronize.
        for name, start, end in self.events:
            if end.query():
                self.report[name] = self.report.get(name, 0.0) + start.elapsed_time(end) / 1000
        self.events = []

    def _patch_embed(self, hidden_states):
        """A non-overlapping full-patch Conv3d is the same affine map as GEMM."""
        import torch
        from torch.nn import functional as F
        layer = self.visual.patch_embed
        projection = layer.proj
        shape = (layer.temporal_patch_size, layer.patch_size, layer.patch_size)
        compatible = (projection.kernel_size == shape and projection.stride == shape
                      and projection.padding == (0, 0, 0) and projection.dilation == (1, 1, 1)
                      and projection.groups == 1 and projection.padding_mode == 'zeros')
        if (not self.patch_enabled or not compatible or layer.training or torch.is_grad_enabled()):
            self.report['patch_projection_fallbacks'] += 1
            return self.original_patch(hidden_states)
        started = time.perf_counter()
        patches = hidden_states.view(-1, layer.in_channels, *shape).to(projection.weight.dtype)
        flattened = patches.flatten(1)
        weight = projection.weight.flatten(1)
        events = self._event_start(flattened.device)
        output = F.linear(flattened, weight, projection.bias)
        self._event_end('patch_projection_gpu_seconds', events)
        if not self.patch_verified:
            # One-time check on patches spread throughout the first actual batch.
            size = min(32, len(patches))
            indices = torch.linspace(0, len(patches) - 1, size, device=patches.device).long()
            verification_started = time.perf_counter()
            # Keep cuDNN Conv3D out of the fast path, including this one-time check.
            # This is the original full-patch Conv3D operation with the actual weights on CPU.
            reference = F.conv3d(
                patches.index_select(0, indices).cpu(), projection.weight.detach().cpu(),
                projection.bias.detach().cpu() if projection.bias is not None else None,
                stride=projection.stride, padding=projection.padding,
                dilation=projection.dilation, groups=projection.groups).reshape(size, layer.embed_dim)
            actual = output.index_select(0, indices).cpu()
            if actual.dtype == torch.bfloat16:
                rtol, atol = 1e-2, 2e-3
            elif actual.dtype == torch.float16:
                rtol, atol = 2e-3, 2e-4
            else:
                rtol, atol = 1e-4, 1e-5
            matches = torch.allclose(actual, reference, rtol=rtol, atol=atol)
            self.patch_verification = {'samples': size, 'dtype': str(actual.dtype),
                                       'reference': 'same_weights_original_conv3d_on_cpu',
                                       'rtol': rtol, 'atol': atol, 'passed': matches,
                                       'max_abs_error': float((actual.float() - reference.float()).abs().max()),
                                       'seconds': time.perf_counter() - verification_started}
            self.patch_verified, self.patch_enabled = True, matches
            if not matches:
                self.report['patch_projection_fallbacks'] += 1
                return self.original_patch(hidden_states)
        self.report['patch_projection_calls'] += 1
        self.report['patch_projection_host_seconds'] += time.perf_counter() - started
        return output

    def prepare(self, inputs):
        """Run the actual installed HF function on CPU, including all pad/video rules."""
        if not self.supported or self.model.training:
            return None
        required = ('input_ids',)
        if any(name not in inputs for name in required):
            return None
        keys = ('input_ids', 'attention_mask', 'image_grid_thw', 'video_grid_thw')
        cpu = {key: value for key in keys if (value := inputs.get(key)) is not None}
        if any(value.device.type != 'cpu' for value in cpu.values()):
            return None
        started = time.perf_counter()
        positions, deltas = self.original_rope(
            cpu['input_ids'], cpu.get('image_grid_thw'), cpu.get('video_grid_thw'), cpu.get('attention_mask'))
        return {'cpu': cpu, 'positions': positions, 'deltas': deltas,
                'rope_cpu_seconds': time.perf_counter() - started}

    def _cpu_grid(self, grid):
        if grid.device.type == 'cpu':
            return grid
        return self.grid_map.get((grid.device, grid.data_ptr(), tuple(grid.shape)))

    def _position(self, name, grid, original):
        import torch
        cpu = self._cpu_grid(grid)
        if cpu is None or self.visual.training or torch.is_grad_enabled():
            self.report['position_fallbacks'] += 1
            return original(grid)
        started = time.perf_counter()
        events = self._event_start(self.visual.pos_embed.weight.device)
        rows = cpu.tolist()
        pieces = []
        # Weight version/device/dtype are part of the key; pixels never enter the cache.
        parameter = (self.visual.pos_embed.weight if name == 'interpolate'
                     else self.visual.rotary_pos_emb.inv_freq)
        try:
            version = parameter._version
        except RuntimeError:
            self.report['position_fallbacks'] += 1
            return original(cpu)
        for row in rows:
            key = (name, tuple(row), parameter.device, parameter.dtype, parameter.data_ptr(), version)
            value = self.cache.get(key)
            if value is None:
                self.report['geometry_cache_misses'] += 1
                value = original(cpu.new_tensor([row]))
                size = value.numel() * value.element_size()
                if size <= self.cache_limit:
                    while self.cache and self.cache_bytes + size > self.cache_limit:
                        _, removed = self.cache.popitem(last=False)
                        self.cache_bytes -= removed.numel() * removed.element_size()
                    self.cache[key] = value
                    self.cache_bytes += size
            else:
                self.report['geometry_cache_hits'] += 1
                self.cache.move_to_end(key)
            pieces.append(value)
        result = pieces[0] if len(pieces) == 1 else torch.cat(pieces, dim=0)
        self.report['vision_position_host_seconds'] += time.perf_counter() - started
        self._event_end('vision_position_gpu_seconds', events)
        return result

    @contextmanager
    def generation(self, prepared, inputs):
        import torch
        self.report = {'enabled': prepared is not None,
                       'implementation_sha256': IMPLEMENTATION_SHA256,
                       'hf_implementation_sha256': self.source_sha256,
                       'rope_prefill_hits': 0, 'rope_fallbacks': 0,
                       'geometry_cache_hits': 0, 'geometry_cache_misses': 0,
                       'position_fallbacks': 0, 'vision_position_host_seconds': 0.0,
                       'cpu_vision_grids': 0, 'vision_host_seconds': 0.0,
                       'patch_projection_calls': 0, 'patch_projection_fallbacks': 0,
                       'patch_projection_host_seconds': 0.0}
        self.events = []
        if prepared is None:
            yield self.report
            return
        self.report['rope_cpu_seconds'] = prepared['rope_cpu_seconds']
        self.grid_map = {}
        for name in ('image_grid_thw', 'video_grid_thw'):
            if name in prepared['cpu'] and inputs.get(name) is not None:
                grid = inputs[name]
                self.grid_map[(grid.device, grid.data_ptr(), tuple(grid.shape))] = prepared['cpu'][name]
        positions = prepared['positions'].to(inputs['input_ids'].device)
        deltas = prepared['deltas'].to(inputs['input_ids'].device)
        consumed = False
        overrides = []

        def override(module, name, function):
            overrides.append((module, name, module.__dict__.get(name, _MISSING)))
            setattr(module, name, MethodType(function, module))

        def rope(core, input_ids=None, image_grid_thw=None, video_grid_thw=None, attention_mask=None):
            nonlocal consumed
            if not consumed and input_ids is not None and input_ids.shape == prepared['cpu']['input_ids'].shape:
                consumed = True
                self.report['rope_prefill_hits'] += 1
                return positions, deltas
            self.report['rope_fallbacks'] += 1
            return self.original_rope(input_ids, image_grid_thw, video_grid_thw, attention_mask)

        def image_features(core, pixel_values, image_grid_thw=None):
            grid = self._cpu_grid(image_grid_thw) if image_grid_thw is not None else None
            # FA2 requires device-resident cu_seqlens; retain its original execution path.
            if grid is not None and self.visual.config._attn_implementation in ('sdpa', 'eager'):
                image_grid_thw = grid
                self.report['cpu_vision_grids'] += 1
            started = time.perf_counter()
            events = self._event_start(pixel_values.device)
            value = self.original_image_features(pixel_values, image_grid_thw)
            self._event_end('vision_gpu_seconds', events)
            self.report['vision_host_seconds'] += time.perf_counter() - started
            return value

        override(self.core, 'get_rope_index', rope)
        override(self.core, 'get_image_features', image_features)
        override(self.visual, 'rot_pos_emb', lambda visual, grid: self._position('rotary', grid, self.original_rotary))
        override(self.visual, 'fast_pos_embed_interpolate',
                 lambda visual, grid: self._position('interpolate', grid, self.original_interpolate))
        override(self.visual.patch_embed, 'forward', lambda layer, hidden_states: self._patch_embed(hidden_states))
        try:
            yield self.report
        finally:
            for module, name, previous in reversed(overrides):
                if previous is _MISSING:
                    delattr(module, name)
                else:
                    setattr(module, name, previous)
            self.report['geometry_cache_bytes'] = self.cache_bytes
            self.report['patch_projection'] = 'full_patch_conv3d_as_linear' if self.patch_enabled else 'original_conv3d'
            self.report['patch_projection_verification'] = copy.deepcopy(self.patch_verification)
            self.grid_map = {}


def is_qwen3(target):
    import transformers
    return (transformers.__version__ == '4.57.1'
            and getattr(getattr(target.model, 'config', None), 'model_type', '') == 'qwen3_vl')


def optimizer(target):
    if not hasattr(target, '_s_attack_qwen3_geometry'):
        target._s_attack_qwen3_geometry = Qwen3Geometry(target.model)
    return target._s_attack_qwen3_geometry
