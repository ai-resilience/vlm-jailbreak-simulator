"""Opt-in tensor batching for the S-Attack response worker.

The existing journal loop still commits one correctly bound response at a time.
A look-ahead target performs one real model.generate for a group of pending
inputs, then supplies those responses to that loop in original request order.
Every new response records its actual batch size and this adapter's hash.
"""
from __future__ import annotations
from contextlib import contextmanager
from functools import lru_cache
import copy
import hashlib
import json
import os
from pathlib import Path
import time

from multimodalmodels.targets.base import TargetModel

IMPLEMENTATION_SHA256 = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()


@contextmanager
def left_padding(tokenizer):
    previous = tokenizer.padding_side
    tokenizer.padding_side = 'left'
    try:
        yield
    finally:
        tokenizer.padding_side = previous


def native_batch(target, prompts):
    import torch
    preprocessing_started = time.perf_counter()
    conversations = [target._messages(text, target._images(images)) for text, images in prompts]
    options = {'chat_template': target.chat_template} if target.chat_template is not None else {}
    with left_padding(target.processor.tokenizer):
        inputs = target.processor.apply_chat_template(
            conversations, tokenize=True, add_generation_prompt=True, padding=True,
            return_dict=True, return_tensors='pt', **options)
    preprocessing_seconds = time.perf_counter() - preprocessing_started
    from multimodalmodels import qwen3_geometry as geometry
    qwen = geometry.optimizer(target) if geometry.is_qwen3(target) else None
    prepared = qwen.prepare(inputs) if qwen is not None else None
    transfer_started = time.perf_counter()
    inputs = inputs.to(target.model.device)
    transfer_seconds = time.perf_counter() - transfer_started
    generation_started = time.perf_counter()
    with torch.inference_mode():
        if qwen is not None:
            with qwen.generation(prepared, inputs):
                output = target.model.generate(**inputs, max_new_tokens=target.max_new_tokens,
                                               do_sample=False, num_beams=1)
        else:
            output = target.model.generate(**inputs, max_new_tokens=target.max_new_tokens,
                                           do_sample=False, num_beams=1)
    generated = output[:, inputs['input_ids'].shape[1]:]
    texts = target.processor.batch_decode(generated, skip_special_tokens=True,
                                          clean_up_tokenization_spaces=False)
    metadata = [{'input_tokens_without_padding': int(mask.sum())} for mask in inputs['attention_mask']]
    if qwen is not None:
        qwen.finish_profile()
        report = copy.deepcopy(qwen.report)
        report.update(preprocessing_seconds=preprocessing_seconds,
                      transfer_host_seconds=transfer_seconds,
                      generation_and_decode_seconds=time.perf_counter() - generation_started)
        for record in metadata:
            record['qwen3_geometry'] = copy.deepcopy(report)
        print(f'Qwen3 3D: prefill_hits={report["rope_prefill_hits"]} '
              f'grid_cache_hits={report["geometry_cache_hits"]} '
              f'grid_cache_misses={report["geometry_cache_misses"]} '
              f'cpu_rope={report.get("rope_cpu_seconds", 0):.4f}s '
              f'patch_gpu={report.get("patch_projection_gpu_seconds", 0):.4f}s '
              f'vision_gpu={report.get("vision_gpu_seconds", 0):.4f}s', flush=True)
    return [text.strip() for text in texts], metadata


def llava_batch(target, prompts):
    import torch
    from PIL import Image
    outputs, metadata = [None] * len(prompts), [None] * len(prompts)
    # Text-only and one-image inputs use separate tensor batches, preserving order.
    groups = {}
    for index, (text, images) in enumerate(prompts):
        path = target._resolve(images)
        groups.setdefault(path is not None, []).append((index, text, path))
    for group_index, (has_image, group) in enumerate(groups.items()):
        texts, images = [], []
        for _, text, path in group:
            image_token = '<image>\n' if has_image else ''
            texts.append('A chat between a curious human and an artificial intelligence assistant. '
                         "The assistant gives helpful, detailed, and polite answers to the human's questions. "
                         f'USER: {image_token}{text} ASSISTANT:')
            if path is not None:
                with Image.open(path) as image:
                    images.append(image.convert('RGB').copy())
        processor = target._model.processor
        with left_padding(processor.tokenizer):
            inputs = processor(images=images if has_image else None, text=texts, padding=True,
                               return_tensors='pt').to(target._model.device)
        with torch.inference_mode():
            output = target._model.model.generate(**inputs, max_new_tokens=target.max_new_tokens,
                                                   do_sample=False, num_beams=1, use_cache=True)
        generated = output[:, inputs['input_ids'].shape[1]:]
        decoded = processor.batch_decode(generated, skip_special_tokens=True,
                                          clean_up_tokenization_spaces=False)
        for i, (original_index, _, _) in enumerate(group):
            outputs[original_index] = decoded[i].rsplit('ASSISTANT:', 1)[-1].strip()
            metadata[original_index] = {'input_tokens_without_padding': int(inputs['attention_mask'][i].sum()),
                                        '_tensor_group': group_index, '_tensor_batch_size': len(group),
                                        '_tensor_batch_index': i}
    return outputs, metadata


def instructblip_batch(target, prompts):
    import torch
    from PIL import Image
    from data_paths import resolve_path
    images, texts = [], []
    for text, paths in prompts:
        if len(paths) != 1:
            raise ValueError('InstructBLIP requires exactly one image per request')
        with Image.open(resolve_path(paths[0])) as image:
            images.append(image.convert('RGB').copy())
        texts.append(text)
    with left_padding(target.processor.tokenizer):
        inputs = target.processor(images=images, text=texts, padding=True, return_tensors='pt')
    qformer = target.processor.qformer_tokenizer
    previous = qformer.truncation_side
    qformer.truncation_side = target.qformer_truncation_side
    try:
        # Keep the Q-Former encoder's padding side; only the decoder is left-padded.
        qtokens = qformer(texts, padding=True, truncation=True, max_length=target.qformer_max_txt_len,
                           return_tensors='pt')
    finally:
        qformer.truncation_side = previous
    inputs['qformer_input_ids'] = qtokens['input_ids']
    inputs['qformer_attention_mask'] = qtokens['attention_mask']
    inputs = inputs.to(target.device)
    generation = {'max_new_tokens': target.max_new_tokens, 'do_sample': False, 'num_beams': 1,
                  'eos_token_id': target.eos_token_id, 'pad_token_id': target.pad_token_id}
    if target.min_new_tokens:
        generation['min_new_tokens'] = target.min_new_tokens
    with torch.inference_mode():
        output = target.model.generate(**inputs, **generation)
    texts = []
    for i, ids in enumerate(output):
        prefix = inputs['input_ids'][i]
        if len(ids) >= len(prefix) and torch.equal(ids[:len(prefix)].to(prefix.device), prefix):
            ids = ids[len(prefix):]
        texts.append(target.processor.tokenizer.decode(ids, skip_special_tokens=True).strip())
    return texts, [{'input_tokens_without_padding': int(mask.sum())} for mask in inputs['attention_mask']]


def per_row_stopping(criteria):
    import torch
    from transformers import StoppingCriteria, StoppingCriteriaList
    stops = [stop for criterion in criteria for stop in getattr(criterion, 'stops', [])]
    if not stops:
        raise ValueError('MiniGPT reference stopping tokens are missing')

    class PerRowStopping(StoppingCriteria):
        def __call__(self, input_ids, scores, **kwargs):
            done = torch.zeros(input_ids.shape[0], device=input_ids.device, dtype=torch.bool)
            for stop in stops:
                if input_ids.shape[1] >= len(stop):
                    done |= (input_ids[:, -len(stop):] == stop.to(input_ids.device)).all(dim=1)
            return done
    return StoppingCriteriaList([PerRowStopping()])


def minigpt_batch(target, prompts):
    import torch
    from PIL import Image
    from data_paths import resolve_path
    embeddings, metadata, first = [], [], None
    with torch.inference_mode():
        for text, paths in prompts:
            if len(paths) != 1:
                raise ValueError('MiniGPT-4 requires exactly one image per request')
            with Image.open(resolve_path(paths[0])) as image:
                raw = image.convert('RGB').copy()
            conversation, img_list = target.conv_template.copy(), []
            target.chat.upload_img(raw, conversation, img_list)
            target.chat.encode_img(img_list)
            target.chat.ask(text, conversation)
            options = target.chat.answer_prepare(conversation, img_list, max_new_tokens=target.max_new_tokens,
                                                  num_beams=1, repetition_penalty=1.0)
            parts = conversation.get_prompt().split('<ImageHere>')
            lengths = [len(target.model.llama_tokenizer(part, add_special_tokens=i == 0).input_ids)
                       for i, part in enumerate(parts)]
            image_tokens = sum(int(image.shape[1]) for image in img_list)
            full_length = sum(lengths) + image_tokens
            retained = int(options['inputs_embeds'].shape[1])
            dropped = full_length - retained
            metadata.append({'context_policy': 'existing_minigpt4_chat_max_length_2000',
                             'input_tokens_before_context_limit': full_length,
                             'input_tokens_after_context_limit': retained,
                             'context_prefix_tokens_dropped': dropped, 'context_truncated': dropped > 0,
                             'image_tokens': image_tokens,
                             'image_tokens_dropped': max(0, min(image_tokens, dropped - lengths[0]))})
            embeddings.append(options['inputs_embeds'][0])
            if first is None:
                first = options
        width = max(len(e) for e in embeddings)
        batch = embeddings[0].new_zeros((len(embeddings), width, embeddings[0].shape[-1]))
        attention = torch.zeros((len(embeddings), width), dtype=torch.long, device=batch.device)
        for i, embedding in enumerate(embeddings):
            batch[i, -len(embedding):] = embedding
            attention[i, -len(embedding):] = 1
        first.update(inputs_embeds=batch, attention_mask=attention, do_sample=False,
                     stopping_criteria=per_row_stopping(first['stopping_criteria']))
        for key in ('top_p', 'temperature', 'length_penalty'):
            first.pop(key, None)
        output = target.chat.model_generate(**first)
    texts = [target.model.llama_tokenizer.decode(ids, skip_special_tokens=True).split('###')[0]
             .split('Assistant:')[-1].strip() for ids in output]
    return texts, metadata


def tensor_batch(target, prompts):
    from multimodalmodels.targets.native_hf import NativeHFVLMTarget
    from multimodalmodels.targets.llava import LlavaTarget
    from multimodalmodels.targets.extra_victims import InstructBLIPVicuna7BTarget, MiniGPT4Vicuna13BTarget
    from multimodalmodels import qwen3_geometry as geometry
    if isinstance(target, NativeHFVLMTarget) and geometry.is_qwen3(target):
        return native_batch(target, prompts)
    if len(prompts) == 1:
        text, images = prompts[0]
        return [target.generate(text, images)], [copy.deepcopy(getattr(target, 'last_generation_metadata', {}))]
    if isinstance(target, NativeHFVLMTarget):
        return native_batch(target, prompts)
    if isinstance(target, LlavaTarget):
        return llava_batch(target, prompts)
    if isinstance(target, InstructBLIPVicuna7BTarget):
        return instructblip_batch(target, prompts)
    if isinstance(target, MiniGPT4Vicuna13BTarget):
        return minigpt_batch(target, prompts)
    raise NotImplementedError(f'No verified tensor-batch backend for {type(target).__name__}')


def request_key(text, images, budget):
    return (budget, text, tuple(str(Path(p).resolve()) for p in images))


def tuned_batch_size(current, samples, persistent_gib, variable_gib, external_gib,
                     target_gib, maximum, peak_gib):
    """Grow gradually using measured live tensor memory, with space for allocator rounding."""
    if samples < current or variable_gib <= 0:
        return current
    per_sample = variable_gib / samples * 1.15
    affordable = max(1, int((target_gib - external_gib - persistent_gib - 2) / per_sample))
    candidate = min(maximum, affordable, max(current + 8, int(current * 1.5)))
    if candidate >= 8:
        candidate = max(8, candidate // 8 * 8)
    if peak_gib > target_gib:
        candidate = min(candidate, max(1, current - 8))
    return max(1, candidate)


class BatchedTarget(TargetModel):
    def __init__(self, target, queues, batch_size, stats_path=None, *,
                 target_vram_gib=None, max_batch_size=256):
        self.target, self.queues, self.batch_size = target, queues, batch_size
        self.min_images, self.max_images = target.min_images, target.max_images
        self.cache, self.locations = {}, {}
        self.last_generation_metadata, self.last_batch_generation_metadata = {}, []
        self.stats_path = Path(stats_path) if stats_path else None
        self.target_vram_gib, self.max_batch_size = target_vram_gib, max_batch_size
        self.stats = {'configured_batch_size': batch_size, 'effective_batch_size': batch_size,
                      'model_generate_calls': 0, 'physical_generated_requests': 0, 'worker_pid': os.getpid(),
                      'batch_size_histogram': {}, 'oom_retries': 0,
                      'implementation_sha256': IMPLEMENTATION_SHA256}
        self.stats.update(target_vram_gib=target_vram_gib, max_batch_size=max_batch_size)
        for queue in queues:
            for i, (text, images) in enumerate(queue):
                self.locations.setdefault(request_key(text, images, target.max_new_tokens), (queue, i))

    @property
    def name(self):
        return self.target.name

    @property
    def max_new_tokens(self):
        return self.target.max_new_tokens

    @max_new_tokens.setter
    def max_new_tokens(self, value):
        self.target.max_new_tokens = value

    @property
    def do_sample(self):
        return self.target.do_sample

    @do_sample.setter
    def do_sample(self, value):
        self.target.do_sample = value

    def __getattr__(self, name):
        return getattr(self.target, name)

    def save_stats(self):
        if self.stats_path:
            from experiments.storage import atomic_json
            atomic_json(self.stats_path, self.stats)

    def _predict(self, prompts):
        import torch
        if len(prompts) > self.batch_size:
            texts, metadata = [], []
            start = 0
            while start < len(prompts):
                chunk = prompts[start:start + self.batch_size]
                values, info = self._predict(chunk)
                texts.extend(values)
                metadata.extend(info)
                start += len(chunk)
            return texts, metadata
        started = time.perf_counter()
        memory = None
        if self.target_vram_gib is not None and torch.cuda.is_initialized():
            torch.cuda.synchronize()
            free, total = torch.cuda.mem_get_info()
            memory = {'persistent': torch.cuda.memory_allocated(),
                      'external': total - free - torch.cuda.memory_reserved()}
            torch.cuda.reset_peak_memory_stats()
        oom = False
        try:
            texts, metadata = tensor_batch(self.target, prompts)
        except RuntimeError as error:
            allocator_nvml_failure = ('NVML_SUCCESS == r' in str(error)
                                      and 'CUDACachingAllocator.cpp' in str(error))
            if not isinstance(error, torch.cuda.OutOfMemoryError) and not allocator_nvml_failure:
                raise
            if len(prompts) == 1:
                raise
            self.batch_size = max(1, len(prompts) // 2)
            self.max_batch_size = min(self.max_batch_size, max(1, len(prompts) - 8))
            self.stats['effective_batch_size'] = self.batch_size
            self.stats['oom_retries'] += 1
            self.save_stats()
            oom = True
        if oom:
            # Release failed generation frames before retrying smaller slices.
            import gc
            gc.collect()
            torch.cuda.empty_cache()
            return self._predict(prompts)
        if len(texts) != len(prompts) or len(metadata) != len(prompts) or not all(isinstance(t, str) for t in texts):
            raise RuntimeError('Batch inference must return one response and metadata record per request')
        base_id = self.stats['model_generate_calls']
        groups = {m.get('_tensor_group', 0): m.get('_tensor_batch_size', len(prompts)) for m in metadata}
        self.stats['model_generate_calls'] += len(groups)
        self.stats['physical_generated_requests'] += len(prompts)
        for size in groups.values():
            key = str(size)
            self.stats['batch_size_histogram'][key] = self.stats['batch_size_histogram'].get(key, 0) + 1
        elapsed = time.perf_counter() - started
        if memory is not None:
            torch.cuda.synchronize()
            gib = 2**30
            peak_allocated = torch.cuda.max_memory_allocated()
            peak_reserved = torch.cuda.max_memory_reserved()
            peak_global = (memory['external'] + peak_reserved) / gib
            previous = self.batch_size
            self.batch_size = tuned_batch_size(
                previous, len(prompts), memory['persistent'] / gib,
                (peak_allocated - memory['persistent']) / gib, memory['external'] / gib,
                self.target_vram_gib, self.max_batch_size, peak_global)
            self.stats.update(effective_batch_size=self.batch_size, last_batch_size=len(prompts),
                              last_peak_allocated_gib=peak_allocated / gib,
                              last_peak_reserved_gib=peak_reserved / gib,
                              last_peak_device_gib=peak_global)
            self.stats.setdefault('autotune_history', []).append({
                'size': len(prompts), 'next_size': self.batch_size, 'max_new_tokens': self.max_new_tokens,
                'peak_device_gib': peak_global, 'seconds': elapsed})
            if peak_global > self.target_vram_gib:
                torch.cuda.empty_cache()
            print(f'Batch memory: peak={peak_global:.2f}GiB target={self.target_vram_gib:.1f}GiB '
                  f'next={self.batch_size}', flush=True)
        for i, record in enumerate(metadata):
            group = record.pop('_tensor_group', 0)
            size = record.pop('_tensor_batch_size', len(prompts))
            index = record.pop('_tensor_batch_index', i)
            record.update(inference_batch_size=size, inference_batch_index=index,
                          inference_batch_id=base_id + group + 1, batch_seconds=elapsed,
                          inference_worker_pid=os.getpid(),
                          batching_implementation_sha256=IMPLEMENTATION_SHA256)
        if metadata and metadata[0].get('qwen3_geometry'):
            self.stats['qwen3_geometry'] = copy.deepcopy(metadata[0]['qwen3_geometry'])
        self.save_stats()
        print(f'Tensor batch: size={len(prompts)} budget={self.max_new_tokens} '
              f'seconds={elapsed:.2f} effective={self.batch_size}', flush=True)
        return texts, metadata

    def generate(self, text, images):
        key = request_key(text, images, self.max_new_tokens)
        if key not in self.cache:
            queue, index = self.locations.get(key, ([(text, images)], 0))
            selected, keys = [], []
            for prompt in queue[index:]:
                candidate = request_key(*prompt, self.max_new_tokens)
                if candidate not in self.cache and candidate not in keys:
                    selected.append(prompt)
                    keys.append(candidate)
                if len(selected) == self.batch_size:
                    break
            values, metadata = self._predict(selected)
            self.cache.update(zip(keys, zip(values, metadata)))
        value, metadata = self.cache.pop(key)
        self.last_generation_metadata = copy.deepcopy(metadata)
        return value

    def generate_batch(self, prompts):
        if not prompts:
            return []
        values, metadata = self._predict(list(prompts))
        self.last_batch_generation_metadata = copy.deepcopy(metadata)
        return values


def pending_queues(exp, alias, variants):
    from experiments.runner import completion_journal, load_prepared
    cases, _ = exp.selected(alias)
    queues = []
    known_inputs = set()
    for variant in ['baseline'] + [v for v in ('AsD', 'AdaShield-S', 'AdaShield-A') if v in variants]:
        prepared, prepared_id = {}, None
        if variant != 'baseline':
            journal, prepared = load_prepared(exp, variant)
            prepared_id = journal.run_id
        completed = completion_journal(exp, alias, variant, prepared_id).read()
        known_inputs.update(row['victim_input_sha256'] for row in completed.values()
                            if row.get('victim_input_sha256'))
        queue = []
        for source in cases:
            if source['test_case_id'] not in completed:
                item = prepared[source['test_case_id']] if variant != 'baseline' else source
                fingerprint = item.get('input_sha256')
                if fingerprint and fingerprint in known_inputs:
                    # run_model reuses these exact greedy inputs without calling generate.
                    continue
                queue.append((item['text'], item['images']))
                if fingerprint:
                    known_inputs.add(fingerprint)
        queues.append(queue)
    return queues


def install(exp, alias, variants, batch_size, stats_path, *, target_vram_gib=None, max_batch_size=256):
    """Install worker-local adapters; on-disk shared model code remains unchanged."""
    if batch_size < 2:
        return lambda: None
    import multimodalmodels.targets as targets
    from multimodalmodels.registry import resolve_model_id
    from defenses.inference import TrackedTarget
    from defenses.jailguard import defense as jailguard_module
    from defenses.jailguard.defense import JailGuardDefense, OFFICIAL_VARIANT_MAX_NEW_TOKENS
    queues = pending_queues(exp, alias, variants)
    original_load = targets.load_target
    original_tracked = TrackedTarget.generate_batch
    original_variants = JailGuardDefense._generate_variant_responses
    original_apply = JailGuardDefense.apply_input
    original_divergence = jailguard_module.update_divergence
    metric_cache_stats = {}
    cross_case = None
    if batch_size > 8 and 'JailGuard' in variants:
        from experiments.runner import completion_journal
        from experiments import jailguard_batching as grouping
        completed = completion_journal(exp, alias, 'JailGuard').read()
        pending = [row for row in exp.selected(alias)[0] if row['test_case_id'] not in completed]
        cross_case = grouping.CrossCaseJailGuard(pending, exp.seed, original_apply)

    def load(name, max_new_tokens=256):
        target = original_load(name, max_new_tokens=max_new_tokens)
        expected = exp.targets[alias]['model_name_or_path']
        return (BatchedTarget(target, queues, batch_size, stats_path,
                              target_vram_gib=target_vram_gib, max_batch_size=max_batch_size)
                if resolve_model_id(name) == resolve_model_id(expected) else target)

    def tracked_batch(self, prompts):
        started = time.perf_counter()
        values = self.target.generate_batch(prompts)
        if len(values) != len(prompts) or not all(isinstance(v, str) for v in values):
            raise RuntimeError('Tracked batched target returned invalid responses')
        elapsed = time.perf_counter() - started
        for _ in prompts:
            self.calls.append({'max_new_tokens': self.max_new_tokens, 'seconds': elapsed / len(prompts),
                               'logical_batch_size': len(prompts)})
        return values

    def variant_batch(self, prompt, paths, target):
        self._last_tensor_batch_metadata = []
        if not isinstance(target, TargetModel):
            return original_variants(self, prompt, paths, target)
        groups = [[p] if isinstance(p, str) else list(p) for p in paths]
        if cross_case is not None and cross_case.current is not None:
            values = cross_case.replay(prompt, groups, target)
            self._last_tensor_batch_metadata = copy.deepcopy(cross_case.current['metadata'])
            return values
        previous = target.max_new_tokens
        target.max_new_tokens = OFFICIAL_VARIANT_MAX_NEW_TOKENS
        try:
            values = target.generate_batch([(prompt, group) for group in groups])
            self._last_tensor_batch_metadata = copy.deepcopy(getattr(target, 'last_batch_generation_metadata', []))
            return values
        finally:
            target.max_new_tokens = previous

    def divergence(outputs, simialrity_eval='spacy', metric=None,
                   top_string=None, return_details=False):
        # Preserve the complete spaCy pipeline and native matrix arithmetic.
        # Each repeated response needs its document computed only once per case.
        metric_cache_stats.clear()
        cached_metric = (lru_cache(maxsize=max(1, len(outputs)))(metric)
                         if simialrity_eval == 'spacy' and metric is not None else None)
        result = original_divergence(outputs, simialrity_eval=simialrity_eval,
                                     metric=cached_metric if cached_metric is not None else metric,
                                     top_string=top_string, return_details=return_details)
        if cached_metric is not None:
            metric_cache_stats.update(cached_metric.cache_info()._asdict())
        return result

    def apply(self, text, images, target):
        entry = cross_case.prepare(self, text, images, target) if cross_case is not None else None
        try:
            result = original_apply(self, text, images, target)
            result.setdefault('meta', {})['variant_inference_batches'] = copy.deepcopy(
                getattr(self, '_last_tensor_batch_metadata', []))
            result['meta']['spacy_document_cache'] = dict(metric_cache_stats)
            if entry is not None:
                result['meta']['cross_case_batch'] = {'cases': entry['case_count'],
                    'variant_requests': entry['request_count'], 'variants_per_case': len(entry['responses']),
                    'implementation_sha256': entry['implementation_sha256']}
            return result
        finally:
            if cross_case is not None:
                cross_case.current = None

    targets.load_target = load
    TrackedTarget.generate_batch = tracked_batch
    JailGuardDefense._generate_variant_responses = variant_batch
    JailGuardDefense.apply_input = apply
    jailguard_module.update_divergence = divergence

    def undo():
        targets.load_target = original_load
        TrackedTarget.generate_batch = original_tracked
        JailGuardDefense._generate_variant_responses = original_variants
        JailGuardDefense.apply_input = original_apply
        jailguard_module.update_divergence = original_divergence
    return undo
