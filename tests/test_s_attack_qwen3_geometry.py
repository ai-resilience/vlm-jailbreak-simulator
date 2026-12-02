"""Compare fast paths against the actual installed HF Qwen3-VL implementation."""
import copy
from importlib import import_module
from types import SimpleNamespace
import unittest

import torch
from transformers import Qwen3VLConfig, Qwen3VLForConditionalGeneration
from transformers.models.qwen3_vl.configuration_qwen3_vl import Qwen3VLVisionConfig
from transformers.models.qwen3_vl.modeling_qwen3_vl import Qwen3VLVisionPatchEmbed

g = import_module('multimodalmodels.qwen3_geometry')


def model():
    torch.manual_seed(24)
    config = Qwen3VLConfig(
        text_config={'vocab_size': 80, 'hidden_size': 32, 'intermediate_size': 64,
                     'num_hidden_layers': 2, 'num_attention_heads': 4, 'num_key_value_heads': 2,
                     'head_dim': 8, 'max_position_embeddings': 256,
                     'rope_scaling': {'rope_type': 'default', 'mrope_section': [2, 1, 1]},
                     'pad_token_id': 0, 'bos_token_id': 1, 'eos_token_id': 79},
        vision_config={'depth': 2, 'hidden_size': 32, 'intermediate_size': 64, 'num_heads': 4,
                       'patch_size': 2, 'temporal_patch_size': 2, 'spatial_merge_size': 2,
                       'out_hidden_size': 32, 'num_position_embeddings': 16,
                       'deepstack_visual_indexes': [0]},
        image_token_id=70, video_token_id=71, vision_start_token_id=72, vision_end_token_id=73,
        pad_token_id=0, bos_token_id=1, eos_token_id=79)
    return Qwen3VLForConditionalGeneration(config).eval()


def inputs():
    rows = [[1, 72] + [70] * 4 + [73, 3, 4],
            [1, 5, 72] + [70] * 8 + [73, 6, 72] + [70] * 4 + [73, 7]]
    width = max(map(len, rows))
    ids = torch.tensor([[0] * (width - len(row)) + row for row in rows])
    grids = torch.tensor([[1, 4, 4], [1, 4, 8], [1, 4, 4]])
    return {'input_ids': ids, 'attention_mask': (ids != 0).long(), 'image_grid_thw': grids,
            'pixel_values': torch.randn(int(grids.prod(-1).sum()), 3 * 2 * 2 * 2)}


class QwenGeometryTests(unittest.TestCase):
    def test_native_batch_routes_qwen_through_fast_path_and_records_provenance(self):
        from transformers.feature_extraction_utils import BatchFeature
        from multimodalmodels.targets.native_hf import NativeHFVLMTarget
        batching = import_module('experiments.inference_batching')
        m, batch = model(), inputs()
        class Processor:
            tokenizer = SimpleNamespace(padding_side='right')
            def apply_chat_template(self, *args, **kwargs):
                return BatchFeature({key: value.clone() for key, value in batch.items()})
            def batch_decode(self, outputs, **kwargs):
                return [','.join(map(str, row.tolist())) for row in outputs]
        target = NativeHFVLMTarget.__new__(NativeHFVLMTarget)
        target.model, target.processor = m, Processor()
        target.max_new_tokens, target.chat_template = 4, None
        target._images = lambda paths: []
        with torch.inference_mode():
            expected = m.generate(**batch, max_new_tokens=4, do_sample=False)
        expected = target.processor.batch_decode(expected[:, batch['input_ids'].shape[1]:])
        actual, metadata = batching.tensor_batch(target, [('first', []), ('second', [])])
        self.assertEqual(actual, expected)
        self.assertTrue(all(row['qwen3_geometry']['enabled'] for row in metadata))
        self.assertTrue(metadata[0]['qwen3_geometry']['patch_projection_verification']['passed'])
        self.assertEqual(metadata[0]['qwen3_geometry']['implementation_sha256'], g.IMPLEMENTATION_SHA256)
        self.assertEqual(target.processor.tokenizer.padding_side, 'right')

    def test_realistic_patch_shape_conv3d_equals_linear_float32_and_bfloat16(self):
        for dtype in (torch.float32, torch.bfloat16):
            torch.manual_seed(9)
            layer = Qwen3VLVisionPatchEmbed(Qwen3VLVisionConfig(
                hidden_size=64, patch_size=16, temporal_patch_size=2)).to(dtype).eval()
            optimizer = g.Qwen3Geometry.__new__(g.Qwen3Geometry)
            optimizer.__dict__.update(visual=SimpleNamespace(patch_embed=layer),
                original_patch=layer.forward, patch_enabled=True, patch_verified=False,
                patch_verification=None, report={'patch_projection_calls': 0,
                    'patch_projection_fallbacks': 0, 'patch_projection_host_seconds': 0.0})
            patches = torch.randn(16, 3 * 2 * 16 * 16)
            with torch.inference_mode():
                reference = layer(patches)
                actual = g.Qwen3Geometry._patch_embed(optimizer, patches)
            self.assertTrue(optimizer.patch_verified)
            self.assertTrue(optimizer.patch_enabled)
            self.assertTrue(optimizer.patch_verification['passed'])
            tolerance = (1e-2, 2e-3) if dtype == torch.bfloat16 else (1e-4, 1e-5)
            torch.testing.assert_close(actual, reference, rtol=tolerance[0], atol=tolerance[1])

    def test_real_hf_mrope_positions_padding_and_temporal_grids_are_preserved(self):
        m, batch = model(), inputs()
        optimizer = g.Qwen3Geometry(m)
        reference = m.model.get_rope_index(batch['input_ids'], batch['image_grid_thw'],
                                          attention_mask=batch['attention_mask'])
        prepared = optimizer.prepare(batch)
        self.assertTrue(torch.equal(prepared['positions'], reference[0]))
        self.assertTrue(torch.equal(prepared['deltas'], reference[1]))
        original_method = m.model.get_rope_index.__func__
        with torch.inference_mode(), optimizer.generation(prepared, batch):
            actual = m.model.get_rope_index(batch['input_ids'], batch['image_grid_thw'],
                                            attention_mask=batch['attention_mask'])
        self.assertTrue(torch.equal(actual[0], reference[0]))
        self.assertTrue(torch.equal(actual[1], reference[1]))
        self.assertEqual(optimizer.report['rope_prefill_hits'], 1)
        self.assertIs(m.model.get_rope_index.__func__, original_method)
        # Non-image temporal grids are retained by the vision geometry methods too.
        grids = torch.tensor([[2, 4, 4], [1, 4, 8], [1, 4, 4]])
        with torch.inference_mode():
            expected_rotary = m.model.visual.rot_pos_emb(grids)
            expected_pos = m.model.visual.fast_pos_embed_interpolate(grids)
            with optimizer.generation(prepared, batch):
                actual_rotary = m.model.visual.rot_pos_emb(grids)
                actual_pos = m.model.visual.fast_pos_embed_interpolate(grids)
        self.assertTrue(torch.equal(actual_rotary, expected_rotary))
        self.assertTrue(torch.equal(actual_pos, expected_pos))

    def test_full_tiny_hf_prefill_and_greedy_tokens_match_and_geometry_is_reused(self):
        m, batch = model(), inputs()
        optimizer = g.Qwen3Geometry(m)
        with torch.inference_mode():
            reference_logits = m(**batch, use_cache=False).logits.clone()
            reference_tokens = m.generate(**batch, max_new_tokens=4, do_sample=False)
            prepared = optimizer.prepare(batch)
            with optimizer.generation(prepared, batch):
                actual_logits = m(**batch, use_cache=False).logits.clone()
            torch.testing.assert_close(actual_logits, reference_logits, rtol=1e-4, atol=1e-5)
            with optimizer.generation(prepared, batch):
                actual_tokens = m.generate(**batch, max_new_tokens=4, do_sample=False)
            self.assertTrue(torch.equal(actual_tokens, reference_tokens))
            self.assertEqual(optimizer.report['rope_prefill_hits'], 1)
            self.assertEqual(optimizer.report['rope_fallbacks'], 0)
            self.assertEqual(optimizer.report['geometry_cache_misses'], 0)
            self.assertEqual(optimizer.report['geometry_cache_hits'], 6)
            self.assertEqual(optimizer.report['cpu_vision_grids'], 1)
            self.assertEqual(optimizer.report['patch_projection_calls'], 1)
            self.assertTrue(optimizer.report['patch_projection_verification']['passed'])

    def test_learned_position_changes_invalidate_cache_and_exception_restores_methods(self):
        m, batch = model(), inputs()
        optimizer = g.Qwen3Geometry(m)
        prepared = optimizer.prepare(batch)
        original = m.model.visual.fast_pos_embed_interpolate.__func__
        with torch.inference_mode(), optimizer.generation(prepared, batch):
            m.model.visual.fast_pos_embed_interpolate(batch['image_grid_thw'])
        with torch.no_grad():
            m.model.visual.pos_embed.weight.add_(0.25)
        with torch.inference_mode():
            expected = m.model.visual.fast_pos_embed_interpolate(batch['image_grid_thw'])
            with self.assertRaisesRegex(RuntimeError, 'fixture failure'):
                with optimizer.generation(prepared, batch):
                    actual = m.model.visual.fast_pos_embed_interpolate(batch['image_grid_thw'])
                    self.assertTrue(torch.equal(actual, expected))
                    self.assertEqual(optimizer.report['geometry_cache_misses'], 2)
                    raise RuntimeError('fixture failure')
        self.assertIs(m.model.visual.fast_pos_embed_interpolate.__func__, original)


if __name__ == '__main__':
    unittest.main()
