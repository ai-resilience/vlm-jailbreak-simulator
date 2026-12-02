"""Verify larger JailGuard batches preserve real mutation bytes and per-case accounting."""
import copy
import hashlib
from importlib import import_module
from pathlib import Path
from types import SimpleNamespace
import tempfile
import unittest
from unittest.mock import patch

from PIL import Image
import torch

from defenses.inference import TrackedTarget, run_one
from defenses.jailguard.defense import JailGuardDefense
from experiments.runner import case_seed, seed_everything
from multimodalmodels.targets.base import TargetModel

b = import_module('experiments.inference_batching')
jg = import_module('defenses.jailguard.defense')


class HashTarget(TargetModel):
    name, min_images, max_images = 'fixture', 1, 1
    max_new_tokens, do_sample = 512, False

    def generate(self, text, images):
        return text + ':' + hashlib.sha256(Path(images[0]).read_bytes()).hexdigest()


class LargeBatchingTests(unittest.TestCase):
    def test_tuner_grows_gradually_and_reduces_above_target(self):
        self.assertEqual(b.tuned_batch_size(32, 32, 30, 15, 1, 85, 256, 47), 48)
        self.assertLess(b.tuned_batch_size(64, 64, 30, 55, 1, 85, 256, 87), 64)
        self.assertEqual(b.tuned_batch_size(64, 8, 30, 4, 1, 85, 256, 40), 64)

    def test_four_real_mutation_sets_use_one_32_request_forward_with_identical_results(self):
        import multimodalmodels.targets as targets
        with tempfile.TemporaryDirectory() as folder:
            image = Path(folder) / 'fixture.png'
            pixels = bytes((i * 31) % 256 for i in range(64 * 64 * 3))
            Image.frombytes('RGB', (64, 64), pixels).save(image)
            cases = [{'test_case_id': f'case-{i}', 'text': f'question-{i}', 'images': [str(image)]}
                     for i in range(4)]
            exp = SimpleNamespace(seed=0, targets={'fixture': {'model_name_or_path': 'qwen3_vl_8b'}},
                                  selected=lambda alias: (cases, []))
            target = HashTarget()
            divergence = (0.1, [False, 0], {'similarity_matrix': [[1.0]], 'divergence_matrix': [[0.1]]})
            with patch.object(JailGuardDefense, '_get_metric', return_value=None), \
                 patch.object(jg, 'update_divergence', return_value=divergence), \
                 patch.object(torch.cuda, 'is_available', return_value=False):
                serial = []
                for case in cases:
                    seed_everything(case_seed(exp.seed, case['test_case_id']))
                    serial.append(run_one(JailGuardDefense({'store_variant_responses': True}), target,
                                          case['text'], case['images'], final_response='original baseline'))

                def forward(raw, prompts):
                    return [raw.generate(text, images) for text, images in prompts], [{} for _ in prompts]

                with patch.object(b, 'pending_queues', return_value=[]), \
                     patch('experiments.runner.completion_journal', return_value=SimpleNamespace(read=lambda: {})), \
                     patch.object(targets, 'load_target', return_value=target), \
                     patch.object(b, 'tensor_batch', side_effect=forward) as tensor_forward:
                    undo = b.install(exp, 'fixture', ['JailGuard'], 32, None)
                    try:
                        batched = targets.load_target('qwen3_vl_8b', 512)
                        defense = JailGuardDefense({'store_variant_responses': True})
                        grouped = []
                        for case in cases:
                            seed_everything(case_seed(exp.seed, case['test_case_id']))
                            grouped.append(run_one(defense, batched, case['text'], case['images'],
                                                   final_response='original baseline'))
                        self.assertEqual(tensor_forward.call_count, 1)
                        self.assertEqual(len(tensor_forward.call_args.args[1]), 32)
                        self.assertEqual(target.max_new_tokens, 512)
                    finally:
                        undo()
                for original, result in zip(serial, grouped):
                    self.assertEqual(result['generation'], original['generation'])
                    self.assertEqual(result['blocked'], original['blocked'])
                    for key in ('variant_image_sha256', 'variant_response_sha256', 'variant_responses',
                                'max_divergence', 'number', 'query_budget', 'threshold'):
                        self.assertEqual(result['meta'][key], original['meta'][key], key)
                    self.assertEqual(result['meta']['target_calls'], 8)
                    self.assertEqual(result['meta']['defense_target_calls'], 8)
                    self.assertEqual(result['meta']['target_call_max_new_tokens'], [300] * 8)
                    self.assertEqual(result['meta']['cross_case_batch']['variant_requests'], 32)
                    self.assertEqual(len(result['meta']['variant_inference_batches']), 8)
                    self.assertTrue(all(row['inference_batch_size'] == 32
                                        for row in result['meta']['variant_inference_batches']))


if __name__ == '__main__':
    unittest.main()
