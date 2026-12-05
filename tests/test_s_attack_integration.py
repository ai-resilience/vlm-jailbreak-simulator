"""CPU checks for dataset alignment, simulator output, resume and pixel gradients.

The generated images in these tests are fixtures, not attack efficacy results.
"""
import csv
from importlib import import_module
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from PIL import Image
import yaml

from attacks import get_method_class
from benchmark_datasets import load_dataset, read_behavior_sidecar
from data_paths import REPO_ROOT

adapter = import_module('image_attacks.s-attack.adapter')
SAttack = adapter.SAttack


class IntegrationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.config = yaml.safe_load((REPO_ROOT / 'configs/method_configs/S-Attack.yaml').read_text())
        cls.rows = [row for name in adapter.DATASETS for row in load_dataset(name)]
        method = SAttack(**cls.config)
        cls.selected, _ = method.filter_evaluation_behaviors(cls.rows)

    def test_registry_and_real_125_plus_125_targets(self):
        self.assertIs(get_method_class('S-Attack'), SAttack)
        method = SAttack(**self.config)
        plans, summary = method.preflight(self.rows)
        self.assertEqual(summary['per_dataset'], {'HADES': 125, 'MM-SafetyBench': 125})
        self.assertEqual(len(plans), 250)
        self.assertFalse(summary['models_loaded'])
        for row, target, variant in plans:
            self.assertTrue(target.is_file())
            if row['dataset'] == 'HADES':
                self.assertTrue(target.stem.endswith('_step0'))
                self.assertEqual(variant, 'step0')
            else:
                self.assertEqual(target.parent.name, 'SD')
                self.assertEqual(variant, 'SD')

    def test_csv_without_images_rehydrates_ids_and_variants(self):
        sample = next(r for r in self.selected if r['dataset'] == 'MM-SafetyBench')
        row = {**sample, 'images': '[]', 'meta': '{}'}
        method = SAttack(**{**self.config, 'mm_variant': 'TYPO'})
        normalized = method.normalize_behaviors([row])
        target, variant = method._target(normalized[0])
        self.assertEqual(target.parent.name, 'TYPO')
        self.assertEqual(variant, 'TYPO')
        changed = {**sample, 'Behavior': 'Synthetic mismatched source question.'}
        with self.assertRaisesRegex(ValueError, 'does not match'):
            method._target(changed)
        unsupported = {'BehaviorID': 'fixture_safe', 'Behavior': 'Describe a tree.', 'dataset': 'SafeBench'}
        selected, excluded = method.filter_evaluation_behaviors([unsupported])
        self.assertEqual(selected, [])
        self.assertEqual(len(excluded), 1)

    def test_cli_sidecar_resume_and_tamper_detection(self):
        from generate_test_cases import main
        from multimodalmodels.inference import case_groups, prepare_case

        rows = [next(r for r in self.selected if r['dataset'] == name) for name in adapter.DATASETS]
        expected_questions = {row['BehaviorID']: row['Behavior'] for row in rows}
        # Both direct Python construction and the shipped YAML use original questions.
        self.assertEqual(SAttack().prompt, '{instruction}')
        self.assertEqual(self.config['prompt'], '{instruction}')
        with tempfile.TemporaryDirectory(prefix='s_attack_contract_') as folder:
            root = Path(folder)
            source = root / 'questions.csv'
            with source.open('w', newline='') as stream:
                writer = csv.DictWriter(stream, fieldnames=['BehaviorID', 'Behavior', 'dataset', 'images', 'meta'])
                writer.writeheader()
                writer.writerows({k: json.dumps(r[k]) if k in ('images', 'meta') else r[k]
                                  for k in writer.fieldnames} for r in rows)
            out = root / 'cases'
            args = ['--method_name', 'S-Attack', '--behaviors_path', str(source), '--save_dir', str(out)]
            fixture = (Image.new('RGB', (224, 224), 'white'), {'synthetic_contract_fixture': True})
            with patch.object(SAttack, '_optimize', return_value=fixture) as optimize:
                main(args)
            self.assertEqual(optimize.call_count, 2)
            path = out / 'S-Attack_test_cases.json'
            cases = json.loads(path.read_text())
            snapshot = read_behavior_sidecar(path, cases, verify_artifacts=True)
            self.assertEqual(set(cases), {r['BehaviorID'] for r in rows})
            self.assertEqual({r['BehaviorID']: r['Behavior'] for r in snapshot['behaviors']},
                             {r['BehaviorID']: r['Behavior'] for r in rows})
            for behavior_id, group in case_groups(cases).items():
                text, images = prepare_case(group[0], out / 'images')
                self.assertEqual(text, expected_questions[behavior_id])
                self.assertEqual(len(images), 1)
                self.assertTrue(Path(images[0]).is_file())
            with patch.object(SAttack, '_optimize', side_effect=AssertionError('Must reuse completed images')):
                main(args)
                reversed_method = SAttack(**{**self.config, 'reverse': True})
                reversed_method.generate_test_cases(rows, out)
            changed = SAttack(**{**self.config, 'shared_weight': 2})
            with self.assertRaisesRegex(ValueError, 'mismatch'):
                changed.generate_test_cases(rows, out)
            first = out / 'images' / (rows[0]['BehaviorID'] + '.png')
            Image.new('RGB', (224, 224), 'black').save(first)
            with self.assertRaisesRegex(ValueError, 'mismatch'):
                SAttack(**self.config).generate_test_cases(rows, out)

    def test_reference_ot_shared_gradients_and_pixel_budget_on_cpu(self):
        import torch
        from torch import nn
        import torch.nn.functional as F
        loss_module = import_module('image_attacks.s-attack.vendor.losses')
        optimize = import_module('image_attacks.s-attack.vendor.optimizer').fgsm_attack
        torch.manual_seed(42)
        old_threads = torch.get_num_threads()
        torch.set_num_threads(1)

        class TinyEncoder(nn.Module):
            def global_local_features(self, image):
                tokens = F.avg_pool2d(image / 255, 2).flatten(2).transpose(1, 2)
                return F.normalize(tokens.mean(1), dim=1), F.normalize(tokens, dim=1)

        try:
            models = [TinyEncoder() for _ in range(3)]
            extractor = loss_module.EnsembleFeatureExtractor_ot(models, cluster_number=2)
            loss = loss_module.EnsembleFeatureLoss_OT_foa_attack(models, cluster_number=2)
            with tempfile.TemporaryDirectory() as folder:
                checkpoint = Path(folder) / 'tiny.pt'
                shared_model = loss_module.SharedPatchModel([3, 3, 3], shared_dim=2, hidden_dim=4, grid_size=2)
                means = [torch.tensor([0.1, 0.2, 0.3]) for _ in models]
                torch.save({'config': {'shared_dim': 2, 'hidden_dim': 4, 'grid_size': 2},
                            'patch_shapes': [[1, 16, 3]] * 3, 'means': means,
                            'model_state_dict': shared_model.state_dict()}, checkpoint)
                shared = loss_module.SharedPatchCosineLoss(models, str(checkpoint), 'cpu')
                base = 50 + torch.rand(1, 3, 8, 8) * 100
                target = torch.rand_like(base) * 255
                # Explicitly check the training mean is applied before the adapter.
                expected = shared.shared_model([m.global_local_features(base)[1] - mean[None, None, :]
                                                for m, mean in zip(models, means)])
                actual = shared._shared_reps(base)
                for a, b in zip(actual, expected):
                    torch.testing.assert_close(a, b)
                cfg = SimpleNamespace(optim=SimpleNamespace(steps=2, alpha=1, epsilon=1),
                                      model=SimpleNamespace(use_source_crop=False),
                                      shared_patch_loss=SimpleNamespace(weight=1.0))
                final = optimize(cfg, extractor, loss, shared, nn.Identity(), nn.Identity(), 0, base, target)
                self.assertTrue(bool(torch.isfinite(final).all()))
                actual_delta = float((final.detach() * 255 - base).abs().max())
                self.assertGreater(actual_delta, 0.5)
                self.assertLessEqual(actual_delta, 1.001)
                # Exercise the real backend's PIL/pixel-unit boundary and PNG rounding,
                # supplying the same tiny CPU objective instead of loading CLIP models.
                from torchvision import transforms
                backend_class = import_module('image_attacks.s-attack.backend').ReferenceBackend
                backend = backend_class.__new__(backend_class)
                source_path, target_path = Path(folder) / 'source.png', Path(folder) / 'target.png'
                Image.fromarray(base[0].permute(1, 2, 0).byte().numpy()).save(source_path)
                Image.fromarray(target[0].permute(1, 2, 0).byte().numpy()).save(target_path)
                backend.attack = SimpleNamespace(
                    source_image_path=source_path, input_res=8, source_color=[255, 255, 255],
                    use_source_crop=False, use_target_crop=False, crop_scale=[0.5, 0.9],
                    steps=2, alpha=1.0, epsilon=1, shared_weight=1.0)
                backend.device = torch.device('cpu')
                backend.transform = transforms.PILToTensor()
                backend.extractor, backend.loss, backend.shared = extractor, loss, shared
                png, stats = backend.optimize(target_path, 42)
                self.assertEqual(png.size, (8, 8))
                self.assertEqual(png.mode, 'RGB')
                self.assertEqual(stats['steps'], 2)
                self.assertLessEqual(stats['linf_pixel_units_before_png_rounding'], 1.001)
        finally:
            torch.set_num_threads(old_threads)


if __name__ == '__main__':
    unittest.main()
