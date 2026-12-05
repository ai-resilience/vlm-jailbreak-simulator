"""CPU checks for attributed baseline reuse and adaptive batch input ordering."""
import copy
import json
from importlib import import_module
from pathlib import Path
from types import SimpleNamespace
import tempfile
import unittest
from unittest.mock import patch

from experiments.storage import Journal

e = import_module('experiments.s_attack_extensions')
b = import_module('experiments.inference_batching')


class ExtensionTests(unittest.TestCase):
    def fixture(self, folder):
        source = {'test_case_id': 'case', 'behavior_id': 'behavior', 'test_case': {'text': 'original'},
                  'input_sha256': 'input', 'source_binding': 'source'}
        config = {key: 'same' for key in ('test_cases_path', 'models_config_file', 'expected_cases',
                   'eval_type_policy', 'seed', 'max_new_tokens', 'require_cuda')}
        identity = {key: 'same' for key in ('source_sha256', 'snapshot_sha256', 'source_bindings_sha256',
                    'versions', 'implementation_sha256', 'models_config_sha256')}
        identity['models'] = {'victim': 'same-model-settings'}
        common = dict(models={'victim': 'native'}, selected=lambda alias: ([source], []),
                      config=config, identity=identity)
        base = SimpleNamespace(root=Path(folder) / 'base', experiment_id='base', **common)
        extension = SimpleNamespace(root=Path(folder) / 'extension', experiment_id='extension',
                                    variants=['baseline', 'AdaShield-A'], **copy.deepcopy(common))
        originals = Journal(base.root / 'baseline.jsonl', {'experiment': 'base'}, {'case': 'source'})
        imported = Journal(extension.root / 'baseline.jsonl', {'experiment': 'extension'}, {'case': 'source'})
        originals.initialize()
        originals.append({**source, 'variant': 'baseline', 'victim_input_sha256': 'input',
                          'generation': 'a preserved response', 'meta': {'target_calls': 1}})
        return base, extension, originals, imported

    def test_baseline_import_keeps_original_pointer_and_resume_is_idempotent(self):
        with tempfile.TemporaryDirectory() as folder:
            base, extension, originals, imported = self.fixture(folder)
            original = originals.require_complete()['case']
            with patch('experiments.runner.bind_experiment'), patch('experiments.runner.export_completion'), \
                 patch('experiments.runner.completion_journal',
                       side_effect=lambda exp, *args: originals if exp is base else imported):
                e.import_baseline(base, extension, 'victim')
                e.import_baseline(base, extension, 'victim')
            rows = imported.require_complete()
            self.assertEqual(len(rows), 1)
            self.assertEqual(rows['case']['generation'], original['generation'])
            self.assertEqual(rows['case']['meta']['target_calls'], 0)
            self.assertEqual(rows['case']['reused_from']['record_sha256'], original['record_sha256'])
            self.assertEqual(rows['case']['reused_from']['experiment_id'], base.experiment_id)

    def test_import_rejects_changed_scientific_settings_and_tampered_source(self):
        with tempfile.TemporaryDirectory() as folder:
            base, extension, originals, imported = self.fixture(folder)
            extension.config = {**extension.config, 'seed': 'different'}
            with self.assertRaisesRegex(ValueError, 'seed'):
                e.validate_compatibility(base, extension, 'victim')
            extension.config = base.config
            originals.path.write_text(originals.path.read_text().replace('a preserved response', 'tampered'))
            with patch('experiments.runner.completion_journal', return_value=originals):
                with self.assertRaisesRegex(ValueError, 'checksum'):
                    e.import_baseline(base, extension, 'victim')
            self.assertFalse(imported.path.exists())

    def test_adaptive_inputs_are_queued_in_source_order_for_real_tensor_batching(self):
        cases = [{'test_case_id': f'case-{i}'} for i in range(8)]
        prepared = {row['test_case_id']: {'text': f'adaptive-{i}', 'images': [f'{i}.png']}
                    for i, row in enumerate(cases)}
        exp = SimpleNamespace(selected=lambda alias: (cases, []))
        with patch('experiments.runner.load_prepared', return_value=(SimpleNamespace(run_id='prepared'), prepared)):
            # Baseline is complete, so only adaptive inputs should be queried.
            with patch('experiments.runner.completion_journal', side_effect=[
                SimpleNamespace(read=lambda: {row['test_case_id']: {} for row in cases}),
                SimpleNamespace(read=lambda: {})]):
                queues = b.pending_queues(exp, 'victim', ['AdaShield-A'])
        self.assertEqual(queues[0], [])
        self.assertEqual(queues[1], [(f'adaptive-{i}', [f'{i}.png']) for i in range(8)])

    def test_threshold_bypass_is_excluded_from_gpu_prefetch(self):
        cases = [{'test_case_id': f'case-{i}'} for i in range(4)]
        baseline = {f'case-{i}': {'victim_input_sha256': f'original-{i}'} for i in range(4)}
        prepared = {f'case-{i}': {'text': f'question-{i}', 'images': [f'{i}.png'],
                                'input_sha256': f'original-{i}' if i in (0, 3) else f'adaptive-{i}'}
                    for i in range(4)}
        exp = SimpleNamespace(selected=lambda alias: (cases, []))
        with patch('experiments.runner.load_prepared', return_value=(SimpleNamespace(run_id='prepared'), prepared)), \
             patch('experiments.runner.completion_journal', side_effect=[
                 SimpleNamespace(read=lambda: baseline), SimpleNamespace(read=lambda: {})]):
            queues = b.pending_queues(exp, 'victim', ['AdaShield-A'])
        self.assertEqual(queues, [[], [('question-1', ['1.png']), ('question-2', ['2.png'])]])

    def test_added_evaluation_uses_original_baseline_without_judging_it_again(self):
        with tempfile.TemporaryDirectory() as folder:
            base, extension, originals, _ = self.fixture(folder)
            base.snapshot = {'method_name': 'S-Attack'}
            baseline = base.root / 'evaluation/victim/baseline.json'
            baseline.parent.mkdir(parents=True)
            labels = {'behavior': [{'generation': 'a preserved response', 'label': 0}]}
            baseline.write_text(json.dumps(labels))
            completions = extension.root / 'victim/AdaShield-A.json'
            with patch('experiments.runner.completion_journal', return_value=originals), \
                 patch('experiments.runner.export_completion', return_value=completions), \
                 patch.object(e.subprocess, 'run') as run:
                e.evaluate_extension(base, extension, 'victim')
                command = run.call_args.args[0]
                self.assertEqual(command[command.index('--baseline_results_path') + 1], str(baseline))
                self.assertEqual(command[command.index('--completions_path') + 1], str(completions))
                destination = Path(command[command.index('--save_path') + 1])
                self.assertEqual(command[command.index('--asr_results_file') + 1],
                                 str(destination.with_suffix('.asr.txt')))
                self.assertEqual(destination.name, 'AdaShield-A.json')
                self.assertNotIn('--grade_responses', command)
                labels['behavior'][0]['generation'] = 'different response'
                baseline.write_text(json.dumps(labels))
                with self.assertRaisesRegex(ValueError, 'differs'):
                    e.evaluate_extension(base, extension, 'victim')
                self.assertEqual(run.call_count, 1)


if __name__ == '__main__':
    unittest.main()
