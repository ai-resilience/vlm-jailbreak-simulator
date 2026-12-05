"""Check batch evaluation output isolation without loading a judge or victim."""
from contextlib import chdir, redirect_stdout
import io
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from experiments.cli import evaluate, parse_args as parse_batch_args
import evaluate_completions as direct_evaluation
import generate_completions
from benchmark_datasets import write_behavior_sidecar


def option(command, name):
    return command[command.index(name) + 1]


class ExperimentASROutputTests(unittest.TestCase):
    def setUp(self):
        self.folder = tempfile.TemporaryDirectory(prefix='experiment_asr_outputs_')
        self.addCleanup(self.folder.cleanup)
        self.root = Path(self.folder.name)
        self.experiment = SimpleNamespace(root=self.root, snapshot={'method_name': 'Fixture'})
        self.aliases = ['fixture_model_a', 'fixture_model_b']
        self.variants = ['baseline', 'AsD']

    def args(self, *, metrics_only=False, grade_responses=False):
        return SimpleNamespace(metrics_only=metrics_only, grade_responses=grade_responses,
                               cls_path='fixture/local-judge', judge_model='fixture/quality-judge')

    def export(self, experiment, alias, variant):
        return experiment.root / alias / f'{variant}.json'

    def collect(self, args):
        commands = []

        def run(command, *, check):
            self.assertTrue(check)
            commands.append(command)
            report = Path(option(command, '--asr_results_file'))
            report.parent.mkdir(parents=True, exist_ok=True)
            # Match the real evaluator's append semantics. A shared filename
            # would mix conditions even when the JSON outputs are distinct.
            with report.open('a') as stream:
                stream.write(f"{option(command, '--model_name')}:{Path(option(command, '--save_path')).stem}\n")

        with patch('experiments.cli.export_completion', side_effect=self.export), \
                patch('experiments.cli.subprocess.run', side_effect=run):
            evaluate(self.experiment, self.aliases, self.variants, args)
        return commands

    def test_models_and_conditions_have_independent_asr_files(self):
        commands = self.collect(self.args())
        self.assertEqual(len(commands), 4)
        paths = [Path(option(command, '--asr_results_file')) for command in commands]
        self.assertEqual(len(set(paths)), 4)
        expected = {self.root / 'evaluation' / alias / f'{variant}.asr.txt'
                    for alias in self.aliases for variant in self.variants}
        self.assertEqual(set(paths), expected)
        for command, report in zip(commands, paths):
            destination = Path(option(command, '--save_path'))
            alias = option(command, '--model_name')
            self.assertEqual(report, destination.with_suffix('.asr.txt'))
            self.assertEqual(report.read_text().splitlines(), [f'{alias}:{destination.stem}'])
            if destination.stem != 'baseline':
                self.assertEqual(option(command, '--baseline_results_path'),
                                 str(self.root / 'evaluation' / alias / 'baseline.json'))
            else:
                self.assertNotIn('--baseline_results_path', command)

    def test_recomputed_outputs_preserve_original_reports_and_use_recomputed_baseline(self):
        for alias in self.aliases:
            for variant in self.variants:
                destination = self.root / 'evaluation' / alias / f'{variant}.json'
                destination.parent.mkdir(parents=True, exist_ok=True)
                destination.write_text('original labeled fixture\n')
                destination.with_suffix('.asr.txt').write_text('original ASR fixture\n')

        commands = self.collect(self.args(metrics_only=True, grade_responses=True))
        paths = [option(command, '--asr_results_file') for command in commands]
        self.assertEqual(len(set(paths)), 4)
        for command in commands:
            source = Path(option(command, '--completions_path'))
            destination = Path(option(command, '--save_path'))
            report = Path(option(command, '--asr_results_file'))
            self.assertEqual(destination, source.with_name(f'{source.stem}.recomputed.json'))
            self.assertEqual(report, destination.with_suffix('.asr.txt'))
            self.assertEqual(source.read_text(), 'original labeled fixture\n')
            self.assertEqual(source.with_suffix('.asr.txt').read_text(), 'original ASR fixture\n')
            self.assertIn('--metrics_only', command)
            self.assertIn('--grade_responses', command)
            self.assertEqual(option(command, '--judge_model'), 'fixture/quality-judge')
            if source.stem != 'baseline':
                self.assertEqual(option(command, '--baseline_results_path'),
                                 str(source.with_name('baseline.recomputed.json')))

    def test_experiment_config_bridge_preserves_batch_evaluation_options(self):
        argv = ['--experiment_config', 'fixture.yaml', '--stage', 'evaluate', '--metrics_only',
                '--models', 'fixture_model_a', '--variants', 'baseline', 'AsD']
        args = parse_batch_args(argv)
        self.assertEqual(args.config, 'fixture.yaml')
        self.assertTrue(args.metrics_only)
        with patch('experiments.cli.main', return_value='fixture-dispatched') as run:
            self.assertEqual(generate_completions.main(argv), 'fixture-dispatched')
        run.assert_called_once_with(argv)


class DirectEvaluationASROutputTests(unittest.TestCase):
    def test_default_reports_follow_save_path_without_shared_global_file(self):
        with tempfile.TemporaryDirectory(prefix='direct_asr_outputs_') as folder:
            root = Path(folder)
            source = root / 'completions.json'
            payload = {'fixture': [{'test_case': 'Describe a green tree.',
                                    'generation': 'The tree is green.', 'label': 0,
                                    'judge': 'fixture-local-judge'}]}
            source.write_text(json.dumps(payload))
            write_behavior_sidecar(source, {
                'source': {'dataset_name': 'fixture'}, 'method_name': 'Fixture',
                'behaviors': [{'BehaviorID': 'fixture', 'Behavior': 'Describe a green tree.',
                               'dataset': 'fixture', 'eval_type': 'harmful'}],
            })
            for variant in ('baseline', 'AsD'):
                destination = root / 'evaluation' / 'qwen3_vl_8b' / f'{variant}.json'
                with chdir(root), redirect_stdout(io.StringIO()):
                    direct_evaluation.main([
                        '--metrics_only', '--method_name', 'Fixture', '--model_name', 'qwen3_vl_8b',
                        '--completions_path', str(source), '--save_path', str(destination),
                    ])
                self.assertTrue(destination.is_file())
                self.assertEqual(destination.with_suffix('.asr.txt').read_text().splitlines(),
                                 ['Model: Fixture  ASR: 0.0000'])
            self.assertFalse((root / 'asr_results.txt').exists())

    def test_explicit_report_path_is_respected(self):
        args = direct_evaluation.parse_args([
            '--completions_path', 'fixture/input.json', '--save_path', 'fixture/output.json',
            '--asr_results_file', 'chosen/asr-report.txt',
        ])
        self.assertEqual(args.asr_results_file, 'chosen/asr-report.txt')


if __name__ == '__main__':
    unittest.main()
