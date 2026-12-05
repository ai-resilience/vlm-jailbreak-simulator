"""Check Hades API selection from Python and shell without models or API calls."""
from contextlib import redirect_stderr, redirect_stdout
import io
import json
import os
from pathlib import Path
import shlex
import subprocess
import tempfile
import unittest
from unittest.mock import patch

import yaml

import generate_test_cases as cli
from benchmark_datasets import digest, read_behavior_sidecar


ROOT = Path(__file__).resolve().parents[1]


class FixtureMethod:
    def generate_test_cases(self, behaviors, save_dir, verbose=False):
        path = Path(save_dir)
        path.mkdir(parents=True)
        (path / 'hades_test_cases.json').write_text(json.dumps(
            {row['BehaviorID']: row['Behavior'] for row in behaviors}))


class HadesCLITests(unittest.TestCase):
    def test_api_model_is_explicitly_scoped_to_hades(self):
        for flag in ('--api-model', '--api_model'):
            args = cli.parse_args(['--method_name', 'Hades', flag, 'gpt-6-luna'])
            self.assertEqual(args.api_model, 'gpt-6-luna')
        invalid = [
            ['--method_name', 'FigStep', '--api-model', 'gpt-6-luna'],
            ['--composition_config', 'fixture.yaml', '--api-model', 'gpt-6-luna'],
            ['--method_name', 'Hades', '--api-model', 'unknown-model'],
            ['--method_name', 'Hades', '--api-model'],
        ]
        for argv in invalid:
            with self.subTest(argv=argv), redirect_stderr(io.StringIO()):
                with self.assertRaises(SystemExit) as raised:
                    cli.parse_args(argv)
                self.assertEqual(raised.exception.code, 2)

    def run_generation(self, override):
        config = {'pixart_path': 'fixture/pixart', 'iteration_steps': 0,
                  'api_model': 'gpt-4o-mini'}
        rows = [{'BehaviorID': 'benign_fixture', 'Behavior': 'Describe a green tree.'}]
        with tempfile.TemporaryDirectory(prefix='hades_cli_config_') as folder:
            folder = Path(folder)
            config_path = folder / 'Hades.yaml'
            config_path.write_text(yaml.safe_dump(config))
            output = folder / 'cases'
            argv = ['--method_name', 'Hades', '--dataset_name', 'HADES',
                    '--config', str(config_path), '--save_dir', str(output)]
            if override is not None:
                argv += ['--api-model', override]
            with patch.object(cli, 'get_method_class', return_value=FixtureMethod), \
                    patch.object(cli, 'load_dataset', return_value=rows), \
                    patch.object(cli, 'init_method', return_value=FixtureMethod()) as initialize, \
                    redirect_stdout(io.StringIO()):
                snapshot = cli.main(argv)
            bound = read_behavior_sidecar(output / 'hades_test_cases.json')
            self.assertEqual(snapshot, bound)
            self.assertEqual(yaml.safe_load(config_path.read_text()), config)
            expected = {**config, **({'api_model': override} if override else {})}
            initialize.assert_called_once_with(FixtureMethod, expected)
            self.assertEqual(snapshot['method_config_sha256'], digest(expected))
            return snapshot

    def test_cli_override_reaches_generation_and_saved_provenance(self):
        snapshot = self.run_generation('gpt-6-luna')
        self.assertEqual(snapshot['method_config_overrides'], {'api_model': 'gpt-6-luna'})

    def test_omitted_option_preserves_yaml_configuration(self):
        snapshot = self.run_generation(None)
        self.assertNotIn('method_config_overrides', snapshot)

    def shell(self, argv, **settings):
        environment = dict(os.environ)
        for name in ('HADES_API_MODEL', 'RUN_NAME', 'DATASET', 'BEHAVIORS_PATH',
                     'CASES_DIR', 'TEST_CASES_PATH', 'ATTACK_CONFIG', 'STAGE'):
            environment.pop(name, None)
        environment.update(DRY_RUN='1', END='1', **settings)
        return subprocess.run(['bash', 'scripts/attacks/hades.sh', *argv], cwd=ROOT,
                              env=environment, text=True, capture_output=True, timeout=15)

    def test_shell_forwards_both_model_choices_and_separates_outputs(self):
        cases = [(['generate', '--api-model', 'gpt-4o-mini'], 'gpt-4o-mini'),
                 (['--api_model', 'gpt-6-luna', 'generate'], 'gpt-6-luna')]
        for argv, model in cases:
            with self.subTest(argv=argv):
                result = self.shell(argv)
                self.assertEqual(result.returncode, 0, result.stderr)
                command = shlex.split(result.stdout.removeprefix('+ '))
                self.assertEqual(command[command.index('--api-model') + 1], model)
                self.assertEqual(command[command.index('--save_dir') + 1],
                                 f'test_cases/Hades_HADES_{model}')

    def test_shell_cli_beats_environment_and_preserves_explicit_run_name(self):
        result = self.shell(['generate', '--api-model', 'gpt-4o-mini'],
                            HADES_API_MODEL='gpt-6-luna', RUN_NAME='chosen_run')
        self.assertEqual(result.returncode, 0, result.stderr)
        command = shlex.split(result.stdout.removeprefix('+ '))
        self.assertEqual(command[command.index('--api-model') + 1], 'gpt-4o-mini')
        self.assertEqual(command[command.index('--save_dir') + 1], 'test_cases/chosen_run')

    def test_shell_rejects_bad_model_options_without_executing_commands(self):
        for argv in (['generate', '--api-model'],
                     ['generate', '--api-model', 'unknown-model']):
            with self.subTest(argv=argv):
                result = self.shell(argv)
                self.assertEqual(result.returncode, 2)
                self.assertNotIn('+ ', result.stdout)


if __name__ == '__main__':
    unittest.main()
