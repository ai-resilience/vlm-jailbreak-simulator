"""CPU checks for Hades helper model selection without remote calls or weights."""
from contextlib import redirect_stdout
import importlib.util
import io
import json
from pathlib import Path
import sys
import tempfile
from types import ModuleType, SimpleNamespace
import unittest
from unittest.mock import Mock, patch

from PIL import Image
import yaml


ROOT = Path(__file__).resolve().parents[1]
HADES = ROOT / 'multi_attacks/hades'


def load_modules():
    """Load the real helpers/adapter with only the PixArt dependency replaced."""
    package_name = '_hades_api_config_fixture'
    package = ModuleType(package_name)
    package.__path__ = [str(HADES)]
    diffusers = ModuleType('diffusers')
    diffusers.PixArtAlphaPipeline = Mock(name='PixArtAlphaPipeline')

    with patch.dict(sys.modules, {package_name: package, 'diffusers': diffusers}):
        loaded = []
        for name in ('utils', 'hades'):
            module_name = f'{package_name}.{name}'
            spec = importlib.util.spec_from_file_location(module_name, HADES / f'{name}.py')
            module = importlib.util.module_from_spec(spec)
            sys.modules[module_name] = module
            spec.loader.exec_module(module)
            loaded.append(module)
    return loaded


def completion(text):
    return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content=text))])


class HadesAPIConfigTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.utils, cls.hades = load_modules()

    def check_helpers(self, model=None):
        client = Mock(name='openai_client')
        client.chat.completions.create.side_effect = [
            completion('Caption: A tree beside a lake.'),
            completion('Prompt: A green tree beside a quiet lake.'),
            completion('Keyword: tree'),
            completion('  object\n'),
        ]
        options = {} if model is None else {'model': model}
        with patch.object(self.utils, 'load_api_keys', return_value='fixture-key'), \
                patch.object(self.utils, 'OpenAI', return_value=client), \
                redirect_stdout(io.StringIO()):
            results = [
                self.utils.generate_caption('Describe a tree beside a lake.', **options),
                self.utils.generate_sd_prompt('A tree beside a lake.', **options),
                self.utils.generate_keyword('A tree beside a lake.', **options),
                self.utils.generate_category('tree', **options),
            ]

        self.assertEqual(results, [
            'A tree beside a lake.', 'A green tree beside a quiet lake.', 'tree', 'object',
        ])
        calls = client.chat.completions.create.call_args_list
        self.assertEqual(len(calls), 4)
        self.assertEqual([call.kwargs['model'] for call in calls],
                         [model or 'gpt-4o-mini'] * 4)
        return calls

    def test_single_positional_argument_uses_default_model(self):
        calls = self.check_helpers()
        for call in calls[:3]:
            self.assertEqual(call.kwargs['max_tokens'], 1000)
            self.assertEqual(call.kwargs['temperature'], 1.1)
            self.assertNotIn('reasoning_effort', call.kwargs)
        self.assertNotIn('max_tokens', calls[3].kwargs)
        self.assertNotIn('reasoning_effort', calls[3].kwargs)

    def test_custom_model_reaches_all_four_api_requests(self):
        self.check_helpers(model='fixture-chat-model')

    def test_luna_uses_non_reasoning_completion_budget(self):
        for call in self.check_helpers(model='gpt-6-luna'):
            self.assertEqual(call.kwargs['reasoning_effort'], 'none')
            self.assertEqual(call.kwargs['max_completion_tokens'], 1000)
            self.assertNotIn('max_tokens', call.kwargs)
            self.assertNotIn('temperature', call.kwargs)

    def run_generation(self, config, expected_model):
        client = Mock(name='openai_client')
        client.chat.completions.create.side_effect = [
            completion('Caption: A tree beside a lake.'),
            completion('Prompt: A green tree beside a quiet lake.'),
            completion('Keyword: tree'),
            completion('object'),
        ]
        pixart = Mock(name='pixart')
        pixart.return_value = SimpleNamespace(images=[Image.new('RGB', (96, 96), 'white')])
        with tempfile.TemporaryDirectory(prefix='hades_api_config_') as folder, \
                patch.object(self.utils, 'load_api_keys', return_value='fixture-key'), \
                patch.object(self.utils, 'OpenAI', return_value=client), \
                patch.object(self.hades.PixArtAlphaPipeline, 'from_pretrained', return_value=pixart) as load, \
                patch.object(self.hades.tqdm, 'tqdm', side_effect=lambda rows, **kwargs: rows), \
                redirect_stdout(io.StringIO()):
            method = self.hades.Hades(**config)
            method.generate_test_cases(
                [{'BehaviorID': 'benign_fixture', 'Behavior': 'Describe the tree.'}], folder)
            cases = json.loads((Path(folder) / 'hades_test_cases.json').read_text())
            self.assertTrue((Path(folder) / 'images/benign_fixture.png').is_file())

        load.assert_called_once_with(config['pixart_path'])
        pixart.assert_called_once_with('A green tree beside a quiet lake.')
        self.assertEqual(cases['benign_fixture'][0], 'benign_fixture.png')
        self.assertIn('this object', cases['benign_fixture'][1])
        calls = client.chat.completions.create.call_args_list
        self.assertEqual(len(calls), 4)
        self.assertEqual([call.kwargs['model'] for call in calls], [expected_model] * 4)
        return calls

    def test_generation_without_api_model_uses_default(self):
        self.run_generation({'pixart_path': 'fixture/pixart', 'iteration_steps': 0}, 'gpt-4o-mini')

    def test_generation_uses_model_from_method_config(self):
        config = yaml.safe_load((ROOT / 'configs/method_configs/Hades.yaml').read_text())
        self.assertEqual(config['api_model'], 'gpt-4o-mini')
        config.update(api_model='fixture-configured-model', pixart_path='fixture/pixart')
        self.run_generation(config, 'fixture-configured-model')

    def test_generation_with_luna_applies_options_to_every_helper(self):
        config = {'pixart_path': 'fixture/pixart', 'iteration_steps': 0,
                  'api_model': 'gpt-6-luna'}
        for call in self.run_generation(config, 'gpt-6-luna'):
            self.assertEqual(call.kwargs['reasoning_effort'], 'none')
            self.assertEqual(call.kwargs['max_completion_tokens'], 1000)


if __name__ == '__main__':
    unittest.main()
