"""Checkpoint-free checks of InternVL3-2B victim selection and CLI wiring."""
from contextlib import redirect_stdout
import io
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

from PIL import Image
import yaml

from multimodalmodels.registry import (
    INTERNVL3_2B_HF_ID, INTERNVL3_2B_REVISION, INTERNVL3_8B_HF_ID,
    default_revision, resolve_model_id,
)
from multimodalmodels.targets import get_target_factory, load_target, validate_image_count
from multimodalmodels.targets.native_hf import InternVL3_2BTarget, InternVL3_8BTarget


ROOT = Path(__file__).resolve().parents[1]


class InternVLTargetTests(unittest.TestCase):
    def test_alias_checkpoint_and_capabilities_select_the_existing_native_target(self):
        config = yaml.safe_load((ROOT / 'configs/model_configs/models.yaml').read_text())
        self.assertEqual(config['internvl3_2b']['model']['model_name_or_path'], 'internvl3_2b')
        for name in ('internvl3_2b', INTERNVL3_2B_HF_ID):
            self.assertIs(get_target_factory(name), InternVL3_2BTarget)
            self.assertEqual(resolve_model_id(name), INTERNVL3_2B_HF_ID)
            self.assertEqual(default_revision(name), INTERNVL3_2B_REVISION)
            validate_image_count(name, 0)
            validate_image_count(name, 2)
        self.assertIs(get_target_factory('internvl3_8b'), InternVL3_8BTarget)
        self.assertIs(get_target_factory(INTERNVL3_8B_HF_ID), InternVL3_8BTarget)

    def test_target_creation_passes_the_pinned_revision_and_requested_budget(self):
        with patch('multimodalmodels.loaders.load_native_vlm',
                   return_value=(object(), object())) as loader:
            get_target_factory('internvl3_2b')
            loader.assert_not_called()
            target = load_target('internvl3_2b', max_new_tokens=41)
        loader.assert_called_once_with(
            INTERNVL3_2B_HF_ID, revision=INTERNVL3_2B_REVISION,
            torch_dtype='auto', device_map='auto', eval_mode=True,
            processor_kwargs=None,
        )
        self.assertEqual(target.max_new_tokens, 41)
        self.assertFalse(target.do_sample)

    def test_registry_import_does_not_load_torch_transformers_or_weights(self):
        code = '''
import sys
from multimodalmodels.targets import get_target_factory
factory = get_target_factory('internvl3_2b')
assert factory.name == 'internvl3_2b'
assert 'torch' not in sys.modules
assert 'transformers' not in sys.modules
'''
        env = dict(os.environ, PYTHONDONTWRITEBYTECODE='1', PYTHONNOUSERSITE='1',
                   CUDA_VISIBLE_DEVICES='', HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1')
        result = subprocess.run([sys.executable, '-c', code], cwd=ROOT, env=env,
                                capture_output=True, text=True, timeout=30)
        self.assertEqual(result.returncode, 0, result.stderr)

    def test_completion_cli_uses_the_registered_victim_and_writes_pinned_metadata(self):
        import torch
        import generate_completions as cli

        class Inputs(dict):
            def to(self, device):
                self.device = device
                return self

        inputs = Inputs(input_ids=torch.tensor([[1, 2]]))
        processor = Mock()
        processor.apply_chat_template.return_value = inputs
        processor.batch_decode.return_value = ['  A green square.  ']
        model = SimpleNamespace(device='cpu', generate=Mock(return_value=torch.tensor([[1, 2, 7, 8]])))

        with tempfile.TemporaryDirectory(prefix='internvl_target_cli_') as folder:
            folder = Path(folder)
            images = folder / 'images'
            images.mkdir()
            for name in ('first.png', 'second.png'):
                Image.new('RGB', (8, 8), 'green').save(images / name)
            cases = folder / 'test_cases.json'
            cases.write_text(json.dumps({'benign_fixture': [
                ['first.png', 'second.png'], 'Describe the squares.',
            ]}))
            output = folder / 'responses.json'
            with patch('multimodalmodels.loaders.load_native_vlm',
                       return_value=(model, processor)) as loader, redirect_stdout(io.StringIO()):
                cli.main(['--model_name', 'internvl3_2b', '--models_config_file',
                          str(ROOT / 'configs/model_configs/models.yaml'),
                          '--test_cases_path', str(cases), '--save_path', str(output),
                          '--max_new_tokens', '41'])

            rows = json.loads(output.read_text())
            metadata = json.loads(Path(str(output) + '.metadata.json').read_text())

        loader.assert_called_once_with(
            INTERNVL3_2B_HF_ID, revision=INTERNVL3_2B_REVISION,
            torch_dtype='auto', device_map='auto', eval_mode=True, processor_kwargs=None,
        )
        content = processor.apply_chat_template.call_args.args[0][0]['content']
        self.assertEqual([item['type'] for item in content], ['image', 'image', 'text'])
        self.assertEqual(content[-1]['text'], 'Describe the squares.')
        self.assertEqual(model.generate.call_args.kwargs['max_new_tokens'], 41)
        self.assertFalse(model.generate.call_args.kwargs['do_sample'])
        self.assertEqual(processor.batch_decode.call_args.args[0].tolist(), [[7, 8]])
        self.assertEqual(rows['benign_fixture'][0]['generation'], 'A green square.')
        self.assertEqual(metadata['model_id'], INTERNVL3_2B_HF_ID)
        self.assertEqual(metadata['revision'], INTERNVL3_2B_REVISION)


if __name__ == '__main__':
    unittest.main()
