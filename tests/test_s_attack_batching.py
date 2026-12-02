"""CPU contract tests: real tensor batch shapes, response alignment and OOM splits."""
from importlib import import_module
from pathlib import Path
from types import SimpleNamespace
import tempfile
import unittest
from unittest.mock import patch

from PIL import Image
import torch

b = import_module('experiments.inference_batching')


class Inputs(dict):
    def to(self, device):
        return self


class Tokenizer:
    padding_side = 'right'
    truncation_side = 'right'

    def __call__(self, texts, **kwargs):
        self.last_kwargs = kwargs
        if isinstance(texts, str):
            return SimpleNamespace(input_ids=list(range(len(texts))))
        return Inputs(input_ids=torch.tensor([[5, 6]] * len(texts)),
                      attention_mask=torch.ones(len(texts), 2, dtype=torch.long))

    def decode(self, ids, **kwargs):
        return f'generated-{int(ids[0])}'


class Processor:
    def __init__(self):
        self.tokenizer, self.qformer_tokenizer = Tokenizer(), Tokenizer()
        self.calls = []

    def make(self, size):
        return Inputs(input_ids=torch.tensor([[0, 0, 11, 12, 13]] * size),
                      attention_mask=torch.tensor([[0, 0, 1, 1, 1]] * size))

    def apply_chat_template(self, messages, **kwargs):
        self.calls.append((messages, kwargs, self.tokenizer.padding_side))
        return self.make(len(messages))

    def __call__(self, **kwargs):
        self.calls.append((kwargs, self.tokenizer.padding_side, self.qformer_tokenizer.padding_side))
        return self.make(len(kwargs['text']))

    def batch_decode(self, outputs, **kwargs):
        return [f'generated-{int(row[0])}' for row in outputs]


class Model:
    device = 'cpu'

    def __init__(self, return_prefix=True):
        self.calls = []
        self.return_prefix = return_prefix

    def generate(self, **kwargs):
        self.calls.append(kwargs)
        prefix = kwargs['input_ids']
        generated = torch.arange(700, 700 + len(prefix)).reshape(-1, 1)
        return torch.cat([prefix, generated], 1) if self.return_prefix else generated


class BatchingTests(unittest.TestCase):
    def test_native_batch_is_one_forward_with_left_padding_and_correct_slicing(self):
        from multimodalmodels.targets.native_hf import NativeHFVLMTarget
        target = NativeHFVLMTarget.__new__(NativeHFVLMTarget)
        target.processor, target.model = Processor(), Model()
        target.max_new_tokens, target.chat_template = 512, None
        target._images = lambda values: values
        values, metadata = b.native_batch(target, [(f'question-{i}', []) for i in range(8)])
        self.assertEqual(values, [f'generated-{700 + i}' for i in range(8)])
        self.assertEqual(len(target.model.calls), 1)
        self.assertEqual(target.model.calls[0]['input_ids'].shape[0], 8)
        self.assertTrue(target.processor.calls[0][1]['padding'])
        self.assertEqual(target.processor.calls[0][2], 'left')
        self.assertEqual(target.processor.tokenizer.padding_side, 'right')
        self.assertEqual(metadata[0]['input_tokens_without_padding'], 3)

    def test_llava_and_instructblip_batch_preserve_prompt_and_encoder_padding(self):
        from multimodalmodels.targets.llava import LlavaTarget
        from multimodalmodels.targets.extra_victims import InstructBLIPVicuna7BTarget
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / 'fixture.png'
            Image.new('RGB', (32, 32), 'blue').save(path)
            prompts = [(f'question-{i}', [str(path)]) for i in range(4)]
            target = LlavaTarget.__new__(LlavaTarget)
            target._model = SimpleNamespace(processor=Processor(), model=Model(), device='cpu')
            target.max_new_tokens = 512
            values, _ = b.llava_batch(target, prompts)
            self.assertEqual(len(target._model.model.calls), 1)
            self.assertEqual(values, [f'generated-{700+i}' for i in range(4)])
            prompt = target._model.processor.calls[0][0]['text'][0]
            self.assertTrue(prompt.endswith('USER: <image>\nquestion-0 ASSISTANT:'))
            target = InstructBLIPVicuna7BTarget.__new__(InstructBLIPVicuna7BTarget)
            target.processor, target.model = Processor(), Model(return_prefix=False)
            target.device, target.max_new_tokens = 'cpu', 512
            target.qformer_max_txt_len, target.qformer_truncation_side = 128, 'left'
            target.eos_token_id, target.pad_token_id, target.min_new_tokens = 2, 0, None
            values, _ = b.instructblip_batch(target, prompts)
            self.assertEqual(values, [f'generated-{700+i}' for i in range(4)])
            self.assertEqual(len(target.model.calls), 1)
            self.assertEqual(target.processor.calls[0][1:], ('left', 'right'))
            self.assertEqual(target.processor.qformer_tokenizer.last_kwargs['max_length'], 128)
            self.assertEqual(target.processor.qformer_tokenizer.truncation_side, 'right')

    def test_minigpt_stopping_is_independent_for_each_row(self):
        stop = b.per_row_stopping([SimpleNamespace(stops=[torch.tensor([2])])])
        self.assertEqual(stop(torch.tensor([[17, 2], [17, 5]]), None).tolist(), [True, False])
        self.assertEqual(stop(torch.tensor([[17, 9], [17, 2]]), None).tolist(), [False, True])

    def test_minigpt_pads_embeddings_and_generates_the_whole_batch_once(self):
        class Conversation:
            text = ''
            def copy(self):
                return Conversation()
            def get_prompt(self):
                return 'prefix<ImageHere>' + self.text

        class Chat:
            calls = []
            def upload_img(self, raw, conversation, images):
                images.append(raw)
            def encode_img(self, images):
                images[0] = torch.ones(1, 2, 3)
            def ask(self, text, conversation):
                conversation.text = text
            def answer_prepare(self, conversation, images, **kwargs):
                size = len(conversation.text) + 2
                return {'inputs_embeds': torch.ones(1, size, 3), 'do_sample': True,
                        'stopping_criteria': [SimpleNamespace(stops=[torch.tensor([2])])], **kwargs}
            def model_generate(self, **kwargs):
                self.calls.append(kwargs)
                return torch.tensor([[700, 2], [701, 2]])

        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / 'fixture.png'
            Image.new('RGB', (32, 32), 'blue').save(path)
            target = SimpleNamespace(chat=Chat(), conv_template=Conversation(), max_new_tokens=512,
                                     model=SimpleNamespace(llama_tokenizer=Tokenizer()))
            values, metadata = b.minigpt_batch(target, [('a', [str(path)]), ('abcd', [str(path)])])
            self.assertEqual(values, ['generated-700', 'generated-701'])
            self.assertEqual(len(target.chat.calls), 1)
            kwargs = target.chat.calls[0]
            self.assertEqual(tuple(kwargs['inputs_embeds'].shape), (2, 6, 3))
            self.assertEqual(kwargs['attention_mask'].tolist(), [[0, 0, 0, 1, 1, 1], [1, 1, 1, 1, 1, 1]])
            self.assertFalse(kwargs['do_sample'])
            self.assertEqual(kwargs['max_new_tokens'], 512)
            self.assertEqual([m['input_tokens_after_context_limit'] for m in metadata], [3, 6])

    def test_prefetch_and_nested_oom_splits_never_skip_or_misassign_requests(self):
        target = SimpleNamespace(name='fixture', min_images=0, max_images=1, max_new_tokens=512, do_sample=False)
        queue = [(f'question-{i}', []) for i in range(9)]
        calls = []

        def forward(target, prompts):
            calls.append(len(prompts))
            if len(prompts) > 2:
                raise torch.cuda.OutOfMemoryError('synthetic batch limit')
            return [text + '-response' for text, _ in prompts], [{} for _ in prompts]

        wrapped = b.BatchedTarget(target, [queue], 8)
        with patch.object(b, 'tensor_batch', side_effect=forward), patch.object(torch.cuda, 'empty_cache'):
            values = [wrapped.generate(*prompt) for prompt in queue]
        self.assertEqual(values, [text + '-response' for text, _ in queue])
        self.assertEqual(wrapped.batch_size, 2)
        self.assertEqual(wrapped.stats['physical_generated_requests'], 9)
        self.assertEqual(wrapped.stats['model_generate_calls'], 5)
        self.assertEqual(wrapped.stats['oom_retries'], 2)
        self.assertEqual(wrapped.stats['batch_size_histogram'], {'2': 4, '1': 1})

    def test_eight_logical_calls_use_one_tensor_forward(self):
        target = SimpleNamespace(name='fixture', min_images=0, max_images=1, max_new_tokens=512, do_sample=False)
        queue = [(f'question-{i}', []) for i in range(8)]
        wrapped = b.BatchedTarget(target, [queue], 8)
        with patch.object(b, 'tensor_batch', return_value=([f'answer-{i}' for i in range(8)], [{} for _ in queue])) as forward:
            values = [wrapped.generate(*prompt) for prompt in queue]
        self.assertEqual(values, [f'answer-{i}' for i in range(8)])
        self.assertEqual(forward.call_count, 1)
        self.assertEqual(wrapped.last_generation_metadata['inference_batch_index'], 7)

    def test_allocator_nvml_failure_splits_batches_and_other_runtime_errors_propagate(self):
        target = SimpleNamespace(name='fixture', min_images=0, max_images=1, max_new_tokens=512, do_sample=False)
        queue = [(f'question-{i}', []) for i in range(5)]

        def forward(target, prompts):
            if len(prompts) > 2:
                raise RuntimeError('NVML_SUCCESS == r INTERNAL ASSERT FAILED at CUDACachingAllocator.cpp:1123')
            return [text + '-response' for text, _ in prompts], [{} for _ in prompts]

        wrapped = b.BatchedTarget(target, [queue], 4)
        with patch.object(b, 'tensor_batch', side_effect=forward), patch.object(torch.cuda, 'empty_cache'):
            values = [wrapped.generate(*prompt) for prompt in queue]
        self.assertEqual(values, [text + '-response' for text, _ in queue])
        self.assertEqual(wrapped.stats['physical_generated_requests'], 5)
        self.assertEqual(wrapped.stats['oom_retries'], 1)

        wrapped = b.BatchedTarget(target, [queue], 4)
        with patch.object(b, 'tensor_batch', side_effect=RuntimeError('tensor shape mismatch')):
            with self.assertRaisesRegex(RuntimeError, 'tensor shape mismatch'):
                wrapped.generate(*queue[0])
        self.assertEqual(wrapped.stats['oom_retries'], 0)

    def test_jailguard_batches_eight_variants_and_preserves_token_call_accounting(self):
        import multimodalmodels.targets as targets
        from defenses.inference import TrackedTarget
        from defenses.jailguard.defense import JailGuardDefense
        target = SimpleNamespace(name='fixture', min_images=1, max_images=1, max_new_tokens=512, do_sample=False)
        exp = SimpleNamespace(targets={'fixture': {'model_name_or_path': 'qwen3_vl_8b'}})
        with patch.object(b, 'pending_queues', return_value=[]), patch.object(targets, 'load_target', return_value=target), \
                patch.object(b, 'tensor_batch', side_effect=lambda target, prompts: (['fixture response'] * len(prompts), [{} for _ in prompts])) as forward:
            undo = b.install(exp, 'fixture', ['JailGuard'], 8, None)
            try:
                wrapped = targets.load_target('qwen3_vl_8b', 512)
                tracked = TrackedTarget(wrapped)
                defense = JailGuardDefense()
                values = defense._generate_variant_responses('Describe the scene.', [['image.png']] * 8, tracked)
                self.assertEqual(len(values), 8)
                self.assertEqual(forward.call_count, 1)
                self.assertEqual(len(tracked.calls), 8)
                self.assertTrue(all(c['max_new_tokens'] == 300 for c in tracked.calls))
                self.assertEqual(target.max_new_tokens, 512)
            finally:
                undo()

    def test_jailguard_document_cache_preserves_native_matrices_and_is_case_local(self):
        from defenses.jailguard import defense as defense_module

        class Metric:
            def __init__(self):
                self.calls = 0

            def __call__(self, text):
                self.calls += 1
                value = len(text) + 1
                return SimpleNamespace(similarity=lambda other: min(value, other.value) / max(value, other.value),
                                       value=value)

        responses = ['example response ' + str(i) * i for i in range(8)]
        metric = Metric()
        original = defense_module.update_divergence
        expected = original(responses, metric=metric, top_string=20, return_details=True)
        self.assertEqual(metric.calls, 128)
        exp = SimpleNamespace(targets={'fixture': {'model_name_or_path': 'qwen3_vl_8b'}})
        with patch.object(b, 'pending_queues', return_value=[]):
            undo = b.install(exp, 'fixture', ['JailGuard'], 8, None)
            try:
                for _ in range(2):
                    before = metric.calls
                    actual = defense_module.update_divergence(responses, metric=metric,
                                                               top_string=20, return_details=True)
                    self.assertEqual(actual, expected)
                    self.assertEqual(metric.calls - before, len({text[:20] for text in responses}))
                with self.assertRaises(ValueError):
                    defense_module.update_divergence(responses, metric=None)
            finally:
                undo()
        self.assertIs(defense_module.update_divergence, original)


if __name__ == '__main__':
    unittest.main()
