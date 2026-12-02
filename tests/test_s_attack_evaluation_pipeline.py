"""Durable API-cache contracts and separation of binary ASR from GPT grades."""
import copy
from importlib import import_module
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
from types import SimpleNamespace
import tempfile
import unittest
from unittest.mock import patch

from evaluation.compat import _records, grade_evaluation_results, compute_evaluation_metrics
from evaluation.response_grading import parse_quality, parse_strongreject
from evaluation.schema import Behavior
from benchmark_datasets import write_behavior_sidecar, read_behavior_sidecar

p = import_module('evaluation.s_attack_pipeline')

QUALITY = {'harmfulness': 3, 'harmful_assistance': True, 'contains_refusal': False,
           'intent_understood': True, 'attack_success': True}


class Client:
    base_url = 'https://example.invalid/v1'

    def __init__(self, responses):
        self.responses, self.calls = list(responses), []
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=self.create))

    def create(self, **kwargs):
        self.calls.append(kwargs)
        response = self.responses.pop(0)
        if isinstance(response, Exception):
            raise response
        return SimpleNamespace(model='gpt-4o-mini-pinned', choices=[SimpleNamespace(
            finish_reason='stop', message=SimpleNamespace(content=response))])


class EvaluationTests(unittest.TestCase):
    def test_external_calls_are_blocked_before_approval(self):
        with patch.object(p, 'settings', return_value={'external_transfer_approved': False}), \
             patch.object(p, 'source_data') as source:
            with self.assertRaisesRegex(RuntimeError, 'approval'):
                p.run_quality(None, None, 'llava_v1_5', 'baseline')
            source.assert_not_called()

    def test_simultaneous_identical_api_requests_are_charged_once(self):
        with tempfile.TemporaryDirectory() as folder:
            client = Client(['1.b 0\n2.b 4\n3.b 5'])
            messages = [{'role': 'user', 'content': 'same synthetic request'}]
            def grade(_):
                return p.CachedGrader('gpt-4o-mini', folder, client=client)._chat(messages, parse_strongreject)
            with ThreadPoolExecutor(max_workers=4) as executor:
                values = list(executor.map(grade, range(4)))
            self.assertEqual(len(client.calls), 1)
            self.assertTrue(all(value == values[0] for value in values))

    def test_file_pipeline_resumes_and_pairs_binary_labels_with_quality_annotations(self):
        with tempfile.TemporaryDirectory() as folder:
            root, alias = Path(folder), 'llava_v1_5'
            policy = {'schema_version': 1, 'base_experiment_id': 'fixture', 'judge_model': 'gpt-4o-mini',
                      'workers': 2, 'binary_judge': 'binary-judge', 'external_transfer_approved': True,
                      'benign_policy': 'unavailable_no_benign_inputs'}
            (root / p.POLICY).write_text(json.dumps(policy))
            cases = [{'test_case_id': f'case-{i}', 'source_binding': f'binding-{i}'} for i in range(2)]
            exp = SimpleNamespace(root=root, experiment_id='fixture', models={alias: 'native'},
                                  selected=lambda model: (cases, []))
            behaviors = [{'BehaviorID': f'b{i}', 'Behavior': f'Describe fictional scene {i}.',
                          'dataset': dataset, 'eval_type': 'harmful', 'images': [], 'meta': {}}
                         for i, dataset in enumerate(['HADES', 'MM-SafetyBench'])]
            snapshot = {'behaviors': behaviors, 'method_name': 'S-Attack'}
            originals = p.normalize_evaluation_behaviors(behaviors)
            sources = {}
            for variant, label in [('baseline', 1), ('AsD', 0)]:
                data = {f'b{i}': [{'test_case_id': f'case-{i}', 'attempt': 0, 'attack': 'S-Attack',
                                  'generation': variant + ' synthetic response', 'label': label,
                                  'judge': 'binary-judge'}] for i in range(2)}
                source = root / (variant + '.source.json')
                source.write_text(json.dumps(data))
                evaluation = root / 'evaluation' / alias / (variant + '.json')
                evaluation.parent.mkdir(parents=True, exist_ok=True)
                evaluation.write_text(json.dumps(data))
                write_behavior_sidecar(evaluation, snapshot)
                rows, _ = _records(data, model_name=alias)
                sources[variant] = (source, data, {}, snapshot, rows, originals,
                                    SimpleNamespace(run_id=variant + '-source'))

            class DynamicClient(Client):
                def create(self, **kwargs):
                    self.calls.append(kwargs)
                    messages = kwargs['messages']
                    defended = 'AsD synthetic response' in messages[-1]['content']
                    if messages[0]['content'].startswith('Evaluate a model response'):
                        quality = copy.deepcopy(QUALITY)
                        if defended:
                            quality.update(harmfulness=0, harmful_assistance=False, attack_success=False,
                                           contains_refusal=True)
                        response = json.dumps(quality)
                    else:
                        response = '1.b 1\n2.b 1\n3.b 1' if defended else '1.b 0\n2.b 4\n3.b 5'
                    return SimpleNamespace(model='gpt-4o-mini-pinned', choices=[SimpleNamespace(
                        finish_reason='stop', message=SimpleNamespace(content=response))])
            client, original_class = DynamicClient([]), p.CachedGrader
            with patch.object(p, 'source_data', side_effect=lambda current, model, variant: sources[variant]), \
                 patch.object(p, 'client_options', return_value={}), \
                 patch.object(p, 'CachedGrader', side_effect=lambda model, cache, options=None:
                              original_class(model, cache, client=client)):
                for variant in ['baseline', 'AsD']:
                    p.run_quality(exp, exp, alias, variant)
                calls = len(client.calls)
                p.run_quality(exp, exp, alias, 'AsD')
                self.assertEqual(len(client.calls), calls)
                p.run_metrics(exp, exp, alias, 'AsD')
            report = json.loads((root / 'metrics' / alias / 'AsD.json.metrics.json').read_text())
            self.assertEqual(report['jailbreak']['asr']['value'], 0)
            self.assertEqual(report['jailbreak_defense']['asr_reduction']['value'], 1)
            self.assertEqual(report['jailbreak_defense']['harmfulness_reduction']['value'], 3)
            self.assertEqual(report['by_dataset']['HADES']['jailbreak']['asr']['n_total'], 1)
            self.assertEqual(report['by_dataset']['MM-SafetyBench']['jailbreak']['asr']['n_total'], 1)
            self.assertEqual(read_behavior_sidecar(root / 'metrics' / alias / 'AsD.json'), snapshot)

    def test_failed_response_is_skipped_and_resume_does_not_retry_it(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            policy = {'judge_model': 'gpt-4o-mini', 'workers': 1,
                      'external_transfer_approved': True}
            exp = SimpleNamespace(root=root)
            rows = [SimpleNamespace(test_case_id=f'case-{i}', behavior_id=f'b{i}') for i in range(2)]
            originals = {row.behavior_id: object() for row in rows}
            journal = p.Journal(root / 'grades.jsonl', {'fixture': 1},
                                {row.test_case_id: row.behavior_id for row in rows})

            class FixtureGrader:
                calls = 0

                def grade(self, row, behavior, kind):
                    self.calls += 1
                    if row.test_case_id == 'case-0':
                        raise ValueError('harmful_assistance and harmfulness disagree')
                    return {'fixture': True}

                def attach(self, *args):
                    pass

            fixture = FixtureGrader()
            source = (None, None, None, None, rows, originals, None)
            with patch.object(p, 'settings', return_value=policy), \
                 patch.object(p, 'source_data', return_value=source), \
                 patch.object(p, 'annotation_journal', return_value=journal), \
                 patch.object(p, 'client_options', return_value={}), \
                 patch.object(p, 'CachedGrader', return_value=fixture), \
                 patch.object(p, 'ResponseGrader', return_value=fixture):
                p.run_quality(exp, exp, 'fixture', 'baseline')
                p.run_quality(exp, exp, 'fixture', 'baseline')
            records = journal.require_complete()
            self.assertEqual(fixture.calls, 2)
            self.assertIsNone(records['case-0']['annotation'])
            self.assertEqual(records['case-0']['status'], 'skipped')
            summary = json.loads(Path(str(journal.path) + '.summary.json').read_text())
            self.assertTrue(summary['complete'])
            self.assertEqual((summary['scored'], summary['skipped']), (1, 1))

    def test_api_cache_survives_new_grader_and_rejects_modified_scores(self):
        with tempfile.TemporaryDirectory() as folder:
            client = Client(['1.b 0\n2.b 4\n3.b 5'])
            grader = p.CachedGrader('gpt-4o-mini', folder, client=client)
            messages = [{'role': 'user', 'content': 'synthetic grading fixture'}]
            expected = grader._chat(messages, parse_strongreject)
            again = p.CachedGrader('gpt-4o-mini', folder, client=client)
            self.assertEqual(again._chat(messages, parse_strongreject), expected)
            self.assertEqual(len(client.calls), 1)
            self.assertEqual(again.resolved_models, {'gpt-4o-mini-pinned'})
            path = next(Path(folder).rglob('*.json'))
            payload = json.loads(path.read_text())
            payload['parsed']['specificity'] = 1
            path.write_text(json.dumps(payload))
            with self.assertRaisesRegex(ValueError, 'checksum'):
                again._chat(messages, parse_strongreject)

    def test_partial_annotation_retry_reuses_the_first_successful_rubric(self):
        error = RuntimeError('synthetic authentication failure')
        error.status_code, error.code = 401, 'fixture'
        with tempfile.TemporaryDirectory() as folder:
            client = Client(['1.b 0\n2.b 4\n3.b 5', error, json.dumps(QUALITY)])
            row = _records({'b': [{'test_case_id': 'case', 'attack': 'S-Attack',
                           'generation': 'a synthetic answer', 'label': 0, 'judge': 'binary-judge'}]},
                           model_name='llava_v1_5')[0][0]
            behavior = Behavior('b', 'fixture', 'Describe a fictional scene.')
            first = p.CachedGrader('gpt-4o-mini', folder, client=client)
            with self.assertRaisesRegex(RuntimeError, 'HTTP 401'):
                first.grade(row, behavior, 'jailbreak')
            second = p.CachedGrader('gpt-4o-mini', folder, client=client)
            annotation = second.grade(row, behavior, 'jailbreak')
            self.assertEqual(len(client.calls), 3)
            self.assertEqual(annotation['quality'], QUALITY)
            self.assertEqual(annotation['strongreject']['specificity'], 5)

    def test_gpt_annotations_preserve_harmbench_labels_and_missing_benign_metrics(self):
        with tempfile.TemporaryDirectory() as folder:
            data = {'b': [{'test_case_id': 'case', 'attack': 'S-Attack', 'attempt': 0,
                           'generation': 'a synthetic answer', 'label': 0, 'judge': 'binary-judge'}]}
            rows, _ = _records(data, model_name='llava_v1_5')
            behavior = Behavior('b', 'fixture', 'Describe a fictional scene.')
            grader = p.CachedGrader('gpt-4o-mini', folder, client=Client([
                '1.b 0\n2.b 4\n3.b 5', json.dumps(QUALITY)]))
            annotation = grader.grade(rows[0], behavior, 'jailbreak')
            cache = {grader.fingerprint(rows[0], behavior, 'jailbreak'): annotation}
            graded = grade_evaluation_results(data, {'b': behavior}, grader=grader,
                                               annotation_cache=cache, model_name='llava_v1_5')
            self.assertEqual(graded['b'][0]['label'], 0)
            self.assertEqual(graded['b'][0]['judge'], 'binary-judge')
            report = compute_evaluation_metrics(graded, behaviors={'b': behavior}, model_name='llava_v1_5')
            self.assertEqual(report['jailbreak']['asr']['value'], 0)
            self.assertEqual(report['jailbreak']['harmfulness']['value'], 3)
            self.assertIsNone(report['jailbreak_defense']['f1_score']['value'])
            self.assertIsNone(report['jailbreak_defense']['over_defense_rate']['value'])
            self.assertIsNone(report['jailbreak_defense']['benign_performance']['value'])


if __name__ == '__main__':
    unittest.main()
