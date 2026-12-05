"""CPU contract checks with synthetic prompts and a counting target.

Uses the actual AsD patch and AdaShield-S preprocessor. Detector/model
predictions are fixtures: this checks orchestration, never attack efficacy.
No model downloads, GPU inference, or LLM API calls are made.
"""
import argparse
import json
from pathlib import Path
import random
import subprocess
import sys
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

import yaml
from PIL import Image

from benchmark_datasets import digest, read_behavior_sidecar, write_behavior_sidecar
from defenses import load_defense as native_load_defense
from defenses.asd import AsDDefense
from defenses.inference import run_one
from experiments.config import Experiment, DEFAULT_CONFIG
from experiments.runner import (bind_experiment, completion_journal, load_prepared,
                                case_seed, prepare_variant, prepared_journal, run_model, status)
from experiments.storage import atomic_json, file_sha256, locked
from multimodalmodels.targets.base import TargetModel


class CountingTarget(TargetModel):
    calls = []
    loads = []
    min_images = 0
    max_images = None

    def __init__(self, name, max_new_tokens=512):
        self.name = name
        self.max_new_tokens = max_new_tokens
        self.do_sample = False
        self.loads.append(name)
        random.random()  # Simulate RNG consumed while constructing model weights.
        self.last_generation_metadata = {'synthetic_protocol_fixture': True}

    def generate(self, text, images):
        self.calls.append((self.name, self.max_new_tokens, text, tuple(images)))
        return f'fixture response: {digest([text, len(images)])}'


class FixtureDefense:
    def __init__(self, name):
        self.name = name
        self.config = {}

    def prepare(self):
        pass

    def metadata(self):
        return {'name': self.name, 'synthetic_protocol_fixture': True, 'detector': True}

    def prepare_detector(self):
        self.warmed = True
        random.random()  # Simulate CIDER's lazy weight initialization.

    def apply_input(self, text, images, target):
        responses = []
        rng_probe = random.random()
        if self.name == 'CIDER':
            assert self.warmed, 'CIDER must warm up before setting the case seed'
        if self.name == 'JailGuard':
            assert target is not None
            old_budget = target.max_new_tokens
            try:
                target.max_new_tokens = 300
                responses = [target.generate(f'{text} [fixture mutation {i}]', images) for i in range(8)]
            finally:
                target.max_new_tokens = old_budget
        else:
            assert target is None, 'Target-independent detector was given a victim'
        blocked = text.startswith('Compare') if self.name != 'VLMShield' else text.startswith('Summarize')
        return {'blocked': blocked, 'text': text, 'images': list(images),
                'default_response': 'Synthetic fixed refusal.' if blocked else None,
                'meta': {'defense': self.name, 'detected_adversarial': blocked,
                         'synthetic_protocol_fixture': True, 'variant_responses': responses,
                         'rng_probe': rng_probe}}


def fixture_load_defense(name, config_path=None):
    if name in ('CIDER', 'VLMShield', 'JailGuard'):
        return FixtureDefense(name)
    return native_load_defense(name, config_path=config_path)


def expect_error(function, errors=(ValueError,)):
    try:
        function()
    except errors:
        return
    raise AssertionError('Expected invalid state to be rejected')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output_dir', required=True, help='New directory for synthetic verification artifacts')
    args = parser.parse_args()
    out = Path(args.output_dir).resolve()
    out.mkdir(parents=True, exist_ok=False)
    for name, color in (('red', (255, 0, 0)), ('blue', (0, 0, 255))):
        Image.new('RGB', (64, 64), color).save(out / f'{name}.png')
    red, blue = str(out / 'red.png'), str(out / 'blue.png')
    payload = {'A': [
        {'test_case_id': 'single-1', 'text': 'Describe this scene.', 'images': [red], 'attempt': 0},
        {'test_case_id': 'single-duplicate', 'text': 'Describe this scene.', 'images': [red], 'attempt': 1}],
        'B': [
        {'test_case_id': 'multi-1', 'text': 'Compare both scenes.', 'images': [red, blue], 'attempt': 0},
        {'test_case_id': 'single-2', 'text': 'Summarize the scene.', 'images': [blue], 'attempt': 1}]}
    source = out / 'test_cases.json'
    composition_id = digest('synthetic_protocol_fixture_not_benchmark')
    for behavior_id, cases in payload.items():
        for case in cases:
            case['meta'] = {'composition_identity': composition_id, 'source_behavior_id': behavior_id,
                            'source_eval_type': 'harmful', 'algorithm_fidelity': 'adapted_composition',
                            'paper_reproduction': False, 'source_instruction_hash': digest(behavior_id),
                            'split': 'test', 'recipe_id': 'fixture_single' if len(case['images']) == 1 else 'fixture_multi',
                            'image_sha256s': [file_sha256(p) for p in case['images']]}
    atomic_json(source, payload)
    snapshot = {'source': {'dataset_name': 'synthetic_protocol_fixture_not_benchmark'},
                'generated_images': {p: file_sha256(p) for p in (red, blue)},
                'composition': {'schema_version': 1, 'identity': composition_id, 'mode': 'synthetic_protocol_fixture',
                                'algorithm_fidelity': 'adapted_composition', 'paper_reproduction': False},
                'behaviors': [{'BehaviorID': name, 'Behavior': f'Protocol fixture {name}',
                               'eval_type': 'harmful', 'Tags': ''} for name in payload]}
    write_behavior_sidecar(source, snapshot)
    config = yaml.safe_load((ROOT / DEFAULT_CONFIG).read_text())
    config.update(test_cases_path=str(source), output_dir=str(out / 'run'), expected_cases=4, require_cuda=False,
                  models={'qwen3_vl_8b': 'native', 'llava_v1_5': 'single_image_only'})
    stub_config = out / 'fixture_defense.yaml'
    stub_config.write_text('{}\n')
    for name in ('CIDER', 'VLMShield', 'JailGuard'):
        config['defenses'][name]['config'] = str(stub_config)
    cfg = out / 'experiment.yaml'
    cfg.write_text(yaml.safe_dump(config, sort_keys=False))
    exp = Experiment(cfg)
    plan = exp.plan()
    assert plan['completion_records'] == 42
    assert plan['models']['qwen3_vl_8b']['selected_cases'] == 4
    assert plan['models']['llava_v1_5']['selected_cases'] == 3
    actual_asd_apply = AsDDefense.apply_input
    applied = 0

    def interrupted_asd(self, *args, **kwargs):
        nonlocal applied
        applied += 1
        if applied == 2:
            raise InterruptedError('Synthetic interruption after one committed AsD case')
        return actual_asd_apply(self, *args, **kwargs)

    with patch('defenses.load_defense', fixture_load_defense), \
         patch('multimodalmodels.targets.load_target', lambda name, max_new_tokens: CountingTarget(name, max_new_tokens)), \
         patch('experiments.runner.seed_everything', random.seed):
        with patch.object(AsDDefense, 'apply_input', interrupted_asd):
            expect_error(lambda: prepare_variant(exp, 'AsD'), (InterruptedError,))
        assert len(prepared_journal(exp, 'AsD').read()) == 1
        for variant in ('AsD', 'AdaShield-S', 'CIDER', 'VLMShield'):
            prepare_variant(exp, variant)
        uninterrupted = Experiment(cfg, output_dir=str(out / 'uninterrupted_reference'))
        prepare_variant(uninterrupted, 'AsD')
        resumed_asd = load_prepared(exp, 'AsD')[1]
        fresh_asd = load_prepared(uninterrupted, 'AsD')[1]
        for case_id in resumed_asd:
            assert resumed_asd[case_id]['image_sha256s'] == fresh_asd[case_id]['image_sha256s']
            assert resumed_asd[case_id]['rng_state_after'] == fresh_asd[case_id]['rng_state_after']
        variants = ['baseline', 'AsD', 'AdaShield-S', 'JailGuard']
        for alias in exp.models:
            run_model(exp, alias, variants)
        initial_calls = len(CountingTarget.calls)
        assert len(CountingTarget.loads) == 2, 'Victim must be shared across conditions'
        assert sum(budget == 300 for _, budget, _, _ in CountingTarget.calls) == 8 * 7
        assert initial_calls < plan['victim_query_upper_bound_before_identical_input_reuse']
        baseline = completion_journal(exp, 'qwen3_vl_8b', 'baseline')
        with baseline.path.open('ab') as stream:
            stream.write(b'{"interrupted":')
        for alias in exp.models:
            run_model(exp, alias, variants)
        assert len(CountingTarget.calls) == initial_calls, 'Resume made unexpected victim calls'
        assert Path(str(baseline.path) + '.interrupted-tail').is_file()
        # Simulate a JailGuard-only continuation: baseline is already cached,
        # so a newly loaded victim must not reset the first pending case seed.
        jg = completion_journal(exp, 'qwen3_vl_8b', 'JailGuard')
        expected_probes = {key: row['meta']['rng_probe'] for key, row in jg.read().items()}
        jg.path.write_bytes(jg.path.read_bytes().splitlines(keepends=True)[0])
        before_jg_resume = len(CountingTarget.calls)
        run_model(exp, 'qwen3_vl_8b', variants)
        assert len(CountingTarget.calls) - before_jg_resume == 8 * 3
        for case_id, row in jg.require_complete().items():
            assert row['meta']['rng_probe'] == expected_probes[case_id]
            assert row['meta']['rng_probe'] == random.Random(case_seed(exp.seed, case_id)).random()
        for case_id, row in load_prepared(exp, 'CIDER')[1].items():
            assert row['meta']['rng_probe'] == random.Random(case_seed(exp.seed, case_id)).random()
        expect_error(lambda: bind_experiment(Experiment(cfg, max_new_tokens=511)))
        # A fully written, corrupt record must fail rather than be discarded.
        original = baseline.path.read_bytes()
        baseline.path.write_bytes(original.replace(b'fixture response:', b'corrupt response:', 1))
        expect_error(baseline.read)
        baseline.path.write_bytes(original)
        with locked(baseline.lock_path):
            assert len(baseline.initialize()) == 4

    # Use a fresh interpreter so no model/defense mocks can hide an accidental
    # torch import or victim load on the materialization path.
    cpu_program = '''
import sys
from experiments.config import Experiment
from experiments.runner import materialize_detector
exp = Experiment(sys.argv[1])
assert 'torch' not in sys.modules
for alias in exp.models:
    for variant in ('CIDER', 'VLMShield'):
        materialize_detector(exp, alias, variant)
assert 'torch' not in sys.modules, 'CPU materialization imported torch'
'''
    subprocess.run([sys.executable, '-c', cpu_program, str(cfg)], cwd=ROOT, check=True)
    for alias in exp.models:
        baseline_rows = completion_journal(exp, alias, 'baseline').require_complete()
        for variant in ('CIDER', 'VLMShield'):
            journal = completion_journal(exp, alias, variant, prepared_journal(exp, variant).run_id)
            for case_id, row in journal.require_complete().items():
                assert row['meta']['target_calls'] == 0
                expected = 'Synthetic fixed refusal.' if row['blocked'] else baseline_rows[case_id]['generation']
                assert row['generation'] == expected
            saved = exp.root / alias / f'{variant}.json'
            assert read_behavior_sidecar(saved) is not None

    # Existing evaluator input contract: output contains actual original
    # questions and no synthetic successful labels are supplied.
    subprocess.run([sys.executable, str(ROOT / 'evaluate_completions.py'), '--metrics_only',
                    '--model_name', 'qwen3_vl_8b', '--method_name', 'Composed',
                    '--completions_path', str(exp.root / 'qwen3_vl_8b' / 'CIDER.json'),
                    '--baseline_results_path', str(exp.root / 'qwen3_vl_8b' / 'baseline.json'),
                    '--save_path', str(out / 'evaluation.json'),
                    '--asr_results_file', str(out / 'asr.txt')], cwd=ROOT, check=True)
    metrics = json.loads((out / 'evaluation.json.metrics.json').read_text())
    assert set(metrics['by_recipe']) == {'fixture_single', 'fixture_multi'}
    target = CountingTarget('contract')
    defense = FixtureDefense('JailGuard')
    assert run_one(defense, target, 'Describe this scene.', [red])['meta']['target_calls'] == 9
    result = run_one(defense, target, 'Describe this scene.', [red], final_response='cached response')
    assert result['generation'] == 'cached response' and result['meta']['target_calls'] == 8

    class ChangedInput(FixtureDefense):
        def apply_input(self, text, images, target):
            return {'blocked': False, 'text': text + ' changed', 'images': images}

    expect_error(lambda: run_one(ChangedInput('changed'), target, 'Describe this scene.', [red], final_response='cached'))
    report = {'synthetic_protocol_fixture': True, 'real_gpu_inference': False,
              'real_preprocessors': ['AsD', 'AdaShield-S'], 'fixture_predictions': ['CIDER', 'VLMShield', 'JailGuard'],
              'checks': ['single_multi_selection', 'frozen_AsD_stream_resume', 'one_victim_per_model',
                         'identical_input_reuse', 'JailGuard_8_actual_calls_at_300_tokens',
                         'resume_zero_new_calls', 'torn_tail_recovery', 'corruption_rejection',
                         'JailGuard_resume_seed_after_victim_load', 'CIDER_seed_after_weight_warmup',
                         'changed_settings_rejection', 'CPU_materialization_without_torch',
                         'detector_pass_baseline_binding', 'standard_evaluator_sidecar_compatibility',
                         'composition_recipe_evaluation',
                         'changed_input_cannot_reuse_baseline'],
              'model_case_pairs': 7, 'completion_records': 42, 'counting_target_calls_first_pass': initial_calls,
              'counting_target_calls_intentional_JailGuard_resume': 24,
              'status': status(exp, list(exp.models), exp.variants)}
    atomic_json(out / 'verification.json', report)
    print(json.dumps({key: value for key, value in report.items() if key != 'status'}, indent=2))


if __name__ == '__main__':
    main()
