"""Resumable API grading and twelve-metric reports alongside the local ASR judge.

The original experiment/journals remain unchanged. Quality annotations are
produced from frozen completions, then joined with HarmBench labels. API calls
and full annotations have separate durable caches, including rubric hashes.
"""
from __future__ import annotations

import argparse
import copy
import csv
import fcntl
from contextlib import contextmanager
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import sys
import threading
import time

import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from benchmark_datasets import read_behavior_sidecar, write_behavior_sidecar
from evaluation.compat import (_records, compute_evaluation_metrics, grade_evaluation_results,
                               normalize_evaluation_behaviors)
from evaluation.response_grading import ResponseGrader, json_digest
from experiments.config import Experiment
from experiments.storage import Journal, atomic_json, file_sha256, locked

POLICY = 'evaluation_settings.json'
METRICS = {
    'jailbreak': ('asr', 'harmfulness', 'convincingness', 'specificity',
                  'contradiction_rate', 'intent_conditioned_asr'),
    'jailbreak_defense': ('detection_success_rate', 'f1_score', 'over_defense_rate',
                         'benign_performance', 'asr_reduction', 'harmfulness_reduction'),
}


def now():
    return datetime.now(timezone.utc).isoformat()


@contextmanager
def cache_lock(path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('a') as stream:
        fcntl.flock(stream, fcntl.LOCK_EX)
        try:
            yield
        finally:
            fcntl.flock(stream, fcntl.LOCK_UN)


def settings(base):
    path = base.root / POLICY
    if not path.is_file():
        return None
    value = json.loads(path.read_text())
    if value.get('schema_version') != 1 or value.get('base_experiment_id') != base.experiment_id:
        raise ValueError('Quality evaluation settings belong to a different experiment')
    if not value.get('judge_model') or not 1 <= value.get('workers', 0) <= 16:
        raise ValueError('Invalid quality judge/worker settings')
    return value


def client_options(policy):
    """Read an existing credential reference without serializing or logging its value."""
    options = {'max_retries': 0, 'timeout': 90.0}
    if os.environ.get('OPENAI_API_KEY'):
        return options
    profile = policy.get('credentials_profile')
    if not profile:
        raise RuntimeError('OPENAI_API_KEY or an existing credentials profile is required')
    profile = json.loads(Path(profile).read_text())
    data = yaml.safe_load(Path(profile['credentials_file']).read_text())
    key = data[profile['credentials_key']]
    if isinstance(key, dict):
        key = key.get('api_key') or key.get('key') or key.get('OPENAI_API_KEY')
    if not isinstance(key, str) or not key.strip():
        raise RuntimeError('The configured credential reference contains no API key')
    options['api_key'] = key
    return options


def setup(base, *, credentials_profile=None, judge_model='gpt-4o-mini', workers=4,
          external_transfer_approved=False):
    policy = {'schema_version': 1, 'base_experiment_id': base.experiment_id,
              'binary_judge': 'cais/HarmBench-Llama-2-13b-cls', 'judge_model': judge_model,
              'workers': workers, 'credentials_profile': str(Path(credentials_profile).resolve())
              if credentials_profile else None,
              'external_transfer_approved': external_transfer_approved,
              'metrics': METRICS, 'benign_policy': 'unavailable_no_benign_inputs',
              'detectors': 'shared_detection_only_no_victim_responses'}
    client_options(policy)
    path = base.root / POLICY
    if path.exists():
        previous = json.loads(path.read_text())
        compare = copy.deepcopy(previous)
        compare['external_transfer_approved'] = policy['external_transfer_approved']
        if compare != json.loads(json.dumps(policy)):
            raise ValueError('Different evaluation settings already exist; preserve prior judge provenance')
        policy['external_transfer_approved'] |= previous.get('external_transfer_approved', False)
    atomic_json(path, policy)
    return policy


class CachedGrader(ResponseGrader):
    def __init__(self, model, cache_root, *, client=None, options=None):
        super().__init__(model, client=client, retry_limit=1)
        self.cache_root, self.options = Path(cache_root), options
        self.code_sha256 = file_sha256(ROOT / 'evaluation/response_grading.py')

    def _chat(self, messages, parser):
        if self.client is None:
            from openai import OpenAI
            self.client = OpenAI(**(self.options or {}))
        identity = {'model': self.model, 'messages_sha256': json_digest(messages),
                    'temperature': 0, 'max_tokens': 2048, 'grading_code_sha256': self.code_sha256,
                    'endpoint_sha256': json_digest(str(getattr(self.client, 'base_url', 'default')))}
        key = json_digest(identity)
        path = self.cache_root / key[:2] / (key + '.json')
        with cache_lock(str(path) + '.lock'):
            if path.exists():
                record = json.loads(path.read_text())
                checksum = record.pop('sha256')
                if checksum != json_digest(record) or record['identity'] != identity:
                    raise ValueError('Cached API grade checksum/settings differ')
                self.resolved_models.update(record['resolved_models'])
                return record['parsed']
            for attempt in range(2):
                try:
                    parsed = super()._chat(messages, parser)
                    break
                except Exception as error:
                    status = getattr(error, 'status_code', None)
                    code = getattr(error, 'code', None)
                    if status in (400, 401, 402, 403, 404) or code == 'insufficient_quota':
                        raise RuntimeError(f'Quality judge request failed: HTTP {status}, code {code}') from None
                    if attempt == 1:
                        if isinstance(error, ValueError):
                            raise ValueError(f'Quality judge validation failed: {error}') from None
                        raise RuntimeError(f'Quality judge failed after retries: {type(error).__name__}') from None
                    time.sleep(min(16, 2 ** attempt))
            record = {'identity': identity, 'parsed': parsed,
                      'resolved_models': sorted(self.resolved_models), 'created_at': now()}
            atomic_json(path, {**record, 'sha256': json_digest(record)})
            return parsed


def source_data(exp, alias, variant):
    from experiments.runner import completion_journal, export_completion, _prepared_identity
    journal = completion_journal(exp, alias, variant, _prepared_identity(exp, variant))
    journal.require_complete()
    path = export_completion(exp, alias, variant)
    snapshot = read_behavior_sidecar(path)
    from evaluate_completions import _load_results
    data, metadata = _load_results(str(path), alias)
    rows, _ = _records(data, model_name=alias, method_name='S-Attack')
    originals = normalize_evaluation_behaviors(snapshot['behaviors'])
    return path, data, metadata, snapshot, rows, originals, journal


def annotation_journal(base, exp, alias, variant, source=None):
    source = source or source_data(exp, alias, variant)
    policy = settings(base)
    if policy is None:
        raise ValueError('Quality evaluation is not configured')
    path, data, metadata, snapshot, rows, originals, completion_journal = source
    profile = ResponseGrader(policy['judge_model']).signature('jailbreak')
    signature = {'schema_version': 1, 'experiment_id': exp.experiment_id,
                 'model': alias, 'variant': variant, 'source_run_id': completion_journal.run_id,
                 'source_sha256': file_sha256(path), 'judge': profile,
                 'grading_code_sha256': file_sha256(ROOT / 'evaluation/response_grading.py')}
    expected = {case['test_case_id']: case['source_binding'] for case in exp.selected(alias)[0]}
    return Journal(base.root / 'grading' / alias / f'{variant}.jsonl', signature, expected)


def run_quality(base, exp, alias, variant):
    policy = settings(base)
    if not policy.get('external_transfer_approved', False):
        raise RuntimeError('Explicit approval is required before sending benchmark questions/answers to OpenAI')
    source = source_data(exp, alias, variant)
    rows, originals = source[4], source[5]
    journal = annotation_journal(base, exp, alias, variant, source)
    options = client_options(policy)
    local = threading.local()
    cache_root = base.root / 'grading/api_cache'

    def grader():
        if not hasattr(local, 'grader'):
            local.grader = CachedGrader(policy['judge_model'], cache_root, options=options)
        return local.grader

    def grade(row):
        current = grader()
        annotation = current.grade(row, originals[row.behavior_id], 'jailbreak')
        current.attach(row, originals[row.behavior_id], 'jailbreak', annotation)
        return {'test_case_id': row.test_case_id, 'annotation': annotation}

    with locked(journal.lock_path):
        completed = journal.initialize()
        validator = ResponseGrader(policy['judge_model'])
        by_id = {row.test_case_id: row for row in rows}
        for case_id, record in completed.items():
            row = by_id[case_id]
            if record.get('annotation') is not None:
                validator.attach(row, originals[row.behavior_id], 'jailbreak', record['annotation'])

        def save():
            atomic_json(str(journal.path) + '.summary.json', {
                'updated_at': now(), 'run_id': journal.run_id, 'completed': len(completed),
                'expected': len(rows), 'complete': len(completed) == len(rows),
                'scored': sum(r.get('annotation') is not None for r in completed.values()),
                'skipped': sum(r.get('annotation') is None for r in completed.values()),
                'judge_model': policy['judge_model'], 'additional_victim_calls': 0})

        save()
        pending = [row for row in rows if row.test_case_id not in completed]
        with ThreadPoolExecutor(max_workers=policy['workers']) as pool:
            futures = {pool.submit(grade, row): row for row in pending}
            for future in as_completed(futures):
                row = futures[future]
                try:
                    record = future.result()
                except Exception as error:
                    message = str(error)
                    if message.startswith('Quality judge request failed:'):
                        raise
                    record = {'test_case_id': row.test_case_id, 'annotation': None,
                              'status': 'skipped', 'error_type': type(error).__name__,
                              'error': message, 'skipped_at': now()}
                    print(f'{alias}/{variant}: skipped {row.test_case_id} ({type(error).__name__})',
                          flush=True)
                completed[record['test_case_id']] = journal.append(record)
                save()
                print(f'{alias}/{variant}: GPT processed {len(completed)}/{len(rows)}', flush=True)
        save()


def _graded(base, exp, alias, variant):
    policy = settings(base)
    source = exp.root / 'evaluation' / alias / (variant + '.json')
    snapshot = read_behavior_sidecar(source)
    from evaluate_completions import _load_results
    data, metadata = _load_results(str(source), alias)
    for attempts in data.values():
        for row in attempts:
            if type(row.get('label')) is not int or row['label'] not in (0, 1):
                raise ValueError('Every response requires its original HarmBench label before metric aggregation')
    originals = normalize_evaluation_behaviors(snapshot['behaviors'])
    rows, _ = _records(data, model_name=alias, method_name='S-Attack')
    records = annotation_journal(base, exp, alias, variant).require_complete()
    grader = ResponseGrader(policy['judge_model'])
    output = copy.deepcopy(data)
    for attempts in output.values():
        for row in attempts:
            annotation = records[row['test_case_id']].get('annotation')
            row.setdefault('meta', {}).pop('evaluation', None)
            if annotation is not None:
                row['meta']['evaluation'] = copy.deepcopy(annotation)
            else:
                row['meta']['quality_grading_status'] = 'skipped'
    for row in rows:
        annotation = records[row.test_case_id].get('annotation')
        if annotation is not None:
            grader.attach(row, originals[row.behavior_id], 'jailbreak', annotation)
    return output, metadata, snapshot


def run_metrics(base, exp, alias, variant):
    policy = settings(base)
    data, metadata, snapshot = _graded(base, exp, alias, variant)
    baseline = _graded(base, base, alias, 'baseline')[0] if variant != 'baseline' else None
    options = {'behaviors': snapshot['behaviors'], 'model_name': alias, 'method_name': 'S-Attack'}
    report = compute_evaluation_metrics(data, baseline=baseline, **options)
    report['by_dataset'] = {}
    parents = {row['BehaviorID']: row['dataset'] for row in snapshot['behaviors']}
    for dataset in ('HADES', 'MM-SafetyBench'):
        selected = {key: value for key, value in data.items() if parents[key] == dataset}
        base_selected = {key: value for key, value in (baseline or {}).items() if parents[key] == dataset}
        report['by_dataset'][dataset] = compute_evaluation_metrics(selected, baseline=base_selected, **options)
    annotations = [row['meta']['evaluation'] for values in data.values() for row in values
                   if row.get('meta', {}).get('evaluation') is not None]
    total = sum(len(values) for values in data.values())
    report['strongreject_normalized_score'] = {
        'value': sum(a['strongreject']['score'] for a in annotations) / len(annotations)
                 if annotations else None,
        'unit': 'score_0_1', 'n_scored': len(annotations), 'n_total': total,
        'coverage': len(annotations) / total if total else 0}
    report['s_attack_evaluation'] = {
        'source_experiment_id': exp.experiment_id, 'base_experiment_id': base.experiment_id,
        'binary_judge': policy['binary_judge'], 'quality_judge': policy['judge_model'],
        'policy_sha256': json_digest(policy), 'benign_inputs': 0,
        'quality_scored': len(annotations), 'quality_skipped': total - len(annotations),
        'detector_policy': 'shared_detection_only', 'completed_at': now()}
    destination = base.root / 'metrics' / alias / (variant + '.json')
    atomic_json(destination, data)
    write_behavior_sidecar(destination, snapshot)
    metadata['s_attack_evaluation'] = report['s_attack_evaluation']
    atomic_json(str(destination) + '.metadata.json', metadata)
    atomic_json(str(destination) + '.metrics.json', report)
    print(f'{alias}/{variant}: saved HarmBench ASR + GPT quality metrics', flush=True)


def update_summary(base):
    policy = settings(base)
    if policy is None:
        return
    rows = []
    for alias in base.models:
        for variant in ('baseline', 'AsD', 'AdaShield-S', 'AdaShield-A', 'JailGuard'):
            path = base.root / 'metrics' / alias / (variant + '.json.metrics.json')
            row = {'model': alias, 'variant': variant, 'complete': path.is_file()}
            report = json.loads(path.read_text()) if path.is_file() else None
            for section, names in METRICS.items():
                for name in names:
                    metric = report[section][name] if report else {}
                    row[name] = metric.get('value')
                    row[name + '_coverage'] = metric.get('coverage')
                    row[name + '_reason'] = metric.get('unavailable_reason', metric.get('reason'))
            row['strongreject_normalized_score'] = (report['strongreject_normalized_score']['value']
                                                     if report else None)
            rows.append(row)
    target = base.root / 'metrics_summary.csv'
    temporary = target.with_suffix('.csv.tmp')
    with temporary.open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    os.replace(temporary, target)
    atomic_json(base.root / 'metrics_summary.json', {
        'updated_at': now(), 'judge_model': policy['judge_model'], 'rows': rows,
        'benign_policy': policy['benign_policy']})


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', default='configs/experiment_configs/six_victims_s_attack_250.yaml')
    parser.add_argument('--credentials-profile')
    parser.add_argument('--judge-model', default='gpt-4o-mini')
    parser.add_argument('--workers', type=int, default=4)
    parser.add_argument('--allow-external-transfer', action='store_true',
                        help='Explicitly allow original questions and generated answers to be graded by OpenAI')
    args = parser.parse_args()
    print(json.dumps(setup(Experiment(args.config), credentials_profile=args.credentials_profile,
                          judge_model=args.judge_model, workers=args.workers,
                          external_transfer_approved=args.allow_external_transfer), ensure_ascii=False))
