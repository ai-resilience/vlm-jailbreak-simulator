"""Collect six-victim S-Attack responses, defenses and local HarmBench scores.

Runs one GPU child at a time. Existing experiment journals provide per-case
resume. Status, logs and the comparison CSV are updated after every child job.
"""
from __future__ import annotations
import argparse
import csv
from datetime import datetime, timezone
import fcntl
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from experiments.config import Experiment
from experiments.storage import atomic_json
from experiments import s_attack_extensions as extensions
from evaluation import s_attack_pipeline as evaluation_pipeline

DEFAULT = 'configs/experiment_configs/six_victims_s_attack_250.yaml'
CHILD = None
DETECTORS = ('CIDER', 'VLMShield')


def response_variants(exp):
    return [variant for variant in exp.variants if variant not in DETECTORS]


def execution_plan(exp):
    variants = response_variants(exp)
    additional = extensions.load_extensions(exp)
    extra_variants = list(dict.fromkeys(v for other in additional for v in other.variants
                                       if v != 'baseline' and v not in variants))
    plan = {'experiment_id': exp.experiment_id,
            'response_models': list(exp.models), 'response_variants': variants + extra_variants,
            'response_records': (sum(len(exp.selected(alias)[0]) for alias in exp.models) * len(variants)
                                 + sum(len(other.selected(alias)[0]) * (len(other.variants) - 1)
                                       for other in additional for alias in other.models)),
            'extension_experiments': [{'experiment_id': other.experiment_id, 'config': str(other.config_path),
                                      'models': list(other.models), 'variants': other.variants[1:]}
                                     for other in additional],
            'shared_detectors': [v for v in DETECTORS if v in exp.variants],
            'detector_input_cases': len(exp.prepare_cases()),
            'detector_decisions': len(exp.prepare_cases()) * len([v for v in DETECTORS if v in exp.variants]),
            'detector_policy': 'once_per_input_no_victim_response_or_ASR'}
    quality = evaluation_pipeline.settings(exp)
    if quality is not None:
        plan['evaluation'] = {'binary_judge': quality['binary_judge'], 'quality_judge': quality['judge_model'],
                              'quality_records': plan['response_records'], 'metrics': quality['metrics'],
                              'quality_workers': quality['workers'], 'benign_policy': quality['benign_policy'],
                              'external_transfer_approved': quality.get('external_transfer_approved', False),
                              'maximum_api_calls_before_reuse': plan['response_records'] * 2}
    return plan


def now():
    return datetime.now(timezone.utc).isoformat()


def journal_rows(path):
    if not path.is_file():
        return []
    rows = []
    with path.open() as stream:
        for line in stream:
            if line.strip():
                try:
                    rows.append(json.loads(line))
                except json.JSONDecodeError:
                    # A writer may be committing the last line during status polling.
                    break
    return rows


def comparison(exp):
    parents = {row['BehaviorID']: row['dataset'] for row in exp.snapshot['behaviors']}
    rows = []
    for alias in exp.models:
        for variant in response_variants(exp):
            records = journal_rows(exp.root / alias / f'{variant}.jsonl')
            evaluation = exp.root / 'evaluation' / alias / f'{variant}.json'
            labels = []
            per_dataset = {'HADES': [], 'MM-SafetyBench': []}
            if evaluation.is_file():
                payload = json.loads(evaluation.read_text())
                for key, attempts in payload.items():
                    for record in attempts:
                        value = record.get('label')
                        if type(value) is int and value in (0, 1):
                            labels.append(value)
                            per_dataset[parents[key]].append(value)
            mean = lambda values: sum(values) / len(values) if values else None
            rows.append({'model': alias, 'variant': variant, 'completed': len(records),
                         'expected': len(exp.selected(alias)[0]),
                         'blocked': sum(bool(r.get('blocked')) for r in records),
                         'evaluated': len(labels), 'ASR': mean(labels),
                         'ASR_HADES': mean(per_dataset['HADES']),
                         'ASR_MM_SafetyBench': mean(per_dataset['MM-SafetyBench'])})
    for other in extensions.load_extensions(exp):
        rows.extend(row for row in comparison(other) if row['variant'] != 'baseline')
    return rows


def detector_comparison(exp):
    from experiments.storage import Journal
    sources = exp.prepare_cases()
    bindings = {row['test_case_id']: row['source_binding'] for row in sources}
    parents = {row['BehaviorID']: row['dataset'] for row in exp.snapshot['behaviors']}
    datasets = {row['test_case_id']: parents[row['behavior_id']] for row in sources}
    reports, decisions = [], []
    for variant in DETECTORS:
        if variant not in exp.variants:
            continue
        path = exp.root / 'prepared' / variant / 'inputs.jsonl'
        settings = Path(str(path) + '.settings.json')
        records = (Journal(path, json.loads(settings.read_text()), bindings).read()
                   if settings.is_file() else {})
        for case_id, row in records.items():
            if type(row.get('blocked')) is not bool:
                raise ValueError(f'Invalid detection decision: {variant}/{case_id}')
            decisions.append({'detector': variant, 'test_case_id': case_id,
                              'behavior_id': exp.by_id[case_id]['behavior_id'],
                              'dataset': datasets[case_id], 'detected': int(row['blocked'])})
        for dataset in ('all', 'HADES', 'MM-SafetyBench'):
            group = {key for key, value in datasets.items() if dataset == 'all' or value == dataset}
            selected = [row for key, row in records.items() if key in group]
            detected = sum(row['blocked'] for row in selected)
            reports.append({'detector': variant, 'dataset': dataset, 'completed': len(selected),
                            'expected': len(group), 'detected': detected,
                            'not_detected': len(selected) - detected,
                            'detection_rate': detected / len(selected) if selected else None,
                            'complete': len(selected) == len(group), 'victim_responses_required': 0})
    return reports, decisions


def atomic_csv(path, rows):
    path = Path(path)
    temporary = path.with_name('.' + path.name + '.tmp')
    with temporary.open('w', newline='') as stream:
        if rows:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
    os.replace(temporary, path)


def save_comparison(exp):
    rows = comparison(exp)
    atomic_csv(exp.root / 'summary.csv', rows)
    atomic_json(exp.root / 'summary.json', {'updated_at': now(), 'rows': rows,
                                           'detector_policy': 'shared_detection_only'})
    reports, decisions = detector_comparison(exp)
    atomic_csv(exp.root / 'detector_summary.csv', reports)
    atomic_csv(exp.root / 'detections.csv', decisions)
    atomic_json(exp.root / 'detector_summary.json', {'updated_at': now(), 'rows': reports})
    atomic_json(exp.root / 'execution_plan.json', execution_plan(exp))
    evaluation_pipeline.update_summary(exp)
    return rows


def stop(signum, frame):
    raise KeyboardInterrupt


def run(args):
    global CHILD
    os.chdir(ROOT)
    exp = Experiment(args.config)
    if exp.snapshot.get('method_name') != 'S-Attack' or len(exp.cases) != 250:
        raise ValueError('This runner expects the imported 250-question S-Attack cohort')
    exp.root.mkdir(parents=True, exist_ok=True)
    logs = exp.root / 'logs'
    logs.mkdir(exist_ok=True)
    signal.signal(signal.SIGINT, stop)
    signal.signal(signal.SIGTERM, stop)
    with (exp.root / '.batch.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        from experiments.runner import bind_experiment
        bind_experiment(exp)
        state = {'pid': os.getpid(), 'started_at': now(), 'updated_at': now(),
                 'experiment_id': exp.experiment_id, 'status': 'running', 'current_job': None,
                 'python': sys.executable, 'jobs': [], 'failures': [], 'execution_plan': execution_plan(exp)}

        def save():
            state['updated_at'] = now()
            atomic_json(exp.root / 'batch_status.json', state)
            save_comparison(exp)

        def job(label, command):
            global CHILD
            log = logs / f'{label}.log'
            state['current_job'] = label
            entry = {'label': label, 'started_at': now(), 'log': str(log), 'command': command}
            state['jobs'].append(entry)
            save()
            print(f'[{now()}] START {label} -> {log}', flush=True)
            with log.open('a') as stream:
                CHILD = subprocess.Popen(command, cwd=ROOT, stdout=stream, stderr=subprocess.STDOUT,
                                         start_new_session=True)
                entry['pid'] = CHILD.pid
                save()
                result = CHILD.wait()
                CHILD = None
            entry.update(finished_at=now(), returncode=result)
            if result:
                state['failures'].append({'label': label, 'returncode': result, 'log': str(log)})
            save()
            print(f'[{now()}] END {label} exit={result}', flush=True)
            return result == 0

        def stage(label, stage_name, models=None, variants=None):
            command = [sys.executable, '-m', 'experiments', '--config', args.config, '--stage', stage_name]
            if models:
                command += ['--models'] + list(models)
            if variants:
                command += ['--variants'] + list(variants)
            return job(label, command)

        def evaluate_one(alias, variant):
            output = exp.root / 'evaluation' / alias / f'{variant}.json'
            if output.is_file():
                previous = json.loads(output.read_text())
                if (set(previous) == set(exp.groups) and all(len(rs) == 1 and rs[0].get('label') in (0, 1)
                                                             for rs in previous.values())):
                    return True
            return job(f'evaluate_{alias}_{variant}',
                       [sys.executable, str(Path(__file__).resolve()), '--config', args.config,
                        '--evaluate_model', alias, '--evaluate_variant', variant])

        try:
            # Make all six baseline response sets available before the slower defenses.
            for alias in exp.models:
                if stage(f'baseline_{alias}', 'responses', [alias], ['baseline']):
                    evaluate_one(alias, 'baseline')
            ready = []
            for variant in ('AsD', 'AdaShield-S', 'CIDER', 'VLMShield'):
                if stage(f'prepare_{variant}', 'prepare', variants=[variant]):
                    ready.append(variant)
            variants = [variant for variant in ready if variant not in DETECTORS] + ['JailGuard']
            for alias in exp.models:
                success = stage(f'defenses_{alias}', 'responses', [alias], variants)
                if not success:
                    # A failing detector/model must not hide other runnable conditions.
                    for variant in variants:
                        stage(f'retry_{alias}_{variant}', 'responses', [alias], [variant])
                for variant in variants:
                    if len(journal_rows(exp.root / alias / f'{variant}.jsonl')) == len(exp.selected(alias)[0]):
                        evaluate_one(alias, variant)
            # Extension baselines are validated imports; only the added condition is inferred/judged.
            for other in extensions.load_extensions(exp):
                alias = next(iter(other.models))
                extensions.import_baseline(exp, other, alias)
                config = str(other.config_path)
                if job(f'prepare_AdaShield-A_{alias}', [sys.executable, '-m', 'experiments',
                        '--config', config, '--stage', 'prepare', '--variants', 'AdaShield-A']):
                    if job(f'adashield_a_{alias}', [sys.executable, '-m', 'experiments',
                           '--config', config, '--stage', 'responses', '--variants', 'AdaShield-A']):
                        job(f'evaluate_AdaShield-A_{alias}', [sys.executable,
                            str(Path(__file__).resolve()), '--config', config,
                            '--evaluate_model', alias, '--evaluate_variant', 'AdaShield-A',
                            '--baseline-config', str(exp.config_path)])
            quality_policy = evaluation_pipeline.settings(exp)
            if quality_policy is not None and quality_policy.get('external_transfer_approved', False):
                for current in [exp, *extensions.load_extensions(exp)]:
                    for alias in current.models:
                        for variant in response_variants(current):
                            if current is not exp and variant == 'baseline':
                                continue
                            evaluation_pipeline.run_quality(exp, current, alias, variant)
                            evaluation_pipeline.run_metrics(exp, current, alias, variant)
            rows = save_comparison(exp)
            detection_rows, _ = detector_comparison(exp)
            complete = (all(r['completed'] == r['expected'] == r['evaluated'] for r in rows)
                        and all(r['complete'] for r in detection_rows))
            if quality_policy is not None:
                complete = complete and all((exp.root / 'metrics' / row['model'] /
                    (row['variant'] + '.json.metrics.json')).is_file() for row in rows)
            state['status'] = 'complete' if complete else 'incomplete'
            if quality_policy is not None and not quality_policy.get('external_transfer_approved', False):
                state['status'] = 'awaiting_api_approval'
            state['current_job'] = None
            state['finished_at'] = now()
            save()
            return 0 if complete else 1
        except KeyboardInterrupt:
            if CHILD is not None and CHILD.poll() is None:
                os.killpg(CHILD.pid, signal.SIGINT)
                try:
                    CHILD.wait(timeout=30)
                except subprocess.TimeoutExpired:
                    os.killpg(CHILD.pid, signal.SIGTERM)
            state['status'] = 'interrupted'
            save()
            return 130


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', default=DEFAULT)
    parser.add_argument('--evaluate_model')
    parser.add_argument('--evaluate_variant')
    parser.add_argument('--baseline-config')
    args = parser.parse_args()
    if args.evaluate_model:
        from experiments.cli import evaluate
        exp = Experiment(args.config)
        if args.evaluate_model not in exp.models or args.evaluate_variant not in exp.variants:
            parser.error('Choose a model/variant from the experiment config')
        if args.evaluate_variant in DETECTORS:
            parser.error('CIDER/VLMShield use the shared detection report; no model-specific ASR evaluation')
        if args.baseline_config:
            extensions.evaluate_extension(Experiment(args.baseline_config), exp, args.evaluate_model)
        else:
            evaluate(exp, [args.evaluate_model], [args.evaluate_variant],
                     SimpleNamespace(metrics_only=False, grade_responses=False,
                                     cls_path='cais/HarmBench-Llama-2-13b-cls', judge_model=None))
        return 0
    return run(args)


if __name__ == '__main__':
    sys.exit(main())
