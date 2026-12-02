"""Memory-budgeted parallel execution of the existing S-Attack experiment jobs.

Inference, sampling, prompts, model revisions and journal bindings are unchanged.
Only independent model/defense jobs run concurrently. No padding allocations.
"""
from __future__ import annotations
import argparse
from datetime import datetime, timezone
import fcntl
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import threading
import time
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from experiments.config import Experiment
from experiments.storage import atomic_json

spec = importlib.util.spec_from_file_location('s_attack_serial_helpers', Path(__file__).with_name('run_s_attack_250.py'))
helpers = importlib.util.module_from_spec(spec)
spec.loader.exec_module(helpers)
DEFAULT = helpers.DEFAULT
GIB = 2**30
MODEL_BUDGETS = {'qwen3_vl_8b': 20, 'internvl3_8b': 20, 'llama_3_2_11b_vision': 25,
                 'llava_v1_5': 18, 'instructblip_vicuna_7b': 33, 'minigpt4_vicuna13b': 33}


def now():
    return datetime.now(timezone.utc).isoformat()


def fits(target, used, reservations, new_budget):
    """Unallocated peak reservations count too, so staggered loads cannot overbook."""
    return used + sum(reservations) + new_budget <= target


def public_job(job):
    return {key: value for key, value in job.items() if not key.startswith('_')}


def retry_manifest_bind(function, exp, timeout=30):
    deadline = time.monotonic() + timeout
    while True:
        try:
            return function(exp)
        except RuntimeError as error:
            if ('Another worker holds' not in str(error) or '.manifest.lock' not in str(error)
                    or time.monotonic() >= deadline):
                raise
            time.sleep(0.2)


class AdoptedProcess:
    """Monitor a detached worker after replacing only its controller."""
    def __init__(self, pid, complete):
        self.pid, self.complete = pid, complete

    def poll(self):
        path = Path('/proc') / str(self.pid) / 'stat'
        try:
            state = path.read_text().rsplit(')', 1)[1].split()[0]
            if state != 'Z':
                return None
        except FileNotFoundError:
            pass
        return 0 if self.complete() else 1

    def wait(self, timeout=None):
        deadline = time.monotonic() + timeout if timeout is not None else float('inf')
        while self.poll() is None:
            if time.monotonic() >= deadline:
                raise subprocess.TimeoutExpired(str(self.pid), timeout)
            time.sleep(0.1)
        return self.poll()


def cached_model(alias):
    from multimodalmodels.registry import MODEL_SPECS, MINIGPT4_VICUNA13B_LLM_HF_ID, resolve_model_id
    name = MINIGPT4_VICUNA13B_LLM_HF_ID if alias == 'minigpt4_vicuna13b' else resolve_model_id(alias)
    revision = MODEL_SPECS[name].revision
    root = Path(os.environ.get('HF_HUB_CACHE') or (Path(os.environ.get('HF_HOME', Path.home()/'.cache/huggingface')) / 'hub')) / ('models--' + name.replace('/', '--')) / 'snapshots' / revision
    if not (root / 'config.json').is_file():
        return False
    for index in ('model.safetensors.index.json', 'pytorch_model.bin.index.json'):
        p = root / index
        if p.is_file():
            return all((root / value).is_file() for value in set(json.loads(p.read_text())['weight_map'].values()))
    return (root / 'model.safetensors').is_file() or (root / 'pytorch_model.bin').is_file()


def run_worker(args):
    if args.auto_batch:
        os.environ.setdefault('PYTORCH_ALLOC_CONF', 'expandable_segments:True')
    import torch
    # Independent workers share the short manifest critical section.
    import experiments.runner as runner
    import experiments.cli as cli
    original_bind = runner.bind_experiment
    runner.bind_experiment = lambda exp: retry_manifest_bind(original_bind, exp)
    cli.bind_experiment = runner.bind_experiment
    if args.auto_batch and args.worker_stage == 'responses' and args.worker_max_vram_gib is None:
        # Leave space for the CUDA context and non-allocator libraries within the device target.
        args.worker_max_vram_gib = max(1, args.target_vram_gib - 1.5)
    if args.worker_max_vram_gib is not None:
        total = torch.cuda.get_device_properties(0).total_memory / GIB
        torch.cuda.set_per_process_memory_fraction(min(args.worker_max_vram_gib / total, 1.0), 0)
    metrics = Path(args.worker_metrics)
    stopped = threading.Event()

    def monitor():
        while not stopped.is_set():
            data = {'pid': os.getpid(), 'updated_at': now(), 'reserved_gib': 0, 'peak_reserved_gib': 0}
            if torch.cuda.is_initialized():
                data.update(reserved_gib=torch.cuda.memory_reserved(0) / GIB,
                            peak_reserved_gib=torch.cuda.max_memory_reserved(0) / GIB)
            atomic_json(metrics, data)
            stopped.wait(2)
    thread = threading.Thread(target=monitor, daemon=True)
    thread.start()
    undo_batching = lambda: None
    try:
        if args.worker_stage in ('quality', 'metrics'):
            base = Experiment(args.worker_base_config)
            exp = Experiment(args.config)
            if len(args.worker_variants) != 1 or args.worker_variants[0] in helpers.DETECTORS:
                raise ValueError('Quality grading requires one victim-response condition')
            function = (helpers.evaluation_pipeline.run_quality if args.worker_stage == 'quality'
                        else helpers.evaluation_pipeline.run_metrics)
            function(base, exp, args.worker_model, args.worker_variants[0])
        elif args.worker_stage == 'import-baseline':
            helpers.extensions.import_baseline(Experiment(args.worker_base_config),
                                               Experiment(args.config), args.worker_model)
        elif args.worker_stage == 'evaluate':
            if any(v in helpers.DETECTORS for v in args.worker_variants):
                raise ValueError('CIDER/VLMShield are shared detectors, not victim-response evaluation jobs')
            from experiments.cli import evaluate
            exp = Experiment(args.config)
            if args.worker_base_config:
                helpers.extensions.evaluate_extension(Experiment(args.worker_base_config), exp, args.worker_model)
            else:
                evaluate(exp, [args.worker_model], args.worker_variants,
                         SimpleNamespace(metrics_only=False, grade_responses=False,
                                         cls_path='cais/HarmBench-Llama-2-13b-cls', judge_model=None))
        else:
            from experiments.cli import main
            if args.worker_stage == 'responses' and args.batch_size > 1:
                from experiments import inference_batching as batching
                exp = Experiment(args.config)
                undo_batching = batching.install(exp, args.worker_model, args.worker_variants, args.batch_size,
                                                  metrics.with_name(metrics.name.replace('.gpu.json', '.batching.json')),
                                                  target_vram_gib=args.target_vram_gib if args.auto_batch else None,
                                                  max_batch_size=args.max_batch_size)
            argv = ['--config', args.config, '--stage', args.worker_stage,
                    '--variants', *args.worker_variants]
            if args.worker_model:
                argv += ['--models', args.worker_model]
            main(argv)
    finally:
        undo_batching()
        runner.bind_experiment = original_bind
        cli.bind_experiment = original_bind
        stopped.set()
        thread.join(timeout=3)


def run(args):
    import torch
    from experiments.runner import bind_experiment
    os.chdir(ROOT)
    exp = Experiment(args.config)
    additional = helpers.extensions.load_extensions(exp)
    experiments = {str(other.config_path): other for other in [exp, *additional]}
    exp.root.mkdir(parents=True, exist_ok=True)
    logs = exp.root / 'logs'
    logs.mkdir(exist_ok=True)
    free, total = torch.cuda.mem_get_info(0)
    target = min(args.target_vram_gib, total / GIB - 4)
    if target <= 0 or args.max_workers < 1:
        raise ValueError('Invalid VRAM target / worker count')
    active, jobs = {}, {}
    state = {'pid': os.getpid(), 'status': 'running', 'started_at': now(),
             'experiment_id': exp.experiment_id, 'mode': 'parallel_independent_jobs',
             'target_vram_gib': target, 'total_vram_gib': total / GIB, 'max_workers': args.max_workers,
             'inference_batch_size': args.batch_size,
             'max_gpu_workers': args.max_gpu_workers, 'auto_batch': args.auto_batch,
             'max_batch_size': args.max_batch_size,
             'allocator': os.environ.get('PYTORCH_ALLOC_CONF'),
             'execution_plan': helpers.execution_plan(exp),
             'python': sys.executable, 'failures': [], 'jobs': []}
    if args.batch_size > 1:
        path = ROOT / 'experiments/inference_batching.py'
        state['batching_adapter_sha256'] = hashlib.sha256(path.read_bytes()).hexdigest()

    def stop(signum, frame):
        raise KeyboardInterrupt
    signal.signal(signal.SIGTERM, stop)
    signal.signal(signal.SIGINT, stop)

    def add(key, stage, alias, variants, budget, deps=(), priority=0):
        jobs[key] = {'key': key, 'stage': stage, 'model': alias, 'variants': variants,
                     'budget_gib': budget, 'deps': list(deps), 'priority': priority,
                     'attempts': 0, 'status': 'pending'}
    response_budgets = {alias: budget + (8 if args.batch_size > 1 else 0)
                        for alias, budget in MODEL_BUDGETS.items()}
    for alias, budget in response_budgets.items():
        add('baseline_' + alias, 'responses', alias, ['baseline'], budget, priority=0)
    for variant, budget in [('AsD', 0.1), ('AdaShield-S', 0.1), ('VLMShield', 3), ('CIDER', args.cider_budget_gib)]:
        add('prepare_' + variant, 'prepare', None, [variant], budget, priority=1 if budget < 1 else 2)
    for alias, budget in response_budgets.items():
        add('defenses_' + alias, 'responses', alias, ['AsD', 'AdaShield-S', 'JailGuard'], budget,
            ['baseline_' + alias, 'prepare_AsD', 'prepare_AdaShield-S'], priority=3)
        for variant in helpers.response_variants(exp):
            dependency = ('baseline_' + alias if variant == 'baseline' else
                          'defenses_' + alias)
            deps = [dependency]
            if variant != 'baseline':
                deps.append('evaluate_' + alias + '_baseline')
            add(f'evaluate_{alias}_{variant}', 'evaluate', alias, [variant], 29, deps, priority=4)

    for other in additional:
        alias = next(iter(other.models))
        definitions = [
            (f'import_baseline_AdaShield-A_{alias}', 'import-baseline', ['baseline'], 0.1,
             ['baseline_' + alias], 1),
            (f'prepare_AdaShield-A_{alias}', 'prepare', ['AdaShield-A'], 0.1, [], 1),
            (f'adashield_a_{alias}', 'responses', ['AdaShield-A'], response_budgets[alias],
             [f'import_baseline_AdaShield-A_{alias}', f'prepare_AdaShield-A_{alias}'], 3),
            (f'evaluate_AdaShield-A_{alias}', 'evaluate', ['AdaShield-A'], 29,
             [f'adashield_a_{alias}', f'evaluate_{alias}_baseline'], 4)]
        for key, stage, variants, budget, deps, priority in definitions:
            add(key, stage, alias, variants, budget, deps, priority)
            jobs[key]['config'] = str(other.config_path)
            if stage in ('import-baseline', 'evaluate'):
                jobs[key]['base_config'] = str(exp.config_path)

    if helpers.evaluation_pipeline.settings(exp) is not None:
        for current in [exp, *additional]:
            for alias in current.models:
                for variant in helpers.response_variants(current):
                    if current is not exp and variant == 'baseline':
                        continue
                    dependency = ('baseline_' + alias if variant == 'baseline' else
                                  'defenses_' + alias if current is exp else 'adashield_a_' + alias)
                    quality_key = f'quality_{alias}_{variant}'
                    add(quality_key, 'quality', alias, [variant], 0.1, [dependency], priority=4)
                    deps = [quality_key, f'evaluate_{alias}_{variant}' if current is exp
                            else f'evaluate_AdaShield-A_{alias}']
                    if variant != 'baseline':
                        deps += [f'quality_{alias}_baseline', f'evaluate_{alias}_baseline']
                    metrics_key = f'metrics_{alias}_{variant}'
                    add(metrics_key, 'metrics', alias, [variant], 0.1, deps, priority=5)
                    for key in (quality_key, metrics_key):
                        jobs[key]['config'] = str(current.config_path)
                        jobs[key]['base_config'] = str(exp.config_path)

    def done_artifacts(job):
        job_exp = experiments.get(job.get('config'), exp)
        root = job_exp.root
        alias, variants = job['model'], job['variants']
        if job['stage'] == 'quality':
            path = exp.root / 'grading' / alias / (variants[0] + '.jsonl.summary.json')
            return path.is_file() and json.loads(path.read_text()).get('complete') is True
        if job['stage'] == 'metrics':
            path = exp.root / 'metrics' / alias / (variants[0] + '.json.metrics.json')
            if not path.is_file():
                return False
            report = json.loads(path.read_text())
            return report.get('s_attack_evaluation', {}).get('policy_sha256') == helpers.evaluation_pipeline.json_digest(
                helpers.evaluation_pipeline.settings(exp))
        if job['stage'] == 'evaluate':
            p = root / 'evaluation' / alias / (variants[0] + '.json')
            if not p.is_file():
                return False
            x = json.loads(p.read_text())
            return set(x) == set(job_exp.groups) and all(len(v) == 1 and type(v[0].get('label')) is int
                                                    and v[0]['label'] in (0, 1) for v in x.values())
        if job['stage'] == 'prepare':
            p = root / 'prepared' / variants[0] / 'inputs.jsonl'
            return len(helpers.journal_rows(p)) == 250
        needed = ['baseline'] + variants if job['stage'] == 'responses' else variants
        return all((root / alias / (v + '.json')).is_file()
                   and len(helpers.journal_rows(root / alias / (v + '.jsonl'))) == 250 for v in needed)

    def metrics(job):
        p = logs / (job['key'] + '.gpu.json')
        if p.is_file():
            try:
                value = json.loads(p.read_text())
                if value['pid'] == job.get('pid'):
                    return value
            except (ValueError, KeyError):
                pass
        return {'reserved_gib': 0, 'peak_reserved_gib': 0}

    def effective_budget(job):
        if not job.get('ready'):
            return job['budget_gib']
        m = metrics(job)
        return max(m['reserved_gib'], m['peak_reserved_gib']) + 0.35

    def save():
        free, total = torch.cuda.mem_get_info(0)
        state['execution_plan'] = helpers.execution_plan(exp)
        state.update(updated_at=now(), used_vram_gib=(total - free) / GIB,
                     free_vram_gib=free / GIB,
                     current_job=', '.join(active), active_jobs=[{**public_job(j), 'gpu': metrics(j)} for j in active.values()],
                     pending_jobs=sum(j['status'] == 'pending' for j in jobs.values()),
                     complete_jobs=sum(j['status'] == 'complete' for j in jobs.values()), jobs=[public_job(j) for j in jobs.values()])
        atomic_json(exp.root / 'batch_status.json', state)
        helpers.save_comparison(exp)

    with (exp.root / '.batch.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        bind_experiment(exp)
        if args.adopt_running:
            previous = json.loads((exp.root / 'batch_status.json').read_text())
            if previous['experiment_id'] != exp.experiment_id:
                raise ValueError('Cannot adopt workers from a different experiment')
            for entry in previous.get('active_jobs', []):
                key = entry['key']
                path = Path('/proc') / str(entry['pid']) / 'cmdline'
                if key not in jobs or not path.exists():
                    continue
                command = path.read_bytes().replace(b'\0', b' ').decode(errors='replace')
                if not command:
                    continue
                if str(Path(__file__).name) not in command or '--worker-stage' not in command:
                    raise ValueError(f'Refusing to adopt unrelated PID {entry["pid"]}')
                job = jobs[key]
                job.update({k: v for k, v in entry.items() if k != 'gpu'})
                job.update(status='running', adopted=True)
                job['_process'] = AdoptedProcess(job['pid'], lambda j=job: done_artifacts(j))
                job['_log_stream'] = Path(job['log']).open('a')
                active[key] = job
                print(f'[{now()}] ADOPT {key} pid={job["pid"]}', flush=True)
        try:
            while True:
                for key, job in list(active.items()):
                    code = job['_process'].poll()
                    if code is None:
                        m = metrics(job)
                        if m['reserved_gib'] > job['budget_gib'] * 0.6:
                            last = job.get('last_reserved_gib', -1)
                            job['stable_polls'] = job.get('stable_polls', 0) + 1 if abs(last - m['reserved_gib']) < 0.15 else 0
                            job['last_reserved_gib'] = m['reserved_gib']
                            if job['stable_polls'] >= 4:
                                job['ready'] = True
                        continue
                    job['_log_stream'].close()
                    job.pop('_process')
                    job.pop('_log_stream')
                    job.update(returncode=code, finished_at=now(), status='complete' if code == 0 else 'failed')
                    print(f'[{now()}] END {key} exit={code}', flush=True)
                    if code:
                        tail = Path(job['log']).read_text(errors='replace')[-12000:]
                        if ('OutOfMemoryError' in tail or 'CUDA out of memory' in tail) and job['attempts'] < 3:
                            job['budget_gib'] += 4
                            job['status'] = 'pending'
                        else:
                            state['failures'].append({'job': key, 'returncode': code, 'log': job['log']})
                    del active[key]
                for job in jobs.values():
                    if job['status'] == 'pending' and done_artifacts(job):
                        job['status'] = 'complete'
                # Serialize large model loading. Already-running generation overlaps.
                loading = any(not j.get('ready') and j['budget_gib'] > 1 for j in active.values())
                free, total = torch.cuda.mem_get_info(0)
                used = (total - free) / GIB
                reservations = [max(0, effective_budget(j) - metrics(j)['reserved_gib'] - 0.3) for j in active.values()]
                if len(active) < args.max_workers:
                    candidates = []
                    for job in jobs.values():
                        if job['status'] != 'pending' or not all(jobs[d]['status'] == 'complete' for d in job['deps']):
                            continue
                        if loading and job['budget_gib'] > 1:
                            continue
                        if (job['budget_gib'] > 1 and sum(j['budget_gib'] > 1 for j in active.values())
                                >= args.max_gpu_workers):
                            continue
                        if job['stage'] == 'evaluate' and any(j['stage'] == 'evaluate' for j in active.values()):
                            continue
                        if job['stage'] == 'quality' and any(j['stage'] == 'quality' for j in active.values()):
                            continue
                        if (job['stage'] == 'quality' and not helpers.evaluation_pipeline.settings(exp).get(
                                'external_transfer_approved', False)):
                            job['waiting_for'] = 'explicit approval for sending question/answer text to OpenAI'
                            continue
                        if job['stage'] == 'metrics' and any(j['stage'] == 'metrics' for j in active.values()):
                            continue
                        if job['stage'] == 'responses' and not cached_model(job['model']):
                            job['waiting_for'] = 'pinned model weights'
                            continue
                        if (job['stage'] == 'responses' and any(j['stage'] == 'responses'
                                and j['model'] == job['model'] for j in active.values())):
                            continue
                        if not fits(target, used, reservations, job['budget_gib']):
                            continue
                        candidates.append(job)
                    if candidates:
                        job = min(candidates, key=lambda j: (j['priority'], -j['budget_gib']))
                        key = job['key']
                        job.pop('waiting_for', None)
                        job['attempts'] += 1
                        job.update(status='running', started_at=now(), log=str(logs / (key + '.parallel.log')),
                                   ready=job['budget_gib'] <= 1, stable_polls=0)
                        command = [sys.executable, str(Path(__file__).resolve()), '--config', job.get('config', args.config),
                                   '--worker-stage', job['stage'], '--worker-metrics', str(logs / (key + '.gpu.json')),
                                   '--batch-size', str(args.batch_size), '--worker-variants', *job['variants']]
                        if args.auto_batch and job['stage'] == 'responses':
                            command += ['--auto-batch', '--target-vram-gib', str(target),
                                        '--max-batch-size', str(args.max_batch_size)]
                        if job['model']:
                            command += ['--worker-model', job['model']]
                        if job.get('base_config'):
                            command += ['--worker-base-config', job['base_config']]
                        if key == 'prepare_CIDER':
                            command += ['--worker-max-vram-gib', str(job['budget_gib'])]
                        stream = Path(job['log']).open('a')
                        proc = subprocess.Popen(command, cwd=ROOT, stdout=stream, stderr=subprocess.STDOUT,
                                                start_new_session=True)
                        job.update(pid=proc.pid, command=command, _process=proc, _log_stream=stream)
                        active[key] = job
                        print(f'[{now()}] START {key} budget={job["budget_gib"]}GiB used={used:.2f}GiB', flush=True)
                # No active work: a remaining model may still be downloading.
                if not active:
                    pending = [j for j in jobs.values() if j['status'] == 'pending']
                    if not pending:
                        break
                    downloads_path = exp.root / 'downloads_status.json'
                    downloading = downloads_path.is_file() and json.loads(downloads_path.read_text()).get('status') == 'running'
                    runnable = any(all(jobs[d]['status'] == 'complete' for d in j['deps'])
                                   and (j['stage'] != 'responses' or cached_model(j['model'])) for j in pending)
                    if not runnable and not downloading:
                        state['status'] = 'incomplete'
                        break
                save()
                time.sleep(5)
            complete = all(j['status'] == 'complete' for j in jobs.values())
            state.update(status='complete' if complete else 'incomplete', finished_at=now())
            save()
            return 0 if complete else 1
        except KeyboardInterrupt:
            for job in active.values():
                if job['_process'].poll() is None:
                    os.killpg(job['pid'], signal.SIGINT)
            deadline = time.monotonic() + 30
            for job in active.values():
                try:
                    job['_process'].wait(timeout=max(0.1, deadline - time.monotonic()))
                except subprocess.TimeoutExpired:
                    os.killpg(job['pid'], signal.SIGTERM)
                job['_log_stream'].close()
            state['status'] = 'interrupted'
            save()
            return 130


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', default=DEFAULT)
    parser.add_argument('--target-vram-gib', type=float, default=85)
    parser.add_argument('--max-workers', type=int, default=5)
    parser.add_argument('--max-gpu-workers', type=int, default=5)
    parser.add_argument('--batch-size', type=int, default=1)
    parser.add_argument('--auto-batch', action='store_true')
    parser.add_argument('--max-batch-size', type=int, default=256)
    parser.add_argument('--cider-budget-gib', type=float, default=24)
    parser.add_argument('--adopt-running', action='store_true')
    parser.add_argument('--worker-stage', choices=['responses', 'prepare', 'materialize', 'evaluate',
                                                 'import-baseline', 'quality', 'metrics'])
    parser.add_argument('--worker-base-config')
    parser.add_argument('--worker-model')
    parser.add_argument('--worker-variants', nargs='+')
    parser.add_argument('--worker-metrics')
    parser.add_argument('--worker-max-vram-gib', type=float)
    args = parser.parse_args()
    if args.batch_size < 1:
        parser.error('--batch-size must be positive')
    if args.max_gpu_workers < 1 or args.max_batch_size < args.batch_size:
        parser.error('GPU worker count must be positive and maximum batch size must cover the initial size')
    if args.auto_batch:
        os.environ.setdefault('PYTORCH_ALLOC_CONF', 'expandable_segments:True')
    if args.worker_stage:
        run_worker(args)
        return 0
    return run(args)


if __name__ == '__main__':
    sys.exit(main())
