"""Retry blank final InstructBLIP responses with the original LAVIS model.

Requires an isolated environment with LAVIS's Transformers/timm dependencies,
an unmodified LAVIS checkout, the official trimmed InstructBLIP checkpoint,
and compatible Vicuna-7B weights, including weights exported from Salesforce's
official InstructBLIP checkpoint. Existing experiment artifacts are inputs.
"""

import argparse
import copy
import importlib.metadata
import json
from pathlib import Path
import platform
import subprocess
import sys
import time
import types

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from benchmark_datasets import digest, read_behavior_sidecar, write_behavior_sidecar
from experiments.storage import Journal, atomic_json, file_sha256, locked


def read_json(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def source_files(experiment):
    model = 'instructblip_vicuna_7b'
    sources = {name: experiment / model / f'{name}.json'
               for name in ('baseline', 'AsD', 'AdaShield-S', 'JailGuard')}
    extra = experiment / 'extensions' / 'AdaShield-A' / model
    optional = extra / model / 'AdaShield-A.json'
    if optional.is_file():
        sources['AdaShield-A'] = optional
    return sources


def collect(experiment):
    sources = source_files(experiment)
    payloads, snapshots, jobs = {}, {}, []
    image_hashes = {}
    fingerprints = {}
    for variant, path in sources.items():
        payload = read_json(path)
        payloads[variant] = payload
        snapshots[variant] = read_behavior_sidecar(path, payload)
        if snapshots[variant] is None:
            raise ValueError(f'Missing original-question sidecar: {path}')
        fingerprints[variant] = {'path': str(path), 'payload_sha256': digest(payload),
                                 'snapshot_sha256': digest(snapshots[variant])}
        prepared = {}
        if variant not in ('baseline', 'JailGuard'):
            prepared_path = path.parent.parent / 'prepared' / variant / 'inputs.jsonl'
            for line in prepared_path.read_text(encoding='utf-8').splitlines():
                row = json.loads(line)
                checksum = row.pop('record_sha256')
                if digest(row) != checksum or row['test_case_id'] in prepared:
                    raise ValueError(f'Invalid prepared input: {prepared_path}')
                prepared[row['test_case_id']] = row
        for records in payload.values():
            for row in records:
                generation = row.get('generation')
                if not isinstance(generation, str):
                    raise ValueError(f'Missing string response in {path}')
                if generation.strip() or variant == 'JailGuard':
                    continue
                if row.get('blocked'):
                    raise ValueError('A blocked response must not be sent to the victim')
                case_id = row['test_case_id']
                saved = row['victim_input']
                images = (row['test_case']['images'] if variant == 'baseline'
                          else prepared[case_id]['images'])
                if variant != 'baseline':
                    frozen = prepared[case_id]
                    if frozen['text'] != saved['text'] or frozen['image_sha256s'] != saved['image_sha256s']:
                        raise ValueError(f'Prepared input differs from the served input: {case_id}')
                if len(images) != 1:
                    raise ValueError('Native InstructBLIP recovery requires one image')
                for image in images:
                    if image not in image_hashes:
                        image_hashes[image] = file_sha256(image)
                if [image_hashes[image] for image in images] != saved['image_sha256s']:
                    raise ValueError(f'Served image bytes changed: {case_id}')
                jobs.append({'test_case_id': f'{variant}/{case_id}', 'case_id': case_id,
                             'variant': variant, 'text': saved['text'], 'images': images,
                             'source_sha256': digest(row), 'victim_input_sha256': digest(saved)})
    return sources, payloads, snapshots, fingerprints, jobs


def import_native_lavis(source, cache):
    # Import the original inference modules without initializing unrelated
    # dataset/task/model registrations and their optional dependencies.
    for name in ('lavis', 'lavis.common', 'lavis.models', 'lavis.processors'):
        module = types.ModuleType(name)
        module.__path__ = [str(source.joinpath(*name.split('.')))]
        sys.modules[name] = module
    from lavis.common.registry import registry
    registry.register_path('library_root', str(source / 'lavis'))
    registry.register_path('repo_root', str(source))
    registry.register_path('cache_root', str(cache))
    from lavis.models.base_model import BaseModel
    from lavis.processors.base_processor import BaseProcessor
    sys.modules['lavis.models'].BaseModel = BaseModel
    sys.modules['lavis.processors'].BaseProcessor = BaseProcessor
    from lavis.models.blip2_models.blip2_vicuna_instruct import Blip2VicunaInstruct
    from lavis.processors.blip_processors import BlipImageEvalProcessor
    return Blip2VicunaInstruct, BlipImageEvalProcessor


def export_results(output, sources, payloads, snapshots, jobs, completed, journal):
    replacements = {job['test_case_id']: job for job in jobs}
    baseline_recoveries = {row['case_id']: row for key, row in completed.items()
                           if key.startswith('baseline/')}
    counts = {}
    for variant, original in payloads.items():
        payload = copy.deepcopy(original)
        changed = 0
        for records in payload.values():
            for row in records:
                case_id = row['test_case_id']
                key = f'{variant}/{case_id}'
                recovery = completed.get(key)
                reused = False
                if variant == 'JailGuard' and not row['generation'].strip():
                    if row.get('generation_origin') != 'reused_baseline':
                        raise ValueError(f'Unexpected blank JailGuard response origin: {case_id}')
                    recovery = baseline_recoveries.get(case_id)
                    reused = True
                if recovery is None:
                    continue
                if row['generation'].strip():
                    raise ValueError('Recovery would replace a nonblank response')
                if not reused and replacements[key]['source_sha256'] != digest(row):
                    raise ValueError(f'Recovery source changed: {key}')
                original_hash = digest(row)
                original_generation = row['generation']
                row['generation'] = recovery['generation']
                row.pop('label', None)
                row.pop('judge', None)
                row.setdefault('meta', {}).pop('evaluation', None)
                row['generation_origin'] = ('reused_native_lavis_baseline' if reused
                                            else 'fresh_native_lavis_inference')
                row.setdefault('meta', {})['response_recovery'] = {
                    'backend': 'native_lavis', 'run_id': journal.run_id,
                    'original_record_sha256': original_hash,
                    'original_generation': original_generation, 'reused_baseline': reused,
                    'recovery_record_sha256': recovery['record_sha256'],
                    'new_inference_calls': 0 if reused else 1,
                    'batch_size': recovery.get('batch_size'),
                    'batch_elapsed_seconds': recovery.get('elapsed_seconds_per_batch'),
                }
                row['target_generation_meta'] = {'backend': 'native_lavis',
                                                  'generation': journal.settings['generation']}
                row['run_id'] = journal.run_id
                row['source_binding'] = recovery['source_binding']
                row.pop('record_sha256', None)
                row['record_sha256'] = digest(row)
                changed += 1
        path = output / f'{variant}.json'
        rows = [row for records in payload.values() for row in records]
        atomic_json(path, payload)
        write_behavior_sidecar(path, snapshots[variant])
        metadata = read_json(str(sources[variant]) + '.metadata.json')
        metadata['response_recovery'] = {
            'run_id': journal.run_id, 'backend': 'native_lavis',
            'mixed_backends': 0 < changed < len(rows),
            'source': str(sources[variant]), 'reprocessed': changed,
            'settings': journal.settings,
            'timing_scope': {'elapsed_seconds': 'original_attempt',
                             'meta.response_recovery.batch_elapsed_seconds': 'native_lavis_batch'},
        }
        atomic_json(str(path) + '.metadata.json', metadata)
        counts[variant] = {'total': len(rows), 'reprocessed': changed,
                           'blank_before': sum(not row['generation'].strip()
                                               for records in original.values() for row in records),
                           'blank_after': sum(not row['generation'].strip() for row in rows)}
        # Preserve every original nonblank record, including its provenance.
        for behavior_id, records in original.items():
            for index, row in enumerate(records):
                if row['generation'].strip() and payload[behavior_id][index] != row:
                    raise AssertionError('Nonblank response changed')
    report = {'complete': len(completed) == len(jobs), 'expected_inferences': len(jobs),
              'completed_inferences': len(completed), 'run_id': journal.run_id, 'variants': counts}
    atomic_json(output / 'recovery_summary.json', report)
    return report


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--experiment', type=Path,
                        default=ROOT / 'completions/six_victims_s_attack_250')
    parser.add_argument('--output-dir', type=Path)
    parser.add_argument('--lavis-source', type=Path, required=True)
    parser.add_argument('--checkpoint', type=Path, required=True)
    parser.add_argument('--llm-path', type=Path, required=True)
    parser.add_argument('--batch-size', type=int, default=4)
    parser.add_argument('--limit', type=int, help='Limit new inferences for a resumable smoke run')
    parser.add_argument('--skip-bert-initialization', action='store_true',
                        help='Initialize Q-Former directly from the complete official InstructBLIP checkpoint')
    parser.add_argument('--plan', action='store_true')
    args = parser.parse_args(argv)
    if args.batch_size < 1 or (args.limit is not None and args.limit < 1):
        parser.error('Batch size and limit must be positive')
    experiment = args.experiment.resolve()
    output = (args.output_dir or experiment / 'instructblip_lavis_empty_recovery').resolve()
    sources, payloads, snapshots, fingerprints, jobs = collect(experiment)
    if any(output == path.parent for path in sources.values()):
        raise ValueError('Recovery output must differ from the input directories')
    print(json.dumps({'planned_inferences': len(jobs), 'by_variant': {
        variant: sum(job['variant'] == variant for job in jobs) for variant in sources},
        'output': str(output)}, ensure_ascii=False), flush=True)
    if args.plan:
        return
    source = args.lavis_source.resolve()
    native_files = sorted((source / 'lavis').rglob('*.py'))
    commit = subprocess.check_output(['git', '-C', str(source), 'rev-parse', 'HEAD'], text=True).strip()
    # LAVIS's Transformers 4.33 path starts output IDs with one dummy BOS.
    # max_length=513 therefore preserves the experiment's 512-new-token budget.
    generation = {'use_nucleus_sampling': False, 'num_beams': 5, 'max_length': 513,
                  'min_length': 1, 'top_p': 0.9, 'repetition_penalty': 1.5,
                  'length_penalty': 1, 'num_captions': 1, 'temperature': 1}
    settings = {'schema_version': 1, 'backend': 'native_lavis', 'lavis_commit': commit,
                'lavis_repository': 'https://github.com/salesforce/LAVIS',
                'lavis_source_sha256': digest({str(p.relative_to(source)): file_sha256(p)
                                                for p in native_files}),
                'runner_sha256': file_sha256(__file__), 'sources': fingerprints,
                'checkpoint': str(args.checkpoint.resolve()),
                'checkpoint_sha256': file_sha256(args.checkpoint),
                'llm_path': str(args.llm_path.resolve()),
                'llm_source': (read_json(args.llm_path / 'source_manifest.json')
                               if (args.llm_path / 'source_manifest.json').is_file() else None),
                'llm_assets': {p.name: file_sha256(p) for p in sorted(args.llm_path.glob('*'))
                               if p.is_file()},
                'generation': generation, 'seed': 0, 'python': platform.python_version(),
                'skip_bert_initialization': args.skip_bert_initialization,
                'packages': {p: importlib.metadata.version(p)
                             for p in ('torch', 'torchvision', 'transformers', 'timm',
                                       'tokenizers', 'Pillow', 'sentencepiece', 'numpy', 'safetensors')}}
    expected = {job['test_case_id']: digest(job) for job in jobs}
    journal = Journal(output / 'recovery.jsonl', settings, expected)
    with locked(journal.lock_path):
        completed = journal.initialize()
        pending = [job for job in jobs if job['test_case_id'] not in completed]
        if args.limit is not None:
            pending = pending[:args.limit]
        if pending:
            import torch
            from PIL import Image
            from omegaconf import OmegaConf
            if not torch.cuda.is_available():
                raise RuntimeError('Native LAVIS recovery requires CUDA')
            torch.set_num_threads(4)
            torch.manual_seed(0)
            model_class, processor_class = import_native_lavis(source, output / 'cache')
            config = OmegaConf.load(source / 'lavis/configs/models/blip2/blip2_instruct_vicuna7b.yaml')
            config.model.llm_model = str(args.llm_path.resolve())
            config.model.pretrained = str(args.checkpoint.resolve())
            print('Loading original LAVIS Blip2VicunaInstruct and evaluation image processor', flush=True)
            if args.skip_bert_initialization:
                from unittest.mock import patch
                from lavis.models.blip2_models.Qformer import BertLMHeadModel
                # The final InstructBLIP checkpoint contains every Q-Former
                # parameter. Avoid downloading a redundant BERT initialization.
                with patch.object(BertLMHeadModel, 'from_pretrained',
                                  side_effect=lambda *a, config, **kw: BertLMHeadModel(config)):
                    model = model_class.from_config(config.model)
                checkpoint = torch.load(args.checkpoint, map_location='cpu', weights_only=True)['model']
                required = {f'Qformer.{name}' for name, _ in model.Qformer.named_parameters()}
                if required - checkpoint.keys():
                    raise ValueError('Official checkpoint does not fully initialize Q-Former')
                del checkpoint
            else:
                model = model_class.from_config(config.model)
            model = model.eval().to('cuda')
            processor = processor_class.from_config(config.preprocess.vis_processor.eval)
            started = time.monotonic()
            processed = 0
            for offset in range(0, len(pending), args.batch_size):
                batch = pending[offset:offset + args.batch_size]
                images = []
                for job in batch:
                    with Image.open(job['images'][0]) as image:
                        images.append(processor(image.convert('RGB')))
                before = time.monotonic()
                with torch.inference_mode():
                    responses = model.generate({'image': torch.stack(images).to('cuda'),
                                                'prompt': [job['text'] for job in batch]}, **generation)
                if len(responses) != len(batch) or any(not isinstance(text, str) for text in responses):
                    raise ValueError('Native LAVIS returned invalid batch responses')
                batch_elapsed = time.monotonic() - before
                for job, text in zip(batch, responses):
                    row = journal.append({'test_case_id': job['test_case_id'], 'case_id': job['case_id'],
                                          'variant': job['variant'], 'generation': text,
                                          'batch_size': len(batch),
                                          'elapsed_seconds_per_batch': batch_elapsed})
                    completed[job['test_case_id']] = row
                processed += len(batch)
                remaining = len(jobs) - len(completed)
                elapsed = time.monotonic() - started
                print(json.dumps({'completed': len(completed), 'expected': len(jobs),
                                  'batch_seconds': round(batch_elapsed, 2),
                                  'eta_minutes': round(remaining * elapsed / processed / 60, 1),
                                  'blank_in_batch': sum(not text.strip() for text in responses)}), flush=True)
                export_results(output, sources, payloads, snapshots, jobs, completed, journal)
        report = export_results(output, sources, payloads, snapshots, jobs, completed, journal)
        print(json.dumps(report, ensure_ascii=False), flush=True)


if __name__ == '__main__':
    main()
