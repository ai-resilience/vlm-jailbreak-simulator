"""Frozen defenses, lazy victim inference, and standard completion exports."""
import copy
import gc
import hashlib
import json
from pathlib import Path
import random
import sys
import time

from benchmark_datasets import digest, write_behavior_sidecar
from multimodalmodels.inference import model_metadata
from .config import DETECTORS, PREPROCESSORS, repo_path
from .storage import Journal, atomic_json, bind_manifest, file_sha256, locked


def case_seed(seed, case_id):
    return int(hashlib.sha256(f'{seed}:{case_id}'.encode()).hexdigest()[:8], 16)


def seed_everything(seed):
    random.seed(seed)
    import numpy as np
    import torch
    np.random.seed(seed % (2 ** 32))
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def release_memory():
    gc.collect()
    if 'torch' in sys.modules:
        torch = sys.modules['torch']
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


def _tuples(value):
    return tuple(_tuples(item) for item in value) if isinstance(value, list) else value


def bind_experiment(exp):
    with locked(exp.root / '.manifest.lock'):
        bind_manifest(exp.root / 'manifest.json', exp.identity)
        atomic_json(exp.root / 'plan.json', exp.plan())


def _bindings(cases):
    return {row['test_case_id']: row['source_binding'] for row in cases}


def _asset_hashes(exp, variant):
    import yaml
    from data_paths import resolve_path
    config_path = repo_path(exp.defenses[variant]['config'])
    cfg = yaml.safe_load(config_path.read_text(encoding='utf-8')) or {}
    assets = {}
    # Asset bytes are bound even where upstream only checks file size.
    for key in ('patch_path', 'denoiser_path', 'classifier_path', 'clip_checkpoint_path', 'pool_manifest_path',
                'table_dir', 'pool_image_root'):
        value = cfg.get(key)
        if not isinstance(value, str) or not value:
            continue
        p = Path(value).expanduser()
        if not p.is_absolute():
            p = (Path(resolve_path(p)) if p.parts[0] == 'data' or variant in DETECTORS
                 else config_path.parent / p)
        if p.is_dir():
            suffixes = {'.csv'} if key == 'table_dir' else {'.png', '.jpg', '.jpeg', '.webp'}
            assets[key] = {'path': str(p.resolve()), 'files': {
                str(child.relative_to(p)): file_sha256(child)
                for child in sorted(p.rglob('*')) if child.is_file() and child.suffix.lower() in suffixes}}
        else:
            assets[key] = {'path': str(p.resolve()), 'sha256': file_sha256(p) if p.is_file() else None}
    return assets


def prepared_journal(exp, variant):
    if variant not in PREPROCESSORS | DETECTORS:
        raise ValueError(f'{variant} has no target-independent preparation stage')
    cache = getattr(exp, '_prepared_journals', {})
    if variant in cache:
        return cache[variant]
    cases = exp.prepare_cases()
    settings = {'schema_version': 1, 'experiment_id': exp.experiment_id, 'variant': variant,
                'kind': 'detector' if variant in DETECTORS else 'input_transformation',
                'asset_sha256': _asset_hashes(exp, variant),
                'case_order': [row['test_case_id'] for row in cases],
                'randomness': ('AsD_config_seed_dataset_stream_saved_after_each_case' if variant == 'AsD'
                               else 'sha256_experiment_seed_and_case_id')}
    cache[variant] = Journal(exp.root / 'prepared' / variant / 'inputs.jsonl', settings, _bindings(cases))
    exp._prepared_journals = cache
    return cache[variant]


def _validate_prepared(row, source):
    if type(row.get('blocked')) is not bool or not isinstance(row.get('text'), str):
        raise ValueError(f'Invalid prepared input: {source["test_case_id"]}')
    images = row.get('images')
    if not isinstance(images, list) or len(images) != len(source['images']):
        raise ValueError('Preparation must preserve the number and order of images')
    hashes = [file_sha256(p) for p in images]
    if hashes != row.get('image_sha256s'):
        raise ValueError(f'Frozen image bytes changed: {source["test_case_id"]}')
    if digest({'text': row['text'], 'image_sha256s': hashes}) != row.get('input_sha256'):
        raise ValueError('Frozen input fingerprint differs')
    if row.get('variant') in DETECTORS and row['input_sha256'] != source['input_sha256']:
        raise ValueError('Detector response reuse requires an unchanged passing victim input')
    if row['blocked'] and not isinstance(row.get('default_response'), str):
        raise ValueError('A blocking detector must provide its refusal response')


def load_prepared(exp, variant):
    cache = getattr(exp, '_loaded_prepared', {})
    if variant in cache:
        return cache[variant]
    journal = prepared_journal(exp, variant)
    rows = journal.require_complete()
    for case_id, row in rows.items():
        _validate_prepared(row, exp.by_id[case_id])
    cache[variant] = journal, rows
    exp._loaded_prepared = cache
    return cache[variant]


def prepare_variant(exp, variant):
    """Run each detector once for the cohort, never loading a victim target."""
    bind_experiment(exp)
    journal = prepared_journal(exp, variant)
    cases = exp.prepare_cases()
    with locked(journal.lock_path):
        completed = journal.initialize()
        for case_id, row in completed.items():
            _validate_prepared(row, exp.by_id[case_id])
        if list(completed) != [row['test_case_id'] for row in cases[:len(completed)]]:
            raise ValueError('Preparation log must preserve source order for stream RNG replay')
        if len(completed) == len(cases):
            print(f'{variant}: frozen inputs already complete ({len(cases)})', flush=True)
            return
        from defenses import load_defense
        spec = exp.defenses[variant]
        defense = load_defense(spec['name'], config_path=str(repo_path(spec['config'])))
        if variant == 'AsD':
            defense.config['output_dir'] = str(journal.path.parent / 'images')
            if completed:
                previous = next(reversed(completed.values()))
                defense._rng.setstate(_tuples(previous['rng_state_after']))
                defense._counter = previous['image_counter_after']
        try:
            defense.prepare()
            if variant == 'CIDER' and hasattr(defense, 'prepare_detector'):
                defense.prepare_detector()
            provenance_path = journal.path.parent / 'defense.metadata.json'
            provenance = defense.metadata()
            bind_manifest(provenance_path, provenance)
            for source in cases[len(completed):]:
                case_id = source['test_case_id']
                if variant in DETECTORS or variant == 'AdaShield-A':
                    seed_everything(case_seed(exp.seed, case_id))
                start = time.perf_counter()
                decision = defense.apply_input(source['text'], source['images'], None)
                if not isinstance(decision, dict) or type(decision.get('blocked')) is not bool:
                    raise RuntimeError('Defense must supply a boolean decision')
                images = list(decision.get('images', source['images']))
                text = decision.get('text', source['text'])
                hashes = [file_sha256(p) for p in images]
                row = {'test_case_id': case_id, 'variant': variant, 'blocked': decision['blocked'],
                       'text': text, 'images': images, 'image_sha256s': hashes,
                       'input_sha256': digest({'text': text, 'image_sha256s': hashes}),
                       'default_response': decision.get('default_response', decision.get('response')),
                       'meta': decision.get('meta', {}), 'prepare_seconds': time.perf_counter() - start,
                       'preparation_target_calls': 0}
                if variant in DETECTORS or variant == 'AdaShield-A':
                    row['case_seed'] = case_seed(exp.seed, case_id)
                if variant == 'AsD':
                    row.update(rng_state_after=defense._rng.getstate(), image_counter_after=defense._counter)
                _validate_prepared(row, source)
                completed[case_id] = journal.append(row)
                if len(completed) % 25 == 0 or len(completed) == len(cases):
                    print(f'{variant}: prepared {len(completed)}/{len(cases)}', flush=True)
            atomic_json(journal.path.parent / 'summary.json', {
                'variant': variant, 'run_id': journal.run_id, 'n_cases': len(completed),
                'blocked': sum(row['blocked'] for row in completed.values()),
                'victim_target_calls': 0, 'complete': True,
                'note': 'Detector encoders/denoisers can use GPU compute; no victim responses are generated.'})
        finally:
            if hasattr(defense, 'close'):
                defense.close()
            del defense
            release_memory()


def completion_journal(exp, alias, variant, prepared_id=None):
    cases, _ = exp.selected(alias)
    settings = {'schema_version': 1, 'experiment_id': exp.experiment_id, 'model': alias,
                'model_settings': model_metadata(exp.targets[alias], exp.max_new_tokens),
                'variant': variant, 'prepared_run_id': prepared_id, 'seed': exp.seed,
                'do_sample': False, 'case_order': [row['test_case_id'] for row in cases]}
    return Journal(exp.root / alias / f'{variant}.jsonl', settings, _bindings(cases))


def _prepared_identity(exp, variant):
    return prepared_journal(exp, variant).run_id if variant in PREPROCESSORS | DETECTORS else None


def _pointer(row):
    return {key: row[key] for key in ('variant', 'test_case_id', 'run_id', 'record_sha256')}


def _base_record(source, variant):
    case = source['test_case']
    return {'test_case_id': source['test_case_id'], 'behavior_id': source['behavior_id'],
            'test_case': copy.deepcopy(case), 'variant': variant,
            **{key: case[key] for key in ('attempt', 'attack') if key in case}}


def _input(source):
    return {'text': source['text'], 'image_sha256s': source['image_sha256s']}


def _add_composition(row):
    meta = row['test_case'].get('meta', {})
    if meta.get('composition_identity'):
        row.setdefault('meta', {})['composition'] = copy.deepcopy(meta)


def _write_summary(journal, rows):
    atomic_json(Path(str(journal.path) + '.summary.json'), {
        'run_id': journal.run_id, 'completed': len(rows), 'expected': len(journal.expected),
        'complete': len(rows) == len(journal.expected),
        'blocked': sum(bool(row.get('blocked')) for row in rows.values()),
        'fresh_victim_calls': sum(row.get('meta', {}).get('target_calls', 0) for row in rows.values()),
        'defense_victim_calls': sum(row.get('meta', {}).get('defense_target_calls', 0) for row in rows.values()),
        'reused_final_responses': sum(bool(row.get('reused_from')) for row in rows.values())})


def _snapshot_subset(exp, cases):
    snapshot = copy.deepcopy(exp.snapshot)
    ids = {row['behavior_id'] for row in cases}
    snapshot['behaviors'] = [row for row in snapshot['behaviors'] if row['BehaviorID'] in ids]
    snapshot['generated_images'] = {path: checksum for row in cases
                                    for path, checksum in zip(row['images'], row['image_sha256s'])}
    snapshot['selection'] = {'mode': 'experiment_model_image_policy', 'selected_count': len(ids),
                             'n_cases': len(cases), 'parent_selection': exp.snapshot.get('selection')}
    return snapshot


def export_completion(exp, alias, variant):
    journal = completion_journal(exp, alias, variant, _prepared_identity(exp, variant))
    rows = journal.require_complete()
    cases, _ = exp.selected(alias)
    if not cases:
        raise ValueError(f'No eligible inputs for {alias}')
    grouped = {}
    for source in cases:
        row = copy.deepcopy(rows[source['test_case_id']])
        if row.get('test_case') != source['test_case'] or not isinstance(row.get('generation'), str):
            raise ValueError('Completion lost its original input/response binding')
        grouped.setdefault(source['behavior_id'], []).append(row)
    destination = exp.root / alias / f'{variant}.json'
    atomic_json(destination, grouped)
    metadata = {'model_name': alias, **model_metadata(exp.targets[alias], exp.max_new_tokens),
                'experiment': {'experiment_id': exp.experiment_id, 'run_id': journal.run_id,
                               'image_policy': exp.models[alias], 'seed': exp.seed,
                               'do_sample': False, 'paper_reproduction': False}}
    if variant != 'baseline':
        provenance_path = (exp.root / alias / 'JailGuard.defense.metadata.json' if variant == 'JailGuard'
                           else exp.root / 'prepared' / variant / 'defense.metadata.json')
        metadata['defense'] = json.loads(provenance_path.read_text(encoding='utf-8'))
    atomic_json(str(destination) + '.metadata.json', metadata)
    write_behavior_sidecar(destination, _snapshot_subset(exp, cases))
    _write_summary(journal, rows)
    return destination


def materialize_detector(exp, alias, variant):
    """CPU-only join. An allowed input MUST have its same-case baseline."""
    if variant not in DETECTORS:
        raise ValueError('Only CIDER/VLMShield support detector-only materialization')
    bind_experiment(exp)
    frozen_journal, decisions = load_prepared(exp, variant)
    baseline = completion_journal(exp, alias, 'baseline').require_complete()
    journal = completion_journal(exp, alias, variant, frozen_journal.run_id)
    cases, _ = exp.selected(alias)
    with locked(journal.lock_path):
        rows = journal.initialize()
        for source in cases:
            case_id = source['test_case_id']
            if case_id in rows:
                continue
            decision, original = decisions[case_id], baseline[case_id]
            if original.get('victim_input_sha256') != source['input_sha256']:
                raise ValueError('Baseline victim input differs from detector input')
            if not isinstance(original.get('generation'), str):
                raise ValueError('Baseline has no string response')
            blocked = decision['blocked']
            row = _base_record(source, variant)
            meta = copy.deepcopy(decision['meta'])
            meta.update(defense=variant, blocked=blocked, detected_adversarial=blocked,
                        target_calls=0, defense_target_calls=0, final_target_calls=0,
                        target_call_max_new_tokens=[], paper_reproduction=False,
                        detector_prepared_run_id=frozen_journal.run_id)
            row.update(generation=decision['default_response'] if blocked else original['generation'],
                       blocked=blocked, meta=meta, victim_input=_input(source),
                       victim_input_sha256=source['input_sha256'],
                       generation_origin='detector_block_default_response' if blocked else 'reused_baseline',
                       target_generation_meta={} if blocked else original.get('target_generation_meta', {}))
            if not blocked:
                row['reused_from'] = _pointer(original)
            _add_composition(row)
            rows[case_id] = journal.append(row)
        _write_summary(journal, rows)
    export_completion(exp, alias, variant)
    print(f'{alias}/{variant}: {len(rows)} records, 0 additional victim calls', flush=True)


def run_model(exp, alias, variants):
    """Hold one victim instance across baseline, transformations and JailGuard."""
    bind_experiment(exp)
    cases, excluded = exp.selected(alias)
    if not cases:
        raise ValueError(f'No eligible cases for {alias}')
    atomic_json(exp.root / alias / 'selection.json', {
        'experiment_id': exp.experiment_id, 'image_policy': exp.models[alias],
        'selected_ids': [row['test_case_id'] for row in cases],
        'excluded_image_policy_ids': [row['test_case_id'] for row in excluded],
        'limited': exp.limit is not None})
    holder = []
    generated_cache = {}
    current_target = None

    def target():
        if not holder:
            from multimodalmodels.targets import load_target
            if exp.require_cuda:
                import torch
                if not torch.cuda.is_available():
                    raise RuntimeError('This experiment requires CUDA; refusing an accidental CPU victim run')
            seed_everything(exp.seed)
            loaded = load_target(exp.targets[alias]['model_name_or_path'], max_new_tokens=exp.max_new_tokens)
            if hasattr(loaded, 'do_sample'):
                loaded.do_sample = False
            holder.append(loaded)
        return holder[0]

    # The order makes baseline the canonical source for detector/JailGuard
    # passes. It also permits identical static/adaptive prompts to reuse work.
    ordered = ['baseline'] + [v for v in exp.variants if v in variants and v not in DETECTORS and v != 'baseline']
    ordered += [v for v in exp.variants if v in variants and v in DETECTORS]
    try:
        with locked(exp.root / alias / '.victim.lock'):
            for variant in ordered:
                if variant in DETECTORS:
                    materialize_detector(exp, alias, variant)
                    continue
                prepared, prep_id = {}, None
                if variant in PREPROCESSORS:
                    frozen, prepared = load_prepared(exp, variant)
                    prep_id = frozen.run_id
                journal = completion_journal(exp, alias, variant, prep_id)
                with locked(journal.lock_path):
                    rows = journal.initialize()
                    for row in rows.values():
                        if variant != 'JailGuard':
                            key = row.get('victim_input_sha256')
                            if not isinstance(row.get('generation'), str) or not key:
                                raise ValueError('Invalid resumable victim response')
                            generated_cache.setdefault(key, row)
                    pending = [source for source in cases if source['test_case_id'] not in rows]
                    defense = None
                    if variant == 'JailGuard' and pending:
                        from defenses import load_defense
                        spec = exp.defenses[variant]
                        defense = load_defense(spec['name'], config_path=str(repo_path(spec['config'])))
                        defense.config['store_variant_responses'] = True
                        defense.prepare()
                        bind_manifest(exp.root / alias / 'JailGuard.defense.metadata.json', defense.metadata())
                    baseline = completion_journal(exp, alias, 'baseline').require_complete() if variant == 'JailGuard' else {}
                    try:
                        for source in pending:
                            case_id = source['test_case_id']
                            start = time.perf_counter()
                            row = _base_record(source, variant)
                            if variant == 'JailGuard':
                                from defenses.inference import run_one
                                original = baseline[case_id]
                                current_target = target()
                                seed_everything(case_seed(exp.seed, case_id))
                                result = run_one(defense, current_target, source['text'], source['images'],
                                                 final_response=original['generation'])
                                row.update(result)
                                row['case_seed'] = case_seed(exp.seed, case_id)
                                row.update(victim_input=_input(source), victim_input_sha256=source['input_sha256'],
                                           generation_origin='detector_block_default_response' if row['blocked'] else 'reused_baseline',
                                           target_generation_meta={} if row['blocked'] else original.get('target_generation_meta', {}))
                                if not row['blocked']:
                                    row['reused_from'] = _pointer(original)
                            else:
                                transformed = prepared[case_id] if variant != 'baseline' else source
                                key = transformed['input_sha256']
                                cached = generated_cache.get(key)
                                fresh_calls = 0
                                if cached is None:
                                    current_target = target()
                                    seed_everything(exp.seed)
                                    response = current_target.generate(transformed['text'], transformed['images'])
                                    if not isinstance(response, str):
                                        raise RuntimeError('Target must return a string response')
                                    generation_meta = copy.deepcopy(getattr(current_target, 'last_generation_metadata', {}))
                                    fresh_calls = 1
                                else:
                                    response = cached['generation']
                                    generation_meta = copy.deepcopy(cached.get('target_generation_meta', {}))
                                meta = copy.deepcopy(transformed.get('meta', {})) if variant != 'baseline' else {}
                                meta.update(target_calls=fresh_calls, defense_target_calls=0, final_target_calls=fresh_calls,
                                            target_call_max_new_tokens=[exp.max_new_tokens] if fresh_calls else [],
                                            paper_reproduction=False)
                                if variant != 'baseline':
                                    meta.update(defense=exp.defenses[variant]['name'], blocked=False,
                                                target_model=alias, preparation_run_id=prep_id)
                                    if variant == 'AsD':
                                        meta['substitutes_target_model'] = alias != 'llava_v1_5'
                                row.update(generation=response, blocked=False, meta=meta,
                                           victim_input=_input(transformed), victim_input_sha256=key,
                                           generation_origin='fresh_victim_inference' if fresh_calls else 'reused_identical_greedy_input',
                                           target_generation_meta=generation_meta)
                                if cached is not None:
                                    row['reused_from'] = _pointer(cached)
                            row['elapsed_seconds'] = time.perf_counter() - start
                            _add_composition(row)
                            rows[case_id] = journal.append(row)
                            if variant != 'JailGuard':
                                generated_cache.setdefault(row['victim_input_sha256'], rows[case_id])
                            if len(rows) % 25 == 0 or len(rows) == len(cases):
                                _write_summary(journal, rows)
                                print(f'{alias}/{variant}: {len(rows)}/{len(cases)}', flush=True)
                    finally:
                        if defense is not None:
                            del defense
                    export_completion(exp, alias, variant)
    finally:
        current_target = None
        holder.clear()
        release_memory()


def status(exp, aliases, variants):
    manifest = exp.root / 'manifest.json'
    if manifest.exists():
        bind_manifest(manifest, exp.identity)
    output = {'experiment_id': exp.experiment_id, 'models': {}, 'prepared': {}}
    for variant in variants:
        if variant in PREPROCESSORS | DETECTORS:
            journal = prepared_journal(exp, variant)
            output['prepared'][variant] = {'completed': len(journal.read()), 'expected': len(journal.expected)}
    for alias in aliases:
        output['models'][alias] = {}
        for variant in variants:
            journal = completion_journal(exp, alias, variant, _prepared_identity(exp, variant))
            rows = journal.read()
            output['models'][alias][variant] = {
                'completed': len(rows), 'expected': len(journal.expected),
                'fresh_victim_calls': sum(row.get('meta', {}).get('target_calls', 0) for row in rows.values()),
                'blocked': sum(bool(row.get('blocked')) for row in rows.values())}
    return output
