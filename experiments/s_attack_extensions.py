"""Add independently bound AdaShield-A runs without invalidating live journals."""
from __future__ import annotations

import argparse
import copy
import csv
import json
from pathlib import Path
import shutil
import subprocess
import sys

import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from experiments.config import Experiment
from experiments.storage import atomic_json, file_sha256, locked

REGISTRY = 'extensions.json'


def validate_compatibility(base, extension, alias):
    """Only conditions/model selection may differ from the original run."""
    if extension.root == base.root or list(extension.models) != [alias]:
        raise ValueError('An extension requires its own directory and one matching model')
    if extension.variants != ['baseline', 'AdaShield-A']:
        raise ValueError('Expected a baseline/AdaShield-A extension')
    for key in ('source_sha256', 'snapshot_sha256', 'source_bindings_sha256',
                'versions', 'implementation_sha256', 'models_config_sha256'):
        if extension.identity[key] != base.identity[key]:
            raise ValueError(f'Extension source/runtime differs: {key}')
    for key in ('test_cases_path', 'models_config_file', 'expected_cases',
                'eval_type_policy', 'seed', 'max_new_tokens', 'require_cuda'):
        if extension.config.get(key) != base.config.get(key):
            raise ValueError(f'Extension inference settings differ: {key}')
    if (extension.identity['models'][alias] != base.identity['models'][alias]
            or extension.models[alias] != base.models[alias]
            or extension.selected(alias) != base.selected(alias)):
        raise ValueError('Extension model or ordered inputs differ')


def load_extensions(base):
    path = base.root / REGISTRY
    if not path.is_file():
        return []
    if hasattr(base, '_s_attack_extensions'):
        return base._s_attack_extensions
    registry = json.loads(path.read_text())
    if registry.get('schema_version') != 1 or registry.get('base_experiment_id') != base.experiment_id:
        raise ValueError('Extension registry belongs to a different experiment')
    extensions, aliases = [], set()
    for entry in registry['experiments']:
        config = ROOT / entry['config']
        if file_sha256(config) != entry['config_sha256']:
            raise ValueError(f'Extension configuration changed: {config}')
        extension = Experiment(config)
        alias = entry['model']
        validate_compatibility(base, extension, alias)
        if alias in aliases or extension.experiment_id != entry['experiment_id']:
            raise ValueError('Duplicate or changed extension identity')
        aliases.add(alias)
        extensions.append(extension)
    base._s_attack_extensions = extensions
    return extensions


def import_baseline(base, extension, alias):
    """Validate every original record and create explicitly attributed reuse rows."""
    from experiments.runner import bind_experiment, completion_journal, export_completion
    validate_compatibility(base, extension, alias)
    source = completion_journal(base, alias, 'baseline')
    originals = source.require_complete()
    destination = completion_journal(extension, alias, 'baseline')
    bind_experiment(extension)
    with locked(destination.lock_path):
        rows = destination.initialize()
        for case in extension.selected(alias)[0]:
            case_id = case['test_case_id']
            original = originals[case_id]
            if (original.get('victim_input_sha256') != case['input_sha256']
                    or original.get('test_case') != case['test_case']
                    or not isinstance(original.get('generation'), str)):
                raise ValueError(f'Original baseline input/response differs: {case_id}')
            pointer = {key: original[key] for key in
                       ('variant', 'test_case_id', 'run_id', 'record_sha256')}
            pointer['experiment_id'] = base.experiment_id
            if case_id in rows:
                if (rows[case_id].get('reused_from') != pointer
                        or rows[case_id]['generation'] != original['generation']):
                    raise ValueError('Previously imported baseline differs')
                continue
            row = copy.deepcopy(original)
            for key in ('run_id', 'source_binding', 'record_sha256'):
                row.pop(key, None)
            row['generation_origin'] = 'imported_identical_greedy_baseline'
            row['reused_from'] = pointer
            row['meta'].update(target_calls=0, final_target_calls=0, defense_target_calls=0,
                               target_call_max_new_tokens=[], imported_baseline=True)
            row['elapsed_seconds'] = 0.0
            rows[case_id] = destination.append(row)
    export_completion(extension, alias, 'baseline')
    atomic_json(extension.root / 'baseline_import.json', {
        'source_experiment_id': base.experiment_id, 'source_journal': str(source.path),
        'source_journal_sha256': file_sha256(source.path),
        'destination_experiment_id': extension.experiment_id,
        'records': len(originals), 'additional_victim_calls': 0})
    print(f'{alias}: imported {len(originals)} verified baseline responses; 0 victim calls', flush=True)


def evaluate_extension(base, extension, alias):
    from experiments.runner import completion_journal, export_completion
    validate_compatibility(base, extension, alias)
    baseline = base.root / 'evaluation' / alias / 'baseline.json'
    labels = json.loads(baseline.read_text())
    originals = completion_journal(base, alias, 'baseline').require_complete()
    expected = {row['behavior_id']: row['test_case_id'] for row in base.selected(alias)[0]}
    if set(labels) != set(expected):
        raise ValueError('Incomplete original baseline evaluation')
    for behavior_id, attempts in labels.items():
        if (len(attempts) != 1 or type(attempts[0].get('label')) is not int
                or attempts[0]['label'] not in (0, 1)
                or attempts[0].get('generation') != originals[expected[behavior_id]]['generation']):
            raise ValueError('Original baseline evaluation differs from its response journal')
    completions = export_completion(extension, alias, 'AdaShield-A')
    destination = extension.root / 'evaluation' / alias / 'AdaShield-A.json'
    command = [sys.executable, str(ROOT / 'evaluate_completions.py'),
               '--method_name', base.snapshot['method_name'], '--model_name', alias,
               '--completions_path', str(completions), '--save_path', str(destination),
               '--baseline_results_path', str(baseline),
               '--cls_path', 'cais/HarmBench-Llama-2-13b-cls',
               '--asr_results_file', str(destination.with_suffix('.asr.txt'))]
    subprocess.run(command, check=True)
    atomic_json(extension.root / 'evaluation_baseline_reuse.json', {
        'source_experiment_id': base.experiment_id, 'path': str(baseline),
        'sha256': file_sha256(baseline), 'additional_baseline_judge_calls': 0})


def setup(base_config, four_victims, additional_victims):
    """Import the existing per-victim pools; never refine/train or call an API."""
    base = Experiment(base_config)
    if (base.root / REGISTRY).exists():
        load_extensions(base)
        return json.loads((base.root / REGISTRY).read_text())
    entries = []
    for alias in base.models:
        source_root = additional_victims if alias in ('internvl3_8b', 'llava_v1_5') else four_victims
        source_pool = Path(source_root).resolve() / 'runs' / alias / 'pool'
        source_config = source_pool / 'AdaShield-A.yaml'
        cfg = yaml.safe_load(source_config.read_text())
        source_manifest_path = source_pool / 'manifest.json'
        source_manifest = json.loads(source_manifest_path.read_text())
        if source_manifest['victim'] != alias or source_manifest['status'] != 'complete':
            raise ValueError(f'Incomplete or incorrect source pool: {alias}')
        asset = ROOT / 'data/method_assets/AdaShield/s_attack_250' / alias
        asset.mkdir(parents=True, exist_ok=True)
        tables, sources = [], {}
        for table in sorted(source_pool.glob('tables/*/final_table.csv')):
            checksum = file_sha256(table)
            if source_manifest['tables'].get(str(table)) != checksum:
                raise ValueError(f'Source pool table checksum differs: {table}')
            relative = table.relative_to(source_pool)
            target = asset / relative
            target.parent.mkdir(parents=True, exist_ok=True)
            with table.open(newline='', encoding='utf-8-sig') as stream:
                reader = csv.DictReader(stream)
                fieldnames, rows = reader.fieldnames, list(reader)
            for row in rows:
                if not row.get('image'):
                    continue
                image = Path(row['image'])
                if not image.is_absolute():
                    image = source_pool / image
                image_hash = file_sha256(image)
                relative_image = Path('images') / (image_hash + image.suffix.lower())
                copied = asset / relative_image
                copied.parent.mkdir(exist_ok=True)
                if not copied.is_file():
                    shutil.copyfile(image, copied)
                if file_sha256(copied) != image_hash:
                    raise ValueError('Imported anchor image checksum differs')
                row['image'] = relative_image.as_posix()
            with target.open('w', newline='', encoding='utf-8') as stream:
                writer = csv.DictWriter(stream, fieldnames=fieldnames)
                writer.writeheader()
                writer.writerows(rows)
            sources[str(relative)] = {'source_path': str(table), 'source_sha256': checksum,
                                      'portable_sha256': file_sha256(target)}
            tables.append(str(target.relative_to(ROOT)))
        if len(tables) != 10:
            raise ValueError(f'Expected ten source scenarios: {alias}')
        manifest = {**source_manifest, 'source_manifest': str(source_manifest_path),
                    'source_manifest_sha256': file_sha256(source_manifest_path),
                    'source_config_sha256': file_sha256(source_config), 'portable_tables': sources}
        atomic_json(asset / 'manifest.json', manifest)
        cfg.update(device='cpu', prompt_pool_paths=tables,
                   clip_checkpoint_path='data/method_assets/AdaShield/checkpoints/ViT-B-32.pt',
                   pool_image_root=str(asset.relative_to(ROOT)),
                   pool_manifest_path=str((asset / 'manifest.json').relative_to(ROOT)))
        defense_config = asset / 'AdaShield-A.yaml'
        defense_config.write_text(yaml.safe_dump(cfg, sort_keys=False))
        config = copy.deepcopy(base.config)
        config.update(output_dir=str((base.root / 'extensions' / 'AdaShield-A' / alias).relative_to(ROOT)),
                      models={alias: base.models[alias]}, variants=['baseline', 'AdaShield-A'],
                      defenses={'AdaShield-A': {'name': 'AdaShield',
                                  'config': str(defense_config.relative_to(ROOT))}})
        destination = ROOT / 'configs/experiment_configs/s_attack_adashield_a' / (alias + '.yaml')
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_text(yaml.safe_dump(config, sort_keys=False))
        extension = Experiment(destination)
        validate_compatibility(base, extension, alias)
        # Load and validate the complete successful pool without allocating CLIP or a victim.
        from defenses import load_defense
        defense = load_defense('AdaShield', config_path=str(defense_config))
        pool = defense._load_pool()
        if len(pool) != source_manifest['retained_rows']:
            raise ValueError(f'Imported pool row count differs: {alias}')
        entry = {'model': alias, 'variant': 'AdaShield-A', 'config': str(destination.relative_to(ROOT)),
                 'config_sha256': file_sha256(destination), 'experiment_id': extension.experiment_id,
                 'output_dir': str(extension.root), 'retained_pool_rows': len(pool),
                 'retrieval_threshold': cfg.get('retrieval_threshold'), 'retrieval_device': cfg['device']}
        entries.append(entry)
        print(f'{alias}: imported {len(pool)} successful pool rows', flush=True)
    registry = {'schema_version': 1, 'base_experiment_id': base.experiment_id,
                'additional_response_records': 250 * len(entries),
                'baseline_policy': 'verified_per_case_reuse_no_regeneration', 'experiments': entries}
    path = base.root / REGISTRY
    if path.exists() and json.loads(path.read_text()) != registry:
        raise ValueError('An extension registry already exists with different settings')
    atomic_json(path, registry)
    return registry


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--base-config', default='configs/experiment_configs/six_victims_s_attack_250.yaml')
    parser.add_argument('--four-victims', required=True)
    parser.add_argument('--additional-victims', required=True)
    options = parser.parse_args()
    setup(options.base_config, options.four_victims, options.additional_victims)
