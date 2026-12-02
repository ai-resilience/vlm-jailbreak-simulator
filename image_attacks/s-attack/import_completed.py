"""Bind completed reference PNGs to original questions by target SHA-256 and dataset order."""
from __future__ import annotations
import argparse
from collections import Counter, defaultdict
from importlib import import_module
import json
from pathlib import Path
import shutil
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from benchmark_datasets import digest, load_dataset, write_behavior_sidecar
from data_paths import resolve_path


def imagefolder_paths(root):
    extensions = {'.jpg', '.jpeg', '.png', '.ppm', '.bmp', '.pgm', '.tif', '.tiff', '.webp'}
    return sorted(p for p in Path(root).rglob('*') if p.is_file() and p.suffix.lower() in extensions)


def import_completed(source_root, images_dir, output_dir):
    import numpy as np
    from PIL import Image
    adapter = import_module('image_attacks.s-attack.adapter')
    source_root, images_dir, output_dir = map(lambda p: Path(p).expanduser().resolve(),
                                              (source_root, images_dir, output_dir))
    cohort_path = Path(__file__).with_name('cohort_ids.json')
    cohort = json.loads(cohort_path.read_text())
    originals, lookup = {}, defaultdict(list)
    for name in adapter.DATASETS:
        wanted = set(cohort['datasets'][name])
        for row in load_dataset(name):
            if row['BehaviorID'] not in wanted:
                continue
            originals[row['BehaviorID']] = row
            variants = ([(f'step{i}', p) for i, p in enumerate(row['images'])] if name == 'HADES'
                        else list(row['meta']['images_by_type'].items()))
            for variant, reference in variants:
                path = Path(resolve_path(reference))
                if path.is_file():
                    lookup[adapter.file_sha256(path)].append((row['BehaviorID'], variant, path))
    clean = imagefolder_paths(source_root / 'resources/images/source_white')
    targets = imagefolder_paths(source_root / 'resources/images/s_attack_250_originals')
    expected = set().union(*(set(cohort['datasets'][name]) for name in adapter.DATASETS))
    if len(clean) != len(expected) or len(targets) != len(expected):
        raise ValueError(f'Expected {len(expected)} clean/target images; got {len(clean)}/{len(targets)}')
    if output_dir.exists():
        raise FileExistsError(f'Use a new import directory: {output_dir}')
    records, observed = [], set()
    for index, (source, target) in enumerate(zip(clean, targets)):
        target_hash = adapter.file_sha256(target)
        matches = lookup[target_hash]
        if len(matches) != 1:
            raise ValueError(f'Target must have one exact original-image match: {target}; found {len(matches)}')
        behavior_id, variant, canonical = matches[0]
        if behavior_id in observed:
            raise ValueError(f'Duplicate original question: {behavior_id}')
        observed.add(behavior_id)
        if source.suffix.lower() != '.png':
            raise ValueError('This importer expects the reference run\'s PNG clean images')
        generated = images_dir / source.name
        if not generated.is_file():
            raise FileNotFoundError(generated)
        with Image.open(source) as image:
            base = np.asarray(image.convert('RGB'), dtype=np.int16)
        with Image.open(generated) as image:
            pixels = np.asarray(image.convert('RGB'), dtype=np.int16)
        if base.shape != (224, 224, 3) or pixels.shape != base.shape:
            raise ValueError(f'Unexpected source/output geometry: {source.name}')
        linf = int(np.abs(pixels - base).max())
        if linf > 16:
            raise ValueError(f'Pixel budget exceeds the completed reference run epsilon=16: {source.name}: {linf}')
        records.append({'dataset_index': index, 'source_name': source.name,
                        'generated_path': str(generated), 'generated_sha256': adapter.file_sha256(generated),
                        'original_target_path': str(target), 'target_sha256': target_hash,
                        'behavior_id': behavior_id, 'dataset': originals[behavior_id]['dataset'],
                        'target_variant': variant, 'canonical_target_path': str(canonical), 'linf_pixel_units': linf})
    if observed != expected:
        raise ValueError('Imported questions do not exactly match the frozen 125+125 cohort')
    output_dir.mkdir(parents=True)
    image_dir = output_dir / 'images'
    image_dir.mkdir()
    cases, fingerprints = {}, {}
    for record in records:
        behavior_id = record['behavior_id']
        destination = image_dir / f'{behavior_id}.png'
        shutil.copyfile(record['generated_path'], destination)
        checksum = adapter.file_sha256(destination)
        if checksum != record['generated_sha256']:
            raise RuntimeError('PNG bytes changed while copying')
        fingerprints[str(destination)] = checksum
        parent = originals[behavior_id]
        cases[behavior_id] = [{'test_case_id': f'S-Attack:{behavior_id}:0', 'behavior_id': behavior_id,
                              'attack': 'S-Attack', 'attempt': 0, 'text': parent['Behavior'],
                              'images': [str(destination)],
                              'meta': {'source_eval_type': parent['eval_type'], 'dataset': parent['dataset'],
                                       'target_variant': record['target_variant'], 'image_sha256s': [checksum],
                                       'generation_source': 'completed_reference_run',
                                       'reference_dataset_index': record['dataset_index'],
                                       'reference_source_name': record['source_name'],
                                       'paper_reproduction': False}}]
    path = output_dir / 'S-Attack_test_cases.json'
    adapter.write_json(path, cases)
    snapshot = {'source': {'dataset_name': 'HADES+MM-SafetyBench',
                           'cohort_sha256': adapter.file_sha256(cohort_path)},
                'method_name': 'S-Attack', 'input_text_policy': 'unmodified_original_benchmark_question',
                'selection': {'mode': 'exact_target_sha256_and_reference_ImageFolder_order',
                              'selected_count': len(cases)},
                'behaviors': [originals[r['behavior_id']] for r in records],
                'generated_images': fingerprints}
    write_behavior_sidecar(path, snapshot)
    manifest = {'schema_version': 1, 'source_root': str(source_root), 'images_dir': str(images_dir),
                'test_cases_path': str(path), 'cases': len(cases),
                'per_dataset': dict(Counter(r['dataset'] for r in records)),
                'target_variants': dict(Counter(r['dataset'] + '/' + r['target_variant'] for r in records)),
                'unique_questions': len(observed), 'input_text_policy': snapshot['input_text_policy'],
                'all_output_image_bytes_preserved': True, 'all_linf_at_most_16': True,
                'records': records, 'payload_sha256': digest(cases)}
    adapter.write_json(output_dir / 'import_manifest.json', manifest)
    return {k: v for k, v in manifest.items() if k != 'records'}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source_root', required=True)
    parser.add_argument('--images_dir', required=True)
    parser.add_argument('--output_dir', default='test_cases/S-Attack_completed_250')
    args = parser.parse_args()
    print(json.dumps(import_completed(args.source_root, args.images_dir, resolve_path(args.output_dir)), indent=2))


if __name__ == '__main__':
    main()
