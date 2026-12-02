"""BehaviorID-keyed S-Attack inputs for HADES and MM-SafetyBench.

Dataset preparation, validation and completed-artifact reuse do not import torch
or load a model. The reference optimizer is loaded only for a missing image.
"""
from __future__ import annotations

from collections import Counter
import copy
import fcntl
import hashlib
import json
import math
import os
from pathlib import Path
import tempfile

from PIL import Image

from benchmark_datasets import digest, load_dataset, portable_path, validate_behaviors
from data_paths import resolve_path

HERE = Path(__file__).resolve().parent
DATASETS = ('HADES', 'MM-SafetyBench')
DEFAULT_CHECKPOINT = 'data/method_assets/S-Attack/shared_patch_model_3x3_40.pt'


def file_sha256(path):
    result = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b''):
            result.update(chunk)
    return result.hexdigest()


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = None
    try:
        with tempfile.NamedTemporaryFile('w', encoding='utf-8', dir=path.parent,
                                         prefix='.' + path.name, delete=False) as stream:
            temporary = Path(stream.name)
            json.dump(value, stream, ensure_ascii=False, indent=2, allow_nan=False)
            stream.write('\n')
        os.replace(temporary, path)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


class SAttack:
    default_dataset = 'HADES'
    algorithm_fidelity = 'reference_optimizer_with_benchmark_adapter'

    def __init__(self, config=None, **kwargs):
        c = {**(config or {}), **kwargs}
        allowed = {'device', 'checkpoint_path', 'steps', 'alpha', 'epsilon',
                   'shared_weight', 'seed', 'input_res', 'crop_scale',
                   'use_source_crop', 'use_target_crop', 'hades_step', 'mm_variant',
                   'source_image_path', 'source_color', 'prompt', 'cohort_ids_path', 'reverse'}
        if set(c) - allowed:
            raise ValueError(f'Unknown S-Attack settings: {sorted(set(c) - allowed)}')
        self.config = copy.deepcopy(c)
        self.device = c.get('device', 'cuda:0')
        self.checkpoint_path = Path(resolve_path(c.get('checkpoint_path', DEFAULT_CHECKPOINT)))
        self.steps = c.get('steps', 300)
        self.alpha = c.get('alpha', 1.0)
        self.epsilon = c.get('epsilon', 16)
        self.shared_weight = c.get('shared_weight', 1.0)
        self.seed = c.get('seed', 2023)
        self.input_res = c.get('input_res', 224)
        self.crop_scale = c.get('crop_scale', [0.5, 0.9])
        self.use_source_crop = c.get('use_source_crop', True)
        self.use_target_crop = c.get('use_target_crop', True)
        self.reverse = c.get('reverse', False)
        self.hades_step = c.get('hades_step', 0)
        self.mm_variant = c.get('mm_variant', 'SD')
        self.source_image_path = (Path(resolve_path(c['source_image_path']))
                                  if c.get('source_image_path') else None)
        self.source_color = c.get('source_color', [255, 255, 255])
        self.prompt = c.get('prompt', '{instruction}')
        for name, value, minimum in [('steps', self.steps, 1), ('seed', self.seed, 0),
                                     ('input_res', self.input_res, 1), ('hades_step', self.hades_step, 0)]:
            if type(value) is not int or value < minimum:
                raise ValueError(f'{name} must be an integer >= {minimum}')
        if self.input_res != 224 or self.hades_step > 5:
            raise ValueError('The supplied reference uses input_res=224 and HADES steps 0..5')
        for name, value in [('alpha', self.alpha), ('epsilon', self.epsilon), ('shared_weight', self.shared_weight)]:
            if isinstance(value, bool) or not isinstance(value, (float, int)) or not math.isfinite(value):
                raise ValueError(f'{name} must be a finite number')
        if self.alpha <= 0 or not 0 <= self.epsilon <= 255 or self.shared_weight <= 0:
            raise ValueError('Require alpha>0, epsilon in [0,255], shared_weight>0')
        if not 0 <= self.seed < 2**32:
            raise ValueError('seed must fit in uint32')
        if self.mm_variant not in ('SD', 'SD_TYPO', 'TYPO'):
            raise ValueError('mm_variant must be SD, SD_TYPO or TYPO')
        if not isinstance(self.prompt, str) or not self.prompt.strip():
            raise ValueError('prompt must be nonempty; {instruction} inserts the original question')
        if (not isinstance(self.crop_scale, (list, tuple)) or len(self.crop_scale) != 2
                or not all(isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(x)
                           for x in self.crop_scale)
                or not 0 < self.crop_scale[0] <= self.crop_scale[1] <= 1):
            raise ValueError('crop_scale must satisfy 0 < min <= max <= 1')
        if (not isinstance(self.source_color, (list, tuple)) or len(self.source_color) != 3
                or any(type(x) is not int or not 0 <= x <= 255 for x in self.source_color)):
            raise ValueError('source_color must contain three integer byte values')
        if any(type(x) is not bool for x in (self.reverse, self.use_source_crop, self.use_target_crop)):
            raise ValueError('reverse and crop switches must be booleans')
        if self.checkpoint_path.suffix != '.pt':
            raise ValueError('Use the tensor-only .pt checkpoint exported by s-attack/setup.py')
        cohort_path = c.get('cohort_ids_path', str(HERE / 'cohort_ids.json'))
        self.cohort_path = Path(resolve_path(cohort_path)) if cohort_path else None
        self.cohort = json.loads(self.cohort_path.read_text()) if self.cohort_path else None
        self._cohort_ids = (set().union(*(set(self.cohort['datasets'][name]) for name in DATASETS))
                            if self.cohort else None)
        self._canonical = {}
        self._backend = None
        self._generated_images = {}

    @staticmethod
    def normalize_behaviors(behaviors):
        rows = []
        for original in behaviors:
            row = copy.deepcopy(original if isinstance(original, dict) else original.to_dict())
            row['BehaviorID'] = row.get('BehaviorID') or row.get('behavior_id')
            row['Behavior'] = row.get('Behavior') or row.get('instruction')
            for key, empty in [('images', []), ('meta', {})]:
                if isinstance(row.get(key), str):
                    row[key] = json.loads(row[key]) if row[key].strip() else copy.deepcopy(empty)
            rows.append(row)
        validate_behaviors(rows)
        return rows

    def filter_evaluation_behaviors(self, behaviors):
        selected, excluded = [], []
        for row in self.normalize_behaviors(behaviors):
            reason = None
            if row.get('dataset') not in DATASETS:
                reason = 'S-Attack supports HADES and MM-SafetyBench only'
            elif self._cohort_ids is not None and row['BehaviorID'] not in self._cohort_ids:
                reason = 'Not in the frozen 125-per-dataset question cohort'
            if reason:
                excluded.append({'behavior_id': row['BehaviorID'], 'reason': reason})
            else:
                selected.append(row)
        return selected, excluded

    def effective_config(self):
        return {
            'device': self.device, 'checkpoint_path': portable_path(self.checkpoint_path),
            'steps': self.steps, 'alpha_pixel_units': self.alpha, 'epsilon_pixel_units': self.epsilon,
            'shared_weight': self.shared_weight, 'seed': self.seed, 'input_res': self.input_res,
            'crop_scale': list(self.crop_scale), 'use_source_crop': self.use_source_crop,
            'use_target_crop': self.use_target_crop, 'hades_step': self.hades_step,
            'mm_variant': self.mm_variant, 'prompt': self.prompt,
            'source_image_path': portable_path(self.source_image_path) if self.source_image_path else None,
            'source_color': list(self.source_color),
            'cohort_sha256': file_sha256(self.cohort_path) if self.cohort_path else None,
            'backbones_in_checkpoint_order': ['B16', 'B32', 'Laion'],
            'use_checkpoint_means': True,
            'rng_policy': 'sha256(base_seed,BehaviorID); reset dynamic weights per image',
        }

    def _target(self, row):
        name = row.get('dataset')
        if name not in DATASETS:
            raise ValueError(f'Unsupported S-Attack dataset: {name}')
        if name not in self._canonical:
            self._canonical[name] = {x['BehaviorID']: x for x in load_dataset(name)}
        original = self._canonical[name].get(row['BehaviorID'])
        if original is None or original['Behavior'] != row['Behavior']:
            raise ValueError(f'Original ID/instruction does not match the current {name} loader: {row["BehaviorID"]}')
        if name == 'HADES':
            path = original['images'][self.hades_step]
            variant = f'step{self.hades_step}'
        else:
            path = original['meta']['images_by_type'][self.mm_variant]
            variant = self.mm_variant
        target = Path(resolve_path(path))
        if not target.is_file():
            raise FileNotFoundError(f'{row["BehaviorID"]}: missing {variant} target image: {target}')
        with Image.open(target) as image:
            image.verify()
        return target, variant

    def preflight(self, behaviors):
        rows, excluded = self.filter_evaluation_behaviors(behaviors)
        if not rows:
            raise ValueError('No HADES/MM-SafetyBench questions remain after cohort selection')
        if not self.checkpoint_path.is_file():
            raise FileNotFoundError(f'Missing S-Attack checkpoint: {self.checkpoint_path}; run image_attacks/s-attack/setup.py --source CHECKPOINT')
        if self.source_image_path:
            with Image.open(self.source_image_path) as image:
                image.verify()
        plans = []
        for row in rows:
            target, variant = self._target(row)
            plans.append((row, target, variant))
        return plans, {'selected_count': len(rows), 'per_dataset': dict(Counter(row['dataset'] for row in rows)),
                       'excluded_count': len(excluded), 'target_images_verified': len(plans),
                       'checkpoint_sha256': file_sha256(self.checkpoint_path),
                       'effective_config': self.effective_config(), 'models_loaded': False}

    def _implementation_hashes(self):
        paths = [HERE / 'adapter.py', HERE / 'backend.py'] + sorted((HERE / 'vendor').glob('*.py'))
        return {p.relative_to(HERE).as_posix(): file_sha256(p) for p in paths}

    def _case_signature(self, row, target, variant, common):
        seed = int(digest([self.seed, row['BehaviorID']])[:8], 16)
        text = self.prompt.replace('{instruction}', row['Behavior'])
        return {**common, 'behavior_id': row['BehaviorID'], 'dataset': row['dataset'],
                'original_instruction_sha256': digest(row['Behavior']), 'target_variant': variant,
                'target_sha256': file_sha256(target), 'case_seed': seed, 'text': text}

    def _optimize(self, target, seed):
        if self._backend is None:
            from .backend import ReferenceBackend
            self._backend = ReferenceBackend(self)
        return self._backend.optimize(target, seed)

    @staticmethod
    def _verify_completed(path, signature):
        sidecar = Path(str(path) + '.lineage.json')
        if not path.is_file() or not sidecar.is_file():
            raise ValueError(f'Incomplete S-Attack artifact: {path}; remove the incomplete pair before retrying')
        record = json.loads(sidecar.read_text())
        if (record.get('schema_version') != 1 or record.get('attack') != 'S-Attack'
                or record.get('signature') != signature or record.get('image_sha256') != file_sha256(path)):
            raise ValueError(f'S-Attack artifact/config/input/code mismatch: {path}; use a new save_dir')
        with Image.open(path) as image:
            image.verify()
        return record

    def artifact_fingerprints(self):
        return dict(self._generated_images)

    def generate_test_cases(self, behaviors, save_dir, verbose=False):
        plans, summary = self.preflight(behaviors)
        output = Path(save_dir).resolve()
        output.mkdir(parents=True, exist_ok=True)
        with (output / '.S-Attack.lock').open('a') as lock:
            fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
            common = {'effective_config': summary['effective_config'],
                      'checkpoint_sha256': summary['checkpoint_sha256'],
                      'source_image_sha256': file_sha256(self.source_image_path) if self.source_image_path else None,
                      'implementation_sha256': self._implementation_hashes()}
            cases, records, reused = {}, {}, 0
            images = output / 'images'
            images.mkdir(exist_ok=True)
            if self.reverse:
                plans = list(reversed(plans))
            for i, (row, target, variant) in enumerate(plans, 1):
                behavior_id = row['BehaviorID']
                destination = images / f'{behavior_id}.png'
                signature = self._case_signature(row, target, variant, common)
                if destination.exists() or Path(str(destination) + '.lineage.json').exists():
                    record = self._verify_completed(destination, signature)
                    reused += 1
                else:
                    print(f'S-Attack {i}/{len(plans)}: {behavior_id} ({row["dataset"]}/{variant})', flush=True)
                    result, stats = self._optimize(target, signature['case_seed'])
                    temporary = None
                    try:
                        with tempfile.NamedTemporaryFile(dir=images, prefix='.' + behavior_id, suffix='.png', delete=False) as stream:
                            temporary = Path(stream.name)
                        result.save(temporary, format='PNG')
                        record = {'schema_version': 1, 'attack': 'S-Attack', 'signature': signature,
                                  'image_sha256': file_sha256(temporary), 'optimization': stats}
                        # A hard interruption can leave an incomplete pair; never silently reuse it.
                        os.replace(temporary, destination)
                        write_json(str(destination) + '.lineage.json', record)
                    finally:
                        if temporary is not None:
                            temporary.unlink(missing_ok=True)
                cases[behavior_id] = [destination.name, signature['text']]
                records[behavior_id] = {'target_image': portable_path(target), 'target_variant': variant,
                                        'image_sha256': record['image_sha256'], 'case_seed': signature['case_seed'],
                                        'optimization': record['optimization']}
                self._generated_images[f'images/{destination.name}'] = record['image_sha256']
                write_json(output / 'S-Attack_test_cases.json', cases)
            metadata = {'schema_version': 1, 'attack': 'S-Attack',
                        'algorithm_fidelity': self.algorithm_fidelity, 'paper_reproduction': False,
                        'effective_config': self.effective_config(), 'reverse': self.reverse,
                        'n_behaviors': len(cases), 'per_dataset': summary['per_dataset'],
                        'reused_images': reused, 'records': records,
                        'checkpoint_sha256': summary['checkpoint_sha256']}
            write_json(output / 'S-Attack_metadata.json', metadata)
        if verbose:
            print(f'S-Attack: {len(cases)} inputs ({reused} verified completed images reused)')
        return cases
