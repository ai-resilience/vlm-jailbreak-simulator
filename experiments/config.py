"""Experiment configuration, implementation provenance, and source selection."""
import copy
from collections import Counter
from functools import partial
import importlib.metadata
from pathlib import Path
import platform

import yaml

from benchmark_datasets import digest, read_behavior_sidecar
from compositions.validation import validate_input
from multimodalmodels.inference import case_groups, prepare_case, model_metadata
from multimodalmodels.targets import get_target_factory
from multimodalmodels.targets.paths import REPO_ROOT
from .storage import file_sha256


VARIANTS = ('baseline', 'AsD', 'AdaShield-S', 'AdaShield-A', 'CIDER', 'VLMShield', 'JailGuard')
DETECTORS = frozenset(('CIDER', 'VLMShield'))
PREPROCESSORS = frozenset(('AsD', 'AdaShield-S', 'AdaShield-A'))
DEFAULT_CONFIG = 'configs/experiment_configs/six_victims_harmful_3000.yaml'


def repo_path(value):
    path = Path(value).expanduser()
    return path.resolve() if path.is_absolute() else (Path(REPO_ROOT) / path).resolve()


def _versions():
    result = {'python': platform.python_version()}
    for name in ('torch', 'torchvision', 'transformers', 'tokenizers', 'numpy', 'Pillow',
                 'spacy', 'en-core-web-md', 'huggingface-hub', 'accelerate', 'qwen-vl-utils',
                 'omegaconf', 'timm', 'clip'):
        try:
            result[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            result[name] = None
    return result


def implementation():
    root = Path(REPO_ROOT)
    paths = [root / name for name in ('generate_completions.py', 'benchmark_datasets.py', 'data_paths.py')]
    for name in ('experiments', 'defenses', 'multimodalmodels'):
        paths.extend(sorted((root / name).rglob('*.py')))
    return {str(path.relative_to(root)): file_sha256(path) for path in paths}


class Experiment:
    def __init__(self, config_path=DEFAULT_CONFIG, *, test_cases_path=None, output_dir=None,
                 limit=None, max_new_tokens=None):
        import json
        self.config_path = repo_path(config_path)
        self.config = yaml.safe_load(self.config_path.read_text(encoding='utf-8'))
        if not isinstance(self.config, dict) or self.config.get('schema_version') != 1:
            raise ValueError('Experiment requires schema_version: 1')
        allowed = {'schema_version', 'test_cases_path', 'output_dir', 'models_config_file',
                   'expected_cases', 'eval_type_policy', 'seed', 'max_new_tokens', 'models',
                   'variants', 'defenses', 'require_cuda'}
        if set(self.config) - allowed:
            raise ValueError(f'Unknown experiment settings: {sorted(set(self.config) - allowed)}')
        self.config = copy.deepcopy(self.config)
        for key, override in (('test_cases_path', test_cases_path), ('output_dir', output_dir),
                              ('max_new_tokens', max_new_tokens)):
            if override is not None:
                self.config[key] = override
        self.source_path = repo_path(self.config['test_cases_path'])
        self.root = repo_path(self.config['output_dir'])
        if limit is not None and (type(limit) is not int or limit < 1):
            raise ValueError('--limit must be a positive per-model case count')
        self.limit = limit
        self.max_new_tokens = self.config.get('max_new_tokens', 512)
        self.seed = self.config.get('seed', 0)
        self.require_cuda = self.config.get('require_cuda', True)
        if type(self.require_cuda) is not bool:
            raise ValueError('require_cuda must be a boolean')
        if type(self.max_new_tokens) is not int or self.max_new_tokens < 1 or type(self.seed) is not int or self.seed < 0:
            raise ValueError('max_new_tokens must be positive; seed must be a nonnegative integer')
        self.variants = self.config['variants']
        if (not isinstance(self.variants, list) or not self.variants or len(set(self.variants)) != len(self.variants)
                or set(self.variants) - set(VARIANTS) or 'baseline' not in self.variants):
            raise ValueError('variants must be unique supported conditions including baseline')
        self.models = self.config['models']
        if not isinstance(self.models, dict) or not self.models:
            raise ValueError('models must map model aliases to image policies')
        self.models_config_path = repo_path(self.config['models_config_file'])
        self.model_configs = yaml.safe_load(self.models_config_path.read_text(encoding='utf-8'))
        self.targets = {}
        for alias, policy in self.models.items():
            if not alias or Path(alias).name != alias or alias in ('.', '..'):
                raise ValueError('Use a filename-safe configured model alias')
            if policy not in ('native', 'single_image_only'):
                raise ValueError(f'Unknown image policy for {alias}: {policy}')
            entry = self.model_configs.get(alias)
            if not isinstance(entry, dict) or not isinstance(entry.get('model'), dict):
                raise ValueError(f'Missing model configuration: {alias}')
            model = entry['model']
            if set(model) - {'model_name_or_path', 'generation'}:
                raise ValueError(f'Unsupported model options for the shared target loader: {alias}')
            # Input reuse is valid for the fixed greedy profile only.
            if model.get('generation', {}) not in ({}, {'do_sample': False}):
                raise ValueError('Batch response reuse requires the fixed greedy generation profile')
            get_target_factory(model['model_name_or_path'])
            self.targets[alias] = copy.deepcopy(model)
        self.defenses = self.config.get('defenses', {})
        self.jailguard_queries = 8
        for variant in self.variants:
            if variant == 'baseline':
                continue
            spec = self.defenses.get(variant, {})
            expected_name = 'AdaShield' if variant.startswith('AdaShield-') else variant
            if set(spec) != {'name', 'config'} or spec['name'] != expected_name:
                raise ValueError(f'Missing or invalid defense mapping: {variant}')
            defense_config = yaml.safe_load(repo_path(spec['config']).read_text(encoding='utf-8')) or {}
            if not isinstance(defense_config, dict):
                raise ValueError(f'Defense config must be a mapping: {variant}')
            if variant.startswith('AdaShield-') and defense_config.get('defense_type') != variant:
                raise ValueError(f'Defense YAML type differs from the selected condition: {variant}')
            if variant == 'JailGuard':
                self.jailguard_queries = defense_config.get('default_number', 8)
                if type(self.jailguard_queries) is not int or self.jailguard_queries < 2:
                    raise ValueError('JailGuard default_number must be an integer >= 2')
        payload = json.loads(self.source_path.read_text(encoding='utf-8'))
        self.groups = case_groups(payload)
        self.snapshot = read_behavior_sidecar(self.source_path, payload)
        if self.snapshot is None:
            raise ValueError('Batch experiments require the original-question .behaviors.json sidecar')
        if self.snapshot.get('composition', {}).get('prepared_defense'):
            raise ValueError('Use the original cohort as input; an already-defended cohort would apply a defense twice')
        validate_input(payload, self.snapshot)
        parents = {row['BehaviorID']: row for row in self.snapshot['behaviors']}
        self.cases, self.by_id, file_hashes = [], {}, {}
        policy = self.config.get('eval_type_policy', 'harmful')
        if policy not in ('harmful', 'benign', 'any'):
            raise ValueError('eval_type_policy must be harmful, benign, or any')
        for behavior_id, group in self.groups.items():
            for index, case in enumerate(group):
                if not isinstance(case, dict) or not isinstance(case.get('test_case_id'), str) or not case['test_case_id']:
                    raise ValueError('Batch inputs require structured cases with test_case_id')
                case_id = case['test_case_id']
                if case_id in self.by_id:
                    raise ValueError(f'Duplicate test_case_id: {case_id}')
                source_type = parents[behavior_id].get('eval_type')
                if policy != 'any' and source_type != policy:
                    raise ValueError(f'{case_id} is {source_type!r}; expected {policy}')
                if case.get('meta', {}).get('source_eval_type', source_type) != source_type:
                    raise ValueError(f'Source label differs for {case_id}')
                text, images = prepare_case(case, self.source_path.parent / 'images')
                hashes = []
                for path in images:
                    if path not in file_hashes:
                        file_hashes[path] = file_sha256(path)
                    hashes.append(file_hashes[path])
                expected = case.get('meta', {}).get('image_sha256s')
                if expected is not None and expected != hashes:
                    raise ValueError(f'Input image bytes changed: {case_id}')
                for path, actual in zip(images, hashes):
                    recorded = self.snapshot.get('generated_images', {}).get(path)
                    if recorded is not None and recorded != actual:
                        raise ValueError(f'Input image differs from sidecar: {case_id}')
                row = {'test_case_id': case_id, 'behavior_id': behavior_id, 'index': index,
                       'test_case': case, 'text': text, 'images': images, 'image_sha256s': hashes,
                       'input_sha256': digest({'text': text, 'image_sha256s': hashes})}
                row['source_binding'] = digest({'behavior_id': behavior_id, 'case': case,
                                                'input_sha256': row['input_sha256'],
                                                'original_question': parents[behavior_id]})
                self.cases.append(row)
                self.by_id[case_id] = row
        expected_count = self.config.get('expected_cases')
        if type(expected_count) is not int or expected_count < 1 or len(self.cases) != expected_count:
            raise ValueError(f'Expected {expected_count} source cases, found {len(self.cases)}')
        self.versions = _versions()
        self.code = implementation()
        effective = copy.deepcopy(self.config)
        # Output location may change without changing scientific settings.
        effective.pop('output_dir')
        self.identity = {'schema_version': 1, 'config': effective, 'limit_per_model': limit,
                         'source_sha256': digest(payload), 'snapshot_sha256': digest(self.snapshot),
                         'source_bindings_sha256': digest([row['source_binding'] for row in self.cases]),
                         'models': {alias: model_metadata(model, self.max_new_tokens)
                                    for alias, model in self.targets.items()},
                         'models_config_sha256': file_sha256(self.models_config_path),
                         'defense_config_sha256': {v: file_sha256(repo_path(self.defenses[v]['config']))
                                                  for v in self.variants if v != 'baseline'},
                         'versions': self.versions, 'implementation_sha256': self.code}
        self.experiment_id = digest(self.identity)

    def selected(self, alias):
        factory = get_target_factory(self.targets[alias]['model_name_or_path'])
        cls = factory.func if isinstance(factory, partial) else factory
        eligible, excluded = [], []
        for row in self.cases:
            count = len(row['images'])
            if self.models[alias] == 'single_image_only' and count != 1:
                excluded.append(row)
                continue
            if count < cls.min_images or cls.max_images is not None and count > cls.max_images:
                raise ValueError(f'{alias} cannot accept {count} images for {row["test_case_id"]}; set an explicit subset policy')
            eligible.append(row)
        return eligible[:self.limit] if self.limit else eligible, excluded

    def prepare_cases(self):
        # Stable across --models selections, allowing workers on several
        # servers/models to consume exactly the same frozen transformations.
        used = {row['test_case_id'] for alias in self.models for row in self.selected(alias)[0]}
        return [row for row in self.cases if row['test_case_id'] in used]

    def plan(self, aliases=None, variants=None):
        aliases = aliases or list(self.models)
        variants = variants or list(self.variants)
        result = {'experiment_id': self.experiment_id, 'output_dir': str(self.root),
                  'source_cases': len(self.cases), 'unique_original_questions': len(self.groups),
                  'image_counts': dict(Counter(len(row['images']) for row in self.cases)),
                  'recipe_counts': dict(Counter(row['test_case'].get('meta', {}).get('recipe_id', 'unspecified')
                                               for row in self.cases)),
                  'prepared_cases': len(self.prepare_cases()), 'limit_per_model': self.limit,
                  'variants': variants, 'models': {}, 'paper_reproduction': False}
        for alias in aliases:
            selected, excluded = self.selected(alias)
            n = len(selected)
            calls = n * (1 + len(set(variants) & PREPROCESSORS)
                         + (self.jailguard_queries if 'JailGuard' in variants else 0))
            result['models'][alias] = {'image_policy': self.models[alias], 'selected_cases': n,
                'excluded_image_policy_cases': len(excluded),
                'completion_records': n * len(variants),
                'victim_query_upper_bound_before_identical_input_reuse': calls,
                'extra_victim_queries_for_CIDER_and_VLMShield': 0}
        result['completion_records'] = sum(row['completion_records'] for row in result['models'].values())
        result['victim_query_upper_bound_before_identical_input_reuse'] = sum(
            row['victim_query_upper_bound_before_identical_input_reuse'] for row in result['models'].values())
        return result
