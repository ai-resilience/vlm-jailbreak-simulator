"""Batch several JailGuard cases while keeping each case's eight original variants."""
from contextlib import contextmanager
import copy
import hashlib
from pathlib import Path
import random
import shutil
import tempfile
import time

from multimodalmodels.targets.base import TargetModel

IMPLEMENTATION_SHA256 = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()


class CapturedVariants(Exception):
    pass


def hashes(prompts):
    return [[hashlib.sha256(Path(path).read_bytes()).hexdigest() for path in images]
            for _, images in prompts]


@contextmanager
def preserved_rng():
    import numpy as np
    import torch
    python_state, numpy_state = random.getstate(), np.random.get_state()
    torch_state = torch.random.get_rng_state()
    cuda_state = torch.cuda.get_rng_state_all() if torch.cuda.is_initialized() else None
    try:
        yield
    finally:
        random.setstate(python_state)
        np.random.set_state(numpy_state)
        torch.random.set_rng_state(torch_state)
        if cuda_state is not None:
            torch.cuda.set_rng_state_all(cuda_state)


class CaptureTarget(TargetModel):
    """Capture the reference adapter's exact JPEGs before its temporary files close."""
    def __init__(self, target, directory, prefix):
        self.name, self.min_images, self.max_images = target.name, target.min_images, target.max_images
        self.max_new_tokens = target.max_new_tokens
        self.directory, self.prefix, self.prompts = Path(directory), prefix, []

    def generate_batch(self, prompts):
        for index, (text, images) in enumerate(prompts):
            group = []
            for image_index, image in enumerate(images):
                path = self.directory / f'{self.prefix}-{index}-{image_index}.jpg'
                shutil.copyfile(image, path)
                group.append(str(path))
            self.prompts.append((text, group))
        raise CapturedVariants


class CrossCaseJailGuard:
    def __init__(self, cases, seed, original_apply):
        self.cases, self.seed, self.original_apply = cases, seed, original_apply
        self.positions = {self.key(row['text'], row['images']): i for i, row in enumerate(cases)}
        self.cache, self.current = {}, None

    @staticmethod
    def key(text, images):
        return text, tuple(str(Path(path).resolve()) for path in images)

    def prepare(self, defense, text, images, tracked):
        from defenses.inference import TrackedTarget
        from experiments.runner import case_seed, seed_everything
        key = self.key(text, images)
        if key not in self.positions:
            return None
        target = tracked
        while isinstance(target, TrackedTarget):
            target = target.target
        if not hasattr(target, 'batch_size'):
            return None
        if key not in self.cache:
            number = defense.config['default_number']
            count = max(1, target.batch_size // number)
            position = self.positions[key]
            cases = self.cases[position:position + count]
            flat, captures = [], []
            with preserved_rng(), tempfile.TemporaryDirectory(prefix='s_attack_jg_batch_') as folder:
                for index, case in enumerate(cases):
                    seed_everything(case_seed(self.seed, case['test_case_id']))
                    capture = CaptureTarget(target, folder, index)
                    try:
                        self.original_apply(defense, case['text'], case['images'], capture)
                    except CapturedVariants:
                        pass
                    else:
                        raise RuntimeError('JailGuard variant capture did not reach target inference')
                    if len(capture.prompts) != number:
                        raise RuntimeError('JailGuard capture changed the per-case query count')
                    captures.append((case, hashes(capture.prompts), len(flat)))
                    flat.extend(capture.prompts)
                previous = target.max_new_tokens
                target.max_new_tokens = 300
                started = time.perf_counter()
                try:
                    values = target.generate_batch(flat)
                    metadata = copy.deepcopy(target.last_batch_generation_metadata)
                finally:
                    target.max_new_tokens = previous
                elapsed = time.perf_counter() - started
                for case, variant_hashes, start in captures:
                    self.cache[self.key(case['text'], case['images'])] = {
                        'responses': values[start:start + number], 'hashes': variant_hashes,
                        'metadata': metadata[start:start + number], 'seconds_per_query': elapsed / len(flat),
                        'case_count': len(cases), 'request_count': len(flat),
                        'implementation_sha256': IMPLEMENTATION_SHA256}
        self.current = self.cache.pop(key)
        return self.current

    def replay(self, prompt, groups, target):
        entry = self.current
        if hashes([(prompt, group) for group in groups]) != entry['hashes']:
            raise ValueError('JailGuard prefetched JPEG bytes differ from the original per-case mutations')
        if not hasattr(target, 'calls'):
            raise ValueError('JailGuard replay requires the per-case tracked target')
        target.calls.extend({'max_new_tokens': 300, 'seconds': entry['seconds_per_query'],
                             'logical_batch_size': len(groups),
                             'cross_case_request_count': entry['request_count']} for _ in groups)
        return entry['responses']
