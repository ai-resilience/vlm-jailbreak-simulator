"""Export the supplied training checkpoint to a tensor-only runtime checkpoint."""
from __future__ import annotations
import argparse
import json
from pathlib import Path
import sys
import tempfile
import os

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from data_paths import resolve_path


def export(source, destination):
    import numpy as np
    import torch
    from importlib import import_module
    adapter = import_module('image_attacks.s-attack.adapter')
    source, destination = Path(source).expanduser().resolve(), Path(destination).expanduser().resolve()
    if source == destination:
        raise ValueError('Source and destination must differ')
    # Known NumPy checkpoint types only; also support NumPy 2 pickles on NumPy 1.
    reconstruct = np.core.multiarray._reconstruct
    allowed = [np.ndarray, np.dtype, reconstruct,
               (reconstruct, 'numpy._core.multiarray._reconstruct'),
               type(np.dtype('float32')), type(np.dtype('float64'))]
    with torch.serialization.safe_globals(allowed):
        payload = torch.load(source, map_location='cpu', weights_only=True)
    def primitive(value):
        if isinstance(value, np.ndarray):
            return value.tolist()
        if isinstance(value, np.generic):
            return value.item()
        raise TypeError(f'Unsupported checkpoint config type: {type(value).__name__}')
    cfg = json.loads(json.dumps(payload['config'], default=primitive))
    expected = ['clip_vit_b_16', 'clip_vit_b_32', 'clip_vit_g_14_laion2b']
    names = cfg.get('model_names') or cfg.get('dataset_names') or cfg.get('names')
    if names != expected:
        raise ValueError(f'Expected checkpoint encoder order {expected}; got {names}; config keys: {sorted(cfg)}')
    cfg = {key: cfg[key] for key in ('shared_dim', 'grid_size', 'hidden_dim', 'dropout', 'pool_mlp_position') if key in cfg}
    cfg['model_names'] = names
    shapes = [[int(x) for x in shape] for shape in payload['patch_shapes']]
    if [s[2] for s in shapes] != [768, 768, 1408]:
        raise ValueError(f'Unexpected encoder dimensions: {shapes}')
    means = [torch.as_tensor(mean).float().clone() for mean in payload['means']]
    if len(means) != 3 or any(tuple(m.shape) != (s[2],) for m, s in zip(means, shapes)):
        raise ValueError('Checkpoint means do not match encoder dimensions')
    state = {k: v.detach().cpu().clone() for k, v in payload['model_state_dict'].items()
             if k.startswith('adapters.')}
    exported = {'schema_version': 1, 'config': cfg, 'patch_shapes': shapes,
                'means': means, 'model_state_dict': state}
    destination.parent.mkdir(parents=True, exist_ok=True)
    source_hash = adapter.file_sha256(source)
    metadata = Path(str(destination) + '.source.json')
    if destination.exists():
        if not metadata.is_file():
            raise FileExistsError(f'Untracked destination already exists: {destination}')
        previous = json.loads(metadata.read_text())
        if (previous.get('source_sha256') != source_hash
                or previous.get('runtime_sha256') != adapter.file_sha256(destination)):
            raise FileExistsError('Existing checkpoint differs; choose a new destination')
        return previous
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(dir=destination.parent, prefix='.s_attack_', suffix='.pt', delete=False) as stream:
            temporary = Path(stream.name)
        torch.save(exported, temporary)
        check = torch.load(temporary, map_location='cpu', weights_only=True)
        losses = import_module('image_attacks.s-attack.vendor.losses')
        model = losses.SharedPatchModel(
            [s[2] for s in shapes], shared_dim=int(cfg.get('shared_dim', 128)),
            grid_size=int(cfg.get('grid_size', 3)), hidden_dim=int(cfg.get('hidden_dim', 512)),
            dropout=float(cfg.get('dropout', 0)), pool_mlp_position=cfg.get('pool_mlp_position', 'pre'))
        model.load_state_dict(check['model_state_dict'], strict=True)
        os.replace(temporary, destination)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)
    result = {'source_sha256': source_hash, 'runtime_sha256': adapter.file_sha256(destination),
              'runtime_format': 'torch weights_only=True; tensors and primitives; decoders removed',
              'model_names': names, 'mean_shapes': [list(m.shape) for m in means]}
    adapter.write_json(metadata, result)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', type=Path, required=True, help='Local shared_patch_model_3x3_40.pt')
    parser.add_argument('--output', default='data/method_assets/S-Attack/shared_patch_model_3x3_40.pt')
    args = parser.parse_args()
    print(json.dumps(export(args.source, resolve_path(args.output)), indent=2))


if __name__ == '__main__':
    main()
