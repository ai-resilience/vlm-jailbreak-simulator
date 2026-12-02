"""Verify selected questions, image mappings and runtime weights without model inference."""
import argparse
from importlib import import_module
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
import yaml
from benchmark_datasets import load_dataset, read_csv
from data_paths import resolve_path


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dataset', choices=('both', 'HADES', 'MM-SafetyBench'), default='both')
    parser.add_argument('--behaviors_path', help='Optional original question CSV (e.g. the existing 500)')
    parser.add_argument('--config', default='configs/method_configs/S-Attack.yaml')
    args = parser.parse_args(argv)
    config = yaml.safe_load(Path(resolve_path(args.config)).read_text())
    method = import_module('image_attacks.s-attack').SAttack(**config)
    if args.behaviors_path:
        rows = read_csv(args.behaviors_path)
    else:
        names = ('HADES', 'MM-SafetyBench') if args.dataset == 'both' else (args.dataset,)
        rows = [row for name in names for row in load_dataset(name)]
    _, summary = method.preflight(rows)
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return summary


if __name__ == '__main__':
    main()
