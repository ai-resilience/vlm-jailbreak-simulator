"""Batch entry point shared by python -m experiments and generate_completions."""
import argparse
import json
from pathlib import Path
import subprocess
import sys

from .config import DEFAULT_CONFIG, DETECTORS, PREPROCESSORS, Experiment
from .runner import (bind_experiment, export_completion, materialize_detector,
                     prepare_variant, run_model, status)
from .storage import atomic_json


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description='Six-victim native experiments with cached defense inputs.')
    parser.add_argument('--config', '--experiment_config', default=DEFAULT_CONFIG, dest='config')
    parser.add_argument('--stage', choices=('plan', 'prepare', 'run', 'responses', 'materialize',
                                           'export', 'status', 'evaluate'), default='plan')
    parser.add_argument('--test_cases_path', help='Override the original standard JSON input + sidecar')
    parser.add_argument('--output_dir', help='New experiment output directory; all relative paths use the repo root')
    parser.add_argument('--models', nargs='+', help='Configured model aliases; omitted means all configured models')
    parser.add_argument('--variants', nargs='+', help='Configured conditions; baseline is added as a dependency')
    parser.add_argument('--limit', type=int, help='Smoke subset per model; requires its own output directory')
    parser.add_argument('--max_new_tokens', type=int, help='Override final generation budget (default YAML: 512)')
    parser.add_argument('--cls_path', default='cais/HarmBench-Llama-2-13b-cls', help='evaluate stage: local ASR judge')
    parser.add_argument('--metrics_only', action='store_true', help='evaluate stage: use existing labels')
    parser.add_argument('--grade_responses', action='store_true', help='evaluate stage: enable optional chat-judge grading')
    parser.add_argument('--judge_model', default='gpt-4o-mini', help='Optional response grading judge (can use an API)')
    args = parser.parse_args(argv)
    if args.limit is not None and args.output_dir is None:
        parser.error('--limit requires a separate --output_dir; full and smoke runs must not share journals')
    if args.stage != 'evaluate' and (args.metrics_only or args.grade_responses):
        parser.error('Evaluation options require --stage evaluate')
    return args


def _select(exp, args):
    aliases = args.models if args.models is not None else list(exp.models)
    variants = args.variants if args.variants is not None else list(exp.variants)
    if not aliases or len(set(aliases)) != len(aliases) or set(aliases) - set(exp.models):
        raise ValueError('Select unique model aliases present in the experiment YAML')
    if not variants or len(set(variants)) != len(variants) or set(variants) - set(exp.variants):
        raise ValueError('Select unique variants enabled in the experiment YAML (AdaShield-A is excluded by default)')
    variants = ['baseline'] + [v for v in exp.variants if v in variants and v != 'baseline']
    return aliases, variants


def evaluate(exp, aliases, variants, args):
    # Export from validated complete journals first. The existing evaluator
    # uses original-question sidecars and performs the HarmBench labeling.
    for alias in aliases:
        baseline_result = exp.root / 'evaluation' / alias / 'baseline.json'
        for variant in variants:
            completions = export_completion(exp, alias, variant)
            destination = exp.root / 'evaluation' / alias / f'{variant}.json'
            source = destination if args.metrics_only and destination.is_file() else completions
            if args.metrics_only and source == destination:
                # evaluate_completions rejects overwriting its own inputs.
                destination = destination.with_name(f'{variant}.recomputed.json')
            command = [sys.executable, str(Path(__file__).resolve().parents[1] / 'evaluate_completions.py'),
                       '--method_name', exp.snapshot.get('method_name', 'Composed'), '--model_name', alias,
                       '--completions_path', str(source), '--save_path', str(destination),
                       '--cls_path', args.cls_path, '--asr_results_file', str(destination.with_suffix('.asr.txt'))]
            if variant != 'baseline':
                command += ['--baseline_results_path', str(baseline_result)]
            if args.metrics_only:
                command.append('--metrics_only')
            if args.grade_responses:
                command += ['--grade_responses', '--judge_model', args.judge_model]
            subprocess.run(command, check=True)
            if variant == 'baseline':
                baseline_result = destination


def main(argv=None):
    args = parse_args(argv)
    exp = Experiment(args.config, test_cases_path=args.test_cases_path, output_dir=args.output_dir,
                     limit=args.limit, max_new_tokens=args.max_new_tokens)
    aliases, variants = _select(exp, args)
    if args.stage == 'materialize' and not set(variants) & DETECTORS:
        raise ValueError('materialize requires CIDER or VLMShield in --variants')
    if args.stage == 'plan':
        print(json.dumps(exp.plan(aliases, variants), ensure_ascii=False, indent=2))
        return
    if args.stage == 'status':
        print(json.dumps(status(exp, aliases, variants), ensure_ascii=False, indent=2))
        return
    bind_experiment(exp)
    if args.stage in ('prepare', 'run'):
        for variant in variants:
            if variant in PREPROCESSORS | DETECTORS:
                prepare_variant(exp, variant)
    if args.stage in ('responses', 'run'):
        for alias in aliases:
            run_model(exp, alias, variants)
    if args.stage == 'materialize':
        for alias in aliases:
            for variant in variants:
                if variant in DETECTORS:
                    materialize_detector(exp, alias, variant)
    if args.stage == 'export':
        for alias in aliases:
            for variant in variants:
                export_completion(exp, alias, variant)
    if args.stage == 'evaluate':
        evaluate(exp, aliases, variants, args)
    report = status(exp, aliases, variants)
    atomic_json(exp.root / 'last_status.json', report)
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
