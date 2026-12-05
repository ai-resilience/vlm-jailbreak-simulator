#!/usr/bin/env bash
# Native multi-model experiment driver; defaults to a read-only plan.
set -euo pipefail
source "$(dirname -- "${BASH_SOURCE[0]}")/../_common.sh"

stage="${1:-plan}"
if (( $# )); then shift; fi
case "$stage" in
    plan|prepare|run|responses|materialize|export|status|evaluate|background) ;;
    -h|--help|help)
        cat <<'HELP'
Usage: bash scripts/experiments/six_victims.sh STAGE [EXTRA_ARGS...]
Stages: plan (default), prepare, run, responses, materialize, export, status,
        evaluate, background (detached run; does not launch evaluation).
Settings: PYTHON, EXPERIMENT_CONFIG, TEST_CASES_PATH, OUTPUT_DIR, MODEL,
          MAX_NEW_TOKENS, DRY_RUN=1. Use --models/--variants/--limit as extra args.
HELP
        exit 0 ;;
    *) printf 'Unknown experiment stage: %s\n' "$stage" >&2; exit 2 ;;
esac
args=(generate_completions.py --experiment_config
    "${EXPERIMENT_CONFIG:-configs/experiment_configs/six_victims_harmful_3000.yaml}")
[[ -z "${TEST_CASES_PATH:-}" ]] || args+=(--test_cases_path "$TEST_CASES_PATH")
[[ -z "${OUTPUT_DIR:-}" ]] || args+=(--output_dir "$OUTPUT_DIR")
[[ -z "${MODEL:-}" ]] || args+=(--models "$MODEL")
[[ -z "${MAX_NEW_TOKENS:-}" ]] || args+=(--max_new_tokens "$MAX_NEW_TOKENS")
if [[ "$stage" == background ]]; then
    log_dir="${BACKGROUND_LOG_DIR:-completions/experiment_logs}"
    log_path="$log_dir/six_victims_$(date -u +%Y%m%dT%H%M%SZ)_$$.log"
    if [[ "${DRY_RUN:-0}" == 1 ]]; then
        sim_run nohup "$PYTHON" -u "${args[@]}" --stage run "$@"
    else
        mkdir -p -- "$log_dir"
        nohup "$PYTHON" -u "${args[@]}" --stage run "$@" >"$log_path" 2>&1 </dev/null &
        pid=$!
        printf '%s\n' "$pid" >"$log_path.pid"
        printf 'Started PID %s\nLog: %s\n' "$pid" "$log_path"
    fi
else
    sim_run "$PYTHON" -u "${args[@]}" --stage "$stage" "$@"
fi
