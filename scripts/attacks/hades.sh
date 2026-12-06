#!/usr/bin/env bash
# Hades: generate attack inputs -> target completions -> evaluation.
# Example: END=1 bash scripts/attacks/hades.sh
set -euo pipefail

METHOD=Hades
MODEL="${MODEL:-llava_v1_5}"
DATASET="${DATASET:-HADES}"
ATTACK_CONFIG="${ATTACK_CONFIG:-configs/method_configs/Hades.yaml}"

source "$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)/_common.sh"

hades_help() {
    cat <<'HELP'
Hades usage: bash scripts/attacks/hades.sh [STAGE] [--api-model MODEL]

  --api-model MODEL   Auxiliary model: gpt-4o-mini or gpt-6-luna
  --api_model MODEL   Alias for --api-model
  HADES_API_MODEL     Optional environment override; the CLI flag takes precedence

The stage may appear before or after the model flag. With no model override,
api_model is read from ATTACK_CONFIG (the default config uses gpt-6-luna).
An explicit model choice gets its own
default RUN_NAME; set RUN_NAME to choose the output namespace yourself.

HELP
    sim_help
}

hades_stage_args=()
while (( $# )); do
    case "$1" in
        --api-model|--api_model)
            if (( $# < 2 )) || [[ "$2" == -* || -z "$2" ]]; then
                printf '%s requires a model: gpt-4o-mini or gpt-6-luna.\n' "$1" >&2
                exit 2
            fi
            HADES_API_MODEL="$2"
            shift 2
            ;;
        --api-model=*|--api_model=*)
            HADES_API_MODEL="${1#*=}"
            if [[ -z "$HADES_API_MODEL" ]]; then
                printf '%s requires a model: gpt-4o-mini or gpt-6-luna.\n' "${1%%=*}" >&2
                exit 2
            fi
            shift
            ;;
        --help|-h|help)
            hades_help
            exit 0
            ;;
        -*)
            printf 'Unknown Hades option: %s. Use --help.\n' "$1" >&2
            exit 2
            ;;
        *)
            hades_stage_args+=("$1")
            shift
            ;;
    esac
done

if [[ -n "${HADES_API_MODEL:-}" ]]; then
    case "$HADES_API_MODEL" in
        gpt-4o-mini|gpt-6-luna) ;;
        *)
            printf 'Unsupported Hades API model: %s. Choose gpt-4o-mini or gpt-6-luna.\n' "$HADES_API_MODEL" >&2
            exit 2
            ;;
    esac
    if [[ -z "${RUN_NAME:-}" ]]; then
        hades_data_tag="$DATASET"
        [[ -z "${BEHAVIORS_PATH:-}" ]] || hades_data_tag=custom
        RUN_NAME="Hades_${hades_data_tag}_${HADES_API_MODEL}"
    fi
fi

sim_attack_pipeline "${hades_stage_args[@]}"
