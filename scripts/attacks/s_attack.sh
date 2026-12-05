#!/usr/bin/env bash
# S-Attack: selected HADES/MM questions -> CLIP transfer images -> completion/evaluation.
# DATASET=MM-SafetyBench bash scripts/attacks/s_attack.sh generate
set -euo pipefail
METHOD=S-Attack
MODEL="${MODEL:-llava_v1_5}"
DATASET="${DATASET:-HADES}"
ATTACK_CONFIG="${ATTACK_CONFIG:-configs/method_configs/S-Attack.yaml}"
source "$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)/_common.sh"
sim_attack_pipeline "$@"
