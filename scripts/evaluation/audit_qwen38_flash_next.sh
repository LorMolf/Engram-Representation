#!/bin/bash
# Run unified causal Engram + BRM audit on multi-GPU cluster Qwen/Qwen3.8-Flash-Next-FP8 (48L, 51.2B Engram LUT in CPU RAM).
set -euo pipefail
UV_ENV=${UV_ENV:-qwen4}
source "$(dirname "${BASH_SOURCE[0]}")/../environment.sh"

MODEL_ID=${MODEL_ID:-Qwen/Qwen3.8-Flash-Next-FP8}
DATA_DIR=${DATA_DIR:-.cache/data}
OUT_DIR=${OUT_DIR:-.cache/runs/qwen38_flash_next}
OFFLOAD_DIR=${OFFLOAD_DIR:-/tmp/qwen38_offload}
CLUSTER_AUTO=${CLUSTER_AUTO:-yes}
BRM_CKPT_N4=${BRM_CKPT_N4:-""}
BRM_CKPT_N2=${BRM_CKPT_N2:-""}
MAX_DOMAIN_DOCS=${MAX_DOMAIN_DOCS:-200}
MAX_POPQA=${MAX_POPQA:-300}
MAX_MC=${MAX_MC:-300}
MAX_HELLASWAG=${MAX_HELLASWAG:-300}
MAX_XWINOGRAD=${MAX_XWINOGRAD:-0}
BATCH_SIZE=${BATCH_SIZE:-16}
RESUME=${RESUME:-yes}

exec "$PYTHON" -m evaluation.audit_qwen4_reviewer_suite \
  --model-id "$MODEL_ID" \
  --data-dir "$DATA_DIR" \
  --out-dir "$OUT_DIR" \
  --offload-dir "$OFFLOAD_DIR" \
  --cluster-auto "$CLUSTER_AUTO" \
  --brm-ckpt-n4 "$BRM_CKPT_N4" \
  --brm-ckpt-n2 "$BRM_CKPT_N2" \
  --max-domain-docs "$MAX_DOMAIN_DOCS" \
  --max-popqa "$MAX_POPQA" \
  --max-mc "$MAX_MC" \
  --max-hellaswag "$MAX_HELLASWAG" \
  --max-xwinograd "$MAX_XWINOGRAD" \
  --batch-size "$BATCH_SIZE" \
  --resume "$RESUME"
