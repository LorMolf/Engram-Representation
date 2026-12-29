#!/bin/bash
# Run unconfounded ACL form-vs-meaning audit on Qwen4, Qwen3.8, or Meta BLT.
set -euo pipefail

MODEL=${MODEL:-qwen4}
UV_ENV=${UV_ENV:-$MODEL}
source "$(dirname "${BASH_SOURCE[0]}")/../environment.sh"

MODEL_ID=${MODEL_ID:-""}
CKPT_DIR=${CKPT_DIR:-auto}
DATA_DIR=${DATA_DIR:-.cache/data}
CACHE_DIR=${CACHE_DIR:-auto}
OUT_PATH=${OUT_PATH:-auto}
OFFLOAD_DIR=${OFFLOAD_DIR:-.cache/offload}
LUT_CACHE_DIR=${LUT_CACHE_DIR:-.cache/qwen38_lut}
GPU_LAYERS=${GPU_LAYERS:-20}
CPU_LAYERS=${CPU_LAYERS:-20}
CLUSTER_AUTO=${CLUSTER_AUTO:-no}
EXPERT_QUANT=${EXPERT_QUANT:-auto}
LUT_DEVICE=${LUT_DEVICE:-auto}
BATCH_SIZE=${BATCH_SIZE:-0}
BPB_DOCS=${BPB_DOCS:-96}
N_REPS=${N_REPS:-10000}
MODES=${MODES:-""}
PARITY_CHECK=${PARITY_CHECK:-no}
PARITY_ONLY=${PARITY_ONLY:-no}
SKIP_BPB=${SKIP_BPB:-no}
OVERWRITE=${OVERWRITE:-no}
SMOKE=${SMOKE:-no}

exec "$PYTHON" -m evaluation.audit_form_meaning \
  --model "$MODEL" \
  --model-id "$MODEL_ID" \
  --ckpt-dir "$CKPT_DIR" \
  --data-dir "$DATA_DIR" \
  --cache-dir "$CACHE_DIR" \
  --out-path "$OUT_PATH" \
  --offload-dir "$OFFLOAD_DIR" \
  --lut-cache-dir "$LUT_CACHE_DIR" \
  --gpu-layers "$GPU_LAYERS" \
  --cpu-layers "$CPU_LAYERS" \
  --cluster-auto "$CLUSTER_AUTO" \
  --expert-quant "$EXPERT_QUANT" \
  --lut-device "$LUT_DEVICE" \
  --batch-size "$BATCH_SIZE" \
  --bpb-docs "$BPB_DOCS" \
  --n-reps "$N_REPS" \
  --modes "$MODES" \
  --parity-check "$PARITY_CHECK" \
  --parity-only "$PARITY_ONLY" \
  --skip-bpb "$SKIP_BPB" \
  --overwrite "$OVERWRITE" \
  --smoke "$SMOKE"
