#!/bin/bash
# Run finalized frozen ACL 2027 benchmark passes (shared, axis, repr, ruler) on Qwen4 or Qwen3.8.
set -euo pipefail
UV_ENV=${UV_ENV:-qwen4}
source "$(dirname "${BASH_SOURCE[0]}")/../environment.sh"

export PYTORCH_CUDA_ALLOC_CONF=${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}

MODEL_ID=${MODEL_ID:-Qwen/Qwen4-35B-A3B-FP8}
CKPT_DIR=${CKPT_DIR:-auto}
DATA_DIR=${DATA_DIR:-.cache/data}
OUT_DIR=${OUT_DIR:-auto}
OUTPUT=${OUTPUT:-auto}
OFFLOAD_DIR=${OFFLOAD_DIR:-.cache/offload}
LUT_CACHE_DIR=${LUT_CACHE_DIR:-.cache/qwen38_lut}
GPU_LAYERS=${GPU_LAYERS:-40}
CPU_LAYERS=${CPU_LAYERS:-0}
EXPERT_QUANT=${EXPERT_QUANT:-auto}
PASSES=${PASSES:-shared}
REPR_LAYERS=${REPR_LAYERS:-auto}
MODES=${MODES:-""}
BATCH_SIZE=${BATCH_SIZE:-0}
LONG_BATCH_SIZE=${LONG_BATCH_SIZE:-4}
TOKEN_BUDGET=${TOKEN_BUDGET:-8192}
RULER_LENGTHS=${RULER_LENGTHS:-4096,8192,16384}
RULER_ITEMS_PER_LENGTH=${RULER_ITEMS_PER_LENGTH:-200}
RULER_CACHE_DIR=${RULER_CACHE_DIR:-.cache/ruler}
INCLUDE_PAWS=${INCLUDE_PAWS:-no}
RESUME=${RESUME:-yes}
SMOKE=${SMOKE:-no}
DRY_RUN_LENGTHS=${DRY_RUN_LENGTHS:-no}

exec "$PYTHON" -m evaluation.eval_acl_qwen4_suite \
  --model-id "$MODEL_ID" \
  --ckpt-dir "$CKPT_DIR" \
  --data-dir "$DATA_DIR" \
  --out-dir "$OUT_DIR" \
  --output "$OUTPUT" \
  --offload-dir "$OFFLOAD_DIR" \
  --lut-cache-dir "$LUT_CACHE_DIR" \
  --gpu-layers "$GPU_LAYERS" \
  --cpu-layers "$CPU_LAYERS" \
  --expert-quant "$EXPERT_QUANT" \
  --passes "$PASSES" \
  --repr-layers "$REPR_LAYERS" \
  --modes "$MODES" \
  --batch-size "$BATCH_SIZE" \
  --long-batch-size "$LONG_BATCH_SIZE" \
  --token-budget "$TOKEN_BUDGET" \
  --ruler-lengths "$RULER_LENGTHS" \
  --ruler-items-per-length "$RULER_ITEMS_PER_LENGTH" \
  --ruler-cache-dir "$RULER_CACHE_DIR" \
  --include-paws "$INCLUDE_PAWS" \
  --resume "$RESUME" \
  --smoke "$SMOKE" \
  --dry-run-lengths "$DRY_RUN_LENGTHS"
