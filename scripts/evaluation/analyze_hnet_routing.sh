#!/bin/bash
# Run checkpoint-driven mechanistic H-Net routing analysis on Qwen4 or BLT-1B.
set -euo pipefail
MODEL=${MODEL:-qwen4}
UV_ENV=${UV_ENV:-$MODEL}
source "$(dirname "${BASH_SOURCE[0]}")/../environment.sh"

MODEL_ID=${MODEL_ID:-""}
DATA_DIR=${DATA_DIR:-.cache/data}
CKPT_DIR=${CKPT_DIR:-auto}
OUT_PATH=${OUT_PATH:-auto}
OFFLOAD_DIR=${OFFLOAD_DIR:-.cache/offload}
LUT_CACHE_DIR=${LUT_CACHE_DIR:-.cache/qwen38_lut}
GPU_LAYERS=${GPU_LAYERS:-40}
CPU_LAYERS=${CPU_LAYERS:-0}
CLUSTER_AUTO=${CLUSTER_AUTO:-no}
LUT_DEVICE=${LUT_DEVICE:-auto}
MAX_DOMAIN_DOCS=${MAX_DOMAIN_DOCS:-200}
MAX_POPQA=${MAX_POPQA:-300}
BATCH_SIZE=${BATCH_SIZE:-16}

exec "$PYTHON" -m evaluation.analyze_hnet_routing \
  --model "$MODEL" \
  --model-id "$MODEL_ID" \
  --data-dir "$DATA_DIR" \
  --ckpt-dir "$CKPT_DIR" \
  --out-path "$OUT_PATH" \
  --offload-dir "$OFFLOAD_DIR" \
  --lut-cache-dir "$LUT_CACHE_DIR" \
  --gpu-layers "$GPU_LAYERS" \
  --cpu-layers "$CPU_LAYERS" \
  --cluster-auto "$CLUSTER_AUTO" \
  --lut-device "$LUT_DEVICE" \
  --max-domain-docs "$MAX_DOMAIN_DOCS" \
  --max-popqa "$MAX_POPQA" \
  --batch-size "$BATCH_SIZE"
