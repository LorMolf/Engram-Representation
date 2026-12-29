#!/bin/bash
# Run ACL semiotic & embedding-space cloud audit on Qwen4 or Meta BLT.
set -euo pipefail

MODEL=${MODEL:-qwen4}
UV_ENV=${UV_ENV:-$MODEL}
source "$(dirname "${BASH_SOURCE[0]}")/../environment.sh"

MODEL_ID=${MODEL_ID:-""}
CKPT_DIR=${CKPT_DIR:-auto}
OUT_PATH=${OUT_PATH:-${OUT:-auto}}
OFFLOAD_DIR=${OFFLOAD_DIR:-/content/offload}
GPU_LAYERS=${GPU_LAYERS:-20}
CPU_LAYERS=${CPU_LAYERS:-20}
CLUSTER_AUTO=${CLUSTER_AUTO:-no}
LUT_DEVICE=${LUT_DEVICE:-auto}
MAX_MAGPIE=${MAX_MAGPIE:-400}
MAX_WIC=${MAX_WIC:-500}
MAX_POPQA=${MAX_POPQA:-480}
MAX_FLORES=${MAX_FLORES:-250}
BATCH_SIZE=${BATCH_SIZE:-16}
MODES=${MODES:-""}
TAP_LAYERS=${TAP_LAYERS:-""}
OVERWRITE=${OVERWRITE:-no}

exec "$PYTHON" -m evaluation.audit_semiotic_semantics \
  --model "$MODEL" \
  --model-id "$MODEL_ID" \
  --ckpt-dir "$CKPT_DIR" \
  --out-path "$OUT_PATH" \
  --offload-dir "$OFFLOAD_DIR" \
  --gpu-layers "$GPU_LAYERS" \
  --cpu-layers "$CPU_LAYERS" \
  --cluster-auto "$CLUSTER_AUTO" \
  --lut-device "$LUT_DEVICE" \
  --max-magpie "$MAX_MAGPIE" \
  --max-wic "$MAX_WIC" \
  --max-popqa "$MAX_POPQA" \
  --max-flores "$MAX_FLORES" \
  --batch-size "$BATCH_SIZE" \
  --modes "$MODES" \
  --tap-layers "$TAP_LAYERS" \
  --overwrite "$OVERWRITE"
