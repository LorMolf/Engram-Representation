#!/bin/bash
# Run dual-layer Engram + H-Net audit on multi-GPU cluster deepseek-ai/DeepSeek-V4.1-Flash (40L, Layers 1 & 14, 196.6B Engram).
set -euo pipefail
UV_ENV=${UV_ENV:-deepseek}
source "$(dirname "${BASH_SOURCE[0]}")/../environment.sh"

MODEL_ID=${MODEL_ID:-deepseek-ai/DeepSeek-V4.1-Flash}
DATA_DIR=${DATA_DIR:-.cache/data}
OUT_DIR=${OUT_DIR:-.cache/runs/deepseek_v41_engram}
DEVICE_MAP=${DEVICE_MAP:-auto}
MAX_MC=${MAX_MC:-160}
MAX_POPQA=${MAX_POPQA:-240}
BATCH_SIZE=${BATCH_SIZE:-8}

exec "$PYTHON" -m evaluation.audit_deepseek_v41_engram \
  --model-id "$MODEL_ID" \
  --data-dir "$DATA_DIR" \
  --out-dir "$OUT_DIR" \
  --device-map "$DEVICE_MAP" \
  --max-mc "$MAX_MC" \
  --max-popqa "$MAX_POPQA" \
  --batch-size "$BATCH_SIZE"
