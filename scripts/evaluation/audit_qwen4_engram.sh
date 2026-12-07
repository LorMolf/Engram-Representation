#!/bin/bash
# Run causal Layer-2 Engram gate, BPB, PopQA, and 40-layer representation audit on official Qwen/Qwen4-35B-A3B-FP8.
set -euo pipefail
UV_ENV=${UV_ENV:-qwen4}
source "$(dirname "${BASH_SOURCE[0]}")/../environment.sh"

MODEL_ID=${MODEL_ID:-Qwen/Qwen4-35B-A3B-FP8}
DATA_DIR=${DATA_DIR:-.cache/data}
OUT_DIR=${OUT_DIR:-.cache/runs/qwen4_engram}
OFFLOAD_DIR=${OFFLOAD_DIR:-/content/offload}
GPU_LAYERS=${GPU_LAYERS:-18}
CPU_LAYERS=${CPU_LAYERS:-22}
LM_DOCS=${LM_DOCS:-32}
POPQA_ROWS=${POPQA_ROWS:-80}
DIAG_ROWS=${DIAG_ROWS:-64}
BATCH_SIZE=${BATCH_SIZE:-8}

exec "$PYTHON" -m evaluation.audit_qwen4_engram \
  --model-id "$MODEL_ID" \
  --data-dir "$DATA_DIR" \
  --out-dir "$OUT_DIR" \
  --offload-dir "$OFFLOAD_DIR" \
  --gpu-layers "$GPU_LAYERS" \
  --cpu-layers "$CPU_LAYERS" \
  --lm-docs "$LM_DOCS" \
  --popqa-rows "$POPQA_ROWS" \
  --diag-rows "$DIAG_ROWS" \
  --batch-size "$BATCH_SIZE"
