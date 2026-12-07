#!/bin/bash
# Distill and evaluate the frozen-backbone Layer-2 Engram + H-Net adapter under 25%/50% INT4+EMA on Qwen4 or Qwen3.8.
set -euo pipefail
UV_ENV=${UV_ENV:-qwen4}
source "$(dirname "${BASH_SOURCE[0]}")/../environment.sh"

MODEL_ID=${MODEL_ID:-Qwen/Qwen4-35B-A3B-FP8}
DATA_DIR=${DATA_DIR:-.cache/data}
OUT_DIR=${OUT_DIR:-.cache/runs/qwen4_adapter}
OFFLOAD_DIR=${OFFLOAD_DIR:-/content/offload}
GPU_LAYERS=${GPU_LAYERS:-40}
CPU_LAYERS=${CPU_LAYERS:-0}
CLUSTER_AUTO=${CLUSTER_AUTO:-no}
RANK=${RANK:-64}
STEPS=${STEPS:-320}
MAX_MC=${MAX_MC:-160}
MAX_POPQA=${MAX_POPQA:-240}
BATCH_SIZE=${BATCH_SIZE:-16}

exec "$PYTHON" -m evaluation.train_engram_hnet_adapter \
  --model-id "$MODEL_ID" \
  --data-dir "$DATA_DIR" \
  --out-dir "$OUT_DIR" \
  --offload-dir "$OFFLOAD_DIR" \
  --gpu-layers "$GPU_LAYERS" \
  --cpu-layers "$CPU_LAYERS" \
  --cluster-auto "$CLUSTER_AUTO" \
  --rank "$RANK" \
  --steps "$STEPS" \
  --max-mc "$MAX_MC" \
  --max-popqa "$MAX_POPQA" \
  --batch-size "$BATCH_SIZE"
