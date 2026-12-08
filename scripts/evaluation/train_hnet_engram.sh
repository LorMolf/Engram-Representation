#!/bin/bash
# Train and evaluate verbatim official goombalab/hnet dynamic chunking on frozen Qwen4 / Qwen3.8 Engram models.
set -euo pipefail
UV_ENV=${UV_ENV:-qwen4}
source "$(dirname "${BASH_SOURCE[0]}")/../environment.sh"

MODEL_ID=${MODEL_ID:-Qwen/Qwen4-35B-A3B-FP8}
DATA_DIR=${DATA_DIR:-.cache/data}
OUT_DIR=${OUT_DIR:-.cache/runs/qwen4_hnet}
OFFLOAD_DIR=${OFFLOAD_DIR:-/content/offload}
GPU_LAYERS=${GPU_LAYERS:-40}
CPU_LAYERS=${CPU_LAYERS:-0}
CLUSTER_AUTO=${CLUSTER_AUTO:-no}
OBJECTIVE=${OBJECTIVE:-lm}
TRAIN_SCOPE=${TRAIN_SCOPE:-router+engram}
BITS=${BITS:-4}
STEPS=${STEPS:-200}
TRAIN_DOCS=${TRAIN_DOCS:-400}
TRAIN_BATCH_SIZE=${TRAIN_BATCH_SIZE:-4}
EVAL_BATCH_SIZE=${EVAL_BATCH_SIZE:-16}
LR=${LR:-3e-4}
RATIO_ALPHA=${RATIO_ALPHA:-0.03}
MAX_MC=${MAX_MC:-0}
MAX_HELLASWAG=${MAX_HELLASWAG:--1}
MAX_POPQA=${MAX_POPQA:-0}
MAX_DOMAIN_DOCS=${MAX_DOMAIN_DOCS:-0}
MAX_STAB=${MAX_STAB:-256}
SKIP_HELLASWAG=${SKIP_HELLASWAG:-no}
SKIP_POPQA=${SKIP_POPQA:-no}

exec "$PYTHON" -m evaluation.train_hnet_engram \
  --model-id "$MODEL_ID" \
  --data-dir "$DATA_DIR" \
  --out-dir "$OUT_DIR" \
  --offload-dir "$OFFLOAD_DIR" \
  --gpu-layers "$GPU_LAYERS" \
  --cpu-layers "$CPU_LAYERS" \
  --cluster-auto "$CLUSTER_AUTO" \
  --objective "$OBJECTIVE" \
  --train-scope "$TRAIN_SCOPE" \
  --bits "$BITS" \
  --steps "$STEPS" \
  --train-docs "$TRAIN_DOCS" \
  --train-batch-size "$TRAIN_BATCH_SIZE" \
  --eval-batch-size "$EVAL_BATCH_SIZE" \
  --lr "$LR" \
  --ratio-alpha "$RATIO_ALPHA" \
  --max-mc "$MAX_MC" \
  --max-hellaswag "$MAX_HELLASWAG" \
  --max-popqa "$MAX_POPQA" \
  --max-domain-docs "$MAX_DOMAIN_DOCS" \
  --max-stab "$MAX_STAB" \
  --skip-hellaswag "$SKIP_HELLASWAG" \
  --skip-popqa "$SKIP_POPQA"
