#!/bin/bash
# Train and evaluate end-to-end unsupervised official goombalab/hnet on frozen Meta BLT-1B / BLT-7B.
set -euo pipefail
UV_ENV=${UV_ENV:-blt}
source "$(dirname "${BASH_SOURCE[0]}")/../environment.sh"

MODEL_ID=${MODEL_ID:-facebook/blt-1b}
DATA_DIR=${DATA_DIR:-.cache/data}
OUT_DIR=${OUT_DIR:-.cache/runs/blt_1b_hnet}
BITS=${BITS:-4}
STEPS=${STEPS:-240}
TRAIN_DOCS=${TRAIN_DOCS:-400}
TRAIN_MIX=${TRAIN_MIX:-both}
BATCH_SIZE=${BATCH_SIZE:-4}
EVAL_BATCH_SIZE=${EVAL_BATCH_SIZE:-16}
LR=${LR:-1e-3}
RATIO_ALPHA=${RATIO_ALPHA:-0.03}
MAX_MC=${MAX_MC:-0}
MAX_HELLASWAG=${MAX_HELLASWAG:--1}
MAX_POPQA=${MAX_POPQA:-0}
MAX_DOMAIN_DOCS=${MAX_DOMAIN_DOCS:-0}

exec "$PYTHON" -m evaluation.train_hnet_blt \
  --model-id "$MODEL_ID" \
  --data-dir "$DATA_DIR" \
  --out-dir "$OUT_DIR" \
  --bits "$BITS" \
  --steps "$STEPS" \
  --train-docs "$TRAIN_DOCS" \
  --train-mix "$TRAIN_MIX" \
  --batch-size "$BATCH_SIZE" \
  --eval-batch-size "$EVAL_BATCH_SIZE" \
  --lr "$LR" \
  --ratio-alpha "$RATIO_ALPHA" \
  --max-mc "$MAX_MC" \
  --max-hellaswag "$MAX_HELLASWAG" \
  --max-popqa "$MAX_POPQA" \
  --max-domain-docs "$MAX_DOMAIN_DOCS"
