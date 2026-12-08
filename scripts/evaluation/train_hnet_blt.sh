#!/bin/bash
# Train and evaluate verbatim official goombalab/hnet unsupervised (L_LM + 0.03 * L_ratio) on frozen Meta BLT-1B/7B.
set -euo pipefail
UV_ENV=${UV_ENV:-blt}
source "$(dirname "${BASH_SOURCE[0]}")/../environment.sh"

MODEL_ID=${MODEL_ID:-facebook/blt-1b}
DATA_DIR=${DATA_DIR:-.cache/data}
OUT_DIR=${OUT_DIR:-.cache/runs/blt_1b_hnet}
BITS=${BITS:-4}
STEPS=${STEPS:-240}
TRAIN_DOCS=${TRAIN_DOCS:-400}
BATCH_SIZE=${BATCH_SIZE:-4}
LR=${LR:-1e-3}
RATIO_ALPHA=${RATIO_ALPHA:-0.03}
MAX_MC=${MAX_MC:-100}

exec "$PYTHON" -m evaluation.train_hnet_blt \
  --model-id "$MODEL_ID" \
  --data-dir "$DATA_DIR" \
  --out-dir "$OUT_DIR" \
  --bits "$BITS" \
  --steps "$STEPS" \
  --train-docs "$TRAIN_DOCS" \
  --batch-size "$BATCH_SIZE" \
  --lr "$LR" \
  --ratio-alpha "$RATIO_ALPHA" \
  --max-mc "$MAX_MC"
