#!/bin/bash
# Run 6-order byte hash n-gram Engram audit on official Meta facebook/blt-1b or facebook/blt-7b.
set -euo pipefail
UV_ENV=${UV_ENV:-blt}
source "$(dirname "${BASH_SOURCE[0]}")/../environment.sh"

MODEL_ID=${MODEL_ID:-facebook/blt-1b}
ENTROPY_REPO=${ENTROPY_REPO:-facebook/blt-entropy}
DATA_DIR=${DATA_DIR:-.cache/data}
OUT_DIR=${OUT_DIR:-.cache/runs/blt_1b_engram}
MAX_MC=${MAX_MC:-120}
MAX_POPQA=${MAX_POPQA:-120}
BATCH_SIZE=${BATCH_SIZE:-8}

exec "$PYTHON" -m evaluation.audit_blt_engram \
  --model-id "$MODEL_ID" \
  --entropy-repo "$ENTROPY_REPO" \
  --data-dir "$DATA_DIR" \
  --out-dir "$OUT_DIR" \
  --max-mc "$MAX_MC" \
  --max-popqa "$MAX_POPQA" \
  --batch-size "$BATCH_SIZE"
