#!/bin/bash
# Run unified 6-order byte hash n-gram Engram audit on official Meta facebook/blt-1b or facebook/blt-7b.
set -euo pipefail
UV_ENV=${UV_ENV:-blt}
source "$(dirname "${BASH_SOURCE[0]}")/../environment.sh"

MODEL_ID=${MODEL_ID:-facebook/blt-1b}
ENTROPY_REPO=${ENTROPY_REPO:-facebook/blt-entropy}
DATA_DIR=${DATA_DIR:-.cache/data}
OUT_DIR=${OUT_DIR:-auto}
OUTPUT=${OUTPUT:-""}
MAX_DOMAIN_DOCS=${MAX_DOMAIN_DOCS:-200}
MAX_POPQA=${MAX_POPQA:-300}
MAX_MC=${MAX_MC:-300}
MAX_HELLASWAG=${MAX_HELLASWAG:-300}
MAX_XWINOGRAD=${MAX_XWINOGRAD:-0}
BATCH_SIZE=${BATCH_SIZE:-16}
LUT_DEVICE=${LUT_DEVICE:-auto}
RESUME=${RESUME:-yes}

exec "$PYTHON" -m evaluation.audit_blt_engram \
  --model-id "$MODEL_ID" \
  --entropy-repo "$ENTROPY_REPO" \
  --data-dir "$DATA_DIR" \
  --out-dir "$OUT_DIR" \
  --output "$OUTPUT" \
  --max-domain-docs "$MAX_DOMAIN_DOCS" \
  --max-popqa "$MAX_POPQA" \
  --max-mc "$MAX_MC" \
  --max-hellaswag "$MAX_HELLASWAG" \
  --max-xwinograd "$MAX_XWINOGRAD" \
  --batch-size "$BATCH_SIZE" \
  --lut-device "$LUT_DEVICE" \
  --resume "$RESUME"
