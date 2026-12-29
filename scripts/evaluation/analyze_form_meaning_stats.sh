#!/bin/bash
# Run offline 10,000-replicate cluster-bootstrap and Holm analysis on cached form-vs-meaning embeddings.
set -euo pipefail
UV_ENV=${UV_ENV:-base}
source "$(dirname "${BASH_SOURCE[0]}")/../environment.sh"

CACHE_DIR=${CACHE_DIR:-.cache/runs/form_meaning_qwen4}
OUT_PATH=${OUT_PATH:-auto}
N_REPS=${N_REPS:-10000}

exec "$PYTHON" -m evaluation.analyze_form_meaning_stats \
  --cache-dir "$CACHE_DIR" \
  --out-path "$OUT_PATH" \
  --n-reps "$N_REPS"
