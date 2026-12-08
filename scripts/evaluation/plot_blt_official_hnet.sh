#!/bin/bash
# Render end-to-end unsupervised official H-Net training figure for Meta BLT-1B.
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/../environment.sh"

EN_JSON=${EN_JSON:-.cache/runs/blt_1b_hnet/blt_official_hnet_training.json}
MULTI_JSON=${MULTI_JSON:-.cache/runs/blt_1b_hnet/blt_multilingual_hnet_training.json}
OUT_DIR=${OUT_DIR:-.cache/runs/figures}

exec "$PYTHON" -m evaluation.plot_blt_official_hnet \
  --en-json "$EN_JSON" \
  --multi-json "$MULTI_JSON" \
  --out-dir "$OUT_DIR"
