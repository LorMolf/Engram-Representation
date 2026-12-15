#!/bin/bash
# Render end-to-end unsupervised official H-Net (BRM) training figure for Meta BLT-1B.
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/../environment.sh"

TRAINING_JSON=${TRAINING_JSON:-.cache/runs/blt_1b_hnet/blt_official_hnet_training.json}
OUT_DIR=${OUT_DIR:-.cache/runs/figures}

exec "$PYTHON" -m evaluation.plot_blt_official_hnet \
  --training-json "$TRAINING_JSON" \
  --out-dir "$OUT_DIR"
