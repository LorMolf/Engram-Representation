#!/bin/bash
# Render official H-Net concept clustering and frozen-backbone Engram + H-Net recovery figure.
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/../environment.sh"

TRAINING_JSON=${TRAINING_JSON:-.cache/runs/qwen4_hnet/official_hnet_engram_training.json}
OUT_DIR=${OUT_DIR:-.cache/runs/figures}

exec "$PYTHON" -m evaluation.plot_engram_adapter_and_clustering \
  --training-json "$TRAINING_JSON" \
  --out-dir "$OUT_DIR"
