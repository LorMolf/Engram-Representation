#!/bin/bash
# Render H-Net concept clustering and frozen-backbone Engram+H-Net adapter recovery figure.
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/../environment.sh"

REVIEWER_JSON=${REVIEWER_JSON:-.cache/runs/qwen4_reviewer/qwen4_reviewer_suite.json}
ADAPTER_JSON=${ADAPTER_JSON:-.cache/runs/qwen4_adapter/engram_hnet_adaptation.json}
OUT_DIR=${OUT_DIR:-.cache/runs/figures}

exec "$PYTHON" -m evaluation.plot_engram_adapter_and_clustering \
  --reviewer-json "$REVIEWER_JSON" \
  --adapter-json "$ADAPTER_JSON" \
  --out-dir "$OUT_DIR"
