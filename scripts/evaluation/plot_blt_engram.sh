#!/bin/bash
# Render the 4-panel official Meta BLT-1B 6-order byte hash n-gram Engram figure.
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/../environment.sh"

AUDIT_JSON=${AUDIT_JSON:-.cache/runs/blt_1b_engram/blt_engram_audit.json}
OUT_DIR=${OUT_DIR:-.cache/runs/figures}

exec "$PYTHON" -m evaluation.plot_blt_engram \
  --audit-json "$AUDIT_JSON" \
  --out-dir "$OUT_DIR"
