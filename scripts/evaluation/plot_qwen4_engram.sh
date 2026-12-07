#!/bin/bash
# Render the four Qwen4-35B-A3B-FP8 Engram diagnostic PNG figures from saved JSON outputs.
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/../environment.sh"

AUDIT_JSON=${AUDIT_JSON:-.cache/runs/qwen4_engram/qwen4_engram_audit.json}
OUT_DIR=${OUT_DIR:-.cache/runs/figures}

exec "$PYTHON" -m evaluation.plot_qwen4_engram \
  --audit-json "$AUDIT_JSON" \
  --out-dir "$OUT_DIR"
