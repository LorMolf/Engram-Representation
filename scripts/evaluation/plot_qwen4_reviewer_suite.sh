#!/bin/bash
# Render all four reviewer-grounding figures for the official Qwen/Qwen4-35B-A3B-FP8 suite.
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/../environment.sh"

AUDIT_JSON=${AUDIT_JSON:-.cache/runs/qwen4_reviewer/qwen4_reviewer_suite.json}
OUT_DIR=${OUT_DIR:-.cache/runs/figures}

exec "$PYTHON" -m evaluation.plot_qwen4_reviewer_suite \
  --audit-json "$AUDIT_JSON" \
  --out-dir "$OUT_DIR"
