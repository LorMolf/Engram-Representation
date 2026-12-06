#!/bin/bash
# Render diagnostic PNG figures from saved representation audit and efficiency JSON outputs.
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/../environment.sh"

AUDIT_JSON=${AUDIT_JSON:-.cache/runs/repr_audit/representation_audit.json}
EFFICIENCY_JSON=${EFFICIENCY_JSON:-.cache/runs/efficiency_profile.json}
OUT_DIR=${OUT_DIR:-.cache/runs/figures}

exec "$PYTHON" -m evaluation.plot_diagnostics \
  --audit-json "$AUDIT_JSON" \
  --efficiency-json "$EFFICIENCY_JSON" \
  --out-dir "$OUT_DIR"
