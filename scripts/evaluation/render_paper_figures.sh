#!/bin/bash
# Render all 12 main-body PGFPlots coordinate blocks from results/paper_sync_manifest.json.
set -euo pipefail
UV_ENV=${UV_ENV:-base}
source "$(dirname "${BASH_SOURCE[0]}")/../environment.sh"

MANIFEST=${MANIFEST:-results/paper_sync_manifest.json}
OUT_DIR=${OUT_DIR:-results/pgfplots_data}

exec "$PYTHON" -m evaluation.render_paper_figures \
  --manifest "$MANIFEST" \
  --out-dir "$OUT_DIR" \
  "$@"
