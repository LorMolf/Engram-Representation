#!/bin/bash
# Extract and strictly verify manuscript tables and figures against frozen results/*.json artifacts.
set -euo pipefail
UV_ENV=${UV_ENV:-base}
source "$(dirname "${BASH_SOURCE[0]}")/../environment.sh"

RESULTS_DIR=${RESULTS_DIR:-results}
PAPER_DIR=${PAPER_DIR:-paper}

exec "$PYTHON" -m evaluation.sync_paper_artifacts \
  --results-dir "$RESULTS_DIR" \
  --paper-dir "$PAPER_DIR" \
  --verify-strict
