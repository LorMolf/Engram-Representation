#!/bin/bash
# Validate declarative ACL 2027 manuscript claims against paper_sync_manifest.json.
set -euo pipefail
UV_ENV=${UV_ENV:-base}
source "$(dirname "${BASH_SOURCE[0]}")/../environment.sh"

MANIFEST=${MANIFEST:-results/paper_sync_manifest.json}
CLAIMS=${CLAIMS:-scripts/evaluation/claims.yaml}
OUT_PATH=${OUT_PATH:-results/paper_claims_report.json}
STRICT=${STRICT:-yes}

EXTRA=()
if [[ "$STRICT" == "yes" ]]; then
  EXTRA+=(--strict)
fi

exec "$PYTHON" -m evaluation.check_paper_claims \
  --manifest "$MANIFEST" \
  --claims "$CLAIMS" \
  --out-path "$OUT_PATH" \
  "${EXTRA[@]}"
