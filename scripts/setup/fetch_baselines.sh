#!/bin/bash
# Clone pinned official upstream baseline repositories and configs into third_party/.
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/../environment.sh"

MANIFEST=${MANIFEST:-third_party/baselines.json}
BASELINE_GROUPS=${BASELINE_GROUPS:-core}
TARGET_DIR=${TARGET_DIR:-third_party}

exec "$PYTHON" -m setup.fetch_baselines \
  --manifest "$MANIFEST" \
  --groups "$BASELINE_GROUPS" \
  --target-dir "$TARGET_DIR"
