#!/bin/bash
# Profile RAM footprint and lookup bandwidth across token-level and byte-level n-gram variants.
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/../environment.sh"

DEVICE=${DEVICE:-cuda}
BATCH_SIZE=${BATCH_SIZE:-8}
OUTPUT=${OUTPUT:-.cache/runs/efficiency_profile.json}

exec "$PYTHON" -m evaluation.profile_efficiency \
  --device "$DEVICE" \
  --batch-size "$BATCH_SIZE" \
  --output "$OUTPUT"
