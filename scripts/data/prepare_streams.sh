#!/bin/bash
# Export byte-matched FineWeb-Edu stream and standard off-the-shelf diagnostic splits.
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/../environment.sh"

OUTPUT_DIR=${OUTPUT_DIR:-.cache/data}
STREAM_BYTES=${STREAM_BYTES:-30000000}
MAX_EVAL_ROWS=${MAX_EVAL_ROWS:-500}
SEED=${SEED:-42}

exec "$PYTHON" -m data.prepare_streams \
  --output-dir "$OUTPUT_DIR" \
  --stream-bytes "$STREAM_BYTES" \
  --max-eval-rows "$MAX_EVAL_ROWS" \
  --seed "$SEED"
