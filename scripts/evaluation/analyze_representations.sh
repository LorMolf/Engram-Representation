#!/bin/bash
# Run layer-by-layer representation metrics (depth geometry, PAWS/WiC probes, Noisy HellaSwag, CKA/Procrustes/m-kNN).
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/../environment.sh"

MODELS=${MODELS:-"allenai/OLMo-2-0425-1B google/byt5-small Qwen/Qwen3-0.6B"}
DATA_DIR=${DATA_DIR:-.cache/data}
OUT_DIR=${OUT_DIR:-.cache/runs/repr_audit}
MAX_ROWS=${MAX_ROWS:-200}
BATCH_SIZE=${BATCH_SIZE:-8}

# word-split MODELS into --models operands
exec "$PYTHON" -m evaluation.analyze_representations \
  --models $MODELS \
  --data-dir "$DATA_DIR" \
  --out-dir "$OUT_DIR" \
  --max-rows "$MAX_ROWS" \
  --batch-size "$BATCH_SIZE"
