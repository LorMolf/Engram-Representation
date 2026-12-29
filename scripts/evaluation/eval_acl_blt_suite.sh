#!/bin/bash
# Run finalized frozen ACL 2027 benchmark passes (shared, axis, repr) on Meta BLT-1B or BLT-7B.
set -euo pipefail
UV_ENV=${UV_ENV:-blt}
source "$(dirname "${BASH_SOURCE[0]}")/../environment.sh"

export PYTORCH_CUDA_ALLOC_CONF=${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}

MODEL_ID=${MODEL_ID:-facebook/blt-1b}
CKPT_DIR=${CKPT_DIR:-auto}
DATA_DIR=${DATA_DIR:-.cache/data}
OUT_DIR=${OUT_DIR:-auto}
OUTPUT=${OUTPUT:-auto}
PASSES=${PASSES:-shared}
MODES=${MODES:-""}
BATCH_SIZE=${BATCH_SIZE:-16}
LONG_BATCH_SIZE=${LONG_BATCH_SIZE:-4}
ISOLATED_PATCHING=${ISOLATED_PATCHING:-yes}
LUT_DEVICE=${LUT_DEVICE:-auto}
QWEN_FIRST_TOK_BYTES_JSON=${QWEN_FIRST_TOK_BYTES_JSON:-""}
RECOMPUTE_STATS_ONLY=${RECOMPUTE_STATS_ONLY:-no}
SOURCE_SUITE_JSON=${SOURCE_SUITE_JSON:-""}
INCLUDE_PAWS=${INCLUDE_PAWS:-no}
RESUME=${RESUME:-yes}
SMOKE=${SMOKE:-no}
DRY_RUN_LENGTHS=${DRY_RUN_LENGTHS:-no}

exec "$PYTHON" -m evaluation.eval_acl_blt_suite \
  --model-id "$MODEL_ID" \
  --ckpt-dir "$CKPT_DIR" \
  --data-dir "$DATA_DIR" \
  --out-dir "$OUT_DIR" \
  --output "$OUTPUT" \
  --passes "$PASSES" \
  --modes "$MODES" \
  --batch-size "$BATCH_SIZE" \
  --long-batch-size "$LONG_BATCH_SIZE" \
  --isolated-patching "$ISOLATED_PATCHING" \
  --lut-device "$LUT_DEVICE" \
  --qwen-first-tok-bytes-json "$QWEN_FIRST_TOK_BYTES_JSON" \
  --recompute-stats-only "$RECOMPUTE_STATS_ONLY" \
  --source-suite-json "$SOURCE_SUITE_JSON" \
  --include-paws "$INCLUDE_PAWS" \
  --resume "$RESUME" \
  --smoke "$SMOKE" \
  --dry-run-lengths "$DRY_RUN_LENGTHS"
