#!/bin/bash
# Run the full 5-domain, 22-mode causal Engram + H-Net audit on multi-GPU cluster Qwen/Qwen3.8-Flash-Next-FP8 (48L, 51.2B Engram LUT pinned in CPU RAM).
set -euo pipefail
UV_ENV=${UV_ENV:-qwen4}
source "$(dirname "${BASH_SOURCE[0]}")/../environment.sh"

MODEL_ID=${MODEL_ID:-Qwen/Qwen3.8-Flash-Next-FP8}
DATA_DIR=${DATA_DIR:-.cache/data}
OUT_DIR=${OUT_DIR:-.cache/runs/qwen38_flash_next}
OFFLOAD_DIR=${OFFLOAD_DIR:-/tmp/qwen38_offload}
CLUSTER_AUTO=${CLUSTER_AUTO:-yes}
HNET_CKPT_N4=${HNET_CKPT_N4:-""}
HNET_CKPT_N2=${HNET_CKPT_N2:-""}
MAX_MC=${MAX_MC:-160}
MAX_POPQA=${MAX_POPQA:-240}
BATCH_SIZE=${BATCH_SIZE:-16}

exec "$PYTHON" -m evaluation.audit_qwen4_reviewer_suite \
  --model-id "$MODEL_ID" \
  --data-dir "$DATA_DIR" \
  --out-dir "$OUT_DIR" \
  --offload-dir "$OFFLOAD_DIR" \
  --cluster-auto "$CLUSTER_AUTO" \
  --hnet-ckpt-n4 "$HNET_CKPT_N4" \
  --hnet-ckpt-n2 "$HNET_CKPT_N2" \
  --max-mc "$MAX_MC" \
  --max-popqa "$MAX_POPQA" \
  --batch-size "$BATCH_SIZE"
