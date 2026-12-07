#!/bin/bash
# Run 5-domain gate check, trained causal H-Net router, EMA/ffill dechunking, INT4/GateRQ stacking, and 6-benchmark downstream eval on official Qwen/Qwen4-35B-A3B-FP8.
set -euo pipefail
UV_ENV=${UV_ENV:-qwen4}
source "$(dirname "${BASH_SOURCE[0]}")/../environment.sh"

MODEL_ID=${MODEL_ID:-Qwen/Qwen4-35B-A3B-FP8}
DATA_DIR=${DATA_DIR:-.cache/data}
OUT_DIR=${OUT_DIR:-.cache/runs/qwen4_reviewer}
OFFLOAD_DIR=${OFFLOAD_DIR:-/content/offload}
GPU_LAYERS=${GPU_LAYERS:-40}
CPU_LAYERS=${CPU_LAYERS:-0}
CLUSTER_AUTO=${CLUSTER_AUTO:-no}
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
  --gpu-layers "$GPU_LAYERS" \
  --cpu-layers "$CPU_LAYERS" \
  --cluster-auto "$CLUSTER_AUTO" \
  --hnet-ckpt-n4 "$HNET_CKPT_N4" \
  --hnet-ckpt-n2 "$HNET_CKPT_N2" \
  --max-mc "$MAX_MC" \
  --max-popqa "$MAX_POPQA" \
  --batch-size "$BATCH_SIZE"
