#!/bin/bash
# Run the fast Layer-0..1 contextual-vs-lexical router diagnostic on Qwen4 or Qwen3.8.
set -euo pipefail
UV_ENV=${UV_ENV:-qwen4}
source "$(dirname "${BASH_SOURCE[0]}")/../environment.sh"

MODEL_ID=${MODEL_ID:-Qwen/Qwen4-35B-A3B-FP8}
CKPT_DIR=${CKPT_DIR:-auto}
DATA_DIR=${DATA_DIR:-.cache/data}
OUT_PATH=${OUT_PATH:-auto}
OFFLOAD_DIR=${OFFLOAD_DIR:-/content/offload}
LUT_CACHE_DIR=${LUT_CACHE_DIR:-.cache/qwen38_lut}
GPU_LAYERS=${GPU_LAYERS:-2}
CPU_LAYERS=${CPU_LAYERS:-0}
CLUSTER_AUTO=${CLUSTER_AUTO:-no}
MAX_DOMAIN_DOCS=${MAX_DOMAIN_DOCS:-200}
MAX_POPQA=${MAX_POPQA:-300}
MAX_FLORES=${MAX_FLORES:-250}
MAX_LENGTH=${MAX_LENGTH:-192}
BATCH_SIZE=${BATCH_SIZE:-16}
N_REPS=${N_REPS:-10000}
SEED=${SEED:-42}
SMOKE=${SMOKE:-no}

exec "$PYTHON" -m evaluation.analyze_router_vs_lexical \
  --model-id "$MODEL_ID" \
  --ckpt-dir "$CKPT_DIR" \
  --data-dir "$DATA_DIR" \
  --out-path "$OUT_PATH" \
  --offload-dir "$OFFLOAD_DIR" \
  --lut-cache-dir "$LUT_CACHE_DIR" \
  --gpu-layers "$GPU_LAYERS" \
  --cpu-layers "$CPU_LAYERS" \
  --cluster-auto "$CLUSTER_AUTO" \
  --max-domain-docs "$MAX_DOMAIN_DOCS" \
  --max-popqa "$MAX_POPQA" \
  --max-flores "$MAX_FLORES" \
  --max-length "$MAX_LENGTH" \
  --batch-size "$BATCH_SIZE" \
  --n-reps "$N_REPS" \
  --seed "$SEED" \
  --smoke "$SMOKE"
