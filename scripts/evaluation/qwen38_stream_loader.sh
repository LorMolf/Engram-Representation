#!/bin/bash
# Run G4-only Q38-0 native-FP8 vs packed-NF4 parity verification for shard-streamed Qwen/Qwen3.8-Flash-Next-FP8.
set -euo pipefail
UV_ENV=${UV_ENV:-qwen4}
source "$(dirname "${BASH_SOURCE[0]}")/../environment.sh"

export PYTORCH_CUDA_ALLOC_CONF=${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}

MODEL_ID=${MODEL_ID:-Qwen/Qwen3.8-Flash-Next-FP8}
DATA_DIR=${DATA_DIR:-.cache/data}
LUT_CACHE_DIR=${LUT_CACHE_DIR:-.cache/qwen38_lut}
OUT_PATH=${OUT_PATH:-results/qwen38_nf4_parity.json}
N_DOCS=${N_DOCS:-128}
MAX_LENGTH=${MAX_LENGTH:-512}
BATCH_SIZE=${BATCH_SIZE:-2}
GPU_LAYERS_FP8=${GPU_LAYERS_FP8:-32}
CPU_LAYERS_FP8=${CPU_LAYERS_FP8:-16}
CLEANUP_SHARDS=${CLEANUP_SHARDS:-yes}

exec "$PYTHON" -m evaluation.qwen38_stream_loader \
  --model-id "$MODEL_ID" \
  --data-dir "$DATA_DIR" \
  --lut-cache-dir "$LUT_CACHE_DIR" \
  --out-path "$OUT_PATH" \
  --n-docs "$N_DOCS" \
  --max-length "$MAX_LENGTH" \
  --batch-size "$BATCH_SIZE" \
  --gpu-layers-fp8 "$GPU_LAYERS_FP8" \
  --cpu-layers-fp8 "$CPU_LAYERS_FP8" \
  --cleanup-shards "$CLEANUP_SHARDS"
