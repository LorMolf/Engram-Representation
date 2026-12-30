#!/bin/bash
# Train verbatim official goombalab/hnet (BRM) checkpoints on frozen Qwen4 / Qwen3.8 Engram LLMs.
set -euo pipefail
UV_ENV=${UV_ENV:-qwen4}
source "$(dirname "${BASH_SOURCE[0]}")/../environment.sh"

MODEL_ID=${MODEL_ID:-Qwen/Qwen4-35B-A3B-FP8}
DATA_DIR=${DATA_DIR:-.cache/data}
OUT_DIR=${OUT_DIR:-auto}
OFFLOAD_DIR=${OFFLOAD_DIR:-.cache/offload}
LUT_CACHE_DIR=${LUT_CACHE_DIR:-.cache/qwen38_lut}
GPU_LAYERS=${GPU_LAYERS:-40}
CPU_LAYERS=${CPU_LAYERS:-0}
CLUSTER_AUTO=${CLUSTER_AUTO:-no}
EXPERT_QUANT=${EXPERT_QUANT:-auto}
STREAM_LOAD=${STREAM_LOAD:-auto}
OBJECTIVE=${OBJECTIVE:-layer_recon}
SCHEDULE=${SCHEDULE:-full}
CARRY_MODE=${CARRY_MODE:-ema}
VARIANTS=${VARIANTS:-}
BITS=${BITS:-4}
STEPS=${STEPS:-10000}
WARMUP_STEPS=${WARMUP_STEPS:-100}
DECAY_STEPS=${DECAY_STEPS:-400}
PATIENCE=${PATIENCE:-8}
EVAL_EVERY=${EVAL_EVERY:-100}
TRAIN_DOCS=${TRAIN_DOCS:-3200}
TRAIN_MAX_TOKENS=${TRAIN_MAX_TOKENS:-256}
TRAIN_BATCH_SIZE=${TRAIN_BATCH_SIZE:-8}
EVAL_BATCH_SIZE=${EVAL_BATCH_SIZE:-16}
LR=${LR:-3e-4}
RATIO_ALPHA=${RATIO_ALPHA:-0.03}
SEED=${SEED:-42}
CLEANUP_RECON_CACHE=${CLEANUP_RECON_CACHE:-auto}
RESUME=${RESUME:-yes}
SMOKE_ONLY=${SMOKE_ONLY:-no}
TRAIN_ONLY=${TRAIN_ONLY:-yes}

exec "$PYTHON" -m evaluation.train_hnet_engram \
  --model-id "$MODEL_ID" \
  --data-dir "$DATA_DIR" \
  --out-dir "$OUT_DIR" \
  --offload-dir "$OFFLOAD_DIR" \
  --lut-cache-dir "$LUT_CACHE_DIR" \
  --gpu-layers "$GPU_LAYERS" \
  --cpu-layers "$CPU_LAYERS" \
  --cluster-auto "$CLUSTER_AUTO" \
  --expert-quant "$EXPERT_QUANT" \
  --stream-load "$STREAM_LOAD" \
  --objective "$OBJECTIVE" \
  --schedule "$SCHEDULE" \
  --carry-mode "$CARRY_MODE" \
  --variants "$VARIANTS" \
  --bits "$BITS" \
  --steps "$STEPS" \
  --warmup-steps "$WARMUP_STEPS" \
  --decay-steps "$DECAY_STEPS" \
  --patience "$PATIENCE" \
  --eval-every "$EVAL_EVERY" \
  --train-docs "$TRAIN_DOCS" \
  --train-max-tokens "$TRAIN_MAX_TOKENS" \
  --train-batch-size "$TRAIN_BATCH_SIZE" \
  --eval-batch-size "$EVAL_BATCH_SIZE" \
  --lr "$LR" \
  --ratio-alpha "$RATIO_ALPHA" \
  --seed "$SEED" \
  --cleanup-recon-cache "$CLEANUP_RECON_CACHE" \
  --resume "$RESUME" \
  --smoke-only "$SMOKE_ONLY" \
  --train-only "$TRAIN_ONLY"
