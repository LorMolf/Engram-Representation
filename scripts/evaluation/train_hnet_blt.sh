#!/bin/bash
# Train and evaluate end-to-end unsupervised official goombalab/hnet (BRM) on frozen Meta BLT-1B / BLT-7B.
set -euo pipefail
UV_ENV=${UV_ENV:-blt}
source "$(dirname "${BASH_SOURCE[0]}")/../environment.sh"

MODEL_ID=${MODEL_ID:-facebook/blt-1b}
DATA_DIR=${DATA_DIR:-.cache/data}
OUT_DIR=${OUT_DIR:-auto}
BITS=${BITS:-4}
STEPS=${STEPS:-5000}
WARMUP_STEPS=${WARMUP_STEPS:-60}
DECAY_STEPS=${DECAY_STEPS:-200}
PATIENCE=${PATIENCE:-8}
EVAL_EVERY=${EVAL_EVERY:-50}
TRAIN_DOCS=${TRAIN_DOCS:-3200}
TRAIN_MAX_BYTES=${TRAIN_MAX_BYTES:-512}
ALPHA_N2=${ALPHA_N2:-0.5}
ALPHA_N4=${ALPHA_N4:-2.0}
SCHEDULE=${SCHEDULE:-full}
BATCH_SIZE=${BATCH_SIZE:-4}
GRAD_ACCUM=${GRAD_ACCUM:-2}
EVAL_BATCH_SIZE=${EVAL_BATCH_SIZE:-16}
LR=${LR:-1e-3}
MAX_DOMAIN_DOCS=${MAX_DOMAIN_DOCS:-200}
MAX_POPQA=${MAX_POPQA:-300}
MAX_MC=${MAX_MC:-300}
MAX_HELLASWAG=${MAX_HELLASWAG:-300}
MAX_XWINOGRAD=${MAX_XWINOGRAD:-0}
LUT_DEVICE=${LUT_DEVICE:-auto}
GRAD_CHECKPOINT=${GRAD_CHECKPOINT:-auto}
ROUTER_CONV_KERNEL=${ROUTER_CONV_KERNEL:-8}
CARRY_MODE=${CARRY_MODE:-ste_ffill}
VARIANTS=${VARIANTS:-}
SEED=${SEED:-42}
TRAIN_ONLY=${TRAIN_ONLY:-yes}
RESUME=${RESUME:-yes}
SMOKE_ONLY=${SMOKE_ONLY:-no}

exec "$PYTHON" -m evaluation.train_hnet_blt \
  --model-id "$MODEL_ID" \
  --data-dir "$DATA_DIR" \
  --out-dir "$OUT_DIR" \
  --bits "$BITS" \
  --steps "$STEPS" \
  --warmup-steps "$WARMUP_STEPS" \
  --decay-steps "$DECAY_STEPS" \
  --patience "$PATIENCE" \
  --eval-every "$EVAL_EVERY" \
  --train-docs "$TRAIN_DOCS" \
  --train-max-bytes "$TRAIN_MAX_BYTES" \
  --alpha-n2 "$ALPHA_N2" \
  --alpha-n4 "$ALPHA_N4" \
  --schedule "$SCHEDULE" \
  --batch-size "$BATCH_SIZE" \
  --grad-accum "$GRAD_ACCUM" \
  --eval-batch-size "$EVAL_BATCH_SIZE" \
  --lr "$LR" \
  --seed "$SEED" \
  --max-domain-docs "$MAX_DOMAIN_DOCS" \
  --max-popqa "$MAX_POPQA" \
  --max-mc "$MAX_MC" \
  --max-hellaswag "$MAX_HELLASWAG" \
  --max-xwinograd "$MAX_XWINOGRAD" \
  --lut-device "$LUT_DEVICE" \
  --grad-checkpoint "$GRAD_CHECKPOINT" \
  --router-conv-kernel "$ROUTER_CONV_KERNEL" \
  --carry-mode "$CARRY_MODE" \
  --variants "$VARIANTS" \
  --train-only "$TRAIN_ONLY" \
  --resume "$RESUME" \
  --smoke-only "$SMOKE_ONLY"
