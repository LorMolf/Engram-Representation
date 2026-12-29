#!/bin/bash
# Run unified Qwen4 / Qwen3.8 gate anatomy, BRM + baseline routing/dechunking/quantization, depth geometry, and 6-task downstream suite.
set -euo pipefail
UV_ENV=${UV_ENV:-qwen4}
source "$(dirname "${BASH_SOURCE[0]}")/../environment.sh"

MODEL_ID=${MODEL_ID:-Qwen/Qwen4-35B-A3B-FP8}
DATA_DIR=${DATA_DIR:-.cache/data}
OUT_DIR=${OUT_DIR:-.cache/runs/qwen4_reviewer}
OUT_NAME=${OUT_NAME:-qwen4_reviewer_suite.json}
OFFLOAD_DIR=${OFFLOAD_DIR:-/content/offload}
LUT_CACHE_DIR=${LUT_CACHE_DIR:-.cache/qwen38_lut}
GPU_LAYERS=${GPU_LAYERS:-40}
CPU_LAYERS=${CPU_LAYERS:-0}
EXPERT_QUANT=${EXPERT_QUANT:-auto}
CLUSTER_AUTO=${CLUSTER_AUTO:-no}
BRM_CKPT_N4=${BRM_CKPT_N4:-""}
BRM_CKPT_N2=${BRM_CKPT_N2:-""}
BRM_CKPT_POSTGATE=${BRM_CKPT_POSTGATE:-""}
STRIDE_CKPT_N4=${STRIDE_CKPT_N4:-""}
ONLY_MODES=${ONLY_MODES:-""}
SKIP_ANATOMY=${SKIP_ANATOMY:-no}
SKIP_PROBES=${SKIP_PROBES:-no}
MAX_DOMAIN_DOCS=${MAX_DOMAIN_DOCS:-200}
MAX_POPQA=${MAX_POPQA:-300}
MAX_MC=${MAX_MC:-300}
MAX_HELLASWAG=${MAX_HELLASWAG:-300}
MAX_XWINOGRAD=${MAX_XWINOGRAD:-0}
MAX_PROBE=${MAX_PROBE:-200}
MAX_STAB=${MAX_STAB:-160}
BATCH_SIZE=${BATCH_SIZE:-16}
RESUME=${RESUME:-yes}

exec "$PYTHON" -m evaluation.audit_qwen4_reviewer_suite \
  --model-id "$MODEL_ID" \
  --data-dir "$DATA_DIR" \
  --out-dir "$OUT_DIR" \
  --out-name "$OUT_NAME" \
  --offload-dir "$OFFLOAD_DIR" \
  --lut-cache-dir "$LUT_CACHE_DIR" \
  --gpu-layers "$GPU_LAYERS" \
  --cpu-layers "$CPU_LAYERS" \
  --expert-quant "$EXPERT_QUANT" \
  --cluster-auto "$CLUSTER_AUTO" \
  --brm-ckpt-n4 "$BRM_CKPT_N4" \
  --brm-ckpt-n2 "$BRM_CKPT_N2" \
  --brm-ckpt-postgate "$BRM_CKPT_POSTGATE" \
  --stride-ckpt-n4 "$STRIDE_CKPT_N4" \
  --only-modes "$ONLY_MODES" \
  --skip-anatomy "$SKIP_ANATOMY" \
  --skip-probes "$SKIP_PROBES" \
  --max-domain-docs "$MAX_DOMAIN_DOCS" \
  --max-popqa "$MAX_POPQA" \
  --max-mc "$MAX_MC" \
  --max-hellaswag "$MAX_HELLASWAG" \
  --max-xwinograd "$MAX_XWINOGRAD" \
  --max-probe "$MAX_PROBE" \
  --max-stab "$MAX_STAB" \
  --batch-size "$BATCH_SIZE" \
  --resume "$RESUME"
