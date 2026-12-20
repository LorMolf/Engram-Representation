#!/usr/bin/env bash
set -euo pipefail

MODEL="${MODEL:-qwen4}"
if [[ "${MODEL}" == "blt" ]]; then
  export UV_ENV="${UV_ENV:-blt}"
  CKPT_DIR="${CKPT_DIR:-.cache/runs/blt_1b_hnet_conv}"
  OUT_PATH="${OUT_PATH:-results/blt_1b_semiotic_audit.json}"
else
  export UV_ENV="${UV_ENV:-qwen4}"
  CKPT_DIR="${CKPT_DIR:-.cache/runs/qwen4_hnet_conv}"
  OUT_PATH="${OUT_PATH:-results/qwen4_semiotic_audit.json}"
fi

source "$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)/environment.sh"

MODEL_ID="${MODEL_ID:-}"
OFFLOAD_DIR="${OFFLOAD_DIR:-/content/offload}"
GPU_LAYERS="${GPU_LAYERS:-20}"
CPU_LAYERS="${CPU_LAYERS:-20}"
CLUSTER_AUTO="${CLUSTER_AUTO:-no}"
MAX_MAGPIE="${MAX_MAGPIE:-400}"
MAX_WIC="${MAX_WIC:-500}"
MAX_POPQA="${MAX_POPQA:-480}"
MAX_FLORES="${MAX_FLORES:-250}"
BATCH_SIZE="${BATCH_SIZE:-16}"
MODES="${MODES:-}"

ARGS=(
  --model "${MODEL}"
  --ckpt-dir "${CKPT_DIR}"
  --out-path "${OUT_PATH}"
  --offload-dir "${OFFLOAD_DIR}"
  --gpu-layers "${GPU_LAYERS}"
  --cpu-layers "${CPU_LAYERS}"
  --cluster-auto "${CLUSTER_AUTO}"
  --max-magpie "${MAX_MAGPIE}"
  --max-wic "${MAX_WIC}"
  --max-popqa "${MAX_POPQA}"
  --max-flores "${MAX_FLORES}"
  --batch-size "${BATCH_SIZE}"
)
[[ -n "${MODEL_ID}" ]] && ARGS+=(--model-id "${MODEL_ID}")
[[ -n "${MODES}" ]] && ARGS+=(--modes "${MODES}")

"${PYTHON_BIN}" -m evaluation.audit_semiotic_semantics "${ARGS[@]}" "$@"
