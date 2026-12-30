#!/bin/bash
# Rootless Docker launcher for Engram-Representation on Blackwell/Ampere/Ada BF16 GPUs (e.g. s6000).
# Usage:
#   NO_GPU=1 bash docker/container_run.sh bash scripts/data/prepare_streams.sh
#   UV_ENV=blt bash docker/container_run.sh env MODEL_ID=facebook/blt-1b bash scripts/evaluation/train_hnet_blt.sh
#   UV_ENV=qwen4 bash docker/container_run.sh bash scripts/evaluation/train_hnet_engram.sh
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
if [[ -z "${DOCKER_HOST:-}" && -S "/run/user/$(id -u)/docker.sock" ]]; then
  export DOCKER_HOST="unix:///run/user/$(id -u)/docker.sock"
fi

if [[ -f "$ROOT/.env" ]]; then
  set -a
  # shellcheck disable=SC1091
  source "$ROOT/.env"
  set +a
fi

UV_ENV="${UV_ENV:-qwen4}"
if [[ -z "${IMAGE:-}" ]]; then
  if [[ "$UV_ENV" == "blt" ]]; then
    IMAGE="engram-blt:cu130"
  else
    IMAGE="engram-qwen4:cu130"
  fi
fi

if [[ -z "${RUN_MEM:-}" ]]; then
  if [[ "${NO_GPU:-0}" == "1" ]]; then
    RUN_MEM="24g"
  elif [[ "$UV_ENV" == "blt" ]]; then
    RUN_MEM="48g"
  elif [[ "${MODEL_ID:-}" == *Qwen3.8* || "${MODEL_ID:-}" == *qwen3.8* ]]; then
    RUN_MEM="92g"
  else
    RUN_MEM="76g"
  fi
fi
RUN_MEM_SWAP="${RUN_MEM_SWAP:-$RUN_MEM}"

HF_HOME="${HF_HOME:-/mnt/nvme/hf_home}"
if [[ ! -d "$HF_HOME" ]]; then
  HF_HOME="$ROOT/.cache/huggingface"
fi
HF_HUB_CACHE="${HF_HUB_CACHE:-$HF_HOME}"
HF_DATASETS_CACHE="${HF_DATASETS_CACHE:-$HF_HOME/datasets}"

mkdir -p "$ROOT/.cache/data" "$ROOT/.cache/runs" "$ROOT/.cache/offload" \
         "$ROOT/.cache/torch" "$ROOT/.cache/triton" "$ROOT/.cache/inductor" \
         "$ROOT/.cache/wandb" "$ROOT/results" "$HF_HOME" "$HF_DATASETS_CACHE"

GPU_ARGS=()
if [[ "${NO_GPU:-0}" != "1" ]]; then
  if [[ -n "${CUDA_VISIBLE_DEVICES:-}" ]]; then
    GPU_ARGS=(--gpus "device=${CUDA_VISIBLE_DEVICES}")
  else
    GPU_ARGS=(--gpus all)
  fi
fi

ENV_ARGS=(
  -e "PYTHON=/usr/local/bin/python3"
  -e "UV_ENV=${UV_ENV}"
  -e "PYTHONPATH=$ROOT/src:$ROOT/third_party/Engram:$ROOT/third_party/hnet:$ROOT/third_party/blt"
  -e "HF_HOME=${HF_HOME}"
  -e "HF_HUB_CACHE=${HF_HUB_CACHE}"
  -e "HUGGINGFACE_HUB_CACHE=${HF_HUB_CACHE}"
  -e "HF_DATASETS_CACHE=${HF_DATASETS_CACHE}"
  -e "HF_HUB_DISABLE_XET=1"
  -e "HF_XET_CHUNK_CACHE_SIZE_BYTES=0"
  -e "TORCH_HOME=$ROOT/.cache/torch"
  -e "TRITON_CACHE_DIR=$ROOT/.cache/triton"
  -e "TORCHINDUCTOR_CACHE_DIR=$ROOT/.cache/inductor"
  -e "WANDB_DIR=$ROOT/.cache/wandb"
  -e "PYTORCH_CUDA_ALLOC_CONF=${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"
  -e "OMP_NUM_THREADS=${RUN_THREADS:-8}"
  -e "MKL_NUM_THREADS=${RUN_THREADS:-8}"
  -e "OPENBLAS_NUM_THREADS=${RUN_THREADS:-8}"
)

for var in \
  HF_TOKEN WANDB_API_KEY WANDB_MODE WANDB_PROJECT WANDB_ENTITY WANDB_RUN_GROUP WANDB_TAGS WANDB_DISABLED \
  MODEL MODEL_ID PASSES MODES GPU_LAYERS CPU_LAYERS LUT_DEVICE INCLUDE_PAWS \
  SMOKE_ONLY SMOKE RESUME TRAIN_ONLY BATCH_SIZE LONG_BATCH_SIZE TOKEN_BUDGET STREAM_BYTES \
  CLEANUP_RECON_CACHE GRAD_CHECKPOINT OVERWRITE CLUSTER_AUTO \
  OUT_DIR CKPT_DIR OUTPUT OUT_PATH CACHE_DIR DATA_DIR OFFLOAD_DIR RESULTS_DIR PAPER_DIR \
  STEPS SCHEDULE SEED N_REPS OBJECTIVE BITS LR RATIO_ALPHA ALPHA_N2 ALPHA_N4 \
  TRAIN_DOCS TRAIN_MAX_TOKENS TRAIN_MAX_BYTES TRAIN_BATCH_SIZE EVAL_BATCH_SIZE GRAD_ACCUM \
  WARMUP_STEPS DECAY_STEPS PATIENCE EVAL_EVERY \
  BPB_DOCS REPR_LAYERS ISOLATED_PATCHING QWEN_FIRST_TOK_BYTES_JSON \
  MAX_DOMAIN_DOCS MAX_POPQA MAX_MC MAX_HELLASWAG MAX_XWINOGRAD MAX_FLORES \
  SKIP_BPB PARITY_CHECK PARITY_ONLY DRY_RUN_LENGTHS EXPORT_FIRST_TOK_BYTES_ONLY \
  RECOMPUTE_STATS_ONLY SOURCE_SUITE_JSON \
  EXPERT_QUANT STREAM_LOAD LUT_CACHE_DIR GPU_LAYERS_FP8 CPU_LAYERS_FP8 \
  ROUTER_CONV_KERNEL CARRY_MODE VARIANTS \
  N_DOCS MAX_LENGTH CLEANUP_SHARDS; do
  if [[ -n "${!var:-}" ]]; then
    ENV_ARGS+=(-e "$var")
  fi
done

MOUNT_ARGS=(-v "$ROOT:$ROOT")
RP_ROOT="$(realpath "$ROOT")"
RP_HF="$(realpath "$HF_HOME")"
if [[ "$RP_HF" != "$RP_ROOT" && "$RP_HF" != "$RP_ROOT/"* ]]; then
  MOUNT_ARGS+=(-v "$RP_HF:$RP_HF")
fi

CONTAINER_NAME="${CONTAINER_NAME:-engram-${UV_ENV}-$$}"
echo "[docker-run] name=${CONTAINER_NAME} image=${IMAGE} mem=${RUN_MEM} swap=${RUN_MEM_SWAP} shm=${RUN_SHM:-16g} gpu=${NO_GPU:-0}" >&2
exec docker run --rm --init \
  --name "${CONTAINER_NAME}" \
  --memory="${RUN_MEM}" \
  --memory-swap="${RUN_MEM_SWAP}" \
  --shm-size="${RUN_SHM:-16g}" \
  "${GPU_ARGS[@]}" \
  "${ENV_ARGS[@]}" \
  "${MOUNT_ARGS[@]}" \
  -w "$ROOT" \
  "$IMAGE" \
  "$@"
