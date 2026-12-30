#!/bin/bash
# Autonomous 2-wave production orchestrator for all 4 locked models on RTX PRO 6000 Blackwell (s6000).
# Order: smaller models first (BLT-1B -> BLT-7B -> Qwen4-35B-A3B), Qwen3.8-Flash-Next last.
# Step 0 (CPU-only, ~3s): export Qwen4 first-token byte lengths from the frozen tokenizer so BLT-1B
#   and BLT-7B start immediately with zero protocol change (bit-identical to Qwen4 Pass A mode="on").
# Wave 1 (2 concurrent GPU slots, zero idle gaps, strict Docker cgroup RAM caps <=102g combined):
#   Slot 1: facebook/blt-1b (24g) -> immediately chains into Qwen/Qwen4-35B-A3B-FP8 (70g)
#   Slot 2: facebook/blt-7b (32g) running concurrently alongside BLT-1B (~34 GB VRAM) then Qwen4 (~61 GB VRAM)
# Wave 2 (exclusive GPU, LUT_CACHE_DIR=none, 92g/104g cgroup RAM caps):
#   Qwen/Qwen3.8-Flash-Next-FP8 (Stage A train -> Stage B Pass A/B/C -> Stage B FM -> Stage A rvl/mech -> Q38-0 parity)
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

FRESH_START="${FRESH_START:-no}"
ORCH_DIR="${ORCH_DIR:-.cache/runs/s6000_orchestrator}"
LOG_DIR="$ORCH_DIR/logs"
STATUS_DIR="$ORCH_DIR/status"
FTB_OUT_DIR="$ORCH_DIR/qwen_ftb"
FTB_JSON="$FTB_OUT_DIR/qwen_first_tok_bytes.json"

BLT1B_MEM="${BLT1B_MEM:-24g}"
BLT7B_MEM="${BLT7B_MEM:-32g}"
QWEN4_MEM="${QWEN4_MEM:-70g}"
QWEN38_MEM="${QWEN38_MEM:-92g}"
QWEN38_PARITY_MEM="${QWEN38_PARITY_MEM:-104g}"

BLT_BS="${BLT_BS:-32}"
BLT_LONG_BS="${BLT_LONG_BS:-16}"
BLT_ROUTER_CONV_KERNEL="${BLT_ROUTER_CONV_KERNEL:-8}"
BLT_CARRY_MODE="${BLT_CARRY_MODE:-ste_ffill}"

QWEN4_BS="${QWEN4_BS:-24}"
QWEN4_LONG_BS="${QWEN4_LONG_BS:-8}"
QWEN4_TOK_BUDGET="${QWEN4_TOK_BUDGET:-16384}"
QWEN_CARRY_MODE="${QWEN_CARRY_MODE:-ema}"

QWEN38_BS="${QWEN38_BS:-12}"
QWEN38_LONG_BS="${QWEN38_LONG_BS:-4}"
QWEN38_TOK_BUDGET="${QWEN38_TOK_BUDGET:-12288}"
QWEN38_FM_BS="${QWEN38_FM_BS:-16}"

mkdir -p "$LOG_DIR" "$STATUS_DIR" "$FTB_OUT_DIR"

log() {
  echo "[$(date '+%Y-%m-%d %H:%M:%S')] $*"
}

sys_snapshot() {
  local gpu ram disk
  gpu="$(nvidia-smi --query-gpu=utilization.gpu,memory.used,memory.total,power.draw --format=csv,noheader 2>/dev/null || echo 'n/a')"
  ram="$(free -m | awk '/^Mem:/ {printf "%d/%d MiB", $3, $2}')"
  disk="$(df -h "$ROOT" | awk 'NR==2 {printf "%s free (%s used)", $4, $5}')"
  log "[sys] GPU=[$gpu] RAM=[$ram] DISK=[$disk]"
}

run_stage() {
  local stage="$1"
  shift
  local done_file="$STATUS_DIR/${stage}.done"
  local fail_file="$STATUS_DIR/${stage}.failed"
  local stage_log="$LOG_DIR/${stage}.log"

  if [[ -f "$done_file" ]]; then
    log "[orch] SKIP $stage (already completed)"
    return 0
  fi

  rm -f "$fail_file"
  local t0
  t0="$(date +%s)"
  log "[orch] START $stage -> $stage_log"
  if "$@" > "$stage_log" 2>&1; then
    local dt=$(( $(date +%s) - t0 ))
    date -Iseconds > "$done_file"
    log "[orch] DONE  $stage (${dt}s)"
    sys_snapshot
    return 0
  else
    local rc=$?
    local dt=$(( $(date +%s) - t0 ))
    echo "rc=$rc elapsed=${dt}s time=$(date -Iseconds)" > "$fail_file"
    log "[orch] FAIL  $stage (rc=$rc after ${dt}s) — last 25 lines:"
    tail -n 25 "$stage_log" || true
    return "$rc"
  fi
}

prepare_workspace() {
  if [[ "$FRESH_START" == "yes" ]]; then
    local ts arch_dir
    ts="$(date '+%Y%m%d_%H%M%S')"
    arch_dir=".cache/archive_pre_blackwell/$ts"
    mkdir -p "$arch_dir"
    if compgen -G "results/*.json" > /dev/null; then
      mv results/*.json "$arch_dir/"
      log "[orch] Archived legacy results/*.json -> $arch_dir/"
    fi
    rm -rf .cache/smoke_e2e
    rm -rf .cache/runs/qwen4_* .cache/runs/blt_1b_* .cache/runs/blt_7b_* .cache/runs/qwen38_* .cache/runs/form_meaning_*
    rm -rf "$FTB_OUT_DIR"
    mkdir -p "$FTB_OUT_DIR"
    rm -f "$STATUS_DIR"/*.done "$STATUS_DIR"/*.failed
    log "[orch] Fresh Blackwell workspace initialized"
  else
    rm -f "$STATUS_DIR"/*.failed
    log "[orch] Resuming from existing .done markers in $STATUS_DIR"
  fi
}

export_qwen_first_tok_bytes_step() {
  run_stage qwen4_ftb_export env \
    NO_GPU=1 UV_ENV=qwen4 CONTAINER_NAME=engram-qwen4-ftb RUN_MEM=16g \
    MODEL_ID=Qwen/Qwen4-35B-A3B-FP8 OUT_DIR="$FTB_OUT_DIR" \
    EXPORT_FIRST_TOK_BYTES_ONLY=yes \
    bash docker/container_run.sh bash scripts/evaluation/eval_acl_qwen4_suite.sh
  test -s "$FTB_JSON"
}

run_slot1_blt1b_then_qwen4() {
  local tags1="prod,blackwell_s6000,wave1,blt_1b"
  local tags4="prod,blackwell_s6000,wave1,qwen4"
  trap 'rc=$?; [[ $rc -ne 0 ]] && touch "$STATUS_DIR/slot1.failed"' EXIT

  # --- Model 1 (smallest): Meta BLT-1B ---
  run_stage blt1b_train env \
    UV_ENV=blt CONTAINER_NAME=engram-blt1b-train RUN_MEM="$BLT1B_MEM" \
    MODEL_ID=facebook/blt-1b STEPS=5000 PATIENCE=8 LUT_DEVICE=cuda GRAD_CHECKPOINT=no RESUME=yes \
    ROUTER_CONV_KERNEL="$BLT_ROUTER_CONV_KERNEL" CARRY_MODE="$BLT_CARRY_MODE" \
    WANDB_TAGS="$tags1" \
    bash docker/container_run.sh bash scripts/evaluation/train_hnet_blt.sh

  run_stage blt1b_fm env \
    UV_ENV=blt CONTAINER_NAME=engram-blt1b-fm RUN_MEM="$BLT1B_MEM" \
    MODEL=blt MODEL_ID=facebook/blt-1b LUT_DEVICE=cuda BATCH_SIZE="$BLT_BS" \
    WANDB_TAGS="$tags1" \
    bash docker/container_run.sh bash scripts/evaluation/audit_form_meaning.sh

  run_stage blt1b_mech env \
    UV_ENV=blt CONTAINER_NAME=engram-blt1b-mech RUN_MEM="$BLT1B_MEM" \
    MODEL=blt MODEL_ID=facebook/blt-1b LUT_DEVICE=cuda BATCH_SIZE="$BLT_BS" \
    WANDB_TAGS="$tags1" \
    bash docker/container_run.sh bash scripts/evaluation/analyze_hnet_routing.sh

  run_stage blt1b_suite env \
    UV_ENV=blt CONTAINER_NAME=engram-blt1b-suite RUN_MEM="$BLT1B_MEM" \
    MODEL_ID=facebook/blt-1b PASSES="shared orders repr axis" INCLUDE_PAWS=yes LUT_DEVICE=cuda \
    BATCH_SIZE="$BLT_BS" LONG_BATCH_SIZE="$BLT_LONG_BS" \
    QWEN_FIRST_TOK_BYTES_JSON="$FTB_JSON" RESUME=yes \
    WANDB_TAGS="$tags1" \
    bash docker/container_run.sh bash scripts/evaluation/eval_acl_blt_suite.sh

  date -Iseconds > "$STATUS_DIR/model_blt_1b.done"
  log "[orch] MILESTONE 1/4 COMPLETE: facebook/blt-1b"

  # --- Model 3: Qwen/Qwen4-35B-A3B-FP8 (immediately fills Slot 1 alongside BLT-7B) ---
  run_stage qwen4_train env \
    UV_ENV=qwen4 CONTAINER_NAME=engram-qwen4-train RUN_MEM="$QWEN4_MEM" \
    MODEL_ID=Qwen/Qwen4-35B-A3B-FP8 STEPS=10000 PATIENCE=8 CLEANUP_RECON_CACHE=yes RESUME=yes \
    CARRY_MODE="$QWEN_CARRY_MODE" \
    WANDB_TAGS="$tags4" \
    bash docker/container_run.sh bash scripts/evaluation/train_hnet_engram.sh

  run_stage qwen4_suite env \
    UV_ENV=qwen4 CONTAINER_NAME=engram-qwen4-suite RUN_MEM="$QWEN4_MEM" \
    MODEL_ID=Qwen/Qwen4-35B-A3B-FP8 PASSES="shared axis repr" INCLUDE_PAWS=yes \
    BATCH_SIZE="$QWEN4_BS" LONG_BATCH_SIZE="$QWEN4_LONG_BS" TOKEN_BUDGET="$QWEN4_TOK_BUDGET" \
    RESUME=yes WANDB_TAGS="$tags4" \
    bash docker/container_run.sh bash scripts/evaluation/eval_acl_qwen4_suite.sh

  run_stage qwen4_fm env \
    UV_ENV=qwen4 CONTAINER_NAME=engram-qwen4-fm RUN_MEM="$QWEN4_MEM" \
    MODEL=qwen4 MODEL_ID=Qwen/Qwen4-35B-A3B-FP8 BATCH_SIZE=32 \
    WANDB_TAGS="$tags4" \
    bash docker/container_run.sh bash scripts/evaluation/audit_form_meaning.sh

  run_stage qwen4_rvl env \
    UV_ENV=qwen4 CONTAINER_NAME=engram-qwen4-rvl RUN_MEM="$QWEN4_MEM" \
    MODEL_ID=Qwen/Qwen4-35B-A3B-FP8 WANDB_TAGS="$tags4" \
    bash docker/container_run.sh bash scripts/evaluation/analyze_router_vs_lexical.sh

  run_stage qwen4_mech env \
    UV_ENV=qwen4 CONTAINER_NAME=engram-qwen4-mech RUN_MEM="$QWEN4_MEM" \
    MODEL=qwen4 MODEL_ID=Qwen/Qwen4-35B-A3B-FP8 WANDB_TAGS="$tags4" \
    bash docker/container_run.sh bash scripts/evaluation/analyze_hnet_routing.sh

  date -Iseconds > "$STATUS_DIR/model_qwen4.done"
  log "[orch] MILESTONE 3/4 COMPLETE: Qwen/Qwen4-35B-A3B-FP8"
}

run_slot2_blt7b() {
  local tags7="prod,blackwell_s6000,wave1,blt_7b"
  trap 'rc=$?; [[ $rc -ne 0 ]] && touch "$STATUS_DIR/slot2.failed"' EXIT

  # --- Model 2: Meta BLT-7B (runs concurrently with BLT-1B then Qwen4) ---
  run_stage blt7b_train env \
    UV_ENV=blt CONTAINER_NAME=engram-blt7b-train RUN_MEM="$BLT7B_MEM" \
    MODEL_ID=facebook/blt-7b STEPS=5000 PATIENCE=8 LUT_DEVICE=cuda GRAD_CHECKPOINT=no RESUME=yes \
    ROUTER_CONV_KERNEL="$BLT_ROUTER_CONV_KERNEL" CARRY_MODE="$BLT_CARRY_MODE" \
    WANDB_TAGS="$tags7" \
    bash docker/container_run.sh bash scripts/evaluation/train_hnet_blt.sh

  run_stage blt7b_fm env \
    UV_ENV=blt CONTAINER_NAME=engram-blt7b-fm RUN_MEM="$BLT7B_MEM" \
    MODEL=blt MODEL_ID=facebook/blt-7b LUT_DEVICE=cuda BATCH_SIZE="$BLT_BS" \
    WANDB_TAGS="$tags7" \
    bash docker/container_run.sh bash scripts/evaluation/audit_form_meaning.sh

  run_stage blt7b_mech env \
    UV_ENV=blt CONTAINER_NAME=engram-blt7b-mech RUN_MEM="$BLT7B_MEM" \
    MODEL=blt MODEL_ID=facebook/blt-7b LUT_DEVICE=cuda BATCH_SIZE="$BLT_BS" \
    WANDB_TAGS="$tags7" \
    bash docker/container_run.sh bash scripts/evaluation/analyze_hnet_routing.sh

  run_stage blt7b_suite env \
    UV_ENV=blt CONTAINER_NAME=engram-blt7b-suite RUN_MEM="$BLT7B_MEM" \
    MODEL_ID=facebook/blt-7b PASSES="shared orders repr axis" INCLUDE_PAWS=yes LUT_DEVICE=cuda \
    BATCH_SIZE="$BLT_BS" LONG_BATCH_SIZE="$BLT_LONG_BS" \
    QWEN_FIRST_TOK_BYTES_JSON="$FTB_JSON" RESUME=yes \
    WANDB_TAGS="$tags7" \
    bash docker/container_run.sh bash scripts/evaluation/eval_acl_blt_suite.sh

  date -Iseconds > "$STATUS_DIR/model_blt_7b.done"
  log "[orch] MILESTONE 2/4 COMPLETE: facebook/blt-7b"
}

run_wave2_qwen38() {
  local tags="prod,blackwell_s6000,wave2,qwen38"

  # --- Model 4 (last, exclusive GPU): Qwen/Qwen3.8-Flash-Next-FP8 (parity gate first) ---
  run_stage qwen38_parity env \
    UV_ENV=qwen4 CONTAINER_NAME=engram-qwen38-parity RUN_MEM="$QWEN38_PARITY_MEM" \
    MODEL_ID=Qwen/Qwen3.8-Flash-Next-FP8 LUT_CACHE_DIR=none \
    N_DOCS=128 GPU_LAYERS_FP8=32 CPU_LAYERS_FP8=16 \
    WANDB_TAGS="$tags" \
    bash docker/container_run.sh bash scripts/evaluation/qwen38_stream_loader.sh

  run_stage qwen38_train env \
    UV_ENV=qwen4 CONTAINER_NAME=engram-qwen38-train RUN_MEM="$QWEN38_MEM" \
    MODEL_ID=Qwen/Qwen3.8-Flash-Next-FP8 LUT_CACHE_DIR=none \
    STEPS=10000 PATIENCE=8 CLEANUP_RECON_CACHE=yes RESUME=yes \
    CARRY_MODE="$QWEN_CARRY_MODE" \
    WANDB_TAGS="$tags" \
    bash docker/container_run.sh bash scripts/evaluation/train_hnet_engram.sh

  run_stage qwen38_suite env \
    UV_ENV=qwen4 CONTAINER_NAME=engram-qwen38-suite RUN_MEM="$QWEN38_MEM" \
    MODEL_ID=Qwen/Qwen3.8-Flash-Next-FP8 GPU_LAYERS=48 CPU_LAYERS=0 EXPERT_QUANT=nf4 LUT_CACHE_DIR=none \
    PASSES="shared axis repr" INCLUDE_PAWS=yes \
    BATCH_SIZE="$QWEN38_BS" LONG_BATCH_SIZE="$QWEN38_LONG_BS" TOKEN_BUDGET="$QWEN38_TOK_BUDGET" \
    RESUME=yes WANDB_TAGS="$tags" \
    bash docker/container_run.sh bash scripts/evaluation/eval_acl_qwen4_suite.sh

  run_stage qwen38_fm env \
    UV_ENV=qwen4 CONTAINER_NAME=engram-qwen38-fm RUN_MEM="$QWEN38_MEM" \
    MODEL=qwen4 MODEL_ID=Qwen/Qwen3.8-Flash-Next-FP8 GPU_LAYERS=48 CPU_LAYERS=0 EXPERT_QUANT=nf4 \
    LUT_CACHE_DIR=none BATCH_SIZE="$QWEN38_FM_BS" \
    WANDB_TAGS="$tags" \
    bash docker/container_run.sh bash scripts/evaluation/audit_form_meaning.sh

  run_stage qwen38_rvl env \
    UV_ENV=qwen4 CONTAINER_NAME=engram-qwen38-rvl RUN_MEM="$QWEN38_MEM" \
    MODEL_ID=Qwen/Qwen3.8-Flash-Next-FP8 LUT_CACHE_DIR=none \
    WANDB_TAGS="$tags" \
    bash docker/container_run.sh bash scripts/evaluation/analyze_router_vs_lexical.sh

  run_stage qwen38_mech env \
    UV_ENV=qwen4 CONTAINER_NAME=engram-qwen38-mech RUN_MEM="$QWEN38_MEM" \
    MODEL=qwen4 MODEL_ID=Qwen/Qwen3.8-Flash-Next-FP8 LUT_CACHE_DIR=none \
    WANDB_TAGS="$tags" \
    bash docker/container_run.sh bash scripts/evaluation/analyze_hnet_routing.sh

  date -Iseconds > "$STATUS_DIR/model_qwen38.done"
  log "[orch] MILESTONE 4/4 COMPLETE: Qwen/Qwen3.8-Flash-Next-FP8"
}

main() {
  log "======================================================================"
  log "s6000 4-Model Production Orchestrator (FRESH_START=$FRESH_START)"
  log "Order: BLT-1B -> BLT-7B -> Qwen4-35B-A3B -> Qwen3.8-Flash-Next (last)"
  log "======================================================================"
  sys_snapshot
  prepare_workspace
  export_qwen_first_tok_bytes_step

  if [[ ! -f "$STATUS_DIR/wave1.done" ]]; then
    log "[orch] Launching Wave 1: Slot 1 (BLT-1B -> Qwen4) || Slot 2 (BLT-7B)"
    run_slot1_blt1b_then_qwen4 &
    local pid1=$!
    sleep 15
    run_slot2_blt7b &
    local pid2=$!

    local rc1=0 rc2=0
    wait "$pid1" || rc1=$?
    wait "$pid2" || rc2=$?
    if [[ "$rc1" -ne 0 || "$rc2" -ne 0 ]]; then
      log "[orch] ERROR: Wave 1 failed (slot1 rc=$rc1, slot2 rc=$rc2)"
      exit 1
    fi
    date -Iseconds > "$STATUS_DIR/wave1.done"
    log "[orch] WAVE 1 COMPLETE (BLT-1B + BLT-7B + Qwen4-35B-A3B)"
  else
    log "[orch] SKIP Wave 1 (already completed)"
  fi

  log "[orch] Launching Wave 2 (LAST): Qwen/Qwen3.8-Flash-Next-FP8 (exclusive GPU)"
  run_wave2_qwen38

  date -Iseconds > "$STATUS_DIR/all_4_models.done"
  log "======================================================================"
  log "ALL 4 MODELS COMPLETE ON s6000!"
  log "======================================================================"
  sys_snapshot
}

main "$@"
