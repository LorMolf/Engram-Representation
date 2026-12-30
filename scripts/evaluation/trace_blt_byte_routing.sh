#!/bin/bash
# CPU-only BLT byte-routing tracer (`k=0` vs `k=8`) across scripts, code, and idioms.
set -euo pipefail
UV_ENV=${UV_ENV:-blt}
source "$(dirname "${BASH_SOURCE[0]}")/../environment.sh"

MODEL_NAME=${MODEL_NAME:-blt_1b}
TOK_EMB_SOURCE=${TOK_EMB_SOURCE:-.cache/runs/${MODEL_NAME}_tok_embeddings.pt}
ROUTER_CKPT=${ROUTER_CKPT:-k8=.cache/runs/${MODEL_NAME}_hnet_conv/brm_n2_multi_int4.pt}
DATA_DIR=${DATA_DIR:-.cache/data}
MAX_PER_STREAM=${MAX_PER_STREAM:-64}
MAX_BYTES=${MAX_BYTES:-512}
OUT_PATH=${OUT_PATH:-results/${MODEL_NAME}_byte_routing_traces.json}

exec "$PYTHON" -m evaluation.trace_blt_byte_routing \
  --model-name "$MODEL_NAME" \
  --tok-emb-source "$TOK_EMB_SOURCE" \
  --router-ckpt "$ROUTER_CKPT" \
  --data-dir "$DATA_DIR" \
  --max-per-stream "$MAX_PER_STREAM" \
  --max-bytes "$MAX_BYTES" \
  --out-path "$OUT_PATH" \
  "$@"
