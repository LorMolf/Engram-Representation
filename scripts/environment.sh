#!/bin/bash
# Shared environment variables, per-model uv virtualenv selection, and Python path for all launchers.
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"
export PYTHONPATH="$ROOT/src:$ROOT/third_party/Engram:$ROOT/third_party/ConceptMoE:$ROOT/third_party/hnet:$ROOT/third_party/blt${PYTHONPATH:+:$PYTHONPATH}"
export HF_HUB_DISABLE_XET="${HF_HUB_DISABLE_XET:-1}"
export HF_XET_CHUNK_CACHE_SIZE_BYTES="${HF_XET_CHUNK_CACHE_SIZE_BYTES:-0}"
UV_ENV="${UV_ENV:-base}"
VENV_PY="$ROOT/.venvs/$UV_ENV/bin/python"
if [ -z "${PYTHON:-}" ]; then
  if [ -x "$VENV_PY" ]; then
    PYTHON="$VENV_PY"
  else
    PYTHON="python3"
  fi
fi
