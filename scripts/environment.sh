#!/bin/bash
# Shared environment variables and Python path for all repository launchers.
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"
export PYTHONPATH="$ROOT/src:$ROOT/third_party/Engram:$ROOT/third_party/ConceptMoE:$ROOT/third_party/hnet${PYTHONPATH:+:$PYTHONPATH}"
PYTHON="${PYTHON:-python3}"
