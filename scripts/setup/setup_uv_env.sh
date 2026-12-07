#!/bin/bash
# Create an isolated per-model uv virtualenv under .venvs/<UV_ENV> (base, qwen4, deepseek, blt, or all).
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/../environment.sh"

UV_ENV=${UV_ENV:-base}
VENV_ROOT=${VENV_ROOT:-.venvs}
PYTHON_VERSION=${PYTHON_VERSION:-3.12}
TORCH_INDEX=${TORCH_INDEX:-""}

exec "$PYTHON" -m setup.setup_uv_env \
  --env "$UV_ENV" \
  --venv-root "$VENV_ROOT" \
  --python-version "$PYTHON_VERSION" \
  --torch-index "$TORCH_INDEX"
