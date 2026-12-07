"""
Provision isolated per-model `uv` virtual environments under `.venvs/<env_name>`.

Each official Engram model family gets its own clean `uv` virtual environment so incompatible
dependencies (`transformers` main for Qwen4/Qwen3.8/DeepSeek-V4.1, `xformers` + `bytelatent`
deps for Meta BLT-1B/7B, standard eval stack for baseline audits/plots) never collide.

Usage:
    python -m setup.setup_uv_env --env qwen4 --venv-root .venvs --python-version 3.12
"""

from __future__ import annotations

import argparse
import shutil
import subprocess
from pathlib import Path


# Mapping from named uv environment to editable install extras in pyproject.toml.
ENV_EXTRAS: dict[str, str] = {
    "base": ".[dev,eval]",
    "qwen4": ".[dev,qwen4]",
    "deepseek": ".[dev,deepseek]",
    "blt": ".[dev,blt]",
}


def resolve_env_targets(env_name: str) -> list[str]:
    """
    Expand `env_name` (`base`, `qwen4`, `deepseek`, `blt`, or `all`) into ordered target names.
    """
    if env_name == "all":
        return list(ENV_EXTRAS.keys())
    assert env_name in ENV_EXTRAS, f"unknown UV_ENV '{env_name}'; expected one of {list(ENV_EXTRAS)} or 'all'"
    return [env_name]


def build_uv_commands(
    env_name: str,
    venv_root: Path,
    python_version: str,
    torch_index: str,
) -> list[list[str]]:
    """
    Build exact `uv venv` and `uv pip install` commands for one isolated model environment.
    """
    venv_dir = venv_root / env_name
    venv_py = venv_dir / "bin" / "python"
    install_cmd = ["uv", "pip", "install", "--python", str(venv_py), "-e", ENV_EXTRAS[env_name]]
    if torch_index:
        install_cmd.extend(["--extra-index-url", torch_index, "--index-strategy", "unsafe-best-match"])

    cmds = [
        ["uv", "venv", "--python", python_version, str(venv_dir)],
        install_cmd,
    ]
    if env_name == "blt" and "cu130" in torch_index:
        cmds.append(["uv", "pip", "install", "--python", str(venv_py), "-U", "mslk", "--index-url", torch_index])
    return cmds


def parse_args() -> argparse.Namespace:
    """
    Parse CLI flags for per-model `uv` environment provisioning.
    """
    parser = argparse.ArgumentParser(description="Create isolated per-model uv virtual environments.")
    parser.add_argument("--env", default="base", choices=[*ENV_EXTRAS.keys(), "all"])
    parser.add_argument("--venv-root", type=Path, default=Path(".venvs"))
    parser.add_argument("--python-version", default="3.12")
    parser.add_argument("--torch-index", default="")
    return parser.parse_args()


def main() -> None:
    """
    Create and populate one or all isolated per-model `uv` virtual environments.
    """
    args = parse_args()
    assert shutil.which("uv") is not None, "uv not found on PATH; install uv from https://docs.astral.sh/uv/"
    args.venv_root.mkdir(parents=True, exist_ok=True)

    for target in resolve_env_targets(args.env):
        print(f"[uv] Provisioning isolated environment '.venvs/{target}' ({ENV_EXTRAS[target]})...", flush=True)
        for cmd in build_uv_commands(target, args.venv_root, args.python_version, args.torch_index):
            subprocess.run(cmd, check=True)
        print(f"[uv] Ready: {args.venv_root / target / 'bin' / 'python'}", flush=True)


if __name__ == "__main__":
    main()
