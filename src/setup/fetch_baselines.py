"""
Clone official upstream baseline repositories at pinned commits so baseline code and configs
are reused verbatim without manual re-implementation.

Usage:
    python -m setup.fetch_baselines --manifest third_party/baselines.json --groups core,compression,eval --target-dir third_party
"""

from __future__ import annotations

import argparse
import json
import subprocess
from pathlib import Path


def fetch_repository(name: str, url: str, commit: str, target_dir: Path) -> None:
    """
    Clone or update one upstream repository to its exact pinned commit SHA.

    Args:
        name: Directory name under target_dir.
        url: HTTPS git URL of the upstream repository.
        commit: Pinned commit SHA prefix or full SHA.
        target_dir: Parent directory holding cloned upstream repositories.
    """
    dest = target_dir / name
    if dest.exists():
        head = subprocess.run(
            ["git", "-C", str(dest), "rev-parse", "HEAD"],
            capture_output=True,
            text=True,
            check=True,
        ).stdout.strip()
        if head.startswith(commit):
            print(f"[ok] {name} @ {commit} (cached) -> {dest}")
            return
    else:
        subprocess.run(["git", "clone", "--filter=blob:none", url, str(dest)], check=True)
    subprocess.run(["git", "-C", str(dest), "fetch", "origin"], check=True)
    subprocess.run(["git", "-C", str(dest), "checkout", "--detach", commit], check=True)
    print(f"[ok] {name} @ {commit} -> {dest}")


def main() -> None:
    """
    Fetch all requested baseline groups from the pinned manifest JSON.
    """
    parser = argparse.ArgumentParser(description="Clone pinned official upstream baseline repositories.")
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--groups", required=True, help="Comma-separated groups from manifest, or 'all'.")
    parser.add_argument("--target-dir", type=Path, required=True)
    args = parser.parse_args()

    manifest = json.loads(args.manifest.read_text(encoding="utf-8"))
    selected = list(manifest.keys()) if args.groups == "all" else [g.strip() for g in args.groups.split(",") if g.strip()]
    for group in selected:
        assert group in manifest, f"unknown group '{group}'; available: {sorted(manifest.keys())}"

    args.target_dir.mkdir(parents=True, exist_ok=True)
    for group in selected:
        for name, entry in manifest[group].items():
            fetch_repository(name, entry["url"], entry["commit"], args.target_dir)


if __name__ == "__main__":
    main()
