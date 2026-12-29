#!/bin/bash
# Build layered CUDA 13.0 Blackwell (sm_120) Docker images: engram-qwen4:cu130 -> engram-blt:cu130.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
if [[ -z "${DOCKER_HOST:-}" && -S "/run/user/$(id -u)/docker.sock" ]]; then
  export DOCKER_HOST="unix:///run/user/$(id -u)/docker.sock"
fi

echo "[docker-build] Building engram-qwen4:cu130 ..."
docker build -f "$ROOT/docker/Dockerfile.qwen4" -t engram-qwen4:cu130 "$ROOT/docker"

echo "[docker-build] Building engram-blt:cu130 ..."
docker build -f "$ROOT/docker/Dockerfile.blt" -t engram-blt:cu130 "$ROOT/docker"

docker images --format "table {{.Repository}}\t{{.Tag}}\t{{.Size}}\t{{.CreatedSince}}" | grep -E "REPOSITORY|engram-"
