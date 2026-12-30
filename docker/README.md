# docker

Layered CUDA 13.0 (`sm_120` Blackwell / Ampere / Ada) rootless Docker images and launcher wrapper for `Engram-Representation`.

## Images

| Image | Dockerfile | Purpose |
| :--- | :--- | :--- |
| `engram-qwen4:cu130` | `Dockerfile.qwen4` | PyTorch `2.14.1+cu130`, pinned `transformers` v5 (`d21dedb0b9e2`), `accelerate`, `datasets`, `kernels`, `pytest`, and base scientific stack for `Qwen/Qwen4-35B-A3B-FP8`, data preparation, and artifact verification. |
| `engram-blt:cu130` | `Dockerfile.blt` | Layered `FROM engram-qwen4:cu130` (zero PyTorch layer duplication), adding `xformers`, `mslk`, `tiktoken`, `blobfile`, `omegaconf`, `sentencepiece`, and BLT runtime dependencies for `facebook/blt-1b` and `facebook/blt-7b`. |

## Build & Run

```bash
# Build both layered images (auto-detects rootless Docker socket)
bash docker/build.sh

# CPU-only checks & data prep (zero GPU allocation)
NO_GPU=1 bash docker/container_run.sh pytest -v
NO_GPU=1 bash docker/container_run.sh bash scripts/data/prepare_streams.sh

# GPU runs (enforces hard --memory/--memory-swap caps: 48g BLT, 76g Qwen4, 92g Qwen3.8; override via RUN_MEM=...)
UV_ENV=blt MODEL_ID=facebook/blt-1b bash docker/container_run.sh bash scripts/evaluation/train_hnet_blt.sh
UV_ENV=qwen4 bash docker/container_run.sh bash scripts/evaluation/train_hnet_engram.sh

# Full 4-model autonomous 2-wave orchestrator on s6000 (BLT-1B -> BLT-7B -> Qwen4 -> Qwen3.8 last)
FRESH_START=yes bash docker/run_all_4_models_s6000.sh
```
