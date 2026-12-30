# Engram-Representation

Boundary-Routed Memory (**BRM**): dynamic H-Net boundary routing (`goombalab/hnet`) and low-bit quantization (`INT4`/`INT2`) for off-accelerator hashed $n$-gram (Engram) lookup tables across token-level and byte-level open-weight language models, keeping 100% of base backbone weights strictly frozen.

## Locked 4-Model Study

1. **`Qwen/Qwen4-35B-A3B-FP8`** — 40-layer MoE token-level LLM with a native `20.5B` Layer-2 bigram+trigram context-gated Engram table (`layers.1.ple`, `19.1 GB` FP8).
2. **`Qwen/Qwen3.8-Flash-Next-FP8`** — 48-layer MoE token-level LLM (`512` experts, `d=2560`) with a native `51.2B` Layer-2 bigram+trigram context-gated Engram table (`layers.1.ple`, `51.2 GB` FP8), shard-streamed with native FP8 Stage A (`L0..L1`) and packed NF4 MoE Stage B (`~74.8 GB` VRAM + `51.2 GB` CPU LUT).
3. **`facebook/blt-1b`** — 1.0B byte-level Meta BLT LLM with 6 un-gated Layer-0 byte hash tables ($n \in \{3..8\}$, `3.07B` params, `6.14 GB` BF16).
4. **`facebook/blt-7b`** — 7.0B byte-level Meta BLT LLM with 6 un-gated Layer-0 byte hash tables ($n \in \{3..8\}$, `3.84B` params, `7.68 GB` BF16).

## Repository Layout

Every folder contains a plain `README.md`. Plans, decisions, and experiment logs live in `scripts/<topic>/` (`repo-ledger`; see root [TODO.md](TODO.md)).

| Folder | Purpose |
| :--- | :--- |
| [src/data/](src/data/README.md) | Strictly disjoint train/val/calibration/eval split loaders, frozen ACL benchmark datasets, and form-vs-meaning loaders. |
| [src/memory/](src/memory/README.md) | Verbatim `goombalab/hnet` dynamic chunking loader (`official_hnet.py`), per-stream dual rate controller, and batched stepwise `DeChunkLayer`. |
| [src/evaluation/](src/evaluation/README.md) | Unified 3-model Engram adapters, BRM trainers, frozen ACL evaluation drivers, form-vs-meaning audit, contextual-vs-lexical router diagnostics, and manuscript artifact verifier. |
| [scripts/evaluation/](scripts/evaluation/README.md) | Thin bash launchers mirroring `src/evaluation/` plus topic `TODO.md` and `WALKTHROUGH.md`. |
| [src/setup/](src/setup/README.md) | Pinned upstream baseline repository fetcher and isolated `uv` virtual environment provisioner. |
| [third_party/](third_party/README.md) | Pinned manifest (`baselines.json`) of the 3 verbatim upstream repositories (`hnet`, `blt`, `Engram`). |
| [results/](results/README.md) | Frozen raw JSON evaluation artifacts for `Qwen4-35B-A3B`, `BLT-1B`, and `BLT-7B`. |
| [tests/](tests/README.md) | Automated unit and integration test suite covering routing parity, sparse physical gather, split disjointness, and scorers. |

## Hosted BF16 GPU Quickstart (`uv`)

All trainers and evaluators require a native BF16 GPU (`SM >= 8.0`, e.g., `A100`, `H100`, `L40S`, `RTX 4090/6000`, `L4`) and refuse FP16-only hardware (`T4`). Each model family runs in an isolated `uv` virtualenv under `.venvs/<env>` (`base`, `qwen4`, `blt`), selected automatically via [scripts/environment.sh](scripts/environment.sh).

### 1. Provision Environments, Upstream Repos, and Data

```bash
# Export your HuggingFace token (required for gated facebook/blt-1b and facebook/blt-7b)
export HF_TOKEN="hf_..."

# Create isolated uv virtual environments (.venvs/base, .venvs/qwen4, .venvs/blt)
UV_ENV=all bash scripts/setup/setup_uv_env.sh

# Clone pinned upstream repositories verbatim (hnet, blt, Engram)
BASELINE_GROUPS=core bash scripts/setup/fetch_baselines.sh

# Verify full offline test suite (zero GPU required)
.venvs/base/bin/pytest -v

# Prepare 30 MB FineWeb-Edu stream (~6,163 docs), diagnostic splits, and official FLORES-200 archive
bash scripts/data/prepare_streams.sh
```

### 2. Optional 2-Minute Live Smoke Check

```bash
SMOKE_ONLY=yes bash scripts/evaluation/train_hnet_engram.sh
MODEL_ID=facebook/blt-1b SMOKE_ONLY=yes bash scripts/evaluation/train_hnet_blt.sh
```

### 3. Full 3-Model BF16 Training & Evaluation (Independent Per Model)

> On GPUs with `>= 48 GB` VRAM, default `GPU_LAYERS=40 CPU_LAYERS=0` fits all 40 Qwen4 layers on GPU (with the 20.5B Engram LUT pinned in host CPU RAM). On `24 GB` GPUs (e.g., L4), pass `GPU_LAYERS=20 CPU_LAYERS=20` for Qwen4 and `LUT_DEVICE=cpu` for BLT-7B. All launchers are `--resume yes` by default and write final JSONs directly into `results/`.

```bash
# --- Step 0 (CPU-only, ~3s): export Qwen4 first-token byte counts from the frozen tokenizer ---
EXPORT_FIRST_TOK_BYTES_ONLY=yes bash scripts/evaluation/eval_acl_qwen4_suite.sh

# --- Model 1 (smallest): Meta BLT-1B (4 checkpoints -> Pass A/Orders/Repr/Axis -> Form-vs-Meaning -> Mechanistic) ---
MODEL_ID=facebook/blt-1b bash scripts/evaluation/train_hnet_blt.sh
MODEL_ID=facebook/blt-1b PASSES="shared orders repr axis" INCLUDE_PAWS=yes \
  QWEN_FIRST_TOK_BYTES_JSON=.cache/runs/qwen4_acl_final/qwen_first_tok_bytes.json \
  bash scripts/evaluation/eval_acl_blt_suite.sh
MODEL=blt MODEL_ID=facebook/blt-1b bash scripts/evaluation/audit_form_meaning.sh
MODEL=blt MODEL_ID=facebook/blt-1b bash scripts/evaluation/analyze_hnet_routing.sh

# --- Model 2: Meta BLT-7B (4 checkpoints -> Pass A/Orders/Repr/Axis -> Form-vs-Meaning -> Mechanistic) ---
MODEL_ID=facebook/blt-7b bash scripts/evaluation/train_hnet_blt.sh
MODEL_ID=facebook/blt-7b PASSES="shared orders repr axis" INCLUDE_PAWS=yes \
  QWEN_FIRST_TOK_BYTES_JSON=.cache/runs/qwen4_acl_final/qwen_first_tok_bytes.json \
  bash scripts/evaluation/eval_acl_blt_suite.sh
MODEL=blt MODEL_ID=facebook/blt-7b bash scripts/evaluation/audit_form_meaning.sh
MODEL=blt MODEL_ID=facebook/blt-7b bash scripts/evaluation/analyze_hnet_routing.sh

# --- Model 3: Qwen4-35B-A3B (7 checkpoints -> Pass A/B/C -> Form-vs-Meaning -> Router-vs-Lexical -> Mechanistic) ---
bash scripts/evaluation/train_hnet_engram.sh
PASSES="shared axis repr" bash scripts/evaluation/eval_acl_qwen4_suite.sh
MODEL=qwen4 bash scripts/evaluation/audit_form_meaning.sh
bash scripts/evaluation/analyze_router_vs_lexical.sh
MODEL=qwen4 bash scripts/evaluation/analyze_hnet_routing.sh

# --- Model 4 (last): Qwen3.8-Flash-Next-FP8 (96+ GB GPU; Stage A native FP8 L0..1 + Stage B Packed NF4 48L) ---
MODEL_ID=Qwen/Qwen3.8-Flash-Next-FP8 bash scripts/evaluation/train_hnet_engram.sh
MODEL_ID=Qwen/Qwen3.8-Flash-Next-FP8 GPU_LAYERS=48 PASSES="shared axis repr" bash scripts/evaluation/eval_acl_qwen4_suite.sh
MODEL=qwen4 MODEL_ID=Qwen/Qwen3.8-Flash-Next-FP8 GPU_LAYERS=48 bash scripts/evaluation/audit_form_meaning.sh
MODEL_ID=Qwen/Qwen3.8-Flash-Next-FP8 bash scripts/evaluation/analyze_router_vs_lexical.sh
MODEL=qwen4 MODEL_ID=Qwen/Qwen3.8-Flash-Next-FP8 bash scripts/evaluation/analyze_hnet_routing.sh
bash scripts/evaluation/qwen38_stream_loader.sh
```

To run all 4 models end-to-end on a 96 GB Blackwell workstation with strict Docker cgroup RAM caps (`BLT-1B -> BLT-7B -> Qwen4` in Wave 1, `Qwen3.8` last in Wave 2):
```bash
FRESH_START=yes bash docker/run_all_4_models_s6000.sh
```

### 4. Strict Manuscript & Artifact Verification

The LaTeX manuscript lives in its own Overleaf repository under `paper/`; once the freshly generated `results/*.json` artifacts are placed alongside `paper/`, run:

```bash
bash scripts/evaluation/sync_paper_artifacts.sh
```
