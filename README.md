# Engram-Representation

Boundary-Routed Memory (**BRM**): dynamic H-Net boundary routing (`goombalab/hnet`) and low-bit quantization (`INT4`/`INT2`) for off-accelerator hashed $n$-gram (Engram) lookup tables across token-level and byte-level open-weight language models, keeping 100% of base backbone weights strictly frozen.

## Locked 3-Model Study

1. **`Qwen/Qwen4-35B-A3B-FP8`** — 40-layer MoE token-level LLM with a native `20.5B` Layer-2 bigram+trigram context-gated Engram table (`layers.1.ple`, `19.1 GB` FP8).
2. **`facebook/blt-1b`** — 1.0B byte-level Meta BLT LLM with 6 un-gated Layer-0 byte hash tables ($n \in \{3..8\}$, `3.07B` params, `6.14 GB` BF16).
3. **`facebook/blt-7b`** — 7.0B byte-level Meta BLT LLM with 6 un-gated Layer-0 byte hash tables ($n \in \{3..8\}$, `3.84B` params, `7.68 GB` BF16).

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

## Quickstart (`uv`)

Each model family runs in an isolated `uv` virtual environment under `.venvs/<env>` (`base`, `qwen4`, `blt`), selected automatically via [scripts/environment.sh](scripts/environment.sh).

```bash
# 1. Provision isolated per-model uv environments
UV_ENV=all bash scripts/setup/setup_uv_env.sh

# 2. Clone pinned upstream repositories verbatim (hnet, blt, Engram)
BASELINE_GROUPS=core bash scripts/setup/fetch_baselines.sh

# 3. Run unit and forensic regression tests
.venvs/base/bin/pytest -v

# 4. Prepare local streams and splits
bash scripts/data/prepare_streams.sh

# 5. Train BRM checkpoints (0 backbone weights trained; BF16 GPU)
bash scripts/evaluation/train_hnet_engram.sh
MODEL_ID=facebook/blt-1b bash scripts/evaluation/train_hnet_blt.sh
MODEL_ID=facebook/blt-7b bash scripts/evaluation/train_hnet_blt.sh

# 6. Run unified ACL evaluation suites, form-vs-meaning audits, and mechanistic diagnostics
PASSES="shared axis repr" bash scripts/evaluation/eval_acl_qwen4_suite.sh
MODEL_ID=facebook/blt-1b PASSES="shared orders" bash scripts/evaluation/eval_acl_blt_suite.sh
MODEL_ID=facebook/blt-7b PASSES="shared repr axis orders" bash scripts/evaluation/eval_acl_blt_suite.sh
MODEL=qwen4 bash scripts/evaluation/audit_form_meaning.sh
MODEL=blt MODEL_ID=facebook/blt-1b bash scripts/evaluation/audit_form_meaning.sh
MODEL=blt MODEL_ID=facebook/blt-7b bash scripts/evaluation/audit_form_meaning.sh
bash scripts/evaluation/analyze_router_vs_lexical.sh
MODEL=qwen4 bash scripts/evaluation/analyze_hnet_routing.sh
MODEL=blt MODEL_ID=facebook/blt-1b bash scripts/evaluation/analyze_hnet_routing.sh
MODEL=blt MODEL_ID=facebook/blt-7b bash scripts/evaluation/analyze_hnet_routing.sh
```
