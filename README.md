# Engram-Representation

Representation analysis and **H-Net-guided hashed $n$-gram (Engram) lookup table optimization** across **both token-level and byte-level** open-weight language models, targeting **both table RAM and lookup bandwidth** while keeping base LLM backbones strictly frozen.

![Vanilla Qwen4 Layer-2 Engram & 4-Lane Hyper-Connection Architecture](results/figures/qwen4_engram_architecture.svg)

## Verified Live Findings (Read First)

All numbers below come directly from saved raw JSON outputs in [results/](results/README.md) with full plots and plain-English explanations:

1. **Token-Level Gated Engram — Official `Qwen/Qwen4-35B-A3B-FP8`** (40L, `20.5B` Layer-2 bigram+trigram FP8 table; full report: [results/qwen4_engram_findings.md](results/qwen4_engram_findings.md)):
   - **Strong load-bearing memory with sparse context-gated access:** Disabling the 20.5B table degrades FineWeb-Edu UTF-8 BPB from **`0.7123` → `1.4164`** (`+0.7041`), yet the trained 4-stream gate averages just `0.0257` across 15,018 tokens while injecting `22.3%` of the hidden-state norm. Hyper-Connection Stream 0 stays near zero (`0.0005`) while Stream 1 carries `133×` more gate mass (`0.0613`).
   - **Early isotropy & corruption resilience:** Layer-2 Engram collapses global anisotropy from `0.953` (L2) to `0.744` (L10) vs. `0.921` OFF, and nearly doubles 5-corruption Noisy HellaSwag clean-vs-noisy stability (`0.614` ON vs. `0.343` OFF at L20).
   - **H-Net boundary alignment:** Unsupervised H-Net cosine boundaries correlate monotonically with the trained Qwen4 gate (`r = +0.297`, `rho = +0.339`, rising across all 10 deciles from `0.0156` to `0.0301`). Zero-shot `hnet_top50` retains `69.1%` of BPB gain and exceeds full `on` on PAWS (`0.681 / +0.071` vs. `0.669 / +0.052`) and WiC (`0.656 / +0.057` vs. `0.637 / +0.049`).

2. **Byte-Level Un-Gated 6-Order Engram — Official Meta `facebook/blt-1b`** (`1.0B` backbone + `3.072B` across 6 byte hash tables $n \in \{3..8\}$, `6.14 GB` BF16; full report: [results/blt_1b_engram_findings.md](results/blt_1b_engram_findings.md)):
   - **Extreme bit-width compressibility is universal:** `INT4` (`1.54 GB` = 4× smaller) adds only `+0.0020` FineWeb EN BPB (`0.8209 → 0.8229`) and matches full BF16 **to 3 decimal places on 5-task downstream accuracy (`49.2%` vs. `49.2%`, ARC `+1.0 pt`)**. Even `INT2` (`0.77 GB` = 8× smaller) adds just `+0.0144` EN BPB (`0.8353`) and edges out BF16 on GSM8K (`0.8511` vs. `0.8529`). Disabling all 6 tables collapses 5-task accuracy by `-16.8 pts` (`49.2% → 32.4%`).
   - **Script-dependent byte n-gram order physics ($n=3\dots 8$):** In Chinese (`3 bytes/Hanzi`), the single `n=3` table (`1.02 GB`) recovers **`76.2%`** of all 6-table gain (`4.212 → 2.155`); in Python code, `n <= 4` recovers **`89.8%`** (`3.233 → 0.915`); across EN/ZH/Code, `n <= 6` recovers **`97.7%–99.4%`**, leaving $n \in \{7, 8\}$ (`33%` of table RAM/bandwidth) worth `< 0.069` BPB.
   - **Gating governs sparse skipping & scripts expose delimiter failure:** Unlike gated `Qwen4`, BLT sums byte hashes un-gated at Layer 0, so zero-shot 25% byte skipping raises BPB to `2.56–2.92` (though forward-fill rescues `-0.49` to `-0.68` BPB over zeroing). On Chinese (no ASCII spaces), `SpaceByte` collapses to `4.25` BPB / `51.0%` XWinograd-ZH, whereas dynamic `BLT Patch EMA+INT4` holds `2.59` BPB / **`59.0%`** XWinograd-ZH (`98.3%` of full `60.0%`).

3. **3-Model Baseline Audit & Efficiency Profile** (`OLMo-2-0425-1B`, `byt5-small`, `Qwen3-0.6B`; full report: [results/baseline_diagnostics_report.md](results/baseline_diagnostics_report.md)).

## Repository Layout

Every folder contains a plain `README.md`. Plans, decisions, and live walkthroughs live in `scripts/<topic>/` (`repo-ledger`; see root [TODO.md](TODO.md)).

| Folder | Purpose |
| :--- | :--- |
| [results/](results/README.md) | Verified raw JSON outputs, 11 diagnostic PNG/SVG figures, and plain-English findings reports. |
| [src/evaluation/](src/evaluation/README.md) | Multi-model Engram adapters, causal H-Net routing/dechunking/quantization, frozen-backbone adapter distillation, representation audits, and plotting modules. |
| [scripts/evaluation/](scripts/evaluation/README.md) | Thin bash launchers mirroring `src/evaluation/` (one command per script, configured via environment variables) plus topic `TODO.md` and `WALKTHROUGH.md`. |
| [src/memory/](src/memory/README.md) | Verbatim `goombalab/hnet` dynamic chunking loader (`official_hnet.py`) and thin boundary-gating bridge (`hnet_engram_bridge.py`). |
| [src/data/](src/data/README.md) | Byte-matched FineWeb-Edu UTF-8 stream builder and off-the-shelf diagnostic split exporter (`prepare_streams.py`). |
| [src/setup/](src/setup/README.md) | Pinned upstream baseline repository fetcher (`fetch_baselines.py`). |
| [third_party/](third_party/README.md) | Pinned manifest (`baselines.json`) of 19 verified upstream repositories cloned verbatim (never rewritten). |
| [notebooks/](notebooks/README.md) | Eight stage-by-stage single-GPU Colab notebooks (`01` through `08`). |
| [docs/](docs/README.md) | Literature grounding report, operational data/baselines specification, and verified `references.bib`. |
| [tests/](tests/README.md) | Unit tests for the upstream bridge and all four Engram model adapters + frozen-backbone distillation. |

## Quickstart & Multi-Model Cluster Launchers (`uv`)

All experiments use **`uv`** with isolated per-model virtual environments under `.venvs/<env>` (`base`, `qwen4`, `deepseek`, `blt`). Each launcher in `scripts/evaluation/` automatically selects its own `.venvs/$UV_ENV/bin/python` via [scripts/environment.sh](scripts/environment.sh) (and falls back cleanly to system Python on Colab after `uv pip install --system`).

```bash
# 1. Provision isolated per-model uv environments (one or all; pass TORCH_INDEX=https://download.pytorch.org/whl/cu128 if needed)
UV_ENV=base bash scripts/setup/setup_uv_env.sh
UV_ENV=qwen4 bash scripts/setup/setup_uv_env.sh
UV_ENV=deepseek bash scripts/setup/setup_uv_env.sh
UV_ENV=blt bash scripts/setup/setup_uv_env.sh
# Or create all four in one command:
# UV_ENV=all bash scripts/setup/setup_uv_env.sh

# 2. Clone pinned upstream baseline repos verbatim
BASELINE_GROUPS=core bash scripts/setup/fetch_baselines.sh

# 3. Verify unit tests
.venvs/qwen4/bin/pytest -v

# 4. Prepare byte-matched FineWeb-Edu stream and off-the-shelf diagnostic splits
STREAM_BYTES=5000000 MAX_EVAL_ROWS=500 bash scripts/data/prepare_streams.sh

# 5. Run official Engram model audits (each launcher auto-activates its own .venvs/<model>)
# 5a. Unsupervised official H-Net dynamic chunking on frozen Qwen4-35B-A3B-FP8 (.venvs/qwen4, L_LM + 0.03 * L_ratio, 0 backbone weights modified)
GPU_LAYERS=40 CPU_LAYERS=0 OBJECTIVE=lm TRAIN_SCOPE=router+engram bash scripts/evaluation/train_hnet_engram.sh
bash scripts/evaluation/plot_engram_adapter_and_clustering.sh

# 5b. Official Qwen4-35B-A3B-FP8 (.venvs/qwen4): 5-domain gate check + quantization/dechunking suite + 6-task downstream
GPU_LAYERS=40 CPU_LAYERS=0 BATCH_SIZE=16 HNET_CKPT_N4=.cache/runs/qwen4_hnet/hnet_router_n4.pt HNET_CKPT_N2=.cache/runs/qwen4_hnet/hnet_router_n2.pt bash scripts/evaluation/audit_qwen4_reviewer_suite.sh
bash scripts/evaluation/plot_qwen4_reviewer_suite.sh

# 5c. Official Meta BLT-1B / BLT-7B (.venvs/blt): 6-order byte hash Engram audit & end-to-end unsupervised official H-Net training
MODEL_ID=facebook/blt-1b BATCH_SIZE=4 bash scripts/evaluation/audit_blt_engram.sh
bash scripts/evaluation/plot_blt_engram.sh
MODEL_ID=facebook/blt-1b STEPS=240 BATCH_SIZE=4 bash scripts/evaluation/train_hnet_blt.sh
bash scripts/evaluation/plot_blt_official_hnet.sh

# 5d. Multi-GPU Cluster: Qwen3.8-Flash-Next-FP8 (.venvs/qwen4, 48L, 51.2B CPU-pinned Engram LUT)
bash scripts/evaluation/audit_qwen38_flash_next.sh

# 5e. Multi-GPU Cluster: DeepSeek-V4.1-Flash (.venvs/deepseek, 40L, Layers 1 & 14 dual 196.6B Engram)
bash scripts/evaluation/audit_deepseek_v41_engram.sh
```
