# Engram-Representation

Representation analysis and H-Net-guided $n$-gram lookup table optimization across **both token-level and byte-level** language models, targeting **both table RAM and lookup bandwidth** on existing open-weight models.

## Core Design Principle
Official baseline implementations and configs are **never rewritten** — all 19 verified upstream repositories (H-Net, BLT, Bolmo, ConceptMoE, DeepSeek Engram, Chorus, FactorEngram, Low-Bit N-Gram, X-GRAM, Lngram, MoME, SCONE, STEM, and all evaluation suites) are cloned verbatim at pinned commits into `third_party/` via `scripts/setup/fetch_baselines.sh`. Our own `src/` holds only the byte-matched data pipeline, the thin H-Net-to-Engram bridge, and the unified RAM/bandwidth profiler.

## Repository Layout

| Folder | Purpose |
| :--- | :--- |
| [docs/](docs/README.md) | Literature grounding report, operational data/baselines specification, and 95-entry verified `references.bib`. |
| [third_party/](third_party/README.md) | Pinned manifest (`baselines.json`) of 19 verified upstream baseline and evaluation repositories. |
| [src/setup/](src/setup/README.md) | Pinned upstream baseline repository fetcher (`fetch_baselines.py`). |
| [src/data/](src/data/README.md) | Byte-matched UTF-8 stream builder and off-the-shelf diagnostic dataset exporter (`prepare_streams.py`). |
| [src/memory/](src/memory/README.md) | Thin H-Net / ConceptMoE boundary-gating bridge over verbatim upstream Engram (`hnet_engram_bridge.py`). |
| [src/evaluation/](src/evaluation/README.md) | Standardized RAM and lookup-bandwidth profiler (`profile_efficiency.py`). |
| [scripts/](scripts/README.md) | Thin bash launchers mirroring `src/` (`scripts/setup/`, `scripts/data/`, `scripts/evaluation/`). |
| [notebooks/](notebooks/README.md) | Five focused single-GPU Colab notebooks (`01_setup_and_data` through `05_representation_metrics_and_plots`) with `%%writefile` cells syncing straight into `src/`. |
| [tests/](tests/README.md) | Unit tests verifying upstream bridge imports, rate-matched controls, and efficiency math. |

## Quickstart (Single Colab A100 or Local GPU)

```bash
# 1. Install package and dependencies with uv
uv pip install --system -e ".[dev,eval]"

# 2. Clone pinned upstream baseline repos & configs verbatim (groups: core, compression, eval, or all)
BASELINE_GROUPS=core bash scripts/setup/fetch_baselines.sh

# 3. Run unit tests
pytest -q

# 4. Prepare byte-matched FineWeb-Edu stream and off-the-shelf diagnostic splits
STREAM_BYTES=5000000 MAX_EVAL_ROWS=500 bash scripts/data/prepare_streams.sh

# 5. Profile token-level and byte-level RAM + lookup bandwidth on GPU
DEVICE=cuda bash scripts/evaluation/profile_efficiency.sh
```

For interactive Colab A100 iteration, run the stage notebooks in [notebooks/](notebooks/README.md) (`01_setup_and_data.ipynb` → `04_efficiency_profiling.ipynb`) via `colab exec -s engram-a100 -f notebooks/01_setup_and_data.ipynb`.
