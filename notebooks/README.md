# Colab Notebooks (`notebooks/`)

Separate single-A100 notebooks so each stage is easy to monitor and human-check independently. Editable modules live in `%%writefile` cells that write directly back to the cloned repo files.

| Notebook | Stage |
| :--- | :--- |
| `01_setup_and_data.ipynb` | Check A100, clone repo & pinned upstream baselines, write/run `src/data/prepare_streams.py`, human-check byte totals & sample rows. |
| `02_baseline_evals.ipynb` | Pull `core,eval` upstream repos, verify verbatim upstream demos/configs (`ConceptMoE`, `hnet`, `blt`, `Engram`), run off-the-shelf `lm-eval` baselines. |
| `03_hnet_engram_bridge.ipynb` | Write/debug `src/memory/hnet_engram_bridge.py` + `tests/test_bridge_and_data.py`, run `pytest -v`, inspect live boundary placements & gates on real text. |
| `04_efficiency_profiling.ipynb` | Write/debug `src/evaluation/profile_efficiency.py`, run A100 token-vs-byte RAM & lookup-bandwidth sweep, inspect formatted comparison table. |
