# Colab Notebooks (`notebooks/`)

Separate single-GPU notebooks so each stage is easy to monitor and human-check independently. Notebooks `01`–`06` carry `%%writefile` cells syncing core modules; notebooks `07`–`08` invoke the tested bash launchers directly.

| Notebook | Stage |
| :--- | :--- |
| `01_setup_and_data.ipynb` | Check GPU, clone repo & pinned upstream baselines, run `src/data/prepare_streams.py`, inspect byte totals & sample rows. |
| `02_baseline_evals.ipynb` | Pull `core,eval` upstream repos, verify verbatim upstream demos/configs (`ConceptMoE`, `hnet`, `blt`, `Engram`) and open-weight model loading. |
| `03_hnet_engram_bridge.ipynb` | Verify `src/memory/hnet_engram_bridge.py` + `tests/test_bridge_and_data.py` via `pytest -v`, inspect live boundary placements & gates on real text. |
| `04_efficiency_profiling.ipynb` | Run token-vs-byte RAM & lookup-bandwidth sweep (`src/evaluation/profile_efficiency.py`) and inspect comparison table. |
| `05_representation_metrics_and_plots.ipynb` | Audit `OLMo-2-0425-1B`, `byt5-small`, and `Qwen3-0.6B` layer-by-layer and render all 5 baseline diagnostic plots inline. |
| `06_qwen4_engram_audit.ipynb` | Load official `Qwen/Qwen4-35B-A3B-FP8` (CPU-pinned 20.5B Layer-2 LUT + GPU decoder blocks), run 7-mode causal ablations, and render all 4 Qwen4 figures. |
| `07_qwen4_reviewer_and_adapter.ipynb` | Run the 5-domain, 22-mode strictly causal `Qwen4` / `Qwen3.8` suite (H-Net concept clustering, EMA/ffill, INT4/GateRQ, 6-task downstream) and frozen-backbone Layer-2 Engram + H-Net adapter distillation (`0` backbone weights updated). |
| `08_blt_1b_engram_audit.ipynb` | Run the 16-mode byte-level audit, cumulative byte n-gram order ablation ($n \le 3 \dots 8$), CPU gather benchmark, and 5-task downstream evaluation on official Meta `facebook/blt-1b`. |
