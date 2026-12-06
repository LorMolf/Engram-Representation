# evaluation: to do

## run-upstream-baselines-and-profiler: Run pinned upstream baselines and token-vs-byte efficiency profiler on A100
- status: active
- asked: "let's furst try to define the data and then run all the most related baselines... for all the baselines and already present code, do not rewrite to avoid introudcing bugs." (2026-12-06)
- why: Do our pinned upstream baselines and H-Net-to-Engram bridge pass live tests on one A100, and what are the measured RAM and KB-per-UTF-8-byte trade-offs across token and byte regimes?
- done when: `02_baseline_evals.ipynb`, `03_hnet_engram_bridge.ipynb`, and `04_efficiency_profiling.ipynb` execute cleanly on one A100; success is all pytest checks green plus measured RAM/bandwidth tables across all 6 token/byte modes, null is any upstream import/kernel incompatibility or lookup-rate mismatch
- decisions: reuse-upstream-baselines, token-and-byte-scope, upgrade-existing-models, colab-split-a100-notebooks
- code: src/memory/hnet_engram_bridge.py, src/evaluation/profile_efficiency.py, scripts/evaluation/profile_efficiency.sh, tests/test_bridge_and_data.py
- [ ] Run `02_baseline_evals.ipynb` on A100 to verify verbatim upstream `ConceptMoE_demo.py`, `hnet` configs, and `Engram`
- [ ] Run `03_hnet_engram_bridge.ipynb` on A100 (`pytest -v` + one live sentence trace across all 5 routing modes)
- [ ] Run `04_efficiency_profiling.ipynb` on A100 and record measured RAM (GB), lookup rate, KB/UTF-8 byte, and latency in Results
- [ ] Add walkthroughs for `src/memory/hnet_engram_bridge.py` and `src/evaluation/profile_efficiency.py` from live A100 trace outputs
