# evaluation: to do

## run-upstream-baselines-and-profiler: Run pinned upstream baselines, efficiency profiler, and representation diagnostics on GPU
- status: done (2026-12-06)
- asked: "let's furst try to define the data and then run all the most related baselines... Let's start to test the code of baselines, model load etc. And above all defining the emtrics and plots to starting analyzing the features and issues" (2026-12-06)
- why: Do our pinned upstream baselines, model loaders, and H-Net-to-Engram bridge pass live tests on one GPU, and what RAM/bandwidth trade-offs and representation features/issues emerge across token-level and byte-level open-weight models?
- done when: `02_baseline_evals.ipynb`, `03_hnet_engram_bridge.ipynb`, `04_efficiency_profiling.ipynb`, and `05_representation_metrics_and_plots.ipynb` execute cleanly on one GPU; success is all pytest checks green plus measured RAM/bandwidth tables, 3-model layer-by-layer representation metrics, and all 5 diagnostic PNG plots, null is any broken upstream import/kernel incompatibility or unverified model loader
- decisions: reuse-upstream-baselines, off-the-shelf-evals-only, token-and-byte-scope, upgrade-existing-models, colab-split-a100-notebooks
- code: src/memory/hnet_engram_bridge.py, src/evaluation/profile_efficiency.py, src/evaluation/analyze_representations.py, src/evaluation/plot_diagnostics.py, scripts/evaluation/profile_efficiency.sh, scripts/evaluation/analyze_representations.sh, scripts/evaluation/plot_diagnostics.sh, tests/test_bridge_and_data.py
- [x] Run `02_baseline_evals.ipynb` on NVIDIA L4 to verify all 12 pinned `core` + `eval` repos, verbatim upstream `ConceptMoE_demo.py`, `hnet` configs, and real HuggingFace loading (`OLMo-2-0425-1B`, `Qwen3-0.6B`, `byt5-small`, plus `Bolmo-1B` compatibility check); result: 12/12 repos cloned, ConceptMoE CUDA ok, OLMo-2 (2.98 GB) & Qwen3 (1.21 GB) & byt5-small loaded cleanly, Bolmo-1B needs `transformers<5`; evidence: notebooks/02_baseline_evals.ipynb
- [x] Run `03_hnet_engram_bridge.ipynb` on NVIDIA L4 (`pytest -v`: 3/3 passed after out-of-place EMA fallback for upstream `ConceptMoE_demo` without `mamba_ssm`, plus live sentence trace across all 5 routing modes); result: 3 passed in 4.00s, circular_shift exact rate match 0.493=0.493; evidence: tests/test_bridge_and_data.py
- [x] Run `04_efficiency_profiling.ipynb` on NVIDIA L4 and record measured RAM (GB), lookup rate, KB/UTF-8 byte, and latency in Results; result: 16x RAM reduction (0.0336->0.0021 GB), 15.2x-42.4x byte I/O reduction, Python EMA loop bottleneck exposed (288.4 ms vs 1.78 ms); evidence: .cache/runs/efficiency_profile.json
- [x] Run `05_representation_metrics_and_plots.ipynb` on NVIDIA L4 across `OLMo-2-0425-1B`, `byt5-small`, and `Qwen3-0.6B` and verify all 5 diagnostic PNG plots; result: 3-model layer audit & 5 PNG figures saved and visually verified; evidence: .cache/runs/repr_audit/representation_audit.json
- [x] Add walkthroughs for `src/memory/hnet_engram_bridge.py`, `src/evaluation/profile_efficiency.py`, and `src/evaluation/analyze_representations.py` from live L4 outputs; result: end-to-end L4 trace recorded; evidence: scripts/evaluation/WALKTHROUGH.md

### Results

#### Efficiency Profile (NVIDIA L4, `BATCH_SIZE=8`)
| Variant | Granularity | Routing | Table RAM (GB) | Bits | Lookup Rate | KB / UTF-8 Byte | Realized Step (ms) | UTF-8 KB/s |
| :--- | :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `token_engram_all_bf16` | token | `all` | 0.0336 | 16 | 1.000 | 0.0547 | 0.81 | 11,289.8 |
| `token_engram_fixed_stride_int4` | token | `fixed_stride` | 0.0021 | 4 | 0.250 | 0.0017 | 7.86 | 1,162.8 |
| `token_hnet_gated_int4` | token | `hnet_boundary` | 0.0021 | 4 | 0.506 | 0.0035 | 64.25 | 142.3 |
| `byte_all_bf16` | byte | `all` | 0.0336 | 16 | 1.000 | 0.2500 | 1.78 | 5,144.3 |
| `byte_spacebyte_int4` | byte | `spacebyte` | 0.0021 | 4 | 0.189 | 0.0059 | 32.42 | 282.0 |
| `byte_hnet_gated_int4` | byte | `hnet_boundary` | 0.0021 | 4 | 0.526 | 0.0165 | 288.41 | 31.7 |

#### Representation Audit Summary (NVIDIA L4, `MAX_ROWS=150`)
| Model | Layers | TwoNN ID (Real / Shuf Max) | Min Eff. Rank | Max Anisotropy | Peak PAWS Acc / V-Info | Peak WiC Acc / V-Info | Peak Noisy Mean / Antspeak Cos |
| :--- | ---: | :--- | ---: | ---: | :--- | :--- | :--- |
| `allenai/OLMo-2-0425-1B` | 16 | 8.31 / 31.15 | 113.74 (L16) | 0.8682 (L4) | 0.600 / +0.0361 bits (L14) | 0.593 (L7) / +0.0298 bits (L14) | 0.452 / 0.094 |
| `google/byt5-small` | 12 | 28.44 / 37.35 | 26.48 (L0) | 0.9840 (L0) | 0.573 (L1) / +0.0389 bits (L11) | 0.560 (L10) / +0.0718 bits (L8) | 0.885 / 0.861 |
| `Qwen/Qwen3-0.6B` | 28 | 22.39 / 25.97 | 3.11 (L3) | 0.9999 (L3) | 0.540 (L3) / +0.0001 bits (L1) | 0.613 (L2) / +0.0324 bits (L2) | 0.826 / 0.825 |

Cross-model alignment (`allenai/OLMo-2-0425-1B` vs `google/byt5-small`): Linear CKA mean `0.366` (max `0.610`), Orthogonal Procrustes mean `0.564` (max `0.807`), Local Mutual k-NN (`k=10`) mean `0.226` (max `0.323`).
