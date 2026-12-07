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

## audit-qwen4-official-engram: Audit real 20.5B Layer-2 Engram table in official Qwen/Qwen4-35B-A3B-FP8 on GPU
- status: done (2026-12-07)
- asked: "I need official models, not ones adapted from random users... ok refrehsed. start with qwen4... Make sure u proceed autonomoyl while I'm afk so tomorrow morning we will have already insightful info to creatae the paper" (2026-12-06)
- why: How does the real 20.5B Layer-2 hashed n-gram table inside official `Qwen/Qwen4-35B-A3B-FP8` gate rare vs. frequent tokens, how strongly do unsupervised H-Net cosine boundaries predict its trained gates, and what happens to FineWeb-Edu BPB, PopQA rare-entity NLL, and layer-by-layer representations under Engram ON vs. OFF vs. 25% sparse boundary gating and rate-matched controls?
- done when: `src/evaluation/audit_qwen4_engram.py` and `src/evaluation/plot_qwen4_engram.py` run cleanly on official `Qwen/Qwen4-35B-A3B-FP8` on one Colab GPU, producing `qwen4_engram_audit.json` and 4 verified diagnostic PNG plots comparing `on`, `off`, `gate_oracle_top25`, `hnet_top50`, `hnet_top25`, `fixed_stride_25`, and `circular_shift_25`; success is real measured BPB/PopQA/gate-correlation/depth metrics across all conditions with non-trivial gate/ablation signal, null is zero separation between `hnet_top25` and rate-matched `fixed_stride_25`/`circular_shift_25` controls or zero `on`-vs-`off` effect
- decisions: reuse-upstream-baselines, off-the-shelf-evals-only, token-and-byte-scope, upgrade-existing-models, colab-split-a100-notebooks
- code: src/evaluation/audit_qwen4_engram.py, src/evaluation/plot_qwen4_engram.py, scripts/evaluation/audit_qwen4_engram.sh, scripts/evaluation/plot_qwen4_engram.sh, notebooks/06_qwen4_engram_audit.ipynb
- [x] Run one live input smoke trace through official `Qwen/Qwen4-35B-A3B-FP8` on GPU (CPU-pinned 20.5B FP8 Engram LUT + all 40 layers in native FP8 on Colab G4 RTX PRO 6000 Blackwell, 37.87 GB VRAM) and verify gate values and latency per batch; result: loaded in 57.2s (37.87/101.97 GB VRAM), smoke OK in 4.03s (layers=42, BPB=0.8714, gate_mean=0.0349, r=0.202), full run finished in 180.7s; evidence: .cache/runs/qwen4_engram/qwen4_engram_audit.json
- [x] Collect live Layer-2 Engram gate anatomy on FineWeb-Edu (15,018 tokens), PopQA (240 rows stratified by `s_pop`), and Noisy HellaSwag (clean vs. 5 corruptions), including correlation with unsupervised H-Net cosine boundary score; result: gate_mean=0.0257 (HC streams [0.0005, 0.0613, 0.0137, 0.0272]), norm_ratio=0.2232, Pearson r=+0.2970 / Spearman rho=+0.3391 (monotonic deciles 0.0156->0.0301; flips to r=-0.3057 under antspeak); evidence: .cache/runs/qwen4_engram/qwen4_engram_audit.json
- [x] Run all 7 causal Engram conditions (`on`, `gate_oracle_top25`, `hnet_top50`, `hnet_top25`, `fixed_stride_25`, `circular_shift_25`, `off`) measuring FineWeb-Edu BPB, PopQA rare-vs-popular NLL & lookup rates, 40-layer BOS-excluded depth geometry, residual drift, PAWS/WiC linear probes, and Noisy HellaSwag stability; result: FineWeb BPB on=0.7123 vs off=1.4164 (+0.7041), hnet_top50=0.9300 (69.1% retained), gate_oracle_top25=1.0687 (49.4%), hnet_top25=1.1808 beats fixed_stride_25=1.2122 & circular_shift_25=1.2137; Noisy HS L20 stability drops 0.614 (on) -> 0.372 (gate_oracle_top25) -> 0.323 (hnet_top25) -> 0.343 (off); evidence: .cache/runs/qwen4_engram/qwen4_engram_audit.json
- [x] Render and visually inspect all 4 Qwen4 Engram diagnostic PNG figures and record measured numbers and walkthrough in the ledger; result: all 4 PNGs rendered, downloaded, visually inspected, and logged in WALKTHROUGH.md; evidence: .cache/runs/figures/qwen4_engram_gate_anatomy.png

### Results

#### Qwen4-35B-A3B-FP8 Causal Engram Audit (RTX PRO 6000 Blackwell, `LM_DOCS=96`, `POPQA_ROWS=240`, `DIAG_ROWS=160`)
| Mode | FineWeb BPB | Delta BPB | Gain Retained | PopQA All (Rare / Pop) | PopQA `q_keep` / `a_keep` | L20 Aniso | L20 Drift | L20 Noisy Cos | PAWS Peak Acc (V-Info) | WiC Peak Acc (V-Info) |
| :--- | ---: | ---: | ---: | :--- | :--- | ---: | ---: | ---: | :--- | :--- |
| `on` (100%) | 0.7123 | +0.0000 | 100.0% | 1.7685 (1.7333 / 1.8037) | 1.000 / 1.000 | 0.760 | 0.0000 | 0.614 | 0.669 (+0.052) | 0.637 (+0.049) |
| `hnet_top50` (50%) | 0.9300 | +0.2177 | 69.1% | 1.8511 (1.8321 / 1.8700) | 0.499 / 0.601 | 0.806 | 0.3712 | 0.357 | 0.681 (+0.071) | 0.656 (+0.057) |
| `gate_oracle_top25` (25%) | 1.0687 | +0.3564 | 49.4% | 1.8301 (1.8049 / 1.8553) | 0.281 / 0.008 | 0.846 | 0.4344 | 0.372 | 0.606 (+0.013) | 0.625 (+0.046) |
| `hnet_top25` (25%) | 1.1808 | +0.4685 | 33.5% | 1.9407 (1.8612 / 2.0202) | 0.281 / 0.008 | 0.858 | 0.4933 | 0.323 | 0.581 (+0.000) | 0.613 (+0.051) |
| `fixed_stride_25` (25%) | 1.2122 | +0.4999 | 29.0% | 1.8496 (1.8024 / 1.8967) | 0.280 / 0.251 | 0.856 | 0.5058 | — | — | — |
| `circular_shift_25` (25%) | 1.2137 | +0.5014 | 28.8% | 1.7188 (1.7056 / 1.7321) | 0.259 / 0.237 | 0.856 | 0.4934 | — | — | — |
| `off` (0%) | 1.4164 | +0.7041 | 0.0% | 1.9995 (1.9095 / 2.0896) | 0.000 / 0.000 | 0.900 | 0.5506 | 0.343 | 0.575 (+0.009) | 0.656 (+0.035) |

Gate anatomy on 15,018 FineWeb-Edu tokens: `gate_mean = 0.0257` (`std = 0.0131`, median `0.0225`, 90th pct `0.0435`), Hyper-Connection stream means `[0.0005, 0.0613, 0.0137, 0.0272]`, PLE-to-hidden norm ratio `0.2232`, correlation with unsupervised H-Net cosine boundary `p_t`: Pearson `r = +0.2970`, Spearman `rho = +0.3391` (decile means rise monotonically from `0.0156` to `0.0301`; flips to `r = -0.3057` under `antspeak`).

## ground-qwen4-reviewer-ablations: Run 5-domain gate check, strictly causal trained H-Net router, EMA/ffill dechunking, INT4/GateRQ stacking, and 6-benchmark downstream transfer on official Qwen4-35B-A3B-FP8
- status: active
- asked: "yeah do the other tests to better ground the paper. REmember that this is the goal. So imagine what a reviewer would ssay. And also compare with all the past related work too understand the level of experimetnal breath we need" (2026-12-07)
- why: Do Qwen4's Layer-2 gate sparsity, stream specialization, and H-Net boundary alignment generalize beyond English FineWeb-Edu (to Chinese, Code, Math, and PopQA entity-only spans), does a strictly causal trained H-Net RoutingModule + EMA/forward-fill dechunking close the gap to oracle selection and rescue Noisy HellaSwag stability, does boundary skipping stack multiplicatively with INT4/GateRQ quantization, and do all findings hold on real downstream accuracy (HellaSwag, Noisy HellaSwag, ARC-Challenge, NevIR, XWinograd-zh, PopQA)?
- done when: `src/evaluation/qwen4_router_ops.py`, `src/evaluation/audit_qwen4_reviewer_suite.py`, and `src/evaluation/plot_qwen4_reviewer_suite.py` execute cleanly on official `Qwen/Qwen4-35B-A3B-FP8` on one Colab GPU, producing `qwen4_reviewer_suite.json` and 4 visually verified figures; success is out-of-sample trained H-Net router beating zero-shot & rate-matched causal controls across domains/downstream tasks and stacking cleanly with INT4 on the RAM/bandwidth Pareto frontier, null is no gain over fixed-stride/random causal controls or zero cross-domain generalization
- decisions: reuse-upstream-baselines, off-the-shelf-evals-only, token-and-byte-scope, upgrade-existing-models, colab-split-a100-notebooks
- code: src/evaluation/qwen4_router_ops.py, src/evaluation/audit_qwen4_reviewer_suite.py, src/evaluation/plot_qwen4_reviewer_suite.py, scripts/evaluation/audit_qwen4_reviewer_suite.sh, scripts/evaluation/plot_qwen4_reviewer_suite.sh
- [ ] Run 5-domain Layer-2 gate and 4-stream anatomy (`FineWeb-Edu`, `Chinese FineWeb-2`, `Python MBPP+HumanEval`, `GSM8K Math`, and `PopQA` exact subject-entity vs. boilerplate across 4 `s_pop` quartiles) measuring stream specialization and H-Net boundary correlation
- [ ] Train a lightweight strictly causal H-Net `RoutingModule` (131K params, `rank=32`) on disjoint calibration FineWeb-Edu docs and compare strictly causal `zero`, `ffill`, and `ema` dechunking vs. `on`, `off`, `gate_oracle_causal_25`, `fixed_stride_25`, and `random_causal_25` on held-out BPB and 40-layer Noisy HellaSwag stability
- [ ] Benchmark table compression baselines (`int4_all`, `int2_all`, `gaterq_mixed_25`) and multiplicative stacking (`hnet_learned_50_int4`, `hnet_learned_25_int4`) with measured CPU-to-GPU wall-clock lookup latency and KB/UTF-8 byte Pareto curves
- [ ] Evaluate real downstream task accuracy (`acc_norm` / pairwise acc) across 6 off-the-shelf benchmarks (`HellaSwag`, `Noisy HellaSwag drop & antspeak`, `ARC-Challenge`, `NevIR`, `XWinograd-zh`, and `PopQA`) and render/inspect all 4 publication figures

## cluster-engram-and-adapter: Build frozen-backbone Engram+H-Net adaptation, concept-clustering analysis, and cluster-ready multi-model Engram scripts (Qwen3.8-Flash-Next, DeepSeek-V4.1-Flash, BLT-1B/7B)
- status: active
- asked: "as for point 3, i woundl't retrain the llm. Jsut focusing on the enggram and hnet training. Also check if there are other engram based llms. OK for the fainlizaing of the qwen runs. btw i'm targeting mofr a strong icml paper. Even if I want to target ACL focusing on the related work about ngram so to ground more the NLP field, embedding meaningfulness, the hnet ability to csuterize concepts etc... Let's focus on enegram models. So let's leave gemma apart from now. I also requested access to blt. As for the two big models, cerate the code that supports them. I will then run it on other clusters. Let's do all tests for the models we can support now." (2026-12-07)
- why: Can frozen-backbone distillation of only the lightweight H-Net router and Engram/PLE projections close the remaining ~8% quality and Noisy HellaSwag stability gap at 4x fewer lookups + INT4 without modifying a single LLM weight, do H-Net chunks cluster semantically coherent linguistic units (entities, words, phrases), and do all four official Engram models (`Qwen4-35B-A3B`, `Qwen3.8-Flash-Next`, `DeepSeek-V4.1-Flash`, `BLT-1B/7B`) share one tested evaluation and adaptation codebase?
- done when: `engram_adapters.py`, `train_engram_hnet_adapter.py`, `audit_deepseek_v41_engram.py`, `audit_blt_engram.py`, and cluster launchers pass local synthetic unit tests (`pytest -v`) and `ledger check`/`conduct` with 0 errors, and frozen-backbone PLE+H-Net adaptation + concept-clustering metrics run live on `Qwen/Qwen4-35B-A3B-FP8` (and `facebook/blt-1b` once Meta approves); success is adapted 25%-lookup INT4+EMA recovering >=96% of full FP8 FineWeb BPB and lifting Noisy HellaSwag stability with zero backbone weights updated, plus tighter within-chunk vs. across-chunk semantic similarity, null is no gain from PLE+H-Net adaptation over unadapted EMA or zero within-chunk coherence
- decisions: reuse-upstream-baselines, off-the-shelf-evals-only, token-and-byte-scope, upgrade-existing-models, freeze-backbone-adapt-engram-hnet
- code: src/evaluation/engram_adapters.py, src/evaluation/train_engram_hnet_adapter.py, src/evaluation/audit_deepseek_v41_engram.py, src/evaluation/audit_blt_engram.py, src/evaluation/plot_engram_adapter_and_clustering.py, scripts/evaluation/train_engram_hnet_adapter.sh, scripts/evaluation/audit_qwen38_flash_next.sh, scripts/evaluation/audit_deepseek_v41_engram.sh, scripts/evaluation/audit_blt_engram.sh, scripts/evaluation/plot_engram_adapter_and_clustering.sh, tests/test_engram_cluster_adapters.py
- [x] Write unified multi-model Engram adapter and concept-clustering diagnostics (`src/evaluation/engram_adapters.py`) supporting `Qwen4-35B-A3B`, `Qwen3.8-Flash-Next` (`device_map=auto` + CPU LUT), `DeepSeek-V4.1-Flash` (dual layers `[1, 14]`), and `BLT-1B/7B` (6-order byte hash tables); result: implemented & wired into reviewer suite with `conduct: clean`; evidence: src/evaluation/engram_adapters.py
- [x] Write frozen-backbone Layer-2 Engram+H-Net feature-distillation trainer (`src/evaluation/train_engram_hnet_adapter.py`) adapting only the ~2.2M plug-in H-Net router + PLE key/value/ShortConv/EMA adapter under 25% & 50% lookup + INT4 with 0 backbone parameters modified (plus parameter-matched 0%-lookup control); result: implemented & verified via synthetic distillation test (`0` base params trained, loss strictly decreases); evidence: src/evaluation/train_engram_hnet_adapter.py
- [x] Write cluster-ready evaluation scripts and thin launchers for `Qwen/Qwen3.8-Flash-Next-FP8`, `deepseek-ai/DeepSeek-V4.1-Flash`, and `facebook/blt-1b/7b`, and verify every adapter + trainer with `tests/test_engram_cluster_adapters.py`; result: `pytest -v`: 5 passed in 9.28s, `ledger check: 0 error(s)`, confirmed `facebook/blt-1b` gated access APPROVED with bundled `entropy_model/consolidated.pth`; evidence: tests/test_engram_cluster_adapters.py
- [x] Run `facebook/blt-1b` 6-order byte hash Engram audit (16 causal modes x 4 domains + PopQA, cumulative byte n-gram order ablation `n<=3..8`, CPU gather microbenchmark, and 5-benchmark downstream `acc_norm`) on NVIDIA T4 and inspect `blt_1b_engram_overview.png`; result: INT4 (1.54 GB = 4x smaller) matches full BF16 downstream (`49.2%` vs `49.2%`, EN BPB `0.8229` vs `0.8209`), INT2 (`0.77 GB` = 8x smaller) beats BF16 on GSM8K (`0.8511` vs `0.8529`), cumulative orders reveal sharp script physics (`n<=3` captures 76.2% of Chinese gain, `n<=4` 89.8% of Code, `n<=6` >=97.7% everywhere), and un-gated Layer-0 injection causes zero-shot 25% skipping to jump (`0.82->2.56–2.91` BPB) while SpaceByte collapses on Chinese (`4.27` BPB / `0.57%` lookup vs `2.58` BPB / `59.0%` XWinograd-ZH for `blt_patch`); evidence: .cache/runs/blt_1b_engram/blt_engram_audit.json
- [ ] Run frozen-backbone PLE+H-Net adaptation and H-Net concept-clustering audit live on `Qwen/Qwen4-35B-A3B-FP8` alongside the 22-mode reviewer suite once `G4`/`A100`/`L4` GPU capacity is available (or on external cluster)

### Results

#### Official Meta `facebook/blt-1b` 6-Order Byte Hash Engram Audit (NVIDIA T4, `2109.6s`, 3.07B Table Params / 6.14 GB BF16)
| Mode | Table RAM | Lookup Rate (EN) | FineWeb EN BPB | Chinese ZH BPB | Python Code BPB | GSM8K Math BPB | PopQA All BPB | 5-Task Mean Acc |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `on` (Full BF16) | 6.14 GB | 1.000 | 0.8209 | 1.5132 | 0.6519 | 0.8529 | 1.5000 | **49.2%** |
| `int4_all` (4x RAM) | 1.54 GB | 1.000 | 0.8229 | 1.5178 | 0.6529 | 0.8536 | 1.5395 | **49.2%** |
| `int2_all` (8x RAM) | 0.77 GB | 1.000 | 0.8353 | 1.5361 | 0.6553 | **0.8511** | 1.5432 | — |
| `blt_patch_zero` | 6.14 GB | 0.258 | 3.3984 | 2.8125 | 2.9015 | 2.8924 | 3.9866 | 32.6% |
| `blt_patch_ema_int4` | 1.54 GB | 0.258 | 2.9218 | **2.5941** | 2.3359 | 2.5421 | **3.2995** | 33.6% (`ZH 59.0%`) |
| `spacebyte_ema_int4` | 1.54 GB | 0.191 | 2.8619 | 4.2526 | 2.1420 | 2.2125 | 3.6531 | 31.0% (`ZH 51.0%`) |
| `hnet_zero_ffill_25` | 6.14 GB | 0.263 | 2.7690 | 2.9208 | **1.8344** | 2.1916 | 3.4105 | — |
| `hnet_zero_ema_25_int4` | 1.54 GB | 0.263 | 2.9639 | 4.0139 | 2.0856 | 2.3519 | 3.6212 | 33.4% (`Ant 34.0%`) |
| `fixed_stride_ffill_25` | 6.14 GB | 0.250 | **2.5608** | 3.5296 | 2.0159 | **2.1532** | 3.5126 | 35.6% |
| `off` (0% tables) | 0.00 GB | 0.000 | 3.7747 | 4.2118 | 3.2331 | 3.1998 | 4.5890 | 32.4% |

Cumulative byte n-gram order ablation (`1.02 GB` BF16/table): `none` (`EN=3.800, ZH=4.212, CODE=3.233`), `n<=3` (`2.618, 2.155 [76.2%], 2.028`), `n<=4` (`1.550, 1.712, 0.915 [89.8%]`), `n<=5` (`1.041, 1.571, 0.733`), `n<=6` (`0.884 [97.7%], 1.530 [99.4%], 0.686 [98.7%]`), `n<=7` (`0.831, 1.515, 0.667`), `n<=8` (`0.815, 1.513, 0.652`). Live CPU->GPU 6-table gather latency (`2048` bytes): `100%=21.06 ms` (`12.0 KB/B`), `50%=10.58 ms` (`1.99x`), `25%=5.89 ms` (`3.58x`), `12.5%=3.05 ms` (`6.90x`).
