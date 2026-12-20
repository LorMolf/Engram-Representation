# scripts: decisions

## reuse-upstream-baselines: Clone official baseline repos verbatim instead of rewriting them
- status: active
- decided by: user ("for all the baselines and already present code, do not rewrite to avoid introudcing bugs. Copy the respective github code and configs to be sure", 2026-12-06)
- applies to: every upstream model, compression baseline, and representation evaluation suite in the study
- not to: our novel H-Net-to-Engram bridge, byte-matched data exporter, and unified RAM/bandwidth profiler
- chosen: pin exact GitHub URLs and commit SHAs in `third_party/baselines.json`, clone via `scripts/setup/fetch_baselines.sh`, and import verbatim upstream modules via `PYTHONPATH`
- rejected: re-implementing Engram, H-Net, BLT, ConceptMoE, Chorus, or probing suites from scratch, because manual rewrites risk silent mismatches with reference methods
- evidence: `third_party/baselines.json` (19 live-verified GitHub commit SHAs); user instruction above
- keywords: baseline, upstream, third_party, engram, hnet, blt, conceptmoe, chorus, rewrite

## off-the-shelf-evals-only: Use established peer-reviewed evaluation templates instead of custom composite indices
- status: active
- decided by: user ("everything seems to much custom. We could never do a paper with it. We need to find better grounding.", 2026-12-06)
- applies to: all representation-strength and downstream benchmark evaluations
- not to: analytical and wall-clock systems efficiency metrics (RAM GB, lookup rate, KB per UTF-8 byte)
- chosen: three established literature templates (layer-by-layer probing on WiC/PAWS/NevIR/MAGPIE/MTEB with Layer-0 controls; GRIDE ID + Procrustes + mutual-kNN depth audit; Tokens2Words/Footprints/TokSuite/Noisy HellaSwag/CUTE)
- rejected: custom composite DSRI index with bespoke synthetic quadruplets, because reviewers push back on invented multi-part scores
- evidence: `docs/literature_grounding_report.md`; `docs/data_and_baselines_spec.md`
- keywords: metric, dsri, benchmark, probe, evaluation, wic, paws, nevir, toksuite, cute

## token-and-byte-scope: Evaluate and optimize both token-level and byte-level tables for both RAM and lookup bandwidth
- status: active
- decided by: user ("1 we could try both token and byte leve. 2 Same for RAM/bandwidth.", 2026-12-06)
- applies to: all table-optimization experiments, baselines, and efficiency profiling
- not to: single-granularity upstream demos run strictly as reference controls
- chosen: paired token-level (`OLMo-2-1B`, `OLMoE-1B-7B`, `Qwen3`, `Qwen4-35B-A3B`) and byte-level (`Bolmo-1B`, `H-Net`, `BLT-1B/7B`) tracks measured in both table RAM (GB) and lookup bandwidth (KB per UTF-8 byte)
- rejected: optimizing RAM alone (already crowded by 4-bit/2-bit quantization, Chorus, TN-gram, X-GRAM) or testing only one input granularity
- evidence: `docs/data_and_baselines_spec.md`; `docs/literature_grounding_report.md` (GateRQ `arXiv:2610.35985`)
- keywords: token, byte, ram, bandwidth, granularity, blt, bolmo, qwen4, olmo

## upgrade-existing-models: Demonstrate improvements by upgrading and compressing existing open-weight models
- status: active
- decided by: user ("the contribution is more meaningful if we show improvements over existing models using this new/old technique", 2026-12-06)
- applies to: all main empirical claims and baseline comparisons
- not to: synthetic unit tests and microbenchmarks
- chosen: upgrade and compress real Apache-2.0 / public open-weight models (`OLMo-2-1B`/`Bolmo-1B`, `OLMoE-1B-7B`, `Qwen3`, `H-Net`, `BLT-1B`, `Qwen4-35B-A3B`) on byte-matched data
- rejected: relying exclusively on tiny from-scratch toy models, because improvements over established open models carry stronger practical and scientific weight
- evidence: `docs/data_and_baselines_spec.md`
- keywords: retrofit, upgrade, pretrained, open-weight, olmo, bolmo, blt, qwen4, hnet

## colab-split-a100-notebooks: Drive iterative single-A100 execution through separate stage notebooks with writefile cells
- status: active
- decided by: user ("Then everything should be cloned and modified via colab. On one A100... u can even create separate notebooks for the different parts so it's more easy for me to monitor and do a human check.", 2026-12-06)
- applies to: interactive GPU debugging, data inspection, baseline verification, and profiling runs
- not to: thin bash launchers in `scripts/` used for scripted CLI execution
- chosen: four separate single-A100 notebooks (`01_setup_and_data` through `04_efficiency_profiling`) that clone/pull the GitHub repo and keep core editable modules in `%%writefile` cells
- rejected: a single monolithic Colab notebook, because separate stage notebooks simplify human verification and incremental debugging
- evidence: `notebooks/README.md`
- keywords: colab, notebook, a100, writefile, monitor

## freeze-backbone-adapt-engram-hnet: Keep base LLM weights frozen and train only H-Net routing and Engram modules
- status: active
- decided by: user ("as for point 3, i woundl't retrain the llm. Jsut focusing on the enggram and hnet training.", 2026-12-07)
- applies to: all post-training, distillation, compression, and retrofitting experiments on existing open-weight LLMs
- not to: zero-shot causal ablations or read-only representation audits
- chosen: freeze all backbone attention, MoE/FFN, and `lm_head` parameters; train or adapt exclusively the lightweight H-Net `RoutingModule`, EMA/dechunking parameters, and Engram/PLE module (`key_proj`, `value_proj`, `norm_*`, `conv1d`, and compact lookup tables)
- rejected: full LLM continual pretraining or backbone LoRA fine-tuning, to keep improvements cleanly attributable to Engram + H-Net and tractable on a single GPU
- evidence: live 131K-param H-Net router distillation on frozen Qwen4 (`cal_r=0.939`, zero-shot `r=0.88–0.92` across EN/ZH/Code)
- keywords: freeze, backbone, engram, hnet, router, adaptation, ple, training

## uv-per-model-envs: Always use uv with isolated per-model virtual environments
- status: active
- decided by: user ("yeah I always want to use uv, even with different env for each specific experiment/model", 2026-12-07)
- applies to: every experiment, launcher, notebook, and model-specific dependency stack in the repository
- not to: pure stdlib helper scripts that have no third-party dependencies
- chosen: provision isolated per-model `uv` virtualenvs under `.venvs/<env>` (`base`, `qwen4`, `deepseek`, `blt`) via `scripts/setup/setup_uv_env.sh` backed by optional extras in `pyproject.toml`, auto-selected in `scripts/environment.sh` via `UV_ENV` per launcher (`uv pip install --system` in Colab notebooks)
- rejected: bare `pip` or one shared monolithic environment across incompatible model stacks (`transformers` main vs. `xformers`/BLT vs. `transformers<5` Bolmo)
- evidence: `pyproject.toml`; `src/setup/setup_uv_env.py`; `scripts/environment.sh`
- keywords: uv, venv, environment, pip, install, dependencies, cluster, isolation

## official-hnet-unsupervised-training: Use verbatim goombalab/hnet modules trained unsupervised with LM and ratio loss
- status: active
- decided by: user ("let's used the one the most aligns with the original hnet functioning nad idea. So that we can resue the original official code almost completely", 2026-12-07)
- applies to: every H-Net dynamic chunking router, dechunker, and frozen-backbone Engram training experiment
- not to: zero-shot cosine boundary baselines (`W = I`) or non-learned rate-matched controls (`fixed_stride`, `random_causal`, `spacebyte`)
- chosen: import `RoutingModule`, `ChunkLayer`, `DeChunkLayer`, `STE` (`ste_func`), and `load_balancing_loss` verbatim from `third_party/hnet` (`goombalab/hnet`, `arXiv:2507.07955`) via `src/memory/official_hnet.py`; train strictly unsupervised on unlabeled text using `L_LM + 0.03 * load_balancing_loss(bpred, N)` (native `p_t > 0.5`, zero gate labels, zero invented custom adapter layers, frozen LLM backbone, optional training of the model's existing GPU-resident Engram projections, plus `--objective layer_recon` as a low-VRAM single-layer ablation still using zero gate labels)
- rejected: supervised BCE/Pearson distillation of a custom rank-32 router against Qwen4's Layer-2 gate `alpha_t` with manual quantile thresholds `tau_25`/`tau_50`, because it abandons H-Net's unsupervised dynamic chunking objective and requires a model-specific gate label
- rejected: custom 2.2M-parameter Stage-2 `EngramHNetResidualAdapter` with invented low-rank/EMA/MLP/conv submodules and a frozen router, because it adds ungrounded custom machinery instead of reusing official H-Net end-to-end
- evidence: `third_party/hnet/hnet/modules/dc.py`; `third_party/hnet/hnet/utils/train.py`; `src/memory/official_hnet.py`; `src/evaluation/train_hnet_engram.py`
- keywords: hnet, routingmodule, dechunklayer, ste, load_balancing_loss, unsupervised, ratio loss, stage 2, gate distillation
- guard: forbid `train_hnet_router|EngramHNetResidualAdapter` in src/**/*.py

## wsd-primal-dual-hnet: Train verbatim H-Net routers with WSD, 3x/1x LR, and primal-dual rate control
- status: superseded by convergence-triggered-wsd-hnet
- decided by: user (approved `acl_training_and_analysis_plan.md`, 2026-12-14)
- applies to: every unsupervised BRM training run on Meta BLT-1B (`train_hnet_blt.py`) and Qwen4-35B-A3B (`train_hnet_engram.py`)
- not to: zero-shot cosine boundary controls (`W = I`) or non-learned baselines
- chosen: 10%/70%/20% warmup-stable-decay (WSD) schedule with AdamW (`betas=(0.9, 0.95)`), `3x` base LR on fresh router projections vs. `1x` on pretrained Qwen4 Layer-2 PLE projections, exponential primal-dual ascent on `alpha_dual` during the stable plateau (held fixed in warmup and cosine decay), and constrained validation selection choosing the lowest held-out loss checkpoint within `+/- 0.03` of `1/N` under native `p_t > 0.5`
- rejected: fixed scalar `alpha` without dual rate control (which drifted `N=2` to `0.744-0.79` lookup rate) and post-hoc threshold hacking (`tau_25`/`tau_50`) at inference time
- evidence: `results/blt_1b_official_hnet_training.json` (`rEN=0.523` at `N=2`, `0.274` at `N=4`); `results/qwen4_official_hnet_training.json` (`val_loss=0.0449` Pre-Gate vs `0.0531` Post-Gate, `0.0586` stride, `0.0620` router-only); `results/qwen4_reviewer_suite.json` (`rEN=0.501` at `N=2`, `0.239` at `N=4`)
- keywords: wsd, primal-dual, dualratecontroller, learning rate, rate matching, checkpoint selection

## storage-bandwidth-pareto: Factorize storage (4/2-bit rows) from bandwidth (Pre-Gate EMA sparse routing) and score unified 6-task accuracy
- status: active
- decided by: user (approved `acl_training_and_analysis_plan.md`, 2026-12-14)
- applies to: all main Pareto tables, downstream benchmarks, and zero-training INT2 transfer evaluations across BLT-1B and Qwen4-35B-A3B
- not to: single-metric microbenchmarks or non-memory baseline probes
- chosen: evaluate table RAM (GB, orthogonal 4-bit symmetric and 2-bit variance-normalized Gaussian row quantization transferred zero-training under the router) separately from lookup bandwidth (realized lookup rate and measured CPU-to-GPU sparse gather ms) under Pre-Gate EMA, reporting a unified 6-task `acc_norm` mean (HellaSwag Clean, Drop, AntSpeak, ARC-Challenge, XWinograd-ZH, NevIR) alongside 4-domain + PopQA UTF-8 BPB
- rejected: reporting only BPB without unified downstream accuracy, Post-Gate EMA placement (`-4.1 pp` 6-task mean and `+0.357` Code BPB worse on Qwen4), and hard-zero masking (which collapses Layer-20 orthographic healing from `0.558` to `0.344`)
- evidence: `results/blt_1b_official_hnet_training.json` (`brm_n2_multi_int2` `0.77 GB` `40.3%` beats `fixed_stride_n2_int4` `1.54 GB` `39.2%`); `results/qwen4_reviewer_suite.json` (`brm_n2_int4` `59.4%` vs `59.6%` dense; `brm_n4_int4` `58.3%` beats `fixed_stride_n2` `57.2%` and `brm_n4_postgate_int4` `54.2%`; `brm_n4_int2` `5.12 GB` `55.1%` beats `fixed_stride_n4` `10.24 GB` `54.5%`)
- keywords: pareto, int2, int4, pre-gate, post-gate, 6-task, bandwidth, storage, cpu gather

## qwen4-fast-unified-eval: Evaluate all 16 Qwen4 modes on one L4 GPU via 20-21 GPU layers, chunked lm_head, and unified 96-160 splits
- status: active
- decided by: user (approved `implementation_plan.md` and Colab-only scope excluding multi-GPU cluster models, 2026-12-14)
- applies to: single-L4 Colab execution of `audit_qwen4_reviewer_suite.py` and `train_hnet_engram.py`
- not to: BLT-1B full-split evaluations (200-504 items) or mechanistic Layer-2 early-exit analyses (200-300 items)
- chosen: load Qwen4-35B-A3B-FP8 with 20-21 GPU / 19-20 CPU layers (`OMP_NUM_THREADS=12`), reuse SSD-cached Layer-2 targets for WSD training, score multiple-choice continuations via bounded 256-token chunked `lm_head` batches (`BATCH_SIZE=16`, `expandable_segments:True`), and evaluate unified 96-doc / 160-PopQA / 120-MC / 160-XWinograd-ZH / 120-stability / 160-probe splits with incremental per-mode resume
- rejected: running unbatched per-row `lm_head` at 17 GPU / 23 CPU layers across 200-504 item splits (>30h wall time, exceeding Colab's 12h cap) and running multi-GPU cluster models (`BLT-7B`, `Qwen3.8-Flash-Next`, `DeepSeek-V4.1-Flash`) on Colab
- evidence: `results/qwen4_reviewer_suite.json` (`16/16` BPB modes, `11` headline downstream modes, `6/6` geometry/stability/PAWS/WiC probes, `4` CPU gather points completed cleanly inside one L4 session)
- keywords: qwen4, offload, gpu_layers, lm_head, batch_size, colab, splits

## convergence-triggered-wsd-hnet: Use convergence-triggered WSD with deadband dual control and expanded disjoint corpus
- status: active
- supersedes: wsd-primal-dual-hnet
- decided by: user ("We need to make sure we have the best possible network so please relaunch them with very very high max steps so we are sure we are stoppinga t the right moment in the best condition"; approved convergence-triggered WSD + deadband dual + 4x larger disjoint corpus + G4/A100 parallel launch, 2026-12-15)
- applies to: every unsupervised BRM training run on Meta BLT-1B (`train_hnet_blt.py`) and Qwen4-35B-A3B (`train_hnet_engram.py`)
- not to: zero-shot cosine boundary controls (`W = I`) or non-learned baselines
- chosen: fixed warmup (`100` steps Qwen4 / `60` steps BLT-1B), open-ended stable plateau up to high safety ceilings (`10,000` Qwen4 / `5,000` BLT-1B) with AdamW (`betas=(0.9, 0.95)`, `3x/1x` router/PLE LR), damped primal-dual control with `+/- 0.01` deadband (`lr_dual=0.10`, `max_alpha=20.0`), patience-triggered full cosine decay (`patience=6` feasible evals without `> 1e-4` val-loss drop triggers freezing `alpha` and running a complete `400`-step Qwen4 / `200`-step BLT-1B cosine decay tail to completion), best rate-feasible checkpoint restoration within `+/- 0.03` of `1/N`, and 4x larger disjoint unlabeled training corpus (`3,200` EN + `1,000` ZH + MBPP train+val)
- rejected: fixed-horizon 10/70/20% WSD with `1200`/`600` caps and stable-phase stagnant counter, because early stopping aborted right at `freeze_step` before cosine annealing could finish and `alpha` without a deadband oscillated around `1/N`
- evidence: `results/qwen4_official_hnet_training.json` (`brm_n4_int4` stopped at step 1000 with `best_step=300`, `val_rate=0.176`); `results/blt_1b_official_hnet_training.json` (`brm_n2_multi_int4` stopped at step 550, `brm_n2_multi_n6_int4` peaked at final step 600)
- keywords: wsd, convergence-triggered, deadband, primal-dual, cosine decay, early stopping, max_steps, train_docs

## acl-semiotic-semantic-suite: Add zero-retraining ACL semiotic & embedding-cloud audits (MAGPIE, WiC, PopQA clouds, FLORES EN-ZH) on Qwen4 and BLT-1B
- status: active
- decided by: user ("I want to explore other possibility of very appreciated semantic semiotic metrics for a conf like ACL. even those that habe embeeding in the space woith clusters-clouds... okm go on. Do all three. I want to run them for both the two models we have so far", 2026-12-18)
- applies to: semantic, semiotic, and embedding-space cloud evaluation on converged `Qwen4-35B-A3B-FP8` and `facebook/blt-1b` checkpoints
- not to: retraining routers or modifying `paper/` before experimental verification
- chosen: run three zero-retraining ACL benchmarks on saved converged BRM checkpoints across both models: (A) `gsarti/magpie` paired figurative vs. literal MWEs (paired gate/routing delta, within-MWE Silhouette, same-layer compositionality shift); (B) `aps/super_glue` WiC full validation (Ethayarajh self-similarity, intra/inter sense cosine margin, unsupervised cosine AUROC, linear probe + V-info) plus `akariasai/PopQA` 8-category entity clouds (cosine Silhouette, Davies-Bouldin, 1/5-NN purity, Rudman ACL-2022 IsoScore, Hubness skewness, 3D PCA clouds); (C) `tomasmajercik/flores-parquet` EN-ZH parallel clouds (raw & CSLS Recall@1/5, Mutual k-NN, language-island Silhouette, 3D PCA clouds)
- rejected: relying solely on global Avg-Cos anisotropy and 160-pair probes, which risks reading as an efficiency-only contribution at ACL
- evidence: `src/evaluation/semiotic_metrics.py`, `src/data/semiotic_datasets.py`, `src/evaluation/audit_semiotic_semantics.py`
- keywords: acl, semiotic, magpie, idioms, wic, polysemy, isoscore, hubness, silhouette, flores, cross-lingual, clouds
