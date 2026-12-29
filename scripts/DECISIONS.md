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
- status: superseded by frozen-acl-benchmark-suite
- decided by: user (approved `acl_training_and_analysis_plan.md`, 2026-12-14)
- applies to: all main Pareto tables, downstream benchmarks, and zero-training INT2 transfer evaluations across BLT-1B and Qwen4-35B-A3B
- not to: single-metric microbenchmarks or non-memory baseline probes
- chosen: evaluate table RAM (GB, orthogonal 4-bit symmetric and 2-bit variance-normalized Gaussian row quantization transferred zero-training under the router) separately from lookup bandwidth (realized lookup rate and measured CPU-to-GPU sparse gather ms) under Pre-Gate EMA, reporting a unified 6-task `acc_norm` mean (HellaSwag Clean, Drop, AntSpeak, ARC-Challenge, XWinograd-ZH, NevIR) alongside 4-domain + PopQA UTF-8 BPB
- rejected: reporting only BPB without unified downstream accuracy, Post-Gate EMA placement (`-4.1 pp` 6-task mean and `+0.357` Code BPB worse on Qwen4), and hard-zero masking (which collapses Layer-20 orthographic healing from `0.558` to `0.344`)
- evidence: `results/blt_1b_official_hnet_training.json` (`brm_n2_multi_int2` `0.77 GB` `40.3%` beats `fixed_stride_n2_int4` `1.54 GB` `39.2%`); `results/qwen4_reviewer_suite.json` (`brm_n2_int4` `59.4%` vs `59.6%` dense; `brm_n4_int4` `58.3%` beats `fixed_stride_n2` `57.2%` and `brm_n4_postgate_int4` `54.2%`; `brm_n4_int2` `5.12 GB` `55.1%` beats `fixed_stride_n4` `10.24 GB` `54.5%`)
- keywords: pareto, int2, int4, pre-gate, post-gate, 6-task, bandwidth, storage, cpu gather

## qwen4-fast-unified-eval: Evaluate all 16 Qwen4 modes on one L4 GPU via 20-21 GPU layers, chunked lm_head, and unified 96-160 splits
- status: superseded by frozen-acl-benchmark-suite
- decided by: user (approved `implementation_plan.md` and Colab-only scope excluding multi-GPU cluster models, 2026-12-14)
- applies to: single-L4 Colab execution of `audit_qwen4_reviewer_suite.py` and `train_hnet_engram.py`
- not to: BLT-1B full-split evaluations (200-504 items) or mechanistic Layer-2 early-exit analyses (200-300 items)
- chosen: load Qwen4-35B-A3B-FP8 with 20-21 GPU / 19-20 CPU layers (`OMP_NUM_THREADS=12`), reuse SSD-cached Layer-2 targets for WSD training, score multiple-choice continuations via bounded 256-token chunked `lm_head` batches (`BATCH_SIZE=16`, `expandable_segments:True`), and evaluate unified 96-doc / 160-PopQA / 120-MC / 160-XWinograd-ZH / 120-stability / 160-probe splits with incremental per-mode resume
- rejected: running unbatched per-row `lm_head` at 17 GPU / 23 CPU layers across 200-504 item splits (>30h wall time, exceeding Colab's 12h cap) and running multi-GPU cluster models (`BLT-7B`, `Qwen3.8-Flash-Next`, `DeepSeek-V4.1-Flash`) on Colab
- evidence: `results/qwen4_reviewer_suite.json` (`16/16` BPB modes, `11` headline downstream modes, `6/6` geometry/stability/PAWS/WiC probes, `4` CPU gather points completed cleanly inside one L4 session)
- keywords: qwen4, offload, gpu_layers, lm_head, batch_size, colab, splits

## convergence-triggered-wsd-hnet: Use convergence-triggered WSD with deadband dual control and expanded disjoint corpus
- status: superseded by per-stream-rate-matched-wsd
- supersedes: wsd-primal-dual-hnet
- decided by: user ("We need to make sure we have the best possible network so please relaunch them with very very high max steps so we are sure we are stoppinga t the right moment in the best condition"; approved convergence-triggered WSD + deadband dual + 4x larger disjoint corpus + G4/A100 parallel launch, 2026-12-15)
- applies to: every unsupervised BRM training run on Meta BLT-1B (`train_hnet_blt.py`) and Qwen4-35B-A3B (`train_hnet_engram.py`)
- not to: zero-shot cosine boundary controls (`W = I`) or non-learned baselines
- chosen: fixed warmup (`100` steps Qwen4 / `60` steps BLT-1B), open-ended stable plateau up to high safety ceilings (`10,000` Qwen4 / `5,000` BLT-1B) with AdamW (`betas=(0.9, 0.95)`, `3x/1x` router/PLE LR), damped primal-dual control with `+/- 0.01` deadband (`lr_dual=0.10`, `max_alpha=20.0`), patience-triggered full cosine decay (`patience=6` feasible evals without `> 1e-4` val-loss drop triggers freezing `alpha` and running a complete `400`-step Qwen4 / `200`-step BLT-1B cosine decay tail to completion), best rate-feasible checkpoint restoration within `+/- 0.03` of `1/N`, and 4x larger disjoint unlabeled training corpus (`3,200` EN + `1,000` ZH + MBPP train+val)
- rejected: fixed-horizon 10/70/20% WSD with `1200`/`600` caps and stable-phase stagnant counter, because early stopping aborted right at `freeze_step` before cosine annealing could finish and `alpha` without a deadband oscillated around `1/N`
- evidence: `results/qwen4_official_hnet_training.json` (`brm_n4_int4` stopped at step 1000 with `best_step=300`, `val_rate=0.176`); `results/blt_1b_official_hnet_training.json` (`brm_n2_multi_int4` stopped at step 550, `brm_n2_multi_n6_int4` peaked at final step 600)
- keywords: wsd, convergence-triggered, deadband, primal-dual, cosine decay, early stopping, max_steps, train_docs

## acl-semiotic-semantic-suite: Add zero-retraining ACL semiotic & embedding-cloud audits (MAGPIE, WiC, PopQA clouds, FLORES EN-ZH) on Qwen4 and BLT-1B
- status: superseded by acl-form-meaning-audit
- decided by: user ("I want to explore other possibility of very appreciated semantic semiotic metrics for a conf like ACL. even those that habe embeeding in the space woith clusters-clouds... okm go on. Do all three. I want to run them for both the two models we have so far", 2026-12-18)
- applies to: semantic, semiotic, and embedding-space cloud evaluation on converged `Qwen4-35B-A3B-FP8` and `facebook/blt-1b` checkpoints
- not to: retraining routers or modifying `paper/` before experimental verification
- chosen: run three zero-retraining ACL benchmarks on saved converged BRM checkpoints across both models: (A) `gsarti/magpie` paired figurative vs. literal MWEs (paired gate/routing delta, within-MWE Silhouette, same-layer compositionality shift); (B) `aps/super_glue` WiC full validation (Ethayarajh self-similarity, intra/inter sense cosine margin, unsupervised cosine AUROC, linear probe + V-info) plus `akariasai/PopQA` 8-category entity clouds (cosine Silhouette, Davies-Bouldin, 1/5-NN purity, Rudman ACL-2022 IsoScore, Hubness skewness, 3D PCA clouds); (C) `tomasmajercik/flores-parquet` EN-ZH parallel clouds (raw & CSLS Recall@1/5, Mutual k-NN, language-island Silhouette, 3D PCA clouds)
- rejected: relying solely on global Avg-Cos anisotropy and 160-pair probes, which risks reading as an efficiency-only contribution at ACL
- evidence: `src/evaluation/semiotic_metrics.py`, `src/data/semiotic_datasets.py`, `src/evaluation/audit_semiotic_semantics.py`
- keywords: acl, semiotic, magpie, idioms, wic, polysemy, isoscore, hubness, silhouette, flores, cross-lingual, clouds

## acl-form-meaning-audit: Run unconfounded ACL form-vs-meaning audit (type-disjoint MAGPIE, WiC-638 AUROC, FLORES-997 crossover, batch-roll resample, adapted & count-matched controls, BLT global tap) and fix Table 1 checkpoint controls
- status: active
- supersedes: acl-semiotic-semantic-suite
- decided by: user ("ok go with everything raccommended that will give us very strong results", 2026-12-20)
- applies to: all semantic/form-meaning evaluations and controlled Layer-2 ablations on converged `Qwen4-35B-A3B-FP8` and `facebook/blt-1b` checkpoints
- not to: retraining routers or modifying backbone weights
- chosen: (1) fix `audit_qwen4_reviewer_suite.py` with explicit per-mode checkpoint paths and run 4 controlled modes (`brm_n4_postgate_int4_trained`, `fixed_stride_n4_engram_int4`, `brm_n4_hardzero_adapted_int4`, `brm_n4_ffill_adapted_int4`) into `results/qwen4_table1_controls_fix.json`; (2) replace confounded PopQA relation clouds, isolated-word comp-shift, truncated IsoScore, cumulative stride rates, position-0 token drops, and unaligned 3D PCA with an item-level cached form-vs-meaning audit on official type-disjoint surface-matched MAGPIE (excluding 48 pilot types, whitespace offsets only), all 638 WiC validation pairs (unsupervised target cosine AUROC primary), and all 997 pinned FLORES EN-ZH pairs (raw R@1 per direction + `L2` vs `L20` language-silhouette crossover + shared-basis paired 2D inset); (3) add batch-roll `on_resample` (2 different-cluster donor offsets), `int4_all`, `brm_n4_int2`, `fixed_stride_n4_engram_int4`, `uniform_matched_n4`, matched same-config EN BPB, BLT `global_transformer` patch tap, and offline 10,000-replicate cluster-bootstrap CIs + Holm-corrected randomization tests
- rejected: PopQA question-template clouds (479/480 prefixes explicitly leak the label), isolated-word compositionality shift (position-0 sink and tokenization mismatch), echo embeddings (mutates 1,274/1,276 WiC second-copy tokenizations and shifts stride rate 24.8%->28.9%), independent per-mode 3D PCA (0 paired FLORES points), and unadapted stride / swapped Post-Gate comparisons
- evidence: `results/qwen4_semiotic_audit.json`, `results/blt_1b_semiotic_audit.json`, `src/evaluation/audit_qwen4_reviewer_suite.py:652-681`, multi-model review synthesis (`acl_semiotic_audit_synthesis.md`)
- keywords: acl, form-meaning, magpie, wic, flores, resample, batch-roll, postgate, adapted-stride, cluster-bootstrap, global-transformer

## frozen-acl-benchmark-suite: Lock in the three-model audited ACL 2027 benchmark suite, placement controls, and cluster-bootstrap protocol across Qwen4-35B-A3B and BLT-1B
- status: active
- supersedes: storage-bandwidth-pareto, qwen4-fast-unified-eval
- decided by: user ("ok do all of that" after reviewing the three-model Gemini Neon / Claude Fable 5.2 / Codex Astra 6.3 audit report, 2026-12-20)
- applies to: all final downstream, language-modeling, representation, long-context, and systems evaluations for the ACL 2027 manuscript across all four conditional-memory model families (`Qwen/Qwen4-35B-A3B-FP8`, `Qwen/Qwen3.8-Flash-Next-FP8`, `deepseek-ai/DeepSeek-V4.1-Flash`, and `facebook/blt-1b` / `facebook/blt-7b`)
- not to: retraining routers or modifying frozen LLM backbone weights
- chosen: (1) drop broken/confounded or out-of-scope benchmarks (`NevIR`, `PopQA answer-BPB`, `PopQA template entity clouds`, triple-counted `6-task mean`, unimplemented `CUTE`/`TokSuite`, `BLT-1B` floor evaluations on WiC/FLORES/PopQA, and unconditional gap-normalized retention `R`); (2) fix every active loader/scorer with seeded stratified sampling, zero-truncation assertions, Qwen4 no-BOS handling, and saved per-item outputs: 7-stream Domain BPB (`500` disjoint docs/stream including official `FineWeb-2 test` `cmn_Hani`, `tur_Latn`, `arb_Arab`, `hin_Deva` + `MBPP test` + `GSM8K test`), balanced `Noisy HellaSwag` (`1,000` ActivityNet+WikiHow, 5 context corruptions, `max_length>=1536`/`2048B`), full `ARC-Challenge` (`1,172` with dynamic `3/4/5` choice & numeric key resolution), `XWinograd-ZH` (`483` clean primary + `504` official using `lm-eval` space-delimited suffix NLL with identical-suffix-ID assertion), and `BLiMP` (`67x200=13,400` nonidentical pairs with common conditioning prefix + `21,400`-pair length-matched sensitivity) across all four model families; (3) evaluate `Qwen4-35B-A3B`, `Qwen3.8-Flash-Next`, `DeepSeek-V4.1-Flash`, and `BLT-7B` along Engram's factual-to-comprehension sensitivity spectrum (`PopQA` `4x400` global popularity quartiles relation-proportionally stratified without replacement, 15-shot generative dual strict-alias EM & GateRQ first-line match; `MMLU-Redux 2.0` `5,330` clean 5-shot `max_length=4096`; `RACE-High` `3,498` zero-shot `max_length=2048` with `1,045` passage clusters) plus unconfounded representation diagnostics (`Few-NERD` `4,000` globally unique unambiguous final-entity-token strings, `WiC` `train 5,428 -> val 638` target-span AUROC primary, official `FLORES+`/`FLORES-200` `devtest` `1,012` x 4 language pairs raw R@1 & mutual k-NN, with `MAGPIE` frozen in appendix and `PAWS` optional appendix), plus `RULER MQ-NIAH` (`4K`--`16K`, `200` items/length) for the three large context-gated models (`Qwen4`, `Qwen3.8`, `DeepSeek-V4.1`) to test long-context attention offloading; (4) isolate adaptive routing via 4 matched controls (zero-training fixed-stride rate sweep, adapted stride, matched-count uniform schedule, identical reconstruction) + 10,000-replicate paired cluster-bootstrap CIs with Holm correction, framing BLT-1B as an empirical boundary condition and BRM systems gains strictly as aggregate lookup-volume and table-capacity reduction
- rejected: keeping first-N `96-160` slices (100% `occupation` PopQA, 100% ActivityNet HellaSwag, 35-43% identical NevIR prefixes, `+/-8.8 pp` CIs), `16x100` PopQA sampling (`color` has only 34 rows), unconditional gap-normalized retention (unstable denominator on RACE-High), outcome-dependent MAGPIE promotion, and Layer-0 prefetch latency-hiding claims (`qwen4_router_ops.py` routes on `h_{L2}`)
- evidence: three-model forensic audit (`dataset_and_literature_audit.md`), live HF Parquet/Arrow/TSV & Qwen4 `tokenizer.json` verifications (`round2_codex_astra.md`), harmonized with `acl-form-meaning-audit`
- keywords: frozen-suite, popqa-em, mmlu-redux, race-high, blimp, few-nerd, flores-official, fineweb2-test, placement-controls, cluster-bootstrap, holm, boundary-condition

## qwen38-streamed-nf4-experts: Shard-streamed loading with packed group-64 NF4 routed experts and direct-slice 51.20 GB CPU FP8 LUT for Qwen/Qwen3.8-Flash-Next-FP8 on a single 102 GB G4 GPU
- status: superseded by per-stream-rate-matched-wsd
- decided by: agent (Stage 1 architecture plan `.cache/plans/big_models_plan.md`, 2026-12-22)
- applies to: all training (`layer_recon`), form-vs-meaning audit, and frozen ACL Passes A/B/C/D on `Qwen/Qwen3.8-Flash-Next-FP8` running on a single Colab `G4` (`102 GB` VRAM, `176 GB` RAM, `~193 GB` free SSD)
- not to: `Qwen/Qwen4-35B-A3B-FP8` (fits natively in FP8 on a single GPU) or `facebook/blt-1b` / `facebook/blt-7b` (100% native BF16)
- chosen: (1) load only `Layers 0..1` + the 51.20 GB CPU FP8 LUT in native FP8 (`39` shards, `< 11 GB` VRAM) during Stage A `layer_recon` WSD training (requiring `--train-only yes` with no in-process 48L reload), storing stamped `recon_cache` under `out_dir/recon_cache/` with automatic cleanup so peak disk stays `< 75 GB`; (2) during Stage B full-48L inference, stream the 131 safetensors shards in sorted order persisting cross-shard `pending_experts` (`<= 512` experts, `~1.7 GB` RAM) directly into a pre-allocated CPU `FP8EmbeddingTable(320_001_536, 160)` and quantize each routed MoE expert (`48 x 128`) on arrival into GPU-only `PackedNF4Experts` (`group_size=64` BF16 scales, zero-`int64` `F.embedding(p.int(), byte_pair_lut)` unpack, 64-expert tiling, zero-sync `bmm` for `B*T <= 8`, persisting the `~74.6 GB` packed backbone keyed by `(model_id, revision, nf4_group_size, num_layers)`), keeping every active non-expert float parameter in native BF16 (`R1`); (3) verify 4 numeric parity gates (`|Δbpb| < 0.005`, rel `bpb_on < 0.01`, top-1 `>= 0.93`, mean KL `<= 0.06` nats) on `128` docs x `512` tokens on G4 (`>= 90 GiB` VRAM) before running full evaluations; (4) apply bit-exact group-32 on-gather quantization instead of duplicating the 51.2 GB CPU LUT
- rejected: loading all 131 shards simultaneously via `from_pretrained` (~178 GB disk + 102.4 GB `torch.cat` RAM OOM + 129 GB FP8 VRAM OOM), quantizing attention or Layer-2 PLE weights, or running permanent CPU expert offloading across 16 layers for all 4 ACL passes (~12x slower than all-GPU `PackedNF4Experts`)
- evidence: live HuggingFace `Qwen/Qwen3.8-Flash-Next-FP8` `config.json` & `model.safetensors.index.json` inspection (`131` shards, `152,089` tensors, 0 cross-shard weight/scale splits), `.cache/plans/big_models_plan.md`
- keywords: qwen38, stream-loader, nf4-experts, direct-slice-lut, quantize-on-gather, g4-102gb, parity-gate

## ruler-kv-stepwise-brm: Verbatim hsiehjackson/RULER niah_multiquery (4K/8K/16K) evaluated via bit-exact KV-cached stepwise RoutingModule.step() and batched step_dechunk_layer()
- status: superseded by per-stream-rate-matched-wsd
- decided by: agent (Stage 1 architecture plan `.cache/plans/big_models_plan.md`, 2026-12-22)
- applies to: Pass D (`RULER MQ-NIAH`) and Pass B (`PopQA 15-shot`) autoregressive greedy decoding on `Qwen/Qwen4-35B-A3B-FP8` and `Qwen/Qwen3.8-Flash-Next-FP8`
- not to: single-pass MC/BPB scoring or byte-level Meta BLT models
- chosen: (1) implement verbatim `hsiehjackson/RULER` `niah_multiquery` (`4` needles, Paul Graham essays cached with SHA-256 manifest, `wonderwords` `adj-noun` keys, 7-digit values, 40-grid depth sampling, tokenizer-aware `4K/8K/16K` sizing, `128` generated tokens) scoring both official `ruler_recall` and `strict_all4_em`; (2) fix 2-token n-gram history persistence in `compute_qwen4_ngram_hash_ids` (`cache` `state_idx=2`, 2D `input_ids_to_cache` matching upstream `Qwen4*TextNGramEmbedding`), pass `cache` through `_apply_gate_and_post` (`state_idx=1` `conv1d`), add `step_dechunk_layer` in `src/memory/official_hnet.py` fixing upstream `DeChunkLayer.step` `(B,)` broadcast crash for `B >= 2` without touching `third_party/hnet`, and manage prefill-to-decode handoff via `Qwen4ExtendedEngramController.begin_kv_session` / `end_kv_session` with left-pad boundary normalization and zero CPU gather on skipped tokens
- rejected: re-running uncached `use_cache=False` forward passes over 16K tokens for 128 decode steps (`>2.1M` tokens/item), skipping `state_idx=2` n-gram history (corrupts 100% of bigram/trigram hashes during decode), or patching `third_party/hnet` directly
- evidence: upstream `transformers` `modeling_qwen4_exp.py` / `modeling_qwen4_moe.py`, `third_party/hnet/hnet/modules/dc.py:333`, `tests/test_ruler_kv_step_parity.py`, `.cache/plans/big_models_plan.md`
- keywords: ruler, mq-niah, kv-cache, stepwise-brm, dechunk-step, state-idx-2, long-context

## deepseek-v41-colab-infeasibility: Exclude deepseek-ai/DeepSeek-V4.1-Flash from single-VM Colab execution due to unbreakable 221 GB disk and 196.6B parameter footprint
- status: superseded by per-stream-rate-matched-wsd
- decided by: agent (Stage 1 feasibility audit `.cache/plans/big_models_plan.md`, 2026-12-22)
- applies to: Colab single-VM execution scope for the ACL 2027 multi-model suite
- not to: multi-GPU cluster runs if an 8xH100 / 2TB-SSD cluster becomes available (`audit_deepseek_v41_engram.py` remains intact in the repo)
- chosen: restrict Colab Stage 3 execution to the three Colab-feasible models (`Qwen/Qwen4-35B-A3B-FP8`, `Qwen/Qwen3.8-Flash-Next-FP8` via shard-streamed NF4 experts, and `facebook/blt-1b` + `facebook/blt-7b`) and defer `deepseek-ai/DeepSeek-V4.1-Flash` unless multi-node / high-disk cluster hardware is provisioned
- rejected: attempting to download or stream `DeepSeek-V4.1-Flash` (`221 GB` checkpoint weights exceeding the entire `193 GB` free Colab SSD, plus `~202 GB` VRAM/RAM active weights across dual Engram layers 1 & 14) onto a single Colab `G4` or `H100` VM
- evidence: live Colab `G4` (`102 GB` VRAM, `176 GB` RAM, `193 GB` free SSD) and `H100` (`80 GB` VRAM, `167 GB` RAM, `193 GB` free SSD) hardware probes vs `DeepSeek-V4.1-Flash` shard manifest in `.cache/plans/big_models_plan.md`
- keywords: deepseek-v41, colab-feasibility, disk-budget, vram-budget, scope-boundary

## stage2b-reconciled-eval-protocol: Lock in ratio-of-sums BPB CIs, dechunk-matched contrasts, scoped BLT patching, and canonical training corpus comparability across all models
- status: superseded by per-stream-rate-matched-wsd
- decided by: agent (bilateral Carbon High + Opus 5.6 xhigh audit reconciliation `.cache/plans/agreed_fix_plan.md` & `.cache/plans/opus56_final_signoff.md`, 2026-12-22)
- applies to: all Qwen4, Qwen3.8, BLT-1B, and BLT-7B training, form-vs-meaning audits, and frozen ACL Passes A/B/C/D
- not to: overwriting frozen BLT-1B artifacts (`results/blt_1b_acl_suite.json`, `results/blt_1b_form_meaning_audit.json`) in place
- chosen: (1) preserve exact cross-model training corpus comparability by keeping `build_multilingual_train_corpora` in `src/data/eval_splits.py` identical to the converged Qwen4 and BLT-1B checkpoints (accepting MBPP wrap-around across the internal 90/10 WSD plateau split with zero downstream eval overlap), with canonical training recipe `train_docs=3200`, Qwen `layer_recon` (`max_tokens=256`, `batch_size=8`, `lr=3e-4`, `ratio_alpha=0.03`, `warmup=100`, `decay=400`, `patience=6`, `eval_every=100`) and BLT LM (`train_max_bytes=512`, `batch_size=4`, `grad_accum=2`, `lr=1e-3`, `alpha_n2=0.5`, `alpha_n4=2.0`, `warmup=60`, `decay=200`, `patience=6`, `eval_every=50`); (2) compute all Pass A BPB deltas and conditional gap retentions via byte-weighted ratio-of-sums bootstrap, keeping uncut `load_seven_stream_bpb_eval` (`[:512]` = BOS + 511 bytes) on BLT and UTF-8 character-boundary `<= 511`-byte cuts (`max_length=1024`, zero truncation, byte-level BPE first-token byte count `k_i` without `U+FFFD` inflation) on Qwen, explicitly documenting BOS vs first-token conditioning asymmetry plus optional BLT matched-byte readout; (3) eliminate dechunk confounds by unifying `fixed_stride_n4_engram_int4` = EMA, `fixed_stride_n4_engram_ffill_int4` = FFill, `uniform_matched_n4` = EMA, `uniform_matched_n4_ffill` = FFill, describing `brm_n4_gaterq` accurately as dense `gaterq_mixed` 2-bit baseline, and pairing every BRM-vs-control contrast strictly within one dechunk operator; (4) rank-transform WiC scores before cluster swapping in `paired_cluster_test_auroc`, unify Qwen and BLT PAWS on leak-free `train (5k) -> val (8k)` with union-find shared-sentence clusters, keep BLT Pass A (`bs=16`) and `audit_form_meaning` (`bs=32`) on batched patching while enabling per-row isolated patching on BLT-7B Pass B and Pass C, keep `spacebyte_*` ASCII-delimiter semantics stable while adding upstream UTF-8-lead `spacebyte_utf8_ffill_int4`, pin `transformers@d21dedb0...` across all extras and `wonderwords==2.2.0` exact, and protect all unstamped/cross-model files under strict `resume_stamp` checks
- rejected: equal-weight doc-mean BPB bootstrap (mismatches pooled headline BPB), comparing EMA BRM against FFill controls, changing Pass A / `audit_form_meaning` BLT batching (would drift from frozen BLT-1B), mutating `spacebyte_ffill_int4` semantics in place, or mutating `eval_splits.py` training corpus order mid-paper
- evidence: `.cache/plans/agreed_fix_plan.md`, `.cache/plans/opus56_final_signoff.md`, offline exact BLT-1B recomputation (`|Δbpb| < 1e-12` across all 14 modes x 7 streams)
- keywords: ratio-of-sums-bpb, dechunk-matched, wic-rank-auroc, jaws-paws-clusters, spacebyte-utf8, isolated-patching, resume-stamp, eval-splits-comparability

## blt7b-l4-cpu-lut-offload: Offload BLT-7B Layer-0 byte hash tables (7.68 GB) directly to CPU RAM on L4 23 GiB GPUs with optional global-layer activation checkpointing
- status: active
- decided by: user (approved L4 CPU-LUT offload for `facebook/blt-7b`, 2026-12-23)
- applies to: `load_blt_model`, `audit_blt_engram.py`, `train_hnet_blt.py`, `eval_acl_blt_suite.py`, `audit_form_meaning.py`, and `audit_semiotic_semantics.py` on `facebook/blt-7b` and `facebook/blt-1b`
- not to: `Qwen/Qwen4-35B-A3B-FP8` or `Qwen/Qwen3.8-Flash-Next-FP8` (which already keep their Layer-2 Engram LUTs on CPU)
- chosen: (1) add zero-copy `CPUHashEmbedding(nn.Embedding)` + `blt_compute_device(model)` (replacing every BLT `next(model.parameters()).device` site); (2) expose `--lut-device auto|cpu|cuda` where `auto` inspects safetensors header byte sizes and loads `encoder_hash_tok_embedding.*` directly onto CPU without GPU peak allocation whenever total `use_dtype` weight bytes exceed `60%` of GPU VRAM (offloading BLT-7B's `7.68 GB` LUT on L4 `23.0 GiB` while keeping BLT-1B on L4 and BLT-7B on A100-40/H100-80/G4-102 100% on CUDA); (3) expose `--grad-checkpoint auto|yes|no` in `train_hnet_blt.py` (`auto` activates non-reentrant `torch.utils.checkpoint.checkpoint` around frozen `global_transformer.layers` iff hash LUTs resolved to CPU)
- rejected: quantizing BLT-7B backbone weights to 4-bit (would introduce accuracy drift vs native BF16) or waiting exclusively for scarce A100/H100 Colab GPUs when L4 provides ~9 GiB free BF16 headroom with bit-exact CPU LUT gathers
- evidence: `src/evaluation/audit_blt_engram.py`, `src/evaluation/train_hnet_blt.py`, `tests/test_blt7b_axis_repr.py` (bit-exact `torch.equal` forward parity across all 5 BLT hash hooks + exact `grad_checkpoint` router gradient parity)
- keywords: blt-7b, l4, cpu-hash-embedding, lut-device, grad-checkpoint, blt-compute-device, bit-exact

## lexical-frequency-routing-controls: Add three naive lexical/frequency routing baselines and a fast Layer-0..1 contextual-vs-lexical diagnostic without altering existing defaults or resume stamps
- status: active
- decided by: user (2026-12-26)
- applies to: `qwen4_router_ops.py`, `audit_form_meaning.py`, `eval_acl_qwen4_suite.py`, `analyze_form_meaning_stats.py`, and `analyze_router_vs_lexical.py` on Qwen4 and Qwen3.8
- not to: existing default mode lists, saved `.npz`/`.json` caches, `resume_stamp` hashes, or primary Holm-Bonferroni families (all kept untouched and backward-compatible)
- chosen: (1) expose three apples-to-apples controls sharing `fixed_stride_n4_engram_int4.pt` adapted Layer-2 PLE + Pre-Gate EMA + `INT4` via `--modes`: `lexical_no_stopword_int4` (skips English stopwords and punctuation while treating Unicode combining marks and CJK ideographs as word tokens), `lexical_content_stride_n4_int4` (every `k`-th non-stopword token, `k` calibrated on disjoint unlabeled EN training text targeting `0.28`), and `static_rarity_n4_int4` (corpus-calibrated inverse unigram frequency `unigram_count[tok_id] <= max_count`, unseen tokens = rare, calibrated strictly on the disjoint unlabeled multilingual training mix targeting `0.28` with `b_0 = 1` and stamped via `lexical_calibration_sha256` on lexical modes only); (2) exclude lexical modes from the existing 13-mode Spearman BPB correlation in `analyze_form_meaning_stats.py` and report unadjusted paired cluster-bootstrap 95% CIs and two-sided p-values; (3) add `src/evaluation/analyze_router_vs_lexical.py` + `scripts/evaluation/analyze_router_vs_lexical.sh` placing Layers 0–1 on GPU (`< 5 GB` VRAM, zero CPU LUT gathers) to measure exact routing disagreement, within-document 1st-vs-2nd+-mention contextual repetition drops (whole-word content tokens at `pos >= 1`, marking `pos == 0` tokens as seen, FLORES sentence-ID clustered bootstrap, plus a 16-token bin position-matched control), and live per-token traces on 15 curated 7–10 token candidate sentences
- rejected: BPE `token_id >= tau_id` cutoff (live Qwen4 check showed only `r=0.24` with corpus rarity, giving `EN=0.02` and flagging common Chinese tokens like `的/在/和` as rare at `ZH=0.72`), modifying default mode rosters or non-lexical `resume_stamp` schemas, counting `pos == 0` or subword continuations in repetition tests, or treating 5 FLORES translations of one sentence as independent clusters
- evidence: `src/evaluation/qwen4_router_ops.py`, `src/evaluation/analyze_router_vs_lexical.py`, `tests/test_router_vs_lexical.py`
- keywords: lexical-baselines, stopword-filter, static-rarity, contextual-repetition, routing-disagreement, resume-safe

## per-stream-rate-matched-wsd: Lock seen training domains onto 1/N via per-stream dual control, leak-free MBPP splits, 1D physical sparse gather, and 3-model ACL 2027 scope
- status: active
- supersedes: convergence-triggered-wsd-hnet, qwen38-streamed-nf4-experts, ruler-kv-stepwise-brm, deepseek-v41-colab-infeasibility, stage2b-reconciled-eval-protocol
- decided by: user (approved `implementation_plan.md` ACL 2027 Spotlight remediation plan, 2026-12-29)
- applies to: all WSD training (`train_hnet_engram.py`, `train_hnet_blt.py`), frozen ACL suites (`eval_acl_qwen4_suite.py`, `eval_acl_blt_suite.py`), and form-vs-meaning audits across `facebook/blt-1b`, `facebook/blt-7b`, and `Qwen/Qwen4-35B-A3B-FP8`
- not to: zero-shot cosine controls (`W = I`) or dropped cluster models (`Qwen3.8`, `DeepSeek-V4.1`, `RULER`)
- chosen: (1) partition `EN` (`2,880/320`), `ZH` (`1,440/160`), and `MBPP` (`train` `374` cycled strictly inside training vs. `validation` `90` unique uncycled inside validation) with mandatory SHA-256 disjointness across train/val/cal/eval; (2) compute `official_load_balancing_loss` separately per training domain stream (`EN`, `ZH`, `Code`) with per-stream `DualRateController(deadband=0.003, max_alpha=50.0)`, separate patience anchor (`best_patience_loss`) from `best_ckpt`, seed all RNGs (`--seed 42`), select checkpoints within `tol=0.01` overall and `per_stream_tol=0.015` (preferring `±0.005` within `1e-4` val loss), and train adapted `fixed_stride_n2_engram_int4` alongside `fixed_stride_n4_engram_int4`; (3) execute true 1D physical sparse host-LUT gathers via verbatim `ChunkLayer` `next_mask` (asserting `physical_rows == logical_rows`), enforce `FP32` gate dot-product + post-ShortConv masking parity across Qwen4 train/eval, enforce `isolated_patching=True` everywhere on BLT, delegate `SpaceByte` to verbatim `find_space_patch_start_ids`, unify cross-model MC byte denominators, use `67`-paradigm BLiMP + official `FLORES+` URL document-cluster bootstraps, average 2-draw donor-swap task metrics inside each replicate, and restrict contextual repetition controls strictly to repeated word types (`len(occ) >= 2`); (4) keep the active submission repository strictly scoped to the 3 paper models (`BLT-1B`, `BLT-7B`, `Qwen4-35B-A3B`) by pruning dropped `Qwen3.8`/`DeepSeek-V4.1`/`RULER` and superseded legacy modules
- rejected: pooled multilingual `L_ratio` with `±0.03` tolerance (allowed `BLT-7B N=4` ZH `0.017` starvation / EN `0.40` inflation and `Qwen4 Post-Gate` EN `0.034` collapse), cycling `mbpp_val` into training, rectangular `(B, M_max)` padded LUT gathers, T4 `FP16` spliced into L4 `BF16`, and item-probability ensembling across 2 donor-swap runs
- evidence: three-model forensic consensus audit (`final_agreed_audit_and_fix_plan.md`) and `implementation_plan.md`
- keywords: per-stream-rate, leak-free-mbpp, 1d-sparse-gather, spacebyte-verbatim, isolated-patching, three-model-scope

## prefix-causal-blt-global-probes: Extract BLT intra-sentence span representations from prefix-truncated bytes ending at f_idx for zero right-context leakage
- status: active
- decided by: user (approved `implementation_plan.md` ACL 2027 Spotlight remediation plan, 2026-12-29)
- applies to: `form_meaning_collectors.py` and `audit_form_meaning.py` on `facebook/blt-1b` and `facebook/blt-7b`
- not to: full-sentence `FLORES-997` cross-lingual pooling (already zero post-sentence context) or causal token LMs (`Qwen4`)
- chosen: truncate each `MAGPIE` and `WiC` byte sequence at `tokens[:, :f_idx + 1]` before isolated BLT entropy patching so `global_mid` and `global_out` at the final prefix patch pool strictly bytes `<= f_idx` (`100%` exact patch boundary, `0.0` sensitivity to post-span words) while staying in BLT's true `2048`/`4096`-d latent semantic space alongside `enc_out`, `dec_mid`, and `dec_out`, paired with BOS-preserving native-dtype `BLTResampleOrQuantHashHook` across 2 donor offsets
- rejected: tapping full-sentence `global_out[pids[f_idx]]` (leaks post-idiom words on `76%–77%` of MAGPIE items) or switching Tables 7–8 primary tap to `dec_out` (surface byte decoder collapses `FLORES` from `96.8%` to `9.3%`)
- evidence: `results/blt_1b_form_meaning_audit.json`, `results/blt_7b_form_meaning_audit.json`, `third_party/blt/bytelatent/model/blt.py:907-1049`
- keywords: blt, prefix-causal, global-out, magpie, wic, zero-lookahead, bos-preserving
