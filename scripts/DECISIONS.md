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
