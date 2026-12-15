# evaluation: walkthroughs

## l4-baselines-and-repr-audit: Live L4 trace of baselines, bridge, efficiency profiler, and 3-model representation audit
- commit: 0e28197
- source: Colab NVIDIA L4 run of `02_baseline_evals.ipynb`..`05_representation_metrics_and_plots.ipynb`, `.cache/runs/efficiency_profile.json`, `.cache/runs/repr_audit/representation_audit.json`
- code: src/memory/hnet_engram_bridge.py, src/evaluation/profile_efficiency.py, src/evaluation/analyze_representations.py, src/evaluation/plot_diagnostics.py, scripts/evaluation/profile_efficiency.sh, scripts/evaluation/analyze_representations.sh, scripts/evaluation/plot_diagnostics.sh, tests/test_bridge_and_data.py

Every value below is copied from the live NVIDIA L4 (23 GB VRAM) execution (launchers were subsequently standardized onto per-model `uv` environments without altering runtime logic).

### 1. Pinned Upstream Baselines & Model Loading (`02_baseline_evals.ipynb`)
- `BASELINE_GROUPS=core,eval bash scripts/setup/fetch_baselines.sh` cloned all 12 pinned repos cleanly (fixed bash read-only `GROUPS` collision -> `BASELINE_GROUPS`).
- Verbatim `third_party/ConceptMoE/ConceptMoE_demo.py` ran on CUDA (`logits: [1, 1024, 32000]`, `aux_loss = 1.0001`).
- Open-weight loading verified in `bfloat16`: `allenai/OLMo-2-0425-1B` (16 layers, 2.98 GB VRAM), `Qwen/Qwen3-0.6B` (28 layers, 1.21 GB VRAM), and `google/byt5-small` (12 encoder layers, 384 byte vocab).
- `allenai/Bolmo-1B` downloaded cleanly with `xlstm`, but its remote `modeling_bolmo.py` calls `create_causal_mask(...)` without `transformers` v5's new `cache` parameter (needs `transformers<5` in its dedicated env); `facebook/blt-1b` is manually gated on HuggingFace.

### 2. H-Net-Gated Engram Bridge (`src/memory/hnet_engram_bridge.py`, `tests/test_bridge_and_data.py`)
- Live `pytest -v` caught an in-place slice mutation in upstream `ConceptMoE_demo.DechunkModule`'s no-`mamba_ssm` fallback (`concept_merge[:, i] = ...`). Without modifying `third_party/ConceptMoE`, added out-of-place `dechunk_ema_autograd` in our bridge; all 3 tests pass (`3 passed in 4.00s`).
- Live GPU sentence trace (`"She accidentally spilled the beans before the surprise party started."`): `all=1.000`, `hnet_boundary=0.493`, `fixed_stride=0.261`, `spacebyte=0.145`, and `circular_shift=0.493` (exact rate match).

### 3. RAM & Lookup Bandwidth Profiling (`src/evaluation/profile_efficiency.py`)
- Analytical RAM drops 16x (`0.0336 GB` -> `0.0021 GB`), and lookup I/O drops 15.8x–32.0x on tokens (`0.0547` -> `0.0017–0.0035 KB/byte`) and 15.2x–42.4x on bytes (`0.2500` -> `0.0059–0.0165 KB/byte`).
- Wall-clock profiling exposed a real systems bottleneck: sequential Python loops in `dechunk_ema_autograd` / `forward_fill_sparse` slow `byte_hnet_gated_int4` from `1.78 ms` (`byte_all_bf16`) to `288.4 ms` until vectorized (`cumsum` + `gather` / Triton `mamba_chunk_scan_combined`).

### 4. Layer-by-Layer Representation Diagnostics (`src/evaluation/analyze_representations.py`, `src/evaluation/plot_diagnostics.py`)
- Audited `allenai/OLMo-2-0425-1B`, `google/byt5-small`, and `Qwen/Qwen3-0.6B` (`MAX_ROWS=150`, `BATCH_SIZE=8`) across depth geometry, PAWS/WiC probes + V-info gain over Layer 0, Noisy HellaSwag 5-corruption stability, and CKA/Procrustes/mutual-kNN alignment, rendering all 5 diagnostic PNG plots.
- Key live findings:
  1. `Qwen/Qwen3-0.6B` suffers severe mean-pooled rank collapse at Layer 3 (`Effective Rank = 3.11`, `Anisotropy = 0.9999`), flattening its PAWS/WiC probes (`PAWS V-info <= +0.0001 bits`) and artificially inflating raw cosine stability (`antspeak = 0.825` at L3).
  2. `allenai/OLMo-2-0425-1B` maintains high rank (`>= 113.7`) and sharp real-vs-shuffled TwoNN ID separation (`8.31` vs `31.15`), reaching peak PAWS `0.600` (`+0.0361 bits`) and WiC `0.593`, but collapses completely on BPE-breaking `antspeak` (`cos <= 0.094`).
  3. Byte-level `google/byt5-small` retains high `antspeak` stability (`0.861` at L0, `0.64` at L7) and achieves the highest WiC V-info gain (`+0.0718 bits` at L8).
  4. Cross-model alignment (`OLMo-2-0425-1B` vs `byt5-small`) exhibits high Orthogonal Procrustes (max `0.807`) alongside low Local Mutual k-NN (mean `0.226`, max `0.323`), confirming that global linear alignment masks local neighborhood divergence between token-level and byte-level manifolds.

## qwen4-official-engram-audit: Live trace of official Qwen/Qwen4-35B-A3B-FP8 20.5B Layer-2 Engram causal audit
- commit: 2be7a18
- source: Colab G4 (NVIDIA RTX PRO 6000 Blackwell, 102 GB VRAM, CC 12.0, 176 GiB RAM) run of `audit_qwen4_engram.sh` and `plot_qwen4_engram.sh`, `.cache/runs/qwen4_engram/qwen4_engram_audit.json`
- code: src/evaluation/audit_qwen4_engram.py, src/evaluation/plot_qwen4_engram.py, scripts/evaluation/audit_qwen4_engram.sh, scripts/evaluation/plot_qwen4_engram.sh, notebooks/06_qwen4_engram_audit.ipynb

Every measurement below is copied from the live Blackwell run (`GPU_LAYERS=40 CPU_LAYERS=0 LM_DOCS=96 POPQA_ROWS=240 DIAG_ROWS=160 BATCH_SIZE=16`, total wall time `180.7s`).

### 1. Native FP8 Loading & CPU-Pinned 20.5B Engram LUT (`audit_qwen4_engram.py`, `audit_qwen4_engram.sh`)
- `Qwen/Qwen4-35B-A3B-FP8` exposes an authentic DeepSeek-style Layer-2 hashed n-gram module inside `model.language_model.layers[1].ple` (`ple_layer_ids=[2]`, `ngram_size=3`, `heads_per_ngram=8`, `ngram_vocab_size_base=10,000,000`, `ple_embed_dim=2048`, `hc_count=4`, `ple_conv_kernel_size=4`, `dilation=3`).
- `transformers` (`5.27.0.dev0`) replaces `ngram_embedding` with `FP8Embedding` (`weight` in `float8_e4m3fn` + `weight_scale` in `bfloat16`, 20.48 GB total). `build_qwen4_device_map(gpu_layers=40, cpu_layers=0)` places all 40 decoder blocks + `embed_tokens` + `lm_head` on GPU 0 (`37.87 GB` VRAM) and `model.visual` on disk; `pin_engram_lut_on_cpu` detaches `accelerate`'s `AlignDevicesHook` so both `weight` and `weight_scale` stay materialized in host CPU RAM, and `Qwen4MoeTextNGramEmbedding.forward` gathers on CPU and transfers only `(B, L, 2048)` to GPU.
- Model loaded 1389/1389 tensors in `57.2s` (`use_kernels=False`, tokenizer from `subfolder="tokenizer-compat"`); live 2-sentence smoke check passed in `4.03s` (`layers=42`, `BPB=0.8714`, `gate_mean=0.0349`, `r(gate, p_hnet)=0.202`).

### 2. Layer-2 Engram Gate Anatomy & H-Net Boundary Correlation
- Across `15,018` non-BOS FineWeb-Edu tokens, the trained 4-stream signed-sqrt gate is highly sparse: `gate_mean = 0.0257` (`std = 0.0131`, median `0.0225`, 90th pct `0.0435`), yet the post-ShortConv PLE residual contributes `22.32%` of the hidden-state norm.
- The 4 Hyper-Connection streams specialize strongly (`[0.0005, 0.0613, 0.0137, 0.0272]`): Stream 1 carries `133x` more gate mass than Stream 0. Punctuation/newlines (`'\n'`, `','`) sit near `0.006`, while content words and subword continuations (`'Do'`, `'aid'`, `'hout'`, `' reload'`, `' Dictionary'`) peak at `0.08–0.17`.
- Zero-shot H-Net cosine dissimilarity `p_t = (1 - cos(h_t, h_{t-1})) / 2` correlates monotonically with the trained Qwen4 gate: Pearson `r = +0.2970`, Spearman `rho = +0.3391`, rising across all 10 deciles from `0.0156` to `0.0301`. Under BPE-breaking `antspeak`, `gate_std` collapses 2.7x (`0.0131 -> 0.0049`) and correlation flips sign to `r = -0.3057`.

### 3. Causal Table Ablation, PopQA Stratification, and 40-Layer Representation Geometry
- FineWeb-Edu BPB (`70,362` UTF-8 bytes) proves the 20.5B table is heavily load-bearing: `on = 0.7123` vs `off = 1.4164` (`+0.7041 BPB`). Zero-shot `hnet_top50` retains `69.1%` (`0.9300`), `gate_oracle_top25` retains `49.4%` (`1.0687`), and `hnet_top25` (`1.1808`, `33.5%`) beats both rate-matched 25% controls (`fixed_stride_25 = 1.2122`, `circular_shift_25 = 1.2137`).
- On PopQA (`240` questions, median `s_pop = 314`), global sequence top-25% selection allocates `q_keep = 0.281` to the higher-gate question entity tokens (`q_gate = 0.063`) and only `a_keep = 0.008` to answer tokens (`a_gate = 0.038`). Even with `a_keep = 0.008`, `gate_oracle_top25` retains `73.3%` of the PopQA answer BPB gain (`1.8301` vs `1.7685` ON and `1.9995` OFF), showing that question-entity lookups drive retrieval while exposing why global top-k starves short answer spans compared to local chunk-boundary thresholding.
- Across all 40 layers (BOS-excluded pooling), Layer-2 Engram acts as an early isotropy compressor: `on` drops global anisotropy from `0.953` (L2) to `0.744` (L10), whereas `off` stays collapsed at `0.921` (L10) and `0.900` (L20). Residual drift from `on` follows a strict hierarchy at every deep layer (`hnet_top50 0.265 < gate_oracle_top25 0.327 < hnet_top25 0.402 < circular_shift_25 0.412 < fixed_stride_25 0.420 < off 0.504` at L41).
- On PAWS and WiC (`160` rows, 5-fold CV), `hnet_top50` exceeds full `on` (`PAWS: 0.681 / +0.071 bits` vs `0.669 / +0.052`; `WiC: 0.656 / +0.057` vs `0.637 / +0.049`). On 5-corruption Noisy HellaSwag, `on` reaches `0.614` mean stability at L20 (`antspeak = 0.558`), while zero-shot hard masking collapses all sparse/off modes (`gate_oracle_top25 = 0.372`, `hnet_top50 = 0.357`, `off = 0.343`, `hnet_top25 = 0.323`), demonstrating that post-hoc hard zeroing disrupts Layer 2–5 co-adaptation and motivating EMA-dechunked chunk-level routing.
- `plot_qwen4_engram.py` / `plot_qwen4_engram.sh` rendered all four verified figures (`qwen4_engram_gate_anatomy.png`, `qwen4_engram_depth_ablation.png`, `qwen4_engram_causal_quality.png`, `qwen4_engram_perturbation_and_shift.png`); `notebooks/06_qwen4_engram_audit.ipynb` reproduces the full workflow.

## blt-1b-engram-audit: Live L4 trace of official Meta `facebook/blt-1b` 6-order byte hash n-gram Engram audit and multi-model cluster adapters
- commit: 0e28197
- source: Colab NVIDIA L4 (`23 GB` VRAM, BF16) unified full-split run of `audit_blt_engram.sh` and `plot_blt_engram.sh`, `results/blt_1b_engram_audit.json`, `results/figures/blt_1b_engram_overview.png`, and `pytest -v tests/test_engram_cluster_adapters.py`
- code: src/evaluation/engram_adapters.py, src/evaluation/audit_blt_engram.py, src/evaluation/plot_blt_engram.py, src/evaluation/audit_deepseek_v41_engram.py, src/evaluation/plot_engram_adapter_and_clustering.py, scripts/evaluation/audit_blt_engram.sh, scripts/evaluation/plot_blt_engram.sh, scripts/evaluation/audit_qwen38_flash_next.sh, scripts/evaluation/audit_deepseek_v41_engram.sh, scripts/evaluation/plot_engram_adapter_and_clustering.sh, tests/test_engram_cluster_adapters.py

Every measurement below is copied from the live NVIDIA L4 unified full-split execution (`200` docs/domain, `300` PopQA, `300` MC/task, `504` XWinograd-ZH) and unit test suite.

### 1. Verbatim `third_party/blt` Loading & Memory Engineering (`audit_blt_engram.py`)
- Official `facebook/blt-1b` bundles its own `entropy_model/consolidated.pth` alongside `model.safetensors` (`4.07B` total params: `1.0B` local/global transformer + `6 x 500,002 x 1024 = 3.072B` byte hash n-gram tables for $n \in \{3, 4, 5, 6, 7, 8\}$, `6.14 GB` BF16).
- Loading via `torch.device("meta")` + tensor-by-tensor `safetensors.safe_open` streaming directly to GPU with eager `torch.nn.attention.flex_attention` and `EOS_ID=2` padding fits the full 4.07B model in `9.30 GB` VRAM cleanly (`nan=False`), with batched MC/PopQA scoring across all 6 benchmarks (`HellaSwag Clean`, `Drop`, `AntSpeak`, `ARC-Challenge`, `XWinograd-ZH`, `NevIR`).

### 2. Quantization, Zero-Shot Sparse Routing, and Script-Dependent Order Physics
- **4-bit & 2-bit table compression is virtually lossless at byte level:** On unified splits (`results/blt_1b_engram_audit.json`), `on` (`6.14 GB` BF16) hits `EN=0.803, ZH=1.461, Code=0.662, PopQA=1.498, 6-task=46.0%`. `int4_all` (`1.54 GB`, 4x smaller) adds `+0.002` EN BPB (`0.805`) and matches downstream (`45.9%`). `int2_all` (`0.77 GB`, 8x smaller) adds `+0.012` EN BPB (`0.815`) and slightly exceeds BF16 on 6-task mean (`46.4%`).
- **Cumulative byte n-gram order ablation (`n=3..8`, `1.02 GB` BF16/table) exposes script structure:** Turning off all 6 tables degrades EN BPB from `0.803` to `3.686` and collapses 6-task accuracy by `-14.7 pts` (`46.0% -> 31.3%`). On Chinese (`3 bytes/Hanzi`), just `n<=3` recovers `77%` of the total 6-table gain; on Python Code, `n<=4` recovers `88%`; across domains `n<=6` (`4.10 GB`) recovers `98%–99%`, leaving `n=7,8` (`2.05 GB` = 33% RAM/bandwidth) worth minimal BPB.
- **Structural contrast vs. gated `Qwen4` Engram & `SpaceByte` script collapse:** Because BLT adds all 6 byte hash embeddings without a context gate at Layer 0, zero-shot 25% byte skipping degrades BPB sharply (`2.507` for `fixed_stride_n4_int4` vs `0.803`). On Chinese (no ASCII spaces), `spacebyte` fires on only `3.5%` of stream bytes (`0.57%` on XWinograd-ZH), collapsing below `off`, whereas dynamic entropy/H-Net routing preserves non-spaced byte recall.
- Live L4 CPU->GPU 6-table sparse gather latency (`2048` bytes, 20 CUDA-synced repeats) scales cleanly: `8.31 ms` (`100%`) -> `4.65 ms` (`50%`, `1.79x`) -> `2.66 ms` (`25%`, `3.12x`) -> `1.48 ms` (`12.5%`, `5.62x`). `plot_blt_engram.py` rendered `results/figures/blt_1b_engram_overview.png`.

### 3. Cluster-Ready Multi-Model Adapters (`engram_adapters.py`, `audit_deepseek_v41_engram.py`, `plot_engram_adapter_and_clustering.py`)
- Unified Engram adapters and thin bash launchers (`audit_qwen38_flash_next.sh`, `audit_deepseek_v41_engram.sh`, `plot_engram_adapter_and_clustering.sh`) support `Qwen/Qwen3.8-Flash-Next-FP8` (`device_map=auto` + CPU LUT) and `deepseek-ai/DeepSeek-V4.1-Flash` (dual layers `[1, 14]`), verified by `pytest -v tests/test_engram_cluster_adapters.py` (`5 passed in 9.28s`). Multi-GPU execution of `Qwen3.8-Flash-Next` and `DeepSeek-V4.1-Flash` is deferred to cluster runs outside single-GPU Colab scope.

## official-hnet-engram-training: Live L4 trace of WSD + primal-dual verbatim `goombalab/hnet` unsupervised training on Meta `facebook/blt-1b` and `Qwen/Qwen4-35B-A3B-FP8`
- commit: 0e28197
- source: Colab NVIDIA L4 (`23 GB` VRAM, `53 GiB` RAM) runs of `train_hnet_blt.sh` (`results/blt_1b_official_hnet_training.json`, `results/figures/blt_1b_official_hnet_training.png`) and `train_hnet_engram.sh` (`results/qwen4_official_hnet_training.json`)
- code: src/memory/official_hnet.py, src/evaluation/train_hnet_blt.py, src/evaluation/train_hnet_engram.py, src/evaluation/plot_blt_official_hnet.py, scripts/evaluation/train_hnet_blt.sh, scripts/evaluation/train_hnet_engram.sh, scripts/evaluation/plot_blt_official_hnet.sh, tests/test_official_hnet_engram.py

Every measurement below comes from saved raw JSON outputs; zero LLM backbone weights and zero Engram lookup table weights were modified.

### 1. Verbatim `third_party/hnet` Loader & Pytest Verification (`official_hnet.py`, `test_official_hnet_engram.py`)
- `src/memory/official_hnet.py` imports unmodified `RoutingModule`, `RoutingModuleOutput`, `ChunkLayer`, `DeChunkLayer` (`third_party/hnet/hnet/modules/dc.py`), `STE` / `ste_func` (`hnet/models/hnet.py`), and `load_balancing_loss` (`hnet/utils/train.py`), using Triton `mamba_chunk_scan_combined` when `mamba_ssm` is installed and an exact differentiable PyTorch SSD scan fallback (`pytorch_mamba_chunk_scan_combined`) otherwise.
- `pytest -v tests/test_official_hnet_engram.py tests/test_engram_cluster_adapters.py` passed all `11/11` checks in `22.80s`.

### 2. Rate-Matched WSD + Primal-Dual Unsupervised Training on Meta `facebook/blt-1b` (`results/blt_1b_official_hnet_training.json`)
- Coupling verbatim `RoutingModule` (`2.1M` params, `d_model=1024`) + `ChunkLayer` + `DeChunkLayer` + `ste_func` directly around BLT-1B's 6 byte hash tables (`n=3..8`, INT4 `1.54 GB` = 4x smaller than BF16 `6.14 GB`) trains end-to-end via next-byte cross-entropy plus `official_load_balancing_loss` (`600` WSD steps `10%/70%/20%`, 800 disjoint docs `90/10` train/val, primal-dual ratio ascent with $\pm 0.03$ rate-band checkpoint selection, 0% backbone/table weights updated), plus zero-training INT2 (`0.77 GB`) transfer:
  - `brm_n2_multi_int4` (`1.54 GB`, `rEN=0.523`): `EN=1.296`, `ZH=3.096`, `Code=1.032`, `PopQA=2.840`, `6-Task=40.7%` — beats rate-matched `fixed_stride_n2_int4` (`1.54 GB`, `r=0.500`, `EN=1.676`, `Code=1.404`, `39.2%`) by `-0.380` EN BPB and `+1.5 pp`.
  - `brm_n2_multi_int2` (zero-training 2-bit transfer, `0.77 GB` = 8x RAM cut, `rEN=0.523`): `EN=1.315`, `Code=1.060`, `PopQA=2.536`, `6-Task=40.3%` — strictly Pareto-dominates `fixed_stride_n2_int4` (`1.54 GB`, `39.2%`) at half the RAM.
  - `brm_n4_multi_int2` (zero-training, `0.77 GB`, `rEN=0.274`): `EN=2.430`, `Code=1.540`, `PopQA=3.447`, `6-Task=32.8%` vs `fixed_stride_n4_int4` (`1.54 GB`, `EN=2.507`, `Code=2.022`, `31.7%`).
  - `brm_n4_en_only_int4` (`1.54 GB`, `rEN=0.273`): `EN=2.220`, `PopQA=2.939`, `6-Task=34.7%`, but starves Chinese (`ZH=4.077`, worse than `off=4.027`), confirming multilingual routing data is essential for non-spaced UTF-8 scripts.
  - Because BLT's frozen Layer-0 byte tables lack context gating, sparse 25% byte routing hits an additive leakage floor (`32.8%–34.7%` vs `46.0%` dense).

### 3. Rate-Matched WSD + Primal-Dual Unsupervised Training on `Qwen/Qwen4-35B-A3B-FP8` (`results/qwen4_official_hnet_training.json`, `2112.5s`)
- Caching 800 disjoint multilingual documents' Layer-2 dense teacher outputs (`90/10` train/val, `50/25/25` EN/ZH/Code, `256` tokens) trains `RoutingModule` (`8.4M` params, `3x` LR) + Layer-2 PLE projections (`21.0M` params, `1x` LR; `29.4M` total, `0%` backbone weights updated) via 1,200 WSD steps (`10%/70%/20%`, AdamW $\beta_1=0.9, \beta_2=0.95$) + exponential primal-dual ratio ascent ($\pm 0.03$ rate band around $1/N$, INT4 `10.24 GB`):
  - `brm_n4_int4` (Pre-Gate EMA, `router+engram`, multilingual): `best_step=300`, `best_val_loss=0.04495` at `best_val_rate=0.2759` (training recon `0.1251 -> 0.0533`).
  - `brm_n4_en_only_int4` (Pre-Gate EMA, EN-only): `best_step=600`, `best_val_loss=0.04203` at `best_val_rate=0.2796` (on EN val).
  - `brm_n4_postgate_int4` (Post-Gate EMA ablation, `router+engram`, multilingual): `best_step=400`, `best_val_loss=0.05306` (`+18.0%` worse val MSE than Pre-Gate `0.04495`) at `best_val_rate=0.2677`.
  - `fixed_stride_n4_engram_int4` (trained PLE projections on fixed stride, `21.0M` params): `best_step=1000`, `best_val_loss=0.05864` (`+30.5%` worse val MSE than Pre-Gate BRM) at `best_val_rate=0.2515`.
  - `brm_n4_router_only_int4` (Pre-Gate EMA, `8.4M` router only, unchanged PLE projections): `best_step=900`, `best_val_loss=0.06199` (`+37.9%` worse val MSE) at `best_val_rate=0.2747`.
  - Plus `brm_n2_int4` (`N=2`, Pre-Gate EMA, `router+engram`, multilingual) trained under the same WSD + primal-dual recipe.

## qwen4-reviewer-and-mechanistic-suite: Live L4 trace of unified 16-mode Qwen4 reviewer suite and dual-model mechanistic linguistic audit
- commit: 0e28197
- source: Colab NVIDIA L4 (`23 GB` VRAM, `53 GiB` RAM, `GPU_LAYERS=20..21`, `CPU_LAYERS=19..20`, `BATCH_SIZE=16`, chunked `lm_head` 256 tokens) runs of `analyze_hnet_routing.sh` (`results/qwen4_hnet_mechanistic.json`, `results/blt_1b_hnet_mechanistic.json`, `results/figures/qwen4_hnet_mechanistic.png`, `results/figures/blt_1b_hnet_mechanistic.png`) and `audit_qwen4_reviewer_suite.sh` (`results/qwen4_reviewer_suite.json`)
- code: src/evaluation/qwen4_router_ops.py, src/evaluation/audit_qwen4_reviewer_suite.py, src/evaluation/plot_qwen4_reviewer_suite.py, src/evaluation/analyze_hnet_routing.py, src/evaluation/plot_hnet_mechanistic.py, scripts/evaluation/audit_qwen4_reviewer_suite.sh, scripts/evaluation/plot_qwen4_reviewer_suite.sh, scripts/evaluation/analyze_hnet_routing.sh

Every measurement below is copied directly from `results/qwen4_reviewer_suite.json`, `results/qwen4_hnet_mechanistic.json`, and `results/blt_1b_hnet_mechanistic.json`.

### 1. Unified 16-Mode Qwen4-35B-A3B Reviewer Suite (`audit_qwen4_reviewer_suite.py`, `qwen4_router_ops.py`)
- Splits: `96` docs/domain (EN, ZH, Code, Math), `160` PopQA, `120` items/MC task (`HellaSwag Clean`, `Drop`, `AntSpeak`, `ARC-Challenge`, `NevIR`) + `160` `XWinograd-ZH`, `160` PAWS & WiC pairs, and `120` 5-corruption stability pairs. Chunked 256-token `_batch_ce_sums()` cut downstream time `1.69x` (`27.8 -> 16.3 min/mode`, zero OOM).
- **Dense & Storage-Only Baselines (`100%` gathers):**
  - `on` (`20.48 GB`): `EN=0.711, ZH=1.078, Code=0.655, Math=0.408, PopQA=1.761, 6-Task=59.6%` (`HS 70.8 / Drop 63.3 / Ant 60.0 / ARC 62.5 / ZH 80.0 / NevIR 20.8`), `L20 Aniso=0.764 / Drift=0.000 / Stab=0.609 (Ant 0.564)`, `PAWS=65.6% (+0.028b) / WiC=64.4%`.
  - `off` (`0.00 GB`): `EN=1.414, ZH=1.864, Code=1.517, Math=1.348, PopQA=1.975, 6-Task=42.5%`, `L20 Aniso=0.902 / Drift=0.550 / Stab=0.341 (Ant 0.147)`, `PAWS=59.4% (-0.005b) / WiC=65.0%`.
  - `int4_all` (`10.24 GB`, `60.0%`), `int2_all` (`5.12 GB`, `60.3%`), `gaterq_mixed_25` (`20.48 GB`, `59.9%`) match or beat FP8 accuracy at `100%` lookups.
- **Boundary-Routed Memory (`BRM`) & Controls:**
  - `brm_n2_int4` (`10.24 GB`, `rEN=0.501`): `EN=0.728 (97.6% ret.), ZH=1.109, Code=0.679, Math=0.572, PopQA=1.527, 6-Task=59.4% (98.8% gap ret., +2.2 pp vs fixed_stride_n2 57.2%)`, `L20 Aniso=0.760 / Drift=0.071 / Stab=0.599 (Ant 0.544)`, `PAWS=66.9% (+0.038b) / WiC=61.9%`.
  - `brm_n4_int4` (`10.24 GB`, `rEN=0.239`, `rZH=0.417`, `rCode=0.050` [`20x` cut], `rMath=0.105` [`9.5x`], `20.3%` 4-domain mean): `EN=0.744 (95.3% ret.), ZH=1.127, Code=0.734, Math=0.642, PopQA=1.647, 6-Task=58.3% (92.4% gap ret., +1.1 pp ABOVE 50%-lookup fixed_stride_n2 57.2%, +3.8 pp vs fixed_stride_n4 54.5%, +4.1 pp vs brm_n4_postgate_int4 54.2%)`, `L20 Aniso=0.747 / Drift=0.177 (-29% vs stride 0.251) / Stab=0.558 (Ant 0.475 vs stride 0.393)`, `PAWS=66.2% (+0.037b) / WiC=70.6% (+6.2 pp vs dense)`.
  - `brm_n4_int2` (zero-training INT2 transfer, `5.12 GB` = `4x` RAM cut, `rEN=0.239`): `EN=0.746 (+0.002 vs INT4), ZH=1.129, Code=0.740, Math=0.642, PopQA=1.646, 6-Task=55.1%` — strictly Pareto-dominates `fixed_stride_n4_ffill_int4` (`10.24 GB`, `54.5%`) and `brm_n4_postgate_int4` (`10.24 GB`, `54.2%`) at half RAM.
  - Causal ablations (`rEN=0.239`): `brm_n4_postgate_int4` (`EN=0.757, Code=1.091, 6-Task=54.2%`), `brm_n4_ffill_int4` (`EN=0.777, Code=0.910`), `brm_n4_hardzero_int4` (`EN=1.112, Code=1.349, L20 Stab=0.344, Ant=0.107`), `hnet_zero_n4` (`EN=0.880, PopQA=2.159`), `gate_oracle_n4` (`EN=0.946, PopQA=2.882`).
  - Live Qwen4 CPU sparse-gather scaling (`2,560` tokens, `20.48 GB` FP8 table, 20 CUDA-synced repeats): `8.82 ms` (`100%`) -> `4.28 ms` (`50%`, `2.06x`) -> `2.19 ms` (`25%`, `4.04x`) -> `1.21 ms` (`12.5%`, `7.32x`).

### 2. Dual-Model Mechanistic Linguistic Audit (`analyze_hnet_routing.py`, `plot_hnet_mechanistic.py`)
- **Qwen4 Unsupervised Router-Gate Alignment (`results/qwen4_hnet_mechanistic.json`):** Trained with zero gate supervision, `brm_n4` lifts top-25% native gate AUROC from zero-shot `0.621 -> 0.915` EN (`rho=0.829`), `0.502 -> 0.854` ZH, `0.773 -> 0.936` Code, `0.809 -> 0.925` Math, and heals the `AntSpeak` inversion (`rho -0.366 -> +0.727`, AUROC `0.377 -> 0.814`).
- **Pre-Gate EMA Causal Veto:** Carried non-boundary gates drop `-58%` to `-87%` below dense (EN `0.0258 -> 0.0080`, ZH `0.0562 -> 0.0238`, Code `0.1300 -> 0.0169`, Math `0.1011 -> 0.0211`), while routing targets PopQA subject entities (`2.21x` enrichment vs `0.54x` boilerplate, `0.05x` stopwords, `0.00x` punctuation) and produces positive concept-clustering gaps (`+0.036` EN, `+0.103` Code, `+0.110` Math vs `-0.001..-0.010` fixed stride).
- **BLT-1B Byte-Level Policy Discovery (`results/blt_1b_hnet_mechanistic.json`):** At `N=2`, multilingual BRM suppresses whitespace (`0.01x`), enriches word starts (`1.53x`) and word-internal bytes (`1.27x`); at `N=4`, it switches to word-start / entity-start anchors (`2.95x` EN, `3.25x` PopQA entities, `0.01x` whitespace), and on 3-byte UTF-8 Chinese aligns chunks to `3.41 B` (`~1` Hanzi), skipping shared lead bytes (`0.00x`) for disambiguating continuation bytes (`1.56x`). Both mechanistic figures (`results/figures/qwen4_hnet_mechanistic.png`, `results/figures/blt_1b_hnet_mechanistic.png`) rendered cleanly via `plot_hnet_mechanistic.py`.
