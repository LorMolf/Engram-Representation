# evaluation: walkthroughs

## l4-baselines-and-repr-audit: Live L4 trace of baselines, bridge, efficiency profiler, and 3-model representation audit
- commit: d945a90
- source: Colab NVIDIA L4 run of `02_baseline_evals.ipynb`..`05_representation_metrics_and_plots.ipynb`, `.cache/runs/efficiency_profile.json`, `.cache/runs/repr_audit/representation_audit.json`
- code: src/memory/hnet_engram_bridge.py, src/evaluation/profile_efficiency.py, src/evaluation/analyze_representations.py, src/evaluation/plot_diagnostics.py, scripts/evaluation/profile_efficiency.sh, scripts/evaluation/analyze_representations.sh, scripts/evaluation/plot_diagnostics.sh, tests/test_bridge_and_data.py

Every value below is copied from the live NVIDIA L4 (23 GB VRAM) execution.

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

## blt-1b-engram-audit: Live T4 trace of official Meta `facebook/blt-1b` 6-order byte hash n-gram Engram audit
- commit: 6558e62
- source: Colab NVIDIA T4 (`15.36 GB` VRAM, CC 7.5, FP16) run of `audit_blt_engram.sh` and `plot_blt_engram.sh`, `.cache/runs/blt_1b_engram/blt_engram_audit.json`
- code: src/evaluation/engram_adapters.py, src/evaluation/audit_blt_engram.py, src/evaluation/plot_blt_engram.py, scripts/evaluation/audit_blt_engram.sh, scripts/evaluation/plot_blt_engram.sh, tests/test_engram_cluster_adapters.py

Every measurement below is copied from the live T4 execution (`MAX_MC=100 MAX_POPQA=128 BATCH_SIZE=4`, wall time `2109.6s`).

### 1. Verbatim `third_party/blt` Loading & Memory Engineering (`audit_blt_engram.py`)
- Official `facebook/blt-1b` bundles its own `entropy_model/consolidated.pth` alongside `model.safetensors` (`4.07B` total params: `1.0B` local/global transformer + `6 x 500,002 x 1024 = 3.072B` byte hash n-gram tables for $n \in \{3, 4, 5, 6, 7, 8\}$, `6.14 GB` BF16).
- Loading via `torch.device("meta")` + tensor-by-tensor `safetensors.safe_open` streaming directly to GPU with eager `torch.nn.attention.flex_attention` and `EOS_ID=2` padding (avoiding `PAD_ID=-1` out-of-bounds embedding asserts) fits the full 4.07B model in `9.30 GB` VRAM in `38.4s` (`nan=False`, smoke `BPB=1.2208`).

### 2. Quantization, Zero-Shot Sparse Routing, and Script-Dependent Order Physics
- **4-bit & 2-bit table compression is virtually lossless at byte level:** `int4_all` (`1.54 GB` RAM = 4x smaller) adds `+0.0020` EN BPB (`0.8209 -> 0.8229`), `+0.0046` ZH BPB (`1.5132 -> 1.5178`), `+0.0010` Code BPB (`0.6519 -> 0.6529`), and matches full BF16 downstream accuracy to 3 decimals (`49.2%` vs `49.2%`, lifting `ARC-Challenge` from `39.0%` to `40.0%`). Even `int2_all` (`0.77 GB` = 8x smaller) adds only `+0.0144` EN BPB (`0.8353`) and slightly beats full BF16 on GSM8K (`0.8511` vs `0.8529`).
- **Cumulative byte n-gram order ablation (`n=3..8`, `1.02 GB` BF16/table) exposes script structure:** Turning off all 6 tables degrades EN BPB from `0.815` to `3.800` and collapses 5-task downstream accuracy by `-16.8 pts` (`49.2% -> 32.4%`, `ARC: 39% -> 16%`). On Chinese (`3 bytes/Hanzi`), just `n<=3` recovers `76.2%` of the total 6-table gain (`4.212 -> 2.155`); on Python Code, `n<=4` recovers `89.8%` (`3.233 -> 0.915`); across all 3 domains `n<=6` (`4.10 GB`) recovers `97.7%–99.4%`, leaving `n=7,8` (`2.05 GB` = 33% RAM/bandwidth) worth only `0.017–0.069 BPB`.
- **Structural contrast vs. gated `Qwen4` Engram & `SpaceByte` script collapse:** Because BLT adds all 6 byte hash embeddings without a context gate at Layer 0, zero-shot 25% byte skipping degrades BPB sharply (`2.56–2.92` vs `0.82`), though forward-fill still rescues `-0.49` to `-0.68` BPB over hard zeroing. On Chinese (no ASCII spaces), `spacebyte` fires on only `3.5%` of stream bytes (`0.57%` on XWinograd-ZH), collapsing to `4.25` BPB / `51.0%` accuracy (worse than `off` `4.21` BPB), whereas dynamic `blt_patch_ema_int4` holds `2.59` BPB and `59.0%` XWinograd-ZH (`98.3%` of full `60.0%`).
- Live CPU->GPU 6-table gather latency (`2048` bytes) scales nearly linearly: `21.06 ms` (`100%`, `12.0 KB/B`) -> `10.58 ms` (`50%`, `1.99x`) -> `5.89 ms` (`25%`, `3.58x`) -> `3.05 ms` (`12.5%`, `6.90x`). `plot_blt_engram.py` rendered and saved `.cache/runs/figures/blt_1b_engram_overview.png` (visually verified).

## official-hnet-engram-training: Live T4/L4 trace of verbatim `goombalab/hnet` unsupervised training on Meta `facebook/blt-1b` and partial `Qwen/Qwen4-35B-A3B-FP8`
- commit: 6558e62
- source: Colab NVIDIA T4 (`15.36 GB` VRAM) runs of `train_hnet_blt.sh` (`results/blt_1b_official_hnet_training.json`, `results/blt_1b_multilingual_hnet_training.json`) and Colab NVIDIA L4 (`23 GB` VRAM, `52 GiB` RAM) partial run of `train_hnet_engram.sh` (`.cache/runs/qwen4_hnet/official_hnet_engram_training.json`)
- code: src/memory/official_hnet.py, src/evaluation/train_hnet_blt.py, src/evaluation/train_hnet_engram.py, src/evaluation/plot_blt_official_hnet.py, scripts/evaluation/train_hnet_blt.sh, scripts/evaluation/train_hnet_engram.sh, scripts/evaluation/plot_blt_official_hnet.sh, tests/test_official_hnet_engram.py

Every measurement below comes from saved raw JSON outputs; zero LLM backbone weights and zero Engram lookup table weights were modified.

### 1. Verbatim `third_party/hnet` Loader & Pytest Verification (`official_hnet.py`, `test_official_hnet_engram.py`)
- `src/memory/official_hnet.py` imports unmodified `RoutingModule`, `RoutingModuleOutput`, `ChunkLayer`, `DeChunkLayer` (`third_party/hnet/hnet/modules/dc.py`), `STE` / `ste_func` (`hnet/models/hnet.py`), and `load_balancing_loss` (`hnet/utils/train.py`), using Triton `mamba_chunk_scan_combined` when `mamba_ssm` is installed and an exact differentiable PyTorch SSD scan fallback (`pytorch_mamba_chunk_scan_combined`) otherwise.
- `pytest -v tests/test_official_hnet_engram.py tests/test_engram_cluster_adapters.py` passed all `11/11` checks in `22.80s` (verified exact `DeChunkLayer` EMA match + non-zero boundary gradients, anisotropic ratio lift to ~25%, frozen-backbone LM training with gradient checkpointing, and `OfficialHNetBLTEngram` sparse byte gradients).

### 2. End-to-End Unsupervised `L_LM + alpha * L_ratio` on Frozen Meta `facebook/blt-1b` (NVIDIA T4)
- Coupling verbatim `RoutingModule` (`2.1M` params, `d_model=1024`) + `ChunkLayer` + `DeChunkLayer` + `ste_func` directly around BLT-1B's 6 byte hash tables (`n=3..8`, INT4 `1.54 GB` = 4x smaller than BF16 `6.14 GB`) trains end-to-end via next-byte cross-entropy plus `official_load_balancing_loss` (`240` steps, `batch_size=4`, `lr=1e-3`, 0 backbone/table weights updated).
- Because BLT's frozen Layer-0 byte tables are un-gated, skipping a byte costs ~2.0 nats of LM loss, so sweeping `alpha in {0.5, 2.0}` traces the rate-distortion frontier (`results/blt_1b_official_hnet_training.json`, `1570.2s`):
  - `hnet_n2_a05_int4` (`r=0.744 EN / 0.865 ZH / 0.543 Code / 0.630 Math`, INT4 `1.54 GB`) reaches `48.0%` 5-task accuracy vs `48.4%` full BF16 ON (`99.2%` retention, lifting `ARC-Challenge` from `38%` to `42%`) while cutting table RAM 4x and cutting Code lookups `45.7%`.
  - `hnet_n4_a05_int4` (`r=0.520`, `EN=1.5352`, `Code=1.2664`, `Math=1.2888`) beats `fixed_stride_n2_int4` (`r=0.500`, `EN=1.7662`, `Code=1.4231`, `Math=1.4608`), and `hnet_n4_a20_int4` (`r=0.347`, `EN=1.9077`, `Code=1.3885`, `5-task=38.0%`) beats `fixed_stride_n4_int4` (`r=0.250`, `EN=2.5972`, `Code=2.0193`, `5-task=35.8%`).
- **Byte-level multilingual control (`results/blt_1b_multilingual_hnet_training.json`, `720.3s`, `50% EN / 25% ZH / 25% Code`):** English-only ASCII training starved multi-byte UTF-8 Chinese (`r=0.124`, `ZH=4.1212`). Training the exact same 2.1M `RoutingModule` on 50/25/25 unlabeled bytes lifts Chinese lookup rate `2.6x` (`0.124 -> 0.317` at `alpha=2.0`), lowers ZH BPB `-0.627` (`4.1212 -> 3.4946`, beating `fixed_stride_n4_int4` `3.5348`), beats `fixed_stride_n4_int4` on Code by `-0.674` BPB at identical `0.250` rate (`1.3458` vs `2.0193`), and lets `hnet_multilingual_n4_a05_int4` (`43.2%`, `EN=1.4012`, `Code=1.0223`) beat `fixed_stride_n2_int4` (`42.0%`, `EN=1.7662`, `Code=1.4231`) across both BPB and 5-task accuracy.

### 3. Partial Live L4 Run on Official `Qwen/Qwen4-35B-A3B-FP8` (`OBJECTIVE=layer_recon`, Router Only)
- On L4 (`GPU_LAYERS=18 CPU_LAYERS=22`, `18.46 GB` VRAM, 0 disk offload), early-exit Layer-2 teacher capture takes `3.18s` for 320 docs, and training ONLY the 8.4M official `RoutingModule` (`train_scope=router`, 0 PLE & 0 backbone weights updated, INT4 `10.24 GB`) converged from `recon_loss 0.1817 -> 0.0683` and `rate 0.0063 -> 0.2976` (`.cache/runs/qwen4_hnet/official_hnet_engram_training.json`).
- Evaluated on held-out streams (`MAX_MC=100, MAX_POPQA=128`), `hnet_n4_router_int4` (`rate=0.290`) achieved `FineWeb EN = 0.7989` vs `0.7052` ON and `1.4309` OFF (`87.1%` gain retained vs `33.5%` zero-shot `hnet_top25`), zero-shot `Chinese ZH = 1.4331` (`r=0.170`), `Python Code = 0.7792` (`r=0.203`), `GSM8K Math = 0.8424` (`r=0.226`), 6-task accuracy `51.0%` (vs `60.0%` ON / `40.7%` OFF; `ARC 48%`, `NevIR 18%`), and Noisy HellaSwag L20 stability `0.3946` (vs `0.3356` OFF).
- Emergent chunks form natural multi-word phrases (`[The Independent Jane] | [\nFor all] | [ the love] | [, romance] | [ and scandal] | [ in Jane Austen] | [’s books]`), while raw Layer-0 `within_chunk_adj_cosine` (`0.665`) sits slightly below `across_chunk_adj_cosine` (`0.694`, gap `-0.030`), showing the learned router aligns boundaries with downstream Engram reconstruction transitions rather than raw Layer-0 cosine similarity alone. Remaining Qwen4 variants (`N=2`, fixed-stride controls, `router+engram`) and `audit_qwen4_reviewer_suite.sh` remain queued once local disk (>5 GB free) and GPU capacity are available.
