# Baseline Verification, Efficiency Profile & Representation Diagnostics (NVIDIA L4)

All five tracked Colab notebooks (`01_setup_and_data.ipynb` → `05_representation_metrics_and_plots.ipynb`) were executed and verified end-to-end on a headless **NVIDIA L4 (23 GB VRAM)** via `colab-cli` MCP.

---

## 1. Setup, Baselines, Model Loading & Bugs Caught Live

| Component | Live L4 Result | Notes / Bugs Caught & Fixed |
| :--- | :--- | :--- |
| **Pinned Upstream Repos (`core` + `eval`)** | **12 / 12 cloned verbatim** (`hnet`, `blt`, `bolmo-core`, `ConceptMoE`, `Engram`, `information_flow`, `Tokens2Words`, `footprints`, `id-llm-abstraction`, `TokSuite`, `CUTE`, `sentence-smith`) | Caught a bash built-in collision (`GROUPS` is read-only in bash and evaluated to root GID `0`); renamed to `BASELINE_GROUPS` and added cached-commit skip so reruns finish in `<0.2s`. |
| **Byte-Matched Data (`prepare-byte-matched-data`)** | **1,027 FineWeb-Edu docs = 5,002,237 UTF-8 bytes** + **500 rows each** for `WiC`, `PAWS`, `NevIR`, `PopQA`, and `Noisy HellaSwag` (5 BLT/H-Net corruptions) | Zero loader errors; exact UTF-8 byte counts logged in `.cache/data/manifest.json`. |
| **Verbatim Upstream `ConceptMoE_demo.py`** | **Passed on CUDA** (`logits: [1, 1024, 32000]`, `aux_loss = 1.0001`) | Runs unmodified from `third_party/ConceptMoE/`. |
| **H-Net-Gated Engram Bridge (`pytest -v`)** | **3 / 3 passed in 4.00 s** (`all=1.000`, `hnet_boundary=0.493`, `fixed_stride=0.261`, `spacebyte=0.145`, `circular_shift=0.493` exact rate match) | Caught an in-place slice mutation in upstream `ConceptMoE_demo.DechunkModule`'s no-`mamba_ssm` fallback that crashed `.backward()`. Added out-of-place `dechunk_ema_autograd` in our bridge without modifying `third_party/ConceptMoE`. |
| **`allenai/OLMo-2-0425-1B` (Token BPE)** | **Loaded cleanly in `bfloat16`** — 16 layers, hidden=2048, vocab=100,352, **2.98 GB peak VRAM** | Full layer-by-layer audit completed. |
| **`Qwen/Qwen3-0.6B` (Token BPE)** | **Loaded cleanly in `bfloat16`** — 28 layers, hidden=1024, vocab=151,936, **1.21 GB peak VRAM** | Full layer-by-layer audit completed. |
| **`google/byt5-small` (UTF-8 Byte)** | **Loaded cleanly in `bfloat16`** — 12 encoder layers, vocab=384 raw bytes | Full layer-by-layer audit completed (first real token-vs-byte baseline comparison). |
| **`allenai/Bolmo-1B` (OLMo-2 Byte Twin)** | Open (`gated=False`); weights loaded with `xlstm` | Remote `modeling_bolmo.py` calls `create_causal_mask(...)` without `transformers` v5's new `cache` parameter → needs a dedicated `transformers<5` `uv` env when we run the exact OLMo-2 vs. Bolmo twin study. |
| **`cartesia-ai/hnet_1stage_L` & `Qwen/Qwen4-35B-A3B`** | Both open (`gated=False`) on HuggingFace | Verified reachable; `facebook/blt-1b` is `gated=manual` (requires HF license click + `HF_TOKEN`). |

---

## 2. Diagnostic Plots & What They Reveal

### Plot 1 — Layer-by-Layer Depth Geometry (TwoNN ID, Effective Rank, Anisotropy)

![Depth Geometry](figures/plot_depth_geometry.png)

**Key features & issues observed:**
- **Severe rank collapse / attention-sink outlier in `Qwen3-0.6B` starting at Layer 3 (`l/L = 0.11`):** Effective Rank plunges from **117 → 3.11** and raw cosine Anisotropy spikes to **0.9999** across layers 3–16 before recovering near the output layer. This indicates massive-activation sink dimensions dominating naive mean-pooling.
- **Clean manifold structure in `OLMo-2-0425-1B`:** Effective Rank stays high (**113.7–125**) across all 16 layers, and real text (`TwoNN ID = 6.0–8.3`) separates sharply from word-shuffled text (`ID = 20–31`).
- **Two-stage geometry in byte-level `byt5-small`:** Effective Rank climbs from **26.5 → 103.6** by mid-depth (`l/L = 0.50`), resets at Layer 7 (`48.0`), and climbs back to **113.3** — reflecting early byte-to-morpheme composition followed by higher-level contextualization.

---

### Plot 2 — Semantic vs. Surface Probing (`PAWS` & `WiC`, Accuracy + V-Info Gain Over Layer 0)

![Semantic Probing](figures/plot_semantic_probing.png)

**Key features & issues observed:**
- **`Qwen3-0.6B`'s Layer-3 rank collapse directly kills its mean-pooled linear probes:** Accuracy flatlines at ~54% (PAWS) and ~52% (WiC) with near-zero or negative V-info gain over Layer 0 — showing immediately that **BOS/sink-stripped pooling or last-token pooling** is required when probing Qwen3-family models.
- **`OLMo-2-0425-1B` builds syntactic/paraphrase separation late (`l/L = 0.75–0.90`):** Reaches **60.0% PAWS** (`+0.0361 bits` V-info gain at L14) and **59.3% WiC** (`+0.0298 bits` at L14).
- **Byte-level `byt5-small` achieves the largest contextual disambiguation gain:** Peaks at **`+0.0718 bits` V-info gain on WiC** (L8) and **`+0.0389 bits` on PAWS** (L11), starting from a weak raw-byte Layer 0 (`45.3%` WiC).

---

### Plot 3 — Character-Level Perturbation Invariance (`Noisy HellaSwag`, 5 BLT/H-Net Corruptions)

![Perturbation Invariance](figures/plot_perturbation_invariance.png)

**Key features & issues observed:**
- **BPE catastrophic fragility on `OLMo-2-0425-1B`:** `antspeak` (`"A   M A N   I S ..."`) shatters every subword merge, dropping clean-vs-noisy cosine similarity to **`0.04–0.09` across all 16 layers** (`randomcase` also stays low at `0.14–0.34`).
- **Byte-level robustness in `byt5-small`:** Retains **`0.861` (L0) / `0.64` (L7)** similarity even under `antspeak` (**7× higher** than `OLMo-2`) and maintains `0.55–0.88` mean stability across all five corruptions.
- **Why Plot 1 + Plot 3 must be read together:** `Qwen3-0.6B` jumps from `0.04` to `0.825` on `antspeak` at Layer 3 — not because of genuine invariance, but because of the `0.9999` cone collapse caught in Plot 1.

---

### Plot 4 — Global vs. Local Cross-Model Alignment (`OLMo-2-0425-1B` Token vs. `byt5-small` Byte)

![Global vs Local Alignment](figures/plot_global_vs_local_alignment.png)

**Key finding (empirically confirms our literature grounding):**
- Global linear metrics look moderately strong across token vs. byte representations (**Orthogonal Procrustes mean `0.564`, max `0.807`**; **Linear CKA mean `0.366`, max `0.610`**).
- Yet **Local Mutual k-NN (`k=10`) is low everywhere (mean `0.226`, max `0.323`)**, proving that global alignment hides substantial local neighborhood divergence between subword BPE and UTF-8 byte spaces.

---

### Plot 5 — Token vs. Byte Table RAM & Lookup Bandwidth Pareto

![RAM vs Lookup Bandwidth Pareto](figures/plot_ram_bandwidth_pareto.png)

| Variant | Granularity | Routing | Table RAM (GB) | Bits | Lookup Rate | KB / UTF-8 Byte | Realized Step (ms) | UTF-8 KB/s |
| :--- | :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `token_engram_all_bf16` | token | `all` | 0.0336 | 16 | 1.000 | 0.0547 | 0.81 | 11,289.8 |
| `token_engram_fixed_stride_int4` | token | `fixed_stride` | 0.0021 | 4 | 0.250 | 0.0017 | 7.86 | 1,162.8 |
| `token_hnet_gated_int4` | token | `hnet_boundary` | 0.0021 | 4 | 0.506 | 0.0035 | 64.25 | 142.3 |
| `byte_all_bf16` | byte | `all` | 0.0336 | 16 | 1.000 | 0.2500 | 1.78 | 5,144.3 |
| `byte_spacebyte_int4` | byte | `spacebyte` | 0.0021 | 4 | 0.189 | 0.0059 | 32.42 | 282.0 |
| `byte_hnet_gated_int4` | byte | `hnet_boundary` | 0.0021 | 4 | 0.526 | 0.0165 | 288.41 | 31.7 |

**Key systems finding:**
- **Analytical compression works as derived:** **16× smaller table RAM** (`0.0336 → 0.0021 GB` at prototype width) and **15.8×–32.0× less lookup I/O per UTF-8 byte** on token models (**15.2×–42.4× less** on byte models).
- **Real GPU kernel bottleneck caught immediately:** Without `mamba_ssm`'s fused Triton parallel scan, our sequential Python EMA loop (`dechunk_ema_autograd`) and `forward_fill_sparse` slow `byte_hnet_gated_int4` to **288.4 ms** vs. **1.78 ms** for `byte_all_bf16`. Vectorizing `forward_fill_sparse` (`cumsum` + `gather`) and using Triton `mamba_chunk_scan_combined` (or associative parallel scan) is required to turn analytical bandwidth savings into wall-clock GPU speedup.

---

## 3. Recommended Next Experiments

1. **Fix the two diagnostic & systems bottlenecks uncovered today:**
   - Add **sink-free / BOS-excluded mean pooling** (and last-token pooling) to `analyze_representations.py` so `Qwen3-0.6B`'s Layer-3 sink outlier doesn't swamp its probes and cosine stability.
   - Vectorize `forward_fill_sparse` (`cumsum` + `gather`) and benchmark `mamba_chunk_scan_combined` on Colab L4 so sparse H-Net boundary lookups beat dense lookups in **wall-clock ms**, not only analytical KB/byte.
2. **Add the exact matched token-vs-byte twin (`allenai/Bolmo-1B` in a `transformers<5` `uv` venv) + `cartesia-ai/hnet_1stage_L`** onto the same 5 plots.
3. **Train / retrofit the H-Net boundary router + compact Engram table on `OLMo-2-0425-1B` and `Bolmo-1B`**, comparing `hnet_boundary` directly against `fixed_stride`, `spacebyte`, and `circular_shift` on PopQA, PAWS, WiC, and Noisy HellaSwag.
