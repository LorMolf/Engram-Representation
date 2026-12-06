# evaluation: walkthroughs

## l4-baselines-and-repr-audit: Live L4 trace of baselines, bridge, efficiency profiler, and 3-model representation audit
- commit: 0072ffd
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
