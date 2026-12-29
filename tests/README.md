# Tests (`tests/`)

| Test File | Purpose |
| :--- | :--- |
| `tests/test_bridge_and_data.py` | Verifies verbatim upstream `Engram` + `ConceptMoE` bridge forward/backward, circular-shift & SpaceByte controls, RAM/bandwidth compounding, and Noisy HellaSwag perturbations. |
| `tests/test_engram_cluster_adapters.py` | Verifies `Qwen3.8-Flash-Next` 48-layer multi-GPU CPU-LUT device map, `DeepSeek-V4.1` dual-layer `(1, 14)` delta/ablation hooks, `BLT` 6-order byte hash controller (`blt_patch`, `spacebyte`, `EMA+INT4`), H-Net concept-clustering coherence gap, and `layer_recon` official H-Net training. |
| `tests/test_official_hnet_engram.py` | Verifies verbatim `third_party/hnet` imports (`RoutingModule`, `ChunkLayer`, `DeChunkLayer`, `STE`, `load_balancing_loss`), exact EMA recurrence & gradients, anisotropic ratio-loss convergence, and end-to-end frozen-backbone unsupervised `L_LM + 0.03 * L_ratio` training with gradient checkpointing. |
| `tests/test_semiotic_metrics.py` | Verifies peer-reviewed ACL semiotic metrics (IsoScore, hubness skewness, cosine Silhouette/Davies-Bouldin/k-NN purity, Ethayarajh WiC sense separation, MAGPIE paired MWEs, FLORES CSLS/Mutual k-NN). |
| `tests/test_form_meaning_audit.py` | Verifies batch-roll resampling, count-matched uniform masks, explicit reviewer-suite checkpoint loading, discontinuous MAGPIE span alignment, and 10k cluster-bootstrap / Holm tests. |
| `tests/test_acl_benchmark_suite.py` | Verifies anti-trap invariants across PopQA stratification, XWinograd-ZH 483/504 filtering, BLiMP deduplication, ARC variable choices, balanced Noisy HellaSwag, unambiguous Few-NERD, dual PopQA EM/first-line scoring, and conditional gap retention. |
| `tests/test_acl_qwen4_integration.py` | Verifies Qwen4 frozen ACL scorers (`_row_ce_sum`, `_batch_ce_sums`), real `Qwen4FormMeaningCollector` early-stop hooks, and trained Post-Gate / adapted fixed-stride mode configuration. |
| `tests/test_ruler_kv_step_parity.py` | Verifies batched `step_dechunk_layer` (`B >= 2`), 2-token cached n-gram hashing (`state_idx=2`), KV-cached stepwise `RoutingModule.step()` parity against `use_cache=False`, bit-exact `quantize_on_gather`, and RULER MQ-NIAH generation/scoring. |
| `tests/test_qwen38_nf4_experts.py` | Verifies `PackedNF4Experts` accuracy and decode-vs-prefill parity, direct-slice `FP8EmbeddingTable` shard ingestion and flat `.bin` round-trip, 48-layer device mapping, dynamic `head_bytes=160` CPU lookup profiling, and dynamic `L24`/`L44` stats keys. |
| `tests/test_blt7b_axis_repr.py` | Verifies `ensure_blt_rope_capacity`, single-pass `" A".." D"` BLT MC equivalence to 2-byte continuation NLL, `extend_blt_patch_lengths` + incremental PopQA byte decode, and Pass-C multi-stage BLT representation/bootstrap outputs. |

Run:
```bash
PYTHONPATH=src pytest -v
```
