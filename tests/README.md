# Tests (`tests/`)

| Test File | Purpose |
| :--- | :--- |
| `tests/test_engram_cluster_adapters.py` | Verifies Qwen4 multi-GPU CPU-LUT device maps, BLT 6-order byte hash controller, H-Net concept-clustering coherence, `layer_recon` BRM training, split disjointness, and per-model `uv` env builders. |
| `tests/test_official_hnet_engram.py` | Verifies verbatim `third_party/hnet` imports, exact EMA recurrence & gradients, physical 1D sparse gather parity, Qwen4 train-vs-eval Pre/Post-Gate parity, per-stream dual-rate control, and end-to-end frozen-backbone training. |
| `tests/test_form_meaning_audit.py` | Verifies batch-roll donor resampling, count-matched uniform masks, discontinuous MAGPIE span alignment, and 2-draw metric-averaged cluster-bootstrap tests. |
| `tests/test_acl_benchmark_suite.py` | Verifies PopQA stratification and leading-newline stop, XWinograd-ZH `483/504` filtering, BLiMP deduplication, official FLORES-200 281-cluster loading, resume-stamp guards, and conditional gap retention. |
| `tests/test_acl_qwen4_integration.py` | Verifies Qwen4 frozen ACL scorers (`_row_ce_sum`, `_batch_ce_sums`), `Qwen4FormMeaningCollector` early-stop hooks, and trained Post-Gate / stride / oracle mode configuration. |
| `tests/test_qwen4_kv_step_parity.py` | Verifies batched `step_dechunk_layer` (`B >= 1`), 2-token cached n-gram hashing (`state_idx=2`), KV-cached stepwise `RoutingModule.step()` parity against `use_cache=False`, and bit-exact `quantize_on_gather`. |
| `tests/test_blt7b_axis_repr.py` | Verifies `ensure_blt_rope_capacity`, single-pass `" A".." D"` BLT MC equivalence, prefix-causal BLT span extraction, BOS-preserving resample hooks, `CPUHashEmbedding` bit-exact parity, and shell launcher CLI parity. |
| `tests/test_router_vs_lexical.py` | Verifies Layer-0 lexical/rarity masks, Unicode combining mark / CJK classification, repeated-type (`len(occ) >= 2`) position-matched repetition drops, candidate traces, and launcher parity. |
| `tests/test_sync_paper_artifacts.py` | Verifies uniform rounding, 0.5-ULP table reconciliation, logged Hume trace checking, NaN rejection, and forbidden LaTeX token detection. |
| `tests/test_phase3_end_to_end.py` | End-to-end synthetic integration tests verifying 100% of Qwen4/BLT mode rosters, depth geometry/stability, GateRQ calibration, unseen-script iso-rate controls, BLT Pass-D `orders`, and per-stream WSD training. |

Run:
```bash
PYTHONPATH=src:third_party/hnet:third_party/blt:third_party/Engram .venvs/base/bin/pytest -v
```
