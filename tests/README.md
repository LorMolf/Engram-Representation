# Tests (`tests/`)

| Test File | Purpose |
| :--- | :--- |
| `tests/test_bridge_and_data.py` | Verifies verbatim upstream `Engram` + `ConceptMoE` bridge forward/backward, circular-shift & SpaceByte controls, RAM/bandwidth compounding, and Noisy HellaSwag perturbations. |
| `tests/test_engram_cluster_adapters.py` | Verifies `Qwen3.8-Flash-Next` 48-layer multi-GPU CPU-LUT device map, `DeepSeek-V4.1` dual-layer `(1, 14)` delta/ablation hooks, `BLT` 6-order byte hash controller (`blt_patch`, `spacebyte`, `EMA+INT4`), H-Net concept-clustering coherence gap, and `layer_recon` official H-Net training. |
| `tests/test_official_hnet_engram.py` | Verifies verbatim `third_party/hnet` imports (`RoutingModule`, `ChunkLayer`, `DeChunkLayer`, `STE`, `load_balancing_loss`), exact EMA recurrence & gradients, anisotropic ratio-loss convergence, and end-to-end frozen-backbone unsupervised `L_LM + 0.03 * L_ratio` training with gradient checkpointing. |

Run:
```bash
PYTHONPATH=src pytest -v
```
