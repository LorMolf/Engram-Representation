# Evaluation Launchers (`scripts/evaluation/`)

| Launcher | Module | Purpose |
| :--- | :--- | :--- |
| `scripts/evaluation/profile_efficiency.sh` | `evaluation.profile_efficiency` | Profile RAM footprint and lookup bandwidth across token-level and byte-level n-gram variants. |
| `scripts/evaluation/analyze_representations.sh` | `evaluation.analyze_representations` | Run layer-by-layer depth geometry, PAWS/WiC probing, Noisy HellaSwag invariance, and cross-model CKA/Procrustes/mutual-kNN alignment. |
| `scripts/evaluation/plot_diagnostics.sh` | `evaluation.plot_diagnostics` | Render all five diagnostic PNG plots from saved JSON outputs. |

Examples:
```bash
DEVICE=cuda BATCH_SIZE=8 OUTPUT=.cache/runs/efficiency_profile.json bash scripts/evaluation/profile_efficiency.sh
MODELS="allenai/OLMo-2-0425-1B Qwen/Qwen3-0.6B" MAX_ROWS=200 bash scripts/evaluation/analyze_representations.sh
bash scripts/evaluation/plot_diagnostics.sh
```
