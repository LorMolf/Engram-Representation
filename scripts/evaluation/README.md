# Evaluation Launchers (`scripts/evaluation/`)

| Launcher | Module | Purpose |
| :--- | :--- | :--- |
| `scripts/evaluation/profile_efficiency.sh` | `evaluation.profile_efficiency` | Profile RAM footprint and lookup bandwidth across token-level and byte-level n-gram variants. |

Example:
```bash
DEVICE=cuda BATCH_SIZE=8 OUTPUT=.cache/runs/efficiency_profile.json bash scripts/evaluation/profile_efficiency.sh
```
