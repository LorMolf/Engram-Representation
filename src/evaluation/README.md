# Evaluation Package (`src/evaluation/`)

| Command / Module | Purpose |
| :--- | :--- |
| `python -m evaluation.profile_efficiency` | Analytical RAM (GB) and lookup-bandwidth (KB/step, KB/UTF-8 byte) calculator plus live GPU microbenchmark across token-level and byte-level configurations. |
| `python -m evaluation.analyze_representations` | Layer-by-layer depth geometry (TwoNN ID real vs. shuffled, effective rank, anisotropy), PAWS/WiC linear probes with Layer-0 V-info gain, Noisy HellaSwag perturbation invariance, and CKA/Procrustes/mutual-kNN heatmaps. |
| `python -m evaluation.plot_diagnostics` | Renders five diagnostic PNG figures from saved representation-audit and efficiency JSON outputs. |
