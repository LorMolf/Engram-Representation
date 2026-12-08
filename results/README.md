# Verified Results & Figures (`results/`)

Tracked raw JSON measurements, diagnostic figures, and findings reports produced by live GPU runs. Every number in the reports and repository ledger is verified directly against these raw JSON files.

## Findings Reports (Start Here)

| Report | Model(s) & Hardware | What It Shows |
| :--- | :--- | :--- |
| [qwen4_engram_findings.md](qwen4_engram_findings.md) | Official `Qwen/Qwen4-35B-A3B-FP8` (RTX PRO 6000 Blackwell, 102 GB VRAM, 180.7s) | Pure-vanilla 4-stream Hyper-Connection & Layer-2 Engram explanation, gate anatomy (15,018 tokens), PopQA stratification, 7-mode causal ablation, and 40-layer representation geometry/stability. |
| [blt_1b_engram_findings.md](blt_1b_engram_findings.md) | Official Meta `facebook/blt-1b` (NVIDIA T4, 15.4 GB VRAM, 2,109.6s) | 16-mode byte-level routing/quantization audit across 4 domains + PopQA, cumulative byte n-gram order ablation ($n \le 3 \dots 8$), live CPU→GPU gather timing, 5-benchmark downstream accuracy, and cross-granularity synthesis against `Qwen4`. |
| [baseline_diagnostics_report.md](baseline_diagnostics_report.md) | `OLMo-2-0425-1B`, `byt5-small`, `Qwen3-0.6B` (NVIDIA L4, 24 GB VRAM) | Token-vs-byte efficiency profile and layer-by-layer depth geometry, PAWS/WiC V-info probing, Noisy HellaSwag invariance, and CKA/Procrustes/mutual-kNN cross-model alignment. |

## Raw JSON Outputs

| File | Produced By |
| :--- | :--- |
| [qwen4_engram_audit.json](qwen4_engram_audit.json) | `scripts/evaluation/audit_qwen4_engram.sh` |
| [blt_1b_engram_audit.json](blt_1b_engram_audit.json) | `scripts/evaluation/audit_blt_engram.sh` |
| [blt_1b_official_hnet_training.json](blt_1b_official_hnet_training.json) | `scripts/evaluation/train_hnet_blt.sh` (English-only unsupervised `L_LM + alpha * L_ratio`, INT4 1.54 GB) |
| [blt_1b_multilingual_hnet_training.json](blt_1b_multilingual_hnet_training.json) | `scripts/evaluation/train_hnet_blt.sh` (50% EN / 25% ZH / 25% Code multilingual byte control) |
| [representation_audit.json](representation_audit.json) | `scripts/evaluation/analyze_representations.sh` |
| [efficiency_profile.json](efficiency_profile.json) | `scripts/evaluation/profile_efficiency.sh` |

## Figures (`results/figures/`)

- **Architecture schematic:** [qwen4_engram_architecture.svg](figures/qwen4_engram_architecture.svg)
- **Official `Qwen4-35B-A3B-FP8` Engram (4 figures):** [qwen4_engram_gate_anatomy.png](figures/qwen4_engram_gate_anatomy.png), [qwen4_engram_depth_ablation.png](figures/qwen4_engram_depth_ablation.png), [qwen4_engram_causal_quality.png](figures/qwen4_engram_causal_quality.png), [qwen4_engram_perturbation_and_shift.png](figures/qwen4_engram_perturbation_and_shift.png)
- **Official Meta `facebook/blt-1b` Byte Engram (4-panel overview):** [blt_1b_engram_overview.png](figures/blt_1b_engram_overview.png)
- **3-Model Baseline Representation & Efficiency Suite (5 figures):** [plot_depth_geometry.png](figures/plot_depth_geometry.png), [plot_semantic_probing.png](figures/plot_semantic_probing.png), [plot_perturbation_invariance.png](figures/plot_perturbation_invariance.png), [plot_global_vs_local_alignment.png](figures/plot_global_vs_local_alignment.png), [plot_ram_bandwidth_pareto.png](figures/plot_ram_bandwidth_pareto.png)
