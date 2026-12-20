# Evaluation Package (`src/evaluation/`)

| Command / Module | Purpose |
| :--- | :--- |
| `python -m evaluation.profile_efficiency` | Analytical RAM (GB) and lookup-bandwidth (KB/step, KB/UTF-8 byte) calculator plus live GPU microbenchmark across token-level and byte-level configurations. |
| `python -m evaluation.analyze_representations` | Layer-by-layer depth geometry (TwoNN ID real vs. shuffled, effective rank, anisotropy), PAWS/WiC linear probes with Layer-0 V-info gain, Noisy HellaSwag perturbation invariance, and CKA/Procrustes/mutual-kNN heatmaps. |
| `python -m evaluation.plot_diagnostics` | Renders five diagnostic PNG figures from saved representation-audit and efficiency JSON outputs. |
| `python -m evaluation.audit_qwen4_engram` | Causal audit of the native 20.5B Layer-2 hashed n-gram table (`layers.1.ple`) inside official `Qwen/Qwen4-35B-A3B-FP8` (gate anatomy, H-Net boundary correlation, FineWeb BPB, PopQA rare-vs-popular NLL, and 40-layer representation drift/probes). |
| `python -m evaluation.plot_qwen4_engram` | Renders four diagnostic PNG figures from `qwen4_engram_audit.json`. |
| `evaluation.qwen4_router_ops` | Official `goombalab/hnet` `RoutingModule` + `DeChunkLayer` controller, sparse CPU LUT gather via `ChunkLayer`, forward-fill baseline, INT4/INT2/GateRQ quantization, and CPU-to-GPU microbenchmark for Qwen4. |
| `python -m evaluation.audit_qwen4_reviewer_suite` | Five-domain gate anatomy, official H-Net concept clustering, causal dechunking & quantization ablations (`INT4`/`INT2`/`GateRQ`), and 6-benchmark downstream transfer (`acc_norm` / pairwise acc) on official `Qwen/Qwen4-35B-A3B-FP8` and multi-GPU `Qwen/Qwen3.8-Flash-Next-FP8`. |
| `python -m evaluation.plot_qwen4_reviewer_suite` | Renders four publication-ready figures from `qwen4_reviewer_suite.json`. |
| `evaluation.engram_adapters` | Unified multi-model Engram adapters (`Qwen4-35B-A3B`, `Qwen3.8-Flash-Next`, `DeepSeek-V4.1-Flash` dual layers `[1, 14]`, `BLT-1B/7B` 6-order byte hash tables) and H-Net concept-clustering coherence diagnostics. |
| `python -m evaluation.train_hnet_engram` | Unsupervised official `goombalab/hnet` (`RoutingModule` + `ChunkLayer` + `DeChunkLayer` + `ste_func` + `load_balancing_loss`) training on frozen Qwen4 / Qwen3.8 Engram models via `L_LM + 0.03 * L_ratio` (zero gate labels, zero custom adapter layers) plus rate-matched fixed-stride control. |
| `python -m evaluation.train_hnet_blt` | End-to-end unsupervised official `goombalab/hnet` (`L_LM + alpha * L_ratio`, native `p_t > 0.5`, 0 backbone/table weights trained) on frozen Meta `facebook/blt-1b` / `blt-7b` 6-order byte hash tables. |
| `python -m evaluation.audit_deepseek_v41_engram` | Cluster-ready dual-layer Engram + H-Net evaluation suite for official `deepseek-ai/DeepSeek-V4.1-Flash` (Layers 1 & 14 single/joint ablations, causal H-Net EMA + INT4, 5 domains, 6 downstream tasks). |
| `python -m evaluation.audit_blt_engram` | Byte-level 6-order hashed n-gram Engram audit for official Meta `facebook/blt-1b` & `facebook/blt-7b` (BLT entropy patch boundaries, SpaceByte, H-Net, EMA + INT4, 4 domains, Noisy HellaSwag). |
| `python -m evaluation.plot_engram_adapter_and_clustering` | Renders the combined official H-Net concept-clustering and frozen-backbone Engram recovery figure. |
| `python -m evaluation.plot_blt_engram` | Renders the 4-panel official Meta BLT-1B 6-order byte hash n-gram Engram overview figure. |
| `python -m evaluation.plot_blt_official_hnet` | Renders the 3-panel official Meta BLT-1B end-to-end unsupervised H-Net training figure (rate-distortion, multilingual ZH control, 5-task downstream accuracy). |
| `evaluation.semiotic_metrics` | Peer-reviewed ACL semiotic and embedding-space cloud metrics: Rudman IsoScore, hubness skewness, cosine Silhouette/Davies-Bouldin/1&5-NN purity, 3D PCA clouds, Ethayarajh WiC sense separation + V-info, MAGPIE paired MWE non-compositionality, and FLORES EN-ZH CSLS/Mutual k-NN. |
| `python -m evaluation.audit_semiotic_semantics` | Zero-retraining dual-model ACL semiotic & embedding-cloud audit across converged `Qwen/Qwen4-35B-A3B-FP8` and `facebook/blt-1b` checkpoints (`results/qwen4_semiotic_audit.json`, `results/blt_1b_semiotic_audit.json`). |
