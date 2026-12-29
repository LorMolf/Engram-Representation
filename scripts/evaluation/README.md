# Evaluation Launchers (`scripts/evaluation/`)

| Launcher | Module | Purpose |
| :--- | :--- | :--- |
| `scripts/evaluation/profile_efficiency.sh` | `evaluation.profile_efficiency` | Profile RAM footprint and lookup bandwidth across token-level and byte-level n-gram variants. |
| `scripts/evaluation/analyze_representations.sh` | `evaluation.analyze_representations` | Run layer-by-layer depth geometry, PAWS/WiC probing, Noisy HellaSwag invariance, and cross-model CKA/Procrustes/mutual-kNN alignment. |
| `scripts/evaluation/plot_diagnostics.sh` | `evaluation.plot_diagnostics` | Render all five diagnostic PNG plots from saved JSON outputs. |
| `scripts/evaluation/audit_qwen4_engram.sh` | `evaluation.audit_qwen4_engram` | Run causal Layer-2 Engram gate, BPB, PopQA, and 40-layer audit on official `Qwen/Qwen4-35B-A3B-FP8`. |
| `scripts/evaluation/plot_qwen4_engram.sh` | `evaluation.plot_qwen4_engram` | Render the four Qwen4 Engram diagnostic PNG figures from saved JSON outputs. |
| `scripts/evaluation/audit_qwen4_reviewer_suite.sh` | `evaluation.audit_qwen4_reviewer_suite` | Run 5-domain gate anatomy, concept clustering, trained causal H-Net router, EMA/ffill dechunking, INT4/GateRQ stacking, and 6-benchmark downstream eval on official `Qwen/Qwen4-35B-A3B-FP8`. |
| `scripts/evaluation/plot_qwen4_reviewer_suite.sh` | `evaluation.plot_qwen4_reviewer_suite` | Render the four reviewer-grounding diagnostic PNG figures from saved JSON outputs. |
| `scripts/evaluation/train_hnet_engram.sh` | `evaluation.train_hnet_engram` | Train and evaluate verbatim official `goombalab/hnet` dynamic chunking (`L_LM + 0.03 * L_ratio`, 0 backbone weights modified) on frozen Qwen4 / Qwen3.8 Engram models. |
| `scripts/evaluation/train_hnet_blt.sh` | `evaluation.train_hnet_blt` | Train and evaluate end-to-end unsupervised official `goombalab/hnet` (`L_LM + alpha * L_ratio`, 0 backbone/table weights modified) on frozen Meta `facebook/blt-1b` / `blt-7b`. |
| `scripts/evaluation/audit_qwen38_flash_next.sh` | `evaluation.audit_qwen4_reviewer_suite` | Cluster-ready multi-GPU launcher for `Qwen/Qwen3.8-Flash-Next-FP8` (48L, 51.2B Engram LUT pinned in CPU RAM). |
| `scripts/evaluation/audit_deepseek_v41_engram.sh` | `evaluation.audit_deepseek_v41_engram` | Cluster-ready multi-GPU launcher for `deepseek-ai/DeepSeek-V4.1-Flash` (Layers 1 & 14 dual Engram, 196.6B params). |
| `scripts/evaluation/audit_blt_engram.sh` | `evaluation.audit_blt_engram` | Launcher for Meta `facebook/blt-1b` / `facebook/blt-7b` 6-order byte hash n-gram evaluation. |
| `scripts/evaluation/plot_engram_adapter_and_clustering.sh` | `evaluation.plot_engram_adapter_and_clustering` | Render the combined official H-Net concept-clustering and frozen-backbone Engram recovery PNG figure. |
| `scripts/evaluation/plot_blt_engram.sh` | `evaluation.plot_blt_engram` | Render the 4-panel official Meta BLT-1B 6-order byte hash n-gram Engram PNG figure. |
| `scripts/evaluation/plot_blt_official_hnet.sh` | `evaluation.plot_blt_official_hnet` | Render the 3-panel official Meta BLT-1B end-to-end unsupervised H-Net training PNG figure. |
| `scripts/evaluation/audit_semiotic_semantics.sh` | `evaluation.audit_semiotic_semantics` | Run ACL semiotic & embedding-cloud audits (MAGPIE idioms, WiC polysemy, PopQA category clouds + IsoScore/Hubness, FLORES EN-ZH clouds) on converged Qwen4-35B-A3B and Meta BLT-1B checkpoints. |
| `scripts/evaluation/eval_acl_qwen4_suite.sh` | `evaluation.eval_acl_qwen4_suite` | Run the finalized frozen ACL 2027 benchmark passes (`shared`, `axis`, `repr`, `ruler`) and placement controls on `Qwen/Qwen4-35B-A3B-FP8` or `Qwen/Qwen3.8-Flash-Next-FP8`. |
| `scripts/evaluation/eval_acl_blt_suite.sh` | `evaluation.eval_acl_blt_suite` | Run the finalized frozen ACL 2027 benchmark passes (`shared`, `axis`, `repr`) on Meta `facebook/blt-1b` or `facebook/blt-7b`. |
| `scripts/evaluation/audit_form_meaning.sh` | `evaluation.audit_form_meaning` | Run the unconfounded ACL form-vs-meaning audit on `Qwen4-35B-A3B-FP8`, `Qwen3.8-Flash-Next-FP8`, or Meta `BLT-1B`/`BLT-7B`. |
| `scripts/evaluation/analyze_form_meaning_stats.sh` | `evaluation.analyze_form_meaning_stats` | Run offline 10,000-replicate cluster-bootstrap, Holm-Bonferroni, and FLORES depth crossover stats on cached form-vs-meaning embeddings. |
| `scripts/evaluation/qwen38_stream_loader.sh` | `evaluation.qwen38_stream_loader` | Run the `Q38-0` 32-doc native-FP8 vs packed-NF4 parity gate for shard-streamed `Qwen/Qwen3.8-Flash-Next-FP8`. |
| `scripts/evaluation/analyze_router_vs_lexical.sh` | `evaluation.analyze_router_vs_lexical` | Run the fast Layer-0..1 contextual-vs-lexical router disagreement, repetition, and live-trace diagnostic on Qwen4 or Qwen3.8. |

Examples:
```bash
DEVICE=cuda BATCH_SIZE=8 OUTPUT=.cache/runs/efficiency_profile.json bash scripts/evaluation/profile_efficiency.sh
MODELS="allenai/OLMo-2-0425-1B Qwen/Qwen3-0.6B" MAX_ROWS=200 bash scripts/evaluation/analyze_representations.sh
bash scripts/evaluation/plot_diagnostics.sh
```
