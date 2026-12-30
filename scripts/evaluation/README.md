# Evaluation Launchers (`scripts/evaluation/`)

| Launcher | Module | Purpose |
| :--- | :--- | :--- |
| `scripts/evaluation/qwen38_stream_loader.sh` | `evaluation.qwen38_stream_loader` | Run the `Q38-0` native-FP8 vs. packed-NF4 parity gate on `Qwen/Qwen3.8-Flash-Next-FP8`. |
| `scripts/evaluation/train_hnet_engram.sh` | `evaluation.train_hnet_engram` | Train verbatim official `goombalab/hnet` (BRM) checkpoints on frozen `Qwen4-35B-A3B` or `Qwen3.8-Flash-Next`. |
| `scripts/evaluation/train_hnet_blt.sh` | `evaluation.train_hnet_blt` | Train end-to-end unsupervised `goombalab/hnet` (BRM) checkpoints on frozen Meta `facebook/blt-1b` or `facebook/blt-7b`. |
| `scripts/evaluation/eval_acl_qwen4_suite.sh` | `evaluation.eval_acl_qwen4_suite` | Run unified ACL evaluation passes (`shared`, `axis`, `repr`) and controls on `Qwen/Qwen4-35B-A3B-FP8`. |
| `scripts/evaluation/eval_acl_blt_suite.sh` | `evaluation.eval_acl_blt_suite` | Run unified ACL evaluation passes (`shared`, `axis`, `repr`, `orders`) on Meta `facebook/blt-1b` or `facebook/blt-7b`. |
| `scripts/evaluation/audit_form_meaning.sh` | `evaluation.audit_form_meaning` | Run the unconfounded form-vs-meaning extraction and statistical audit on `Qwen4-35B-A3B`, `BLT-1B`, or `BLT-7B`. |
| `scripts/evaluation/analyze_form_meaning_stats.sh` | `evaluation.analyze_form_meaning_stats` | Run offline 10,000-replicate cluster-bootstrap stats on cached form-vs-meaning embeddings. |
| `scripts/evaluation/analyze_hnet_routing.sh` | `evaluation.analyze_hnet_routing` | Run checkpoint-driven mechanistic H-Net routing and UTF-8 / linguistic enrichment analyses. |
| `scripts/evaluation/analyze_router_vs_lexical.sh` | `evaluation.analyze_router_vs_lexical` | Run the Layer-0..1 contextual-vs-lexical router disagreement, repeated-type repetition, and live-trace diagnostic on `Qwen4-35B-A3B` or `Qwen3.8-Flash-Next`. |
| `scripts/evaluation/trace_blt_byte_routing.sh` | `evaluation.trace_blt_byte_routing` | Run the CPU-only BLT byte-routing tracer (`k=0` vs `k=8`) across `EN/ZH/TR/AR/HI` + Code for 1–4-byte UTF-8 stats and Appendix Fig. A4 traces. |
| `scripts/evaluation/check_paper_claims.sh` | `evaluation.check_paper_claims` | Validate declarative `scripts/evaluation/claims.yaml` against `results/paper_sync_manifest.json` and check pre-registered fallback rules. |
| `scripts/evaluation/render_paper_figures.sh` | `evaluation.render_paper_figures` | Emit all 12 main-body PGFPlots `.dat` coordinate blocks from `results/paper_sync_manifest.json`. |
| `scripts/evaluation/sync_paper_artifacts.sh` | `evaluation.sync_paper_artifacts` | Strictly audit all `paper/` tables, traces, and LaTeX hygiene against frozen `results/*.json` and emit `paper_sync_manifest.json` / `paper_sync_report.md`. |

Examples:
```bash
bash scripts/evaluation/train_hnet_engram.sh
PASSES="shared axis repr" bash scripts/evaluation/eval_acl_qwen4_suite.sh
MODEL_ID=facebook/blt-7b PASSES="shared repr axis orders" bash scripts/evaluation/eval_acl_blt_suite.sh
```
