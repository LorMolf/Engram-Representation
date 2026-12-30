# Evaluation Package (`src/evaluation/`)

| Command / Module | Purpose |
| :--- | :--- |
| `evaluation.engram_adapters` | Unified 4-model loaders (`Qwen4-35B-A3B`, `Qwen3.8-Flash-Next`, `BLT-1B`, `BLT-7B`), `CPUHashEmbedding`, verbatim `SpaceByte` UTF-8 boundary rules, BLT byte-hash controller, and H-Net concept-clustering coherence diagnostics. |
| `evaluation.qwen38_stream_loader` | Shard-streamed loader, packed NF4 MoE expert bank (`PackedNF4Experts`), direct-slice `FP8EmbeddingTable` with disk-headroom safety guard, and `Q38-0` native-FP8 vs. NF4 parity gate for `Qwen/Qwen3.8-Flash-Next-FP8`. |
| `evaluation.qwen4_router_ops` | Official `goombalab/hnet` `RoutingModule` + `DeChunkLayer` controller for Qwen4 Layer-2 PLE, 1D physical sparse CPU LUT gather, causal/oracle placement controls, Layer-0 lexical/rarity controls, `INT4`/`INT2`/`GateRQ` quantization, and sparse CPU gather microbenchmark. |
| `evaluation.acl_bootstrap_stats` | 10,000-replicate paired cluster-bootstrap CIs, conditional gap retention, dual PopQA EM scoring, dense-surprisal stratification, and strict resume-stamp validation. |
| `evaluation.acl_qwen4_scorers` | Strict zero-truncation Qwen4 scorers (7-stream BPB, byte-normalized MC, KV-cached stepwise PopQA 15-shot, Pass-C Few-NERD/WiC/FLORES/PAWS, 42-layer geometry & 5-corruption stability, and disjoint `GateRQ` calibration). |
| `evaluation.acl_blt_scorers` | Strict zero-truncation Meta BLT scorers (isolated per-row patching, single-pass `" A".." D"` MMLU-Redux / RACE-High, stepwise PopQA byte decode, and prefix-causal multi-stage representation probing). |
| `python -m evaluation.train_hnet_engram` | Unsupervised official `goombalab/hnet` BRM training on frozen `Qwen/Qwen4-35B-A3B-FP8` with per-stream WSD dual-rate control and checkpoint persistence. |
| `python -m evaluation.train_hnet_blt` | End-to-end unsupervised official `goombalab/hnet` BRM training (`L_LM + alpha * L_ratio`, 0 backbone/table weights modified) on frozen Meta `facebook/blt-1b` and `facebook/blt-7b`. |
| `python -m evaluation.eval_acl_qwen4_suite` | Unified ACL evaluation driver (`--passes shared axis repr`) for `Qwen/Qwen4-35B-A3B-FP8` covering all modes, placement/lexical controls, unseen-script iso-rate controls, depth geometry/stability, and 1D CPU gather profiling. |
| `python -m evaluation.eval_acl_blt_suite` | Unified ACL evaluation driver (`--passes shared axis repr orders`) for Meta `facebook/blt-1b` and `facebook/blt-7b` covering isolated patching, verbatim `SpaceByte`, cumulative order sweeps (`n=3..8`), and 1D CPU gather profiling. |
| `evaluation.form_meaning_collectors` | Model collectors (`Qwen4` `L0..L36`, prefix-causal `BLT` 5-stage patch-aligned), batch-roll donor-resampling hooks, and stream extractors. |
| `evaluation.form_meaning_metrics` | Unconfounded MAGPIE, WiC, and FLORES metrics, 2-draw metric-averaged donor-swap cluster-bootstrap tests, and shared-basis paired 2D FLORES projections. |
| `python -m evaluation.audit_form_meaning` | Zero-retraining form-vs-meaning extraction and statistical audit runner for `Qwen4-35B-A3B`, `BLT-1B`, and `BLT-7B`. |
| `python -m evaluation.analyze_form_meaning_stats` | Offline 10,000-replicate cluster-bootstrap and depth-crossover analyzer for cached form-vs-meaning `.npz` embeddings. |
| `python -m evaluation.analyze_hnet_routing` | Checkpoint-driven mechanistic H-Net routing analysis (Pre-Gate EMA gate suppression, router-to-gate alignment, linguistic/entity/UTF-8 enrichment, and chunk-length distributions). |
| `python -m evaluation.analyze_router_vs_lexical` | Fast Layer-0..1 contextual-vs-lexical router disagreement (IoU, kappa), repeated-type (`len(occ) >= 2`) position-matched repetition drops, and live candidate sentence traces. |
| `evaluation.wandb_logger` | Fault-tolerant Weights & Biases tracker (`WandbTracker`) and table loggers wired across every training, evaluation, form-vs-meaning, mechanistic, lexical, and Q38-0 parity runner. |
| `evaluation.utf8_byte_positions` | Exact 1–4-byte UTF-8 position classification (2-byte Arabic vs 3-byte Chinese/Hindi), chance `r`, theoretical ceiling `min(1, r / f_c)`, and lift diagnostics. |
| `evaluation.paired_contrasts` | Strict item-ID-aligned 10,000-replicate double-difference, group-interaction (`PopQA Q1-Q4`, `BLT LOO`), passage-sum Shared Energy `S_i`, and dual-anchor (`Off`/`Mean-only`) guarded retention helpers. |
| `python -m evaluation.trace_blt_byte_routing` | 100% CPU-only BLT byte-routing tracer (`k=0` vs `k=8`, loading `<1 MB` `tok_embeddings` only) across scripts, code, and idioms for the Arabic 2-byte completion test and Appendix Fig. A4. |
| `evaluation.paper_manifest_builder` | Builds display-keyed `paper_sync_manifest.json` and `paper_sync_report.md` (unrounded floats, formatted strings, pre-rounded deltas/ranks, contrast ledger, `k=0` vs `k=8` config diff). |
| `python -m evaluation.check_paper_claims` | Declarative `claims.yaml` verifier checking headline contrasts, pre-registered Fig. 3a fallback trigger, and total contrast counts against `paper_sync_manifest.json`. |
| `python -m evaluation.render_paper_figures` | Emits PGFPlots `.dat` coordinate blocks for all 12 main-body panels from `paper_sync_manifest.json`, with watermarked (`FIXTURE-DO-NOT-SHIP`) offline fixture testing. |
| `python -m evaluation.sync_paper_artifacts` | Deterministic metric/manifest/report extractor and strict pre-submission verifier reconciling 4-model `paper/` tables, Hume routing traces, and forbidden tokens against `results/*.json`. |
