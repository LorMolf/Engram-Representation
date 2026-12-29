# Frozen Evaluation Results (`results/`)

Stores the frozen raw JSON outputs produced by BF16 GPU runs across the 3-model study (`Qwen4-35B-A3B`, `BLT-1B`, `BLT-7B`). Every table cell and figure coordinate in `paper/` is reconciled directly against these files.

| File | Produced By |
| :--- | :--- |
| `qwen4_official_hnet_training.json` | `scripts/evaluation/train_hnet_engram.sh` |
| `qwen4_acl_suite.json` | `scripts/evaluation/eval_acl_qwen4_suite.sh` (`shared`, `axis`, `repr`) |
| `qwen4_form_meaning_audit.json` | `MODEL=qwen4 bash scripts/evaluation/audit_form_meaning.sh` |
| `qwen4_router_vs_lexical.json` | `scripts/evaluation/analyze_router_vs_lexical.sh` |
| `qwen4_hnet_mechanistic.json` | `MODEL=qwen4 bash scripts/evaluation/analyze_hnet_routing.sh` |
| `blt_1b_official_hnet_training.json` | `MODEL_ID=facebook/blt-1b bash scripts/evaluation/train_hnet_blt.sh` |
| `blt_1b_acl_suite.json` | `MODEL_ID=facebook/blt-1b PASSES="shared orders" bash scripts/evaluation/eval_acl_blt_suite.sh` |
| `blt_1b_form_meaning_audit.json` | `MODEL=blt MODEL_ID=facebook/blt-1b bash scripts/evaluation/audit_form_meaning.sh` |
| `blt_1b_hnet_mechanistic.json` | `MODEL=blt MODEL_ID=facebook/blt-1b bash scripts/evaluation/analyze_hnet_routing.sh` |
| `blt_7b_official_hnet_training.json` | `MODEL_ID=facebook/blt-7b bash scripts/evaluation/train_hnet_blt.sh` |
| `blt_7b_acl_suite.json` | `MODEL_ID=facebook/blt-7b PASSES="shared repr axis orders" bash scripts/evaluation/eval_acl_blt_suite.sh` |
| `blt_7b_form_meaning_audit.json` | `MODEL=blt MODEL_ID=facebook/blt-7b bash scripts/evaluation/audit_form_meaning.sh` |
| `blt_7b_hnet_mechanistic.json` | `MODEL=blt MODEL_ID=facebook/blt-7b bash scripts/evaluation/analyze_hnet_routing.sh` |
