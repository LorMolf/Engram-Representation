# Data Package (`src/data/`)

| Command / Module | Purpose |
| :--- | :--- |
| `python -m data.prepare_streams` | Export byte-matched FineWeb-Edu streams and diagnostic splits (WiC, PAWS, NevIR, PopQA, Noisy HellaSwag). |
| `data.eval_splits` | Strictly disjoint train, validation, calibration, and evaluation split loaders shared across Qwen4 and Meta BLT runs. |
| `data.acl_benchmark_datasets` | Frozen ACL benchmark loaders: 7-stream FineWeb-2 `test` BPB, balanced Noisy HellaSwag, full ARC-C, audited XWinograd-ZH (`483/504`), BLiMP (`67x200`), `4x400` PopQA 15-shot, clean MMLU-Redux 2.0, full RACE-High, unique unambiguous Few-NERD (`4,000`), WiC (`train->val`), official `FLORES+`/`FLORES-200` (with 281 document URL clusters), and PAWS (`train->val`). |
| `data.form_meaning_datasets` | Unconfounded form-vs-meaning loaders (type-disjoint surface-matched MAGPIE, WiC-638, FLORES-997 EN-ZH) with exact character-to-BPE and UTF-8 byte span alignment. |
