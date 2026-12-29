# Data Package (`src/data/`)

| Command / Module | Purpose |
| :--- | :--- |
| `python -m data.prepare_streams` | Export byte-matched FineWeb-Edu streams and off-the-shelf diagnostic splits (WiC, PAWS, NevIR, PopQA, Noisy HellaSwag). |
| `data.eval_splits` | Unified, strictly disjoint evaluation, calibration, and multilingual training split loaders shared across all token-level and byte-level evaluations. |
| `data.semiotic_datasets` | Deterministic loaders (`gsarti/magpie`, `aps/super_glue` WiC, `akariasai/PopQA` 8-category clouds, `tomasmajercik/flores-parquet` EN-ZH) with exact character-to-BPE and character-to-UTF-8 byte span masks. |
| `data.acl_benchmark_datasets` | Frozen ACL 2027 audited benchmark loaders (7-stream FineWeb-2 `test` BPB, balanced Noisy HellaSwag, full ARC-C, audited XWinograd-ZH `483/504`, BLiMP `67x200`, `4x400` PopQA 15s, clean MMLU-Redux 2.0, full RACE-High, unique unambiguous Few-NERD `4,000`, WiC `train->val`, official `FLORES+`/`FLORES-200`, and appendix PAWS `train->val` / `test 8,000`). |
| `data.form_meaning_datasets` | Unconfounded ACL form-vs-meaning loaders (type-disjoint surface-matched MAGPIE, WiC-638, FLORES-997 EN-ZH) with exact character-to-BPE and UTF-8 byte span alignment. |
| `data.ruler_niah` | Verbatim `hsiehjackson/RULER` `niah_multiquery` (`4` needles, Paul Graham essays, `wonderwords` `adj-noun` keys, 7-digit values, tokenizer-aware `4K/8K/16K` sizing) and exact `ruler_recall` / `strict_all4_em` scorer. |
