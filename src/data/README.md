# Data Package (`src/data/`)

| Command / Module | Purpose |
| :--- | :--- |
| `python -m data.prepare_streams` | Export byte-matched FineWeb-Edu streams and off-the-shelf diagnostic splits (WiC, PAWS, NevIR, PopQA, Noisy HellaSwag). |
| `data.eval_splits` | Unified, strictly disjoint evaluation, calibration, and multilingual training split loaders shared across all token-level and byte-level evaluations. |
| `data.semiotic_datasets` | Deterministic loaders (`gsarti/magpie`, `aps/super_glue` WiC, `akariasai/PopQA` 8-category clouds, `tomasmajercik/flores-parquet` EN-ZH) with exact character-to-BPE and character-to-UTF-8 byte span masks. |
