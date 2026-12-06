# data: to do

## prepare-byte-matched-data: Build and verify byte-matched streams and off-the-shelf diagnostic splits on GPU
- status: done (2026-12-06)
- asked: "let's furst try to define the data and then run all the most related baselines." (2026-12-06)
- why: Can we export identical UTF-8 byte streams and standard off-the-shelf diagnostic splits cleanly on one GPU before running any baseline?
- done when: `01_setup_and_data.ipynb` runs end-to-end on one GPU, writing verified JSONL splits and manifest for FineWeb-Edu, WiC, PAWS, NevIR, PopQA, and Noisy HellaSwag; success is zero loader errors with exact UTF-8 byte counts logged, null is any broken upstream HF loader or schema mismatch requiring adjustment
- decisions: off-the-shelf-evals-only, token-and-byte-scope, colab-split-a100-notebooks
- code: src/data/prepare_streams.py, scripts/data/prepare_streams.sh, notebooks/01_setup_and_data.ipynb
- [x] Push GitHub repository and verify `01_setup_and_data.ipynb` clones cleanly on one Colab GPU (NVIDIA L4, 23 GB); result: cloned & installed cleanly with `uv`, all 6 cells green; evidence: notebooks/01_setup_and_data.ipynb
- [x] Run one live slice (`STREAM_BYTES=5000000 MAX_EVAL_ROWS=500`) and inspect manifest byte counts and sample rows; result: 1,027 FineWeb-Edu docs (5,002,237 UTF-8 bytes) + 500 rows each for WiC, PAWS, NevIR, PopQA, Noisy HellaSwag; evidence: .cache/data/manifest.json
- [x] Add walkthrough tracing one real FineWeb-Edu document and one Noisy HellaSwag row through `prepare_streams.py`; result: traced doc 0 and hellaswag_0 across all 5 corruptions; evidence: scripts/data/WALKTHROUGH.md

### Results
| Split | Source | Rows / Docs | Exact UTF-8 Bytes | Status |
| :--- | :--- | ---: | ---: | :--- |
| `fineweb_edu_stream.jsonl` | `HuggingFaceFW/fineweb-edu` (`sample-10BT`) | 1,027 docs | 5,002,237 | Verified |
| `wic_val.jsonl` | `aps/super_glue` (`wic`) | 500 | — | Verified |
| `paws_val.jsonl` | `google-research-datasets/paws` (`labeled_final`) | 500 | — | Verified |
| `nevir_test.jsonl` | `orionweller/NevIR` (`test`) | 500 | — | Verified |
| `popqa_test.jsonl` | `akariasai/PopQA` (`test`) | 500 | — | Verified |
| `noisy_hellaswag_val.jsonl` | `Rowan/hellaswag` (`validation` + 5 corruptions) | 500 | — | Verified |
