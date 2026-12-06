# data: to do

## prepare-byte-matched-data: Build and verify byte-matched streams and off-the-shelf diagnostic splits on A100
- status: active
- asked: "let's furst try to define the data and then run all the most related baselines." (2026-12-06)
- why: Can we export identical UTF-8 byte streams and standard off-the-shelf diagnostic splits cleanly on one A100 before running any baseline?
- done when: `01_setup_and_data.ipynb` runs end-to-end on one A100, writing verified JSONL splits and manifest for FineWeb-Edu, WiC, PAWS, NevIR, PopQA, and Noisy HellaSwag; success is zero loader errors with exact UTF-8 byte counts logged, null is any broken upstream HF loader or schema mismatch requiring adjustment
- decisions: off-the-shelf-evals-only, token-and-byte-scope, colab-split-a100-notebooks
- code: src/data/prepare_streams.py, scripts/data/prepare_streams.sh, notebooks/01_setup_and_data.ipynb
- [ ] Push GitHub repository and verify `01_setup_and_data.ipynb` clones cleanly on one Colab A100
- [ ] Run one live slice (`STREAM_BYTES=5000000 MAX_EVAL_ROWS=500`) and inspect manifest byte counts and sample rows
- [ ] Add walkthrough tracing one real FineWeb-Edu document and one Noisy HellaSwag row through `prepare_streams.py`
