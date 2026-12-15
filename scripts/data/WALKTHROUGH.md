# data: walkthroughs

## data-stream-and-diagnostics-trace: Byte-matched FineWeb-Edu stream, unified eval splits, and diagnostic splits on L4 GPU
- commit: 0e28197
- source: Colab L4 runs of `notebooks/01_setup_and_data.ipynb` (`STREAM_BYTES=5000000 MAX_EVAL_ROWS=500`), `.cache/data/manifest.json`, and shared split loader traces in `results/blt_1b_engram_audit.json` / `results/qwen4_reviewer_suite.json`
- code: src/data/prepare_streams.py, src/data/eval_splits.py, scripts/data/prepare_streams.sh, notebooks/01_setup_and_data.ipynb

Every value below is copied from the live NVIDIA L4 runs.

### 1. Byte-matched stream (`export_byte_matched_stream`)
- Streams `HuggingFaceFW/fineweb-edu` (`sample-10BT`, split `train`) and accumulates `len(text.encode("utf-8"))` per document until reaching the 5,000,000-byte target.
- Stopped at **1,027 documents** totaling **5,002,237 UTF-8 bytes** written to `.cache/data/fineweb_edu_stream.jsonl`.
- Row 0 (`HuggingFaceFW/fineweb-edu:sample-10BT:0`): `"The Independent Jane\nFor all the love, romance and scandal in Jane Austen’s books..."` (`utf8_bytes = 3727`).

### 2. Off-the-shelf diagnostic splits (`export_diagnostic_benchmarks`) and unified multilingual splits (`src/data/eval_splits.py`)
- `wic_val.jsonl` (`aps/super_glue`, `wic`, 500 rows): Row 0 (`wic_0`, `label=0`) contrasts target word `"class"` in `"An emerging professional class."` vs `"Apologizing ... showed real class."`.
- `paws_val.jsonl` (`google-research-datasets/paws`, `labeled_final`, 500 rows): Row 0 (`paws_0`, `label=0`) pairs high-overlap non-paraphrases (`"BARLA Cumbria"` vs `"BARLA Great Britain"`).
- `nevir_test.jsonl` (`orionweller/NevIR`, 500 rows): Row 0 (`nevir_0`) contrasts `"always been unoccupied"` vs `"not always been unoccupied"`.
- `popqa_test.jsonl` (`akariasai/PopQA`, 500 rows): Row 0 (`popqa_0`, `s_pop=142`): `"What is George Rankin's occupation?"`.
- `noisy_hellaswag_val.jsonl` (`Rowan/hellaswag`, 500 rows): Row 0 (`hellaswag_0`, `label=3`) has `ctx_clean = "A man is sitting on a roof. he"` with seeded perturbations (`antspeak`: `"A   M A N   I S   S I T T I N G   O N   A   R O O F .   H E"`, `drop`: `"Aman i iting ona roofhe"`, plus `randomcase`, `repeat`, `uppercase`).
- `src/data/eval_splits.py` constructs deterministic disjoint train/eval partitions (seed 42) across FineWeb-Edu EN, FineWeb-2 Chinese, MBPP Python Code, GSM8K Math, PopQA, Noisy HellaSwag, ARC-Challenge, XWinograd-ZH (504 rows), NevIR, PAWS, and WiC, serving both the 800-doc WSD unsupervised BRM training splits (`90/10` train/val, English-only and 50/25/25 EN/ZH/Code) and the held-out BLT-1B (`200` docs/domain, `300` PopQA/MC, `504` XWinograd-ZH) and Qwen4 (`96` docs/domain, `160` PopQA/PAWS/WiC/XWinograd-ZH, `120` MC/stability) suites with zero train/test overlap.
