"""
Byte-matched text stream builder and off-the-shelf diagnostic dataset exporter.

Creates reproducible JSONL splits with exact UTF-8 byte counts so subword tokenizers and
UTF-8 byte-level models consume identical raw text budgets. Also exports standard semantic
traps (WiC, PAWS, NevIR, PopQA) and the five BLT/H-Net character perturbations on HellaSwag.

Usage:
    python -m data.prepare_streams --output-dir .cache/data --stream-bytes 5000000 --max-eval-rows 500
"""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

from datasets import load_dataset


# Default byte budget (~6,100 FineWeb-Edu docs covering 500 eval + 640 cal + 3,200 train + 10% val).
DEFAULT_STREAM_BYTES = 30_000_000

# BLT and H-Net character-drop and character-repeat rates.
NOISY_DROP_RATE = 0.10
NOISY_REPEAT_RATE = 0.20
NOISY_MAX_REPEATS = 4


def perturb_text(text: str, mode: str, rng: random.Random) -> str:
    """
    Apply one of the five BLT/H-Net character-level perturbations to a string.

    Args:
        text: Clean input string.
        mode: One of "antspeak", "drop", "randomcase", "repeat", or "uppercase".
        rng: Seeded random.Random instance.

    Returns:
        Perturbed string.
    """
    if mode == "antspeak":
        return " ".join(text.upper())

    if mode == "uppercase":
        return text.upper()

    if mode == "randomcase":
        return "".join(ch.upper() if rng.random() < 0.5 else ch.lower() for ch in text)

    if mode == "drop":
        kept = [ch for ch in text if rng.random() >= NOISY_DROP_RATE]
        return "".join(kept) if kept else text

    if mode == "repeat":
        out = []
        for ch in text:
            count = rng.randint(2, NOISY_MAX_REPEATS) if rng.random() < NOISY_REPEAT_RATE else 1
            out.append(ch * count)
        return "".join(out)

    raise ValueError(f"unsupported perturbation mode: {mode}")


def write_jsonl(path: Path, rows: list[dict]) -> None:
    """
    Write a list of dictionaries to a UTF-8 JSON Lines file.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")


def export_byte_matched_stream(
    dataset_id: str,
    config_name: str,
    split: str,
    text_field: str,
    target_bytes: int,
    output_path: Path,
) -> dict:
    """
    Stream documents until reaching an exact UTF-8 byte budget and save them to JSONL.

    Args:
        dataset_id: HuggingFace dataset identifier (e.g., "HuggingFaceFW/fineweb-edu").
        config_name: Dataset config name (e.g., "sample-10BT").
        split: Split name (e.g., "train").
        text_field: Column holding document text.
        target_bytes: Cumulative UTF-8 byte budget to collect.
        output_path: Destination JSONL path.

    Returns:
        Summary dictionary with collected document count and exact byte total.
    """
    stream = load_dataset(dataset_id, name=config_name, split=split, streaming=True)
    rows = []
    collected_bytes = 0

    for doc_idx, example in enumerate(stream):
        text = example[text_field]
        n_bytes = len(text.encode("utf-8"))
        rows.append({
            "id": f"{dataset_id}:{config_name}:{doc_idx}",
            "text": text,
            "utf8_bytes": n_bytes,
        })
        collected_bytes += n_bytes
        if collected_bytes >= target_bytes:
            break

    write_jsonl(output_path, rows)
    return {
        "dataset": dataset_id,
        "config": config_name,
        "docs": len(rows),
        "utf8_bytes": collected_bytes,
        "output": str(output_path),
    }


def _select_rows(dataset, max_rows: int):
    """
    Return the full dataset split when `max_rows <= 0`, otherwise the first `max_rows` rows.
    """
    return dataset if max_rows <= 0 else dataset.select(range(min(max_rows, len(dataset))))


def export_diagnostic_benchmarks(output_dir: Path, max_rows: int, seed: int = 42) -> list[dict]:
    """
    Download and export standard off-the-shelf semantic and perturbation evaluation splits.

    Args:
        output_dir: Directory where JSONL diagnostic files are written.
        max_rows: Maximum rows per diagnostic split (`<= 0` exports entire splits).
        seed: Random seed for reproducible Noisy HellaSwag perturbations.

    Returns:
        List of summary dictionaries describing each exported file.
    """
    summaries = []

    # WiC: same target word in two contexts, same vs different sense
    wic = load_dataset("aps/super_glue", "wic", split="validation")
    wic_rows = [
        {
            "id": f"wic_{idx}",
            "word": row["word"],
            "sentence1": row["sentence1"],
            "sentence2": row["sentence2"],
            "label": int(row["label"]),
        }
        for idx, row in enumerate(_select_rows(wic, max_rows))
    ]
    write_jsonl(output_dir / "wic_val.jsonl", wic_rows)
    summaries.append({"benchmark": "wic", "rows": len(wic_rows)})

    # PAWS: high word-overlap paraphrase adversaries
    paws = load_dataset("google-research-datasets/paws", "labeled_final", split="validation")
    paws_rows = [
        {
            "id": f"paws_{idx}",
            "sentence1": row["sentence1"],
            "sentence2": row["sentence2"],
            "label": int(row["label"]),
        }
        for idx, row in enumerate(_select_rows(paws, max_rows))
    ]
    write_jsonl(output_dir / "paws_val.jsonl", paws_rows)
    summaries.append({"benchmark": "paws", "rows": len(paws_rows)})

    # NevIR: paired negation retrieval
    nevir = load_dataset("orionweller/NevIR", split="test")
    nevir_rows = [
        {
            "id": f"nevir_{idx}",
            "q1": row["q1"],
            "q2": row["q2"],
            "doc1": row["doc1"],
            "doc2": row["doc2"],
        }
        for idx, row in enumerate(_select_rows(nevir, max_rows))
    ]
    write_jsonl(output_dir / "nevir_test.jsonl", nevir_rows)
    summaries.append({"benchmark": "nevir", "rows": len(nevir_rows)})

    # PopQA: long-tail factual recall stratified by Wikipedia popularity
    popqa = load_dataset("akariasai/PopQA", split="test")
    popqa_rows = [
        {
            "id": f"popqa_{idx}",
            "question": row["question"],
            "possible_answers": row["possible_answers"],
            "s_pop": int(row["s_pop"]),
        }
        for idx, row in enumerate(_select_rows(popqa, max_rows))
    ]
    write_jsonl(output_dir / "popqa_test.jsonl", popqa_rows)
    summaries.append({"benchmark": "popqa", "rows": len(popqa_rows)})

    # Noisy HellaSwag: clean plus the 5 BLT/H-Net character corruptions
    hella = load_dataset("Rowan/hellaswag", split="validation")
    rng = random.Random(seed)
    noisy_rows = []
    for idx, row in enumerate(_select_rows(hella, max_rows)):
        clean_ctx = row["ctx"]
        noisy_rows.append({
            "id": f"hellaswag_{idx}",
            "ctx_clean": clean_ctx,
            "endings": row["endings"],
            "label": int(row["label"]),
            "perturbations": {
                mode: perturb_text(clean_ctx, mode, rng)
                for mode in ("antspeak", "drop", "randomcase", "repeat", "uppercase")
            },
        })
    write_jsonl(output_dir / "noisy_hellaswag_val.jsonl", noisy_rows)
    summaries.append({"benchmark": "noisy_hellaswag", "rows": len(noisy_rows)})

    return summaries


def main() -> None:
    """
    Build byte-matched FineWeb-Edu stream and export standard diagnostic benchmarks.
    """
    parser = argparse.ArgumentParser(description="Export byte-matched streams and diagnostic benchmarks.")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--stream-bytes", type=int, default=DEFAULT_STREAM_BYTES)
    parser.add_argument("--max-eval-rows", type=int, default=500)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    stream_info = export_byte_matched_stream(
        dataset_id="HuggingFaceFW/fineweb-edu",
        config_name="sample-10BT",
        split="train",
        text_field="text",
        target_bytes=args.stream_bytes,
        output_path=args.output_dir / "fineweb_edu_stream.jsonl",
    )
    diag_info = export_diagnostic_benchmarks(args.output_dir, max_rows=args.max_eval_rows, seed=args.seed)
    from data.acl_benchmark_datasets import load_flores_official_multilang  # noqa: PLC0415

    _, _, flores_info = load_flores_official_multilang(args.output_dir / "flores_cache")

    manifest = {
        "stream": stream_info,
        "diagnostics": diag_info,
        "flores200_official": flores_info,
    }
    (args.output_dir / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
