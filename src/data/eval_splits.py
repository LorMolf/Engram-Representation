"""
Unified, strictly disjoint evaluation and multilingual training split loaders.

Provides one canonical dataset interface shared across token-level (`Qwen4-35B-A3B`)
and byte-level (Meta BLT-1B / BLT-7B) evaluations so every table row uses identical splits,
zero calibration/train/eval overlap, and configurable caps (`0` loads full official splits).

Usage:
    from data.eval_splits import build_multilingual_train_corpora, load_unified_eval_data
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

from datasets import load_dataset


# Fixed slice boundaries guaranteeing zero overlap between eval, calibration, and training docs.
FINEWEB_MAX_EVAL_DOCS = 500
FINEWEB_CAL_START = 500
FINEWEB_CAL_END = 628
FINEWEB_TRAIN_START = 628

# Fixed Chinese FineWeb-2 slice boundary keeping training docs disjoint even at 500-doc full eval.
CHINESE_MAX_EVAL_DOCS = 500
CHINESE_TRAIN_START = 500
CHINESE_TRAIN_DOCS = 250

# Default Colab-safe evaluation caps (`0` selects full official splits without code changes).
DEFAULT_DOMAIN_DOCS = 200
DEFAULT_POPQA_ROWS = 300
DEFAULT_MC_ROWS = 300
DEFAULT_HELLASWAG_ROWS = 300
DEFAULT_XWINOGRAD_ROWS = 0
DEFAULT_PROBE_ROWS = 200

# Character truncation caps applied identically across token-level and byte-level streams.
FINEWEB_CHAR_CAP = 1000
CHINESE_CHAR_CAP = 450
CODE_MATH_CHAR_CAP = 900


def read_jsonl_rows(path: Path, max_rows: int = 0) -> list[dict]:
    """
    Read up to `max_rows` JSON Lines records from `path` (`<= 0` reads the entire file).
    """
    assert path.is_file(), f"missing dataset file {path}; run bash scripts/data/prepare_streams.sh first"
    raw_lines = path.read_text(encoding="utf-8").splitlines()
    selected = raw_lines if max_rows <= 0 else raw_lines[:max_rows]
    return [json.loads(line) for line in selected]


def select_hf_split(dataset, cap: int):
    """
    Return the full HuggingFace split when `cap <= 0`, otherwise the first `cap` rows.
    """
    return dataset if cap <= 0 else dataset.select(range(min(cap, len(dataset))))


def _load_downstream_splits(
    data_dir: Path,
    max_mc: int,
    max_hellaswag: int,
    max_xwinograd: int,
) -> dict[str, list[dict]]:
    """
    Load the six standard downstream evaluation splits (Noisy HellaSwag, ARC-C, XWinograd-ZH, NevIR).
    """
    noisy_rows = read_jsonl_rows(data_dir / "noisy_hellaswag_val.jsonl", max_hellaswag)
    nevir_rows = read_jsonl_rows(data_dir / "nevir_test.jsonl", max_mc)

    arc_ds = load_dataset("allenai/ai2_arc", "ARC-Challenge", split="test")
    arc_rows = [
        {
            "ctx": f"Question: {row['question']}\nAnswer:",
            "endings": row["choices"]["text"],
            "label": row["choices"]["label"].index(row["answerKey"]),
        }
        for row in select_hf_split(arc_ds, max_mc)
    ]

    xw_ds = load_dataset("Muennighoff/xwinograd", "zh", split="test")
    xw_rows = [
        {
            "sentences": [
                row["sentence"].replace("_", row["option1"]),
                row["sentence"].replace("_", row["option2"]),
            ],
            "label": int(row["answer"]) - 1,
        }
        for row in select_hf_split(xw_ds, max_xwinograd)
    ]

    return {
        "noisy_hellaswag": noisy_rows,
        "nevir": nevir_rows,
        "arc_challenge": arc_rows,
        "xwinograd_zh": xw_rows,
    }


def _load_probe_splits(data_dir: Path, max_probe: int) -> dict[str, list[dict]]:
    """
    Load PAWS and WiC validation splits for BOS-excluded linear probing when available.
    """
    out: dict[str, list[dict]] = {"paws": [], "wic": []}
    paws_path = data_dir / "paws_val.jsonl"
    wic_path = data_dir / "wic_val.jsonl"
    if max_probe >= 0 and paws_path.is_file():
        out["paws"] = read_jsonl_rows(paws_path, max_probe)
    if max_probe >= 0 and wic_path.is_file():
        out["wic"] = read_jsonl_rows(wic_path, max_probe)
    return out


def _load_continuous_domains_and_popqa(
    data_dir: Path,
    max_domain_docs: int,
    max_popqa: int,
) -> tuple[dict[str, list[str]], list[str], list[dict]]:
    """
    Load strictly disjoint FineWeb-Edu eval/cal slices, Chinese, MBPP, GSM8K, and PopQA splits.
    """
    fw_all = [row["text"][:FINEWEB_CHAR_CAP] for row in read_jsonl_rows(data_dir / "fineweb_edu_stream.jsonl", 0)]
    assert len(fw_all) >= FINEWEB_CAL_END, (
        f"need >={FINEWEB_CAL_END} FineWeb-Edu docs for disjoint eval+cal, got {len(fw_all)}; "
        "run STREAM_BYTES=8000000 bash scripts/data/prepare_streams.sh"
    )
    fw_cap = FINEWEB_MAX_EVAL_DOCS if max_domain_docs <= 0 else min(max_domain_docs, FINEWEB_MAX_EVAL_DOCS)
    fw_eval = fw_all[:fw_cap]
    fw_cal = fw_all[FINEWEB_CAL_START:FINEWEB_CAL_END]

    zh_cap = CHINESE_MAX_EVAL_DOCS if max_domain_docs <= 0 else min(max_domain_docs, CHINESE_MAX_EVAL_DOCS)
    zh_stream = load_dataset("HuggingFaceFW/fineweb-2", name="cmn_Hani", split="train", streaming=True)
    zh_texts = [ex["text"][:CHINESE_CHAR_CAP] for _, ex in zip(range(zh_cap), zh_stream)]

    mbpp = load_dataset("google-research-datasets/mbpp", "full", split="test")
    code_texts = [f"# {row['text']}\n{row['code']}"[:CODE_MATH_CHAR_CAP] for row in select_hf_split(mbpp, max_domain_docs)]

    gsm = load_dataset("openai/gsm8k", "main", split="test")
    math_texts = [
        f"Question: {row['question']}\nSolution: {row['answer']}"[:CODE_MATH_CHAR_CAP]
        for row in select_hf_split(gsm, max_domain_docs)
    ]

    popqa_ds = load_dataset("akariasai/PopQA", split="test")
    popqa_rows = [
        {
            "question": row["question"],
            "subj": row["subj"],
            "possible_answers": row["possible_answers"],
            "s_pop": int(row["s_pop"]),
        }
        for row in select_hf_split(popqa_ds, max_popqa)
    ]
    domains = {
        "fineweb_en": fw_eval,
        "chinese_zh": zh_texts,
        "python_code": code_texts,
        "math_gsm8k": math_texts,
    }
    return domains, fw_cal, popqa_rows


def load_unified_eval_data(
    data_dir: Path,
    max_domain_docs: int = DEFAULT_DOMAIN_DOCS,
    max_popqa: int = DEFAULT_POPQA_ROWS,
    max_mc: int = DEFAULT_MC_ROWS,
    max_hellaswag: int = DEFAULT_HELLASWAG_ROWS,
    max_xwinograd: int = DEFAULT_XWINOGRAD_ROWS,
    max_probe: int = DEFAULT_PROBE_ROWS,
) -> dict:
    """
    Load strictly disjoint evaluation and calibration splits across 4 domains, PopQA,
    6 downstream benchmarks, and PAWS/WiC probing sets.
    """
    domains, fw_cal, popqa_rows = _load_continuous_domains_and_popqa(data_dir, max_domain_docs, max_popqa)
    data = _load_downstream_splits(data_dir, max_mc, max_hellaswag, max_xwinograd)
    data.update(_load_probe_splits(data_dir, max_probe))
    data["fw_cal"] = fw_cal
    data["popqa"] = popqa_rows
    data["domains"] = domains
    data["counts"] = {
        "fineweb_en": len(domains["fineweb_en"]),
        "fineweb_cal": len(fw_cal),
        "chinese_zh": len(domains["chinese_zh"]),
        "python_code": len(domains["python_code"]),
        "math_gsm8k": len(domains["math_gsm8k"]),
        "popqa": len(popqa_rows),
        "noisy_hellaswag": len(data["noisy_hellaswag"]),
        "arc_challenge": len(data["arc_challenge"]),
        "xwinograd_zh": len(data["xwinograd_zh"]),
        "nevir": len(data["nevir"]),
        "paws": len(data["paws"]),
        "wic": len(data["wic"]),
    }
    return data


def _sha256_text(text: str) -> str:
    """
    Return the hexadecimal SHA-256 digest of a UTF-8 document string.
    """
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _interleave_multilingual_train(
    en_train: list[str],
    zh_train: list[str],
    code_train: list[str],
) -> list[tuple[str, str]]:
    """
    Interleave 50% EN, 25% ZH, and 25% Python training texts into tagged `(domain, text)` pairs.
    """
    half_tr = max(len(en_train) // 2, 1)
    multi_train: list[tuple[str, str]] = []
    for idx in range(half_tr):
        multi_train.append(("en", en_train[idx]))
        multi_train.append(("en", en_train[(idx + half_tr) % len(en_train)]))
        multi_train.append(("zh", zh_train[idx % len(zh_train)]))
        multi_train.append(("code", code_train[idx % len(code_train)]))
    return multi_train


def _assert_train_val_disjoint(
    en_train: list[str],
    en_val: list[str],
    multi_train: list[tuple[str, str]],
    multi_val: list[tuple[str, str]],
) -> None:
    """
    Assert zero exact-text SHA-256 overlap between training and validation corpora.
    """
    assert {_sha256_text(t) for _, t in multi_train}.isdisjoint({_sha256_text(t) for _, t in multi_val}), (
        "multilingual train and validation text sets overlap"
    )
    assert {_sha256_text(t) for t in en_train}.isdisjoint({_sha256_text(t) for t in en_val}), (
        "English train and validation text sets overlap"
    )


def _collect_unique_stream_texts(
    stream,
    skip_count: int,
    target_count: int,
    char_cap: int,
) -> list[str]:
    """
    Skip `skip_count` eval/cal docs, record their hashes, and collect `target_count` strictly unique docs.
    """
    seen: set[str] = set()
    collected: list[str] = []
    for idx, ex in enumerate(stream):
        text = ex["text"][:char_cap]
        digest = _sha256_text(text)
        if idx < skip_count:
            seen.add(digest)
            continue
        if digest in seen:
            continue
        seen.add(digest)
        collected.append(text)
        if len(collected) >= target_count:
            break
    return collected


def build_multilingual_train_corpora_splits(
    data_dir: Path,
    train_docs: int = 3200,
    val_frac: float = 0.10,
) -> dict[str, list[tuple[str, str]]]:
    """
    Build strictly disjoint train and validation corpora with explicit `(domain_tag, text)` entries.

    Deduplicates against held-out eval/calibration prefixes and within each stream before partitioning
    English FineWeb-Edu, Chinese FineWeb-2, and Python MBPP (`train` vs. `validation`).
    """
    fw_rows = read_jsonl_rows(data_dir / "fineweb_edu_stream.jsonl", 0)
    en_all = _collect_unique_stream_texts(fw_rows, FINEWEB_TRAIN_START, train_docs, FINEWEB_CHAR_CAP)
    min_needed = min(train_docs, 64) if train_docs < 64 else train_docs
    assert len(en_all) >= min_needed, (
        f"expected >={min_needed} unique unlabeled EN training docs after {FINEWEB_TRAIN_START}, got {len(en_all)}; "
        "run STREAM_BYTES=30000000 bash scripts/data/prepare_streams.sh"
    )

    n_en_val = max(1, min(len(en_all) - 1, int(round(len(en_all) * val_frac))))
    en_train, en_val = en_all[:-n_en_val], en_all[-n_en_val:]

    zh_count = max(CHINESE_TRAIN_DOCS, train_docs // 2)
    zh_stream = load_dataset("HuggingFaceFW/fineweb-2", name="cmn_Hani", split="train", streaming=True)
    zh_all = _collect_unique_stream_texts(zh_stream, CHINESE_TRAIN_START, zh_count, CHINESE_CHAR_CAP)
    n_zh_val = max(1, min(len(zh_all) - 1, int(round(len(zh_all) * val_frac))))
    zh_train, zh_val = zh_all[:-n_zh_val], zh_all[-n_zh_val:]

    mbpp_train = load_dataset("google-research-datasets/mbpp", "full", split="train")
    mbpp_val = load_dataset("google-research-datasets/mbpp", "full", split="validation")
    code_train = [f"# {row['text']}\n{row['code']}"[:CODE_MATH_CHAR_CAP] for row in mbpp_train]
    code_train_hashes = {_sha256_text(t) for t in code_train}
    code_val = [
        text
        for text in (f"# {row['text']}\n{row['code']}"[:CODE_MATH_CHAR_CAP] for row in mbpp_val)
        if _sha256_text(text) not in code_train_hashes
    ]

    multi_train = _interleave_multilingual_train(en_train, zh_train, code_train)
    multi_val = [("en", t) for t in en_val] + [("zh", t) for t in zh_val] + [("code", t) for t in code_val]
    _assert_train_val_disjoint(en_train, en_val, multi_train, multi_val)
    return {
        "en_train": [("en", t) for t in en_train],
        "en_val": [("en", t) for t in en_val],
        "multi_train": multi_train,
        "multi_val": multi_val,
    }


def build_multilingual_train_corpora(data_dir: Path, train_docs: int = 3200) -> tuple[list[str], list[str]]:
    """
    Build strictly disjoint English-only and 50% EN / 25% ZH / 25% Code training-split texts.
    """
    splits = build_multilingual_train_corpora_splits(data_dir, train_docs=train_docs)
    return [t for _, t in splits["en_train"]], [t for _, t in splits["multi_train"]]
