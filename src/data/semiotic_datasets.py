"""
Off-the-shelf ACL semantic & semiotic dataset loaders with exact character-to-token/byte span mapping.

Loads four peer-reviewed benchmarks deterministically (seed 42):
1. MAGPIE (`gsarti/magpie`, Haagsma et al. LREC 2020 / Dankers et al. ACL 2022): paired figurative vs.
   literal usages of identical multi-word expressions (MWEs) with exact span offsets.
2. WiC (`aps/super_glue`, `wic`, Pilehvar & Camacho-Collados NAACL 2019): full validation pairs for
   polysemous word-sense cloud separation (Ethayarajh self-similarity, intra/inter cosine, probe).
3. PopQA (`akariasai/PopQA`, Mallen et al. ACL 2023): subject-entity spans balanced across top 8
   ontological relation categories (`prop`) for conceptual-space cloud geometry (Silhouette, Hubness).
4. FLORES-200 EN-ZH (`tomasmajercik/flores-parquet`, fallback `openlanguagedata/flores_plus`): parallel
   English and Simplified Chinese sentences for signifier-invariant cross-lingual meaning clouds.
"""

from __future__ import annotations

from collections import Counter, defaultdict
import random
import re

from datasets import load_dataset
import numpy as np


_MAGPIE_TOK_RE = re.compile(r"'(?:s|t|re|ve|ll|d|m)\b|[A-Za-z0-9]+|[^\sA-Za-z0-9]")


def _span_from_word_flags(sentence: str, flags: list[int], idiom: str = "") -> tuple[int, int] | None:
    """
    Convert MAGPIE token 0/1 flags (or exact idiom string) into `(char_start, char_end)` in `sentence`.
    """
    if idiom:
        hit = re.search(re.escape(idiom), sentence, flags=re.IGNORECASE)
        if hit is not None:
            return (int(hit.start()), int(hit.end()))

    matches = list(_MAGPIE_TOK_RE.finditer(sentence))
    if len(matches) == len(flags) and any(flags):
        active = [m for m, f in zip(matches, flags) if int(f) == 1]
        if active:
            return (int(active[0].start()), int(active[-1].end()))

    words = sentence.split()
    if len(words) == len(flags) and any(flags):
        cursor, starts, ends = 0, [], []
        for word, flag in zip(words, flags):
            pos = sentence.find(word, cursor)
            if pos < 0:
                return None
            end = pos + len(word)
            if int(flag) == 1:
                starts.append(pos)
                ends.append(end)
            cursor = end
        return (starts[0], ends[-1]) if starts else None
    return None


def load_magpie_idiom_pairs(max_items: int = 400, seed: int = 42) -> list[dict]:
    """
    Load balanced paired figurative vs. literal usages of identical MWEs from `gsarti/magpie`.
    """
    ds = load_dataset("gsarti/magpie", revision="refs/convert/parquet", split="train")
    by_mwe: dict[str, dict[str, list[dict]]] = defaultdict(lambda: {"figurative": [], "literal": []})
    for row in ds:
        usage = str(row.get("usage", "")).strip().lower()
        if usage not in ("figurative", "literal"):
            continue
        sent = str(row.get("sentence", "")).strip()
        idiom = str(row.get("idiom", "")).strip().lower()
        span = _span_from_word_flags(sent, list(row.get("annotation", [])), idiom=idiom)
        if not sent or not idiom or span is None:
            continue
        by_mwe[idiom][usage].append({
            "text": sent,
            "idiom": idiom,
            "is_idiom": 1 if usage == "figurative" else 0,
            "char_start": int(span[0]),
            "char_end": int(span[1]),
        })

    # Keep only MWEs present in both figurative and literal contexts (>= 2 each) for true minimal pairs.
    rng = random.Random(seed)
    paired_mwes = sorted(
        m for m, buckets in by_mwe.items()
        if len(buckets["figurative"]) >= 2 and len(buckets["literal"]) >= 2
    )
    rng.shuffle(paired_mwes)

    selected: list[dict] = []
    cap_per_side = max(2, max_items // max(2 * min(len(paired_mwes), 40), 1))
    for mwe in paired_mwes:
        fig = list(by_mwe[mwe]["figurative"])
        lit = list(by_mwe[mwe]["literal"])
        rng.shuffle(fig)
        rng.shuffle(lit)
        take = min(len(fig), len(lit), max(cap_per_side, 6))
        if len(selected) + 2 * take > max_items:
            take = (max_items - len(selected)) // 2
        if take < 2:
            break
        selected.extend(fig[:take])
        selected.extend(lit[:take])
        if len(selected) >= max_items:
            break
    return selected


def load_wic_full_validation(max_pairs: int = 500, seed: int = 42) -> list[dict]:
    """
    Load balanced Word-in-Context validation pairs with exact target-word character spans.
    """
    ds = load_dataset("aps/super_glue", "wic", split="validation")
    pos_rows, neg_rows = [], []
    for row in ds:
        rec = {
            "word": str(row["word"]),
            "sentence1": str(row["sentence1"]),
            "start1": int(row["start1"]),
            "end1": int(row["end1"]),
            "sentence2": str(row["sentence2"]),
            "start2": int(row["start2"]),
            "end2": int(row["end2"]),
            "label": int(row["label"]),
        }
        (pos_rows if rec["label"] == 1 else neg_rows).append(rec)

    rng = random.Random(seed)
    rng.shuffle(pos_rows)
    rng.shuffle(neg_rows)
    half = min(max_pairs // 2, len(pos_rows), len(neg_rows))
    rows = pos_rows[:half] + neg_rows[:half]
    rng.shuffle(rows)
    return rows


def load_popqa_category_clouds(max_items: int = 480, n_categories: int = 8, seed: int = 42) -> list[dict]:
    """
    Load PopQA subject-entity spans balanced across the top `n_categories` ontological `prop` relations.
    """
    ds = load_dataset("akariasai/PopQA", split="test")
    by_prop: dict[str, list[dict]] = defaultdict(list)
    for row in ds:
        q = str(row["question"]).strip()
        subj = str(row["subj"]).strip()
        prop = str(row["prop"]).strip()
        pos = q.lower().find(subj.lower())
        if pos < 0 or not subj or not prop:
            continue
        by_prop[prop].append({
            "text": q,
            "subject": subj,
            "category": prop,
            "s_pop": float(row.get("s_pop", 0.0)),
            "char_start": int(pos),
            "char_end": int(pos + len(subj)),
        })

    top_props = [p for p, _ in Counter({k: len(v) for k, v in by_prop.items()}).most_common(n_categories)]
    per_cat = max(1, max_items // len(top_props))
    rng = random.Random(seed)
    out: list[dict] = []
    for prop in top_props:
        items = list(by_prop[prop])
        rng.shuffle(items)
        out.extend(items[:per_cat])
    return out


def _extract_flores_texts(ds) -> list[str]:
    """
    Extract sentence strings from a FLORES dataset split supporting `sentence` or `text` column names.
    """
    col = "sentence" if "sentence" in ds.column_names else "text"
    return [str(x).strip() for x in ds[col]]


def load_flores_en_zh_pairs(max_pairs: int = 250) -> list[dict]:
    """
    Load aligned English and Simplified Chinese parallel sentences from FLORES-200 / FLORES+ Parquet.
    """
    sources = (
        ("tomasmajercik/flores-parquet", "validation"),
        ("openlanguagedata/flores_plus", "dev"),
    )
    last_err: Exception | None = None
    for repo, split in sources:
        try:
            en_ds = load_dataset(repo, name="eng_Latn", split=split)
            zh_ds = load_dataset(repo, name="zho_Hans", split=split)
            en_texts = _extract_flores_texts(en_ds)
            zh_texts = _extract_flores_texts(zh_ds)
            n = min(max_pairs, len(en_texts), len(zh_texts))
            return [{"pair_id": i, "en": en_texts[i], "zh": zh_texts[i]} for i in range(n)]
        except Exception as err:  # noqa: BLE001
            last_err = err
    raise RuntimeError(f"Failed to load FLORES EN-ZH parallel corpus: {last_err}")


def char_span_to_bpe_mask(offsets: list[tuple[int, int]], char_start: int, char_end: int) -> np.ndarray:
    """
    Build a boolean mask of BPE tokens overlapping `[char_start, char_end)` from tokenizer `offset_mapping`.
    """
    mask = np.zeros(len(offsets), dtype=bool)
    for idx, (s, e) in enumerate(offsets):
        if e > s and s < char_end and e > char_start:
            mask[idx] = True
    return mask


def char_span_to_utf8_byte_mask(
    text: str,
    char_start: int,
    char_end: int,
    seq_len: int,
    has_bos: bool = True,
) -> np.ndarray:
    """
    Build a boolean mask of UTF-8 byte positions overlapping `[char_start, char_end)` in a BLT sequence.
    """
    b_start = len(text[:char_start].encode("utf-8")) + (1 if has_bos else 0)
    b_end = len(text[:char_end].encode("utf-8")) + (1 if has_bos else 0)
    mask = np.zeros(seq_len, dtype=bool)
    lo = max(0, min(b_start, seq_len))
    hi = max(lo, min(b_end, seq_len))
    mask[lo:hi] = True
    return mask
