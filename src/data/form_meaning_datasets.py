"""
Unconfounded ACL form-vs-meaning dataset loaders with exact discontinuous span alignment.

Loads three peer-reviewed benchmarks with deterministic filtering, strict boundary assertions
(zero silent truncation fallback, zero position-0 drop on BOS-less Qwen4), and SHA-256 manifests:
1. Official type-disjoint MAGPIE (`hslh/magpie-corpus`, `MAGPIE_filtered_split_typebased.jsonl`):
   exact annotation character offsets, high confidence (`>= 0.75`), exact case-sensitive surface
   envelope pairing, pilot-type exclusion, and zero idiom-type overlap across train/dev/test.
2. Full SuperGLUE WiC validation (`aps/super_glue`, `wic`, all 638 pairs): connected-component
   cluster IDs grouping shared lemmas and shared sentences, plus prefix/surface indicators.
3. Full FLORES-200 EN-ZH validation (`tomasmajercik/flores-parquet`, all 997 pairs): explicit ID
   join with URL verification, URL cluster IDs, unseen-URL confirmation flags, and script flags.
"""

from __future__ import annotations

from collections import defaultdict
import hashlib
import json
from pathlib import Path
import random
import re
import urllib.request

from datasets import load_dataset
import numpy as np


MAGPIE_TYPEBASED_URL = (
    "https://raw.githubusercontent.com/hslh/magpie-corpus/master/MAGPIE_filtered_split_typebased.jsonl"
)
_SPLIT_ALIASES = {
    "training": "train",
    "train": "train",
    "development": "dev",
    "dev": "dev",
    "test": "test",
}
_LATIN_OR_DIGIT_RE = re.compile(r"[0-9A-Za-z]")
_MAGPIE_PILOT_TOK_RE = re.compile(r"'(?:s|t|re|ve|ll|d|m)\b|[A-Za-z0-9]+|[^\sA-Za-z0-9]")


def _pilot_span_from_flags(sentence: str, flags: list[int], idiom: str) -> tuple[int, int] | None:
    """
    Locate the character span of `idiom` inside `sentence` for pilot-type exclusion matching.
    """
    if idiom:
        hit = re.search(re.escape(idiom), sentence, flags=re.IGNORECASE)
        if hit is not None:
            return (int(hit.start()), int(hit.end()))

    matches = list(_MAGPIE_PILOT_TOK_RE.finditer(sentence))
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


def load_magpie_pilot_exclusion_idioms(max_items: int = 400, seed: int = 42) -> set[str]:
    """
    Return the deterministic set of 48 MAGPIE idiom types held out from the exploratory pilot.
    """
    ds = load_dataset("gsarti/magpie", revision="refs/convert/parquet", split="train")
    by_mwe: dict[str, dict[str, list[dict]]] = defaultdict(lambda: {"figurative": [], "literal": []})
    for row in ds:
        usage = str(row.get("usage", "")).strip().lower()
        if usage not in ("figurative", "literal"):
            continue
        sent = str(row.get("sentence", "")).strip()
        idiom = str(row.get("idiom", "")).strip().lower()
        span = _pilot_span_from_flags(sent, list(row.get("annotation", [])), idiom=idiom)
        if not sent or not idiom or span is None:
            continue
        by_mwe[idiom][usage].append({"idiom": idiom})

    rng = random.Random(seed)
    paired_mwes = sorted(
        m for m, buckets in by_mwe.items()
        if len(buckets["figurative"]) >= 2 and len(buckets["literal"]) >= 2
    )
    rng.shuffle(paired_mwes)

    selected_idioms: set[str] = set()
    selected_count = 0
    cap_per_side = max(2, max_items // max(2 * min(len(paired_mwes), 40), 1))
    for mwe in paired_mwes:
        take = min(len(by_mwe[mwe]["figurative"]), len(by_mwe[mwe]["literal"]), max(cap_per_side, 6))
        if selected_count + 2 * take > max_items:
            take = (max_items - selected_count) // 2
        if take < 2:
            break
        selected_idioms.add(mwe)
        selected_count += 2 * take
        if selected_count >= max_items:
            break
    return selected_idioms


def _sha256_bytes(data: bytes) -> str:
    """
    Return hexadecimal SHA-256 digest of `data`.
    """
    return hashlib.sha256(data).hexdigest()


def _sha256_file(path: Path) -> str:
    """
    Compute streaming SHA-256 digest of a file on disk.
    """
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _ensure_magpie_jsonl(cache_dir: Path) -> Path:
    """
    Download `MAGPIE_filtered_split_typebased.jsonl` into `cache_dir` if not already cached.
    """
    cache_dir.mkdir(parents=True, exist_ok=True)
    dest = cache_dir / "MAGPIE_filtered_split_typebased.jsonl"
    if not dest.is_file() or dest.stat().st_size < 1_000_000:
        tmp = dest.with_suffix(".tmp")
        urllib.request.urlretrieve(MAGPIE_TYPEBASED_URL, tmp)
        tmp.replace(dest)
    return dest


def _parse_magpie_record(obj: dict, max_bytes: int, min_conf: float) -> dict | None:
    """
    Parse one official MAGPIE JSONL row using exact annotation character offsets without regex search.
    """
    label = str(obj.get("label", "")).strip().lower()
    split = _SPLIT_ALIASES.get(str(obj.get("split", "")).strip().lower())
    if label not in ("i", "l") or split is None:
        return None
    if float(obj.get("confidence", 0.0)) < min_conf:
        return None

    context = obj.get("context") or []
    offsets = obj.get("offsets") or []
    if len(context) < 3 or not offsets:
        return None
    raw_sent = str(context[2])
    lead = len(raw_sent) - len(raw_sent.lstrip())
    sent = raw_sent.strip()
    if not sent or len(sent.encode("utf-8")) > max_bytes:
        return None

    spans: list[tuple[int, int]] = []
    for pair in offsets:
        s, e = int(pair[0]) - lead, int(pair[1]) - lead
        if s < 0 or e <= s or e > len(sent) or not sent[s:e].strip():
            return None
        spans.append((s, e))
    spans.sort()
    env_s, env_e = spans[0][0], spans[-1][1]
    idiom = str(obj.get("idiom", "")).strip().lower()
    if not idiom:
        return None

    return {
        "item_id": f"magpie_{obj.get('id', '')}",
        "orig_split": split,
        "idiom": idiom,
        "cluster_id": idiom,
        "is_idiom": 1 if label == "i" else 0,
        "text": sent,
        "spans": spans,
        "envelope_start": env_s,
        "envelope_end": env_e,
        "surface_envelope": sent[env_s:env_e],
        "confidence": float(obj.get("confidence", 1.0)),
    }


def _pair_magpie_split(
    records: list[dict],
    max_per_surface: int | None,
) -> list[dict]:
    """
    Match literal and figurative rows by `(idiom, exact case-sensitive surface envelope)` deterministically.
    """
    buckets: dict[tuple[str, str], dict[int, list[dict]]] = defaultdict(lambda: {0: [], 1: []})
    for rec in records:
        key = (rec["idiom"], rec["surface_envelope"])
        buckets[key][rec["is_idiom"]].append(rec)

    selected: list[dict] = []
    for key in sorted(buckets):
        lit = sorted(buckets[key][0], key=lambda r: _sha256_bytes(f"{r['idiom']}|{r['text']}".encode("utf-8")))
        fig = sorted(buckets[key][1], key=lambda r: _sha256_bytes(f"{r['idiom']}|{r['text']}".encode("utf-8")))
        take = min(len(lit), len(fig))
        if max_per_surface is not None:
            take = min(take, max_per_surface)
        if take <= 0:
            continue
        for i in range(take):
            selected.append(fig[i])
            selected.append(lit[i])
    return selected


def load_magpie_type_disjoint(
    cache_dir: Path,
    exclude_idioms: set[str] | None = None,
    max_train_per_surface: int = 2,
    max_bytes: int = 511,
    min_confidence: float = 0.75,
) -> tuple[list[dict], list[dict], dict]:
    """
    Load exact-surface, type-disjoint MAGPIE train and held-out (`test` + `dev`) sets with manifest hashes.
    """
    jsonl_path = _ensure_magpie_jsonl(cache_dir)
    excluded = {m.strip().lower() for m in (exclude_idioms or set())}

    raw_rows: list[dict] = []
    sent_labels: dict[str, set[int]] = defaultdict(set)
    with jsonl_path.open("r", encoding="utf-8") as fh:
        for line in fh:
            rec = _parse_magpie_record(json.loads(line), max_bytes=max_bytes, min_conf=min_confidence)
            if rec is None or rec["idiom"] in excluded:
                continue
            raw_rows.append(rec)
            sent_labels[rec["text"]].add(rec["is_idiom"])

    by_split: dict[str, list[dict]] = {"train": [], "dev": [], "test": []}
    seen_texts: set[str] = set()
    for rec in raw_rows:
        if len(sent_labels[rec["text"]]) > 1 or rec["text"] in seen_texts:
            continue
        seen_texts.add(rec["text"])
        by_split[rec["orig_split"]].append(rec)

    train_rows = _pair_magpie_split(by_split["train"], max_per_surface=max_train_per_surface)
    dev_rows = _pair_magpie_split(by_split["dev"], max_per_surface=None)
    test_rows = _pair_magpie_split(by_split["test"], max_per_surface=None)
    eval_rows = test_rows + dev_rows

    train_types = {r["idiom"] for r in train_rows}
    dev_types = {r["idiom"] for r in dev_rows}
    test_types = {r["idiom"] for r in test_rows}
    assert train_types.isdisjoint(test_types), "MAGPIE train and test idiom types overlap"
    assert train_types.isdisjoint(dev_types), "MAGPIE train and dev idiom types overlap"
    assert dev_types.isdisjoint(test_types), "MAGPIE dev and test idiom types overlap"

    manifest = {
        "source_url": MAGPIE_TYPEBASED_URL,
        "source_sha256": _sha256_file(jsonl_path),
        "excluded_pilot_types": len(excluded),
        "n_train": len(train_rows),
        "n_train_types": len(train_types),
        "n_test_only": len(test_rows),
        "n_test_only_types": len(test_types),
        "n_dev": len(dev_rows),
        "n_dev_types": len(dev_types),
        "n_eval_combined": len(eval_rows),
        "n_eval_combined_types": len(test_types | dev_types),
        "selection_sha256": _sha256_bytes(
            json.dumps([r["item_id"] for r in train_rows + eval_rows]).encode("utf-8")
        ),
    }
    return train_rows, eval_rows, manifest


def _uf_find(parent: list[int], x: int) -> int:
    """
    Find union-find root with path compression.
    """
    while parent[x] != x:
        parent[x] = parent[parent[x]]
        x = parent[x]
    return x


def _uf_union(parent: list[int], a: int, b: int) -> None:
    """
    Merge two union-find components.
    """
    ra, rb = _uf_find(parent, a), _uf_find(parent, b)
    if ra != rb:
        parent[rb] = ra


def _assign_wic_clusters(rows: list[dict]) -> None:
    """
    Assign connected-component cluster IDs uniting WiC pairs that share a lemma or any sentence.
    """
    parent = list(range(len(rows)))
    seen_key: dict[tuple[str, str], int] = {}
    for i, r in enumerate(rows):
        keys = [
            ("w", r["word"].lower()),
            ("s", r["sentence1"]),
            ("s", r["sentence2"]),
        ]
        for k in keys:
            if k in seen_key:
                _uf_union(parent, i, seen_key[k])
            else:
                seen_key[k] = i

    comp_map: dict[int, str] = {}
    for i, r in enumerate(rows):
        root = _uf_find(parent, i)
        if root not in comp_map:
            comp_map[root] = f"wic_c{len(comp_map)}"
        r["cluster_id"] = comp_map[root]


def load_wic_all_638() -> tuple[list[dict], dict]:
    """
    Load all 638 SuperGLUE WiC validation pairs with prefix, surface, and connected-component cluster metadata.
    """
    ds = load_dataset("aps/super_glue", "wic", split="validation")
    rows: list[dict] = []
    for idx, row in enumerate(ds):
        s1, s2 = str(row["sentence1"]), str(row["sentence2"])
        st1, en1 = int(row["start1"]), int(row["end1"])
        st2, en2 = int(row["start2"]), int(row["end2"])
        rows.append({
            "item_id": f"wic_{idx}",
            "word": str(row["word"]),
            "sentence1": s1,
            "start1": st1,
            "end1": en1,
            "sentence2": s2,
            "start2": st2,
            "end2": en2,
            "label": int(row["label"]),
            "identical_prefix": s1[:en1] == s2[:en2],
            "same_surface": s1[st1:en1] == s2[st2:en2],
            "starts_at_zero": (st1 == 0 or st2 == 0),
        })
    _assign_wic_clusters(rows)
    manifest = {
        "source": "aps/super_glue:wic:validation",
        "n_pairs": len(rows),
        "n_pos": sum(r["label"] for r in rows),
        "n_clusters": len({r["cluster_id"] for r in rows}),
        "n_identical_prefix": sum(int(r["identical_prefix"]) for r in rows),
        "selection_sha256": _sha256_bytes(json.dumps(rows, sort_keys=True).encode("utf-8")),
    }
    return rows, manifest


def load_flores_en_zh_997(pilot_prefix_n: int = 250) -> tuple[list[dict], dict]:
    """
    Load all 997 FLORES-200 EN-ZH validation pairs joined explicitly by `id` with URL cluster metadata.
    """
    en_ds = load_dataset("tomasmajercik/flores-parquet", name="eng_Latn", split="validation")
    zh_ds = load_dataset("tomasmajercik/flores-parquet", name="zho_Hans", split="validation")

    en_by_id = {int(r["id"]): r for r in en_ds}
    zh_by_id = {int(r["id"]): r for r in zh_ds}
    ids = sorted(en_by_id)
    assert ids == sorted(zh_by_id), "FLORES EN and ZH ID sets differ"

    pilot_urls = {str(en_ds[i]["URL"]) for i in range(min(pilot_prefix_n, len(en_ds)))}
    rows: list[dict] = []
    for pid in ids:
        er, zr = en_by_id[pid], zh_by_id[pid]
        url_en, url_zh = str(er["URL"]), str(zr["URL"])
        assert url_en == url_zh, f"FLORES URL mismatch at id={pid}: {url_en} != {url_zh}"
        en_txt = str(er["sentence"]).strip()
        zh_txt = str(zr["sentence"]).strip()
        rows.append({
            "item_id": f"flores_{pid}",
            "pair_id": pid,
            "en": en_txt,
            "zh": zh_txt,
            "url": url_en,
            "cluster_id": url_en,
            "unseen_url": url_en not in pilot_urls,
            "has_numeral_or_latin_in_zh": bool(_LATIN_OR_DIGIT_RE.search(zh_txt)),
        })

    manifest = {
        "source": "tomasmajercik/flores-parquet:eng_Latn+zho_Hans:validation",
        "n_pairs": len(rows),
        "n_unique_urls": len({r["url"] for r in rows}),
        "n_unseen_url_pairs": sum(int(r["unseen_url"]) for r in rows),
        "n_no_latin_or_numeral_zh": sum(int(not r["has_numeral_or_latin_in_zh"]) for r in rows),
        "selection_sha256": _sha256_bytes(json.dumps(rows, sort_keys=True).encode("utf-8")),
    }
    return rows, manifest


def char_spans_to_bpe_mask(
    offsets: list[tuple[int, int]],
    spans: list[tuple[int, int]],
    valid_mask: np.ndarray,
) -> np.ndarray:
    """
    Build a strict boolean BPE token mask covering possibly discontinuous character `spans`.
    """
    assert spans, "char_spans_to_bpe_mask requires at least one character span"
    mask = np.zeros(len(offsets), dtype=bool)
    max_tok_end = 0
    for idx, (s, e) in enumerate(offsets):
        if not valid_mask[idx] or e <= s:
            continue
        max_tok_end = max(max_tok_end, int(e))
        if any(s < sp_e and e > sp_s for sp_s, sp_e in spans):
            mask[idx] = True
    req_end = max(sp_e for _, sp_e in spans)
    assert max_tok_end >= req_end, f"BPE sequence truncated before span end ({max_tok_end} < {req_end})"
    assert mask.any(), f"Empty BPE mask for spans={spans}"
    return mask


def char_spans_to_utf8_byte_mask(
    text: str,
    spans: list[tuple[int, int]],
    seq_len: int,
    valid_mask: np.ndarray,
    has_bos: bool = True,
) -> np.ndarray:
    """
    Build a strict boolean UTF-8 byte mask covering possibly discontinuous character `spans` in BLT.
    """
    assert spans, "char_spans_to_utf8_byte_mask requires at least one character span"
    shift = 1 if has_bos else 0
    n_valid = int(valid_mask.sum())
    mask = np.zeros(seq_len, dtype=bool)
    for sp_s, sp_e in spans:
        b_s = len(text[:sp_s].encode("utf-8")) + shift
        b_e = len(text[:sp_e].encode("utf-8")) + shift
        assert b_e <= n_valid, f"BLT byte sequence truncated before span end ({b_e} > {n_valid})"
        mask[b_s:b_e] = True
    mask &= valid_mask
    assert mask.any(), f"Empty BLT byte mask for spans={spans}"
    return mask


def content_mask_qwen4(valid_mask: np.ndarray) -> np.ndarray:
    """
    Return full non-padding content mask for BOS-less Qwen4 (`add_bos_token=false`; never drops pos 0).
    """
    assert valid_mask.any(), "empty valid_mask"
    return valid_mask.astype(bool).copy()


def content_mask_blt(valid_mask: np.ndarray) -> np.ndarray:
    """
    Return non-padding content mask for BLT excluding its prepended BOS byte at index 0.
    """
    out = valid_mask.astype(bool).copy()
    if out.sum() > 1:
        out[0] = False
    assert out.any(), "empty BLT content mask"
    return out


def final_true_index_mask(span_mask: np.ndarray) -> np.ndarray:
    """
    Return a single-token boolean mask selecting the final `True` position in `span_mask`.
    """
    idx = np.flatnonzero(span_mask)
    assert idx.size > 0, "final_true_index_mask requires a non-empty span_mask"
    out = np.zeros_like(span_mask, dtype=bool)
    out[int(idx[-1])] = True
    return out
