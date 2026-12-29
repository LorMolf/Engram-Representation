"""
Frozen ACL 2027 benchmark dataset loaders with strict anti-trap invariants and SHA-256 manifests.

Implements the three-model audited evaluation suite (`frozen-acl-benchmark-suite`):
1. Seven-stream Domain BPB (`fineweb-edu`, `fineweb-2` official `test` in `cmn_Hani`, `tur_Latn`,
   `arb_Arab`, `hin_Deva`, `mbpp` `test`, `gsm8k` `test`), strictly disjoint from train/calibration.
2. Balanced Noisy HellaSwag (`1,000` seeded ActivityNet + WikiHow items, 5 context corruptions).
3. Full ARC-Challenge (`1,172` rows supporting variable 3/4/5 choice counts and numeric answer keys).
4. Audited XWinograd-ZH (`483` clean informative primary + `504` official, space-delimited suffix split).
5. Audited BLiMP (`67 x 200` nonidentical pairs, byte-length metadata, zero identical pairs).
6. Stratified PopQA (`4 x 400` global popularity quartiles proportionally stratified by relation without
   replacement, 15 frozen disjoint demonstrations, full alias lists, ambiguity flags).
7. Clean MMLU-Redux 2.0 (`5,330` `error_type == "ok"` items + 5 subject-specific `cais/mmlu` `dev` shots).
8. Full RACE-High (`3,498` questions with `1,045` passage cluster IDs).
9. Unambiguous Few-NERD (`8 x 500 = 4,000` globally unique normalized surfaces, final-token spans).
10. Official WiC (`train` 5,428 -> `validation` 638 with target-word offsets and component clusters).
11. Official FLORES+ / FLORES-200 `devtest` (`1,012` aligned rows across `EN, ZH, TR, AR, HI`).
12. Optional appendix PAWS (`train` seeded subset -> `validation` 8,000).
"""

from __future__ import annotations

from collections import Counter, defaultdict
import csv
import hashlib
import json
from pathlib import Path
import random
import re
import tarfile
import unicodedata
import urllib.request

from datasets import get_dataset_config_names, load_dataset
import numpy as np

from data.eval_splits import (
    CHINESE_CHAR_CAP,
    CODE_MATH_CHAR_CAP,
    FINEWEB_CHAR_CAP,
    FINEWEB_MAX_EVAL_DOCS,
    read_jsonl_rows,
)
from data.form_meaning_datasets import _assign_wic_clusters
from data.prepare_streams import perturb_text


FLORES200_OFFICIAL_TAR_URL = "https://dl.fbaipublicfiles.com/nllb/flores200_dataset.tar.gz"
FINEWEB2_EVAL_LANGS = ("cmn_Hani", "tur_Latn", "arb_Arab", "hin_Deva")
FLORES_DEFAULT_LANGS = ("eng_Latn", "cmn_Hans", "tur_Latn", "arb_Arab", "hin_Deva")
NOISY_PERTURBATIONS = ("antspeak", "drop", "randomcase", "repeat", "uppercase")
_PUNCT_ONLY_RE = re.compile(r"^[\W_]+$", flags=re.UNICODE)
_FEWNERD_COARSE_NAMES = (
    "O",
    "art",
    "building",
    "event",
    "location",
    "organization",
    "other",
    "person",
    "product",
)


def _sha256_obj(obj) -> str:
    """
    Compute deterministic SHA-256 hex digest of a JSON-serializable object.
    """
    payload = json.dumps(obj, sort_keys=True, ensure_ascii=False).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def _normalize_surface(text: str) -> str:
    """
    Apply NFKC, Unicode casefold, and whitespace collapse to an entity surface string.
    """
    return " ".join(unicodedata.normalize("NFKC", str(text)).casefold().split())


def _load_fineweb2_test_stream(
    data_dir: Path,
    lang: str,
    docs_per_stream: int,
    seed: int,
    excluded: set[str],
) -> list[str]:
    """
    Stream a deterministic seeded sample from the official `HuggingFaceFW/fineweb-2` `test` split.
    """
    cache_path = data_dir / "fw2_test_cache" / f"{lang}_test_s{seed}_n{docs_per_stream}.json"
    if cache_path.is_file() and not excluded:
        return json.loads(cache_path.read_text(encoding="utf-8"))

    char_cap = CHINESE_CHAR_CAP if lang == "cmn_Hani" else FINEWEB_CHAR_CAP
    pool_target = max(docs_per_stream * 4, 2000)
    ds = load_dataset("HuggingFaceFW/fineweb-2", name=lang, split="test", streaming=True)
    pool, seen = [], set()
    for row in ds:
        txt = str(row["text"]).strip()[:char_cap]
        if not txt or txt in seen or txt in excluded:
            continue
        seen.add(txt)
        pool.append(txt)
        if len(pool) >= pool_target:
            break

    rng = random.Random(f"{seed}:{lang}")
    rng.shuffle(pool)
    picked = pool[:docs_per_stream]
    if not excluded:
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        cache_path.write_text(json.dumps(picked, ensure_ascii=False), encoding="utf-8")
    return picked


def load_seven_stream_bpb_eval(
    data_dir: Path,
    docs_per_stream: int = 500,
    seed: int = 42,
    exclude_texts: set[str] | None = None,
) -> tuple[dict[str, list[str]], dict]:
    """
    Load 7 strictly disjoint evaluation streams (EN, ZH, TR, AR, HI, Python Code, Math GSM8K).
    """
    excluded = set(exclude_texts or set())
    fw_all = [row["text"][:FINEWEB_CHAR_CAP] for row in read_jsonl_rows(data_dir / "fineweb_edu_stream.jsonl", 0)]
    fw_cap = min(docs_per_stream, FINEWEB_MAX_EVAL_DOCS, len(fw_all))
    domains: dict[str, list[str]] = {"fineweb_en": [t for t in fw_all[:fw_cap] if t not in excluded]}

    for lang in FINEWEB2_EVAL_LANGS:
        domains[f"fw2_{lang}"] = _load_fineweb2_test_stream(data_dir, lang, docs_per_stream, seed, excluded)

    rng = random.Random(seed)
    mbpp = load_dataset("google-research-datasets/mbpp", "full", split="test")
    mbpp_idxs = list(range(len(mbpp)))
    rng.shuffle(mbpp_idxs)
    domains["python_code"] = [
        f"# {mbpp[i]['text']}\n{mbpp[i]['code']}"[:CODE_MATH_CHAR_CAP]
        for i in mbpp_idxs[: min(docs_per_stream, len(mbpp_idxs))]
    ]

    gsm = load_dataset("openai/gsm8k", "main", split="test")
    gsm_idxs = list(range(len(gsm)))
    rng.shuffle(gsm_idxs)
    domains["math_gsm8k"] = [
        f"Question: {gsm[i]['question']}\nSolution: {gsm[i]['answer']}"[:CODE_MATH_CHAR_CAP]
        for i in gsm_idxs[: min(docs_per_stream, len(gsm_idxs))]
    ]

    manifest = {
        "docs_per_stream": {k: len(v) for k, v in domains.items()},
        "utf8_bytes_per_stream": {k: sum(len(t.encode("utf-8")) for t in v) for k, v in domains.items()},
        "selection_sha256": _sha256_obj({k: [hashlib.md5(t.encode("utf-8")).hexdigest() for t in v] for k, v in domains.items()}),
    }
    return domains, manifest


def select_balanced_hellaswag_rows(raw_rows: list[dict], n_items: int = 1000, seed: int = 42) -> list[dict]:
    """
    Sample `n_items` HellaSwag rows balanced across source domains (`activitynet` vs. `wikihow`) with 5 context corruptions.
    """
    by_src: dict[str, list[tuple[int, dict]]] = defaultdict(list)
    for idx, row in enumerate(raw_rows):
        src = str(row.get("source_id", "")).split("~")[0] or "unknown"
        by_src[src].append((idx, row))

    rng = random.Random(seed)
    sources = sorted(by_src)
    for src in sources:
        rng.shuffle(by_src[src])

    per_src = n_items // max(len(sources), 1)
    chosen, leftovers = [], []
    for src in sources:
        chosen.extend(by_src[src][:per_src])
        leftovers.extend(by_src[src][per_src:])
    if len(chosen) < n_items:
        rng.shuffle(leftovers)
        chosen.extend(leftovers[: n_items - len(chosen)])
    chosen = chosen[:n_items]
    rng.shuffle(chosen)

    pert_rng = random.Random(seed)
    out: list[dict] = []
    for orig_idx, row in chosen:
        ctx = str(row["ctx"])
        out.append({
            "item_id": f"hellaswag_{orig_idx}",
            "source_domain": str(row.get("source_id", "")).split("~")[0],
            "ctx_clean": ctx,
            "endings": list(row["endings"]),
            "label": int(row["label"]),
            "perturbation_target": "context_only",
            "perturbations": {m: perturb_text(ctx, m, pert_rng) for m in NOISY_PERTURBATIONS},
        })
    return out


def load_noisy_hellaswag_balanced(n_items: int = 1000, seed: int = 42) -> tuple[list[dict], dict]:
    """
    Load balanced seeded HellaSwag validation rows with all 5 context-level BLT/H-Net corruptions.
    """
    ds = load_dataset("Rowan/hellaswag", split="validation")
    rows = select_balanced_hellaswag_rows(list(ds), n_items=n_items, seed=seed)
    src_counts = Counter(r["source_domain"] for r in rows)
    manifest = {
        "source": "Rowan/hellaswag:validation",
        "n_items": len(rows),
        "source_domain_counts": dict(sorted(src_counts.items())),
        "perturbation_target": "context_only",
        "selection_sha256": _sha256_obj([r["item_id"] for r in rows]),
    }
    return rows, manifest


def parse_arc_rows(raw_rows: list[dict]) -> list[dict]:
    """
    Convert ARC-Challenge rows preserving variable choice counts (3/4/5) and native answer keys (letters or digits).
    """
    out: list[dict] = []
    for idx, row in enumerate(raw_rows):
        choices = row["choices"]
        labels = [str(x) for x in choices["label"]]
        texts = [str(x) for x in choices["text"]]
        ans_key = str(row["answerKey"])
        assert ans_key in labels, f"ARC answerKey {ans_key!r} not in labels {labels!r} at row {idx}"
        out.append({
            "item_id": f"arc_{row.get('id', idx)}",
            "ctx": f"Question: {row['question']}\nAnswer:",
            "endings": texts,
            "choice_labels": labels,
            "label": labels.index(ans_key),
        })
    return out


def load_arc_challenge_full() -> tuple[list[dict], dict]:
    """
    Load all 1,172 official `allenai/ai2_arc` ARC-Challenge test items with variable choice count support.
    """
    ds = load_dataset("allenai/ai2_arc", "ARC-Challenge", split="test")
    rows = parse_arc_rows(list(ds))
    choice_hist = Counter(len(r["endings"]) for r in rows)
    manifest = {
        "source": "allenai/ai2_arc:ARC-Challenge:test",
        "n_items": len(rows),
        "choice_count_distribution": {str(k): int(v) for k, v in sorted(choice_hist.items())},
        "selection_sha256": _sha256_obj([r["item_id"] for r in rows]),
    }
    return rows, manifest


def parse_xwinograd_zh_rows(raw_rows: list[dict]) -> list[dict]:
    """
    Split Chinese XWinograd items on `_` into `(prefix, options, suffix)` and flag degenerate rows.
    """
    out: list[dict] = []
    for idx, row in enumerate(raw_rows):
        sent = str(row["sentence"])
        assert sent.count("_") == 1, f"expected exactly one '_' placeholder at idx={idx}, got {sent!r}"
        prefix, suffix = sent.split("_", 1)
        opt1, opt2 = str(row["option1"]), str(row["option2"])
        label = int(row["answer"]) - 1
        assert label in (0, 1), f"unexpected XWinograd label {row['answer']!r} at idx={idx}"

        identical_opts = opt1 == opt2
        punct_only_suffix = (not suffix.strip()) or bool(_PUNCT_ONLY_RE.match(suffix.strip()))
        b1, b2 = len(opt1.encode("utf-8")), len(opt2.encode("utf-8"))
        c1, c2 = len(opt1), len(opt2)
        out.append({
            "item_id": f"xwinograd_zh_{idx}",
            "prefix": prefix,
            "options": [opt1, opt2],
            "suffix": suffix,
            "label": label,
            "identical_options": identical_opts,
            "punct_only_suffix": punct_only_suffix,
            "is_clean_483": (not identical_opts) and (not punct_only_suffix),
            "longer_utf8_credit": 0.5 if b1 == b2 else float((1 if b2 > b1 else 0) == label),
            "longer_char_credit": 0.5 if c1 == c2 else float((1 if c2 > c1 else 0) == label),
        })
    return out


def load_xwinograd_zh_audited() -> tuple[list[dict], dict]:
    """
    Load all 504 `Muennighoff/xwinograd` `zh` test rows with clean-483 flags and length-baseline diagnostics.
    """
    ds = load_dataset("Muennighoff/xwinograd", "zh", split="test")
    rows = parse_xwinograd_zh_rows(list(ds))
    clean_rows = [r for r in rows if r["is_clean_483"]]
    manifest = {
        "source": "Muennighoff/xwinograd:zh:test",
        "n_total": len(rows),
        "n_clean": len(clean_rows),
        "n_identical_options": sum(int(r["identical_options"]) for r in rows),
        "n_punct_only_suffix": sum(int(r["punct_only_suffix"]) for r in rows),
        "longer_utf8_baseline_all": float(np.mean([r["longer_utf8_credit"] for r in rows])),
        "longer_utf8_baseline_clean": float(np.mean([r["longer_utf8_credit"] for r in clean_rows])),
        "selection_sha256": _sha256_obj([r["item_id"] for r in rows]),
    }
    return rows, manifest


def sample_blimp_paradigm(
    paradigm: str,
    raw_rows: list[dict],
    per_paradigm: int = 200,
    seed: int = 42,
) -> tuple[list[dict], int]:
    """
    Deduplicate and remove identical good/bad BLiMP pairs before deterministic seeded sampling.
    """
    seen: set[tuple[str, str]] = set()
    valid: list[tuple[int, dict]] = []
    n_identical = 0
    for idx, row in enumerate(raw_rows):
        good, bad = str(row["sentence_good"]), str(row["sentence_bad"])
        if good == bad:
            n_identical += 1
            continue
        if (good, bad) in seen:
            continue
        seen.add((good, bad))
        valid.append((idx, row))

    rng = random.Random(f"{seed}:{paradigm}")
    rng.shuffle(valid)
    out: list[dict] = []
    for orig_idx, row in valid[: min(per_paradigm, len(valid))]:
        good, bad = str(row["sentence_good"]), str(row["sentence_bad"])
        gb, bb = len(good.encode("utf-8")), len(bad.encode("utf-8"))
        out.append({
            "item_id": f"blimp_{paradigm}_{orig_idx}",
            "paradigm": paradigm,
            "linguistics_term": str(row.get("linguistics_term", "")),
            "sentence_good": good,
            "sentence_bad": bad,
            "good_bytes": gb,
            "bad_bytes": bb,
            "equal_byte_len": gb == bb,
        })
    return out, n_identical


def load_blimp_audited(per_paradigm: int = 200, seed: int = 42) -> tuple[list[dict], dict]:
    """
    Load all 67 native Parquet BLiMP paradigms with identical pairs removed and seeded per-paradigm sampling.
    """
    configs = sorted(get_dataset_config_names("nyu-mll/blimp"))
    all_rows: list[dict] = []
    total_identical = 0
    for cfg in configs:
        ds = load_dataset("nyu-mll/blimp", cfg, split="train")
        sampled, n_id = sample_blimp_paradigm(cfg, list(ds), per_paradigm=per_paradigm, seed=seed)
        all_rows.extend(sampled)
        total_identical += n_id

    manifest = {
        "source": "nyu-mll/blimp:all_67_configs",
        "n_paradigms": len(configs),
        "n_items": len(all_rows),
        "n_identical_removed": total_identical,
        "n_equal_byte_len": sum(int(r["equal_byte_len"]) for r in all_rows),
        "selection_sha256": _sha256_obj([r["item_id"] for r in all_rows]),
    }
    return all_rows, manifest


def _parse_popqa_aliases(raw_val) -> list[str]:
    """
    Parse PopQA `possible_answers` (JSON-encoded list or Python list) into a list of non-empty strings.
    """
    items = raw_val if isinstance(raw_val, list) else json.loads(str(raw_val))
    return [str(x).strip() for x in items if str(x).strip()]


def _quartile_bin(val: int, cutpoints: tuple[float, float, float]) -> int:
    """
    Assign integer popularity `val` to quartile bin `0..3` given `(q25, q50, q75)`.
    """
    q25, q50, q75 = cutpoints
    if val <= q25:
        return 0
    if val <= q50:
        return 1
    return 2 if val <= q75 else 3


def _select_popqa_demos(parsed_rows: list[dict], n_shots: int, rng: random.Random) -> list[dict]:
    """
    Pick `n_shots` PopQA demonstrations spanning distinct relations from unambiguous rows first.
    """
    by_prop: dict[str, list[dict]] = defaultdict(list)
    for rec in parsed_rows:
        by_prop[rec["prop"]].append(rec)

    demos, demo_q, demo_subj = [], set(), set()
    for prop in sorted(by_prop, key=lambda p: (-len(by_prop[p]), p)):
        cands = [r for r in by_prop[prop] if r["is_unambiguous_question"]]
        rng.shuffle(cands)
        for rec in cands:
            if rec["question"] in demo_q or rec["subj_id"] in demo_subj:
                continue
            demos.append(rec)
            demo_q.add(rec["question"])
            demo_subj.add(rec["subj_id"])
            break
        if len(demos) >= n_shots:
            break
    return demos


def _sample_popqa_quartile(q_pool: list[dict], per_quartile: int, rng: random.Random) -> tuple[list[dict], dict[str, int]]:
    """
    Draw up to `per_quartile` items proportionally by relation without replacement, preserving scarce relations.
    """
    by_prop: dict[str, list[dict]] = defaultdict(list)
    for rec in q_pool:
        by_prop[rec["prop"]].append(rec)
    for p_rows in by_prop.values():
        rng.shuffle(p_rows)

    target = min(per_quartile, len(q_pool))
    shares = {p: (len(v) / max(len(q_pool), 1)) * target for p, v in by_prop.items()}
    alloc = {p: min(len(by_prop[p]), int(shares[p])) for p in by_prop}
    for p in sorted(by_prop):
        if alloc[p] == 0 and len(by_prop[p]) > 0 and sum(alloc.values()) < target:
            alloc[p] = 1

    rem = target - sum(alloc.values())
    if rem > 0:
        order = sorted(by_prop, key=lambda p: (-(shares[p] - int(shares[p])), p))
        while rem > 0:
            progressed = False
            for p in order:
                if rem > 0 and alloc[p] < len(by_prop[p]):
                    alloc[p] += 1
                    rem -= 1
                    progressed = True
            if not progressed:
                break
    elif rem < 0:
        for p in sorted(by_prop, key=lambda k: (-alloc[k], k)):
            while rem < 0 and alloc[p] > 1:
                alloc[p] -= 1
                rem += 1

    picked = [rec for p in sorted(by_prop) for rec in by_prop[p][: alloc[p]]]
    rng.shuffle(picked)
    return picked, {p: alloc[p] for p in sorted(alloc) if alloc[p] > 0}


def stratify_popqa_rows(
    raw_rows: list[dict],
    per_quartile: int = 400,
    n_shots: int = 15,
    seed: int = 42,
) -> tuple[list[dict], list[dict], dict]:
    """
    Freeze `n_shots` disjoint demonstrations and draw `4 x per_quartile` PopQA rows across global popularity quartiles.
    """
    q_counts = Counter(str(r["question"]).strip() for r in raw_rows)
    pops = np.asarray([int(r["s_pop"]) for r in raw_rows], dtype=np.float64)
    cuts = tuple(float(x) for x in np.quantile(pops, [0.25, 0.50, 0.75]))

    parsed: list[dict] = []
    for idx, row in enumerate(raw_rows):
        aliases = _parse_popqa_aliases(row["possible_answers"])
        q_str = str(row["question"]).strip()
        if not q_str or not aliases:
            continue
        parsed.append({
            "item_id": f"popqa_{row.get('id', idx)}",
            "question": q_str,
            "subj": str(row.get("subj", "")).strip(),
            "subj_id": str(row.get("subj_id", row.get("subj", idx))),
            "prop": str(row.get("prop", "")).strip(),
            "s_pop": int(row["s_pop"]),
            "pop_quartile": _quartile_bin(int(row["s_pop"]), cuts),
            "possible_answers": aliases,
            "is_unambiguous_question": q_counts[q_str] == 1,
        })

    rng = random.Random(seed)
    demos = _select_popqa_demos(parsed, n_shots=n_shots, rng=rng)
    demo_q, demo_subj = {d["question"] for d in demos}, {d["subj_id"] for d in demos}
    eval_pool = [r for r in parsed if r["question"] not in demo_q and r["subj_id"] not in demo_subj]

    selected, cell_counts = [], {}
    for q_idx in range(4):
        q_picked, counts = _sample_popqa_quartile([r for r in eval_pool if r["pop_quartile"] == q_idx], per_quartile, rng)
        selected.extend(q_picked)
        cell_counts[f"Q{q_idx + 1}"] = counts
    rng.shuffle(selected)

    manifest = {
        "source": "akariasai/PopQA:test",
        "n_demos": len(demos),
        "n_eval": len(selected),
        "global_quartile_cutpoints": list(cuts),
        "n_relations_in_eval": len({r["prop"] for r in selected}),
        "n_unambiguous_in_eval": sum(int(r["is_unambiguous_question"]) for r in selected),
        "quartile_relation_counts": cell_counts,
        "demo_ids": [r["item_id"] for r in demos],
        "selection_sha256": _sha256_obj([r["item_id"] for r in selected]),
    }
    return demos, selected, manifest


def load_popqa_stratified_1600(per_quartile: int = 400, n_shots: int = 15, seed: int = 42) -> tuple[list[dict], list[dict], dict]:
    """
    Load 15 frozen disjoint demos and `4 x per_quartile` PopQA test rows stratified across global popularity quartiles.
    """
    ds = load_dataset("akariasai/PopQA", split="test")
    return stratify_popqa_rows(list(ds), per_quartile=per_quartile, n_shots=n_shots, seed=seed)


def format_mmlu_example(question: str, choices: list[str], answer_idx: int | None = None) -> str:
    """
    Format one standard 4-choice MMLU question block with `A`–`D` labels and `Answer:` suffix.
    """
    letters = ("A", "B", "C", "D")
    lines = [str(question).strip()] + [f"{lt}. {str(ch).strip()}" for lt, ch in zip(letters, choices)]
    lines.append("Answer:" if answer_idx is None else f"Answer: {letters[int(answer_idx)]}")
    return "\n".join(lines)


def load_mmlu_redux_clean() -> tuple[list[dict], dict]:
    """
    Load all human-annotated clean (`error_type == "ok"`) MMLU-Redux 2.0 rows paired with 5-shot `cais/mmlu` `dev` prompts.
    """
    subjects = sorted(get_dataset_config_names("edinburgh-dawg/mmlu-redux-2.0"))
    rows: list[dict] = []
    for subj in subjects:
        redux_ds = load_dataset("edinburgh-dawg/mmlu-redux-2.0", subj, split="test")
        dev_ds = load_dataset("cais/mmlu", subj, split="dev")
        header = f"The following are multiple choice questions (with answers) about {subj.replace('_', ' ')}.\n\n"
        shots = "\n\n".join(format_mmlu_example(d["question"], list(d["choices"]), int(d["answer"])) for d in dev_ds)
        prefix = f"{header}{shots}\n\n"

        for idx, row in enumerate(redux_ds):
            if str(row.get("error_type", "")).strip() != "ok":
                continue
            choices = [str(c) for c in row["choices"]]
            ans = int(row["answer"])
            assert len(choices) == 4 and 0 <= ans < 4, f"invalid MMLU-Redux row {subj}:{idx}"
            tuple_hash = _sha256_obj([str(row["question"]).strip(), choices])[:16]
            rows.append({
                "item_id": f"mmlu_redux_{subj}_{idx}",
                "subject": subj,
                "prompt": prefix + format_mmlu_example(row["question"], choices, answer_idx=None),
                "label": ans,
                "cluster_id": f"mmlu_t_{tuple_hash}",
            })

    manifest = {
        "source": "edinburgh-dawg/mmlu-redux-2.0:ok+cais/mmlu:dev",
        "n_subjects": len(subjects),
        "n_items": len(rows),
        "n_unique_tuple_clusters": len({r["cluster_id"] for r in rows}),
        "selection_sha256": _sha256_obj([r["item_id"] for r in rows]),
    }
    return rows, manifest


def load_race_high_full() -> tuple[list[dict], dict]:
    """
    Load all 3,498 `ehovy/race` `high` `test` questions with exact passage cluster IDs for zero-shot MC scoring.
    """
    ds = load_dataset("ehovy/race", "high", split="test")
    letters = ("A", "B", "C", "D")
    rows: list[dict] = []
    for idx, row in enumerate(ds):
        article = str(row["article"]).strip()
        question = str(row["question"]).strip()
        options = [str(o).strip() for o in row["options"]]
        ans_letter = str(row["answer"]).strip().upper()
        assert len(options) == 4 and ans_letter in letters, f"unexpected RACE row at idx={idx}"
        passage_hash = hashlib.sha256(article.encode("utf-8")).hexdigest()[:16]
        opt_block = "\n".join(f"{lt}. {op}" for lt, op in zip(letters, options))
        rows.append({
            "item_id": f"race_high_{row.get('example_id', idx)}_{idx}",
            "prompt": f"Article:\n{article}\n\nQuestion: {question}\n{opt_block}\nAnswer:",
            "label": letters.index(ans_letter),
            "cluster_id": f"race_p_{passage_hash}",
        })

    manifest = {
        "source": "ehovy/race:high:test",
        "n_items": len(rows),
        "n_passage_clusters": len({r["cluster_id"] for r in rows}),
        "protocol_note": "zero-shot adaptation of DeepSeek Engram 5-shot Table 1 sensitivity test",
        "selection_sha256": _sha256_obj([r["item_id"] for r in rows]),
    }
    return rows, manifest


def _collect_few_nerd_sentence_mentions(sent_idx: int, row: dict) -> list[dict]:
    """
    Extract all maximal contiguous entity mentions and exact character offsets from one Few-NERD sentence.
    """
    tokens = [str(t) for t in row["tokens"]]
    coarse = [int(c) for c in row["ner_tags"]]
    fine = [int(f) for f in row["fine_ner_tags"]]
    if not tokens:
        return []

    parts, tok_spans, cursor = [], [], 0
    for tok in tokens:
        if parts:
            parts.append(" ")
            cursor += 1
        start = cursor
        parts.append(tok)
        cursor += len(tok)
        tok_spans.append((start, cursor))
    sent_text = "".join(parts)

    out, i, n = [], 0, len(tokens)
    while i < n:
        c_id, f_id = coarse[i], fine[i]
        if c_id <= 0 or c_id >= len(_FEWNERD_COARSE_NAMES):
            i += 1
            continue
        j = i + 1
        while j < n and fine[j] == f_id and coarse[j] == c_id:
            j += 1
        char_s, char_e = tok_spans[i][0], tok_spans[j - 1][1]
        surface = sent_text[char_s:char_e]
        norm = _normalize_surface(surface)
        if norm:
            out.append({
                "item_id": f"fewnerd_{sent_idx}_{i}_{j}",
                "sentence_id": f"sent_{sent_idx}",
                "text": sent_text,
                "surface": surface,
                "norm_surface": norm,
                "coarse_type": _FEWNERD_COARSE_NAMES[c_id],
                "coarse_id": c_id - 1,
                "char_start": char_s,
                "char_end": char_e,
            })
        i = j
    return out


def extract_few_nerd_unique_mentions(
    raw_rows: list[dict],
    per_type: int = 500,
    seed: int = 42,
) -> tuple[list[dict], dict]:
    """
    Extract globally unique, unambiguous Few-NERD entity mentions (1 mention per surface string, 8 coarse types).
    """
    surface_types: dict[str, set[str]] = defaultdict(set)
    candidates: list[dict] = []
    for sent_idx, row in enumerate(raw_rows):
        for rec in _collect_few_nerd_sentence_mentions(sent_idx, row):
            surface_types[rec["norm_surface"]].add(rec["coarse_type"])
            candidates.append(rec)

    ambiguous = {s for s, types in surface_types.items() if len(types) > 1}
    by_type_surface: dict[str, dict[str, list[dict]]] = defaultdict(lambda: defaultdict(list))
    for rec in candidates:
        if rec["norm_surface"] not in ambiguous:
            by_type_surface[rec["coarse_type"]][rec["norm_surface"]].append(rec)

    rng = random.Random(seed)
    selected, type_counts = [], {}
    for ctype in _FEWNERD_COARSE_NAMES[1:]:
        surfaces = sorted(by_type_surface[ctype])
        rng.shuffle(surfaces)
        picked = surfaces[: min(per_type, len(surfaces))]
        type_counts[ctype] = len(picked)
        for surf in picked:
            occs = sorted(by_type_surface[ctype][surf], key=lambda r: r["item_id"])
            rng.shuffle(occs)
            selected.append(occs[0])
    rng.shuffle(selected)

    manifest = {
        "source": "DFKI-SLT/few-nerd:supervised:test",
        "n_ambiguous_surfaces_excluded": len(ambiguous),
        "n_items": len(selected),
        "n_unique_surfaces": len({r["norm_surface"] for r in selected}),
        "n_unique_sentences": len({r["sentence_id"] for r in selected}),
        "per_type_counts": type_counts,
        "selection_sha256": _sha256_obj([r["item_id"] for r in selected]),
    }
    return selected, manifest


def load_few_nerd_unique_4000(per_type: int = 500, seed: int = 42) -> tuple[list[dict], dict]:
    """
    Load `8 x per_type` globally unique, unambiguous Few-NERD test entity mentions (matching Engram Sec. 6.1.2).
    """
    ds = load_dataset("DFKI-SLT/few-nerd", "supervised", split="test")
    return extract_few_nerd_unique_mentions(list(ds), per_type=per_type, seed=seed)


def _load_wic_split_rows(split_name: str) -> list[dict]:
    """
    Load one SuperGLUE WiC split with target-word offsets and connected-component cluster IDs.
    """
    ds = load_dataset("aps/super_glue", "wic", split=split_name)
    out = [
        {
            "item_id": f"wic_{split_name}_{idx}",
            "word": str(row["word"]),
            "sentence1": str(row["sentence1"]),
            "start1": int(row["start1"]),
            "end1": int(row["end1"]),
            "sentence2": str(row["sentence2"]),
            "start2": int(row["start2"]),
            "end2": int(row["end2"]),
            "label": int(row["label"]),
        }
        for idx, row in enumerate(ds)
    ]
    _assign_wic_clusters(out)
    return out


def load_wic_train_val() -> tuple[list[dict], list[dict], dict]:
    """
    Load official SuperGLUE WiC `train` (5,428) and `validation` (638) with target-word spans and cluster IDs.
    """
    train_rows = _load_wic_split_rows("train")
    val_rows = _load_wic_split_rows("validation")
    manifest = {
        "source": "aps/super_glue:wic:train+validation",
        "n_train": len(train_rows),
        "n_val": len(val_rows),
        "n_val_clusters": len({r["cluster_id"] for r in val_rows}),
        "selection_sha256": _sha256_obj([r["item_id"] for r in val_rows]),
    }
    return train_rows, val_rows, manifest


def _ensure_flores200_official(cache_dir: Path) -> Path:
    """
    Download and extract Meta's official ungated FLORES-200 archive into `cache_dir` if missing.
    """
    cache_dir.mkdir(parents=True, exist_ok=True)
    root_dir = cache_dir / "flores200_dataset"
    devtest_dir = root_dir / "devtest"
    meta_path = root_dir / "metadata_devtest.tsv"
    if devtest_dir.is_dir() and (devtest_dir / "eng_Latn.devtest").is_file() and meta_path.is_file():
        return root_dir

    tar_path = cache_dir / "flores200_dataset.tar.gz"
    parent_tar = cache_dir.parent / "flores200_dataset.tar.gz"
    if not tar_path.is_file() and parent_tar.is_file():
        tar_path = parent_tar
    elif not tar_path.is_file():
        tmp = tar_path.with_suffix(".tmp")
        urllib.request.urlretrieve(FLORES200_OFFICIAL_TAR_URL, tmp)
        tmp.replace(tar_path)
    with tarfile.open(tar_path, "r:gz") as tf:
        tf.extractall(cache_dir)
    assert devtest_dir.is_dir() and meta_path.is_file(), (
        f"FLORES-200 devtest sentences or metadata_devtest.tsv missing after extraction in {cache_dir}"
    )
    return root_dir


def load_flores_official_multilang(
    cache_dir: Path,
    languages: tuple[str, ...] = FLORES_DEFAULT_LANGS,
) -> tuple[dict[str, list[str]], list[str], dict]:
    """
    Load all 1,012 official FLORES-200 `devtest` sentences and their 281 document-URL cluster IDs.
    """
    root_dir = _ensure_flores200_official(cache_dir)
    devtest_dir = root_dir / "devtest"
    f200_map = {"cmn_Hans": "zho_Hans"}
    texts_by_lang = {
        lang: [
            ln.strip()
            for ln in (devtest_dir / f"{f200_map.get(lang, lang)}.devtest").read_text(encoding="utf-8").splitlines()
            if ln.strip()
        ]
        for lang in languages
    }
    n_rows = len(texts_by_lang[languages[0]])
    assert all(len(v) == n_rows for v in texts_by_lang.values()), "FLORES-200 language length mismatch"

    meta_lines = (root_dir / "metadata_devtest.tsv").read_text(encoding="utf-8").splitlines()
    meta_rows = list(csv.DictReader(meta_lines, delimiter="\t"))
    assert len(meta_rows) == n_rows, f"metadata_devtest.tsv length {len(meta_rows)} != {n_rows}"
    urls = [str(row["URL"]).strip() for row in meta_rows]
    n_clusters = len(set(urls))
    assert 100 <= n_clusters < n_rows, f"unexpected FLORES-200 document URL cluster count: {n_clusters}"

    return texts_by_lang, urls, {
        "release": "meta_official_flores200:devtest",
        "source_url": FLORES200_OFFICIAL_TAR_URL,
        "languages": list(languages),
        "n_sentences": n_rows,
        "n_clusters": n_clusters,
        "cluster_unit": "official_document_url",
        "selection_sha256": _sha256_obj(texts_by_lang[languages[0]]),
    }


def _pack_paws_rows(ds, idxs: list[int], prefix: str) -> list[dict]:
    """
    Pack selected PAWS dataset indices into uniform pair dictionaries.
    """
    return [
        {
            "item_id": f"paws_{prefix}_{i}",
            "sentence1": str(ds[i]["sentence1"]),
            "sentence2": str(ds[i]["sentence2"]),
            "label": int(ds[i]["label"]),
        }
        for i in idxs
    ]


def _uf_find(parent: list[int], x: int) -> int:
    """
    Find the disjoint-set root of node `x` with path halving.
    """
    while parent[x] != x:
        parent[x] = parent[parent[x]]
        x = parent[x]
    return x


def assign_paws_sentence_clusters(rows: list[dict], prefix: str = "paws_c") -> list[dict]:
    """
    Assign connected-component `cluster_id` values via union-find across pairs sharing `sentence1` or `sentence2`.
    """
    parent = list(range(len(rows)))
    seen: dict[str, int] = {}
    for idx, row in enumerate(rows):
        for sent in (row["sentence1"], row["sentence2"]):
            key = sent.strip().lower()
            if key in seen:
                ra, rb = _uf_find(parent, idx), _uf_find(parent, seen[key])
                if ra != rb:
                    parent[rb] = ra
            else:
                seen[key] = idx

    comp_map: dict[int, str] = {}
    for idx, row in enumerate(rows):
        root = _uf_find(parent, idx)
        if root not in comp_map:
            comp_map[root] = f"{prefix}_{len(comp_map)}"
        row["cluster_id"] = comp_map[root]
    return rows


def load_paws_train_val(max_train: int = 5000, seed: int = 42) -> tuple[list[dict], list[dict], dict]:
    """
    Load optional appendix PAWS `train` (seeded subset) and full `validation` (8,000 pairs) with sentence-component clusters.
    """
    tr_ds = load_dataset("google-research-datasets/paws", "labeled_final", split="train")
    va_ds = load_dataset("google-research-datasets/paws", "labeled_final", split="validation")
    rng = random.Random(seed)
    tr_idxs = list(range(len(tr_ds)))
    rng.shuffle(tr_idxs)

    train_rows = assign_paws_sentence_clusters(_pack_paws_rows(tr_ds, tr_idxs[: min(max_train, len(tr_idxs))], "train"), "paws_tr_c")
    val_rows = assign_paws_sentence_clusters(_pack_paws_rows(va_ds, list(range(len(va_ds))), "val"), "paws_va_c")
    manifest = {
        "source": "google-research-datasets/paws:labeled_final:train+validation",
        "n_train": len(train_rows),
        "n_val": len(val_rows),
        "n_val_clusters": len({r["cluster_id"] for r in val_rows}),
        "selection_sha256": _sha256_obj([r["item_id"] for r in val_rows]),
    }
    return train_rows, val_rows, manifest
