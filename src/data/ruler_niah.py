"""
Verbatim `hsiehjackson/RULER` `niah_multiquery` long-context dataset generator and scorer.

Implements the exact RULER multi-query needle-in-a-haystack (`4` keys, `1` 7-digit value per key,
`4` queried keys simultaneously) benchmark across target lengths (`4096, 8192, 16384` tokens,
`200` items per length, `tokens_to_generate=128`) using Paul Graham essays, `wonderwords`
`adj-noun` keys, 40-grid depth placement at sentence boundaries, and tokenizer-aware binary
search so every prompt strictly fits within `L - tokens_to_generate` tokens.

Usage:
    from data.ruler_niah import load_ruler_mq_niah, score_ruler_prediction
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
import random
import re
import urllib.request

import numpy as np


# Official NVIDIA/RULER essay URL manifest containing 49 direct plain-text Paul Graham essays.
RULER_ESSAY_URLS_SOURCE = (
    "https://raw.githubusercontent.com/NVIDIA/RULER/main/scripts/data/synthetic/json/PaulGrahamEssays_URLs.txt"
)

# Verbatim NVIDIA/RULER `niah_multiquery` needle and prompt templates.
RULER_NEEDLE_TEMPLATE = "One of the special magic numbers for {key} is: {value}."
RULER_PROMPT_TEMPLATE = (
    "Some special magic numbers are hidden within the following text. "
    "Make sure to memorize it. I will quiz you about the numbers afterwards.\n"
    "{context}\n"
    "What are all the special magic numbers for {query} mentioned in the provided text? "
    "The special magic numbers for {query} mentioned in the provided text are"
)

# Official RULER 40-point depth percentile grid (`0..100`).
RULER_DEPTHS = tuple(int(round(x)) for x in np.linspace(0, 100, num=40, endpoint=True))

# Default long-context evaluation lengths, item count, and generation budget for Pass D.
RULER_DEFAULT_LENGTHS = (4096, 8192, 16384)
RULER_DEFAULT_ITEMS_PER_LENGTH = 200
RULER_TOKENS_TO_GENERATE = 128
RULER_NUM_NEEDLES = 4

# Abbreviations that must not terminate a sentence during deterministic boundary splitting.
_ABBREV_RE = re.compile(
    r"\b(?:Mr|Mrs|Ms|Dr|Prof|Sr|Jr|St|vs|etc|e\.g|i\.e|U\.S|U\.K|Inc|Ltd|Jan|Feb|Mar|Apr|Jun|Jul|Aug|Sep|Oct|Nov|Dec)\.$"
)
_SENT_SPLIT_RE = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9\"'(])")

# Synthetic offline essay paragraphs used exclusively in `dry_run=True` unit tests.
_DRY_RUN_ESSAY_PARAGRAPHS = (
    "Good software emerges from iterating rapidly on real users' problems rather than guessing requirements in isolation. "
    "Teams that measure latency and correctness every day catch regressions before they compound into architectural debt. "
    "Writing short essays forces clarity of thought because vague intuitions collapse as soon as they meet plain sentences.",
    "Startups often succeed by noticing small shifts in hardware capability that incumbents dismiss as toys. "
    "When memory bandwidth improves by an order of magnitude, algorithms that seemed impractical suddenly become obvious. "
    "Keeping prototypes small makes it effortless to throw away false starts and double down on what actually works.",
    "Reading carefully across history, mathematics, and engineering builds a library of transferable mental models. "
    "Most breakthroughs look surprising only until someone explains the underlying constraint in one direct paragraph. "
    "Clear interfaces outlast clever tricks because another engineer can inspect and verify every invariant at a glance.",
)

_DRY_RUN_ADJS = (
    "amber", "ancient", "bright", "brisk", "calm", "cedar", "clear", "clever",
    "coastal", "cobalt", "crisp", "curious", "deep", "eager", "emerald", "faint",
    "gentle", "golden", "granite", "hollow", "ivory", "keen", "lively", "lunar",
    "mellow", "misty", "noble", "northern", "ochre", "patient", "plain", "quiet",
    "rapid", "rustic", "silver", "steady", "swift", "tidal", "velvet", "winter",
)
_DRY_RUN_NOUNS = (
    "acorn", "anchor", "arch", "atlas", "badger", "beacon", "birch", "bridge",
    "canyon", "cedar", "cliff", "compass", "creek", "delta", "falcon", "ferry",
    "forest", "glacier", "harbor", "heron", "island", "lantern", "ledger", "meadow",
    "mesa", "miller", "needle", "orchard", "osprey", "pebble", "pillar", "prism",
    "quarry", "ridge", "river", "sparrow", "summit", "timber", "valley", "willow",
)


def split_sentences(text: str) -> list[str]:
    """
    Split essay text into sentence-like spans without external `nltk_data` downloads.
    """
    collapsed = re.sub(r"\s+", " ", text).strip()
    if not collapsed:
        return []
    raw_parts = _SENT_SPLIT_RE.split(collapsed)
    merged: list[str] = []
    for part in raw_parts:
        clean = part.strip()
        if not clean:
            continue
        if merged and _ABBREV_RE.search(merged[-1]):
            merged[-1] = f"{merged[-1]} {clean}"
        else:
            merged.append(clean)
    return merged


def ensure_paul_graham_essays(cache_dir: Path | str = ".cache/ruler", dry_run: bool = False) -> tuple[str, str]:
    """
    Load or download and SHA-256 verify the compiled Paul Graham essays JSON in `cache_dir`.

    Args:
        cache_dir: Directory storing `PaulGrahamEssays.json`.
        dry_run: When True and cache is absent, return synthetic offline essay text with zero network calls.

    Returns:
        Tuple `(essay_text, sha256_hex)`.
    """
    root = Path(cache_dir)
    json_path = root / "PaulGrahamEssays.json"
    if json_path.is_file():
        text = str(json.loads(json_path.read_text(encoding="utf-8"))["text"])
        assert len(text.split()) >= 100, f"corrupt PaulGrahamEssays.json at {json_path}"
        return text, hashlib.sha256(text.encode("utf-8")).hexdigest()

    if dry_run:
        text = " ".join(_DRY_RUN_ESSAY_PARAGRAPHS * 120)
        return text, hashlib.sha256(text.encode("utf-8")).hexdigest()

    req = urllib.request.Request(RULER_ESSAY_URLS_SOURCE, headers={"User-Agent": "engram-representation"})
    with urllib.request.urlopen(req, timeout=30) as resp:
        all_urls = [line.strip() for line in resp.read().decode("utf-8").splitlines() if line.strip()]

    txt_urls = sorted((u for u in all_urls if u.endswith(".txt")), key=lambda u: u.rsplit("/", 1)[-1])
    assert txt_urls, "failed to locate .txt essay URLs in NVIDIA/RULER manifest"

    essays: list[str] = []
    for url in txt_urls:
        ereq = urllib.request.Request(url, headers={"User-Agent": "engram-representation"})
        with urllib.request.urlopen(ereq, timeout=30) as eresp:
            body = eresp.read().decode("utf-8", errors="ignore").strip()
            if body:
                essays.append(body)

    compiled = "\n\n".join(essays)
    assert len(compiled.split()) >= 20000, f"expected >=20,000 Paul Graham essay words, got {len(compiled.split())}"
    root.mkdir(parents=True, exist_ok=True)
    tmp = json_path.with_suffix(".tmp.json")
    tmp.write_text(json.dumps({"text": compiled, "n_essays": len(essays)}, ensure_ascii=False), encoding="utf-8")
    tmp.replace(json_path)
    return compiled, hashlib.sha256(compiled.encode("utf-8")).hexdigest()


def load_ruler_wordlist(dry_run: bool = False) -> list[str]:
    """
    Build the sorted `adj-noun` key list matching verbatim `NVIDIA/RULER` `niah.py`.
    """
    if not dry_run:
        # Optional wonderwords package installed in the qwen4 and eval environments.
        import wonderwords  # noqa: PLC0415

        nouns = wonderwords.random_word._get_words_from_text_file("nounlist.txt")
        adjs = wonderwords.random_word._get_words_from_text_file("adjectivelist.txt")
        return sorted({f"{adj}-{noun}" for adj in adjs for noun in nouns})

    try:
        # Use official wonderwords list even in dry_run when installed locally.
        import wonderwords  # noqa: PLC0415

        nouns = wonderwords.random_word._get_words_from_text_file("nounlist.txt")
        adjs = wonderwords.random_word._get_words_from_text_file("adjectivelist.txt")
        return sorted({f"{adj}-{noun}" for adj in adjs for noun in nouns})
    except ModuleNotFoundError:
        return sorted({f"{adj}-{noun}" for adj in _DRY_RUN_ADJS for noun in _DRY_RUN_NOUNS})


def _format_query_keys(keys: list[str]) -> str:
    """
    Format queried needle keys identically to `NVIDIA/RULER` `niah_multiquery` (`k1, k2, k3, and k4`).
    """
    assert len(keys) >= 2, "niah_multiquery expects >= 2 keys"
    return ", ".join(keys[:-1]) + f", and {keys[-1]}"


def _build_mq_niah_sample(
    haystack_words: list[str],
    num_haystack_words: int,
    wordlist: list[str],
    rng: random.Random,
    num_needles: int = RULER_NUM_NEEDLES,
) -> tuple[str, list[str], list[str], list[int]]:
    """
    Construct one multi-query NIAH prompt with `num_needles` distinct `(key, 7-digit value)` insertions.
    """
    keys = rng.sample(wordlist, num_needles)
    values = [str(rng.randint(1000000, 9999999)) for _ in range(num_needles)]
    needles = [RULER_NEEDLE_TEMPLATE.format(key=k, value=v) for k, v in zip(keys, values)]
    shuffled_order = list(range(num_needles))
    rng.shuffle(shuffled_order)
    placed_needles = [needles[i] for i in shuffled_order]

    if num_haystack_words <= len(haystack_words):
        text = " ".join(haystack_words[:num_haystack_words])
    else:
        repeats = (num_haystack_words + len(haystack_words) - 1) // len(haystack_words)
        text = " ".join((haystack_words * repeats)[:num_haystack_words])

    sents = split_sentences(text)
    if not sents:
        sents = [text]
    depths = sorted(rng.sample(RULER_DEPTHS, num_needles))
    positions = [0] + [int(len(sents) * (depth / 100.0)) for depth in depths] + [len(sents)]

    parts: list[str] = []
    for idx in range(1, len(positions)):
        chunk = " ".join(sents[positions[idx - 1] : positions[idx]]).strip()
        if chunk:
            parts.append(chunk)
        if idx - 1 < len(placed_needles):
            parts.append(placed_needles[idx - 1])

    context = " ".join(parts)
    prompt = RULER_PROMPT_TEMPLATE.format(context=context, query=_format_query_keys(keys))
    return prompt, keys, values, depths


def _find_optimal_haystack_words(
    tokenizer,
    haystack_words: list[str],
    wordlist: list[str],
    max_seq_length: int,
    tokens_to_generate: int,
    seed: int,
) -> int:
    """
    Binary-search the largest essay word budget keeping prompt length within `max_seq_length - tokens_to_generate`.
    """
    budget = max_seq_length - tokens_to_generate
    assert budget >= 64, f"max_seq_length={max_seq_length} too small for tokens_to_generate={tokens_to_generate}"

    probe_step = min(250, max(25, budget // 8))
    probe_prompt, _, _, _ = _build_mq_niah_sample(haystack_words, probe_step, wordlist, random.Random(seed))
    probe_toks = max(len(tokenizer.encode(probe_prompt, add_special_tokens=False)), 1)
    toks_per_word = probe_toks / float(probe_step)

    lo = 25
    hi = max(int((budget / max(toks_per_word, 0.25)) * 2.5), probe_step * 2)
    best = lo
    while lo <= hi:
        mid = (lo + hi) // 2
        prompt, _, _, _ = _build_mq_niah_sample(haystack_words, mid, wordlist, random.Random(seed + mid))
        n_tok = len(tokenizer.encode(prompt, add_special_tokens=False))
        if n_tok <= budget:
            best = mid
            lo = mid + 1
        else:
            hi = mid - 1
    return best


def score_ruler_prediction(prediction: str, gold_values: list[str]) -> tuple[float, int]:
    """
    Compute verbatim RULER `string_match_all` recall in `[0, 1]` and strict digit-boundary all-4 EM `{0, 1}`.
    """
    assert gold_values, "gold_values must be non-empty"
    pred_str = str(prediction)
    pred_low = pred_str.lower()
    recall = sum(1.0 if val.lower() in pred_low else 0.0 for val in gold_values) / float(len(gold_values))
    strict_all = int(all(re.search(rf"(?<!\d){re.escape(val)}(?!\d)", pred_str) is not None for val in gold_values))
    return float(recall), strict_all


def _generate_ruler_items_for_length(
    tokenizer,
    haystack_words: list[str],
    wordlist: list[str],
    max_len: int,
    items_per_length: int,
    tokens_to_generate: int,
    seed: int,
    enforce_no_repeat: bool = False,
) -> tuple[list[dict], dict[str, int | float]]:
    """
    Generate `items_per_length` RULER MQ-NIAH items bounded by `max_len - tokens_to_generate` tokens.
    """
    budget = max_len - int(tokens_to_generate)
    opt_words = _find_optimal_haystack_words(tokenizer, haystack_words, wordlist, max_len, tokens_to_generate, seed)
    if enforce_no_repeat:
        assert opt_words <= len(haystack_words), (
            f"Repo-side reproducibility guard: opt_words={opt_words} exceeds essay corpus {len(haystack_words)} at L={max_len}"
        )
    rng = random.Random(f"{seed}:mq_niah:{max_len}")
    items: list[dict] = []

    for idx in range(int(items_per_length)):
        used_words = opt_words
        while True:
            prompt, keys, values, depths = _build_mq_niah_sample(haystack_words, used_words, wordlist, rng)
            n_tok = len(tokenizer.encode(prompt, add_special_tokens=False))
            if n_tok <= budget:
                break
            assert used_words > 25, f"RULER item {idx} at L={max_len} still exceeds budget={budget} ({n_tok} toks)"
            used_words = max(25, used_words - 25)
        items.append({
            "item_id": f"ruler_mq_niah_{max_len}_{idx}",
            "context_length": max_len,
            "prompt": prompt,
            "keys": keys,
            "outputs": values,
            "depths": depths,
            "prompt_tokens": int(n_tok),
        })

    tok_lens = [it["prompt_tokens"] for it in items]
    stats: dict[str, int | float] = {
        "n_items": len(items),
        "optimal_haystack_words": int(opt_words),
        "min_prompt_tokens": int(min(tok_lens)),
        "mean_prompt_tokens": float(np.mean(tok_lens)),
        "max_prompt_tokens": int(max(tok_lens)),
        "max_allowed_prompt_tokens": int(budget),
    }
    return items, stats


def load_ruler_mq_niah(
    tokenizer,
    context_lengths: tuple[int, ...] = RULER_DEFAULT_LENGTHS,
    items_per_length: int = RULER_DEFAULT_ITEMS_PER_LENGTH,
    tokens_to_generate: int = RULER_TOKENS_TO_GENERATE,
    seed: int = 42,
    dry_run: bool = False,
    cache_dir: Path | str = ".cache/ruler",
) -> tuple[dict[int, list[dict]], dict]:
    """
    Generate deterministic tokenizer-aware `RULER MQ-NIAH` items across `context_lengths`.

    Applies two repo-side reproducibility guards over upstream `niah.py`: `.txt`-only filename-sorted
    Paul Graham essay compilation and a non-repetition assertion on full `<= 16K` essay bundles.
    """
    essay_text, essay_sha = ensure_paul_graham_essays(cache_dir=cache_dir, dry_run=dry_run)
    haystack_words = re.sub(r"\s+", " ", essay_text).strip().split(" ")
    wordlist = load_ruler_wordlist(dry_run=dry_run)
    wordlist_sha = hashlib.sha256(json.dumps(wordlist).encode("utf-8")).hexdigest()

    by_length: dict[int, list[dict]] = {}
    len_stats: dict[str, dict[str, int | float]] = {}
    for max_len in [int(x) for x in context_lengths]:
        items, stats = _generate_ruler_items_for_length(
            tokenizer,
            haystack_words,
            wordlist,
            max_len,
            items_per_length,
            tokens_to_generate,
            seed,
            enforce_no_repeat=(not dry_run and max_len <= 16384),
        )
        by_length[max_len] = items
        len_stats[str(max_len)] = stats

    sel_payload = {str(k): [it["outputs"] for it in v] for k, v in by_length.items()}
    manifest = {
        "source": "hsiehjackson/RULER:niah_multiquery",
        "essay_sha256": essay_sha,
        "wordlist_sha256": wordlist_sha,
        "repo_guards": ["txt_only_sorted_essays", "no_haystack_repeat_le_16k"],
        "tokens_to_generate": int(tokens_to_generate),
        "num_needles": RULER_NUM_NEEDLES,
        "seed": int(seed),
        "by_length": len_stats,
        "selection_sha256": hashlib.sha256(json.dumps(sel_payload, sort_keys=True).encode("utf-8")).hexdigest(),
    }
    return by_length, manifest
