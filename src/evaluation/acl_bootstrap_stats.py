"""
Statistical inference, runtime provenance, atomic JSON, and resume-stamp helpers for the ACL 2027 suite.

Provides 10,000-replicate paired cluster-bootstrap confidence intervals (both equal-weight mean deltas
and byte-weighted ratio-of-sums BPB deltas), Holm-Bonferroni adjustments, guarded conditional gap
retention, dual PopQA scoring, runtime version/SHA logging, and strict resume-stamp validation.
"""

from __future__ import annotations

import hashlib
import importlib.metadata
import json
import math
from pathlib import Path
import re
import string
import unicodedata

import numpy as np


_ARTICLES_RE = re.compile(r"\b(a|an|the)\b")
_PUNCT_TABLE = str.maketrans("", "", string.punctuation)


def normalize_popqa_text(text: str) -> str:
    """
    Normalize a PopQA answer or prediction using standard QA lowercasing, NFKC, article, and punctuation stripping.
    """
    norm = unicodedata.normalize("NFKC", str(text)).lower()
    norm = norm.translate(_PUNCT_TABLE)
    norm = _ARTICLES_RE.sub(" ", norm)
    return " ".join(norm.split())


def popqa_first_line(prediction: str) -> str:
    """
    Extract the first non-empty line of a greedy PopQA generation.
    """
    for line in str(prediction).splitlines():
        clean = line.strip()
        if clean:
            return clean
    return ""


def popqa_strict_alias_em(prediction: str, aliases: list[str]) -> int:
    """
    Return 1 when the normalized first-line prediction matches any normalized alias exactly.
    """
    pred_norm = normalize_popqa_text(popqa_first_line(prediction))
    if not pred_norm:
        return 0
    return int(any(pred_norm == normalize_popqa_text(a) for a in aliases if normalize_popqa_text(a)))


def popqa_first_line_match(prediction: str, aliases: list[str]) -> int:
    """
    Return 1 when any normalized alias occurs as a whole token span inside the first reply line (GateRQ App. F.2).
    """
    pred_norm = f" {normalize_popqa_text(popqa_first_line(prediction))} "
    if not pred_norm.strip():
        return 0
    for alias in aliases:
        a_norm = normalize_popqa_text(alias)
        if a_norm and f" {a_norm} " in pred_norm:
            return 1
    return 0


def model_slug_from_id(model_id: str) -> str:
    """
    Map a HuggingFace model ID to its canonical short directory/filename slug.
    """
    low = str(model_id).lower()
    if "qwen3.8" in low:
        return "qwen38"
    if "qwen4" in low:
        return "qwen4"
    if "blt-7b" in low or "blt_7b" in low:
        return "blt_7b"
    if "blt-1b" in low or "blt_1b" in low:
        return "blt_1b"
    tail = str(model_id).rstrip("/").rsplit("/", 1)[-1].lower()
    return re.sub(r"[^a-z0-9]+", "_", tail).strip("_") or "model"


def normalize_passes_arg(raw_passes: list[str] | str, valid_choices: tuple[str, ...]) -> list[str]:
    """
    Accept space- or comma-separated `--passes` values and validate every entry against `valid_choices`.
    """
    parts = [raw_passes] if isinstance(raw_passes, str) else list(raw_passes)
    out: list[str] = []
    for item in parts:
        for tok in re.split(r"[\s,]+", str(item).strip()):
            if not tok:
                continue
            assert tok in valid_choices, f"unknown pass {tok!r}; expected one of {valid_choices}"
            if tok not in out:
                out.append(tok)
    assert out, f"expected at least one pass from {valid_choices}"
    return out


def sanitize_json_payload(obj):
    """
    Recursively convert non-finite floats (`NaN`/`Inf`) and NumPy scalars into strict JSON values.
    """
    if isinstance(obj, dict):
        return {k: sanitize_json_payload(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [sanitize_json_payload(v) for v in obj]
    if isinstance(obj, np.ndarray):
        return sanitize_json_payload(obj.tolist())
    if isinstance(obj, (np.floating, float)):
        val = float(obj)
        return val if math.isfinite(val) else None
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.bool_,)):
        return bool(obj)
    return obj


def file_sha256(path: Path) -> str:
    """
    Compute hex SHA-256 digest of a file on disk (streaming in 4 MiB chunks).
    """
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(4 * 1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def json_sha256(obj) -> str:
    """
    Compute deterministic hex SHA-256 digest of a JSON-serializable manifest or dictionary.
    """
    raw = json.dumps(sanitize_json_payload(obj), sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


def save_json_atomic(path: Path, payload: dict) -> None:
    """
    Persist a JSON dictionary atomically via a temporary sibling file with strict finite float sanitization.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp.json")
    clean = sanitize_json_payload(payload)
    tmp.write_text(json.dumps(clean, indent=2, ensure_ascii=False, allow_nan=False), encoding="utf-8")
    tmp.replace(path)


def collect_runtime_env_metadata() -> dict[str, str | list[int] | None]:
    """
    Collect installed PyTorch, Transformers (including VCS commit SHA), and CUDA device metadata.
    """
    import torch  # noqa: PLC0415

    tf_ver, tf_sha = None, None
    try:
        dist = importlib.metadata.distribution("transformers")
        tf_ver = dist.version
        direct_url = dist.read_text("direct_url.json")
        if direct_url:
            vcs = json.loads(direct_url).get("vcs_info", {})
            tf_sha = vcs.get("commit_id")
    except Exception:
        tf_ver = None

    cuda_dev = torch.cuda.get_device_name(0) if torch.cuda.is_available() else None
    cuda_cap = list(torch.cuda.get_device_capability(0)) if torch.cuda.is_available() else None
    bf16_ok = bool(torch.cuda.is_bf16_supported()) if torch.cuda.is_available() else None
    if torch.cuda.is_available():
        assert bf16_ok, (
            f"Refusing non-BF16 GPU ({cuda_dev}, compute capability {cuda_cap}); "
            "ACL 2027 protocol requires native BF16 hardware (SM >= 8.0, never FP16/T4)"
        )
    return {
        "torch_version": str(torch.__version__),
        "transformers_version": tf_ver,
        "transformers_git_sha": tf_sha,
        "cuda_device": cuda_dev,
        "cuda_capability": cuda_cap,
        "bf16_supported": bf16_ok,
    }


def validate_or_init_resume_state(
    path: Path,
    resume: bool,
    expected_model_id: str,
    expected_stamp: dict,
    empty_factory,
) -> dict:
    """
    Load an existing state JSON under `--resume yes`, raising `ValueError` on unstamped or cross-model files.
    """
    if not path.is_file():
        state = empty_factory()
        state["model_id"] = expected_model_id
        state["resume_stamp"] = dict(expected_stamp)
        return state

    existing = json.loads(path.read_text(encoding="utf-8"))
    prev_stamp = existing.get("resume_stamp")
    if prev_stamp is None:
        raise ValueError(
            f"Refusing to resume/overwrite unstamped artifact {path}; pick a distinct model-specific output path"
        )
    prev_model = prev_stamp.get("model_id", existing.get("model_id"))
    if prev_model != expected_model_id:
        raise ValueError(
            f"Cross-model collision at {path}: existing model_id={prev_model!r} != requested {expected_model_id!r}"
        )
    if not resume:
        state = empty_factory()
        state["model_id"] = expected_model_id
        state["resume_stamp"] = dict(expected_stamp)
        return state

    if prev_stamp != expected_stamp:
        raise ValueError(
            f"Resume stamp mismatch at {path}: existing={prev_stamp!r} != expected={expected_stamp!r}; "
            "pass --resume no (or --overwrite yes) to restart cleanly"
        )
    existing["model_id"] = expected_model_id
    existing["resume_stamp"] = dict(expected_stamp)
    return existing


def _group_cluster_sums(
    vals_a: np.ndarray,
    vals_b: np.ndarray,
    cluster_ids: list[str] | None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Aggregate item scores into per-cluster sums and cluster sizes for vectorized cluster resampling.
    """
    n = vals_a.shape[0]
    if cluster_ids is None:
        return vals_a.astype(np.float64), vals_b.astype(np.float64), np.ones(n, dtype=np.float64)

    assert len(cluster_ids) == n, f"cluster_ids len {len(cluster_ids)} != n {n}"
    uniq: dict[str, int] = {}
    c_idx = np.empty(n, dtype=np.int64)
    for i, cid in enumerate(cluster_ids):
        key = str(cid)
        if key not in uniq:
            uniq[key] = len(uniq)
        c_idx[i] = uniq[key]

    k = len(uniq)
    sum_a = np.bincount(c_idx, weights=vals_a.astype(np.float64), minlength=k)
    sum_b = np.bincount(c_idx, weights=vals_b.astype(np.float64), minlength=k)
    counts = np.bincount(c_idx, minlength=k).astype(np.float64)
    return sum_a, sum_b, counts


def _group_cluster_weighted_sums(
    vals_a: np.ndarray,
    vals_b: np.ndarray,
    weights: np.ndarray,
    cluster_ids: list[str] | None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Aggregate item numerators and byte weights into per-cluster sums for ratio-of-sums resampling.
    """
    n = vals_a.shape[0]
    if cluster_ids is None:
        return vals_a.astype(np.float64), vals_b.astype(np.float64), weights.astype(np.float64)

    assert len(cluster_ids) == n, f"cluster_ids len {len(cluster_ids)} != n {n}"
    uniq: dict[str, int] = {}
    c_idx = np.empty(n, dtype=np.int64)
    for i, cid in enumerate(cluster_ids):
        key = str(cid)
        if key not in uniq:
            uniq[key] = len(uniq)
        c_idx[i] = uniq[key]

    k = len(uniq)
    sum_a = np.bincount(c_idx, weights=vals_a.astype(np.float64), minlength=k)
    sum_b = np.bincount(c_idx, weights=vals_b.astype(np.float64), minlength=k)
    sum_w = np.bincount(c_idx, weights=weights.astype(np.float64), minlength=k)
    return sum_a, sum_b, sum_w


def bootstrap_paired_delta(
    scores_a: list[float] | np.ndarray,
    scores_b: list[float] | np.ndarray,
    cluster_ids: list[str] | None = None,
    n_reps: int = 10000,
    seed: int = 42,
) -> dict[str, float | int]:
    """
    Compute paired mean delta `mean(a) - mean(b)` with cluster-bootstrap 95% CI and two-sided p-value.
    """
    a = np.asarray(scores_a, dtype=np.float64)
    b = np.asarray(scores_b, dtype=np.float64)
    assert a.ndim == 1 and a.shape == b.shape and a.size > 0, "scores_a and scores_b must be non-empty 1D arrays"

    sum_a, sum_b, counts = _group_cluster_sums(a, b, cluster_ids)
    n_clusters = int(counts.shape[0])
    obs_a = float(a.mean())
    obs_b = float(b.mean())
    obs_delta = obs_a - obs_b

    rng = np.random.default_rng(seed)
    chunk = 1000
    deltas = np.empty(n_reps, dtype=np.float64)
    for start in range(0, n_reps, chunk):
        m = min(chunk, n_reps - start)
        draws = rng.integers(0, n_clusters, size=(m, n_clusters))
        denom = counts[draws].sum(axis=1)
        deltas[start : start + m] = (sum_a[draws].sum(axis=1) - sum_b[draws].sum(axis=1)) / denom

    lo, hi = np.percentile(deltas, [2.5, 97.5])
    centered = deltas - deltas.mean()
    p_two_sided = float((np.sum(np.abs(centered) >= abs(obs_delta)) + 1) / (n_reps + 1))
    return {
        "n_items": int(a.size),
        "n_clusters": n_clusters,
        "mean_a": obs_a,
        "mean_b": obs_b,
        "delta": obs_delta,
        "ci_low": float(lo),
        "ci_high": float(hi),
        "se": float(deltas.std(ddof=1)),
        "p_value": p_two_sided,
    }


def bootstrap_paired_ratio_delta(
    nats_a: list[float] | np.ndarray,
    nats_b: list[float] | np.ndarray,
    doc_bytes: list[float] | np.ndarray,
    cluster_ids: list[str] | None = None,
    n_reps: int = 10000,
    seed: int = 42,
) -> dict[str, float | int]:
    """
    Compute byte-weighted pooled BPB delta `(sum(nats_a) - sum(nats_b)) / (sum(bytes) * ln 2)` via ratio-of-sums bootstrap.
    """
    a = np.asarray(nats_a, dtype=np.float64)
    b = np.asarray(nats_b, dtype=np.float64)
    w = np.asarray(doc_bytes, dtype=np.float64)
    assert a.ndim == 1 and a.shape == b.shape == w.shape and a.size > 0, "nats and doc_bytes must match"
    assert float(w.sum()) > 0.0, "total doc_bytes must be positive"

    sum_a, sum_b, sum_w = _group_cluster_weighted_sums(a, b, w, cluster_ids)
    n_clusters = int(sum_w.shape[0])
    ln2 = math.log(2.0)
    obs_a = float(a.sum() / (w.sum() * ln2))
    obs_b = float(b.sum() / (w.sum() * ln2))
    obs_delta = obs_a - obs_b

    rng = np.random.default_rng(seed)
    chunk = 1000
    deltas = np.empty(n_reps, dtype=np.float64)
    for start in range(0, n_reps, chunk):
        m = min(chunk, n_reps - start)
        draws = rng.integers(0, n_clusters, size=(m, n_clusters))
        denom = np.maximum(sum_w[draws].sum(axis=1) * ln2, 1e-12)
        deltas[start : start + m] = (sum_a[draws].sum(axis=1) - sum_b[draws].sum(axis=1)) / denom

    lo, hi = np.percentile(deltas, [2.5, 97.5])
    centered = deltas - deltas.mean()
    p_two_sided = float((np.sum(np.abs(centered) >= abs(obs_delta)) + 1) / (n_reps + 1))
    return {
        "n_items": int(a.size),
        "n_clusters": n_clusters,
        "total_bytes": int(round(float(w.sum()))),
        "mean_a": obs_a,
        "mean_b": obs_b,
        "delta": obs_delta,
        "ci_low": float(lo),
        "ci_high": float(hi),
        "se": float(deltas.std(ddof=1)),
        "p_value": p_two_sided,
    }


def holm_adjust(p_values: dict[str, float]) -> dict[str, float]:
    """
    Apply Holm-Bonferroni step-down family-wise error correction to a named dictionary of p-values.
    """
    if not p_values:
        return {}
    ordered = sorted(p_values.items(), key=lambda kv: kv[1])
    m = len(ordered)
    adjusted: dict[str, float] = {}
    running_max = 0.0
    for rank, (name, p_val) in enumerate(ordered):
        corr = min(1.0, float(p_val) * (m - rank))
        running_max = max(running_max, corr)
        adjusted[name] = running_max
    return adjusted


def conditional_gap_retention(
    scores_mode: list[float] | np.ndarray,
    scores_on: list[float] | np.ndarray,
    scores_off: list[float] | np.ndarray,
    cluster_ids: list[str] | None = None,
    n_reps: int = 10000,
    seed: int = 42,
) -> dict[str, float | bool | str | None]:
    """
    Compute gap-normalized retention `(mode - off) / (on - off)` ONLY when `on - off` CI strictly excludes zero.
    """
    m_arr = np.asarray(scores_mode, dtype=np.float64)
    on_arr = np.asarray(scores_on, dtype=np.float64)
    off_arr = np.asarray(scores_off, dtype=np.float64)
    ref = bootstrap_paired_delta(on_arr, off_arr, cluster_ids=cluster_ids, n_reps=n_reps, seed=seed)
    stable = (ref["ci_low"] > 0.0) or (ref["ci_high"] < 0.0)
    if not stable:
        return {
            "stable": False,
            "reason": "reference_gap_ci_includes_zero",
            "ref_gap": float(ref["delta"]),
            "ref_ci_low": float(ref["ci_low"]),
            "ref_ci_high": float(ref["ci_high"]),
            "retention": None,
            "ci_low": None,
            "ci_high": None,
        }

    sum_m, sum_off, counts = _group_cluster_sums(m_arr, off_arr, cluster_ids)
    sum_on, _, _ = _group_cluster_sums(on_arr, off_arr, cluster_ids)
    n_clusters = int(counts.shape[0])
    obs_ret = float((m_arr.mean() - off_arr.mean()) / (on_arr.mean() - off_arr.mean()))

    rng = np.random.default_rng(seed)
    ratios = np.empty(n_reps, dtype=np.float64)
    chunk = 1000
    for start in range(0, n_reps, chunk):
        sz = min(chunk, n_reps - start)
        draws = rng.integers(0, n_clusters, size=(sz, n_clusters))
        num = sum_m[draws].sum(axis=1) - sum_off[draws].sum(axis=1)
        den = sum_on[draws].sum(axis=1) - sum_off[draws].sum(axis=1)
        ratios[start : start + sz] = num / np.where(np.abs(den) < 1e-12, np.nan, den)

    valid = ratios[np.isfinite(ratios)]
    lo, hi = np.percentile(valid, [2.5, 97.5])
    return {
        "stable": True,
        "ref_gap": float(ref["delta"]),
        "ref_ci_low": float(ref["ci_low"]),
        "ref_ci_high": float(ref["ci_high"]),
        "retention": obs_ret,
        "ci_low": float(lo),
        "ci_high": float(hi),
    }


def conditional_gap_retention_ratio(
    nats_mode: list[float] | np.ndarray,
    nats_on: list[float] | np.ndarray,
    nats_off: list[float] | np.ndarray,
    doc_bytes: list[float] | np.ndarray,
    cluster_ids: list[str] | None = None,
    n_reps: int = 10000,
    seed: int = 42,
) -> dict[str, float | bool | str | None]:
    """
    Compute byte-weighted pooled BPB gap retention `(BPB_mode - BPB_off) / (BPB_on - BPB_off)` when `on - off` excludes zero.
    """
    m_arr = np.asarray(nats_mode, dtype=np.float64)
    on_arr = np.asarray(nats_on, dtype=np.float64)
    off_arr = np.asarray(nats_off, dtype=np.float64)
    w_arr = np.asarray(doc_bytes, dtype=np.float64)
    ref = bootstrap_paired_ratio_delta(on_arr, off_arr, w_arr, cluster_ids=cluster_ids, n_reps=n_reps, seed=seed)
    stable = (ref["ci_low"] > 0.0) or (ref["ci_high"] < 0.0)
    if not stable:
        return {
            "stable": False,
            "reason": "reference_gap_ci_includes_zero",
            "ref_gap": float(ref["delta"]),
            "ref_ci_low": float(ref["ci_low"]),
            "ref_ci_high": float(ref["ci_high"]),
            "retention": None,
            "ci_low": None,
            "ci_high": None,
        }

    sum_m, sum_off, _ = _group_cluster_weighted_sums(m_arr, off_arr, w_arr, cluster_ids)
    sum_on, _, _ = _group_cluster_weighted_sums(on_arr, off_arr, w_arr, cluster_ids)
    n_clusters = int(sum_m.shape[0])
    obs_ret = float((m_arr.sum() - off_arr.sum()) / (on_arr.sum() - off_arr.sum()))

    rng = np.random.default_rng(seed)
    ratios = np.empty(n_reps, dtype=np.float64)
    chunk = 1000
    for start in range(0, n_reps, chunk):
        sz = min(chunk, n_reps - start)
        draws = rng.integers(0, n_clusters, size=(sz, n_clusters))
        num = sum_m[draws].sum(axis=1) - sum_off[draws].sum(axis=1)
        den = sum_on[draws].sum(axis=1) - sum_off[draws].sum(axis=1)
        ratios[start : start + sz] = num / np.where(np.abs(den) < 1e-12, np.nan, den)

    valid = ratios[np.isfinite(ratios)]
    lo, hi = np.percentile(valid, [2.5, 97.5])
    return {
        "stable": True,
        "ref_gap": float(ref["delta"]),
        "ref_ci_low": float(ref["ci_low"]),
        "ref_ci_high": float(ref["ci_high"]),
        "retention": obs_ret,
        "ci_low": float(lo),
        "ci_high": float(hi),
    }


def summarize_surprisal_stratification(
    dense_token_nlls: list[np.ndarray],
    mode_token_nlls: list[np.ndarray],
) -> dict[str, dict[str, float]]:
    """
    Stratify next-token NLL deltas by frozen dense-model surprisal quartiles (`-log p`).
    """
    ref = np.concatenate([a for a in dense_token_nlls if a.size > 0])
    cur = np.concatenate([a for a in mode_token_nlls if a.size > 0])
    assert ref.shape == cur.shape and ref.size > 0, "dense and mode token NLL streams must match"
    q25, q50, q75 = np.quantile(ref, [0.25, 0.50, 0.75])
    masks = [ref <= q25, (ref > q25) & (ref <= q50), (ref > q50) & (ref <= q75), ref > q75]
    return {
        f"Q{qi + 1}": {
            "n_tokens": int(m.sum()),
            "dense_mean_nll": float(ref[m].mean()),
            "mode_mean_nll": float(cur[m].mean()),
            "delta_nll": float((cur[m] - ref[m]).mean()),
        }
        for qi, m in enumerate(masks)
    }
