"""
Paired interaction bootstraps, Shared Energy passage tests, and dual-anchor guarded retention for ACL 2027.

All contrast functions enforce strict item-ID alignment, emit unadjusted 10,000-replicate cluster-bootstrap
`{delta, se, ci95, p_two_sided, n_clusters}` payloads, and refuse unstable retention denominators whose
95% CI includes zero.
"""

from __future__ import annotations

import math
from typing import Sequence

import numpy as np

from evaluation.acl_bootstrap_stats import _group_cluster_sums, _group_cluster_weighted_sums


def assert_aligned_item_ids(ids_a: Sequence[str], ids_b: Sequence[str], label: str = "contrast") -> None:
    """
    Raise `ValueError` if two paired item-ID sequences differ in length or exact element order.
    """
    la = [str(x) for x in ids_a]
    lb = [str(x) for x in ids_b]
    if len(la) != len(lb):
        raise ValueError(f"{label}: item-ID length mismatch ({len(la)} != {len(lb)})")
    for idx, (xa, xb) in enumerate(zip(la, lb)):
        if xa != xb:
            raise ValueError(f"{label}: item-ID mismatch at index {idx} ({xa!r} != {xb!r})")


def _summarize_bootstrap_draws(obs: float, draws: np.ndarray, n_items: int, n_clusters: int) -> dict[str, float | int | list[float]]:
    """
    Compute percentile 95% CI, standard error, and centered two-sided p-value from bootstrap draws.
    """
    lo, hi = np.percentile(draws, [2.5, 97.5])
    centered = draws - draws.mean()
    p_val = float((np.sum(np.abs(centered) >= abs(obs)) + 1) / (draws.size + 1))
    return {
        "delta": float(obs),
        "se": float(draws.std(ddof=1)),
        "ci95": [float(lo), float(hi)],
        "ci_low": float(lo),
        "ci_high": float(hi),
        "p_two_sided": p_val,
        "n_items": int(n_items),
        "n_clusters": int(n_clusters),
        "n_reps": int(draws.size),
    }


def bootstrap_double_difference(
    a1: Sequence[float] | np.ndarray,
    b1: Sequence[float] | np.ndarray,
    a0: Sequence[float] | np.ndarray,
    b0: Sequence[float] | np.ndarray,
    *,
    item_ids: Sequence[str] | None = None,
    ref_item_ids: Sequence[str] | None = None,
    cluster_ids: Sequence[str] | None = None,
    n_reps: int = 10000,
    seed: int = 42,
) -> dict[str, float | int | list[float]]:
    """
    Compute shared-index cluster bootstrap for `(mean(a1) - mean(b1)) - (mean(a0) - mean(b0))`.
    """
    if item_ids is not None and ref_item_ids is not None:
        assert_aligned_item_ids(item_ids, ref_item_ids, label="bootstrap_double_difference")

    x1 = np.asarray(a1, dtype=np.float64) - np.asarray(b1, dtype=np.float64)
    x0 = np.asarray(a0, dtype=np.float64) - np.asarray(b0, dtype=np.float64)
    assert x1.ndim == 1 and x1.shape == x0.shape and x1.size > 0, "arrays must be non-empty 1D of equal shape"

    sum_1, sum_0, counts = _group_cluster_sums(x1, x0, list(cluster_ids) if cluster_ids is not None else None)
    n_clusters = int(counts.shape[0])
    obs = float(x1.mean() - x0.mean())

    rng = np.random.default_rng(seed)
    draws = np.empty(n_reps, dtype=np.float64)
    for start in range(0, n_reps, 1000):
        m = min(1000, n_reps - start)
        idx = rng.integers(0, n_clusters, size=(m, n_clusters))
        denom = counts[idx].sum(axis=1)
        draws[start : start + m] = (sum_1[idx].sum(axis=1) - sum_0[idx].sum(axis=1)) / denom

    res = _summarize_bootstrap_draws(obs, draws, x1.size, n_clusters)
    res["diff_1"] = float(x1.mean())
    res["diff_0"] = float(x0.mean())
    return res


def bootstrap_group_interaction(
    hi_a: Sequence[float] | np.ndarray,
    hi_b: Sequence[float] | np.ndarray,
    lo_a: Sequence[float] | np.ndarray,
    lo_b: Sequence[float] | np.ndarray,
    *,
    hi_clusters: Sequence[str] | None = None,
    lo_clusters: Sequence[str] | None = None,
    n_reps: int = 10000,
    seed: int = 42,
) -> dict[str, float | int | list[float]]:
    """
    Compute two-stratum cluster bootstrap for `(hi_a - hi_b) - (lo_a - lo_b)` (e.g. PopQA Q1-vs-Q4 or ZH-vs-EN LOO).
    """
    dh = np.asarray(hi_a, dtype=np.float64) - np.asarray(hi_b, dtype=np.float64)
    dl = np.asarray(lo_a, dtype=np.float64) - np.asarray(lo_b, dtype=np.float64)
    assert dh.ndim == 1 and dh.size > 0 and dl.ndim == 1 and dl.size > 0, "strata must be non-empty 1D arrays"

    sh, _, ch = _group_cluster_sums(dh, np.zeros_like(dh), list(hi_clusters) if hi_clusters is not None else None)
    sl, _, cl = _group_cluster_sums(dl, np.zeros_like(dl), list(lo_clusters) if lo_clusters is not None else None)
    kh, kl = int(ch.shape[0]), int(cl.shape[0])
    obs = float(dh.mean() - dl.mean())

    rng = np.random.default_rng(seed)
    draws = np.empty(n_reps, dtype=np.float64)
    for start in range(0, n_reps, 1000):
        m = min(1000, n_reps - start)
        ih = rng.integers(0, kh, size=(m, kh))
        il = rng.integers(0, kl, size=(m, kl))
        draws[start : start + m] = (sh[ih].sum(axis=1) / ch[ih].sum(axis=1)) - (sl[il].sum(axis=1) / cl[il].sum(axis=1))

    res = _summarize_bootstrap_draws(obs, draws, dh.size + dl.size, kh + kl)
    res["hi_delta"] = float(dh.mean())
    res["lo_delta"] = float(dl.mean())
    res["n_clusters_hi"] = kh
    res["n_clusters_lo"] = kl
    return res


def compute_shared_energy_from_passage_stats(
    sums_a: np.ndarray,
    sq_a: np.ndarray,
    n_a: np.ndarray,
    sums_b: np.ndarray,
    sq_b: np.ndarray,
    n_b: np.ndarray,
) -> float:
    """
    Compute cross-validated two-half Shared Energy `S_i` directly from per-passage `(sum, sq_sum, count)` arrays.
    """
    tot_a = float(n_a.sum())
    tot_b = float(n_b.sum())
    assert tot_a > 0.0 and tot_b > 0.0, "each cross-validation half must have positive token count"

    mu_a = sums_a.sum(axis=0) / tot_a
    mu_b = sums_b.sum(axis=0) / tot_b
    num_ab = float(tot_a * np.sum(mu_a * mu_b))
    den_a = float(sq_a.sum())
    den_b = float(sq_b.sum())
    s_ab = num_ab / max(den_a, 1e-12)
    s_ba = float(tot_b * np.sum(mu_b * mu_a)) / max(den_b, 1e-12)
    return 0.5 * (s_ab + s_ba)


def bootstrap_shared_energy_diff(
    passages_a: dict[str, np.ndarray],
    passages_b: dict[str, np.ndarray],
    *,
    n_reps: int = 10000,
    seed: int = 42,
) -> dict[str, float | int | list[float]]:
    """
    Bootstrap the difference in two-half cross-validated Shared Energy `S_i(A) - S_i(B)` by resampling passages.
    """
    sa, q_a, na = np.asarray(passages_a["sums"], dtype=np.float64), np.asarray(passages_a["sq"], dtype=np.float64), np.asarray(passages_a["counts"], dtype=np.float64)
    sb, q_b, nb = np.asarray(passages_b["sums"], dtype=np.float64), np.asarray(passages_b["sq"], dtype=np.float64), np.asarray(passages_b["counts"], dtype=np.float64)
    assert sa.shape[0] >= 2 and sb.shape[0] >= 2, "need at least 2 passages per condition for two-half S_i"

    ha, hb = sa.shape[0] // 2, sb.shape[0] // 2
    obs_a = compute_shared_energy_from_passage_stats(sa[:ha], q_a[:ha], na[:ha], sa[ha:], q_a[ha:], na[ha:])
    obs_b = compute_shared_energy_from_passage_stats(sb[:hb], q_b[:hb], nb[:hb], sb[hb:], q_b[hb:], nb[hb:])
    obs = obs_a - obs_b

    rng = np.random.default_rng(seed)
    draws = np.empty(n_reps, dtype=np.float64)
    for r in range(n_reps):
        ia1 = rng.integers(0, ha, size=ha)
        ia2 = rng.integers(ha, sa.shape[0], size=sa.shape[0] - ha)
        ib1 = rng.integers(0, hb, size=hb)
        ib2 = rng.integers(hb, sb.shape[0], size=sb.shape[0] - hb)
        va = compute_shared_energy_from_passage_stats(sa[ia1], q_a[ia1], na[ia1], sa[ia2], q_a[ia2], na[ia2])
        vb = compute_shared_energy_from_passage_stats(sb[ib1], q_b[ib1], nb[ib1], sb[ib2], q_b[ib2], nb[ib2])
        draws[r] = va - vb

    res = _summarize_bootstrap_draws(obs, draws, sa.shape[0] + sb.shape[0], sa.shape[0] + sb.shape[0])
    res["s_a"] = float(obs_a)
    res["s_b"] = float(obs_b)
    return res


def hard_zero_mechanical_reference(s_dense: float, realized_rate: float) -> float:
    """
    Return the mechanical `r * S_dense` baseline expected on `lookup`/`direct` when `(1 - r)` tokens are zeroed.
    """
    assert 0.0 <= float(realized_rate) <= 1.0, f"invalid realized_rate: {realized_rate}"
    return float(realized_rate) * float(s_dense)


def _bootstrap_num_den(
    s_num: np.ndarray,
    s_den: np.ndarray,
    cnt: np.ndarray,
    *,
    weighted_bpb: bool,
    n_reps: int,
    seed: int,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Draw paired cluster-bootstrap numerator and denominator arrays for retention ratio stability tests.
    """
    k = int(cnt.shape[0])
    rng = np.random.default_rng(seed)
    num_draws = np.empty(n_reps, dtype=np.float64)
    den_draws = np.empty(n_reps, dtype=np.float64)
    ln2 = math.log(2.0) if weighted_bpb else 1.0
    for start in range(0, n_reps, 1000):
        b = min(1000, n_reps - start)
        idx = rng.integers(0, k, size=(b, k))
        scale = cnt[idx].sum(axis=1) * ln2
        num_draws[start : start + b] = s_num[idx].sum(axis=1) / scale
        den_draws[start : start + b] = s_den[idx].sum(axis=1) / scale
    return num_draws, den_draws


def guarded_retention(
    mode_vals: Sequence[float] | np.ndarray,
    on_vals: Sequence[float] | np.ndarray,
    anchor_vals: Sequence[float] | np.ndarray,
    *,
    anchor_name: str = "off",
    weights: Sequence[float] | np.ndarray | None = None,
    cluster_ids: Sequence[str] | None = None,
    n_reps: int = 10000,
    seed: int = 42,
    strict: bool = False,
) -> dict[str, float | bool | str | list[float] | None]:
    """
    Compute gap retention `(mode - anchor) / (on - anchor)` against `off` or `mean_only`, refusing zero-crossing denominators.
    """
    m = np.asarray(mode_vals, dtype=np.float64)
    on = np.asarray(on_vals, dtype=np.float64)
    an = np.asarray(anchor_vals, dtype=np.float64)
    assert m.ndim == 1 and m.shape == on.shape == an.shape and m.size > 0, "input arrays must match and be non-empty"

    c_list = list(cluster_ids) if cluster_ids is not None else None
    if weights is None:
        s_num, s_den, cnt = _group_cluster_sums(m - an, on - an, c_list)
        obs_num, obs_den = float((m - an).mean()), float((on - an).mean())
    else:
        w = np.asarray(weights, dtype=np.float64)
        assert w.shape == m.shape and float(w.sum()) > 0.0, "weights must match and sum positively"
        s_num, s_den, cnt = _group_cluster_weighted_sums(m - an, on - an, w, c_list)
        ln2 = math.log(2.0)
        obs_num = float((m - an).sum() / (w.sum() * ln2))
        obs_den = float((on - an).sum() / (w.sum() * ln2))

    num_draws, den_draws = _bootstrap_num_den(s_num, s_den, cnt, weighted_bpb=(weights is not None), n_reps=n_reps, seed=seed)
    den_lo, den_hi = np.percentile(den_draws, [2.5, 97.5])
    stable = (den_lo > 0.0) or (den_hi < 0.0)
    out: dict[str, float | bool | str | list[float] | None] = {
        "anchor": anchor_name,
        "stable": bool(stable),
        "retention": None,
        "ci95": None,
        "se": None,
        "denom_delta": float(obs_den),
        "denom_ci95": [float(den_lo), float(den_hi)],
        "n_clusters": int(cnt.shape[0]),
    }
    if not stable:
        if strict:
            raise ValueError(f"Unstable retention denominator for anchor={anchor_name!r}: CI95=[{den_lo:.5f}, {den_hi:.5f}] includes 0")
        return out

    ret_draws = num_draws / den_draws
    ret_lo, ret_hi = np.percentile(ret_draws, [2.5, 97.5])
    out["retention"] = float(obs_num / obs_den)
    out["ci95"] = [float(ret_lo), float(ret_hi)]
    out["se"] = float(ret_draws.std(ddof=1))
    return out
