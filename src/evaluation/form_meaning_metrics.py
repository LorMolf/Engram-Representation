"""
Unconfounded ACL form-vs-meaning metrics, lexical baselines, shared-basis FLORES projections,
and 10,000-replicate paired cluster-bootstrap / cluster-randomization statistical inference.
"""

from __future__ import annotations

import numpy as np
from scipy.stats import rankdata
from sklearn.decomposition import PCA
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score, f1_score, log_loss, roc_auc_score, silhouette_samples
from sklearn.model_selection import StratifiedGroupKFold


EPS = 1e-8


def l2_normalize(x: np.ndarray) -> np.ndarray:
    """
    Row-wise L2-normalize a 2D array in float64 with zero-division guard.
    """
    arr = np.asarray(x, dtype=np.float64)
    norms = np.linalg.norm(arr, axis=-1, keepdims=True)
    return arr / np.maximum(norms, EPS)


def fast_binary_auroc(y_true: np.ndarray, scores: np.ndarray) -> float:
    """
    Compute exact tie-aware binary ROC-AUC via C-backed average ranks for 10k bootstrap replicates.
    """
    y = np.asarray(y_true, dtype=np.int64)
    s = np.asarray(scores, dtype=np.float64)
    n_pos = int(y.sum())
    n_neg = int(y.size - n_pos)
    if n_pos == 0 or n_neg == 0:
        return float("nan")
    ranks = rankdata(s, method="average")
    sum_pos_ranks = float(ranks[y == 1].sum())
    return (sum_pos_ranks - 0.5 * n_pos * (n_pos + 1)) / (n_pos * n_neg)


def score_magpie_probe(
    train_x: np.ndarray,
    train_y: np.ndarray,
    eval_x: np.ndarray,
    eval_y: np.ndarray,
    test_only_mask: np.ndarray | None = None,
) -> dict:
    """
    Fit a fixed-C=1 L2 logistic probe on L2-normalized MAGPIE train spans and score held-out types.
    """
    tr = l2_normalize(train_x)
    ev = l2_normalize(eval_x)
    y_tr = np.asarray(train_y, dtype=np.int64)
    y_ev = np.asarray(eval_y, dtype=np.int64)

    clf = LogisticRegression(C=1.0, max_iter=1000, solver="lbfgs", random_state=42)
    clf.fit(tr, y_tr)
    probs = clf.predict_proba(ev)[:, 1]
    preds = (probs >= 0.5).astype(np.int64)

    out = {
        "balanced_acc": float(balanced_accuracy_score(y_ev, preds)),
        "macro_f1": float(f1_score(y_ev, preds, average="macro")),
        "log_loss": float(log_loss(y_ev, np.clip(probs, 1e-7, 1.0 - 1e-7), labels=[0, 1])),
        "auroc": float(roc_auc_score(y_ev, probs)),
        "n_eval": int(y_ev.size),
        "per_item_pred": preds,
        "per_item_prob": probs,
    }
    if test_only_mask is not None and bool(np.any(test_only_mask)):
        tm = np.asarray(test_only_mask, dtype=bool)
        out["test_only_balanced_acc"] = float(balanced_accuracy_score(y_ev[tm], preds[tm]))
        out["test_only_macro_f1"] = float(f1_score(y_ev[tm], preds[tm], average="macro"))
        out["test_only_log_loss"] = float(log_loss(y_ev[tm], np.clip(probs[tm], 1e-7, 1.0 - 1e-7), labels=[0, 1]))
        out["n_test_only"] = int(tm.sum())
    return out


def _fit_tfidf_baseline(
    tr_txt: list[str],
    ev_txt: list[str],
    y_tr: np.ndarray,
    y_ev: np.ndarray,
    test_mask: np.ndarray,
    analyzer: str,
    ngram_range: tuple[int, int],
) -> dict:
    """
    Fit one TF-IDF + L2 logistic regression lexical baseline on MAGPIE texts.
    """
    vec = TfidfVectorizer(analyzer=analyzer, ngram_range=ngram_range, lowercase=False, min_df=1)
    x_tr = vec.fit_transform(tr_txt)
    x_ev = vec.transform(ev_txt)
    clf = LogisticRegression(C=1.0, max_iter=1000, solver="lbfgs", random_state=42)
    clf.fit(x_tr, y_tr)
    preds = clf.predict(x_ev)
    probs = clf.predict_proba(x_ev)[:, 1]
    res = {
        "balanced_acc": float(balanced_accuracy_score(y_ev, preds)),
        "macro_f1": float(f1_score(y_ev, preds, average="macro")),
        "log_loss": float(log_loss(y_ev, np.clip(probs, 1e-7, 1.0 - 1e-7), labels=[0, 1])),
    }
    if test_mask.any():
        res["test_only_balanced_acc"] = float(balanced_accuracy_score(y_ev[test_mask], preds[test_mask]))
    return res


def _mask_mwe_text(row: dict) -> str:
    """
    Replace the annotated MWE envelope with `<MWE>` for context-only bag-of-words baselines.
    """
    t = row["text"]
    return t[: row["envelope_start"]] + " <MWE> " + t[row["envelope_end"] :]


def score_magpie_lexical_baselines(train_rows: list[dict], eval_rows: list[dict]) -> dict:
    """
    Evaluate surface-only (sanity check ~50%) and MWE-masked bag-of-words baselines on MAGPIE.
    """
    y_tr = np.asarray([r["is_idiom"] for r in train_rows], dtype=np.int64)
    y_ev = np.asarray([r["is_idiom"] for r in eval_rows], dtype=np.int64)
    test_mask = np.asarray([r["orig_split"] == "test" for r in eval_rows], dtype=bool)
    return {
        "surface_only_char": _fit_tfidf_baseline(
            [r["surface_envelope"] for r in train_rows],
            [r["surface_envelope"] for r in eval_rows],
            y_tr, y_ev, test_mask, "char", (2, 5),
        ),
        "masked_context_word": _fit_tfidf_baseline(
            [_mask_mwe_text(r) for r in train_rows],
            [_mask_mwe_text(r) for r in eval_rows],
            y_tr, y_ev, test_mask, "word", (1, 2),
        ),
    }


def _score_wic_subset(cos: np.ndarray, y: np.ndarray, mask: np.ndarray) -> dict:
    """
    Compute cosine AUROC and same-minus-diff margin on one boolean WiC subset.
    """
    if mask.sum() == 0 or len(np.unique(y[mask])) < 2:
        return {"n": int(mask.sum()), "cos_auroc": float("nan"), "cos_margin": float("nan")}
    sub_c, sub_y = cos[mask], y[mask]
    same = float(sub_c[sub_y == 1].mean())
    diff = float(sub_c[sub_y == 0].mean())
    return {"n": int(mask.sum()), "cos_auroc": float(roc_auc_score(sub_y, sub_c)), "cos_margin": same - diff}


def score_wic_unsupervised(
    u1: np.ndarray,
    u2: np.ndarray,
    labels: np.ndarray,
    identical_prefix: np.ndarray,
    same_surface: np.ndarray,
) -> dict:
    """
    Compute unsupervised WiC-638 target cosine AUROC, same-vs-diff margin, and subset readouts.
    """
    a = l2_normalize(u1)
    b = l2_normalize(u2)
    y = np.asarray(labels, dtype=np.int64)
    cos = (a * b).sum(axis=-1)
    same_c = float(cos[y == 1].mean())
    diff_c = float(cos[y == 0].mean())
    id_pref = np.asarray(identical_prefix, dtype=bool)
    same_surf = np.asarray(same_surface, dtype=bool)
    return {
        "cos_auroc": float(roc_auc_score(y, cos)),
        "same_sense_cos": same_c,
        "diff_sense_cos": diff_c,
        "cos_margin": same_c - diff_c,
        "per_item_cos": cos,
        "subsets": {
            "non_identical_prefix": _score_wic_subset(cos, y, ~id_pref),
            "identical_prefix": _score_wic_subset(cos, y, id_pref),
            "differing_surface": _score_wic_subset(cos, y, ~same_surf),
            "same_surface": _score_wic_subset(cos, y, same_surf),
        },
    }


def score_wic_grouped_probe(
    u1: np.ndarray,
    u2: np.ndarray,
    labels: np.ndarray,
    clusters: list[str],
) -> dict:
    """
    Run 5-fold lemma-and-sentence-grouped CV logistic probe on WiC pair features (`C=1.0`).
    """
    a = l2_normalize(u1)
    b = l2_normalize(u2)
    feats = np.concatenate([a, b, np.abs(a - b), a * b], axis=-1)
    y = np.asarray(labels, dtype=np.int64)
    groups = np.asarray(clusters)
    cv = StratifiedGroupKFold(n_splits=5)

    probs = np.zeros(y.size, dtype=np.float64)
    preds = np.zeros(y.size, dtype=np.int64)
    for tr_idx, te_idx in cv.split(feats, y, groups):
        clf = LogisticRegression(C=1.0, max_iter=2000, solver="lbfgs", random_state=42)
        clf.fit(feats[tr_idx], y[tr_idx])
        probs[te_idx] = clf.predict_proba(feats[te_idx])[:, 1]
        preds[te_idx] = (probs[te_idx] >= 0.5).astype(np.int64)
    return {
        "grouped_probe_bal_acc": float(balanced_accuracy_score(y, preds)),
        "grouped_probe_auroc": float(roc_auc_score(y, probs)),
        "per_item_pred": preds,
    }


def _retrieval_from_sim(sim: np.ndarray) -> dict:
    """
    Compute directional and bidirectional Recall@1/5 plus per-item R@1 hit arrays from `(N, N)` similarity.
    """
    n = sim.shape[0]
    idx = np.arange(n)
    en2zh_top1 = np.argmax(sim, axis=1)
    zh2en_top1 = np.argmax(sim, axis=0)
    en2zh_h1 = (en2zh_top1 == idx).astype(np.float64)
    zh2en_h1 = (zh2en_top1 == idx).astype(np.float64)

    k5 = min(5, n)
    en2zh_top5 = np.argpartition(-sim, kth=k5 - 1, axis=1)[:, :k5]
    zh2en_top5 = np.argpartition(-sim.T, kth=k5 - 1, axis=1)[:, :k5]
    en2zh_h5 = (en2zh_top5 == idx[:, None]).any(axis=1).astype(np.float64)
    zh2en_h5 = (zh2en_top5 == idx[:, None]).any(axis=1).astype(np.float64)
    return {
        "en2zh_r1": float(en2zh_h1.mean()),
        "zh2en_r1": float(zh2en_h1.mean()),
        "bidir_r1": float(0.5 * (en2zh_h1.mean() + zh2en_h1.mean())),
        "en2zh_r5": float(en2zh_h5.mean()),
        "zh2en_r5": float(zh2en_h5.mean()),
        "bidir_r5": float(0.5 * (en2zh_h5.mean() + zh2en_h5.mean())),
        "en2zh_hit1": en2zh_h1,
        "zh2en_hit1": zh2en_h1,
    }


def _apply_csls(sim: np.ndarray, k: int = 10) -> np.ndarray:
    """
    Compute CSLS-k similarity matrix `2 * S - r_row - r_col` without mutating centering.
    """
    kk = min(k, sim.shape[0])
    r_row = np.partition(sim, -kk, axis=1)[:, -kk:].mean(axis=1, keepdims=True)
    r_col = np.partition(sim, -kk, axis=0)[-kk:, :].mean(axis=0, keepdims=True)
    return 2.0 * sim - r_row - r_col


def _mutual_knn(en_n: np.ndarray, zh_n: np.ndarray, k: int = 10) -> float:
    """
    Compute mean mutual k-NN overlap `|N_k(x) ∩ N_k(y)| / k` between English and Chinese self-similarity graphs.
    """
    n = en_n.shape[0]
    kk = min(k, max(1, n - 1))
    s_en = en_n @ en_n.T
    s_zh = zh_n @ zh_n.T
    np.fill_diagonal(s_en, -np.inf)
    np.fill_diagonal(s_zh, -np.inf)
    nn_en = np.argpartition(-s_en, kth=kk - 1, axis=1)[:, :kk]
    nn_zh = np.argpartition(-s_zh, kth=kk - 1, axis=1)[:, :kk]
    overlaps = [len(set(nn_en[i].tolist()) & set(nn_zh[i].tolist())) / float(kk) for i in range(n)]
    return float(np.mean(overlaps))


def score_flores_alignment(
    en: np.ndarray,
    zh: np.ndarray,
    unseen_url_mask: np.ndarray,
    no_lex_mask: np.ndarray,
    k: int = 10,
) -> dict:
    """
    Score FLORES-997 retrieval separating raw, centered, raw CSLS, and centered CSLS plus language silhouette.
    """
    en_n = l2_normalize(en)
    zh_n = l2_normalize(zh)
    en_c = l2_normalize(en_n - en_n.mean(axis=0, keepdims=True))
    zh_c = l2_normalize(zh_n - zh_n.mean(axis=0, keepdims=True))

    s_raw = en_n @ zh_n.T
    s_cent = en_c @ zh_c.T
    raw_res = _retrieval_from_sim(s_raw)
    cent_res = _retrieval_from_sim(s_cent)
    csls_raw_res = _retrieval_from_sim(_apply_csls(s_raw, k=k))
    csls_cent_res = _retrieval_from_sim(_apply_csls(s_cent, k=k))

    n = en_n.shape[0]
    both = np.concatenate([en_n, zh_n], axis=0)
    lang_y = np.concatenate([np.zeros(n, dtype=np.int64), np.ones(n, dtype=np.int64)])
    sil_all = silhouette_samples(both, lang_y, metric="cosine")
    pair_sil = 0.5 * (sil_all[:n] + sil_all[n:])

    um = np.asarray(unseen_url_mask, dtype=bool)
    nm = np.asarray(no_lex_mask, dtype=bool)
    return {
        "raw": raw_res,
        "centered": cent_res,
        "csls_raw": csls_raw_res,
        "csls_centered": csls_cent_res,
        "mutual_knn_10": _mutual_knn(en_n, zh_n, k=k),
        "language_silhouette": float(pair_sil.mean()),
        "per_pair_lang_sil": pair_sil,
        "subsets_fixed_pool": {
            "unseen_url_en2zh_raw_r1": float(raw_res["en2zh_hit1"][um].mean()) if um.any() else None,
            "unseen_url_zh2en_raw_r1": float(raw_res["zh2en_hit1"][um].mean()) if um.any() else None,
            "unseen_url_bidir_raw_r1": float(0.5 * (raw_res["en2zh_hit1"][um].mean() + raw_res["zh2en_hit1"][um].mean())) if um.any() else None,
            "no_lex_en2zh_raw_r1": float(raw_res["en2zh_hit1"][nm].mean()) if nm.any() else None,
            "no_lex_zh2en_raw_r1": float(raw_res["zh2en_hit1"][nm].mean()) if nm.any() else None,
            "no_lex_bidir_raw_r1": float(0.5 * (raw_res["en2zh_hit1"][nm].mean() + raw_res["zh2en_hit1"][nm].mean())) if nm.any() else None,
        },
    }


def score_flores_char_ngram_baseline(en_texts: list[str], zh_texts: list[str]) -> dict:
    """
    Compute character-trigram TF-IDF cosine retrieval baseline on FLORES EN-ZH pairs.
    """
    vec = TfidfVectorizer(analyzer="char", ngram_range=(3, 3), lowercase=False)
    x_all = vec.fit_transform(en_texts + zh_texts)
    n = len(en_texts)
    sim = (x_all[:n] @ x_all[n:].T).toarray()
    res = _retrieval_from_sim(sim)
    return {k: res[k] for k in ("en2zh_r1", "zh2en_r1", "bidir_r1", "en2zh_r5", "zh2en_r5", "bidir_r5")}


def build_shared_basis_flores_2d(
    en_by_mode: dict[str, np.ndarray],
    zh_by_mode: dict[str, np.ndarray],
    pair_ids: list[int],
    ref_mode: str = "on",
    n_pairs: int = 60,
    seed: int = 42,
) -> dict:
    """
    Fit one 2D PCA basis on `ref_mode` and project identical matched EN-ZH pairs across all modes.
    """
    n_total = len(pair_ids)
    rng = np.random.default_rng(seed)
    take = min(n_pairs, n_total)
    chosen = np.sort(rng.choice(n_total, size=take, replace=False))

    en_ref = l2_normalize(en_by_mode[ref_mode])
    zh_ref = l2_normalize(zh_by_mode[ref_mode])
    ref_all = np.concatenate([en_ref, zh_ref], axis=0)
    pca = PCA(n_components=2, random_state=seed)
    pca.fit(ref_all)

    modes_2d: dict[str, dict] = {}
    for m_name in en_by_mode:
        en_p = pca.transform(l2_normalize(en_by_mode[m_name])[chosen])
        zh_p = pca.transform(l2_normalize(zh_by_mode[m_name])[chosen])
        modes_2d[m_name] = {
            "en": np.round(en_p, 4).tolist(),
            "zh": np.round(zh_p, 4).tolist(),
            "mean_pair_l2": float(np.linalg.norm(en_p - zh_p, axis=-1).mean()),
        }
    return {
        "ref_mode": ref_mode,
        "pair_ids": [int(pair_ids[i]) for i in chosen.tolist()],
        "explained_variance_ratio": [float(v) for v in pca.explained_variance_ratio_.tolist()],
        "modes": modes_2d,
    }


def _cluster_index_groups(clusters: list[str]) -> list[np.ndarray]:
    """
    Group item indices deterministically by cluster identifier.
    """
    by_c: dict[str, list[int]] = {}
    for idx, cid in enumerate(clusters):
        by_c.setdefault(str(cid), []).append(idx)
    return [np.asarray(by_c[c], dtype=np.int64) for c in sorted(by_c)]


def paired_cluster_test_mean(
    vals_a: np.ndarray,
    vals_b: np.ndarray,
    clusters: list[str],
    n_reps: int = 10000,
    seed: int = 42,
) -> dict:
    """
    Run 10k-replicate paired cluster bootstrap 95% CI and two-sided cluster randomization on item means.
    """
    a = np.asarray(vals_a, dtype=np.float64)
    b = np.asarray(vals_b, dtype=np.float64)
    groups = _cluster_index_groups(clusters)
    n_c = len(groups)
    c_sums = np.asarray([(a[g] - b[g]).sum() for g in groups], dtype=np.float64)
    c_lens = np.asarray([g.size for g in groups], dtype=np.float64)

    obs = float((a - b).mean())
    rng = np.random.default_rng(seed)
    draws = rng.integers(0, n_c, size=(n_reps, n_c))
    boot_diffs = c_sums[draws].sum(axis=1) / np.maximum(c_lens[draws].sum(axis=1), 1.0)
    ci_lo, ci_hi = np.percentile(boot_diffs, [2.5, 97.5])

    signs = rng.choice(np.array([-1.0, 1.0]), size=(n_reps, n_c))
    null_diffs = (signs * c_sums[None, :]).sum(axis=1) / max(float(c_lens.sum()), 1.0)
    p_val = float((1 + np.sum(np.abs(null_diffs) >= abs(obs) - 1e-12)) / (n_reps + 1))
    return {
        "diff": obs,
        "ci95": [float(ci_lo), float(ci_hi)],
        "se": float(boot_diffs.std(ddof=1)),
        "p_value": p_val,
        "n_clusters": n_c,
        "n_reps": n_reps,
    }


def _balanced_acc_ratio(hp: np.ndarray, hn: np.ndarray, np_: np.ndarray, nn_: np.ndarray) -> np.ndarray:
    """
    Vectorized binary balanced accuracy from positive and negative hit sums and counts.
    """
    return 0.5 * (hp / np.maximum(np_, 1.0) + hn / np.maximum(nn_, 1.0))


def paired_cluster_test_balanced_acc(
    preds_a: np.ndarray,
    preds_b: np.ndarray,
    y_true: np.ndarray,
    clusters: list[str],
    n_reps: int = 10000,
    seed: int = 42,
) -> dict:
    """
    Run 10k paired cluster bootstrap 95% CI and cluster randomization on balanced accuracy difference.
    """
    y = np.asarray(y_true, dtype=np.int64)
    ha = (np.asarray(preds_a, dtype=np.int64) == y).astype(np.float64)
    hb = (np.asarray(preds_b, dtype=np.int64) == y).astype(np.float64)
    groups = _cluster_index_groups(clusters)
    n_c = len(groups)

    pos_n = np.asarray([(y[g] == 1).sum() for g in groups], dtype=np.float64)
    neg_n = np.asarray([(y[g] == 0).sum() for g in groups], dtype=np.float64)
    pa_pos = np.asarray([ha[g][y[g] == 1].sum() for g in groups], dtype=np.float64)
    pa_neg = np.asarray([ha[g][y[g] == 0].sum() for g in groups], dtype=np.float64)
    pb_pos = np.asarray([hb[g][y[g] == 1].sum() for g in groups], dtype=np.float64)
    pb_neg = np.asarray([hb[g][y[g] == 0].sum() for g in groups], dtype=np.float64)

    obs = float(
        _balanced_acc_ratio(pa_pos.sum(), pa_neg.sum(), pos_n.sum(), neg_n.sum())
        - _balanced_acc_ratio(pb_pos.sum(), pb_neg.sum(), pos_n.sum(), neg_n.sum())
    )
    rng = np.random.default_rng(seed)
    draws = rng.integers(0, n_c, size=(n_reps, n_c))
    dp, dn = pos_n[draws].sum(axis=1), neg_n[draws].sum(axis=1)
    boot_diffs = (
        _balanced_acc_ratio(pa_pos[draws].sum(axis=1), pa_neg[draws].sum(axis=1), dp, dn)
        - _balanced_acc_ratio(pb_pos[draws].sum(axis=1), pb_neg[draws].sum(axis=1), dp, dn)
    )
    ci_lo, ci_hi = np.percentile(boot_diffs, [2.5, 97.5])

    swaps = rng.random((n_reps, n_c)) < 0.5
    tp, tn = float(pos_n.sum()), float(neg_n.sum())
    ap = np.where(swaps, pb_pos[None, :], pa_pos[None, :]).sum(axis=1)
    an = np.where(swaps, pb_neg[None, :], pa_neg[None, :]).sum(axis=1)
    bp = np.where(swaps, pa_pos[None, :], pb_pos[None, :]).sum(axis=1)
    bn = np.where(swaps, pa_neg[None, :], pb_neg[None, :]).sum(axis=1)
    null_diffs = _balanced_acc_ratio(ap, an, tp, tn) - _balanced_acc_ratio(bp, bn, tp, tn)
    p_val = float((1 + np.sum(np.abs(null_diffs) >= abs(obs) - 1e-12)) / (n_reps + 1))
    return {
        "diff": obs,
        "ci95": [float(ci_lo), float(ci_hi)],
        "se": float(boot_diffs.std(ddof=1)),
        "p_value": p_val,
        "n_clusters": n_c,
        "n_reps": n_reps,
    }


def paired_cluster_test_auroc(
    scores_a: np.ndarray,
    scores_b: np.ndarray,
    y_true: np.ndarray,
    clusters: list[str],
    n_reps: int = 10000,
    seed: int = 42,
) -> dict:
    """
    Run 10k paired cluster bootstrap 95% CI and cluster-swap randomization on binary ROC-AUC difference.
    """
    sa = np.asarray(scores_a, dtype=np.float64)
    sb = np.asarray(scores_b, dtype=np.float64)
    y = np.asarray(y_true, dtype=np.int64)
    groups = _cluster_index_groups(clusters)
    n_c = len(groups)

    obs = float(fast_binary_auroc(y, sa) - fast_binary_auroc(y, sb))
    rng = np.random.default_rng(seed)

    # Fast index lookup: map each item to its cluster index for vectorized swapping.
    item_cid = np.empty(y.size, dtype=np.int64)
    for c_idx, g in enumerate(groups):
        item_cid[g] = c_idx

    boot_diffs = np.empty(n_reps, dtype=np.float64)
    for r in range(n_reps):
        picked = rng.integers(0, n_c, size=n_c)
        idx = np.concatenate([groups[c] for c in picked])
        boot_diffs[r] = fast_binary_auroc(y[idx], sa[idx]) - fast_binary_auroc(y[idx], sb[idx])
    ci_lo, ci_hi = np.nanpercentile(boot_diffs, [2.5, 97.5])

    null_diffs = np.empty(n_reps, dtype=np.float64)
    rank_a = rankdata(sa, method="average") / float(sa.size)
    rank_b = rankdata(sb, method="average") / float(sb.size)
    for r in range(n_reps):
        swap_c = rng.random(n_c) < 0.5
        swap_i = swap_c[item_cid]
        ra = np.where(swap_i, rank_b, rank_a)
        rb = np.where(swap_i, rank_a, rank_b)
        null_diffs[r] = fast_binary_auroc(y, ra) - fast_binary_auroc(y, rb)
    p_val = float((1 + np.sum(np.abs(null_diffs) >= abs(obs) - 1e-12)) / (n_reps + 1))
    return {
        "diff": obs,
        "ci95": [float(ci_lo), float(ci_hi)],
        "se": float(boot_diffs.std(ddof=1)),
        "p_value": p_val,
        "n_clusters": n_c,
        "n_reps": n_reps,
    }


def _multi_ref_cluster_swap_null(
    pa_pos: np.ndarray,
    pa_neg: np.ndarray,
    pb_pos_k: np.ndarray,
    pb_neg_k: np.ndarray,
    swaps: np.ndarray,
    tp: float,
    tn: float,
) -> np.ndarray:
    """
    Compute cluster-swap null distribution averaging per-draw balanced-accuracy diffs across `K` reference draws.
    """
    null_per_k = []
    for k in range(pb_pos_k.shape[0]):
        ap = np.where(swaps, pb_pos_k[k][None, :], pa_pos[None, :]).sum(axis=1)
        an = np.where(swaps, pb_neg_k[k][None, :], pa_neg[None, :]).sum(axis=1)
        bp = np.where(swaps, pa_pos[None, :], pb_pos_k[k][None, :]).sum(axis=1)
        bn = np.where(swaps, pa_neg[None, :], pb_neg_k[k][None, :]).sum(axis=1)
        null_per_k.append(_balanced_acc_ratio(ap, an, tp, tn) - _balanced_acc_ratio(bp, bn, tp, tn))
    return np.mean(null_per_k, axis=0)


def paired_cluster_test_multi_ref_balanced_acc(
    preds_a: np.ndarray,
    preds_b_list: list[np.ndarray],
    y_true: np.ndarray,
    clusters: list[str],
    n_reps: int = 10000,
    seed: int = 42,
) -> dict:
    """
    Compare `preds_a` against the per-draw metric mean of `K` reference draws `preds_b_list`
    inside every cluster-bootstrap and cluster-swap replicate (zero item-probability ensembling).
    """
    assert preds_b_list, "preds_b_list must be non-empty"
    if len(preds_b_list) == 1:
        return paired_cluster_test_balanced_acc(preds_a, preds_b_list[0], y_true, clusters, n_reps=n_reps, seed=seed)

    y = np.asarray(y_true, dtype=np.int64)
    ha = (np.asarray(preds_a, dtype=np.int64) == y).astype(np.float64)
    hb_list = [(np.asarray(pb, dtype=np.int64) == y).astype(np.float64) for pb in preds_b_list]
    groups = _cluster_index_groups(clusters)
    n_c, k_draws = len(groups), len(hb_list)

    pos_n = np.asarray([(y[g] == 1).sum() for g in groups], dtype=np.float64)
    neg_n = np.asarray([(y[g] == 0).sum() for g in groups], dtype=np.float64)
    pa_pos = np.asarray([ha[g][y[g] == 1].sum() for g in groups], dtype=np.float64)
    pa_neg = np.asarray([ha[g][y[g] == 0].sum() for g in groups], dtype=np.float64)
    pb_pos_k = np.asarray([[hb[g][y[g] == 1].sum() for g in groups] for hb in hb_list], dtype=np.float64)
    pb_neg_k = np.asarray([[hb[g][y[g] == 0].sum() for g in groups] for hb in hb_list], dtype=np.float64)

    m_a = float(_balanced_acc_ratio(pa_pos.sum(), pa_neg.sum(), pos_n.sum(), neg_n.sum()))
    m_b = float(np.mean([_balanced_acc_ratio(pb_pos_k[k].sum(), pb_neg_k[k].sum(), pos_n.sum(), neg_n.sum()) for k in range(k_draws)]))
    obs = m_a - m_b

    rng = np.random.default_rng(seed)
    draws = rng.integers(0, n_c, size=(n_reps, n_c))
    dp, dn = pos_n[draws].sum(axis=1), neg_n[draws].sum(axis=1)
    boot_a = _balanced_acc_ratio(pa_pos[draws].sum(axis=1), pa_neg[draws].sum(axis=1), dp, dn)
    boot_b = np.mean([_balanced_acc_ratio(pb_pos_k[k][draws].sum(axis=1), pb_neg_k[k][draws].sum(axis=1), dp, dn) for k in range(k_draws)], axis=0)
    boot_diffs = boot_a - boot_b
    ci_lo, ci_hi = np.percentile(boot_diffs, [2.5, 97.5])

    null_diffs = _multi_ref_cluster_swap_null(pa_pos, pa_neg, pb_pos_k, pb_neg_k, rng.random((n_reps, n_c)) < 0.5, float(pos_n.sum()), float(neg_n.sum()))
    p_val = float((1 + np.sum(np.abs(null_diffs) >= abs(obs) - 1e-12)) / (n_reps + 1))
    return {
        "diff": obs,
        "ci95": [float(ci_lo), float(ci_hi)],
        "se": float(boot_diffs.std(ddof=1)),
        "p_value": p_val,
        "n_clusters": n_c,
        "n_reps": n_reps,
        "n_ref_draws": k_draws,
    }


def paired_cluster_test_multi_ref_auroc(
    scores_a: np.ndarray,
    scores_b_list: list[np.ndarray],
    y_true: np.ndarray,
    clusters: list[str],
    n_reps: int = 10000,
    seed: int = 42,
) -> dict:
    """
    Compare binary ROC-AUC of `scores_a` against the per-draw metric mean of `K` reference draws
    `scores_b_list` inside every cluster-bootstrap and cluster-swap replicate.
    """
    assert scores_b_list, "scores_b_list must be non-empty"
    if len(scores_b_list) == 1:
        return paired_cluster_test_auroc(scores_a, scores_b_list[0], y_true, clusters, n_reps=n_reps, seed=seed)

    sa = np.asarray(scores_a, dtype=np.float64)
    sb_list = [np.asarray(sb, dtype=np.float64) for sb in scores_b_list]
    y = np.asarray(y_true, dtype=np.int64)
    groups = _cluster_index_groups(clusters)
    n_c, k_draws = len(groups), len(sb_list)

    obs = float(fast_binary_auroc(y, sa) - np.mean([fast_binary_auroc(y, sb) for sb in sb_list]))
    rng = np.random.default_rng(seed)

    item_cid = np.empty(y.size, dtype=np.int64)
    for c_idx, g in enumerate(groups):
        item_cid[g] = c_idx

    boot_diffs = np.empty(n_reps, dtype=np.float64)
    for r in range(n_reps):
        picked = rng.integers(0, n_c, size=n_c)
        idx = np.concatenate([groups[c] for c in picked])
        yi = y[idx]
        boot_diffs[r] = fast_binary_auroc(yi, sa[idx]) - float(np.mean([fast_binary_auroc(yi, sb[idx]) for sb in sb_list]))
    ci_lo, ci_hi = np.nanpercentile(boot_diffs, [2.5, 97.5])

    rank_a = rankdata(sa, method="average") / float(sa.size)
    rank_b_list = [rankdata(sb, method="average") / float(sb.size) for sb in sb_list]
    null_diffs = np.empty(n_reps, dtype=np.float64)
    for r in range(n_reps):
        swap_c = rng.random(n_c) < 0.5
        swap_i = swap_c[item_cid]
        d_k = 0.0
        for rb_k in rank_b_list:
            ra = np.where(swap_i, rb_k, rank_a)
            rb = np.where(swap_i, rank_a, rb_k)
            d_k += fast_binary_auroc(y, ra) - fast_binary_auroc(y, rb)
        null_diffs[r] = d_k / float(k_draws)
    p_val = float((1 + np.sum(np.abs(null_diffs) >= abs(obs) - 1e-12)) / (n_reps + 1))
    return {
        "diff": obs,
        "ci95": [float(ci_lo), float(ci_hi)],
        "se": float(np.nanstd(boot_diffs, ddof=1)),
        "p_value": p_val,
        "n_clusters": n_c,
        "n_reps": n_reps,
        "n_ref_draws": k_draws,
    }


def holm_bonferroni(p_values: dict[str, float]) -> dict[str, float]:
    """
    Apply step-down Holm-Bonferroni family-wise error correction to a named mapping of p-values.
    """
    items = sorted(p_values.items(), key=lambda kv: kv[1])
    m = len(items)
    adjusted: dict[str, float] = {}
    running_max = 0.0
    for rank, (name, p) in enumerate(items):
        adj = min(1.0, max(running_max, float(p) * (m - rank)))
        running_max = adj
        adjusted[name] = adj
    return adjusted
