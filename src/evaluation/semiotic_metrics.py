"""
Peer-reviewed semantic, semiotic, and embedding-space cloud metrics for ACL representation analysis.

Implements exact literature definitions:
- IsoScore (Rudman et al., ACL 2022): covariance-eigenvalue isotropy measure on PCA-rotated spaces.
- Hubness skewness (Radovanovic et al., 2010): k-occurrence skewness, max hub count, and anti-hub share.
- Semantic cloud geometry: cosine Silhouette, Davies-Bouldin, leave-one-out 1-NN/5-NN purity, and 3D PCA.
- Word-sense separation (Ethayarajh, EMNLP 2019; Garí Soler & Apidianaki, TACL 2021): self-similarity,
  intra- vs. inter-sense cosine margin, unsupervised cosine AUROC, and 5-fold CV linear probe + V-info.
- Non-compositional MWE / idiom analysis (Dankers et al., ACL 2022; MAGPIE): paired idiomatic vs. literal
  routing/gate delta, literal-vs-idiomatic cloud separation, and compositionality shift from word parts.
- Cross-lingual parallel alignment (FLORES EN-ZH): raw & CSLS Recall@1/5, mutual k-NN, language Silhouette.
"""

from __future__ import annotations

import math

import numpy as np
from scipy.stats import skew
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import davies_bouldin_score, log_loss, roc_auc_score, silhouette_score
from sklearn.model_selection import StratifiedKFold


def _l2_normalize(x: np.ndarray) -> np.ndarray:
    """
    Row-normalize a 2D float64 matrix to unit Euclidean length.
    """
    arr = np.asarray(x, dtype=np.float64)
    norms = np.linalg.norm(arr, axis=-1, keepdims=True)
    return arr / np.maximum(norms, 1e-12)


def compute_isoscore(x: np.ndarray, max_dim: int = 256) -> float:
    """
    Compute Rudman et al. (ACL 2022) IsoScore in `[0, 1]` from covariance eigenvalues.
    """
    arr = np.asarray(x, dtype=np.float64)
    if arr.ndim != 2 or arr.shape[0] < 4:
        return float("nan")

    centered = arr - arr.mean(axis=0, keepdims=True)
    _, svals, _ = np.linalg.svd(centered, full_matrices=False)
    eig = (svals**2) / max(arr.shape[0] - 1, 1)
    n_dim = min(int(eig.shape[0]), int(max_dim))
    if n_dim < 2:
        return float("nan")

    eig = eig[:n_dim]
    norm = float(np.linalg.norm(eig))
    if norm < 1e-12:
        return 0.0

    # Normalize eigenvalues so ||eig_hat||_2 = sqrt(n) matching isotropic identity covariance.
    eig_hat = math.sqrt(n_dim) * eig / norm
    delta = float(np.linalg.norm(eig_hat - 1.0)) / math.sqrt(2.0 * (n_dim - math.sqrt(n_dim)))
    phi = ((n_dim - (delta**2) * (n_dim - math.sqrt(n_dim))) ** 2 - n_dim) / (n_dim**2 - n_dim)
    return float(np.clip(phi, 0.0, 1.0))


def compute_hubness_skewness(x: np.ndarray, k: int = 10) -> dict[str, float | int]:
    """
    Compute k-occurrence hubness skewness, max k-occurrence, and anti-hub fraction under cosine similarity.
    """
    xn = _l2_normalize(x)
    n = xn.shape[0]
    if n <= k + 1:
        return {"k": int(k), "skewness": float("nan"), "max_occ": 0, "antihub_frac": float("nan")}

    sim = xn @ xn.T
    np.fill_diagonal(sim, -np.inf)
    nn_idx = np.argpartition(-sim, kth=k, axis=1)[:, :k]
    counts = np.bincount(nn_idx.ravel(), minlength=n)
    return {
        "k": int(k),
        "skewness": float(skew(counts)) if float(np.std(counts)) > 1e-12 else 0.0,
        "max_occ": int(counts.max()),
        "mean_occ": float(counts.mean()),
        "antihub_frac": float(np.mean(counts == 0)),
    }


def project_pca_3d(x: np.ndarray, max_points: int = 240) -> dict[str, list]:
    """
    Compute deterministic 3D PCA coordinates and explained variance ratio for embedding-cloud plots.
    """
    arr = np.asarray(x, dtype=np.float64)
    centered = arr - arr.mean(axis=0, keepdims=True)
    u, svals, _ = np.linalg.svd(centered, full_matrices=False)
    var = svals**2
    tot = float(var.sum()) + 1e-12
    k = min(3, u.shape[1])
    coords = u[:, :k] * svals[:k]
    if k < 3:
        coords = np.pad(coords, ((0, 0), (0, 3 - k)))

    step = max(1, int(math.ceil(arr.shape[0] / max_points)))
    idx = np.arange(0, arr.shape[0], step)[:max_points]
    return {
        "indices": [int(i) for i in idx],
        "coords_3d": [[round(float(v), 4) for v in row] for row in coords[idx]],
        "explained_var_ratio": [round(float(var[i] / tot), 4) if i < len(var) else 0.0 for i in range(3)],
    }


def compute_cloud_geometry(x: np.ndarray, labels: list[str] | np.ndarray, max_pca_points: int = 240) -> dict:
    """
    Measure semantic category cloud separation (Silhouette, Davies-Bouldin, 1/5-NN purity, cosine margin).
    """
    xn = _l2_normalize(x)
    lab_arr = np.asarray(labels)
    uniq, y = np.unique(lab_arr, return_inverse=True)
    n = xn.shape[0]
    if len(uniq) < 2 or n < len(uniq) + 2:
        return {"n_points": int(n), "n_classes": int(len(uniq)), "silhouette_cosine": float("nan")}

    sim = xn @ xn.T
    np.fill_diagonal(sim, -np.inf)
    order = np.argsort(-sim, axis=1)
    p1 = float(np.mean(y[order[:, 0]] == y))
    k5 = min(5, n - 1)
    p5 = float(np.mean(y[order[:, :k5]] == y[:, None]))

    same_mask = (y[:, None] == y[None, :]) & (~np.eye(n, dtype=bool))
    diff_mask = y[:, None] != y[None, :]
    intra = float(sim[same_mask].mean()) if same_mask.any() else float("nan")
    inter = float(sim[diff_mask].mean()) if diff_mask.any() else float("nan")

    pca = project_pca_3d(xn, max_points=max_pca_points)
    pca["labels"] = [str(lab_arr[i]) for i in pca["indices"]]
    return {
        "n_points": int(n),
        "n_classes": int(len(uniq)),
        "classes": [str(c) for c in uniq],
        "silhouette_cosine": float(silhouette_score(xn, y, metric="cosine")),
        "davies_bouldin": float(davies_bouldin_score(xn, y)),
        "knn1_purity": p1,
        "knn5_purity": p5,
        "intra_class_cos": intra,
        "inter_class_cos": inter,
        "intra_minus_inter_cos": float(intra - inter),
        "isoscore": compute_isoscore(x),
        "hubness": compute_hubness_skewness(x, k=min(10, max(2, n // 5))),
        "pca_cloud": pca,
    }


def _cv_linear_probe(features: np.ndarray, labels: np.ndarray, n_splits: int = 5) -> dict[str, float]:
    """
    Run stratified 5-fold L2-regularized logistic regression returning accuracy and V-Information bits.
    """
    y = np.asarray(labels, dtype=np.int64)
    if len(np.unique(y)) < 2 or len(y) < n_splits * 2:
        return {"acc": float("nan"), "v_info_bits": float("nan")}

    p_pos = float(np.mean(y))
    h_y = -(p_pos * math.log2(max(p_pos, 1e-12)) + (1.0 - p_pos) * math.log2(max(1.0 - p_pos, 1e-12)))
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=42)
    accs, cond_ent = [], []
    for tr, va in skf.split(features, y):
        clf = LogisticRegression(C=1.0, max_iter=500, random_state=42)
        clf.fit(features[tr], y[tr])
        probs = clf.predict_proba(features[va])
        accs.append(float(np.mean(clf.predict(features[va]) == y[va])))
        cond_ent.append(float(log_loss(y[va], probs, labels=[0, 1])) / math.log(2.0))
    return {"acc": float(np.mean(accs)), "v_info_bits": float(h_y - np.mean(cond_ent))}


def compute_sense_separation(emb1: np.ndarray, emb2: np.ndarray, same_sense: np.ndarray) -> dict[str, float | int]:
    """
    Evaluate WiC word-sense cloud geometry (Ethayarajh self-similarity, intra/inter margin, AUROC, probe).
    """
    u1, u2 = _l2_normalize(emb1), _l2_normalize(emb2)
    y = np.asarray(same_sense, dtype=np.int64)
    pair_cos = np.sum(u1 * u2, axis=-1)
    same_c = pair_cos[y == 1]
    diff_c = pair_cos[y == 0]
    intra = float(same_c.mean()) if same_c.size else float("nan")
    inter = float(diff_c.mean()) if diff_c.size else float("nan")

    # Background random-pair cosine (anisotropy baseline) for Ethayarajh anisotropy-adjusted contextualization.
    all_u = np.concatenate([u1, u2], axis=0)
    bg_sim = all_u @ all_u.T
    bg_cos = float((bg_sim.sum() - np.trace(bg_sim)) / max(all_u.shape[0] * (all_u.shape[0] - 1), 1))
    feats = np.concatenate([np.abs(u1 - u2), u1 * u2], axis=-1)
    probe = _cv_linear_probe(feats, y)
    return {
        "n_pairs": int(y.size),
        "self_similarity_all": float(pair_cos.mean()),
        "self_similarity_aniso_adj": float(pair_cos.mean() - bg_cos),
        "background_anisotropy": bg_cos,
        "intra_sense_cos": intra,
        "inter_sense_cos": inter,
        "sense_separation_margin": float(intra - inter),
        "unsupervised_cos_auroc": float(roc_auc_score(y, pair_cos)) if len(np.unique(y)) == 2 else float("nan"),
        "probe_acc": probe["acc"],
        "probe_v_info_bits": probe["v_info_bits"],
        "isoscore": compute_isoscore(np.concatenate([emb1, emb2], axis=0)),
        "hubness": compute_hubness_skewness(all_u, k=10),
    }


def _paired_mwe_deltas(
    hp: np.ndarray,
    comp_shift: np.ndarray,
    y: np.ndarray,
    mwe_ids: list[str],
    route_rates: np.ndarray | None,
    native_gates: np.ndarray | None,
) -> dict[str, float | int]:
    """
    Compute paired within-MWE literal vs. idiomatic Silhouette, cosine margin, shift, and routing deltas.
    """
    seps, sils, shifts, rates, gates = [], [], [], [], []
    mwe_arr = np.asarray(mwe_ids)
    for mwe in np.unique(mwe_arr):
        idx = np.where(mwe_arr == mwe)[0]
        yi = y[idx]
        if int((yi == 1).sum()) < 2 or int((yi == 0).sum()) < 2:
            continue
        sub = hp[idx]
        sim = sub @ sub.T
        same = (yi[:, None] == yi[None, :]) & (~np.eye(len(idx), dtype=bool))
        diff = yi[:, None] != yi[None, :]
        seps.append(float(sim[same].mean() - sim[diff].mean()))
        sils.append(float(silhouette_score(sub, yi, metric="cosine")))
        shifts.append(float(comp_shift[idx[yi == 1]].mean() - comp_shift[idx[yi == 0]].mean()))
        if route_rates is not None:
            rates.append(float(route_rates[idx[yi == 1]].mean() - route_rates[idx[yi == 0]].mean()))
        if native_gates is not None:
            gates.append(float(native_gates[idx[yi == 1]].mean() - native_gates[idx[yi == 0]].mean()))
    res: dict[str, float | int] = {
        "n_paired_mwes": int(len(seps)),
        "within_mwe_silhouette_mean": float(np.mean(sils)) if sils else float("nan"),
        "within_mwe_cos_margin_mean": float(np.mean(seps)) if seps else float("nan"),
        "within_mwe_comp_shift_delta": float(np.mean(shifts)) if shifts else float("nan"),
    }
    if route_rates is not None:
        res["within_mwe_route_rate_delta"] = float(np.mean(rates)) if rates else float("nan")
    if native_gates is not None:
        res["within_mwe_native_gate_delta"] = float(np.mean(gates)) if gates else float("nan")
    return res


def compute_mwe_noncompositionality(
    phrase_embs: np.ndarray,
    part_mean_embs: np.ndarray,
    is_idiom: np.ndarray,
    mwe_ids: list[str],
    route_rates: np.ndarray | None = None,
    native_gates: np.ndarray | None = None,
) -> dict:
    """
    Evaluate MAGPIE idiomatic vs. literal MWE semiotics: paired gate/rate, cloud separation, compositionality.
    """
    hp = _l2_normalize(phrase_embs)
    hparts = _l2_normalize(part_mean_embs)
    y = np.asarray(is_idiom, dtype=np.int64)
    comp_shift = 1.0 - np.sum(hp * hparts, axis=-1)
    paired = _paired_mwe_deltas(hp, comp_shift, y, mwe_ids, route_rates, native_gates)
    probe = _cv_linear_probe(hp, y)
    pca = project_pca_3d(hp, max_points=240)
    pca["labels"] = ["idiomatic" if y[i] == 1 else "literal" for i in pca["indices"]]
    pca["mwes"] = [str(mwe_ids[i]) for i in pca["indices"]]

    out = {
        "n_items": int(y.size),
        "n_idiomatic": int((y == 1).sum()),
        "n_literal": int((y == 0).sum()),
        **paired,
        "global_idiom_vs_literal_silhouette": float(silhouette_score(hp, y, metric="cosine")) if len(np.unique(y)) == 2 else float("nan"),
        "idiom_vs_literal_probe_acc": probe["acc"],
        "idiom_vs_literal_v_info_bits": probe["v_info_bits"],
        "comp_shift_idiomatic": float(comp_shift[y == 1].mean()) if (y == 1).any() else float("nan"),
        "comp_shift_literal": float(comp_shift[y == 0].mean()) if (y == 0).any() else float("nan"),
        "pca_cloud": pca,
    }
    if route_rates is not None:
        out["route_rate_idiomatic"] = float(route_rates[y == 1].mean())
        out["route_rate_literal"] = float(route_rates[y == 0].mean())
    if native_gates is not None:
        out["native_gate_idiomatic"] = float(native_gates[y == 1].mean())
        out["native_gate_literal"] = float(native_gates[y == 0].mean())
    return out


def _bidirectional_recall(score_mat: np.ndarray) -> tuple[float, float]:
    """
    Compute symmetric Recall@1 and Recall@5 for a square parallel similarity matrix.
    """
    n = score_mat.shape[0]
    ar = np.arange(n)
    k5 = min(5, n)
    r_fwd = np.argsort(-score_mat, axis=1)
    r_bwd = np.argsort(-score_mat.T, axis=1)
    r1 = 0.5 * (float(np.mean(r_fwd[:, 0] == ar)) + float(np.mean(r_bwd[:, 0] == ar)))
    r5 = 0.5 * (
        float(np.mean(np.any(r_fwd[:, :k5] == ar[:, None], axis=1)))
        + float(np.mean(np.any(r_bwd[:, :k5] == ar[:, None], axis=1)))
    )
    return r1, r5


def compute_crosslingual_alignment(emb_en: np.ndarray, emb_zh: np.ndarray, k: int = 10) -> dict:
    """
    Measure EN-ZH parallel meaning-cloud alignment: raw & CSLS Recall@1/5, mutual k-NN, language Silhouette.
    """
    en_n, zh_n = _l2_normalize(emb_en), _l2_normalize(emb_zh)
    n = en_n.shape[0]
    sim = en_n @ zh_n.T
    diag = np.diag(sim)
    off = sim[~np.eye(n, dtype=bool)]
    r1_raw, r5_raw = _bidirectional_recall(sim)

    en_c = _l2_normalize(emb_en - emb_en.mean(axis=0, keepdims=True))
    zh_c = _l2_normalize(emb_zh - emb_zh.mean(axis=0, keepdims=True))
    sim_c = en_c @ zh_c.T
    kk = min(k, max(1, n - 1))
    r_en = np.sort(sim_c, axis=1)[:, -kk:].mean(axis=1, keepdims=True)
    r_zh = np.sort(sim_c, axis=0)[-kk:, :].mean(axis=0, keepdims=True)
    r1_csls, r5_csls = _bidirectional_recall(2.0 * sim_c - r_en - r_zh)

    s_en, s_zh = en_c @ en_c.T, zh_c @ zh_c.T
    np.fill_diagonal(s_en, -np.inf)
    np.fill_diagonal(s_zh, -np.inf)
    kn_en = np.argpartition(-s_en, kth=kk, axis=1)[:, :kk]
    kn_zh = np.argpartition(-s_zh, kth=kk, axis=1)[:, :kk]
    mknn = float(np.mean([len(set(kn_en[i]).intersection(kn_zh[i])) / kk for i in range(n)]))

    joint = np.concatenate([en_n, zh_n], axis=0)
    lang_y = np.concatenate([np.zeros(n, dtype=np.int64), np.ones(n, dtype=np.int64)])
    pca = project_pca_3d(joint, max_points=200)
    pca["labels"] = ["EN" if lang_y[i] == 0 else "ZH" for i in pca["indices"]]
    pca["pair_ids"] = [int(i % n) for i in pca["indices"]]
    return {
        "n_pairs": int(n),
        "raw_recall_at_1": r1_raw,
        "raw_recall_at_5": r5_raw,
        "csls_recall_at_1": r1_csls,
        "csls_recall_at_5": r5_csls,
        "parallel_cos_mean": float(diag.mean()),
        "nonparallel_cos_mean": float(off.mean()),
        "parallel_cos_margin": float(diag.mean() - off.mean()),
        "mutual_knn_10": mknn,
        "language_island_silhouette": float(silhouette_score(joint, lang_y, metric="cosine")),
        "isoscore_joint": compute_isoscore(np.concatenate([emb_en, emb_zh], axis=0)),
        "pca_cloud": pca,
    }
