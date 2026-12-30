"""
Offline statistical analyzer for cached ACL form-vs-meaning audit embeddings.

Reads `<cache_dir>/manifest.json` and per-mode `<mode>.npz` files, computes all primary and
secondary metrics, lexical baselines, 10,000-replicate paired cluster-bootstrap 95% CIs,
two-sided cluster-level randomization tests, Holm-Bonferroni correction across the 9 prespecified
primary contrasts, FLORES L2-vs-L20 crossover difference-of-differences tests, BPB transparency
summaries, and shared-basis paired 2D FLORES coordinates.

Usage:
    python -m evaluation.analyze_form_meaning_stats \
        --cache-dir .cache/runs/form_meaning_qwen4 \
        --out-path results/qwen4_form_meaning_audit.json \
        --n-reps 10000
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from scipy.stats import spearmanr

from evaluation.acl_bootstrap_stats import (
    collect_runtime_env_metadata,
    model_slug_from_id,
    save_json_atomic,
)
from evaluation.form_meaning_metrics import (
    build_shared_basis_flores_2d,
    holm_bonferroni,
    paired_cluster_test_auroc,
    paired_cluster_test_balanced_acc,
    paired_cluster_test_mean,
    paired_cluster_test_multi_ref_auroc,
    paired_cluster_test_multi_ref_balanced_acc,
    score_flores_alignment,
    score_flores_char_ngram_baseline,
    score_magpie_lexical_baselines,
    score_magpie_probe,
    score_wic_grouped_probe,
    score_wic_unsupervised,
)
from evaluation.qwen4_router_ops import LEXICAL_MODE_NAMES


def _strip_arrays(obj):
    """
    Recursively remove raw NumPy arrays from metric dicts before JSON serialization.
    """
    if isinstance(obj, dict):
        return {k: _strip_arrays(v) for k, v in obj.items() if not isinstance(v, np.ndarray)}
    if isinstance(obj, list):
        return [_strip_arrays(v) for v in obj]
    if isinstance(obj, (np.floating, np.integer)):
        return obj.item()
    return obj


def _within_mwe_rate_delta(rates: np.ndarray, meta: list[dict]) -> dict:
    """
    Compute mean figurative vs literal span lookup rates and within-MWE paired rate delta.
    """
    y = np.asarray([r["is_idiom"] for r in meta], dtype=np.int64)
    by_mwe: dict[str, dict[int, list[float]]] = {}
    for r, val in zip(meta, rates.tolist()):
        by_mwe.setdefault(r["idiom"], {0: [], 1: []})[int(r["is_idiom"])].append(float(val))
    deltas = [
        float(np.mean(b[1]) - np.mean(b[0]))
        for b in by_mwe.values()
        if b[0] and b[1]
    ]
    return {
        "figurative_mean": float(rates[y == 1].mean()),
        "literal_mean": float(rates[y == 0].mean()),
        "within_mwe_delta": float(np.mean(deltas)) if deltas else float("nan"),
    }


def _score_mode_layer(
    npz,
    lay: str,
    manifest: dict,
    flores_only: bool,
    run_wic_probe: bool,
) -> tuple[dict, dict]:
    """
    Score all applicable benchmarks at one layer/stage for one cached mode, returning `(summary, raw_items)`.
    """
    fl_meta = manifest["flores_meta"]
    unseen_m = np.asarray([r["unseen_url"] for r in fl_meta], dtype=bool)
    nolex_m = np.asarray([not r["has_numeral_or_latin_in_zh"] for r in fl_meta], dtype=bool)
    fl_mean = score_flores_alignment(npz[f"flores_en__mean__{lay}"], npz[f"flores_zh__mean__{lay}"], unseen_m, nolex_m)
    fl_fin = score_flores_alignment(npz[f"flores_en__final__{lay}"], npz[f"flores_zh__final__{lay}"], unseen_m, nolex_m)
    layer_summary = {
        "flores_mean": _strip_arrays(fl_mean),
        "flores_final_summary": {
            "raw_bidir_r1": fl_fin["raw"]["bidir_r1"],
            "csls_centered_bidir_r1": fl_fin["csls_centered"]["bidir_r1"],
            "language_silhouette": fl_fin["language_silhouette"],
        },
    }
    raw_items: dict = {
        "flores_en2zh_h1": fl_mean["raw"]["en2zh_hit1"],
        "flores_zh2en_h1": fl_mean["raw"]["zh2en_hit1"],
        "flores_bidir_h1": 0.5 * (fl_mean["raw"]["en2zh_hit1"] + fl_mean["raw"]["zh2en_hit1"]),
        "flores_csls_en2zh_h1": fl_mean["csls_raw"]["en2zh_hit1"],
        "flores_csls_zh2en_h1": fl_mean["csls_raw"]["zh2en_hit1"],
        "flores_csls_bidir_h1": 0.5 * (fl_mean["csls_raw"]["en2zh_hit1"] + fl_mean["csls_raw"]["zh2en_hit1"]),
        "flores_pair_sil": fl_mean["per_pair_lang_sil"],
    }
    if flores_only:
        return layer_summary, raw_items

    mt_meta, me_meta, w_meta = manifest["magpie_train_meta"], manifest["magpie_eval_meta"], manifest["wic_meta"]
    y_tr = np.asarray([r["is_idiom"] for r in mt_meta], dtype=np.int64)
    y_ev = np.asarray([r["is_idiom"] for r in me_meta], dtype=np.int64)
    test_m = np.asarray([r["orig_split"] == "test" for r in me_meta], dtype=bool)
    mg_fin = score_magpie_probe(npz[f"magpie_train__final__{lay}"], y_tr, npz[f"magpie_eval__final__{lay}"], y_ev, test_m)
    mg_mean = score_magpie_probe(npz[f"magpie_train__mean__{lay}"], y_tr, npz[f"magpie_eval__mean__{lay}"], y_ev, test_m)
    if "magpie_eval__ends_at_patch_boundary" in npz:
        bm = np.asarray(npz["magpie_eval__ends_at_patch_boundary"], dtype=bool)
        if bm.any() and len(np.unique(y_ev[bm])) == 2:
            pr = mg_fin["per_item_pred"][bm]
            mg_fin["boundary_aligned_balanced_acc"] = float(0.5 * ((pr[y_ev[bm] == 1] == 1).mean() + (pr[y_ev[bm] == 0] == 0).mean()))
            mg_fin["boundary_aligned_n"] = int(bm.sum())

    w_y = np.asarray([r["label"] for r in w_meta], dtype=np.int64)
    w_idpref = np.asarray([r["identical_prefix"] for r in w_meta], dtype=bool)
    w_samesurf = np.asarray([r["same_surface"] for r in w_meta], dtype=bool)
    wc_fin = score_wic_unsupervised(npz[f"wic_s1__final__{lay}"], npz[f"wic_s2__final__{lay}"], w_y, w_idpref, w_samesurf)
    wc_mean = score_wic_unsupervised(npz[f"wic_s1__mean__{lay}"], npz[f"wic_s2__mean__{lay}"], w_y, w_idpref, w_samesurf)
    if run_wic_probe:
        wc_fin["grouped_probe"] = _strip_arrays(score_wic_grouped_probe(npz[f"wic_s1__final__{lay}"], npz[f"wic_s2__final__{lay}"], w_y, [r["cluster_id"] for r in w_meta]))

    layer_summary.update({"magpie_final": _strip_arrays(mg_fin), "magpie_mean": _strip_arrays(mg_mean), "wic_final": _strip_arrays(wc_fin), "wic_mean": _strip_arrays(wc_mean)})
    raw_items.update({"magpie_pred": mg_fin["per_item_pred"], "magpie_prob": mg_fin["per_item_prob"], "wic_cos": wc_fin["per_item_cos"]})
    return layer_summary, raw_items


def _summarize_mode_diagnostics(npz, manifest: dict, flores_only: bool) -> dict:
    """
    Summarize exact realized span lookup rates, effective carried gates, and PLE RMS per stream.
    """
    diag: dict = {
        "flores_en_rate": float(npz["flores_en__span_rate"].mean()),
        "flores_zh_rate": float(npz["flores_zh__span_rate"].mean()),
    }
    if "flores_en__span_eff_gate" in npz:
        diag["flores_en_eff_gate"] = float(npz["flores_en__span_eff_gate"].mean())
        diag["flores_zh_eff_gate"] = float(npz["flores_zh__span_eff_gate"].mean())
        diag["flores_en_ple_rms"] = float(npz["flores_en__span_ple_rms"].mean())
        diag["flores_zh_ple_rms"] = float(npz["flores_zh__span_ple_rms"].mean())
    if flores_only:
        return diag

    diag["magpie_eval_rate"] = _within_mwe_rate_delta(npz["magpie_eval__span_rate"], manifest["magpie_eval_meta"])
    diag["wic_s1_rate"] = float(npz["wic_s1__span_rate"].mean())
    diag["wic_s2_rate"] = float(npz["wic_s2__span_rate"].mean())
    if "magpie_eval__span_eff_gate" in npz:
        diag["magpie_eval_eff_gate"] = _within_mwe_rate_delta(npz["magpie_eval__span_eff_gate"], manifest["magpie_eval_meta"])
        diag["magpie_eval_ple_rms"] = float(npz["magpie_eval__span_ple_rms"].mean())
        diag["wic_s1_eff_gate"] = float(npz["wic_s1__span_eff_gate"].mean())
        diag["wic_s2_eff_gate"] = float(npz["wic_s2__span_eff_gate"].mean())
    if "magpie_eval__ends_at_patch_boundary" in npz:
        diag["magpie_eval_patch_boundary_frac"] = float(npz["magpie_eval__ends_at_patch_boundary"].mean())
    return diag


def _build_resample_average(raw_by_mode: dict[str, dict[str, dict]], layers: list[str]) -> dict[str, dict] | None:
    """
    Collect all available donor-swap offset draws (`on_resample_*`) so nonlinear metrics (balanced accuracy,
    AUROC) average per-draw task metrics inside each bootstrap replicate without item-level ensembling.
    """
    seeds = sorted(m for m in raw_by_mode if m.startswith("on_resample_"))
    if not seeds:
        return None
    pooled: dict[str, dict] = {}
    for lay in layers:
        entry: dict = {"multi_draws": True, "draw_names": list(seeds)}
        for key in (
            "flores_en2zh_h1",
            "flores_zh2en_h1",
            "flores_bidir_h1",
            "flores_csls_en2zh_h1",
            "flores_csls_zh2en_h1",
            "flores_csls_bidir_h1",
            "flores_pair_sil",
        ):
            if all(key in raw_by_mode[s][lay] for s in seeds):
                entry[key] = np.mean([raw_by_mode[s][lay][key] for s in seeds], axis=0)
        if all("magpie_pred" in raw_by_mode[s][lay] for s in seeds):
            entry["magpie_pred_list"] = [raw_by_mode[s][lay]["magpie_pred"] for s in seeds]
        if all("wic_cos" in raw_by_mode[s][lay] for s in seeds):
            entry["wic_cos_list"] = [raw_by_mode[s][lay]["wic_cos"] for s in seeds]
        pooled[lay] = entry
    return pooled


def _run_flores_contrasts(
    a_raw: dict,
    b_raw: dict,
    c_fl: list[str],
    u_fl: np.ndarray,
    n_reps: int,
    seed: int,
) -> dict:
    """
    Compute paired cluster-bootstrap contrasts on FLORES raw and CSLS-10 retrieval Recall@1.
    """
    out = {
        "flores": paired_cluster_test_mean(a_raw["flores_bidir_h1"], b_raw["flores_bidir_h1"], c_fl, n_reps=n_reps, seed=seed + 3),
        "flores_en2zh": paired_cluster_test_mean(a_raw["flores_en2zh_h1"], b_raw["flores_en2zh_h1"], c_fl, n_reps=n_reps, seed=seed + 4),
        "flores_zh2en": paired_cluster_test_mean(a_raw["flores_zh2en_h1"], b_raw["flores_zh2en_h1"], c_fl, n_reps=n_reps, seed=seed + 5),
    }
    if "flores_csls_bidir_h1" in a_raw and "flores_csls_bidir_h1" in b_raw:
        out["flores_csls"] = paired_cluster_test_mean(
            a_raw["flores_csls_bidir_h1"], b_raw["flores_csls_bidir_h1"], c_fl, n_reps=n_reps, seed=seed + 7,
        )
        out["flores_csls_en2zh"] = paired_cluster_test_mean(
            a_raw["flores_csls_en2zh_h1"], b_raw["flores_csls_en2zh_h1"], c_fl, n_reps=n_reps, seed=seed + 8,
        )
        out["flores_csls_zh2en"] = paired_cluster_test_mean(
            a_raw["flores_csls_zh2en_h1"], b_raw["flores_csls_zh2en_h1"], c_fl, n_reps=n_reps, seed=seed + 9,
        )
    if u_fl.any():
        u_clusters = [c_fl[i] for i in np.flatnonzero(u_fl)]
        out["flores_unseen_url"] = paired_cluster_test_mean(
            a_raw["flores_bidir_h1"][u_fl], b_raw["flores_bidir_h1"][u_fl], u_clusters, n_reps=n_reps, seed=seed + 6,
        )
    return out


def _run_contrast_triple(
    a_raw: dict,
    b_raw: dict,
    manifest: dict,
    n_reps: int,
    seed: int,
) -> dict:
    """
    Run paired cluster-bootstrap + cluster-randomization tests across MAGPIE, WiC, and FLORES.
    """
    me_meta, w_meta, fl_meta = manifest["magpie_eval_meta"], manifest["wic_meta"], manifest["flores_meta"]
    y_mg = np.asarray([r["is_idiom"] for r in me_meta], dtype=np.int64)
    c_mg = [r["cluster_id"] for r in me_meta]
    t_mg = np.asarray([r["orig_split"] == "test" for r in me_meta], dtype=bool)
    y_wc = np.asarray([r["label"] for r in w_meta], dtype=np.int64)
    c_wc = [r["cluster_id"] for r in w_meta]
    c_fl = [r["cluster_id"] for r in fl_meta]
    u_fl = np.asarray([r["unseen_url"] for r in fl_meta], dtype=bool)

    out: dict = {}
    if "magpie_pred" in a_raw and "magpie_pred_list" in b_raw:
        out["magpie"] = paired_cluster_test_multi_ref_balanced_acc(
            a_raw["magpie_pred"], b_raw["magpie_pred_list"], y_mg, c_mg, n_reps=n_reps, seed=seed,
        )
        if t_mg.any():
            out["magpie_test_only"] = paired_cluster_test_multi_ref_balanced_acc(
                a_raw["magpie_pred"][t_mg],
                [p[t_mg] for p in b_raw["magpie_pred_list"]],
                y_mg[t_mg],
                [c_mg[i] for i in np.flatnonzero(t_mg)],
                n_reps=n_reps,
                seed=seed + 1,
            )
    elif "magpie_pred" in a_raw and "magpie_pred" in b_raw:
        out["magpie"] = paired_cluster_test_balanced_acc(a_raw["magpie_pred"], b_raw["magpie_pred"], y_mg, c_mg, n_reps=n_reps, seed=seed)
        if t_mg.any():
            out["magpie_test_only"] = paired_cluster_test_balanced_acc(
                a_raw["magpie_pred"][t_mg], b_raw["magpie_pred"][t_mg], y_mg[t_mg], [c_mg[i] for i in np.flatnonzero(t_mg)],
                n_reps=n_reps, seed=seed + 1,
            )
    if "wic_cos" in a_raw and "wic_cos_list" in b_raw:
        out["wic"] = paired_cluster_test_multi_ref_auroc(
            a_raw["wic_cos"], b_raw["wic_cos_list"], y_wc, c_wc, n_reps=n_reps, seed=seed + 2,
        )
    elif "wic_cos" in a_raw and "wic_cos" in b_raw:
        out["wic"] = paired_cluster_test_auroc(a_raw["wic_cos"], b_raw["wic_cos"], y_wc, c_wc, n_reps=n_reps, seed=seed + 2)
    out.update(_run_flores_contrasts(a_raw, b_raw, c_fl, u_fl, n_reps=n_reps, seed=seed))
    return out


def _contrast_pair_rosters(model_kind: str) -> tuple[list[tuple[str, str, str]], list[tuple[str, str, str]]]:
    """
    Return `(primary_pairs, secondary_pairs)` of `(name, mode_a, mode_b)` contrasts for `model_kind`.
    """
    if model_kind == "qwen4":
        return (
            [
                ("on_vs_resample", "on", "on_resample_mean"),
                ("brm_n4_vs_hardzero", "brm_n4_int4", "brm_n4_hardzero_int4"),
                ("brm_n4_vs_adapted_stride", "brm_n4_int4", "fixed_stride_n4_engram_int4"),
            ],
            [
                ("on_vs_resample_1", "on", "on_resample_1"),
                ("on_vs_resample_2", "on", "on_resample_2"),
                ("on_vs_off", "on", "off"),
                ("on_vs_int4_all", "on", "int4_all"),
                ("brm_n4_vs_uniform_matched", "brm_n4_int4", "uniform_matched_n4"),
                ("brm_n4_vs_ffill", "brm_n4_int4", "brm_n4_ffill_int4"),
                ("brm_n4_ffill_vs_adapted_stride_ffill", "brm_n4_ffill_int4", "fixed_stride_n4_engram_ffill_int4"),
                ("brm_n4_ffill_vs_causal_stride_brmple", "brm_n4_ffill_int4", "causal_stride_n4_brmple_ffill_int4"),
                ("brm_n4_ffill_vs_uniform_matched_ffill", "brm_n4_ffill_int4", "uniform_matched_n4_ffill"),
                ("brm_n4_ffill_vs_uniform_isocount_brmple", "brm_n4_ffill_int4", "uniform_isocount_oracle_brmple_ffill_int4"),
                ("brm_n2_vs_adapted_stride_n2", "brm_n2_int4", "fixed_stride_n2_engram_int4"),
                ("brm_n4_int4_vs_int2", "brm_n4_int4", "brm_n4_int2"),
                ("brm_n4_vs_lexical_no_stopword", "brm_n4_int4", "lexical_no_stopword_int4"),
                ("brm_n4_vs_lexical_content_stride", "brm_n4_int4", "lexical_content_stride_n4_int4"),
                ("brm_n4_vs_static_rarity", "brm_n4_int4", "static_rarity_n4_int4"),
                ("on_vs_mean_only", "on", "mean_only"),
                ("on_vs_remove_mean", "on", "remove_mean"),
                ("brm_n4_vs_mean_only", "brm_n4_int4", "mean_only"),
            ],
        )
    return (
        [
            ("on_vs_resample", "on", "on_resample_mean"),
            ("on_vs_off", "on", "off"),
            ("brm_n4_vs_stride_n4", "brm_n4_multi_int4", "fixed_stride_n4_ffill_int4"),
        ],
        [
            ("on_vs_resample_1", "on", "on_resample_1"),
            ("on_vs_resample_2", "on", "on_resample_2"),
            ("on_vs_int4_all", "on", "int4_all"),
            ("on_vs_mean_only", "on", "mean_only"),
            ("brm_n2_vs_stride_n2", "brm_n2_multi_int4", "fixed_stride_n2_ffill_int4"),
            ("brm_n2_ffill_vs_stride_n2", "brm_n2_multi_ffill_int4", "fixed_stride_n2_ffill_int4"),
            ("brm_n2_vs_mean_only", "brm_n2_multi_int4", "mean_only"),
            ("brm_n4_ffill_vs_stride_n4", "brm_n4_multi_ffill_int4", "fixed_stride_n4_ffill_int4"),
            ("brm_n4_int4_vs_int2", "brm_n4_multi_int4", "brm_n4_multi_int2"),
            ("brm_n4_vs_stride_n2", "brm_n4_multi_int4", "fixed_stride_n2_ffill_int4"),
            ("brm_n4_vs_mean_only", "brm_n4_multi_int4", "mean_only"),
        ],
    )


def resolve_primary_layer(manifest: dict) -> str:
    """
    Resolve the mid-depth primary layer (`L20` on 40L Qwen4, `global_out` on BLT).
    """
    if manifest.get("primary_layer"):
        return str(manifest["primary_layer"])
    layers = list(manifest["layers"])
    if manifest["model"] == "qwen4":
        dec = [lay for lay in layers if lay != "L0"]
        assert dec, f"expected decoder taps in layers={layers}"
        return dec[len(dec) // 2]
    return "global_out"


def _compute_flores_crossover(
    raw_by_mode: dict[str, dict[str, dict]],
    manifest: dict,
    primary_layer: str,
    n_reps: int,
) -> dict:
    """
    Compute paired cluster-level L2-vs-mid (`L20` on Qwen4) language-silhouette crossover tests.
    """
    layers = list(manifest["layers"])
    if manifest["model"] != "qwen4" or "L2" not in layers or primary_layer not in layers:
        return {}
    deep_layer = layers[-1] if layers[-1] not in ("L0", "L2", primary_layer) else None
    c_fl = [r["cluster_id"] for r in manifest["flores_meta"]]
    cx_pairs = [
        ("on_vs_resample", "on", "on_resample_mean"),
        ("on_vs_resample_1", "on", "on_resample_1"),
        ("on_vs_resample_2", "on", "on_resample_2"),
        ("on_vs_off", "on", "off"),
        ("brm_n4_vs_hardzero", "brm_n4_int4", "brm_n4_hardzero_int4"),
    ]
    out: dict = {}
    for idx, (cname, ma, mb) in enumerate(cx_pairs):
        if ma not in raw_by_mode or mb not in raw_by_mode:
            continue
        s_a2, s_b2 = raw_by_mode[ma]["L2"]["flores_pair_sil"], raw_by_mode[mb]["L2"]["flores_pair_sil"]
        s_amid, s_bmid = raw_by_mode[ma][primary_layer]["flores_pair_sil"], raw_by_mode[mb][primary_layer]["flores_pair_sil"]
        cx = {
            "early_layer": "L2",
            "mid_layer": primary_layer,
            "deep_layer": deep_layer,
            "delta_L2": paired_cluster_test_mean(s_a2, s_b2, c_fl, n_reps=n_reps, seed=900 + 10 * idx),
            f"delta_{primary_layer}": paired_cluster_test_mean(s_amid, s_bmid, c_fl, n_reps=n_reps, seed=901 + 10 * idx),
            f"diff_in_diff_L2_minus_{primary_layer}": paired_cluster_test_mean(
                s_a2 - s_b2, s_amid - s_bmid, c_fl, n_reps=n_reps, seed=902 + 10 * idx,
            ),
        }
        if deep_layer is not None:
            cx[f"delta_{deep_layer}"] = paired_cluster_test_mean(
                raw_by_mode[ma][deep_layer]["flores_pair_sil"],
                raw_by_mode[mb][deep_layer]["flores_pair_sil"],
                c_fl,
                n_reps=n_reps,
                seed=903 + 10 * idx,
            )
        out[cname] = cx
    return out


def _compute_all_contrasts(
    raw_by_mode: dict[str, dict[str, dict]],
    manifest: dict,
    primary_layer: str,
    n_reps: int,
) -> tuple[dict, dict]:
    """
    Compute the prespecified Holm-corrected primary tests, secondary contrasts, and FLORES crossover test.
    """
    primary_pairs, secondary_pairs = _contrast_pair_rosters(manifest["model"])
    primary_out, secondary_out, p_family = {}, {}, {}
    for idx, (cname, ma, mb) in enumerate(primary_pairs):
        if ma in raw_by_mode and mb in raw_by_mode:
            res = _run_contrast_triple(raw_by_mode[ma][primary_layer], raw_by_mode[mb][primary_layer], manifest, n_reps, 100 + 20 * idx)
            primary_out[cname] = res
            for bench in ("magpie", "wic", "flores"):
                if bench in res:
                    p_family[f"{cname}__{bench}"] = res[bench]["p_value"]

    for k, adj_p in holm_bonferroni(p_family).items():
        cname, bench = k.split("__", 1)
        primary_out[cname][bench]["holm_p_value"] = adj_p

    for idx, (cname, ma, mb) in enumerate(secondary_pairs):
        if ma in raw_by_mode and mb in raw_by_mode:
            secondary_out[cname] = _run_contrast_triple(
                raw_by_mode[ma][primary_layer], raw_by_mode[mb][primary_layer], manifest, n_reps, 500 + 20 * idx,
            )

    crossover = _compute_flores_crossover(raw_by_mode, manifest, primary_layer, n_reps=n_reps)
    return {"primary_family_holm": primary_out, "secondary": secondary_out}, crossover


def _compute_bpb_transparency(modes_out: dict, primary_layer: str) -> dict:
    """
    Build mode-level EN BPB vs semantic transparency table and descriptive Spearman correlations
    (excluding auxiliary lexical heuristic controls so primary regime correlations stay invariant).
    """
    rows, lex_rows = [], []
    for m_name, m_data in modes_out.items():
        if m_data.get("flores_only") or m_data.get("en_bpb") is None:
            continue
        lay = m_data["layers"][primary_layer]
        entry = {
            "mode": m_name,
            "en_bpb": float(m_data["en_bpb"]),
            "en_bpb_rate": m_data.get("en_bpb_rate"),
            "magpie_bal_acc": float(lay["magpie_final"]["balanced_acc"]),
            "wic_cos_auroc": float(lay["wic_final"]["cos_auroc"]),
            "flores_bidir_raw_r1": float(lay["flores_mean"]["raw"]["bidir_r1"]),
        }
        if m_name in LEXICAL_MODE_NAMES:
            lex_rows.append(entry)
        else:
            rows.append(entry)
    spearman = {}
    if len(rows) >= 3:
        bpbs = [r["en_bpb"] for r in rows]
        for key in ("magpie_bal_acc", "wic_cos_auroc", "flores_bidir_raw_r1"):
            rho, p = spearmanr(bpbs, [r[key] for r in rows])
            spearman[key] = {"rho": float(rho), "p_value": float(p), "n_modes": len(rows)}
    out: dict = {"primary_layer": primary_layer, "table": rows, "spearman_vs_en_bpb": spearman}
    if lex_rows:
        out["lexical_controls_table"] = lex_rows
    return out


_KNOWN_MODEL_SLUGS = ("qwen4", "qwen38", "blt_1b", "blt_7b")


def resolve_form_meaning_out_path(cache_dir: Path, out_path: str | Path, model_id: str | None = None) -> Path:
    """
    Resolve model-scoped form-meaning audit JSON output path and guard against cross-model slug collisions.
    """
    if model_id is None:
        manifest = json.loads((cache_dir / "manifest.json").read_text(encoding="utf-8"))
        model_id = str(manifest["model_id"])
    slug = model_slug_from_id(model_id)
    if str(out_path).strip().lower() == "auto":
        return Path("results") / f"{slug}_form_meaning_audit.json"

    resolved = Path(out_path)
    low_name = resolved.name.lower()
    for other in _KNOWN_MODEL_SLUGS:
        if other != slug and other in low_name:
            raise ValueError(
                f"Output path {resolved} carries model slug {other!r} conflicting with cache model_id={model_id!r} ({slug!r})",
            )
    return resolved


def analyze_cache_dir(cache_dir: Path, out_path: Path | str, n_reps: int = 10000) -> dict:
    """
    Compute complete offline metrics, 10k cluster-bootstrap CIs, Holm tests, and paired 2D FLORES JSON.
    """
    manifest = json.loads((cache_dir / "manifest.json").read_text(encoding="utf-8"))
    resolved_out = resolve_form_meaning_out_path(cache_dir, out_path, model_id=str(manifest["model_id"]))
    layers: list[str] = list(manifest["layers"])
    primary_layer = resolve_primary_layer(manifest)
    probe_layers = {primary_layer} | ({"dec_out"} if manifest["model"] == "blt" else set())

    modes_out, raw_by_mode, en_2d, zh_2d = {}, {}, {}, {}
    for mode_name, m_meta in manifest["modes_meta"].items():
        npz_path = cache_dir / f"{mode_name}.npz"
        if not npz_path.is_file():
            raise FileNotFoundError(f"Missing cached form-meaning NPZ referenced by manifest: {npz_path}")
        flores_only = bool(m_meta.get("flores_only", False))
        with np.load(npz_path) as npz:
            per_layer, raw_layers = {}, {}
            for lay in layers:
                per_layer[lay], raw_layers[lay] = _score_mode_layer(npz, lay, manifest, flores_only, lay in probe_layers)
            diag = _summarize_mode_diagnostics(npz, manifest, flores_only)
            en_2d[mode_name] = npz[f"flores_en__mean__{primary_layer}"].astype(np.float32)
            zh_2d[mode_name] = npz[f"flores_zh__mean__{primary_layer}"].astype(np.float32)
        modes_out[mode_name] = {**m_meta, "diagnostics": diag, "layers": per_layer}
        raw_by_mode[mode_name] = raw_layers

    pooled_res = _build_resample_average(raw_by_mode, layers)
    if pooled_res is not None:
        raw_by_mode["on_resample_mean"] = pooled_res

    contrasts, crossover = _compute_all_contrasts(raw_by_mode, manifest, primary_layer, n_reps=n_reps)
    lex_magpie = score_magpie_lexical_baselines(manifest["magpie_train_meta"], manifest["magpie_eval_meta"])
    lex_flores = score_flores_char_ngram_baseline([r["en"] for r in manifest["flores_meta"]], [r["zh"] for r in manifest["flores_meta"]])
    flores_2d = build_shared_basis_flores_2d(en_2d, zh_2d, [r["pair_id"] for r in manifest["flores_meta"]], ref_mode="on", n_pairs=60, seed=42) if "on" in en_2d else {}
    result = {
        "model": manifest["model"],
        "model_id": manifest["model_id"],
        "runtime_env": collect_runtime_env_metadata(),
        "layers": layers,
        "primary_layer": primary_layer,
        "dataset_manifests": manifest["dataset_manifests"],
        "parity_check": manifest.get("parity_check"),
        "lexical_baselines": {"magpie": lex_magpie, "flores_char_3gram": lex_flores},
        "modes": modes_out,
        "contrasts": contrasts,
        "flores_depth_crossover": crossover,
        "bpb_transparency": _compute_bpb_transparency(modes_out, primary_layer),
        "flores_paired_2d": flores_2d,
    }
    save_json_atomic(resolved_out, result)
    return result


def parse_args() -> argparse.Namespace:
    """
    Parse CLI arguments for offline ACL form-vs-meaning statistical analysis.
    """
    p = argparse.ArgumentParser(description="Compute offline 10k cluster-bootstrap stats for ACL form-vs-meaning audit.")
    p.add_argument("--cache-dir", type=Path, required=True)
    p.add_argument("--out-path", default="auto")
    p.add_argument("--n-reps", type=int, default=10000)
    return p.parse_args()


def main() -> None:
    """
    Run offline statistical analysis over cached embeddings and write the final audit JSON.
    """
    args = parse_args()
    out_path = resolve_form_meaning_out_path(args.cache_dir, args.out_path)
    res = analyze_cache_dir(args.cache_dir, out_path, n_reps=args.n_reps)
    print(f"[form-meaning-stats] Wrote {out_path} ({len(res['modes'])} modes, n_reps={args.n_reps})", flush=True)


if __name__ == "__main__":
    main()
