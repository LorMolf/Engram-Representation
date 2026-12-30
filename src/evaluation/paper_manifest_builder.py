"""
Deterministic `paper_sync_manifest.json` and `paper_sync_report.md` builder for ACL 2027 manuscript handoff.

Extracts unrounded floats, rounded display strings, pre-rounded signed deltas and ranks, full provenance
(`source_json`, `mode_key`, `router_variant`, `carry_mode`), unadjusted 10k cluster-bootstrap contrasts,
`k=0` vs `k=8` BLT config diffs, and Qwen3.8 NF4 parity from raw `results/*.json` files.
"""

from __future__ import annotations

import math

from evaluation.paired_contrasts import hard_zero_mechanical_reference


_MODEL_SLUGS: tuple[str, ...] = ("blt_1b", "blt_7b", "qwen4", "qwen38")
_SHARED_METRICS: tuple[tuple[str, int, bool, bool], ...] = (
    ("en_bpb", 3, False, True),
    ("zh_bpb", 3, False, True),
    ("code_bpb", 3, False, True),
    ("math_bpb", 3, False, True),
    ("unseen_bpb", 3, False, True),
    ("hs_clean", 1, True, False),
    ("hs_noisy", 1, True, False),
    ("arc_c", 1, True, False),
    ("xw_zh", 1, True, False),
    ("blimp", 1, True, False),
)


def _fmt_val(val: float | None, decimals: int, is_pct: bool) -> str:
    """
    Format a finite float (or `--` if missing) with uniform rounding and no negative zero.
    """
    if val is None or not math.isfinite(float(val)):
        return "--"
    scaled = (100.0 if is_pct else 1.0) * float(val)
    rounded = round(scaled, decimals)
    if rounded == 0.0:
        rounded = 0.0
    return f"{rounded:.{decimals}f}"


def _fmt_delta(val: float | None, ref: float | None, decimals: int, is_pct: bool) -> str:
    """
    Format pre-rounded signed difference `val - ref`.
    """
    if val is None or ref is None or not (math.isfinite(float(val)) and math.isfinite(float(ref))):
        return "--"
    diff = (100.0 if is_pct else 1.0) * (float(val) - float(ref))
    rounded = round(diff, decimals)
    if rounded == 0.0:
        rounded = 0.0
    sign = "+" if rounded >= 0.0 else "-"
    return f"{sign}{abs(rounded):.{decimals}f}"


def _rank_candidates(rows: dict[str, dict[str, float]], key: str, lower_better: bool) -> dict[str, int]:
    """
    Compute pre-rounded rank (`1` = best, `2` = second best) across non-reference modes (`on`/`off` excluded).
    """
    scored = [
        (m, float(r[key]))
        for m, r in rows.items()
        if m not in ("on", "off") and key in r and r[key] is not None and math.isfinite(float(r[key]))
    ]
    scored.sort(key=lambda kv: kv[1] if lower_better else -kv[1])
    ranks: dict[str, int] = {}
    for idx, (m, _) in enumerate(scored[:2], start=1):
        ranks[m] = idx
    return ranks


def _extract_shared_core_row(mode_entry: dict) -> dict[str, float]:
    """
    Extract canonical Pass-A metrics (including unseen TR/AR/HI mean BPB) from one mode entry.
    """
    doms = mode_entry.get("domains", {})
    hs = mode_entry.get("hellaswag", {})
    noisy_keys = [k for k in ("antspeak", "drop", "randomcase", "repeat", "uppercase") if k in hs]
    hs_noisy = float(sum(hs[k]["accuracy"] for k in noisy_keys) / len(noisy_keys)) if noisy_keys else math.nan
    unseen_vals = [float(doms[k]["bpb"]) for k in ("fw2_tur_Latn", "fw2_arb_Arab", "fw2_hin_Deva") if k in doms]
    unseen_mean = float(sum(unseen_vals) / len(unseen_vals)) if unseen_vals else math.nan
    return {
        "en_rate": float(doms["fineweb_en"]["realized_lookup_rate"]),
        "en_bpb": float(doms["fineweb_en"]["bpb"]),
        "zh_bpb": float(doms["fw2_cmn_Hani"]["bpb"]),
        "tr_bpb": float(doms["fw2_tur_Latn"]["bpb"]) if "fw2_tur_Latn" in doms else math.nan,
        "ar_bpb": float(doms["fw2_arb_Arab"]["bpb"]) if "fw2_arb_Arab" in doms else math.nan,
        "hi_bpb": float(doms["fw2_hin_Deva"]["bpb"]) if "fw2_hin_Deva" in doms else math.nan,
        "unseen_bpb": unseen_mean,
        "code_bpb": float(doms["python_code"]["bpb"]),
        "math_bpb": float(doms["math_gsm8k"]["bpb"]),
        "hs_clean": float(hs["clean"]["accuracy"]),
        "hs_noisy": hs_noisy,
        "arc_c": float(mode_entry["arc_challenge"]["accuracy"]),
        "xw_zh": float(mode_entry["xwinograd_zh"]["accuracy_clean_483"]),
        "blimp": float(mode_entry["blimp"]["accuracy_all"]),
    }


def _collect_shared_table(loaded: dict[str, dict]) -> dict[str, dict[str, dict]]:
    """
    Build structured Table 2 rows with raw floats, formatted strings, pre-rounded deltas vs `on`, and ranks.
    """
    out: dict[str, dict[str, dict]] = {}
    for slug in _MODEL_SLUGS:
        fname = f"{slug}_acl_suite.json"
        if fname not in loaded:
            continue
        suite = loaded[fname]
        shared = suite.get("passes", {}).get("shared", {}).get("modes", suite.get("modes", {}))
        raw_rows = {m: _extract_shared_core_row(v) for m, v in shared.items() if "domains" in v and "fineweb_en" in v["domains"]}
        ref_on = raw_rows.get("on", {})
        ranks_by_metric = {k: _rank_candidates(raw_rows, k, lb) for k, _, _, lb in _SHARED_METRICS}

        formatted: dict[str, dict] = {}
        for mname, vals in raw_rows.items():
            cells = {}
            for k, dec, is_pct, _ in _SHARED_METRICS:
                cells[k] = {
                    "raw": vals.get(k),
                    "formatted": _fmt_val(vals.get(k), dec, is_pct),
                    "delta_vs_on": _fmt_delta(vals.get(k), ref_on.get(k), dec, is_pct),
                    "rank": ranks_by_metric[k].get(mname),
                }
            formatted[mname] = {
                "source_json": fname,
                "mode_key": mname,
                "en_rate": vals["en_rate"],
                "en_rate_fmt": _fmt_val(vals["en_rate"], 3, False),
                "cells": cells,
            }
        out[slug] = formatted
    return out


def _collect_contrasts_ledger(loaded: dict[str, dict]) -> dict[str, dict]:
    """
    Flatten all unadjusted 10k cluster-bootstrap contrasts from form-meaning, suite, and router-vs-lexical JSONs.
    """
    ledger: dict[str, dict] = {}
    for slug in _MODEL_SLUGS:
        fm_file = f"{slug}_form_meaning_audit.json"
        if fm_file in loaded:
            c_block = loaded[fm_file].get("contrasts") or {}
            for fam in ("primary_family_holm", "secondary"):
                for cname, metrics in (c_block.get(fam) or {}).items():
                    if not isinstance(metrics, dict):
                        continue
                    for mkey, rec in metrics.items():
                        if isinstance(rec, dict) and ("diff" in rec or "delta" in rec):
                            ledger[f"{slug}.fm.{cname}.{mkey}"] = {
                                "source_json": fm_file,
                                "delta": rec.get("delta", rec.get("diff")),
                                "se": rec.get("se"),
                                "ci95": rec.get("ci95"),
                                "p_two_sided": rec.get("p_value"),
                                "n_clusters": rec.get("n_clusters"),
                            }

        rvl_file = f"{slug}_router_vs_lexical.json"
        if rvl_file in loaded:
            streams = loaded[rvl_file].get("streams") or {}
            for sname, srec in streams.items():
                rep_c = (srec or {}).get("repetition_content") or {}
                for rname, rrec in rep_c.items():
                    if not isinstance(rrec, dict):
                        continue
                    for kind, bkey in (("doc", "doc_paired_bootstrap_first_vs_repeat"), ("pos", "position_matched_control")):
                        brec = rrec.get(bkey)
                        if isinstance(brec, dict) and "delta" in brec:
                            ci = brec.get("ci95") or [brec.get("ci_low"), brec.get("ci_high")]
                            ledger[f"{slug}.repetition_{kind}.{sname}.{rname}"] = {
                                "source_json": rvl_file,
                                "delta": brec.get("delta"),
                                "se": brec.get("se"),
                                "ci95": ci,
                                "p_two_sided": brec.get("p_value", brec.get("p_two_sided")),
                                "n_clusters": brec.get("n_clusters"),
                            }
    return ledger


def _extract_shared_energy_panel(loaded: dict[str, dict]) -> list[dict]:
    """
    Extract Layer-2 Shared Energy `S_i` stage rows across Qwen4 & Qwen3.8 with mechanical `r * S_dense` reference.
    """
    stages = ("lookup", "direct", "conv_in", "conv_out", "final")
    q4_se = (loaded.get("qwen4_hnet_mechanistic.json") or {}).get("shared_energy") or {}
    q38_se = (loaded.get("qwen38_hnet_mechanistic.json") or {}).get("shared_energy") or {}
    q4_rate = float((((loaded.get("qwen4_hnet_mechanistic.json") or {}).get("variants") or {}).get("brm_n4_int4", {}).get("fineweb_en", {}).get("chunk_lengths", {}).get("realized_rate")) or 0.25)
    q38_rate = float((((loaded.get("qwen38_hnet_mechanistic.json") or {}).get("variants") or {}).get("brm_n4_int4", {}).get("fineweb_en", {}).get("chunk_lengths", {}).get("realized_rate")) or 0.25)

    rows: list[dict] = []
    for st in stages:
        q4_on = float(((q4_se.get("on") or {}).get(st) or {}).get("overall") or 0.0)
        q4_brm = float(((q4_se.get("brm_n4_int4") or {}).get(st) or {}).get("overall") or 0.0)
        q4_hz = float(((q4_se.get("brm_n4_hardzero_int4") or {}).get(st) or {}).get("overall") or 0.0)
        q38_on = float(((q38_se.get("on") or {}).get(st) or {}).get("overall") or 0.0)
        q38_brm = float(((q38_se.get("brm_n4_int4") or {}).get(st) or {}).get("overall") or 0.0)
        q38_hz = float(((q38_se.get("brm_n4_hardzero_int4") or {}).get(st) or {}).get("overall") or 0.0)
        rows.append(
            {
                "stage": st,
                "q4_dense": q4_on,
                "q4_brm": q4_brm,
                "q4_hz": q4_hz,
                "q4_hz_ref": hard_zero_mechanical_reference(q4_on, q4_rate) if st in ("lookup", "direct") else q4_on,
                "q38_dense": q38_on,
                "q38_brm": q38_brm,
                "q38_hz": q38_hz,
                "q38_hz_ref": hard_zero_mechanical_reference(q38_on, q38_rate) if st in ("lookup", "direct") else q38_on,
            },
        )
    return rows


def _extract_k0_vs_k8_config_diff(loaded: dict[str, dict], archived_bigram: dict[str, dict] | None) -> dict[str, dict]:
    """
    Compare archived `k=0` bigram vs live `k=8` causal-conv BLT training stamps and realized per-stream rates.
    """
    diff: dict[str, dict] = {}
    arch = archived_bigram or {}
    for slug in ("blt_1b", "blt_7b"):
        fname = f"{slug}_official_hnet_training.json"
        cur = loaded.get(fname)
        old = arch.get(fname)
        if not cur:
            continue
        diff[slug] = {
            "k8_resume_stamp": cur.get("resume_stamp"),
            "k0_resume_stamp": old.get("resume_stamp") if isinstance(old, dict) else None,
            "k8_variants": {
                k: {
                    "best_val_loss": v.get("best_val_loss"),
                    "best_val_rate": v.get("best_val_rate"),
                    "best_stream_val_rates": v.get("best_stream_val_rates"),
                    "router_conv_kernel": v.get("router_conv_kernel"),
                    "carry_mode": v.get("carry_mode"),
                }
                for k, v in (cur.get("training_summary") or {}).items()
                if isinstance(v, dict)
            },
            "k0_variants": {
                k: {
                    "best_val_loss": v.get("best_val_loss"),
                    "best_val_rate": v.get("best_val_rate"),
                    "best_stream_val_rates": v.get("best_stream_val_rates"),
                }
                for k, v in ((old or {}).get("training_summary") or {}).items()
                if isinstance(v, dict)
            },
        }
    return diff


def build_paper_sync_manifest(
    loaded: dict[str, dict],
    *,
    archived_bigram: dict[str, dict] | None = None,
) -> dict[str, object]:
    """
    Build the canonical display-keyed `paper_sync_manifest.json` payload from verified `results/*.json` files.
    """
    shared_table = _collect_shared_table(loaded)
    contrasts = _collect_contrasts_ledger(loaded)
    q38_parity = loaded.get("qwen38_nf4_parity.json")

    return {
        "schema_version": "acl2027-v2-4model",
        "models_present": sorted(shared_table.keys()),
        "contrasts": contrasts,
        "displays": {
            "tab_main_cross_model": shared_table,
            "fig_gate_alignment": {
                "panel_c_shared_energy": _extract_shared_energy_panel(loaded),
            },
            "tab_A1_blt_k0_vs_k8_diff": _extract_k0_vs_k8_config_diff(loaded, archived_bigram),
            "tab_A6_qwen38_nf4_parity": q38_parity,
        },
    }


def format_paper_sync_report(manifest: dict[str, object]) -> str:
    """
    Render a human-readable Markdown summary (`paper_sync_report.md`) from `manifest`.
    """
    models = manifest.get("models_present") or []
    contrasts = manifest.get("contrasts") or {}
    p_lt_005 = sum(
        1
        for r in contrasts.values()
        if isinstance(r, dict) and r.get("p_two_sided") is not None and float(r["p_two_sided"]) < 0.05
    )
    lines = [
        "# ACL 2027 Paper Sync Report",
        "",
        f"- **Schema:** `{manifest.get('schema_version')}`",
        f"- **Models loaded:** `{', '.join(models) if models else 'none'}`",
        f"- **Contrasts extracted:** `{len(contrasts)}` (`p < 0.05`: `{p_lt_005}`)",
        "",
        "## Core Table Coverage (`tab_main_cross_model`)",
        "",
        "| Model | Modes Present | Dense EN BPB | Off EN BPB | BRM N=2 EN BPB | BRM N=4 EN BPB |",
        "| :--- | ---: | ---: | ---: | ---: | ---: |",
    ]
    shared = (manifest.get("displays") or {}).get("tab_main_cross_model") or {}
    for slug in _MODEL_SLUGS:
        if slug not in shared:
            continue
        m = shared[slug]
        brm2 = m.get("brm_n2_int4", m.get("brm_n2_multi_int4", {}))
        brm4 = m.get("brm_n4_int4", m.get("brm_n4_multi_int4", {}))
        lines.append(
            f"| `{slug}` | {len(m)} | {m.get('on', {}).get('cells', {}).get('en_bpb', {}).get('formatted', '--')} "
            f"| {m.get('off', {}).get('cells', {}).get('en_bpb', {}).get('formatted', '--')} "
            f"| {brm2.get('cells', {}).get('en_bpb', {}).get('formatted', '--')} "
            f"| {brm4.get('cells', {}).get('en_bpb', {}).get('formatted', '--')} |",
        )
    return "\n".join(lines) + "\n"
