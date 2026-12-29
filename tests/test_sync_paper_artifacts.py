"""
Unit tests for `evaluation.sync_paper_artifacts` strict JSON, LaTeX hygiene, Hume trace, and ULP checks.
"""

from __future__ import annotations

import json
from pathlib import Path

from evaluation.sync_paper_artifacts import (
    REQUIRED_RESULT_FILES,
    audit_paper_tex_hygiene,
    audit_results_json_tree,
    check_ulp_match,
    fmt_num,
    fmt_pct,
    fmt_signed_delta,
    run_strict_audit,
)


def _make_shared_mode(rate: float, en_bpb: float, hs: float) -> dict:
    """
    Build one synthetic Pass-A mode record matching `eval_acl_*_suite.py` JSON schema.
    """
    return {
        "domains": {
            "fineweb_en": {"bpb": en_bpb, "realized_lookup_rate": rate},
            "fw2_cmn_Hani": {"bpb": en_bpb + 0.5, "realized_lookup_rate": rate},
            "fw2_tur_Latn": {"bpb": en_bpb + 0.4, "realized_lookup_rate": rate},
            "fw2_arb_Arab": {"bpb": en_bpb + 0.3, "realized_lookup_rate": rate},
            "fw2_hin_Deva": {"bpb": en_bpb + 0.2, "realized_lookup_rate": rate},
            "python_code": {"bpb": en_bpb - 0.1, "realized_lookup_rate": rate},
            "math_gsm8k": {"bpb": en_bpb - 0.05, "realized_lookup_rate": rate},
        },
        "hellaswag": {
            "clean": {"accuracy": hs},
            "antspeak": {"accuracy": hs - 0.1},
            "drop": {"accuracy": hs - 0.05},
            "randomcase": {"accuracy": hs - 0.03},
            "repeat": {"accuracy": hs - 0.04},
            "uppercase": {"accuracy": hs - 0.02},
        },
        "arc_challenge": {"accuracy": hs - 0.2},
        "xwinograd_zh": {"accuracy_clean_483": hs + 0.05},
        "blimp": {"accuracy_all": hs + 0.1, "accuracy_equal_byte": hs + 0.02, "accuracy_equal_tok_and_byte": hs + 0.02},
    }


def _fmt_main_row(label: str, ram: str, m: dict) -> str:
    """
    Render one LaTeX row for `tab_main_cross_model.tex` from synthetic mode metrics.
    """
    d = m["domains"]
    hs, arc = m["hellaswag"]["clean"]["accuracy"], m["arc_challenge"]["accuracy"]
    xw, bl = m["xwinograd_zh"]["accuracy_clean_483"], m["blimp"]["accuracy_all"]
    return (
        f"{label} & {ram} & {fmt_num(d['fineweb_en']['realized_lookup_rate'], 2)} & "
        f"{fmt_num(d['fineweb_en']['bpb'], 3)} & {fmt_num(d['fw2_cmn_Hani']['bpb'], 3)} & "
        f"{fmt_num(d['python_code']['bpb'], 3)} & {fmt_pct(hs)} & {fmt_pct(arc)} & {fmt_pct(xw)} & {fmt_pct(bl)} \\\\"
    )


def _write_fixture_results(res_dir: Path) -> tuple[dict[str, dict], dict[str, dict]]:
    """
    Populate synthetic 3-model raw JSON artifacts under `res_dir`.
    """
    res_dir.mkdir()
    blt_modes = {
        "on": _make_shared_mode(1.00, 0.802, 0.639),
        "off": _make_shared_mode(0.00, 3.700, 0.303),
        "int4_all": _make_shared_mode(1.00, 0.803, 0.636),
        "int2_all": _make_shared_mode(1.00, 0.814, 0.635),
        "stride_n2_ffill_int4": _make_shared_mode(0.50, 1.691, 0.513),
        "brm_n2_multi_int4": _make_shared_mode(0.51, 1.264, 0.536),
        "brm_n2_multi_int2": _make_shared_mode(0.51, 1.275, 0.536),
        "stride_n4_ffill_int4": _make_shared_mode(0.25, 2.511, 0.335),
        "brm_n4_multi_int4": _make_shared_mode(0.26, 2.530, 0.302),
    }
    q4_modes = {
        "on": _make_shared_mode(1.00, 0.775, 0.772),
        "off": _make_shared_mode(0.00, 1.480, 0.520),
        "int4_all": _make_shared_mode(1.00, 0.776, 0.776),
        "int2_all": _make_shared_mode(1.00, 0.782, 0.765),
        "fixed_stride_n2_engram_int4": _make_shared_mode(0.50, 0.801, 0.760),
        "brm_n2_int4": _make_shared_mode(0.50, 0.795, 0.771),
        "fixed_stride_n4_engram_int4": _make_shared_mode(0.25, 0.830, 0.740),
        "brm_n4_int4": _make_shared_mode(0.25, 0.805, 0.762),
        "brm_n4_int2": _make_shared_mode(0.25, 0.810, 0.758),
    }
    hume_tokens = [
        {"token": "Custom", "brm_n4_int4_p": 1.00, "brm_n4_int4_b": True},
        {"token": " makes", "brm_n4_int4_p": 0.01, "brm_n4_int4_b": False},
        {"token": " past", "brm_n4_int4_p": 0.06, "brm_n4_int4_b": False},
        {"token": " experience", "brm_n4_int4_p": 0.29, "brm_n4_int4_b": False},
        {"token": " guide", "brm_n4_int4_p": 0.75, "brm_n4_int4_b": True},
        {"token": " future", "brm_n4_int4_p": 0.01, "brm_n4_int4_b": False},
        {"token": " belief", "brm_n4_int4_p": 0.70, "brm_n4_int4_b": True},
    ]
    bf16_env = {"bf16_supported": True, "cuda_device": "NVIDIA RTX PRO 6000 Blackwell"}
    train_ok = {
        "brm_n2_int4": {"rate_feasible": True, "feasibility_tier": "strict_per_stream"},
        "brm_n4_int4": {"rate_feasible": True, "feasibility_tier": "strict_per_stream"},
    }
    mech_ok = {
        "brm_n2_int4": {"fineweb_en": {"pregate_suppression": {"carried_to_boundary_ratio": 0.42}}},
        "brm_n4_int4": {"fineweb_en": {"pregate_suppression": {"carried_to_boundary_ratio": 0.35}}},
        "brm_n4_en_only_int4": {"fineweb_en": {"pregate_suppression": {"carried_to_boundary_ratio": 0.38}}},
    }
    payloads = {
        "qwen4_official_hnet_training.json": {"model_id": "Qwen/Qwen4-35B-A3B-FP8", "runtime_env": bf16_env, "training_summary": train_ok},
        "blt_1b_official_hnet_training.json": {"model_id": "facebook/blt-1b", "runtime_env": bf16_env, "training_summary": train_ok},
        "blt_7b_official_hnet_training.json": {"model_id": "facebook/blt-7b", "runtime_env": bf16_env, "training_summary": train_ok},
        "blt_1b_acl_suite.json": {"model_id": "facebook/blt-1b", "runtime_env": bf16_env, "passes": {"shared": {"resume_stamp": {"smoke": False}, "modes": blt_modes}}},
        "blt_7b_acl_suite.json": {"model_id": "facebook/blt-7b", "runtime_env": bf16_env, "passes": {"shared": {"resume_stamp": {"smoke": False}, "modes": blt_modes}}},
        "qwen4_acl_suite.json": {"model_id": "Qwen/Qwen4-35B-A3B-FP8", "runtime_env": bf16_env, "passes": {"shared": {"resume_stamp": {"smoke": False}, "modes": q4_modes}}},
        "qwen4_form_meaning_audit.json": {"model_id": "Qwen/Qwen4-35B-A3B-FP8", "runtime_env": bf16_env, "dataset_manifests": {"smoke": False}, "modes": {"on": {}}},
        "blt_1b_form_meaning_audit.json": {"model_id": "facebook/blt-1b", "runtime_env": bf16_env, "dataset_manifests": {"smoke": False}, "modes": {"on": {}}},
        "blt_7b_form_meaning_audit.json": {"model_id": "facebook/blt-7b", "runtime_env": bf16_env, "dataset_manifests": {"smoke": False}, "modes": {"on": {}}},
        "qwen4_router_vs_lexical.json": {"model_id": "Qwen/Qwen4-35B-A3B-FP8", "runtime_env": bf16_env, "manifests": {"smoke": False}, "candidate_traces": [{"id": "phil_hume_custom", "tokens": hume_tokens}]},
        "qwen4_hnet_mechanistic.json": {"model_id": "Qwen/Qwen4-35B-A3B-FP8", "runtime_env": bf16_env, "variants": mech_ok},
        "blt_1b_hnet_mechanistic.json": {"model_id": "facebook/blt-1b", "runtime_env": bf16_env, "variants": mech_ok},
        "blt_7b_hnet_mechanistic.json": {"model_id": "facebook/blt-7b", "runtime_env": bf16_env, "variants": mech_ok},
    }
    for fname in REQUIRED_RESULT_FILES:
        (res_dir / fname).write_text(json.dumps(payloads[fname]), encoding="utf-8")
    return blt_modes, q4_modes


def _write_fixture_paper(paper_dir: Path, blt_modes: dict[str, dict], q4_modes: dict[str, dict]) -> None:
    """
    Write matching `tab_main_cross_model.tex` and `fig_overview.tex` under `paper_dir`.
    """
    (paper_dir / "tables").mkdir(parents=True)
    (paper_dir / "figures").mkdir(parents=True)
    lines = [
        r"\textit{Meta BLT-1B}",
        _fmt_main_row(r"\refrow Dense lookup (reference)", "6.14", blt_modes["on"]),
        _fmt_main_row(r"\refrow Table off (0\%, lower bound)", "0.00", blt_modes["off"]),
        _fmt_main_row(r"Uniform 4-bit (storage)", "1.54", blt_modes["int4_all"]),
        _fmt_main_row(r"Uniform 2-bit (storage)", "0.77", blt_modes["int2_all"]),
        _fmt_main_row(r"Periodic stride 50\% + 4-bit", "1.54", blt_modes["stride_n2_ffill_int4"]),
        _fmt_main_row(r"\brm ($N{=}2$, multi.) + 4-bit", "1.54", blt_modes["brm_n2_multi_int4"]),
        _fmt_main_row(r"\brm ($N{=}2$, multi.) + 2-bit$^\dagger$", "0.77", blt_modes["brm_n2_multi_int2"]),
        _fmt_main_row(r"Periodic stride 25\% + 4-bit", "1.54", blt_modes["stride_n4_ffill_int4"]),
        _fmt_main_row(r"\brm ($N{=}4$, multi.) + 4-bit", "1.54", blt_modes["brm_n4_multi_int4"]),
        r"\textit{Meta BLT-7B}",
        _fmt_main_row(r"\refrow Dense lookup (reference)", "7.68", blt_modes["on"]),
        _fmt_main_row(r"\refrow Table off (0\%, lower bound)", "0.00", blt_modes["off"]),
        _fmt_main_row(r"Uniform 4-bit (storage)", "1.92", blt_modes["int4_all"]),
        _fmt_main_row(r"Uniform 2-bit (storage)", "0.96", blt_modes["int2_all"]),
        _fmt_main_row(r"Periodic stride 50\% + 4-bit", "1.92", blt_modes["stride_n2_ffill_int4"]),
        _fmt_main_row(r"\brm ($N{=}2$, multi.) + 4-bit", "1.92", blt_modes["brm_n2_multi_int4"]),
        _fmt_main_row(r"\brm ($N{=}4$, multi.) + 4-bit", "1.92", blt_modes["brm_n4_multi_int4"]),
        r"\textit{Qwen4-35B-A3B}",
        _fmt_main_row(r"\refrow Dense lookup (reference)", "20.48", q4_modes["on"]),
        _fmt_main_row(r"\refrow Table off (0\%, lower bound)", "0.00", q4_modes["off"]),
        _fmt_main_row(r"Uniform 4-bit (storage)", "10.24", q4_modes["int4_all"]),
        _fmt_main_row(r"Uniform 2-bit (storage)", "5.12", q4_modes["int2_all"]),
        _fmt_main_row(r"Periodic stride 50\% + 4-bit", "10.24", q4_modes["fixed_stride_n2_engram_int4"]),
        _fmt_main_row(r"\brm ($N{=}2$, Pre-Gate) + 4-bit", "10.24", q4_modes["brm_n2_int4"]),
        _fmt_main_row(r"Periodic stride 25\% (adapted) + 4-bit", "10.24", q4_modes["fixed_stride_n4_engram_int4"]),
        _fmt_main_row(r"\brm ($N{=}4$, Pre-Gate) + 4-bit", "10.24", q4_modes["brm_n4_int4"]),
        _fmt_main_row(r"\brm ($N{=}4$, Pre-Gate) + 2-bit$^\dagger$", "5.12", q4_modes["brm_n4_int2"]),
    ]
    (paper_dir / "tables" / "tab_main_cross_model.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")
    hume_fig = "\n".join([
        "    1/Custom/brmEntTeal/1/1.00/brmEntTeal/0,",
        "    2/makes/brmStoneA/0/0.01/brmEntTeal/1,",
        "    3/past/brmStoneB/0/0.06/brmEntTeal/1,",
        "    4/experience/brmStoneC/0/0.29/brmEntTeal/1,",
        "    5/guide/brmEntClay/1/0.75/brmEntClay/0,",
        "    6/future/brmStoneD/0/0.01/brmEntClay/1,",
        "    7/belief/brmEntSlate/1/0.70/brmEntSlate/0%",
    ])
    (paper_dir / "figures" / "fig_overview.tex").write_text(hume_fig + "\n", encoding="utf-8")


def test_formatting_and_ulp_checks() -> None:
    """
    Verify uniform rounding, signed delta pre-rounding, and strict 0.5-ULP tolerance checks.
    """
    assert fmt_num(-0.00001, 3) == "0.000"
    assert fmt_pct(0.6394, 1) == "63.9"
    assert fmt_signed_delta(0.7764, 0.7751, decimals=3) == "+0.001"
    assert check_ulp_match("0.802", 0.8024, is_pct=False)[0] is True
    assert check_ulp_match("0.802", 0.8030, is_pct=False)[0] is False
    assert check_ulp_match("63.9", 0.6394, is_pct=True)[0] is True


def test_strict_audit_passes_clean_and_flags_violations(tmp_path: Path) -> None:
    """
    Verify strict audit exits clean on matched fixtures and flags NaN, Holm, TODO, Hume drift, and ULP errors.
    """
    res_dir, paper_dir = tmp_path / "results", tmp_path / "paper"
    blt_modes, q4_modes = _write_fixture_results(res_dir)
    _write_fixture_paper(paper_dir, blt_modes, q4_modes)
    _, errs = run_strict_audit(res_dir, paper_dir)
    assert errs == []

    (paper_dir / "sections").mkdir()
    (paper_dir / "sections" / "bad.tex").write_text("Holm-Bonferroni adjusted \\todocell MOCK-TODO\n", encoding="utf-8")
    tex_errs = audit_paper_tex_hygiene(paper_dir)
    assert any("Holm" in e for e in tex_errs)
    assert any("todocell" in e for e in tex_errs)
    assert any("MOCK-TODO" in e for e in tex_errs)

    (res_dir / "qwen4_hnet_mechanistic.json").write_text('{"model_id": "qwen4", "score": NaN}', encoding="utf-8")
    _, json_errs = audit_results_json_tree(res_dir)
    assert any("non-finite" in e for e in json_errs)

    tab_path = paper_dir / "tables" / "tab_main_cross_model.tex"
    tab_path.write_text(tab_path.read_text(encoding="utf-8").replace("0.802", "0.822", 1), encoding="utf-8")
    fig_path = paper_dir / "figures" / "fig_overview.tex"
    fig_path.write_text(fig_path.read_text(encoding="utf-8").replace("0.75", "0.99", 1), encoding="utf-8")
    _, all_errs = run_strict_audit(res_dir, paper_dir)
    assert any("tab_main_cross_model.tex" in e for e in all_errs)
    assert any("fig_overview.tex" in e for e in all_errs)


def test_strict_audit_rejects_t4_smoke_infeasible_empty_mech_and_handles_null_blimp_eq(tmp_path: Path) -> None:
    """
    Verify strict audit rejects non-BF16/T4 runs, smoke flags, infeasible BRM training, empty mechanistic
    variants, and extracts `blimp_eq=None` safely without raising `TypeError`.
    """
    import math  # noqa: PLC0415
    from evaluation.sync_paper_artifacts import extract_paper_metrics

    res_dir = tmp_path / "results"
    _write_fixture_results(res_dir)

    # Null equal-length BLiMP field must yield NaN instead of crashing.
    suite_p = res_dir / "blt_1b_acl_suite.json"
    suite_d = json.loads(suite_p.read_text(encoding="utf-8"))
    suite_d["passes"]["shared"]["modes"]["on"]["blimp"]["accuracy_equal_tok_and_byte"] = None
    suite_p.write_text(json.dumps(suite_d), encoding="utf-8")
    loaded, errs = audit_results_json_tree(res_dir)
    assert errs == []
    extracted = extract_paper_metrics(loaded)
    assert math.isnan(extracted["shared"]["blt_1b"]["on"]["blimp_eq"])

    # Non-BF16 (T4), smoke=True, infeasible BRM training, and empty mechanistic JSON must all fail.
    fm_p = res_dir / "blt_1b_form_meaning_audit.json"
    fm_d = json.loads(fm_p.read_text(encoding="utf-8"))
    fm_d["runtime_env"]["bf16_supported"] = False
    fm_p.write_text(json.dumps(fm_d), encoding="utf-8")

    q_suite_p = res_dir / "qwen4_acl_suite.json"
    q_suite_d = json.loads(q_suite_p.read_text(encoding="utf-8"))
    q_suite_d["passes"]["shared"]["resume_stamp"]["smoke"] = True
    q_suite_p.write_text(json.dumps(q_suite_d), encoding="utf-8")

    tr_p = res_dir / "qwen4_official_hnet_training.json"
    tr_d = json.loads(tr_p.read_text(encoding="utf-8"))
    tr_d["training_summary"]["brm_n4_int4"]["rate_feasible"] = False
    tr_p.write_text(json.dumps(tr_d), encoding="utf-8")

    mech_p = res_dir / "blt_7b_hnet_mechanistic.json"
    mech_d = json.loads(mech_p.read_text(encoding="utf-8"))
    mech_d["variants"] = {}
    mech_p.write_text(json.dumps(mech_d), encoding="utf-8")

    _, bad_errs = audit_results_json_tree(res_dir)
    assert any("bf16_supported" in e for e in bad_errs)
    assert any("smoke artifact" in e for e in bad_errs)
    assert any("rate_feasible" in e for e in bad_errs)
    assert any("learned BRM variants" in e for e in bad_errs)
