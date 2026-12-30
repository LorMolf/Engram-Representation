"""
Unit tests for ACL 2027 Spotlight offline analysis, manifest, claims checker, UTF-8 byte tracer, and PGFPlots renderer.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
import torch
import yaml

from evaluation.check_paper_claims import evaluate_claims_spec
from evaluation.paired_contrasts import (
    assert_aligned_item_ids,
    bootstrap_double_difference,
    bootstrap_group_interaction,
    bootstrap_shared_energy_diff,
    guarded_retention,
    hard_zero_mechanical_reference,
)
from evaluation.paper_manifest_builder import build_paper_sync_manifest, format_paper_sync_report
from evaluation.render_paper_figures import (
    FIXTURE_WATERMARK,
    build_synthetic_fixture_manifest,
    render_all_main_panels,
)
from evaluation.sync_paper_artifacts import audit_paper_tex_hygiene
from evaluation.trace_blt_byte_routing import (
    encode_blt_bytes_exact,
    load_blt_tok_embeddings_cpu,
    select_appendix_examples,
    trace_router_on_texts,
)
from evaluation.train_hnet_blt import OfficialHNetBLTEngram, _save_blt_router_ckpt
from evaluation.utf8_byte_positions import (
    classify_utf8_bytes,
    summarize_multibyte_completion_test,
    summarize_utf8_position_hits,
)


def test_utf8_byte_positions_1_to_4_bytes_and_ceiling():
    """
    Verify exact 1-4 byte UTF-8 classification (ASCII, Arabic 2-byte, Chinese 3-byte, Emoji 4-byte) and ceiling math.
    """
    raw = "Aمرحبا中文😀".encode("utf-8")
    metas = classify_utf8_bytes(raw)
    assert len(metas) == len(raw)
    roles = [m.role for m in metas]
    assert roles[0] == "ascii_1b"
    assert "utf8_2b_lead" in roles and "utf8_2b_final" in roles
    assert "utf8_3b_lead" in roles and "utf8_3b_mid" in roles and "utf8_3b_final" in roles
    assert "utf8_4b_lead" in roles and "utf8_4b_mid1" in roles and "utf8_4b_mid2" in roles and "utf8_4b_final" in roles

    zh_raw = ("中" * 40).encode("utf-8")
    mask = np.zeros(len(zh_raw), dtype=bool)
    mask[2::3] = True
    mask[2 : 2 + 30 : 3] = False
    assert abs(float(mask.mean()) - 0.25) < 1e-9
    summary = summarize_utf8_position_hits([zh_raw], [mask])
    c3 = summary["classes"]["utf8_3b_final"]
    assert abs(c3["share_f_c"] - (1.0 / 3.0)) < 1e-9
    assert abs(c3["ceiling_min_1_r_over_fc"] - 0.75) < 1e-9
    assert abs(c3["hit_rate"] - 0.75) < 1e-9
    assert abs(c3["ceiling_saturation"] - 1.0) < 1e-9
    comp = summarize_multibyte_completion_test(summary)
    assert abs(comp["three_byte_final_ceiling"] - 0.75) < 1e-9


def test_paired_contrasts_alignment_interactions_and_guarded_retention():
    """
    Verify item-ID alignment rejection, double-difference bootstrap, group interaction, S_i bootstrap, and guarded retention.
    """
    with pytest.raises(ValueError, match="item-ID mismatch"):
        assert_aligned_item_ids(["a", "b"], ["a", "c"])

    rng = np.random.default_rng(7)
    n = 80
    base = rng.normal(0.0, 0.02, size=n)
    res_dd = bootstrap_double_difference(base + 0.25, base + 0.05, base + 0.05, base + 0.05, n_reps=1000, seed=1)
    assert res_dd["ci_low"] > 0.15 and res_dd["p_two_sided"] < 0.01

    res_gi = bootstrap_group_interaction(base + 0.30, base, base + 0.05, base, n_reps=1000, seed=2)
    assert res_gi["ci_low"] > 0.15 and res_gi["p_two_sided"] < 0.01

    sums_a = np.tile(np.array([[20.0, 0.0, 0.0, 0.0]]), (8, 1)) + rng.normal(0.0, 0.1, size=(8, 4))
    sq_a = np.full(8, 50.0)
    n_a = np.full(8, 10.0)
    sums_b = np.tile(np.array([[5.0, 0.0, 0.0, 0.0]]), (8, 1)) + rng.normal(0.0, 0.1, size=(8, 4))
    res_se = bootstrap_shared_energy_diff(
        {"sums": sums_a, "sq": sq_a, "counts": n_a},
        {"sums": sums_b, "sq": sq_a, "counts": n_a},
        n_reps=500,
        seed=3,
    )
    assert res_se["delta"] > 0.5 and res_se["ci_low"] > 0.4
    assert abs(hard_zero_mechanical_reference(0.8, 0.25) - 0.2) < 1e-12

    noisy_on = rng.normal(0.0, 0.5, size=40)
    noisy_off = np.zeros(40)
    unstable = guarded_retention(noisy_on * 0.5, noisy_on, noisy_off, anchor_name="mean_only", n_reps=500, seed=4)
    assert unstable["stable"] is False and unstable["retention"] is None
    with pytest.raises(ValueError, match="Unstable retention"):
        guarded_retention(noisy_on * 0.5, noisy_on, noisy_off, anchor_name="mean_only", n_reps=500, seed=4, strict=True)

    clean_on = np.full(40, 1.0) + rng.normal(0.0, 0.01, size=40)
    clean_mode = np.full(40, 0.8) + rng.normal(0.0, 0.01, size=40)
    clean_mean = np.full(40, 0.2) + rng.normal(0.0, 0.01, size=40)
    stable = guarded_retention(clean_mode, clean_on, clean_mean, anchor_name="mean_only", n_reps=500, seed=5)
    assert stable["stable"] is True and abs(stable["retention"] - 0.75) < 0.05


def test_cpu_only_blt_byte_tracer_and_appendix_selection(tmp_path: Path):
    """
    Verify CPU-only BLT router tracing (`k=0` and `k=8`) on synthetic tok_embeddings across EN/ZH/AR.
    """
    d_model = 32
    emb_path = tmp_path / "tok_emb.pt"
    torch.save({"local_encoder.tok_embeddings.weight": torch.randn(260, d_model)}, emb_path)
    tok_emb = load_blt_tok_embeddings_cpu(emb_path)
    assert tok_emb.weight.shape == (260, d_model)

    mod = OfficialHNetBLTEngram(d_model=d_model, bits=4, router_conv_kernel=8, carry_mode="ema")
    ckpt = tmp_path / "brm_n2_multi_int4.pt"
    _save_blt_router_ckpt(ckpt, mod, "brm_n2_multi_int4", "multilingual", 2.0, 0.5, 8, 4, rate_feasible=True, feasibility_tier="strict_per_stream")

    texts = ["مرحبا بالعالم هذا اختبار عربي قصير", "中文测试句子用于检查字节路由效果"]
    toks, valid, raws = encode_blt_bytes_exact(texts, max_bytes=64)
    assert int(toks[0, 0].item()) == 1 and bool(valid[0, 0].item()) is True
    assert len(raws[0]) == len(texts[0].encode("utf-8"))

    stats, traces = trace_router_on_texts(tok_emb, ckpt, texts, model_name="blt_1b", router_label="k8", lang="mix", max_bytes=64)
    assert stats["router_conv_kernel"] == 8 and len(traces) == 2
    assert len(traces[0]["bytes"]) == len(raws[0])
    picked = select_appendix_examples(traces, min_bytes=10, max_bytes_width=120, n_examples=1)
    assert len(picked) == 1 and picked[0]["sentence_id"] == "mix_0"


def test_claims_checker_and_fallback_trigger():
    """
    Verify declarative claims checker catches sign/CI failures and triggers Fig. 3a fallback when both Qwens fail.
    """
    spec = yaml.safe_load(Path("scripts/evaluation/claims.yaml").read_text(encoding="utf-8"))
    manifest = {
        "contrasts": {
            "qwen4.repetition_drop_fineweb_en": {"delta": 0.002, "ci95": [-0.01, 0.014], "p_two_sided": 0.65},
            "qwen38.repetition_drop_fineweb_en": {"delta": -0.001, "ci95": [-0.02, 0.01], "p_two_sided": 0.80},
            "blt_1b.fm.on_vs_mean_only.flores_csls": {"delta": 0.915, "ci95": [0.898, 0.931], "p_two_sided": 0.0001},
            "blt_1b.fm.brm_n2_ffill_vs_stride_n2.flores_csls": {"delta": 0.282, "ci95": [0.254, 0.310], "p_two_sided": 0.0001},
            "blt_7b.fm.brm_n2_ffill_vs_stride_n2.flores_csls": {"delta": 0.210, "ci95": [0.180, 0.240], "p_two_sided": 0.0001},
            "blt_7b.fm.on_vs_mean_only.flores_csls": {"delta": 0.880, "ci95": [0.850, 0.910], "p_two_sided": 0.0001},
            "qwen4.shared.brm_n4_vs_stride_n4.en_bpb": {"delta": -0.042, "ci95": [-0.055, -0.030], "p_two_sided": 0.0001},
            "qwen38.shared.brm_n4_vs_stride_n4.en_bpb": {"delta": -0.038, "ci95": [-0.050, -0.025], "p_two_sided": 0.0001},
            "qwen4.shared.brm_n4_vs_hardzero_n4.en_bpb": {"delta": -0.320, "ci95": [-0.360, -0.280], "p_two_sided": 0.0001},
            "qwen38.shared.brm_n4_vs_hardzero_n4.en_bpb": {"delta": -0.290, "ci95": [-0.330, -0.250], "p_two_sided": 0.0001},
        },
    }
    report = evaluate_claims_spec(spec, manifest)
    assert report["n_fail_hard"] == 0 and report["n_missing"] == 0
    assert report["fallbacks"]["fig3a_repetition"]["triggered"] is True
    assert report["fallbacks"]["fig3a_repetition"]["active_display"] == "two_model_token_class_enrichment"
    assert report["contrasts_p_lt_005"] == 8


def test_render_all_12_panels_and_watermark_guard(tmp_path: Path):
    """
    Verify all 12 main-panel PGFPlots blocks render cleanly from watermarked fixture and that paper hygiene rejects watermarks.
    """
    fixture = build_synthetic_fixture_manifest()
    files = render_all_main_panels(fixture, tmp_path / "dat")
    assert len(files) == 12
    assert all(FIXTURE_WATERMARK in f.read_text(encoding="utf-8") for f in files)

    paper_dir = tmp_path / "paper"
    paper_dir.mkdir()
    (paper_dir / "bad.tex").write_text(f"\\begin{{figure}} {FIXTURE_WATERMARK} \\end{{figure}}\n", encoding="utf-8")
    errs = audit_paper_tex_hygiene(paper_dir)
    assert any(FIXTURE_WATERMARK in e for e in errs)

    manifest = build_paper_sync_manifest({})
    md = format_paper_sync_report(manifest)
    assert "ACL 2027 Paper Sync Report" in md
