"""
Unit tests for the ACL form-vs-meaning audit, batch-roll resampling, count-matched uniform masks,
explicit reviewer-suite checkpoint loading, discontinuous span masks, and cluster-bootstrap stats.
"""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest
from sklearn.metrics import roc_auc_score
import torch
import torch.nn as nn

from data.form_meaning_datasets import (
    _assign_wic_clusters,
    _pair_magpie_split,
    _parse_magpie_record,
    char_spans_to_bpe_mask,
    char_spans_to_utf8_byte_mask,
    content_mask_blt,
    content_mask_qwen4,
    final_true_index_mask,
)
from evaluation.analyze_form_meaning_stats import _contrast_pair_rosters
from evaluation.audit_form_meaning import _configure_qwen4_fm_mode
from evaluation.audit_qwen4_reviewer_suite import _build_mode_specs, _prepare_controller_for_spec
from evaluation.eval_acl_qwen4_suite import _QWEN4_CKPT_MODES
from evaluation.form_meaning_collectors import make_sorted_batches
from evaluation.form_meaning_metrics import (
    build_shared_basis_flores_2d,
    fast_binary_auroc,
    holm_bonferroni,
    paired_cluster_test_auroc,
    paired_cluster_test_balanced_acc,
    paired_cluster_test_mean,
    score_flores_alignment,
)
from evaluation.qwen4_router_ops import (
    ModeSpec,
    Qwen4ExtendedEngramController,
    build_batch_roll_donors,
    build_uniform_matched_mask,
    save_brm_checkpoint,
    snapshot_engram_projections,
)
from memory.official_hnet import RoutingModule


class _ToyRMSNorm(nn.Module):
    """
    Minimal RMSNorm matching Qwen4 Layer-2 PLE norms.
    """

    def __init__(self, dim: int) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x * torch.rsqrt(x.pow(2).mean(dim=-1, keepdim=True) + 1e-6) * self.weight


class _ToyNGramEmbedding(nn.Module):
    """
    Minimal multi-head n-gram lookup table matching Qwen4 `Qwen4MoeTextNGramEmbedding` interface.
    """

    def __init__(self, heads_per_ngram: int = 8, ngram_size: int = 3, head_dim: int = 4) -> None:
        super().__init__()
        self.ngram_size = ngram_size
        self.heads_per_ngram = heads_per_ngram
        self.context_len = ngram_size - 1
        self.eos_token_id = 0
        total_heads = (ngram_size - 1) * heads_per_ngram
        self.register_buffer("layer_multipliers", torch.tensor([131, 257, 521], dtype=torch.long))
        self.register_buffer("ngram_heads_vocab_sizes", torch.full((total_heads,), 29, dtype=torch.long))
        self.register_buffer("ngram_heads_offsets", torch.arange(total_heads, dtype=torch.long) * 29)
        self.ngram_embedding = nn.Embedding(total_heads * 29, head_dim)

    def _shift_right_ignore_eos(self, hist: torch.Tensor, shift: int) -> torch.Tensor:
        if shift == 0:
            return hist
        pad = torch.full((hist.shape[0], shift), self.eos_token_id, dtype=hist.dtype, device=hist.device)
        return torch.cat([pad, hist[:, :-shift]], dim=-1)

    def forward(self, input_ids: torch.Tensor, cache=None, **kwargs) -> torch.Tensor:
        del cache, kwargs
        from evaluation.qwen4_router_ops import compute_qwen4_ngram_hash_ids  # noqa: PLC0415

        return self.ngram_embedding(compute_qwen4_ngram_hash_ids(self, input_ids)).flatten(-2)


class _ToyQwen4PLE(nn.Module):
    """
    Minimal Qwen4 Layer-2 PLE module for testing sparse, dense, uniform_matched, and resample paths.
    """

    def __init__(self, hidden_size: int = 16, hc_count: int = 4) -> None:
        super().__init__()
        self.hidden_size = hidden_size
        self.hc_count = hc_count
        total = hc_count * hidden_size
        self.ple_embedding = _ToyNGramEmbedding(heads_per_ngram=8, ngram_size=3, head_dim=4)
        ple_dim = 16 * 4
        self.key_proj = nn.Linear(ple_dim, total, bias=False)
        self.value_proj = nn.Linear(ple_dim, hidden_size, bias=False)
        self.norm_key = _ToyRMSNorm(total)
        self.norm_query = _ToyRMSNorm(total)
        self.norm_conv = _ToyRMSNorm(total)
        self.conv1d = nn.Conv1d(total, total, kernel_size=4, padding=3, groups=total)

    def _short_conv(self, x: torch.Tensor, cache=None, **kwargs) -> torch.Tensor:
        del cache, kwargs
        return self.conv1d(x.transpose(1, 2))[:, :, : x.shape[1]].transpose(1, 2)

    def forward(self, hidden_states: torch.Tensor, input_ids: torch.Tensor, cache=None, conv_mask=None, **kwargs) -> torch.Tensor:
        del hidden_states, input_ids, cache, conv_mask, kwargs
        raise RuntimeError("controller should intercept forward")


def _make_toy_controller() -> Qwen4ExtendedEngramController:
    """
    Instantiate a `Qwen4ExtendedEngramController` around a synthetic 2-layer Qwen4 stub.
    """
    ple = _ToyQwen4PLE()
    layer0 = SimpleNamespace()
    layer1 = SimpleNamespace(ple=ple)
    model = SimpleNamespace(
        config=SimpleNamespace(text_config=SimpleNamespace(ple_layer_ids=[2])),
        model=SimpleNamespace(language_model=SimpleNamespace(layers=[layer0, layer1])),
    )
    return Qwen4ExtendedEngramController(model)


def test_batch_roll_donors_and_sorted_batches() -> None:
    """
    Verify batch-roll excludes same-cluster donors and sorted batching avoids singleton batches.
    """
    clusters = ["a", "a", "b", "c", "b", "d"]
    d1 = build_batch_roll_donors(clusters, offset=1)
    d2 = build_batch_roll_donors(clusters, offset=2)
    for i, c in enumerate(clusters):
        assert d1[i] != i and clusters[d1[i]] != c
        assert d2[i] != i and clusters[d2[i]] != c
    assert d1 != d2

    batches = make_sorted_batches(["a", "bb", "ccc", "dddd", "eeeee"], batch_size=4)
    assert all(len(b) >= 2 for b in batches)
    assert sorted(i for b in batches for i in b) == [0, 1, 2, 3, 4]


def test_uniform_matched_mask_and_controller_parity() -> None:
    """
    Verify exact lookup counts in `uniform_matched`, resample diagnostics, and dense==sparse parity.
    """
    torch.manual_seed(0)
    ctrl = _make_toy_controller()
    ctrl.official_router = RoutingModule(d_model=16).eval()
    h = torch.randn(4, 12, 64)
    ids = torch.randint(1, 50, (4, 12))
    valid = torch.ones((4, 12), dtype=torch.bool)
    valid[0, 9:] = False
    valid[3, 7:] = False

    # Uniform-matched exact counts.
    targets = [3, 4, 2, 5]
    umask = build_uniform_matched_mask(valid, targets)
    for i, k in enumerate(targets):
        assert int(umask[i].sum().item()) == k
        assert not (umask[i] & ~valid[i]).any()

    # Dense vs sparse parity across Pre-Gate EMA, Post-Gate EMA, Hard-Zero, FFill, and Uniform-Matched.
    specs = [
        ModeSpec("pre_ema", "hnet_official", "ema", 4, 0.5, 0.25, "pre"),
        ModeSpec("post_ema", "hnet_official", "ema", 4, 0.5, 0.25, "post"),
        ModeSpec("hardzero", "hnet_official", "zero", 4, 0.5, 0.25, "pre"),
        ModeSpec("ffill", "hnet_official", "ffill", 4, 0.5, 0.25, "pre"),
        ModeSpec("umatched", "uniform_matched", "ema", 4, 0.0, 0.25, "pre"),
    ]
    for sp in specs:
        ctrl.spec = sp
        ctrl.forced_lookup_mask = umask if sp.router == "uniform_matched" else None
        ctrl.force_dense = True
        out_d = ctrl.ple(h, ids, None, conv_mask=valid)
        mask_d, alpha_d = ctrl.last_lookup_mask.clone(), ctrl.last_effective_alpha.clone()
        ctrl.force_dense = False
        out_s = ctrl.ple(h, ids, None, conv_mask=valid)
        assert torch.equal(mask_d, ctrl.last_lookup_mask)
        assert torch.allclose(out_d, out_s, atol=1e-5, rtol=1e-4)
        assert torch.allclose(alpha_d, ctrl.last_effective_alpha, atol=1e-5, rtol=1e-4)

    # Batch-roll resampling alters valid hash IDs and records diagnostics.
    ctrl.spec = ModeSpec("on_resample_1", "resample", "zero", 8, resample_offset=1)
    ctrl.resample_donors = build_batch_roll_donors(["c0", "c1", "c2", "c3"], offset=1)
    out_r = ctrl.ple(h, ids, None, conv_mask=valid)
    assert out_r.shape == h.shape
    assert ctrl.last_resample_changed_frac is not None and ctrl.last_resample_changed_frac > 0.90
    assert ctrl.last_gathered_row_rms is not None and ctrl.last_gathered_row_rms > 0.0


def test_reviewer_suite_explicit_checkpoint_loading() -> None:
    """
    Verify Post-Gate loads `postgate` router+PLE, adapted stride loads `stride_n4` PLE, and frozen stays base.
    """
    ctrl = _make_toy_controller()
    base_snap = snapshot_engram_projections(ctrl.ple)

    r_n4 = RoutingModule(d_model=16).eval()
    r_pg = RoutingModule(d_model=16).eval()
    p_n4 = {k: v + 1.0 for k, v in base_snap.items()}
    p_pg = {k: v + 2.0 for k, v in base_snap.items()}
    p_st = {k: v + 3.0 for k, v in base_snap.items()}
    ckpts = {
        "n4": {"router": r_n4, "ple_proj": p_n4, "meta": {"dechunk_pos": "pre"}},
        "postgate": {"router": r_pg, "ple_proj": p_pg, "meta": {"dechunk_pos": "post"}},
        "stride_n4": {"router": None, "ple_proj": p_st, "meta": {"fixed_stride": 4}},
    }
    specs = {s.name: s for s in _build_mode_specs(0.5, 0.5, False, True, has_postgate=True, has_stride_n4=True)}

    _prepare_controller_for_spec(ctrl, specs["brm_n4_postgate_int4_trained"], ckpts, base_snap)
    assert ctrl.official_router is r_pg
    assert torch.allclose(ctrl.ple.value_proj.weight.detach().cpu(), p_pg["value_proj.weight"])

    _prepare_controller_for_spec(ctrl, specs["fixed_stride_n4_engram_int4"], ckpts, base_snap)
    assert ctrl.official_router is None
    assert torch.allclose(ctrl.ple.value_proj.weight.detach().cpu(), p_st["value_proj.weight"])

    _prepare_controller_for_spec(ctrl, specs["brm_n4_hardzero_adapted_int4"], ckpts, base_snap)
    assert ctrl.official_router is r_n4
    assert torch.allclose(ctrl.ple.value_proj.weight.detach().cpu(), p_n4["value_proj.weight"])

    _prepare_controller_for_spec(ctrl, specs["brm_n4_hardzero_int4"], ckpts, base_snap)
    assert torch.allclose(ctrl.ple.value_proj.weight.detach().cpu(), base_snap["value_proj.weight"])


def test_magpie_discontinuous_spans_no_pos0_drop_and_strict_bounds() -> None:
    """
    Verify MAGPIE exact discontinuous offsets, Qwen4 pos-0 retention, BLT BOS drop, and truncation errors.
    """
    rec_fig = _parse_magpie_record(
        {
            "id": 1, "split": "test", "label": "i", "confidence": 1.0, "idiom": "keep eye on",
            "context": ["", "", "She kept her eye on the door."],
            "offsets": [[4, 8], [13, 16], [17, 19]],
        },
        max_bytes=511,
        min_conf=0.75,
    )
    rec_lit = _parse_magpie_record(
        {
            "id": 2, "split": "test", "label": "l", "confidence": 1.0, "idiom": "keep eye on",
            "context": ["", "", "He kept her eye on the chart."],
            "offsets": [[3, 7], [12, 15], [16, 18]],
        },
        max_bytes=511,
        min_conf=0.75,
    )
    assert rec_fig is not None and rec_lit is not None
    assert rec_fig["surface_envelope"] == "kept her eye on"
    assert len(_pair_magpie_split([rec_fig, rec_lit], max_per_surface=None)) == 2

    # Discontinuous BPE mask skips "her" at token 2.
    offsets = [(0, 3), (4, 8), (9, 12), (13, 16), (17, 19), (20, 23)]
    valid = np.ones(len(offsets), dtype=bool)
    bpe_m = char_spans_to_bpe_mask(offsets, rec_fig["spans"], valid)
    assert bpe_m.tolist() == [False, True, False, True, True, False]
    assert final_true_index_mask(bpe_m).tolist() == [False, False, False, False, True, False]

    # Truncated sequence raises AssertionError instead of silent fallback.
    with pytest.raises(AssertionError):
        char_spans_to_bpe_mask(offsets[:3], rec_fig["spans"], valid[:3])
    with pytest.raises(AssertionError):
        char_spans_to_utf8_byte_mask(rec_fig["text"], rec_fig["spans"], 10, np.ones(10, dtype=bool), has_bos=True)

    # Qwen4 keeps position 0; BLT drops BOS at position 0.
    assert content_mask_qwen4(np.array([True, True, False]))[0]
    assert not content_mask_blt(np.array([True, True, False]))[0]

    # WiC connected-component clustering unites shared lemma and shared sentence.
    rows = [
        {"word": "bank", "sentence1": "River bank.", "sentence2": "Money bank."},
        {"word": "bank", "sentence1": "Steep bank.", "sentence2": "Shared sent."},
        {"word": "run", "sentence1": "Shared sent.", "sentence2": "Run fast."},
        {"word": "cold", "sentence1": "Cold ice.", "sentence2": "Catch cold."},
    ]
    _assign_wic_clusters(rows)
    assert rows[0]["cluster_id"] == rows[1]["cluster_id"] == rows[2]["cluster_id"]
    assert rows[3]["cluster_id"] != rows[0]["cluster_id"]


def test_metrics_cluster_tests_holm_and_shared_flores_2d() -> None:
    """
    Verify tie-aware AUROC, cluster bootstrap/randomization, Holm correction, and 100%-paired FLORES 2D.
    """
    y = np.array([0, 0, 1, 1, 0, 1, 0, 1])
    scores_a = np.array([0.1, 0.2, 0.8, 0.8, 0.3, 0.9, 0.2, 0.7])
    scores_b = np.array([0.4, 0.5, 0.5, 0.4, 0.6, 0.5, 0.4, 0.6])
    assert abs(fast_binary_auroc(y, scores_a) - roc_auc_score(y, scores_a)) < 1e-12

    clusters = ["c0", "c0", "c1", "c1", "c2", "c2", "c3", "c3"]
    ta = paired_cluster_test_auroc(scores_a, scores_b, y, clusters, n_reps=300, seed=42)
    assert ta["diff"] > 0.2 and ta["ci95"][0] <= ta["diff"] <= ta["ci95"][1]
    tm = paired_cluster_test_mean(scores_a, scores_b, clusters, n_reps=300, seed=42)
    assert tm["ci95"][0] <= tm["diff"] <= tm["ci95"][1]
    tb = paired_cluster_test_balanced_acc((scores_a >= 0.5).astype(int), (scores_b >= 0.5).astype(int), y, clusters, n_reps=300, seed=42)
    assert tb["diff"] > 0.0

    adj = holm_bonferroni({"a": 0.005, "b": 0.02, "c": 0.04})
    assert abs(adj["a"] - 0.015) < 1e-12 and abs(adj["b"] - 0.04) < 1e-12 and abs(adj["c"] - 0.04) < 1e-12

    rng = np.random.default_rng(0)
    en = rng.normal(size=(24, 16))
    zh = en + 0.05 * rng.normal(size=(24, 16))
    fl = score_flores_alignment(en, zh, np.ones(24, dtype=bool), np.ones(24, dtype=bool), k=5)
    assert fl["raw"]["bidir_r1"] > 0.9
    assert abs(fl["language_silhouette"] - float(fl["per_pair_lang_sil"].mean())) < 1e-12

    proj = build_shared_basis_flores_2d({"on": en, "off": en * 0.5}, {"on": zh, "off": zh * 0.5}, list(range(24)), ref_mode="on", n_pairs=10)
    assert len(proj["pair_ids"]) == 10
    assert len(proj["modes"]["on"]["en"]) == 10 and len(proj["modes"]["on"]["zh"]) == 10
    assert len(proj["modes"]["off"]["en"]) == 10 and len(proj["modes"]["off"]["zh"]) == 10


def test_wic_rank_auroc_affine_invariance_and_dechunk_roster_consistency(tmp_path) -> None:
    """
    Verify rank-transformed `paired_cluster_test_auroc` invariance under affine rescaling (`0.2*sb + 3.0`)
    and 1-to-1 EMA/FFill mode-spec consistency between `audit_form_meaning` and `eval_acl_qwen4_suite`.
    """
    rng = np.random.default_rng(19)
    n_rows = 40
    y = (np.arange(n_rows) % 2).astype(int)
    clusters = [f"c_{i // 4}" for i in range(n_rows)]
    sa = rng.normal(loc=0.5 * y, scale=0.4)
    sb = rng.normal(loc=0.2 * y, scale=0.4)

    res_raw = paired_cluster_test_auroc(sa, sb, y, clusters, n_reps=400, seed=42)
    res_aff = paired_cluster_test_auroc(sa, 0.2 * sb + 3.0, y, clusters, n_reps=400, seed=42)
    assert abs(res_raw["diff"] - res_aff["diff"]) < 1e-12
    assert abs(res_raw["p_value"] - res_aff["p_value"]) < 1e-12
    assert abs(res_raw["ci95"][0] - res_aff["ci95"][0]) < 1e-12
    assert abs(res_raw["ci95"][1] - res_aff["ci95"][1]) < 1e-12

    ctrl = _make_toy_controller()
    snap = snapshot_engram_projections(ctrl.ple)
    save_brm_checkpoint(tmp_path / "fixed_stride_n4_engram_int4.pt", None, ctrl.ple, {"dechunk_pos": "pre"})
    for mode_name in (
        "fixed_stride_n4_engram_int4",
        "fixed_stride_n4_engram_ffill_int4",
        "uniform_matched_n4",
        "uniform_matched_n4_ffill",
    ):
        _configure_qwen4_fm_mode(mode_name, ctrl, snap, tmp_path, torch.device("cpu"))
        acl_router, acl_dechunk = _QWEN4_CKPT_MODES[mode_name][1], _QWEN4_CKPT_MODES[mode_name][2]
        assert ctrl.spec.router == acl_router and ctrl.spec.dechunk == acl_dechunk

    _, sec_list = _contrast_pair_rosters("qwen4")
    sec_pairs = {(a, b) for _, a, b in sec_list}
    assert ("brm_n4_ffill_int4", "fixed_stride_n4_engram_ffill_int4") in sec_pairs
    assert ("brm_n4_ffill_int4", "uniform_matched_n4_ffill") in sec_pairs


def test_multi_ref_paired_cluster_tests_average_metrics_not_item_scores() -> None:
    """
    Verify multi-draw resample cluster tests equal `M_a - 0.5*(M_1 + M_2)` rather than item-level ensembling.
    """
    from evaluation.form_meaning_metrics import (
        paired_cluster_test_multi_ref_auroc,
        paired_cluster_test_multi_ref_balanced_acc,
    )

    y = np.array([1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0])
    clusters = [f"c{i // 2}" for i in range(len(y))]
    pa = y.copy()
    pb1 = np.array([1, 0, 1, 0, 0, 1, 0, 1, 1, 0, 1, 0])
    pb2 = np.array([0, 1, 0, 1, 1, 0, 1, 0, 1, 0, 1, 0])
    ba_res = paired_cluster_test_multi_ref_balanced_acc(pa, [pb1, pb2], y, clusters, n_reps=400, seed=7)
    exp_b1 = 0.5 * ((pb1[y == 1] == 1).mean() + (pb1[y == 0] == 0).mean())
    exp_b2 = 0.5 * ((pb2[y == 1] == 1).mean() + (pb2[y == 0] == 0).mean())
    assert abs(ba_res["diff"] - (1.0 - 0.5 * (exp_b1 + exp_b2))) < 1e-12
    assert ba_res["n_ref_draws"] == 2 and ba_res["se"] >= 0.0

    sa = np.where(y == 1, 0.9, 0.1)
    sb1 = np.array([0.8, 0.2, 0.7, 0.3, 0.2, 0.8, 0.3, 0.7, 0.9, 0.1, 0.8, 0.2])
    sb2 = np.array([0.2, 0.8, 0.3, 0.7, 0.8, 0.2, 0.7, 0.3, 0.9, 0.1, 0.8, 0.2])
    auc_res = paired_cluster_test_multi_ref_auroc(sa, [sb1, sb2], y, clusters, n_reps=400, seed=7)
    exp_auc = 1.0 - 0.5 * (fast_binary_auroc(y, sb1) + fast_binary_auroc(y, sb2))
    assert abs(auc_res["diff"] - exp_auc) < 1e-12 and auc_res["se"] >= 0.0
