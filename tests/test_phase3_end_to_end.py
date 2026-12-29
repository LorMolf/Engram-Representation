"""
End-to-end integration tests exercising every Phase-3 evaluation, calibration, mode-roster,
order-ablation, depth-geometry, unseen-script iso-rate, and per-stream WSD training path.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
import torch.nn as nn

from evaluation import eval_acl_blt_suite as blt_suite
from evaluation import eval_acl_qwen4_suite as q4_suite
from evaluation.acl_qwen4_scorers import calibrate_gaterq_threshold, eval_qwen4_depth_geometry_and_stability
from evaluation.audit_form_meaning import BLT_DEFAULT_MODES, QWEN4_DEFAULT_MODES, _configure_blt_fm_mode, _configure_qwen4_fm_mode
from evaluation.qwen4_router_ops import (
    Qwen4ExtendedEngramController,
    save_brm_checkpoint,
    snapshot_engram_projections,
)
from evaluation.train_hnet_blt import OfficialHNetBLTEngram, train_official_hnet_blt_lm
from evaluation.train_hnet_engram import OfficialHNetQwenEngram, train_official_hnet_layer_recon
from memory.official_hnet import RoutingModule
from test_blt7b_axis_repr import _make_blt_bundle
from test_qwen4_kv_step_parity import _MockQwen4Model


class _SimpleHFTokenizer:
    """
    Callable HuggingFace-style word tokenizer supporting `padding=True, truncation=True, return_tensors='pt'`.
    """

    pad_token_id = 0
    eos_token_id = 1
    padding_side = "right"

    def __init__(self, vocab_size: int = 128) -> None:
        self.vocab_size = int(vocab_size)
        self._id_to_tok: dict[int, str] = {0: "<pad>", 1: "<eos>"}

    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
        del add_special_tokens
        ids: list[int] = []
        for word in text.split():
            tid = 2 + (sum(word.encode("utf-8")) % (self.vocab_size - 2))
            self._id_to_tok[tid] = f" {word}"
            ids.append(tid)
        return ids or [2]

    def decode(self, ids: list[int], skip_special_tokens: bool = True) -> str:
        return "".join(self._id_to_tok.get(int(i), f" t{i}") for i in ids if not (skip_special_tokens and int(i) in (0, 1)))

    def convert_ids_to_tokens(self, ids: int | list[int]) -> str | list[str]:
        if isinstance(ids, int):
            return self._id_to_tok.get(int(ids), f" t{ids}")
        return [self._id_to_tok.get(int(i), f" t{i}") for i in ids]

    def __call__(
        self,
        texts: list[str],
        return_tensors: str = "pt",
        padding: bool = True,
        truncation: bool = True,
        max_length: int = 256,
        add_special_tokens: bool = False,
    ) -> dict[str, torch.Tensor]:
        del return_tensors, padding
        seqs = [self.encode(t, add_special_tokens=add_special_tokens)[: (max_length if truncation else None)] for t in texts]
        max_l = max(len(s) for s in seqs)
        ids = torch.zeros((len(seqs), max_l), dtype=torch.long)
        attn = torch.zeros((len(seqs), max_l), dtype=torch.long)
        for i, seq in enumerate(seqs):
            ids[i, : len(seq)] = torch.tensor(seq, dtype=torch.long)
            attn[i, : len(seq)] = 1
        return {"input_ids": ids, "attention_mask": attn}


def _make_qwen4_with_mixer(vocab_size: int = 128, hidden_size: int = 64, hc_count: int = 4) -> _MockQwen4Model:
    """
    Create a `_MockQwen4Model` exposing `hyper_connection_mixer` matching real Qwen4 layer hooks.
    """
    model = _MockQwen4Model(vocab_size=vocab_size, hidden_size=hidden_size, hc_count=hc_count).eval()
    lm = model.model.language_model
    lm.hyper_connection_mixer = nn.Identity()
    orig_fwd = lm.forward

    def _fwd_with_mixer(*args, **kwargs):
        out = orig_fwd(*args, **kwargs)
        out.last_hidden_state = lm.hyper_connection_mixer(out.last_hidden_state)
        return out

    lm.forward = _fwd_with_mixer
    return model


def _save_all_qwen4_ckpts(ckpt_dir: Path, ple: nn.Module) -> None:
    """
    Write all 7 canonical Qwen4 BRM / adapted-stride `.pt` checkpoints into `ckpt_dir`.
    """
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    d_hid = int(ple.hidden_size)
    specs = (
        ("brm_n2_int4.pt", True, True, {"dechunk_pos": "pre", "compression_ratio": 2.0}),
        ("brm_n4_int4.pt", True, True, {"dechunk_pos": "pre", "compression_ratio": 4.0}),
        ("brm_n4_postgate_int4.pt", True, True, {"dechunk_pos": "post", "compression_ratio": 4.0}),
        ("brm_n4_en_only_int4.pt", True, True, {"dechunk_pos": "pre", "compression_ratio": 4.0}),
        ("brm_n4_router_only_int4.pt", True, False, {"dechunk_pos": "pre", "compression_ratio": 4.0}),
        ("fixed_stride_n2_engram_int4.pt", False, True, {"dechunk_pos": "pre", "fixed_stride": 2}),
        ("fixed_stride_n4_engram_int4.pt", False, True, {"dechunk_pos": "pre", "fixed_stride": 4}),
    )
    for fname, has_rm, has_ple, meta in specs:
        rm = RoutingModule(d_model=d_hid).eval() if has_rm else None
        save_brm_checkpoint(ckpt_dir / fname, routing_module=rm, ple=ple if has_ple else None, metadata=meta)


def test_qwen4_depth_geometry_stability_and_gaterq_calibration() -> None:
    """
    Verify all-layer depth geometry, Layer-20 drift vs. `on`, 5-corruption stability, and GateRQ calibration.
    """
    torch.manual_seed(7)
    model = _make_qwen4_with_mixer()
    tok = _SimpleHFTokenizer(vocab_size=128)
    ctrl = Qwen4ExtendedEngramController(model)
    perts = ("antspeak", "drop", "randomcase", "repeat", "uppercase")
    noisy_rows = [
        {
            "ctx_clean": f"The scholar examined manuscript number {i} carefully inside the archive.",
            "perturbations": {p: f"{p} scholar examined manuscript {i} carefully archive." for p in perts},
        }
        for i in range(10)
    ]

    ctrl.spec = q4_suite._QWEN4_SIMPLE_MODES["on"]
    res_on, clean_ref = eval_qwen4_depth_geometry_and_stability(model, tok, ctrl, noisy_rows, perts, batch_size=4)
    assert res_on["n_layers"] == 6
    assert res_on["l20_drift_vs_on"] == 0.0
    assert math.isfinite(res_on["l20_anisotropy"]) and math.isfinite(res_on["l20_5corr_cos_mean"])

    ctrl.spec = q4_suite._QWEN4_SIMPLE_MODES["off"]
    res_off, _ = eval_qwen4_depth_geometry_and_stability(
        model, tok, ctrl, noisy_rows, perts, clean_ref_layers=clean_ref, batch_size=4,
    )
    assert res_off["l20_drift_vs_on"] > 0.0
    assert len(res_off["layer_drift_vs_on"]) == 6

    cal = calibrate_gaterq_threshold(
        model, tok, ctrl, [r["ctx_clean"] for r in noisy_rows], target_refine_frac=0.25, batch_size=4,
    )
    assert math.isfinite(cal["threshold"]) and 0.15 <= cal["realized_cal_refine_frac"] <= 0.45


def test_qwen4_unseen_script_iso_rate_controls_and_all_mode_rosters(tmp_path: Path) -> None:
    """
    Verify 100% of Qwen4 ACL & form-meaning modes configure cleanly and all 4 unseen-script iso-rate controls run.
    """
    torch.manual_seed(13)
    model = _make_qwen4_with_mixer()
    tok = _SimpleHFTokenizer(vocab_size=128)
    ctrl = Qwen4ExtendedEngramController(model)
    ple_snap = snapshot_engram_projections(ctrl.ple)
    ckpt_dir = tmp_path / "ckpts"
    _save_all_qwen4_ckpts(ckpt_dir, ctrl.ple)

    all_acl_modes = sorted(
        set(q4_suite.QWEN4_SHARED_MODES)
        | set(q4_suite.QWEN4_AXIS_MODES)
        | set(q4_suite.QWEN4_REPR_MODES)
        | set(q4_suite.QWEN4_DEPTH_GEOM_MODES),
    )
    for mode in all_acl_modes:
        q4_suite._configure_qwen4_mode(mode, ctrl, ple_snap, ckpt_dir, torch.device("cpu"))
        assert ctrl.spec.name == mode
    for mode in QWEN4_DEFAULT_MODES:
        _configure_qwen4_fm_mode(mode, ctrl, ple_snap, ckpt_dir, torch.device("cpu"))
        assert ctrl.spec.name == mode

    domains = {
        k: [f"Sample {k} document {i} with distinct words and syntax." for i in range(6)]
        for k in ("fineweb_en", "fw2_cmn_Hani", "fw2_tur_Latn", "fw2_arb_Arab", "fw2_hin_Deva", "python_code", "math_gsm8k")
    }
    per_item_dir = tmp_path / "per_item"
    per_item_dir.mkdir()
    brm_per_item = {f"nats_{k}": [10.0 + i for i in range(6)] for k in q4_suite.UNSEEN_ISO_STREAMS}
    (per_item_dir / "brm_n4_int4.json").write_text(json.dumps({"per_item": brm_per_item}), encoding="utf-8")
    state = {
        "modes": {
            "brm_n4_int4": {
                "domains": {k: {"bpb": 1.1, "realized_lookup_rate": 0.45} for k in q4_suite.UNSEEN_ISO_STREAMS},
            },
        },
    }
    args = SimpleNamespace(ckpt_dir=str(ckpt_dir), batch_size=3, smoke=True, n_reps=200)
    iso = q4_suite._eval_unseen_script_iso_rate_controls(
        args, model, tok, ctrl, ple_snap, torch.device("cpu"), domains, state, per_item_dir,
    )
    assert set(iso.keys()) == {"fw2_tur_Latn", "fw2_arb_Arab", "fw2_hin_Deva", "math_gsm8k"}
    for entry in iso.values():
        assert math.isfinite(entry["causal_stride_iso"]["bpb"])
        assert entry["brm_minus_iso_stride"] is not None


def test_blt_orders_pass_cpu_gather_and_all_blt_modes(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """
    Verify 100% of BLT ACL/form-meaning modes build cleanly and Pass-D `orders` runs end-to-end on real 7-stream keys.
    """
    model, tok, patcher, blt_mod = _make_blt_bundle()
    ckpt_dir = tmp_path / "blt_ckpts"
    ckpt_dir.mkdir()
    d_model = int(model.local_encoder.tok_embeddings.embedding_dim)
    for fname in ("brm_n2_multi_int4.pt", "brm_n2_multi_n6_int4.pt", "brm_n4_multi_int4.pt", "brm_n4_en_only_int4.pt"):
        rm = RoutingModule(d_model=d_model).eval()
        torch.save({"routing_module": rm.state_dict(), "metadata": {"name": fname}}, ckpt_dir / fname)

    all_blt_modes = sorted(
        set(blt_suite.BLT_ACL_MODES)
        | set(blt_suite.BLT_7B_SHARED_MODES)
        | set(blt_suite.BLT_AXIS_MODES)
        | set(blt_suite.BLT_REPR_MODES),
    )
    for mode in all_blt_modes:
        blt_suite._build_blt_hook(mode, model, ckpt_dir, blt_mod, torch.device("cpu"))
    orig_fn = blt_mod.compute_hash_embeddings
    try:
        for mode in BLT_DEFAULT_MODES:
            _configure_blt_fm_mode(
                mode, blt_mod, orig_fn, d_model, list(model.encoder_hash_byte_group_size), ckpt_dir, torch.device("cpu"),
            )
    finally:
        blt_mod.compute_hash_embeddings = orig_fn

    fake_domains = {
        k: [f"Byte stream {k} doc {i} with UTF-8 text." for i in range(4)]
        for k in ("fineweb_en", "fw2_cmn_Hani", "fw2_tur_Latn", "fw2_arb_Arab", "fw2_hin_Deva", "python_code", "math_gsm8k")
    }
    monkeypatch.setattr(blt_suite, "load_seven_stream_bpb_eval", lambda *_a, **_kw: (fake_domains, {"n": 4}))
    args = SimpleNamespace(
        model_id="facebook/blt-1b", out_dir=str(tmp_path / "out"), data_dir=str(tmp_path),
        isolated_patching="yes", smoke=True, bpb_docs=4, seed=42, resume=False, batch_size=2,
    )
    res = blt_suite._run_blt_orders_pass(
        args, model, tok, patcher, blt_mod, torch.device("cpu"), {"transformers_git_sha": "test"},
    )
    assert "none" in res["cumulative_orders"] and "n_le_6" in res["cumulative_orders"] and "loo_without_n_3" in res["cumulative_orders"]
    assert all(math.isfinite(v) for v in res["cumulative_orders"]["n_le_6"].values())
    assert len(res["cpu_sparse_gather_profile"]) == 4


def test_per_stream_wsd_training_end_to_end_qwen4_and_blt() -> None:
    """
    Verify per-stream WSD training (`PerStreamDualRateController` + `select_rate_feasible_checkpoint`) on Qwen4 and BLT.
    """
    torch.manual_seed(19)
    q_model = _make_qwen4_with_mixer(vocab_size=64, hidden_size=32, hc_count=4)
    ple = q_model.model.language_model.layers[1].ple
    q_mod = OfficialHNetQwenEngram(hidden_size=32, hc_count=4, bits=4, ple_embed_dim=int(ple.value_proj.in_features))
    batches = [
        {
            "h_in": torch.randn(3, 12, 128),
            "teacher": torch.randn(3, 12, 128),
            "embs": torch.randn(3, 12, int(ple.value_proj.in_features)),
            "mask": torch.ones(3, 12, dtype=torch.bool),
            "domain_ids": torch.tensor([0, 1, 2], dtype=torch.long),
        }
        for _ in range(4)
    ]
    q_stats = train_official_hnet_layer_recon(
        ple, q_mod, batches[:2], torch.device("cpu"), compression_ratio=4.0,
        steps=6, warmup_steps=1, decay_steps=2, patience=2, eval_every=2, val_batches=batches[2:],
    )
    assert set(q_stats["final_stream_alphas"]) == {"en", "zh", "code"}
    assert set(q_stats["best_stream_val_rates"]) == {"en", "zh", "code"}
    assert math.isfinite(float(q_stats["best_val_loss"]))

    b_model, b_tok, patcher, blt_mod = _make_blt_bundle()
    b_mod = OfficialHNetBLTEngram(
        d_model=int(b_model.local_encoder.tok_embeddings.embedding_dim),
        bits=4,
        byte_group_sizes=list(b_model.encoder_hash_byte_group_size),
    )
    tr_items = [("en", "Custom makes past experience guide belief."), ("zh", "你好世界测试文本内容"), ("code", "def f(x): return x + 1")] * 2
    b_stats = train_official_hnet_blt_lm(
        b_model, b_tok, patcher, blt_mod, b_mod, tr_items, compression_ratio=4.0,
        steps=4, batch_size=3, lr=1e-3, ratio_alpha=0.5, max_bytes=64, grad_accum=1,
        eval_batch_size=3, warmup_steps=1, decay_steps=1, patience=2, eval_every=2, val_texts=tr_items[:3],
    )
    assert set(b_stats["final_stream_alphas"]) == {"en", "zh", "code"}
    assert set(b_stats["best_stream_val_rates"]) == {"en", "zh", "code"}
    assert math.isfinite(float(b_stats["best_val_loss"]))


def test_qwen4_router_gate_alignment_excludes_pos0_and_blt_fm_stride_exact_ffill(tmp_path: Path) -> None:
    """
    Verify Qwen4 router-gate alignment excludes forced `p_0=1.0` positions and BLT form-meaning stride uses exact FFill.
    """
    from evaluation.analyze_hnet_routing import _analyze_qwen4_stream_for_router

    torch.manual_seed(41)
    q_model = _make_qwen4_with_mixer(vocab_size=64, hidden_size=32, hc_count=4)
    ple = q_model.model.language_model.layers[1].ple
    tok = _SimpleHFTokenizer(vocab_size=64)
    batches = [
        {
            "h_in": torch.randn(2, 10, 128),
            "embs": torch.randn(2, 10, int(ple.value_proj.in_features)),
            "input_ids": torch.randint(2, 60, (2, 10)),
            "valid": torch.ones(2, 10, dtype=torch.bool),
            "alpha_dense": torch.rand(2, 10),
        }
        for _ in range(2)
    ]
    res = _analyze_qwen4_stream_for_router(ple, None, batches, tok, torch.device("cpu"))
    assert res["gate_alignment"]["n_tokens"] == 36

    b_model, _, _, blt_mod = _make_blt_bundle()
    b_model = b_model.to(torch.bfloat16).eval()
    orig_fn = blt_mod.compute_hash_embeddings
    d_model = int(b_model.local_encoder.tok_embeddings.embedding_dim)
    sizes = list(b_model.encoder_hash_byte_group_size)
    tokens = torch.randint(4, 120, (2, 16), dtype=torch.long)
    valid = torch.ones(2, 16, dtype=torch.bool)
    try:
        fm_hook, _, _, _ = _configure_blt_fm_mode("fixed_stride_n4_ffill_int4", blt_mod, orig_fn, d_model, sizes, tmp_path, torch.device("cpu"))
        suite_hook = blt_suite._build_blt_hook("fixed_stride_n4_ffill_int4", b_model, tmp_path, blt_mod, torch.device("cpu"))
        assert isinstance(fm_hook, blt_suite._SimpleBLTHashHook)
        fm_hook.valid_mask = valid
        suite_hook.valid_mask = valid
        with torch.no_grad():
            out_fm = fm_hook(tokens, b_model.local_encoder, b_model.encoder_hash_tok_embedding, 1, sizes, 64)
            out_suite = suite_hook(tokens, b_model.local_encoder, b_model.encoder_hash_tok_embedding, 1, sizes, 64)
        assert torch.equal(out_fm, out_suite)
    finally:
        blt_mod.compute_hash_embeddings = orig_fn
