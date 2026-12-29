"""
Unit and integration tests for naive lexical/frequency routing baselines,
corpus-unigram rarity calibration, Unicode combining marks / CJK classification,
Layer-0..1 contextual-vs-lexical repetition & position-matched controls,
resume-stamp / Spearman invariance, BLT smoke fixes, and thin launcher parity.
"""

from __future__ import annotations

import inspect
from pathlib import Path
import re
import subprocess
import sys
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from evaluation import analyze_form_meaning_stats as fm_stats
from evaluation import analyze_router_vs_lexical as rvl
from evaluation import audit_blt_engram as blt_audit
from evaluation import audit_form_meaning as fm_audit
from evaluation import eval_acl_qwen4_suite as q4_suite
from evaluation import train_hnet_blt as blt_train
from evaluation.qwen4_router_ops import (
    LEXICAL_MODE_NAMES,
    LEXICAL_ROUTER_KINDS,
    LexicalHeuristicState,
    ModeSpec,
    Qwen4ExtendedEngramController,
    build_lexical_routing_mask,
    calibrate_lexical_heuristics,
    classify_subword_token,
)
from memory.official_hnet import RoutingModule
from test_ruler_kv_step_parity import _MockDynamicCache, _MockQwen4Model


class _MockLexicalTokenizer:
    """
    Deterministic mixed-script mock tokenizer where common ZH tokens intentionally have high IDs.
    """

    def __init__(self) -> None:
        self._id_to_tok: dict[int, str] = {
            0: "<pad>",
            1: " the",
            2: " and",
            3: " of",
            4: " to",
            5: " in",
            6: " is",
            7: ",",
            8: ".",
            9: " a",
            10: " insulin",
            11: " resistance",
            12: " drives",
            13: " diabetes",
            14: " signaling",
            15: "ology",
            16: " clinical",
            17: " concepts",
            18: " UMLS",
            19: " Alpha",
            20: "Fold",
            21: "糖尿病",
            22: "模型",
            23: " rare",
            24: " entity",
            50: "的",
            51: "在",
            52: "和",
        }
        self._tok_to_id: dict[str, int] = {v.strip(): k for k, v in self._id_to_tok.items()}

    def decode(self, ids: list[int]) -> str:
        return "".join(self._id_to_tok.get(int(i), f" tok{int(i)}") for i in ids)

    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
        out: list[int] = []
        for raw in text.split():
            if raw in self._tok_to_id:
                out.append(self._tok_to_id[raw])
            else:
                out.append(10 + (sum(ord(ch) for ch in raw) % 15))
        return out

    def __call__(self, texts: list[str], return_tensors="pt", padding=True, truncation=True, max_length=128):
        seqs = [self.encode(t)[:max_length] for t in texts]
        ml = max(len(s) for s in seqs)
        ids = torch.zeros((len(seqs), ml), dtype=torch.long)
        attn = torch.zeros((len(seqs), ml), dtype=torch.long)
        for i, s in enumerate(seqs):
            ids[i, : len(s)] = torch.tensor(s, dtype=torch.long)
            attn[i, : len(s)] = 1
        return {"input_ids": ids, "attention_mask": attn}


def test_lexical_masks_exactness_left_pad_and_causality() -> None:
    """
    Verify stopword/punct filtering, content-stride counting, corpus-unigram rarity (including unseen IDs),
    forced first valid position under left-padding, and strict causality for all three heuristics.
    """
    tok = _MockLexicalTokenizer()
    common_ids = frozenset({1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 12, 13, 14, 15, 50, 51})
    lex = LexicalHeuristicState(tokenizer=tok, content_stride=3, common_token_ids=common_ids, rarity_max_count=2)

    # Row 0: [the(1), insulin(10), and(2), diabetes(13), .(8), ology(15), UMLS(18), 999(unseen)]
    # Row 1: left-padded by 2, starting with stopword `of`(3), ending with common ZH `的`(50) and rare `糖尿病`(21).
    ids = torch.tensor([
        [1, 10, 2, 13, 8, 15, 18, 999],
        [0, 0, 3, 10, 12, 14, 50, 21],
    ], dtype=torch.long)
    vm = torch.tensor([
        [1, 1, 1, 1, 1, 1, 1, 1],
        [0, 0, 1, 1, 1, 1, 1, 1],
    ], dtype=torch.bool)

    m_ns = build_lexical_routing_mask("lexical_no_stopword", ids, vm, lex)
    exp_ns = torch.tensor([
        [True, True, False, True, False, True, True, True],
        [False, False, True, True, True, True, True, True],
    ])
    assert torch.equal(m_ns, exp_ns)

    m_cs = build_lexical_routing_mask("lexical_content_stride", ids, vm, lex)
    exp_cs = torch.tensor([
        [True, True, False, False, False, False, True, False],
        [False, False, True, True, False, False, True, False],
    ])
    assert torch.equal(m_cs, exp_cs)

    m_sr = build_lexical_routing_mask("static_rarity", ids, vm, lex)
    exp_sr = torch.tensor([
        [True, False, False, False, False, False, True, True],
        [False, False, True, False, False, False, False, True],
    ])
    assert torch.equal(m_sr, exp_sr)

    ids_mut = ids.clone()
    ids_mut[:, 4:] = torch.tensor([[24, 1, 24, 1], [1, 24, 1, 24]], dtype=torch.long)
    for kind in LEXICAL_ROUTER_KINDS:
        assert torch.equal(
            build_lexical_routing_mask(kind, ids, vm, lex)[:, :4],
            build_lexical_routing_mask(kind, ids_mut, vm, lex)[:, :4],
        )


def test_unicode_combining_marks_and_cjk_classification() -> None:
    """
    Verify Devanagari/Arabic combining marks are not classified as punctuation and CJK tokens count as word starts.
    """
    assert classify_subword_token("ा", pos=2) == "subword_continuation"
    assert classify_subword_token("ि", pos=2) == "subword_continuation"
    assert classify_subword_token("्", pos=2) == "subword_continuation"
    assert classify_subword_token("\u064e", pos=2) == "subword_continuation"
    assert classify_subword_token(" भारत", pos=2) == "word_initial_content"
    assert classify_subword_token("糖尿病", pos=2) == "word_initial_content"
    assert classify_subword_token(",", pos=2) == "punct_space"
    assert classify_subword_token("。", pos=2) == "punct_space"
    assert classify_subword_token("   ", pos=2) == "punct_space"
    assert classify_subword_token(" the", pos=2) == "stopword"


def test_calibrate_unigram_rarity_common_en_zh_vs_rare_unseen() -> None:
    """
    Verify corpus-unigram rarity marks frequent EN and high-ID ZH (`的`, `在`) as common while rare/unseen are rare.
    """
    tok = _MockLexicalTokenizer()
    en_texts = ["the insulin and diabetes is in clinical concepts"] * 12 + [
        "the insulin and diabetes is UMLS",
        "the insulin and diabetes is Alpha Fold",
    ]
    zh_texts = ["的 在 和 的 在 和 的 在"] * 12 + ["的 在 糖尿病", "的 在 模型"]
    multi_texts = en_texts + zh_texts

    st1, cal1 = calibrate_lexical_heuristics(tok, en_texts, multi_texts, target_rate=0.28, max_length=64)
    st2, cal2 = calibrate_lexical_heuristics(tok, en_texts, multi_texts, target_rate=0.28, max_length=64)
    assert cal1 == cal2
    assert st1.calibration_sha256 == cal1["calibration_sha256"] and len(st1.calibration_sha256) == 64
    assert not st1.is_rare_token_id(1)
    assert not st1.is_rare_token_id(50)
    assert not st1.is_rare_token_id(51)
    assert st1.is_rare_token_id(18)
    assert st1.is_rare_token_id(21)
    assert st1.is_rare_token_id(99999)


@pytest.mark.parametrize("router_kind", LEXICAL_ROUTER_KINDS)
def test_controller_lexical_sparse_dense_and_kv_parity(router_kind: str) -> None:
    """
    Verify sparse==dense parity and full-sequence==KV-stepwise decode parity across all 3 lexical routers.
    """
    torch.manual_seed(7)
    tok = _MockLexicalTokenizer()
    common_ids = frozenset({1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 12, 13, 14, 15, 50, 51})
    lex = LexicalHeuristicState(tokenizer=tok, content_stride=3, common_token_ids=common_ids, rarity_max_count=2)
    model = _MockQwen4Model(vocab_size=64, hidden_size=32, hc_count=4)
    ctrl = Qwen4ExtendedEngramController(model)
    ctrl.lexical_state = lex
    ctrl.spec = ModeSpec(name=f"{router_kind}_int4", router=router_kind, dechunk="ema", bits=4, target_rate=0.28)

    ids = torch.tensor([
        [1, 10, 2, 13, 8, 15, 18, 20, 11, 21],
        [10, 3, 12, 14, 19, 21, 4, 23, 50, 16],
    ], dtype=torch.long)
    attn = torch.ones_like(ids)

    with torch.no_grad():
        ctrl.force_dense = False
        logits_sparse = model(input_ids=ids, attention_mask=attn, use_cache=False).logits
        mask_sparse = ctrl.last_lookup_mask.clone()
        ctrl.force_dense = True
        logits_dense = model(input_ids=ids, attention_mask=attn, use_cache=False).logits
        mask_dense = ctrl.last_lookup_mask.clone()

    assert torch.equal(mask_sparse, mask_dense)
    assert torch.allclose(logits_sparse, logits_dense, atol=1e-4, rtol=1e-4)

    ctrl.force_dense = False
    cache = _MockDynamicCache(num_layers=4)
    ctrl.begin_kv_session(batch_size=2, device=ids.device)
    kv_masks, step_logits = [], []
    with torch.no_grad():
        out_pre = model(input_ids=ids[:, :5], attention_mask=attn[:, :5], past_key_values=cache, use_cache=True)
        kv_masks.append(ctrl.last_lookup_mask.clone())
        step_logits.append(out_pre.logits)
        for t in range(5, ids.shape[1]):
            out_t = model(input_ids=ids[:, t : t + 1], attention_mask=attn[:, : t + 1], past_key_values=cache, use_cache=True)
            kv_masks.append(ctrl.last_lookup_mask.clone())
            step_logits.append(out_t.logits)
    ctrl.end_kv_session()

    assert torch.equal(torch.cat(kv_masks, dim=1), mask_sparse)
    assert torch.allclose(torch.cat(step_logits, dim=1), logits_sparse, atol=1e-4, rtol=1e-4)


def test_repetition_static_zero_pos0_excluded_and_flores_clustered() -> None:
    """
    Verify static heuristics yield exact 0.0 delta, pos-0 & subword continuations are excluded,
    and FLORES sentence-ID clusters collapse 5 translations into N clusters.
    """
    tok = _MockLexicalTokenizer()
    lex = LexicalHeuristicState(tokenizer=tok, content_stride=3, common_token_ids=frozenset({1, 2, 3, 10, 13}))

    # pos 0 = `insulin`(10) -> must be excluded at pos 2 & 5; `ology`(15) is subword_cont -> excluded!
    # Only `UMLS`(18) and `diabetes`(13) are valid whole-word content repeats at pos >= 1.
    base_rows = [
        np.array([10, 1, 10, 15, 18, 10, 15, 18, 13, 13], dtype=np.int64),
        np.array([23, 16, 15, 16, 21, 15, 21, 23, 18, 18], dtype=np.int64),
        np.array([1, 14, 19, 15, 14, 19, 15, 14, 19, 16], dtype=np.int64),
        np.array([24, 17, 17, 15, 22, 22, 15, 24, 11, 11], dtype=np.int64),
    ]
    # Simulate 5 FLORES translations sharing 4 sentence cluster IDs.
    seq_ids = base_rows * 5
    cids = [f"flores_sent_{i}" for _ in range(5) for i in range(4)]
    tok_strs = [[tok.decode([int(t)]) for t in row.tolist()] for row in seq_ids]

    for static_kind in ("lexical_no_stopword", "static_rarity"):
        masks = [
            build_lexical_routing_mask(
                static_kind, torch.from_numpy(row).unsqueeze(0).long(), torch.ones((1, len(row)), dtype=torch.bool), lex,
            )[0].numpy()
            for row in seq_ids
        ]
        rep = rvl.compute_contextual_repetition_stats(masks, seq_ids, tok_strs, cluster_ids=cids, n_reps=300, seed=42)
        assert rep["n_clusters_with_repeats"] == 4
        assert rep["doc_paired_bootstrap_first_vs_repeat"]["n_clusters"] == 4
        assert rep["position_matched_control"]["n_clusters"] == 4
        assert rep["doc_delta_first_minus_repeat"] == 0.0
        assert rep["doc_paired_bootstrap_first_vs_repeat"]["ci_low"] == 0.0
        assert rep["doc_paired_bootstrap_first_vs_repeat"]["ci_high"] == 0.0

    # Verify a document whose ONLY repeats are pos-0 token or subword continuation yields 0 repeat docs.
    only_confound = [np.array([10, 10, 15, 15, 10], dtype=np.int64)]
    only_strs = [[tok.decode([int(t)]) for t in only_confound[0].tolist()]]
    only_masks = [np.array([True, True, True, False, False], dtype=bool)]
    rep_empty = rvl.compute_contextual_repetition_stats(only_masks, only_confound, only_strs, n_reps=100)
    assert rep_empty["n_docs_with_repeats"] == 0


def test_position_matched_control_cancels_position_decay_and_keeps_contextual_drop() -> None:
    """
    Verify a pure position-decaying router scores ~0.0 on the position-matched control (despite positive naive delta),
    while a true contextual novelty router scores a strong positive position-matched delta.
    """
    rng = np.random.default_rng(123)
    n_docs, seq_len = 160, 80
    vocab = np.arange(10, 42, dtype=np.int64)
    seq_ids = [rng.choice(vocab, size=seq_len, replace=True) for _ in range(n_docs)]
    tok_strs = [[f" w{int(t)}" for t in row.tolist()] for row in seq_ids]

    # Pure position decay: probability drops strictly with position, ignoring repetition.
    pos_probs = np.clip(0.85 - 0.01 * np.arange(seq_len), 0.10, 0.85)
    decay_masks = []
    for _ in range(n_docs):
        m = rng.random(seq_len) < pos_probs
        m[0] = True
        decay_masks.append(m)

    rep_decay = rvl.compute_contextual_repetition_stats(decay_masks, seq_ids, tok_strs, pos_bin_size=8, n_reps=400, seed=7)
    pm_decay = rep_decay["position_matched_control"]
    assert rep_decay["doc_delta_first_minus_repeat"] > 0.10
    assert abs(float(pm_decay["delta"])) < 0.05
    assert float(pm_decay["ci_low"]) <= 0.0 <= float(pm_decay["ci_high"])

    # True contextual novelty router: fires 0.85 on 1st mention, 0.20 on 2nd+ mention at ALL positions.
    ctx_masks = []
    for row in seq_ids:
        seen = {int(row[0])}
        m = np.zeros(seq_len, dtype=bool)
        m[0] = True
        for p in range(1, seq_len):
            tid = int(row[p])
            m[p] = bool(rng.random() < (0.20 if tid in seen else 0.85))
            seen.add(tid)
        ctx_masks.append(m)

    rep_ctx = rvl.compute_contextual_repetition_stats(ctx_masks, seq_ids, tok_strs, pos_bin_size=8, n_reps=400, seed=7)
    pm_ctx = rep_ctx["position_matched_control"]
    assert float(pm_ctx["delta"]) > 0.50
    assert float(pm_ctx["ci_low"]) > 0.45


def test_routing_disagreement_exact_numbers() -> None:
    """
    Verify exact confusion counts, Jaccard IoU, Cohen's kappa, and corpus-unigram rarity skip/hit rates.
    """
    tok_strs = [["<start>", " the", " insulin", " diabetes", "ology", " UMLS", " Alpha"]]
    tok_ids = [np.array([99, 1, 10, 13, 15, 18, 19], dtype=np.int64)]
    brm_rows = [np.array([True, False, True, False, True, False, True], dtype=bool)]
    heur_rows = [np.array([True, False, True, True, False, True, True], dtype=bool)]
    common_ids = frozenset({1, 10, 13, 15})

    st = rvl.compute_routing_disagreement(brm_rows, heur_rows, tok_strs, tok_ids, common_token_ids=common_ids)
    assert st["n_tokens"] == 6
    assert (st["tp"], st["fp_brm_only"], st["fn_heur_only"], st["tn"]) == (2, 1, 2, 1)
    assert st["agreement"] == pytest.approx(3.0 / 6.0)
    assert st["jaccard_iou"] == pytest.approx(2.0 / 5.0)
    assert st["content_word_skip_rate"] == pytest.approx(2.0 / 4.0)
    assert st["subword_continuation_hit_rate"] == pytest.approx(1.0)
    assert st["rare_token_skip_rate"] == pytest.approx(1.0 / 2.0)
    assert st["common_token_hit_rate"] == pytest.approx(2.0 / 4.0)


def test_default_rosters_stamps_and_bpb_spearman_invariant(tmp_path: Path) -> None:
    """
    Verify untouched defaults, lexical-only calibration stamping, multi-pass metadata, and Spearman BPB invariance.
    """
    for m in LEXICAL_MODE_NAMES:
        assert m in fm_audit.QWEN4_DEFAULT_MODES
        assert m in q4_suite.QWEN4_SHARED_MODES
        assert m in q4_suite.QWEN4_AXIS_MODES
        assert m in q4_suite.QWEN4_REPR_MODES
        assert m in q4_suite._QWEN4_CKPT_MODES

    model = _MockQwen4Model(vocab_size=64, hidden_size=32, hc_count=4)
    ctrl = Qwen4ExtendedEngramController(model)
    ctrl.lexical_state = LexicalHeuristicState(calibration_sha256="abc123", calibration={"calibration_sha256": "abc123"})

    pass_stamp = {"model_id": "Qwen/Qwen4-35B-A3B-FP8", "pass": "repr"}
    st_brm = q4_suite._build_mode_stamp(pass_stamp, "brm_n4_int4", tmp_path, ctrl)
    st_lex = q4_suite._build_mode_stamp(pass_stamp, "static_rarity_n4_int4", tmp_path, ctrl)
    assert "lexical_calibration_sha256" not in st_brm
    assert st_lex["lexical_calibration_sha256"] == "abc123"

    # Multi-pass calibration metadata must be written even when controller.lexical_state is already cached.
    s_pass2: dict = {}
    q4_suite._ensure_lexical_state_if_needed(["static_rarity_n4_int4"], SimpleNamespace(data_dir=tmp_path, smoke=True), None, ctrl, s_pass2)
    assert s_pass2["lexical_calibration"]["calibration_sha256"] == "abc123"

    # Verify _compute_bpb_transparency Spearman correlation stays identical when lexical modes are added.
    base_modes = {
        f"m{i}": {
            "en_bpb": 0.90 + 0.05 * i,
            "en_bpb_rate": 0.25,
            "layers": {"L20": {"magpie_final": {"balanced_acc": 0.70 - 0.03 * i}, "wic_final": {"cos_auroc": 0.65 - 0.02 * i}, "flores_mean": {"raw": {"bidir_r1": 0.50 - 0.04 * i}}}},
        }
        for i in range(4)
    }
    b_before = fm_stats._compute_bpb_transparency(base_modes, "L20")
    with_lex = {
        **base_modes,
        "static_rarity_n4_int4": {
            "en_bpb": 1.30,
            "en_bpb_rate": 0.28,
            "layers": {"L20": {"magpie_final": {"balanced_acc": 0.99}, "wic_final": {"cos_auroc": 0.99}, "flores_mean": {"raw": {"bidir_r1": 0.99}}}},
        },
    }
    b_after = fm_stats._compute_bpb_transparency(with_lex, "L20")
    assert b_after["table"] == b_before["table"]
    assert b_after["spearman_vs_en_bpb"] == b_before["spearman_vs_en_bpb"]
    assert len(b_after["lexical_controls_table"]) == 1


def test_candidate_traces_and_print_summary_tail(capsys) -> None:
    """
    Exercise `_trace_candidate_sentences` -> `_print_diagnostic_summary` end-to-end (regression for KeyError).
    """
    torch.manual_seed(0)
    tok = _MockLexicalTokenizer()
    model = _MockQwen4Model(vocab_size=64, hidden_size=32, hc_count=4)
    ple = model.model.language_model.layers[1].ple
    routers = {"brm_n4_int4": RoutingModule(d_model=32).eval()}
    lex = LexicalHeuristicState(tokenizer=tok, content_stride=3, common_token_ids=frozenset({1, 2, 3, 10}), rarity_max_count=5)

    traces = rvl._trace_candidate_sentences(model, tok, ple, routers, lex, torch.device("cpu"), sentences=rvl.CANDIDATE_TRACE_SENTENCES[:2])
    assert len(traces) == 2
    assert "brm_n4_int4_p" in traces[0]["tokens"][0] and "brm_n4_int4_b" in traces[0]["tokens"][0]

    report = {
        "lexical_calibration": {
            "content_stride": 3,
            "en_content_stride_rate": 0.28,
            "rarity_max_count": 5,
            "n_common_vocab": 4,
            "en_rarity_rate": 0.28,
            "multi_rarity_rate": 0.28,
        },
        "streams": {
            "fineweb_en": {
                "disagreement": {
                    "brm_n4_int4": {
                        "lexical_no_stopword": {
                            "brm_rate": 0.28,
                            "heuristic_rate": 0.72,
                            "jaccard_iou": 0.3,
                            "cohens_kappa": 0.1,
                            "content_word_skip_rate": 0.65,
                        },
                        "static_rarity": {
                            "heuristic_rate": 0.28,
                            "jaccard_iou": 0.25,
                            "cohens_kappa": 0.08,
                            "rare_token_skip_rate": 0.6,
                        },
                    }
                },
                "repetition_content": {
                    "brm_n4_int4": {"doc_delta_first_minus_repeat": 0.12, "position_matched_control": {"delta": 0.09}},
                    "static_rarity": {"doc_delta_first_minus_repeat": 0.0},
                },
            }
        },
        "candidate_traces": traces,
    }
    rvl._print_diagnostic_summary(report)
    out = capsys.readouterr().out
    assert "[trace] bio_umls_codes" in out and "rarity count<=5" in out


def test_blt_dynamo_recompile_and_smoke_order() -> None:
    """
    Verify BLT flex-attention dynamo recompile limits and smoke_popqa evaluation before reading `hook.active_tables`.
    """
    smoke_src = inspect.getsource(blt_train._run_blt_smoke_check)
    assert smoke_src.index("_eval_blt_popqa") < smoke_src.index("hook.active_tables")
    dyn_src = inspect.getsource(blt_audit._configure_blt_flex_attention)
    assert "recompile_limit" in dyn_src and "accumulated_recompile_limit" in dyn_src


def test_candidate_sentences_and_thin_launcher_cli_parity(monkeypatch) -> None:
    """
    Verify all 12 required #51 candidate sentences exist and `analyze_router_vs_lexical.sh` passes thin-launcher checks.
    """
    required = (
        "UMLS links clinical terms to standard disease codes",
        "Insulin resistance drives diabetes when insulin signaling fails",
        "AlphaFold predicts protein structure from amino acid sequences",
        "Attention weights link clinical symptoms to rare diseases",
        "Neural memory aligns clinical UMLS concepts across languages",
        "Hume traced causal inference in human thought to habit",
        "Hume held that causality is a habit",
        "Language models retrieve static facts when context shifts",
        "Clinical models map UMLS concepts to patient diagnoses",
        "Transformers store world facts and retrieve rare entities",
        "Diabetes causes vascular injury when glucose stays high",
        "Memory lookup fires when new clinical concepts appear",
    )
    texts = {row["text"] for row in rvl.CANDIDATE_TRACE_SENTENCES}
    for sent in required:
        assert sent in texts
    assert "Custom makes past experience guide future belief" in texts
    assert len(rvl.CANDIDATE_TRACE_SENTENCES) == 16

    launcher = Path("scripts/evaluation/analyze_router_vs_lexical.sh")
    src = launcher.read_text(encoding="utf-8")
    assert '"$@"' not in src and "\nif " not in src and "\nelse" not in src
    chk = subprocess.run(["bash", "-n", str(launcher)], capture_output=True, text=True, check=False)
    assert chk.returncode == 0, chk.stderr

    flags = re.findall(r"--[a-z0-9-]+", src)
    sample_vals = {
        "--model-id": "Qwen/Qwen4-35B-A3B-FP8",
        "--ckpt-dir": "auto",
        "--data-dir": ".cache/data",
        "--out-path": "auto",
        "--offload-dir": "/tmp/offload",
        "--lut-cache-dir": ".cache/qwen38_lut",
        "--gpu-layers": "2",
        "--cpu-layers": "0",
        "--cluster-auto": "no",
        "--max-domain-docs": "20",
        "--max-popqa": "20",
        "--max-flores": "20",
        "--max-length": "128",
        "--batch-size": "8",
        "--n-reps": "200",
        "--seed": "7",
        "--smoke": "yes",
    }
    assert set(flags) == set(sample_vals)
    argv = ["analyze_router_vs_lexical.py", *(item for f in flags for item in (f, sample_vals[f]))]
    monkeypatch.setattr(sys, "argv", argv)
    parsed = rvl.parse_args()
    assert parsed.smoke is True
    assert parsed.out_path == Path("results/qwen4_router_vs_lexical.json")


def test_contextual_repetition_excludes_singletons_and_subword_stopword_fix() -> None:
    """
    Verify position-matched repetition excludes singleton types and mid-word `'the'` is never tagged stopword.
    """
    from evaluation.qwen4_router_ops import classify_subword_token

    assert classify_subword_token("the", pos=1) == "subword_continuation"
    assert classify_subword_token(" the", pos=1) == "stopword"

    # Token 10 repeats at pos 2 (lookup=1) and pos 6 (lookup=0); singletons 20,30,40,50 (lookup=1) must NOT enter pos-matched stats.
    ids = [np.array([1, 20, 10, 30, 40, 50, 10], dtype=np.int64)]
    toks = [["Start", " Alpha", " Beta", " Gamma", " Delta", " Epsilon", " Beta"]]
    b_m = [np.array([1, 1, 1, 1, 1, 1, 0], dtype=bool)]
    st = rvl.compute_contextual_repetition_stats(b_m, ids, toks, n_reps=100)
    assert st["doc_first_mention_rate"] == pytest.approx(1.0)
    assert st["doc_repeat_mention_rate"] == pytest.approx(0.0)
    assert st["position_matched_control"]["matched_first_rate"] == pytest.approx(1.0)
    assert st["position_matched_control"]["matched_repeat_rate"] == pytest.approx(0.0)
