"""
Unit tests verifying every anti-trap invariant, dual scorer, and cluster-bootstrap statistic
for the frozen ACL 2027 benchmark suite (`frozen-acl-benchmark-suite`).
"""

from __future__ import annotations

import json
import math
from pathlib import Path
import sys
import unittest

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from data.acl_benchmark_datasets import (
    extract_few_nerd_unique_mentions,
    format_mmlu_example,
    parse_arc_rows,
    parse_xwinograd_zh_rows,
    sample_blimp_paradigm,
    select_balanced_hellaswag_rows,
    stratify_popqa_rows,
)
from evaluation.acl_bootstrap_stats import (
    bootstrap_paired_delta,
    bootstrap_paired_ratio_delta,
    conditional_gap_retention,
    conditional_gap_retention_ratio,
    holm_adjust,
    popqa_first_line_match,
    popqa_strict_alias_em,
    summarize_surprisal_stratification,
    validate_or_init_resume_state,
)
from evaluation.acl_qwen4_scorers import _encode_strict_continuations, bpe_token_byte_length
from evaluation.analyze_form_meaning_stats import resolve_form_meaning_out_path
from evaluation.audit_form_meaning import _load_brm_counts, resolve_form_meaning_paths
from evaluation.eval_acl_blt_suite import (
    _merge_blt_output,
    recompute_blt_suite_stats_offline,
    resolve_blt_suite_paths,
)
from evaluation.eval_acl_qwen4_suite import (
    PRIMARY_CONTRASTS,
    _QWEN4_CKPT_MODES,
    _merge_suite_output,
    resolve_qwen_suite_paths,
)
from evaluation.train_hnet_blt import resolve_train_blt_out_dir
from evaluation.train_hnet_engram import (
    _recon_cache_valid,
    recon_cache_dir,
    resolve_train_engram_out_dir,
)


class TestACLBenchmarkAntiTraps(unittest.TestCase):
    """
    Verify every Round-3 anti-trap rule on synthetic data without requiring network or GPU.
    """

    def test_popqa_stratification_handles_rare_color_relation_and_disjoint_demos(self) -> None:
        raw = []
        # Create 15 abundant relations + 1 scarce relation ('color' with only 6 rows, 0 in Q1).
        for idx in range(600):
            prop = f"rel_{idx % 15}"
            raw.append({
                "id": idx,
                "question": f"Who is the {prop} of item_{idx}?",
                "subj": f"item_{idx}",
                "subj_id": f"Q{idx}",
                "prop": prop,
                "s_pop": (idx % 100) * 100 + 10,
                "possible_answers": json.dumps([f"ans_{idx}", f"alias_{idx}"]),
            })
        for j in range(6):
            raw.append({
                "id": 1000 + j,
                "question": f"What color is gem_{j}?",
                "subj": f"gem_{j}",
                "subj_id": f"QC{j}",
                "prop": "color",
                "s_pop": 8000 + j * 50,
                "possible_answers": json.dumps(["blue", "azure"]),
            })

        demos, eval_rows, manifest = stratify_popqa_rows(raw, per_quartile=40, n_shots=15, seed=42)
        self.assertEqual(len(demos), 15)
        self.assertEqual(len(eval_rows), 160)
        demo_qs = {d["question"] for d in demos}
        demo_subjs = {d["subj_id"] for d in demos}
        self.assertTrue(all(r["question"] not in demo_qs for r in eval_rows))
        self.assertTrue(all(r["subj_id"] not in demo_subjs for r in eval_rows))
        self.assertEqual(len({r["item_id"] for r in eval_rows}), 160)
        self.assertEqual(manifest["n_relations_in_eval"], 16)

    def test_xwinograd_zh_filters_identical_options_and_punct_suffix(self) -> None:
        raw = [
            {"sentence": "他给了_一本书。", "option1": "小明", "option2": "小红", "answer": "1"},
            {"sentence": "他给了_一本书。", "option1": "相同", "option2": "相同", "answer": "2"},
            {"sentence": "获奖的人是_。", "option1": "张三", "option2": "李四", "answer": "1"},
            {"sentence": "这是_！", "option1": "甲", "option2": "乙", "answer": "2"},
        ]
        rows = parse_xwinograd_zh_rows(raw)
        self.assertEqual([r["is_clean_483"] for r in rows], [True, False, False, False])
        self.assertTrue(rows[1]["identical_options"])
        self.assertTrue(rows[2]["punct_only_suffix"])
        self.assertTrue(rows[3]["punct_only_suffix"])

    def test_blimp_removes_identical_pairs_and_tags_equal_bytes(self) -> None:
        raw = [
            {"sentence_good": "Cats sleep.", "sentence_bad": "Cats sleep.", "linguistics_term": "x"},
            {"sentence_good": "Cats sleep.", "sentence_bad": "Cat sleeps.", "linguistics_term": "x"},
            {"sentence_good": "Dogs run fast.", "sentence_bad": "Dogs runs.", "linguistics_term": "x"},
        ]
        rows, n_ident = sample_blimp_paradigm("demo", raw, per_paradigm=10, seed=42)
        self.assertEqual(n_ident, 1)
        self.assertEqual(len(rows), 2)
        eq_map = {r["sentence_good"]: r["equal_byte_len"] for r in rows}
        self.assertTrue(eq_map["Cats sleep."])
        self.assertFalse(eq_map["Dogs run fast."])

    def test_arc_handles_variable_choices_and_numeric_answer_keys(self) -> None:
        raw = [
            {"id": "a", "question": "Q1", "choices": {"label": ["1", "2", "3"], "text": ["x", "y", "z"]}, "answerKey": "3"},
            {"id": "b", "question": "Q2", "choices": {"label": ["A", "B", "C", "D", "E"], "text": ["1", "2", "3", "4", "5"]}, "answerKey": "E"},
        ]
        rows = parse_arc_rows(raw)
        self.assertEqual(len(rows[0]["endings"]), 3)
        self.assertEqual(rows[0]["label"], 2)
        self.assertEqual(len(rows[1]["endings"]), 5)
        self.assertEqual(rows[1]["label"], 4)

    def test_hellaswag_balances_activitynet_and_wikihow(self) -> None:
        raw = [
            {"source_id": f"activitynet~{i}", "ctx": f"A context {i}", "endings": ["a", "b", "c", "d"], "label": "0"}
            for i in range(40)
        ] + [
            {"source_id": f"wikihow~{i}", "ctx": f"W context {i}", "endings": ["a", "b", "c", "d"], "label": "1"}
            for i in range(40)
        ]
        rows = select_balanced_hellaswag_rows(raw, n_items=20, seed=42)
        n_act = sum(1 for r in rows if r["source_domain"] == "activitynet")
        n_wiki = sum(1 for r in rows if r["source_domain"] == "wikihow")
        self.assertEqual(n_act, 10)
        self.assertEqual(n_wiki, 10)
        self.assertEqual(rows[0]["perturbation_target"], "context_only")

    def test_few_nerd_excludes_ambiguous_surfaces_and_deduplicates(self) -> None:
        # Coarse tag 4 = location, 5 = organization, 7 = person.
        raw = [
            {"tokens": ["Apple", "launched", "a", "phone"], "ner_tags": [5, 0, 0, 0], "fine_ner_tags": [30, 0, 0, 0]},
            {"tokens": ["Apple", "is", "a", "fruit"], "ner_tags": [8, 0, 0, 0], "fine_ner_tags": [60, 0, 0, 0]},
            {"tokens": ["Paris", "is", "in", "France"], "ner_tags": [4, 0, 0, 4], "fine_ner_tags": [20, 0, 0, 21]},
            {"tokens": ["Paris", "visited", "again"], "ner_tags": [4, 0, 0], "fine_ner_tags": [20, 0, 0]},
        ]
        rows, manifest = extract_few_nerd_unique_mentions(raw, per_type=10, seed=42)
        surfaces = {r["norm_surface"] for r in rows}
        self.assertNotIn("apple", surfaces)
        self.assertEqual(surfaces, {"paris", "france"})
        self.assertEqual(manifest["n_ambiguous_surfaces_excluded"], 1)
        self.assertEqual(len(rows), 2)

    def test_dual_popqa_scorers_and_mmlu_format(self) -> None:
        self.assertEqual(popqa_strict_alias_em("The United States\nExtra line", ["United States", "USA"]), 1)
        self.assertEqual(popqa_strict_alias_em("The capital is Paris.", ["Paris"]), 0)
        self.assertEqual(popqa_first_line_match("The capital is Paris.\nSecond line", ["Paris"]), 1)
        self.assertEqual(popqa_first_line_match("Not here\nParis", ["Paris"]), 0)
        prompt = format_mmlu_example("2+2?", ["3", "4", "5", "6"], answer_idx=1)
        self.assertTrue(prompt.endswith("Answer: B"))

    def test_cluster_bootstrap_holm_and_conditional_retention_guard(self) -> None:
        a = [1.0, 1.0, 1.0, 1.0, 0.0, 0.0, 1.0, 1.0, 1.0, 1.0] * 10
        b = [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0] * 10
        clusters = [f"c{i // 2}" for i in range(len(a))]
        st = bootstrap_paired_delta(a, b, cluster_ids=clusters, n_reps=1000, seed=42)
        self.assertAlmostEqual(st["delta"], 0.8, places=6)
        self.assertGreater(st["ci_low"], 0.5)
        self.assertEqual(st["n_clusters"], 50)

        adj = holm_adjust({"c1": 0.01, "c2": 0.04, "c3": 0.20})
        self.assertAlmostEqual(adj["c1"], 0.03)
        self.assertAlmostEqual(adj["c2"], 0.08)
        self.assertAlmostEqual(adj["c3"], 0.20)

        # Unstable near-zero on-off gap must disable normalized retention R.
        zero_gap = conditional_gap_retention(
            [1, 0, 1, 0, 1, 0, 1, 0],
            [1, 0, 1, 0, 1, 0, 1, 0],
            [1, 0, 1, 0, 1, 0, 1, 0],
            n_reps=500,
        )
        self.assertFalse(zero_gap["stable"])
        self.assertIsNone(zero_gap["retention"])

        # Clear positive on-off gap returns bounded retention.
        stable = conditional_gap_retention([1, 1, 1, 0] * 20, [1, 1, 1, 1] * 20, [0, 0, 0, 0] * 20, n_reps=500)
        self.assertTrue(stable["stable"])
        self.assertAlmostEqual(stable["retention"], 0.75, places=6)

    def test_surprisal_stratification_computes_quartiles(self) -> None:
        dense = [np.linspace(0.5, 4.0, 40, dtype=np.float32)]
        mode = [dense[0] + 0.25]
        res = summarize_surprisal_stratification(dense, mode)
        self.assertEqual(set(res.keys()), {"Q1", "Q2", "Q3", "Q4"})
        for q in res.values():
            self.assertAlmostEqual(q["delta_nll"], 0.25, places=5)
            self.assertTrue(math.isfinite(q["dense_mean_nll"]))


class _FakeByteBPETokenizer:
    """
    Minimal byte-level BPE tokenizer containing split multi-byte UTF-8 pieces (`0xE4`, `0xB8\xAD`) and space-merged words.
    """

    def __init__(self) -> None:
        # GPT-2 byte encoder maps 0xE4 -> chr(0xE4), 0xB8 -> chr(0xB8), 0xAD -> chr(0xAD), ' ' -> 'Ġ'.
        self._id_to_tok = {
            1: chr(0xE4),
            2: chr(0xB8) + chr(0xAF),
            3: "Question:",
            4: "\u0120Paris",
            5: "\u0120",
            6: "Paris",
        }

    def convert_ids_to_tokens(self, tid: int) -> str:
        return self._id_to_tok[int(tid)]

    def decode(self, ids: list[int], skip_special_tokens: bool = False) -> str:
        del skip_special_tokens
        if ids == [1]:
            return "\ufffd"
        return "".join(self._id_to_tok[int(i)] for i in ids)

    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
        del add_special_tokens
        mapping = {
            "Question:": [3],
            "Question: ": [3, 5],
            "Question: Paris": [3, 4],
            "Paris": [6],
        }
        return mapping[text]


def _assert_entry_point_paths_distinct(tmp_path: Path) -> None:
    """
    Verify all evaluation/training entry points resolve distinct per-model paths and guard cross-model collisions.
    """
    assert resolve_qwen_suite_paths("Qwen/Qwen4-35B-A3B-FP8", "auto", "auto", "auto")[0].name == "qwen4_hnet_conv"
    assert resolve_blt_suite_paths("facebook/blt-7b", "auto", "auto", "auto") != resolve_blt_suite_paths("facebook/blt-1b", "auto", "auto", "auto")
    assert resolve_train_engram_out_dir("Qwen/Qwen4-35B-A3B-FP8", "auto").name == "qwen4_hnet_conv"
    assert resolve_train_blt_out_dir("facebook/blt-7b", "auto") != resolve_train_blt_out_dir("facebook/blt-1b", "auto")
    assert resolve_form_meaning_paths("facebook/blt-7b", "auto", "auto", "auto") != resolve_form_meaning_paths("facebook/blt-1b", "auto", "auto", "auto")
    assert resolve_form_meaning_paths("Qwen/Qwen4-35B-A3B-FP8", "auto", "auto", "auto") != resolve_form_meaning_paths("facebook/blt-1b", "auto", "auto", "auto")

    c_b7 = tmp_path / "form_meaning_blt7b"
    c_b7.mkdir(parents=True)
    p_b7 = resolve_form_meaning_out_path(c_b7, "auto", model_id="facebook/blt-7b")
    p_q4 = resolve_form_meaning_out_path(c_b7, "auto", model_id="Qwen/Qwen4-35B-A3B-FP8")
    assert p_b7 != p_q4 and "blt_7b" in str(p_b7)
    try:
        resolve_form_meaning_out_path(c_b7, "results/blt_1b_form_meaning_audit.json", model_id="facebook/blt-7b")
    except ValueError:
        pass
    else:
        raise AssertionError("expected ValueError on cross-model analyze_form_meaning_stats output collision")


def test_resume_stamps_protect_unstamped_files_reject_cross_model_and_stamp_recon_cache(tmp_path: Path) -> None:
    """
    Verify per-model path derivation across all entry points, strict resume-stamp/merge/brm guards, and recon cache validation.
    """
    import pytest  # noqa: PLC0415

    _assert_entry_point_paths_distinct(tmp_path)

    # Unstamped and cross-model existing files must fail fast on resume=True.
    unstamped = tmp_path / "unstamped_state.json"
    unstamped.write_text(json.dumps({"modes": {"on": {}}}), encoding="utf-8")
    stamp_b7 = {"model_id": "facebook/blt-7b", "pass": "shared"}
    with pytest.raises(ValueError):
        validate_or_init_resume_state(unstamped, True, "facebook/blt-7b", stamp_b7, lambda: {"modes": {}})

    stamped = tmp_path / "qwen4_state.json"
    stamped.write_text(json.dumps({"resume_stamp": {"model_id": "Qwen/Qwen4-35B-A3B-FP8"}, "modes": {}}), encoding="utf-8")
    with pytest.raises(ValueError):
        validate_or_init_resume_state(stamped, True, "facebook/blt-7b", stamp_b7, lambda: {"modes": {}})

    # Same-model resume-stamp mismatch (e.g. smoke=True vs smoke=False) must fail on resume=True.
    smoke_stamped = tmp_path / "b7_smoke_state.json"
    smoke_stamped.write_text(
        json.dumps({"model_id": "facebook/blt-7b", "resume_stamp": {"model_id": "facebook/blt-7b", "pass": "shared", "smoke": True}, "modes": {"on": {}}}),
        encoding="utf-8",
    )
    full_stamp = {"model_id": "facebook/blt-7b", "pass": "shared", "smoke": False}
    with pytest.raises(ValueError):
        validate_or_init_resume_state(smoke_stamped, True, "facebook/blt-7b", full_stamp, lambda: {"modes": {}})
    fresh = validate_or_init_resume_state(smoke_stamped, False, "facebook/blt-7b", full_stamp, lambda: {"modes": {}})
    assert fresh["modes"] == {} and fresh["resume_stamp"] == full_stamp

    from evaluation.eval_acl_blt_suite import BLT_7B_CONTRASTS  # noqa: PLC0415

    assert len({frozenset(p) for p in BLT_7B_CONTRASTS}) == len(BLT_7B_CONTRASTS)

    # Merged output guards reject unstamped or cross-model files.
    with pytest.raises(ValueError):
        _merge_suite_output(unstamped, "Qwen/Qwen4-35B-A3B-FP8", {"shared": {"modes": {}}}, None)
    with pytest.raises(ValueError):
        _merge_blt_output(unstamped, "facebook/blt-7b", {"shared": {"modes": {}}})

    # uniform_matched .npz loader verifies model_id and brm_n4_int4 ckpt_sha256.
    fm_dir = tmp_path / "fm_cache"
    fm_dir.mkdir(parents=True)
    (fm_dir / "manifest.json").write_text(
        json.dumps({"model_id": "Qwen/Qwen4-35B-A3B-FP8", "modes_meta": {"brm_n4_int4": {"ckpt_sha256": "aaa"}}}),
        encoding="utf-8",
    )
    np.savez(fm_dir / "brm_n4_int4.npz", wic_s1__seq_counts=np.array([2, 3]))
    with pytest.raises(ValueError):
        _load_brm_counts(fm_dir, expected_model_id="facebook/blt-7b", expected_brm_sha="aaa")
    with pytest.raises(ValueError):
        _load_brm_counts(fm_dir, expected_model_id="Qwen/Qwen4-35B-A3B-FP8", expected_brm_sha="bbb")
    assert _load_brm_counts(fm_dir, expected_model_id="Qwen/Qwen4-35B-A3B-FP8", expected_brm_sha="aaa")["wic_s1"].tolist() == [2, 3]

    # Recon cache is scoped under out_dir and rejects mismatched meta.json.
    rc = recon_cache_dir(tmp_path / "run_q4", "Qwen/Qwen4-35B-A3B-FP8", "mixed", 512, 8)
    assert str(rc).startswith(str(tmp_path / "run_q4" / "recon_cache"))
    rc.mkdir(parents=True)
    (rc / "batch_0000.pt").write_bytes(b"0")
    (rc / "meta.json").write_text(json.dumps({"model_id": "Qwen/Qwen4-35B-A3B-FP8", "n_batches": 1}), encoding="utf-8")
    assert _recon_cache_valid(rc, 1, {"model_id": "facebook/blt-7b", "n_batches": 1}) is None
    assert _recon_cache_valid(rc, 1, {"model_id": "Qwen/Qwen4-35B-A3B-FP8", "n_batches": 1}) == [rc / "batch_0000.pt"]


def test_bpb_ratio_of_sums_offline_blt1b_exact_recompute_bpe_bytes_and_dechunk_rosters(tmp_path: Path) -> None:
    """
    Verify ratio-of-sums BPB bootstrap, exact offline BLT-1B recompute (< 1e-12), split UTF-8 BPE byte counts,
    trailing-space strict continuations, and strictly within-dechunk Qwen contrast rosters.
    """
    # Heterogeneous document byte lengths separate ratio-of-sums BPB from unweighted mean-of-ratios.
    ln2 = math.log(2.0)
    bytes_vec = [10, 1000, 10, 1000, 10, 1000]
    nats_a = [b * ln2 * (2.0 if b == 10 else 0.5) for b in bytes_vec]
    nats_b = [b * ln2 * (1.0 if b == 10 else 1.0) for b in bytes_vec]
    nats_off = [b * ln2 * 1.5 for b in bytes_vec]
    st = bootstrap_paired_ratio_delta(nats_a, nats_b, bytes_vec, n_reps=400, seed=7)
    exp_a = sum(nats_a) / (sum(bytes_vec) * ln2)
    exp_b = sum(nats_b) / (sum(bytes_vec) * ln2)
    assert abs(st["mean_a"] - exp_a) < 1e-12 and abs(st["delta"] - (exp_a - exp_b)) < 1e-12

    ret = conditional_gap_retention_ratio(nats_b, nats_a, nats_off, bytes_vec, n_reps=400, seed=7)
    assert ret["stable"] is True
    exp_ret = (1.5 - exp_b) / (1.5 - exp_a)
    assert abs(ret["retention"] - exp_ret) < 1e-12

    # Split multi-byte UTF-8 BPE token must count 1 raw byte (never 3 bytes from U+FFFD replacement).
    tok = _FakeByteBPETokenizer()
    assert bpe_token_byte_length(tok, 1) == 1
    assert bpe_token_byte_length(tok, 2) == 2

    # Trailing-space prompt must align cleanly with BPE continuation boundary (scored byte count includes leading space).
    fids, plens, cbytes = _encode_strict_continuations(tok, ["Question: "], ["Paris"], max_length=16)
    assert fids == [[3, 4]] and plens == [1] and cbytes == [6]

    # Within-dechunk contrast pairing and unified EMA/FFill mode roster.
    assert _QWEN4_CKPT_MODES["fixed_stride_n4_engram_int4"][2] == "ema"
    assert _QWEN4_CKPT_MODES["fixed_stride_n4_engram_ffill_int4"][2] == "ffill"
    assert _QWEN4_CKPT_MODES["uniform_matched_n4"][2] == "ema"
    assert _QWEN4_CKPT_MODES["uniform_matched_n4_ffill"][2] == "ffill"
    assert ("brm_n4_int4", "fixed_stride_n4_engram_int4") in PRIMARY_CONTRASTS
    assert ("brm_n4_ffill_int4", "fixed_stride_n4_engram_ffill_int4") in PRIMARY_CONTRASTS
    assert ("brm_n4_ffill_int4", "uniform_matched_n4_ffill") in PRIMARY_CONTRASTS

    # Exact offline BLT-1B recomputation when frozen artifact and local eval streams exist.
    src_json = ROOT / "results" / "blt_1b_acl_suite.json"
    per_item = ROOT / ".cache" / "runs" / "blt_1b_acl_final" / "per_item"
    data_dir = ROOT / ".cache" / "data"
    if src_json.is_file() and per_item.is_dir() and (data_dir / "fineweb_edu_stream.jsonl").is_file():
        recomp = recompute_blt_suite_stats_offline(src_json, per_item, data_dir, tmp_path / "recomp.json", n_reps=100)
        assert recomp["recomputed_bpb_verification"]["max_bpb_abs_diff"] < 1e-12
        assert len(recomp["recomputed_bpb_verification"]["by_stream"]) == 7


class _MiniPopQATok:
    """
    Minimal tokenizer verifying leading-newline handling in PopQA stop checks.
    """

    def decode(self, ids: list[int], skip_special_tokens: bool = True) -> str:
        del skip_special_tokens
        vocab = {1: "\n", 2: "New", 3: " York", 4: "\n"}
        return "".join(vocab[i] for i in ids)


def test_popqa_leading_newline_stop_and_flores_official_tar_clusters() -> None:
    """
    Verify PopQA stops only after a newline following non-whitespace text and official FLORES tar yields 281 URL clusters.
    """
    from data.acl_benchmark_datasets import load_flores_official_multilang
    from evaluation.acl_qwen4_scorers import _update_kv_finished

    gen: list[list[int]] = [[]]
    fin = [False]
    tok = _MiniPopQATok()
    _update_kv_finished([1], gen, fin, eos_id=99, stop_on_newline=True, tokenizer=tok)
    assert fin == [False]
    _update_kv_finished([2], gen, fin, eos_id=99, stop_on_newline=True, tokenizer=tok)
    assert fin == [False]
    _update_kv_finished([3], gen, fin, eos_id=99, stop_on_newline=True, tokenizer=tok)
    assert fin == [False]
    _update_kv_finished([4], gen, fin, eos_id=99, stop_on_newline=True, tokenizer=tok)
    assert fin == [True]

    tar_path = ROOT / ".cache" / "data" / "flores200_dataset.tar.gz"
    if tar_path.is_file():
        texts, clusters, man = load_flores_official_multilang(ROOT / ".cache" / "data" / "flores_cache")
        assert len(texts["eng_Latn"]) == 1012 and len(clusters) == 1012
        assert man["n_clusters"] == 281 and man["cluster_unit"] == "official_document_url"


def test_matched_control_brm_dependency_stamp_and_smoke_merge_rejection(tmp_path: Path) -> None:
    """
    Verify `uniform_matched_n4` stamps depend on `brm_n4_int4.pt` and suite mergers reject smoke/full mixing.
    """
    import pytest  # noqa: PLC0415
    from evaluation.eval_acl_blt_suite import _merge_blt_output
    from evaluation.eval_acl_qwen4_suite import _build_mode_stamp, _merge_suite_output

    ckpt_dir = tmp_path / "ckpts"
    ckpt_dir.mkdir()
    (ckpt_dir / "fixed_stride_n4_engram_int4.pt").write_bytes(b"stride-v1")
    (ckpt_dir / "brm_n4_int4.pt").write_bytes(b"brm-v1")

    class _DummyCtrl:
        lexical_state = None

    s1 = _build_mode_stamp({"pass": "shared"}, "uniform_matched_n4", ckpt_dir, _DummyCtrl())
    assert s1["brm_ref_ckpt_sha256"] != ""
    (ckpt_dir / "brm_n4_int4.pt").write_bytes(b"brm-v2-retrained")
    s2 = _build_mode_stamp({"pass": "shared"}, "uniform_matched_n4", ckpt_dir, _DummyCtrl())
    assert s2["ckpt_sha256"] == s1["ckpt_sha256"] and s2["brm_ref_ckpt_sha256"] != s1["brm_ref_ckpt_sha256"]

    q_out = tmp_path / "qwen4_suite.json"
    _merge_suite_output(q_out, "Qwen/Qwen4-35B-A3B-FP8", {"shared": {"resume_stamp": {"smoke": True}}}, None)
    with pytest.raises(ValueError, match="smoke and non-smoke"):
        _merge_suite_output(q_out, "Qwen/Qwen4-35B-A3B-FP8", {"axis": {"resume_stamp": {"smoke": False}}}, None)

    b_out = tmp_path / "blt_suite.json"
    _merge_blt_output(b_out, "facebook/blt-7b", {"shared": {"resume_stamp": {"smoke": False}}})
    with pytest.raises(ValueError, match="smoke and non-smoke"):
        _merge_blt_output(b_out, "facebook/blt-7b", {"repr": {"resume_stamp": {"smoke": True}}})


class _MiniWordByteTok:
    """
    Minimal byte-level word tokenizer stub for verifying exact `qwen_first_tok_bytes` export parity.
    """

    def __init__(self) -> None:
        self.vocab: dict[str, int] = {}
        self.inv: dict[int, str] = {}

    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
        del add_special_tokens
        ids = []
        for piece in text.split(" "):
            if not piece:
                continue
            if piece not in self.vocab:
                tid = len(self.vocab) + 1
                self.vocab[piece] = tid
                self.inv[tid] = piece
            ids.append(self.vocab[piece])
        return ids

    def convert_ids_to_tokens(self, tid: int) -> bytes:
        return self.inv[tid].encode("utf-8")

    def decode(self, ids: list[int], skip_special_tokens: bool = True) -> str:
        del skip_special_tokens
        return "".join(self.inv[i] for i in ids)


def test_export_qwen_first_tok_bytes_exact_parity() -> None:
    """
    Verify tokenizer-only `compute_qwen_first_tok_bytes_map` matches `_compute_doc_byte_char_counts` bit-for-bit.
    """
    from evaluation.acl_qwen4_scorers import _compute_doc_byte_char_counts, truncate_utf8_char_boundary
    from evaluation.eval_acl_qwen4_suite import compute_qwen_first_tok_bytes_map

    domains = {
        "fineweb_en": ["Hello world test", "Alpha beta"],
        "chinese_zh": ["你好 世界 测试", "科学 论文"],
    }
    rtok = _MiniWordByteTok()
    got = compute_qwen_first_tok_bytes_map(rtok, domains)
    for dname, dtexts in domains.items():
        expected = []
        for t in dtexts:
            cut = truncate_utf8_char_boundary(t, 511)
            seq = rtok.encode(cut, add_special_tokens=False)
            k_first, _, _ = _compute_doc_byte_char_counts(rtok, cut, seq, truncated=False)
            expected.append(k_first)
        assert got[dname] == expected
    assert got["fineweb_en"] == [5, 5] and got["chinese_zh"] == [6, 6]


if __name__ == "__main__":
    unittest.main()
