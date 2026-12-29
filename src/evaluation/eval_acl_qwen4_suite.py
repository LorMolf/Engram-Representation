"""
Final frozen ACL 2027 evaluation driver for official `Qwen/Qwen4-35B-A3B-FP8`.

Executes three selectable passes (`--passes shared axis repr`) on converged checkpoints with
incremental `--resume`, strict zero-truncation assertions, per-item prediction dumps, the 4
BRM-vs.-fixed-stride placement/reconstruction controls, and 10,000-replicate paired
cluster-bootstrap CIs with Holm-Bonferroni correction.

Usage:
    python -m evaluation.eval_acl_qwen4_suite --passes shared \
        --ckpt-dir .cache/runs/qwen4_hnet_conv --data-dir .cache/data \
        --out-dir .cache/runs/qwen4_acl_final
"""

from __future__ import annotations

import argparse
import gc
import json
from pathlib import Path
import time

import numpy as np
import torch

from data.acl_benchmark_datasets import (
    NOISY_PERTURBATIONS,
    load_arc_challenge_full,
    load_blimp_audited,
    load_few_nerd_unique_4000,
    load_flores_official_multilang,
    load_mmlu_redux_clean,
    load_noisy_hellaswag_balanced,
    load_paws_train_val,
    load_popqa_stratified_1600,
    load_race_high_full,
    load_seven_stream_bpb_eval,
    load_wic_train_val,
    load_xwinograd_zh_audited,
)
from data.eval_splits import (
    FINEWEB_CAL_END,
    FINEWEB_CAL_START,
    FINEWEB_CHAR_CAP,
    read_jsonl_rows,
)
from data.ruler_niah import RULER_TOKENS_TO_GENERATE, load_ruler_mq_niah
from evaluation.acl_bootstrap_stats import (
    bootstrap_paired_delta,
    bootstrap_paired_ratio_delta,
    collect_runtime_env_metadata,
    conditional_gap_retention,
    conditional_gap_retention_ratio,
    file_sha256,
    holm_adjust,
    json_sha256,
    model_slug_from_id,
    normalize_passes_arg,
    save_json_atomic,
    validate_or_init_resume_state,
)
from evaluation.acl_qwen4_scorers import (
    BLIMP_QWEN4_PREFIX,
    QWEN38_FIXED_LAYERS,
    QWEN4_FIXED_LAYERS,
    _choice_letter_token_ids,
    _encode_strict_continuations,
    calibrate_gaterq_threshold,
    eval_qwen4_blimp,
    eval_qwen4_depth_geometry_and_stability,
    eval_qwen4_few_nerd,
    eval_qwen4_flores_multilang,
    eval_qwen4_mc_acc_norm,
    eval_qwen4_paws_train_val,
    eval_qwen4_popqa_15shot,
    eval_qwen4_single_token_mc,
    eval_qwen4_wic_train_val,
    eval_qwen4_xwinograd_zh,
    score_qwen4_bpb_stream,
    score_ruler_mq_niah,
    summarize_surprisal_stratification,
    truncate_utf8_char_boundary,
)
from evaluation.engram_adapters import input_device, load_qwen_engram_model
from evaluation.form_meaning_collectors import Qwen4FormMeaningCollector
from evaluation.form_meaning_metrics import paired_cluster_test_auroc
from evaluation.qwen4_router_ops import (
    LEXICAL_MODE_NAMES,
    ModeSpec,
    Qwen4ExtendedEngramController,
    benchmark_sparse_cpu_lookup,
    build_calibrated_lexical_state,
    load_brm_checkpoint,
    restore_engram_projections,
    snapshot_engram_projections,
)
from evaluation.train_hnet_engram import mirror_output_dir


QWEN4_SHARED_MODES = (
    "on",
    "int4_all",
    "int2_all",
    "brm_n2_int4",
    "fixed_stride_n2_engram_int4",
    "brm_n4_int4",
    "brm_n4_int2",
    "gaterq_mixed_2_8",
    "brm_n4_postgate_int4_trained",
    "brm_n4_ffill_int4",
    "brm_n4_hardzero_int4",
    "brm_n4_en_only_int4",
    "fixed_stride_n4_engram_int4",
    "fixed_stride_n4_engram_ffill_int4",
    "causal_stride_n4_brmple_ffill_int4",
    "uniform_isocount_oracle_brmple_ffill_int4",
    "uniform_matched_n4",
    "uniform_matched_n4_ffill",
    "lexical_no_stopword_int4",
    "lexical_content_stride_n4_int4",
    "static_rarity_n4_int4",
    "stride_n2_ffill_unadapted_int4",
    "stride_n3_ffill_unadapted_int4",
    "stride_n4_ffill_unadapted_int4",
    "stride_n6_ffill_unadapted_int4",
    "off",
)
QWEN4_AXIS_MODES = (
    "on",
    "int4_all",
    "int2_all",
    "brm_n2_int4",
    "fixed_stride_n2_engram_int4",
    "brm_n4_int4",
    "brm_n4_int2",
    "gaterq_mixed_2_8",
    "brm_n4_postgate_int4_trained",
    "brm_n4_ffill_int4",
    "brm_n4_hardzero_int4",
    "fixed_stride_n4_engram_int4",
    "fixed_stride_n4_engram_ffill_int4",
    "causal_stride_n4_brmple_ffill_int4",
    "uniform_isocount_oracle_brmple_ffill_int4",
    "uniform_matched_n4",
    "uniform_matched_n4_ffill",
    "lexical_no_stopword_int4",
    "lexical_content_stride_n4_int4",
    "static_rarity_n4_int4",
    "stride_n4_ffill_unadapted_int4",
    "off",
)
QWEN4_REPR_MODES = (
    "on",
    "int4_all",
    "brm_n2_int4",
    "fixed_stride_n2_engram_int4",
    "brm_n4_int4",
    "brm_n4_int2",
    "gaterq_mixed_2_8",
    "brm_n4_postgate_int4_trained",
    "brm_n4_ffill_int4",
    "brm_n4_hardzero_int4",
    "brm_n4_en_only_int4",
    "fixed_stride_n4_engram_int4",
    "fixed_stride_n4_engram_ffill_int4",
    "causal_stride_n4_brmple_ffill_int4",
    "lexical_no_stopword_int4",
    "lexical_content_stride_n4_int4",
    "static_rarity_n4_int4",
    "off",
)
QWEN4_DEPTH_GEOM_MODES = (
    "on",
    "brm_n2_int4",
    "brm_n4_int4",
    "brm_n4_ffill_int4",
    "brm_n4_hardzero_int4",
    "fixed_stride_n4_engram_int4",
    "off",
)
UNSEEN_ISO_STREAMS = ("turkish_tr", "arabic_ar", "hindi_hi", "math_gsm8k")
SMOKE_MODES = (
    "on",
    "brm_n4_int4",
    "brm_n4_ffill_int4",
    "brm_n4_postgate_int4_trained",
    "fixed_stride_n4_engram_int4",
    "fixed_stride_n4_engram_ffill_int4",
    "causal_stride_n4_brmple_ffill_int4",
    "uniform_isocount_oracle_brmple_ffill_int4",
    "uniform_matched_n4",
    "uniform_matched_n4_ffill",
    "off",
)
PRIMARY_CONTRASTS = (
    ("on", "off"),
    ("int2_all", "on"),
    ("brm_n2_int4", "on"),
    ("brm_n2_int4", "fixed_stride_n2_engram_int4"),
    ("brm_n4_int4", "on"),
    ("brm_n4_int2", "brm_n4_int4"),
    ("brm_n4_int4", "gaterq_mixed_2_8"),
    ("brm_n4_int4", "brm_n4_postgate_int4_trained"),
    ("brm_n4_int4", "brm_n4_ffill_int4"),
    ("brm_n4_int4", "brm_n4_hardzero_int4"),
    ("brm_n4_int4", "brm_n4_en_only_int4"),
    ("brm_n4_int4", "fixed_stride_n4_engram_int4"),
    ("brm_n4_int4", "uniform_matched_n4"),
    ("brm_n4_ffill_int4", "fixed_stride_n4_engram_ffill_int4"),
    ("brm_n4_ffill_int4", "causal_stride_n4_brmple_ffill_int4"),
    ("brm_n4_ffill_int4", "uniform_isocount_oracle_brmple_ffill_int4"),
    ("brm_n4_ffill_int4", "uniform_matched_n4_ffill"),
)
SECONDARY_LEXICAL_CONTRASTS = (
    ("brm_n4_int4", "lexical_no_stopword_int4"),
    ("brm_n4_int4", "lexical_content_stride_n4_int4"),
    ("brm_n4_int4", "static_rarity_n4_int4"),
)


def resolve_qwen_suite_paths(
    model_id: str,
    ckpt_dir: str,
    out_dir: str,
    output: str,
) -> tuple[Path, Path, str]:
    """
    Resolve model-scoped checkpoint, run, and merged-output paths when `"auto"` is specified.
    """
    slug = model_slug_from_id(model_id)
    c_path = Path(".cache/runs") / f"{slug}_hnet_conv" if str(ckpt_dir).strip().lower() == "auto" else Path(ckpt_dir)
    o_path = Path(".cache/runs") / f"{slug}_acl_final" if str(out_dir).strip().lower() == "auto" else Path(out_dir)
    out_str = f"results/{slug}_acl_suite.json" if str(output).strip().lower() == "auto" else str(output)
    return c_path, o_path, out_str


def _save_json_atomic(path: Path, payload: dict) -> None:
    """
    Write JSON atomically via a temporary sibling file with finite float sanitization.
    """
    save_json_atomic(path, payload)


def _release_gpu_memory() -> None:
    """
    Run garbage collection and clear CUDA cache between evaluated modes.
    """
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


_QWEN4_SIMPLE_MODES = {
    "on": ModeSpec("on", "all", "zero", 8, 0.0, 1.0, "pre"),
    "off": ModeSpec("off", "off", "zero", 8, 0.0, 0.0, "pre"),
    "int4_all": ModeSpec("int4_all", "all", "zero", 4, 0.0, 1.0, "pre"),
    "int2_all": ModeSpec("int2_all", "all", "zero", 2, 0.0, 1.0, "pre"),
    "stride_n2_ffill_unadapted_int4": ModeSpec("stride_n2_ffill_unadapted_int4", "fixed_stride", "ffill", 4, 0.0, 0.50, "pre"),
    "stride_n3_ffill_unadapted_int4": ModeSpec("stride_n3_ffill_unadapted_int4", "fixed_stride", "ffill", 4, 0.0, 1.0 / 3.0, "pre"),
    "stride_n4_ffill_unadapted_int4": ModeSpec("stride_n4_ffill_unadapted_int4", "fixed_stride", "ffill", 4, 0.0, 0.25, "pre"),
    "stride_n6_ffill_unadapted_int4": ModeSpec("stride_n6_ffill_unadapted_int4", "fixed_stride", "ffill", 4, 0.0, 1.0 / 6.0, "pre"),
    "fixed_stride_n2_ffill_int4": ModeSpec("fixed_stride_n2_ffill_int4", "fixed_stride", "ffill", 4, 0.0, 0.50, "pre"),
    "fixed_stride_n4_ffill_int4": ModeSpec("fixed_stride_n4_ffill_int4", "fixed_stride", "ffill", 4, 0.0, 0.25, "pre"),
    # Dense GateRQ 2-bit/8-bit mixed-precision baseline (rate=1.0; threshold calibrated on disjoint fw_cal).
    "gaterq_mixed_2_8": ModeSpec("gaterq_mixed_2_8", "gaterq_mixed", "zero", 2, 0.0, 1.0, "pre"),
    "brm_n4_gaterq": ModeSpec("brm_n4_gaterq", "gaterq_mixed", "zero", 2, 0.0, 1.0, "pre"),
}
_QWEN4_CKPT_MODES = {
    "brm_n2_int4": ("brm_n2_int4.pt", "hnet_official", "ema", 4, 0.50, True),
    "fixed_stride_n2_engram_int4": ("fixed_stride_n2_engram_int4.pt", "fixed_stride", "ema", 4, 0.50, True),
    "brm_n4_int4": ("brm_n4_int4.pt", "hnet_official", "ema", 4, 0.25, True),
    "brm_n4_int2": ("brm_n4_int4.pt", "hnet_official", "ema", 2, 0.25, True),
    "brm_n4_router_only_int4": ("brm_n4_router_only_int4.pt", "hnet_official", "ema", 4, 0.25, False),
    "brm_n4_postgate_int4": ("brm_n4_postgate_int4.pt", "hnet_official", "ema", 4, 0.25, True),
    "brm_n4_postgate_int4_trained": ("brm_n4_postgate_int4.pt", "hnet_official", "ema", 4, 0.25, True),
    "brm_n4_ffill_int4": ("brm_n4_int4.pt", "hnet_official", "ffill", 4, 0.25, True),
    "brm_n4_hardzero_int4": ("brm_n4_int4.pt", "hnet_official", "zero", 4, 0.25, True),
    "brm_n4_en_only_int4": ("brm_n4_en_only_int4.pt", "hnet_official", "ema", 4, 0.25, True),
    "fixed_stride_n4_engram_int4": ("fixed_stride_n4_engram_int4.pt", "fixed_stride", "ema", 4, 0.25, True),
    "fixed_stride_n4_engram_ffill_int4": ("fixed_stride_n4_engram_int4.pt", "fixed_stride", "ffill", 4, 0.25, True),
    "causal_stride_n4_brmple_ffill_int4": ("brm_n4_int4.pt", "causal_stride", "ffill", 4, 0.25, True),
    "uniform_isocount_oracle_brmple_ffill_int4": ("brm_n4_int4.pt", "uniform_isocount_oracle", "ffill", 4, 0.25, True),
    "uniform_matched_n4": ("fixed_stride_n4_engram_int4.pt", "uniform_matched", "ema", 4, 0.25, True),
    "uniform_matched_n4_ffill": ("fixed_stride_n4_engram_int4.pt", "uniform_matched", "ffill", 4, 0.25, True),
    "lexical_no_stopword_int4": ("fixed_stride_n4_engram_int4.pt", "lexical_no_stopword", "ema", 4, 0.25, True),
    "lexical_content_stride_n4_int4": ("fixed_stride_n4_engram_int4.pt", "lexical_content_stride", "ema", 4, 0.25, True),
    "static_rarity_n4_int4": ("fixed_stride_n4_engram_int4.pt", "static_rarity", "ema", 4, 0.25, True),
}


def _mode_ckpt_sha256(mode: str, ckpt_dir: Path) -> str:
    """
    Return the SHA-256 digest of `mode`'s checkpoint file, or `""` for checkpoint-free modes.
    """
    if mode not in _QWEN4_CKPT_MODES:
        return ""
    path = ckpt_dir / _QWEN4_CKPT_MODES[mode][0]
    return file_sha256(path) if path.is_file() else ""


def _mode_item_cache_matches(item_file: Path, expected_stamp: dict) -> bool:
    """
    Return whether an existing per-mode cache JSON matches `expected_stamp` exactly.
    """
    if not item_file.is_file():
        return False
    saved = json.loads(item_file.read_text(encoding="utf-8"))
    return saved.get("resume_stamp") == expected_stamp


def _configure_qwen4_mode(
    mode: str,
    controller: Qwen4ExtendedEngramController,
    ple_snap: dict[str, torch.Tensor],
    ckpt_dir: Path,
    ple_dev: torch.device,
) -> None:
    """
    Configure `controller` for one frozen ACL mode, restoring base or adapted PLE weights cleanly.
    """
    restore_engram_projections(controller.ple, ple_snap)
    controller.official_router = None
    controller.force_dense = False
    controller.forced_lookup_mask = None
    if mode in _QWEN4_SIMPLE_MODES:
        controller.spec = _QWEN4_SIMPLE_MODES[mode]
        return

    assert mode in _QWEN4_CKPT_MODES, f"unknown Qwen4 ACL mode: {mode}"
    fname, router_kind, dechunk, bits, trate, expect_ple = _QWEN4_CKPT_MODES[mode]
    ckpt_path = ckpt_dir / fname
    rm, ple_proj, meta = load_brm_checkpoint(ckpt_path, int(controller.ple.hidden_size), ple_dev)
    if expect_ple:
        assert ple_proj is not None, f"expected adapted PLE weights inside {ckpt_path}"
        restore_engram_projections(controller.ple, ple_proj)
    if mode in ("brm_n4_postgate_int4_trained", "brm_n4_postgate_int4"):
        assert meta.get("dechunk_pos") == "post", f"expected dechunk_pos=post in {ckpt_path}, got {meta}"
    if router_kind == "hnet_official":
        assert rm is not None, f"expected router weights inside {ckpt_path}"
        controller.official_router = rm.eval()
    controller.spec = ModeSpec(
        mode, router_kind, dechunk, bits, 0.5, trate, str(meta.get("dechunk_pos", "pre")), adapt_ple=expect_ple,
    )


def _ensure_lexical_state_if_needed(
    modes: list[str],
    args,
    tokenizer,
    controller: Qwen4ExtendedEngramController,
    state: dict,
) -> None:
    """
    Lazily calibrate `controller.lexical_state` from disjoint training splits (`3,200` docs, `target_rate=0.25`).
    """
    if not any(m in LEXICAL_MODE_NAMES for m in modes):
        return
    if controller.lexical_state is None:
        controller.lexical_state, cal = build_calibrated_lexical_state(
            tokenizer, Path(args.data_dir), target_rate=0.25, train_docs=64 if args.smoke else 3200,
        )
        print(f"[acl-qwen4] Calibrated lexical controls: {json.dumps(cal)}", flush=True)
    state["lexical_calibration"] = dict(controller.lexical_state.calibration)


def _ensure_gaterq_calibration_if_needed(
    modes: list[str],
    args,
    model,
    tokenizer,
    controller: Qwen4ExtendedEngramController,
    ple_snap: dict[str, torch.Tensor],
    state: dict,
) -> None:
    """
    Calibrate `gaterq_mixed_2_8` threshold on disjoint `fw_cal` so top-25% 2-bit gates receive 8-bit refinement.
    """
    if not any(m in ("gaterq_mixed_2_8", "brm_n4_gaterq") for m in modes):
        return
    cal_prev = state.get("gaterq_calibration")
    if not cal_prev:
        fw_all = read_jsonl_rows(Path(args.data_dir) / "fineweb_edu_stream.jsonl", 0)
        cal_slice = fw_all[FINEWEB_CAL_START:FINEWEB_CAL_END]
        cal_texts = [r["text"][:FINEWEB_CHAR_CAP] for r in cal_slice[: (16 if args.smoke else len(cal_slice))]]
        restore_engram_projections(controller.ple, ple_snap)
        cal_prev = calibrate_gaterq_threshold(
            model, tokenizer, controller, cal_texts, target_refine_frac=0.25, batch_size=args.batch_size,
        )
        state["gaterq_calibration"] = cal_prev
        print(f"[acl-qwen4] Calibrated GateRQ threshold on fw_cal: {json.dumps(cal_prev)}", flush=True)
    tau = float(cal_prev["threshold"])
    _QWEN4_SIMPLE_MODES["gaterq_mixed_2_8"] = ModeSpec("gaterq_mixed_2_8", "gaterq_mixed", "zero", 2, tau, 1.0, "pre")
    _QWEN4_SIMPLE_MODES["brm_n4_gaterq"] = ModeSpec("brm_n4_gaterq", "gaterq_mixed", "zero", 2, tau, 1.0, "pre")


def _build_mode_stamp(
    pass_stamp: dict,
    mode: str,
    ckpt_dir: Path,
    controller: Qwen4ExtendedEngramController,
) -> dict:
    """
    Build per-mode resume stamp, appending lexical or GateRQ calibration fingerprints where applicable.
    """
    stamp = {**pass_stamp, "ckpt_sha256": _mode_ckpt_sha256(mode, ckpt_dir)}
    if mode in LEXICAL_MODE_NAMES and controller.lexical_state is not None:
        stamp["lexical_calibration_sha256"] = str(controller.lexical_state.calibration_sha256)
    if mode in ("gaterq_mixed_2_8", "brm_n4_gaterq"):
        stamp["gaterq_threshold"] = round(float(_QWEN4_SIMPLE_MODES[mode].threshold), 8)
    return stamp


def _compute_contrast_table(per_mode_scores: dict[str, list[float]], cluster_ids: list[str] | None, n_reps: int) -> dict:
    """
    Compute paired cluster-bootstrap deltas, Holm-adjusted p-values, family size, and conditional retention.
    """
    raw_stats, pvals, skipped = {}, {}, []
    for a_name, b_name in PRIMARY_CONTRASTS:
        key = f"{a_name}__minus__{b_name}"
        if a_name in per_mode_scores and b_name in per_mode_scores:
            st = bootstrap_paired_delta(per_mode_scores[a_name], per_mode_scores[b_name], cluster_ids=cluster_ids, n_reps=n_reps)
            raw_stats[key] = st
            pvals[key] = float(st["p_value"])
        else:
            skipped.append(key)
    for k, adj_p in holm_adjust(pvals).items():
        raw_stats[k]["p_holm"] = adj_p

    retention = {}
    if "on" in per_mode_scores and "off" in per_mode_scores:
        for m, vec in per_mode_scores.items():
            if m not in ("on", "off"):
                retention[m] = conditional_gap_retention(vec, per_mode_scores["on"], per_mode_scores["off"], cluster_ids=cluster_ids, n_reps=n_reps)
    out = {
        "holm_family_size": len(pvals),
        "skipped_contrasts": skipped,
        "contrasts": raw_stats,
        "conditional_retention": retention,
    }
    sec = {
        f"{a}__minus__{b}": bootstrap_paired_delta(per_mode_scores[a], per_mode_scores[b], cluster_ids=cluster_ids, n_reps=n_reps)
        for a, b in SECONDARY_LEXICAL_CONTRASTS
        if a in per_mode_scores and b in per_mode_scores
    }
    if sec:
        out["secondary_lexical_contrasts"] = sec
    return out


def _compute_ratio_contrast_table(
    per_mode_nats: dict[str, list[float]],
    doc_bytes: list[int],
    cluster_ids: list[str] | None,
    n_reps: int,
) -> dict:
    """
    Compute byte-weighted ratio-of-sums BPB bootstrap contrasts, Holm-adjusted p-values, and retention.
    """
    raw_stats, pvals, skipped = {}, {}, []
    for a_name, b_name in PRIMARY_CONTRASTS:
        key = f"{a_name}__minus__{b_name}"
        if a_name in per_mode_nats and b_name in per_mode_nats:
            st = bootstrap_paired_ratio_delta(
                per_mode_nats[a_name], per_mode_nats[b_name], doc_bytes, cluster_ids=cluster_ids, n_reps=n_reps,
            )
            raw_stats[key] = st
            pvals[key] = float(st["p_value"])
        else:
            skipped.append(key)
    for k, adj_p in holm_adjust(pvals).items():
        raw_stats[k]["p_holm"] = adj_p

    retention = {}
    if "on" in per_mode_nats and "off" in per_mode_nats:
        for m, vec in per_mode_nats.items():
            if m not in ("on", "off"):
                retention[m] = conditional_gap_retention_ratio(
                    vec, per_mode_nats["on"], per_mode_nats["off"], doc_bytes, cluster_ids=cluster_ids, n_reps=n_reps,
                )
    out = {
        "holm_family_size": len(pvals),
        "skipped_contrasts": skipped,
        "contrasts": raw_stats,
        "conditional_retention": retention,
    }
    sec = {
        f"{a}__minus__{b}": bootstrap_paired_ratio_delta(
            per_mode_nats[a], per_mode_nats[b], doc_bytes, cluster_ids=cluster_ids, n_reps=n_reps,
        )
        for a, b in SECONDARY_LEXICAL_CONTRASTS
        if a in per_mode_nats and b in per_mode_nats
    }
    if sec:
        out["secondary_lexical_contrasts"] = sec
    return out


def _compute_auroc_contrast_table(
    per_mode_scores: dict[str, list[float]],
    labels: list[int],
    cluster_ids: list[str],
    n_reps: int,
) -> dict:
    """
    Compute paired cluster-bootstrap CIs and rank-transformed randomization p-values for WiC cosine AUROC.
    """
    y_arr = np.asarray(labels, dtype=np.int64)
    raw_stats, pvals, skipped = {}, {}, []
    for a_name, b_name in PRIMARY_CONTRASTS:
        key = f"{a_name}__minus__{b_name}"
        if a_name in per_mode_scores and b_name in per_mode_scores:
            st = paired_cluster_test_auroc(
                np.asarray(per_mode_scores[a_name], dtype=np.float64),
                np.asarray(per_mode_scores[b_name], dtype=np.float64),
                y_arr,
                cluster_ids,
                n_reps=n_reps,
            )
            raw_stats[key] = st
            pvals[key] = float(st["p_value"])
        else:
            skipped.append(key)
    for k, adj_p in holm_adjust(pvals).items():
        raw_stats[k]["p_holm"] = adj_p
    out = {
        "holm_family_size": len(pvals),
        "skipped_contrasts": skipped,
        "contrasts": raw_stats,
    }
    sec = {
        f"{a}__minus__{b}": paired_cluster_test_auroc(
            np.asarray(per_mode_scores[a], dtype=np.float64),
            np.asarray(per_mode_scores[b], dtype=np.float64),
            y_arr,
            cluster_ids,
            n_reps=n_reps,
        )
        for a, b in SECONDARY_LEXICAL_CONTRASTS
        if a in per_mode_scores and b in per_mode_scores
    }
    if sec:
        out["secondary_lexical_contrasts"] = sec
    return out


def _load_cached_per_item(per_item_dir: Path, modes: list[str]) -> dict[str, dict]:
    """
    Reload per-item score dictionaries for all completed modes in `per_item_dir`.
    """
    return {
        m: json.loads((per_item_dir / f"{m}.json").read_text(encoding="utf-8"))["per_item"]
        for m in modes
        if (per_item_dir / f"{m}.json").is_file()
    }


def _eval_shared_domains(args, mode: str, model, tokenizer, controller, domains: dict, use_matched: bool, brm_ref_counts: dict, mode_items: dict, dense_fw_nlls):
    """
    Evaluate all 7 BPB domains (511-byte UTF-8 boundary cut, untruncated `max_length=1024`) and surprisal stratification.
    """
    dom_summary, surprisal_strat = {}, None
    surp_modes = (
        "on", "brm_n4_int4", "brm_n4_postgate_int4_trained",
        "fixed_stride_n4_engram_int4", "fixed_stride_n4_engram_ffill_int4",
        "uniform_matched_n4", "uniform_matched_n4_ffill",
        "lexical_no_stopword_int4", "lexical_content_stride_n4_int4", "static_rarity_n4_int4",
    )
    first_tok_map: dict[str, list[int]] = {}
    for dname, dtexts in domains.items():
        qwen_texts = [truncate_utf8_char_boundary(t, 511) for t in dtexts]
        need_tok = (dname == "fineweb_en") and (mode in surp_modes)
        dres = score_qwen4_bpb_stream(
            model, tokenizer, controller, qwen_texts, batch_size=args.batch_size, max_length=1024,
            target_counts=brm_ref_counts.get(f"dom_{dname}") if use_matched else None,
            return_token_nlls=need_tok,
            strict_no_trunc=True,
        )
        if dname == "fineweb_en" and need_tok:
            tok_nlls = dres.pop("token_nlls")
            if mode == "on":
                dense_fw_nlls = tok_nlls
            elif dense_fw_nlls is not None:
                surprisal_strat = summarize_surprisal_stratification(dense_fw_nlls, tok_nlls)
        mode_items["lookup_counts"][f"dom_{dname}"] = dres.pop("doc_lookups")
        mode_items["per_item"][f"bpb_{dname}"] = dres.pop("doc_bpb")
        mode_items["per_item"][f"nats_{dname}"] = dres.pop("doc_nats")
        mode_items["per_item"][f"bytes_{dname}"] = dres.pop("doc_bytes")
        first_tok_map[dname] = dres.pop("first_tok_bytes")
        dres.pop("doc_tokens", None)
        dom_summary[dname] = dres
    mode_items["first_tok_bytes"] = first_tok_map
    return dom_summary, surprisal_strat, dense_fw_nlls


def _load_shared_datasets(args) -> tuple[dict, dict]:
    """
    Load all five Pass-A datasets and manifests respecting `--smoke` caps.
    """
    domains, dom_man = load_seven_stream_bpb_eval(Path(args.data_dir), docs_per_stream=16 if args.smoke else args.bpb_docs, seed=args.seed)
    hs_rows, hs_man = load_noisy_hellaswag_balanced(n_items=24 if args.smoke else args.hellaswag_n, seed=args.seed)
    arc_rows, arc_man = load_arc_challenge_full()
    xw_rows, xw_man = load_xwinograd_zh_audited()
    blimp_rows, blimp_man = load_blimp_audited(per_paradigm=2 if args.smoke else args.blimp_per_paradigm, seed=args.seed)
    if args.smoke:
        arc_rows, xw_rows = arc_rows[:24], xw_rows[:32]
    data = {
        "domains": domains,
        "hs_rows": hs_rows,
        "arc_rows": arc_rows,
        "xw_rows": xw_rows,
        "blimp_rows": blimp_rows,
    }
    manifests = {
        "domains": dom_man,
        "noisy_hellaswag": hs_man,
        "arc_challenge": arc_man,
        "xwinograd_zh": xw_man,
        "blimp": blimp_man,
    }
    return data, manifests


def _eval_shared_downstream(args, model, tokenizer, controller, data: dict, perts: tuple[str, ...], use_matched: bool, brm_ref_counts: dict, mode_items: dict) -> tuple[dict, dict, dict, dict]:
    """
    Evaluate Noisy HellaSwag, ARC-C, XWinograd-ZH, and BLiMP for one Qwen4 mode.
    """
    hs_res = {}
    for key_name, pert in (("clean", None), *[(p, p) for p in perts]):
        pr = eval_qwen4_mc_acc_norm(
            model, tokenizer, controller, data["hs_rows"], "ctx_clean", batch_size=args.batch_size, max_length=1536,
            pert_key=pert, target_counts=brm_ref_counts.get(f"hs_{key_name}") if use_matched else None,
        )
        mode_items["lookup_counts"][f"hs_{key_name}"] = pr.pop("seq_lookups")
        mode_items["per_item"][f"hs_{key_name}"] = pr.pop("per_item_correct")
        hs_res[key_name] = pr

    arc = eval_qwen4_mc_acc_norm(
        model, tokenizer, controller, data["arc_rows"], "ctx", batch_size=args.batch_size, max_length=768,
        target_counts=brm_ref_counts.get("arc") if use_matched else None,
    )
    mode_items["lookup_counts"]["arc"] = arc.pop("seq_lookups")
    mode_items["per_item"]["arc"] = arc.pop("per_item_correct")

    xw = eval_qwen4_xwinograd_zh(
        model, tokenizer, controller, data["xw_rows"], batch_size=args.batch_size, max_length=512,
        target_counts=brm_ref_counts.get("xw") if use_matched else None,
    )
    mode_items["lookup_counts"]["xw"] = xw.pop("seq_lookups")
    mode_items["per_item"]["xw_all"] = xw.pop("per_item_correct_all")
    cmask = xw.pop("clean_mask")
    mode_items["per_item"]["xw_clean"] = [h for h, ok in zip(mode_items["per_item"]["xw_all"], cmask) if ok]

    blimp = eval_qwen4_blimp(
        model, tokenizer, controller, data["blimp_rows"], batch_size=args.batch_size * 2, max_length=128,
        target_counts=brm_ref_counts.get("blimp") if use_matched else None,
    )
    mode_items["lookup_counts"]["blimp"] = blimp.pop("seq_lookups")
    mode_items["per_item"]["blimp_all"] = blimp.pop("per_item_correct")
    emask = blimp.pop("equal_tok_and_byte_mask")
    mode_items["per_item"]["blimp_eq"] = [h for h, ok in zip(mode_items["per_item"]["blimp_all"], emask) if ok]
    return hs_res, arc, xw, blimp


def _eval_shared_one_mode(
    args,
    mode: str,
    model,
    tokenizer,
    controller: Qwen4ExtendedEngramController,
    data: dict,
    perts: tuple[str, ...],
    brm_ref_counts: dict[str, list[int]],
    dense_fw_nlls: list[np.ndarray] | None,
) -> tuple[dict, dict, list[np.ndarray] | None]:
    """
    Evaluate one Qwen4 mode across 7-stream BPB, Noisy HellaSwag, ARC-C, XWinograd-ZH, and BLiMP.
    """
    t0 = time.time()
    use_matched = mode.startswith(("uniform_matched_", "uniform_isocount_oracle_"))
    if use_matched:
        assert brm_ref_counts, "uniform_matched/isocount_oracle requires brm_n4_int4 lookup counts; run brm_n4_int4 first"

    mode_items: dict = {"lookup_counts": {}, "per_item": {}}
    dom_summary, surprisal_strat, dense_fw_nlls = _eval_shared_domains(
        args, mode, model, tokenizer, controller, data["domains"], use_matched, brm_ref_counts, mode_items, dense_fw_nlls,
    )
    hs_res, arc, xw, blimp = _eval_shared_downstream(
        args, model, tokenizer, controller, data, perts, use_matched, brm_ref_counts, mode_items,
    )
    summary = {
        "domains": dom_summary,
        "hellaswag": hs_res,
        "arc_challenge": arc,
        "xwinograd_zh": xw,
        "blimp": blimp,
        "surprisal_stratification": surprisal_strat,
        "elapsed_seconds": float(time.time() - t0),
    }
    return summary, mode_items, dense_fw_nlls


def _save_dense_fw_nlls(path: Path, nlls: list[np.ndarray]) -> None:
    """
    Save per-document FineWeb-Edu token NLL arrays for resume-safe surprisal stratification.
    """
    np.savez(path, **{f"d{i}": arr for i, arr in enumerate(nlls)})


def _load_dense_fw_nlls(path: Path) -> list[np.ndarray] | None:
    """
    Reload cached FineWeb-Edu dense token NLL arrays when present.
    """
    if not path.is_file():
        return None
    with np.load(path) as data:
        return [data[f"d{i}"] for i in range(len(data.files))]


def _load_verified_brm_ref_counts(per_item_dir: Path, pass_stamp: dict, ckpt_dir: Path, resume: bool) -> dict:
    """
    Reload cached `brm_n4_int4` lookup counts only when `--resume yes` and its stamp + checkpoint SHA match.
    """
    if not resume:
        return {}
    brm_path = per_item_dir / "brm_n4_int4.json"
    brm_stamp = {**pass_stamp, "ckpt_sha256": _mode_ckpt_sha256("brm_n4_int4", ckpt_dir)}
    if not _mode_item_cache_matches(brm_path, brm_stamp):
        return {}
    return json.loads(brm_path.read_text(encoding="utf-8")).get("lookup_counts", {})


def _build_shared_bootstrap_stats(
    per_item_dir: Path,
    modes: list[str],
    domain_names: list[str],
    n_reps: int,
    blimp_rows: list[dict] | None = None,
    tokenizer=None,
) -> dict:
    """
    Compute equal-weight task contrasts (67-paradigm clustered on BLiMP) and ratio-of-sums BPB contrasts for Pass A.
    """
    cached = _load_cached_per_item(per_item_dir, modes)
    blimp_all_cids = [r["paradigm"] for r in blimp_rows] if blimp_rows else None
    blimp_eq_cids = None
    if blimp_rows and tokenizer is not None:
        blimp_eq_cids = [
            r["paradigm"]
            for r in blimp_rows
            if r["equal_byte_len"]
            and len(tokenizer.encode(BLIMP_QWEN4_PREFIX + r["sentence_good"], add_special_tokens=False))
            == len(tokenizer.encode(BLIMP_QWEN4_PREFIX + r["sentence_bad"], add_special_tokens=False))
        ]
    mean_keys = ("hs_clean", *(f"hs_{p}" for p in NOISY_PERTURBATIONS), "arc", "xw_clean", "xw_all", "blimp_all", "blimp_eq")
    cluster_map = {"blimp_all": blimp_all_cids, "blimp_eq": blimp_eq_cids}
    boot_stats = {
        tk: _compute_contrast_table(
            {m: v[tk] for m, v in cached.items() if tk in v and v[tk]},
            cluster_ids=cluster_map.get(tk),
            n_reps=n_reps,
        )
        for tk in mean_keys
        if any(tk in v for v in cached.values())
    }
    if any("blimp_all" in v and v["blimp_all"] for v in cached.values()):
        boot_stats["blimp_all_item_level"] = _compute_contrast_table(
            {m: v["blimp_all"] for m, v in cached.items() if "blimp_all" in v and v["blimp_all"]},
            cluster_ids=None,
            n_reps=n_reps,
        )
    for dname in domain_names:
        n_key, b_key = f"nats_{dname}", f"bytes_{dname}"
        nats_by_mode = {m: v[n_key] for m, v in cached.items() if n_key in v and v[n_key]}
        ref_bytes = next((v[b_key] for v in cached.values() if b_key in v and v[b_key]), None)
        if nats_by_mode and ref_bytes is not None:
            boot_stats[f"bpb_{dname}"] = _compute_ratio_contrast_table(nats_by_mode, ref_bytes, cluster_ids=None, n_reps=n_reps)
    return boot_stats


def _eval_unseen_script_iso_rate_controls(
    args,
    model,
    tokenizer,
    controller: Qwen4ExtendedEngramController,
    ple_snap: dict[str, torch.Tensor],
    ple_dev: torch.device,
    domains: dict[str, list[str]],
    state: dict,
    per_item_dir: Path,
) -> dict:
    """
    Evaluate strictly causal iso-rate `causal_stride` controls matched to `brm_n4_int4`'s realized unseen-script rates.
    """
    brm_item_path, ckpt_path = per_item_dir / "brm_n4_int4.json", Path(args.ckpt_dir) / "brm_n4_int4.pt"
    if "brm_n4_int4" not in state.get("modes", {}) or not brm_item_path.is_file() or not ckpt_path.is_file():
        return {}
    brm_items = json.loads(brm_item_path.read_text(encoding="utf-8")).get("per_item", {})
    _, ple_proj, _ = load_brm_checkpoint(ckpt_path, int(controller.ple.hidden_size), ple_dev)
    restore_engram_projections(controller.ple, ple_proj if ple_proj is not None else ple_snap)
    controller.official_router, controller.force_dense, controller.forced_lookup_mask = None, False, None

    out: dict[str, dict] = {}
    n_reps = 1000 if args.smoke else args.n_reps
    for dname in UNSEEN_ISO_STREAMS:
        if dname not in domains or dname not in state["modes"]["brm_n4_int4"]["domains"]:
            continue
        target_rate = float(state["modes"]["brm_n4_int4"]["domains"][dname]["realized_lookup_rate"])
        controller.spec = ModeSpec(f"causal_stride_iso_{dname}", "causal_stride", "ffill", 4, 0.0, target_rate, "pre", adapt_ple=True)
        qwen_texts = [truncate_utf8_char_boundary(t, 511) for t in domains[dname]]
        dres = score_qwen4_bpb_stream(model, tokenizer, controller, qwen_texts, batch_size=args.batch_size, max_length=1024, strict_no_trunc=True)
        iso_nats, iso_bytes = dres.pop("doc_nats"), dres.pop("doc_bytes")
        for drop_k in ("doc_bpb", "doc_lookups", "doc_tokens", "first_tok_bytes"):
            dres.pop(drop_k, None)
        brm_nats = brm_items.get(f"nats_{dname}")
        delta_ci = bootstrap_paired_ratio_delta(brm_nats, iso_nats, iso_bytes, n_reps=n_reps) if (brm_nats and len(brm_nats) == len(iso_nats)) else None
        out[dname] = {
            "target_brm_rate": target_rate,
            "brm_n4_int4_bpb": float(state["modes"]["brm_n4_int4"]["domains"][dname]["bpb"]),
            "causal_stride_iso": dres,
            "brm_minus_iso_stride": delta_ci,
        }
    restore_engram_projections(controller.ple, ple_snap)
    return out


_QWEN_BPB_PROTOCOL = {
    "prefix_policy": "utf8_char_boundary_le_511_bytes_untruncated_bpe",
    "max_length": 1024,
    "bos_asymmetry_note": (
        "Qwen scores tokens 1..L-1 conditioned on first token 0 (byte-level BPE first-token byte count k_i "
        "excluded from scored bytes); BLT scores bytes 0..nb-1 conditioned on BOS."
    ),
}


def _persist_shared_mode_artifacts(
    args,
    mode: str,
    summary: dict,
    mode_items: dict,
    dense_fw_nlls: list[np.ndarray] | None,
    nll_cache_path: Path,
    item_file: Path,
    out_path: Path,
    state: dict,
) -> None:
    """
    Save per-mode Pass-A outputs, dense NLL cache, first-token byte map, and incremental state JSON.
    """
    if mode == "on":
        if dense_fw_nlls is not None:
            _save_dense_fw_nlls(nll_cache_path, dense_fw_nlls)
        _save_json_atomic(Path(args.out_dir) / "qwen_first_tok_bytes.json", {"model_id": args.model_id, "first_tok_bytes": mode_items.get("first_tok_bytes", {})})
    _save_json_atomic(item_file, mode_items)
    state["modes"][mode] = summary
    _save_json_atomic(out_path, state)
    print(f"[shared] {mode}: EN={summary['domains']['fineweb_en']['bpb']:.3f} HS={summary['hellaswag']['clean']['accuracy']:.3f} ARC={summary['arc_challenge']['accuracy']:.3f} XW483={summary['xwinograd_zh']['accuracy_clean_483']:.3f} BLiMP={summary['blimp']['accuracy_all']:.3f}", flush=True)


def _run_shared_pass(args, model, tokenizer, controller, ple_snap, ple_dev, runtime_env: dict) -> dict:
    """
    Run Pass A: 7-stream BPB (+ surprisal stratification), Noisy HellaSwag, ARC-C, XWinograd-ZH, BLiMP.
    """
    out_path, per_item_dir = Path(args.out_dir) / "qwen4_acl_pass_shared.json", Path(args.out_dir) / "per_item" / "shared"
    per_item_dir.mkdir(parents=True, exist_ok=True)
    data, manifests = _load_shared_datasets(args)
    manifests["bpb_protocol"] = dict(_QWEN_BPB_PROTOCOL)
    pass_stamp = {
        "model_id": args.model_id, "pass": "shared", "smoke": bool(args.smoke),
        "dataset_sha256": json_sha256(manifests), "transformers_git_sha": runtime_env["transformers_git_sha"],
    }
    state = validate_or_init_resume_state(out_path, args.resume, args.model_id, pass_stamp, lambda: {"modes": {}})
    state["manifests"], state["runtime_env"] = manifests, runtime_env
    modes = [m.strip() for m in args.modes.split(",") if m.strip()] if args.modes else list(SMOKE_MODES if args.smoke else QWEN4_SHARED_MODES)
    _ensure_lexical_state_if_needed(modes, args, tokenizer, controller, state)
    _ensure_gaterq_calibration_if_needed(modes, args, model, tokenizer, controller, ple_snap, state)
    perts = ("drop", "antspeak") if args.smoke else NOISY_PERTURBATIONS

    nll_cache_path = per_item_dir / "on_fw_tok_nlls.npz"
    dense_fw_nlls = _load_dense_fw_nlls(nll_cache_path) if args.resume else None
    brm_ref_counts = _load_verified_brm_ref_counts(per_item_dir, pass_stamp, Path(args.ckpt_dir), args.resume)

    for mode in modes:
        item_file = per_item_dir / f"{mode}.json"
        mode_stamp = _build_mode_stamp(pass_stamp, mode, Path(args.ckpt_dir), controller)
        if args.resume and mode in state["modes"] and _mode_item_cache_matches(item_file, mode_stamp):
            if mode != "on" or dense_fw_nlls is not None:
                continue
        _configure_qwen4_mode(mode, controller, ple_snap, Path(args.ckpt_dir), ple_dev)
        summary, mode_items, dense_fw_nlls = _eval_shared_one_mode(args, mode, model, tokenizer, controller, data, perts, brm_ref_counts, dense_fw_nlls)
        mode_items["resume_stamp"] = mode_stamp
        if mode == "brm_n4_int4":
            brm_ref_counts = mode_items["lookup_counts"]
        _persist_shared_mode_artifacts(args, mode, summary, mode_items, dense_fw_nlls, nll_cache_path, item_file, out_path, state)
        _release_gpu_memory()

    state["unseen_script_iso_rate_controls"] = _eval_unseen_script_iso_rate_controls(
        args, model, tokenizer, controller, ple_snap, ple_dev, data["domains"], state, per_item_dir,
    )
    state["bootstrap_stats"] = _build_shared_bootstrap_stats(
        per_item_dir, list(state["modes"]), list(data["domains"]), 1000 if args.smoke else args.n_reps,
        blimp_rows=data["blimp_rows"], tokenizer=tokenizer,
    )
    _save_json_atomic(out_path, state)
    mirror_output_dir(out_path.parent)
    return state


def _eval_axis_one_mode(args, mode: str, model, tokenizer, controller, demos, popqa_rows, mmlu_rows, race_rows, brm_ref_counts) -> tuple[dict, dict]:
    """
    Evaluate one Qwen4 mode across PopQA 15-shot EM, MMLU-Redux 2.0, and RACE-High.
    """
    t0 = time.time()
    use_matched = mode.startswith(("uniform_matched_", "uniform_isocount_oracle_"))
    if use_matched:
        assert brm_ref_counts, "uniform_matched/isocount_oracle requires brm_n4_int4 lookup counts; run brm_n4_int4 first"
    mode_items: dict = {"lookup_counts": {}, "per_item": {}}

    pop = eval_qwen4_popqa_15shot(
        model, tokenizer, controller, demos, popqa_rows, batch_size=max(2, args.batch_size // 2), max_new_tokens=12,
        target_counts=brm_ref_counts.get("popqa") if use_matched else None,
        target_decode_counts=brm_ref_counts.get("popqa_decode") if use_matched else None,
        target_decode_steps=brm_ref_counts.get("popqa_decode_steps") if use_matched else None,
    )
    mode_items["lookup_counts"]["popqa"] = pop.pop("seq_lookups")
    mode_items["lookup_counts"]["popqa_decode"] = pop.pop("decode_lookups")
    mode_items["lookup_counts"]["popqa_decode_steps"] = pop.pop("decode_steps")
    mode_items["per_item"]["popqa_strict_em"] = pop.pop("per_item_strict_em")
    mode_items["per_item"]["popqa_first_line"] = pop.pop("per_item_first_line")
    mode_items["popqa_generations"] = pop.pop("generations")

    mmlu = eval_qwen4_single_token_mc(
        model, tokenizer, controller, mmlu_rows, max_length=4096,
        batch_size=args.long_batch_size, token_budget=args.token_budget,
        target_counts=brm_ref_counts.get("mmlu") if use_matched else None,
    )
    mode_items["lookup_counts"]["mmlu"] = mmlu.pop("seq_lookups")
    mode_items["per_item"]["mmlu_redux"] = mmlu.pop("per_item_correct")
    mmlu.pop("per_item_pred", None)

    race = eval_qwen4_single_token_mc(
        model, tokenizer, controller, race_rows, max_length=2048,
        batch_size=args.long_batch_size, token_budget=args.token_budget,
        target_counts=brm_ref_counts.get("race") if use_matched else None,
    )
    mode_items["lookup_counts"]["race"] = race.pop("seq_lookups")
    mode_items["per_item"]["race_high"] = race.pop("per_item_correct")
    race.pop("per_item_pred", None)
    return {"popqa": pop, "mmlu_redux": mmlu, "race_high": race, "elapsed_seconds": float(time.time() - t0)}, mode_items


def _run_axis_pass(args, model, tokenizer, controller, ple_snap, ple_dev, runtime_env: dict) -> dict:
    """
    Run Pass B (Qwen4 Engram sensitivity axis): PopQA 15s EM, MMLU-Redux 2.0, and RACE-High.
    """
    out_path = Path(args.out_dir) / "qwen4_acl_pass_axis.json"
    per_item_dir = Path(args.out_dir) / "per_item" / "axis"
    per_item_dir.mkdir(parents=True, exist_ok=True)

    demos, popqa_rows, popqa_man = load_popqa_stratified_1600(per_quartile=4 if args.smoke else 400, seed=args.seed)
    mmlu_rows, mmlu_man = load_mmlu_redux_clean()
    race_rows, race_man = load_race_high_full()
    if args.smoke:
        mmlu_rows, race_rows = mmlu_rows[:100], race_rows[:100]

    manifests = {"popqa": popqa_man, "mmlu_redux": mmlu_man, "race_high": race_man}
    pass_stamp = {
        "model_id": args.model_id, "pass": "axis", "smoke": bool(args.smoke),
        "dataset_sha256": json_sha256(manifests), "transformers_git_sha": runtime_env["transformers_git_sha"],
    }
    state = validate_or_init_resume_state(out_path, args.resume, args.model_id, pass_stamp, lambda: {"modes": {}})
    state["manifests"], state["runtime_env"] = manifests, runtime_env
    modes = [m.strip() for m in args.modes.split(",") if m.strip()] if args.modes else list(SMOKE_MODES if args.smoke else QWEN4_AXIS_MODES)
    _ensure_lexical_state_if_needed(modes, args, tokenizer, controller, state)
    _ensure_gaterq_calibration_if_needed(modes, args, model, tokenizer, controller, ple_snap, state)
    brm_ref_counts = _load_verified_brm_ref_counts(per_item_dir, pass_stamp, Path(args.ckpt_dir), args.resume)

    for mode in modes:
        item_file = per_item_dir / f"{mode}.json"
        mode_stamp = _build_mode_stamp(pass_stamp, mode, Path(args.ckpt_dir), controller)
        if args.resume and mode in state["modes"] and _mode_item_cache_matches(item_file, mode_stamp):
            continue
        _configure_qwen4_mode(mode, controller, ple_snap, Path(args.ckpt_dir), ple_dev)
        summary, mode_items = _eval_axis_one_mode(args, mode, model, tokenizer, controller, demos, popqa_rows, mmlu_rows, race_rows, brm_ref_counts)
        mode_items["resume_stamp"] = mode_stamp
        if mode == "brm_n4_int4":
            brm_ref_counts = mode_items["lookup_counts"]
        _save_json_atomic(item_file, mode_items)
        state["modes"][mode] = summary
        _save_json_atomic(out_path, state)
        print(f"[axis] {mode}: PopQA_EM={summary['popqa']['strict_alias_em']:.3f} MMLU={summary['mmlu_redux']['accuracy_micro']:.3f} ({summary['mmlu_redux']['tokens_per_sec']:.0f} tok/s) RACE={summary['race_high']['accuracy_micro']:.3f}", flush=True)
        _release_gpu_memory()

    cached = _load_cached_per_item(per_item_dir, list(state["modes"]))
    n_reps = 1000 if args.smoke else args.n_reps
    clusters = {"popqa_strict_em": None, "popqa_first_line": None, "mmlu_redux": [r["cluster_id"] for r in mmlu_rows], "race_high": [r["cluster_id"] for r in race_rows]}
    state["bootstrap_stats"] = {
        k: _compute_contrast_table({m: v[k] for m, v in cached.items() if k in v}, cluster_ids=cids, n_reps=n_reps)
        for k, cids in clusters.items() if any(k in v for v in cached.values())
    }
    _save_json_atomic(out_path, state)
    mirror_output_dir(out_path.parent)
    return state


def _eval_repr_one_mode(args, model, tokenizer, controller, collector, data: dict) -> tuple[dict, dict]:
    """
    Evaluate one Qwen4 mode across Few-NERD 4,000, WiC train->val, multi-script official FLORES, and optional PAWS.
    """
    t0 = time.time()
    mode_items: dict = {"per_item": {}}

    fn = eval_qwen4_few_nerd(model, tokenizer, controller, collector, data["fn_rows"], batch_size=args.batch_size * 2)
    for pname in ("final", "mean"):
        for lay_k, ld in fn["pools"][pname].items():
            mode_items["per_item"][f"fewnerd_{pname}_{lay_k}_knn1"] = ld.pop("per_item_knn1")
            mode_items["per_item"][f"fewnerd_{pname}_{lay_k}_probe"] = ld.pop("per_item_probe")

    wic = eval_qwen4_wic_train_val(model, tokenizer, controller, collector, data["wic_tr"], data["wic_va"], batch_size=args.batch_size * 2)
    for lay_k, ld in wic["layers"].items():
        mode_items["per_item"][f"wic_{lay_k}_cos"] = ld.pop("per_item_cos")
        mode_items["per_item"][f"wic_{lay_k}_probe"] = ld.pop("per_item_probe_correct")

    flores = eval_qwen4_flores_multilang(model, tokenizer, controller, collector, data["flores_texts"], batch_size=args.batch_size * 2)
    for pair_k, pdict in flores["pairs"].items():
        for lay_k, ld in pdict.items():
            mode_items["per_item"][f"flores_{pair_k}_{lay_k}_r1"] = ld.pop("per_item_raw_r1")
            mode_items["per_item"][f"flores_{pair_k}_{lay_k}_mknn"] = ld.pop("per_item_mknn")

    paws = None
    if args.include_paws:
        paws = eval_qwen4_paws_train_val(model, tokenizer, controller, collector, data["paws_tr"], data["paws_va"], batch_size=args.batch_size * 2)
        for lay_k, ld in paws["layers"].items():
            mode_items["per_item"][f"paws_{lay_k}_probe"] = ld.pop("per_item_correct")
    return {
        "few_nerd": fn,
        "wic": wic,
        "flores": flores,
        "paws": paws,
        "elapsed_seconds": float(time.time() - t0),
    }, mode_items


def _load_repr_datasets(args) -> tuple[dict, dict, list[str]]:
    """
    Load Pass-C representation datasets (Few-NERD, WiC train->val, official FLORES, optional PAWS).
    """
    fn_rows, fn_man = load_few_nerd_unique_4000(per_type=8 if args.smoke else 500, seed=args.seed)
    wic_tr, wic_va, wic_man = load_wic_train_val()
    flores_texts, flores_clusters, flores_man = load_flores_official_multilang(Path(args.data_dir) / "flores_cache")
    if args.smoke:
        wic_tr, wic_va = wic_tr[:64], wic_va[:64]
        flores_texts = {k: v[:32] for k, v in flores_texts.items()}
        flores_clusters = flores_clusters[:32]

    paws_tr, paws_va, paws_man = load_paws_train_val(max_train=64 if args.smoke else 5000, seed=args.seed) if args.include_paws else ([], [], {})
    if args.include_paws and args.smoke:
        paws_va = paws_va[:64]

    data = {
        "fn_rows": fn_rows,
        "wic_tr": wic_tr,
        "wic_va": wic_va,
        "flores_texts": flores_texts,
        "paws_tr": paws_tr,
        "paws_va": paws_va,
    }
    manifests = {"few_nerd": fn_man, "wic": wic_man, "flores": flores_man, "paws": paws_man}
    return data, manifests, flores_clusters


def resolve_qwen_repr_layers(repr_layers_arg: str, num_hidden_layers: int) -> tuple[int, ...]:
    """
    Resolve Pass-C decoder tap indices (`2,12,20,28` on 40L Qwen4; `2,14,24,34` on 48L Qwen3.8).
    """
    if repr_layers_arg and repr_layers_arg != "auto":
        parsed = tuple(int(x.strip()) for x in repr_layers_arg.split(",") if x.strip())
        assert len(parsed) >= 1, f"invalid --repr-layers: {repr_layers_arg!r}"
        return parsed
    return QWEN38_FIXED_LAYERS if int(num_hidden_layers) >= 48 else QWEN4_FIXED_LAYERS


def mid_depth_layer_key(repr_layers: tuple[int, ...]) -> str:
    """
    Return the mid-depth layer label for bootstrap summaries (`L20` on Qwen4, `L24` on Qwen3.8).
    """
    return f"L{int(repr_layers[len(repr_layers) // 2])}"


def build_repr_bootstrap_specs(
    mid_key: str,
    data: dict,
    flores_clusters: list[str],
    include_paws: bool,
) -> list[tuple[str, list[str] | None]]:
    """
    Build Pass-C per-item bootstrap keys and cluster IDs parameterized by `mid_key` (`L20` or `L24`).
    """
    specs: list[tuple[str, list[str] | None]] = [
        (f"fewnerd_final_{mid_key}_knn1", [r["sentence_id"] for r in data["fn_rows"]]),
        (f"fewnerd_final_{mid_key}_probe", [r["sentence_id"] for r in data["fn_rows"]]),
        (f"wic_{mid_key}_probe", [r["cluster_id"] for r in data["wic_va"]]),
        (f"flores_eng_Latn__cmn_Hans_{mid_key}_r1", flores_clusters),
        (f"flores_eng_Latn__tur_Latn_{mid_key}_r1", flores_clusters),
        (f"flores_eng_Latn__arb_Arab_{mid_key}_r1", flores_clusters),
        (f"flores_eng_Latn__hin_Deva_{mid_key}_r1", flores_clusters),
    ]
    if include_paws:
        specs.append((f"paws_{mid_key}_probe", [r["cluster_id"] for r in data["paws_va"]]))
    return specs


def _build_repr_bootstrap_stats(
    per_item_dir: Path,
    modes: list[str],
    mid_key: str,
    data: dict,
    flores_clusters: list[str],
    include_paws: bool,
    n_reps: int,
) -> dict:
    """
    Compute Pass-C paired cluster-bootstrap contrasts including primary unsupervised WiC cosine AUROC.
    """
    cached = _load_cached_per_item(per_item_dir, modes)
    c_specs = build_repr_bootstrap_specs(mid_key, data, flores_clusters, include_paws)
    boot_stats = {
        k: _compute_contrast_table({m: v[k] for m, v in cached.items() if k in v}, cluster_ids=cids, n_reps=n_reps)
        for k, cids in c_specs
        if any(k in v for v in cached.values())
    }
    wic_cos_key = f"wic_{mid_key}_cos"
    wic_cos_by_mode = {m: v[wic_cos_key] for m, v in cached.items() if wic_cos_key in v}
    if wic_cos_by_mode:
        boot_stats[f"{wic_cos_key}_auroc"] = _compute_auroc_contrast_table(
            wic_cos_by_mode,
            labels=[int(r["label"]) for r in data["wic_va"]],
            cluster_ids=[r["cluster_id"] for r in data["wic_va"]],
            n_reps=n_reps,
        )
    return boot_stats


def _eval_repr_depth_geometry_and_stability(
    args,
    model,
    tokenizer,
    controller: Qwen4ExtendedEngramController,
    ple_snap: dict[str, torch.Tensor],
    ple_dev: torch.device,
    modes: list[str],
) -> dict[str, dict]:
    """
    Evaluate all-layer depth geometry, Layer-20 drift vs. `on`, and 5-corruption orthographic stability on balanced Noisy HellaSwag.
    """
    geom_modes = [m for m in QWEN4_DEPTH_GEOM_MODES if m in modes]
    if "on" not in geom_modes:
        return {}
    n_rows = 16 if args.smoke else 150
    hs_rows, _ = load_noisy_hellaswag_balanced(n_items=n_rows, seed=args.seed)
    perts = ("drop", "antspeak") if args.smoke else NOISY_PERTURBATIONS
    results: dict[str, dict] = {}
    clean_ref: list[np.ndarray] | None = None
    for mode in geom_modes:
        _configure_qwen4_mode(mode, controller, ple_snap, Path(args.ckpt_dir), ple_dev)
        summary, clean_layers = eval_qwen4_depth_geometry_and_stability(
            model,
            tokenizer,
            controller,
            hs_rows,
            perts,
            clean_ref_layers=None if mode == "on" else clean_ref,
            batch_size=args.batch_size * 2,
        )
        if mode == "on":
            clean_ref = clean_layers
        results[mode] = summary
        print(
            f"[repr-geom] {mode}: L20_drift={summary['l20_drift_vs_on']:.4f} "
            f"L20_aniso={summary['l20_anisotropy']:.3f} L20_5corr={summary['l20_5corr_cos_mean']:.4f}",
            flush=True,
        )
    restore_engram_projections(controller.ple, ple_snap)
    return results


def _run_repr_pass(args, model, tokenizer, controller, ple_snap, ple_dev, runtime_env: dict) -> dict:
    """
    Run Pass C (Qwen4 representations): Few-NERD 4,000, WiC train->val, official FLORES, depth geometry, optional PAWS.
    """
    out_path = Path(args.out_dir) / "qwen4_acl_pass_repr.json"
    per_item_dir = Path(args.out_dir) / "per_item" / "repr"
    per_item_dir.mkdir(parents=True, exist_ok=True)

    data, manifests, flores_clusters = _load_repr_datasets(args)
    num_layers = int(getattr(getattr(model.config, "text_config", model.config), "num_hidden_layers", 40))
    repr_layers = resolve_qwen_repr_layers(args.repr_layers, num_layers)
    mid_key = mid_depth_layer_key(repr_layers)
    pass_stamp = {
        "model_id": args.model_id, "pass": "repr", "smoke": bool(args.smoke),
        "repr_layers": list(repr_layers), "include_paws": bool(args.include_paws),
        "dataset_sha256": json_sha256(manifests), "transformers_git_sha": runtime_env["transformers_git_sha"],
    }
    state = validate_or_init_resume_state(out_path, args.resume, args.model_id, pass_stamp, lambda: {"modes": {}})
    state.update({"manifests": manifests, "runtime_env": runtime_env, "repr_layers": list(repr_layers), "primary_repr_layer": mid_key})
    raw_modes = [m.strip() for m in args.modes.split(",") if m.strip()] if args.modes else list(SMOKE_MODES if args.smoke else QWEN4_REPR_MODES)
    modes = [m for m in raw_modes if not m.startswith(("uniform_matched_", "uniform_isocount_oracle_"))]
    _ensure_lexical_state_if_needed(modes, args, tokenizer, controller, state)
    _ensure_gaterq_calibration_if_needed(modes, args, model, tokenizer, controller, ple_snap, state)

    collector = Qwen4FormMeaningCollector(model, decoder_layers=repr_layers)
    try:
        for mode in modes:
            item_file = per_item_dir / f"{mode}.json"
            mode_stamp = _build_mode_stamp(pass_stamp, mode, Path(args.ckpt_dir), controller)
            if args.resume and mode in state["modes"] and _mode_item_cache_matches(item_file, mode_stamp):
                continue
            _configure_qwen4_mode(mode, controller, ple_snap, Path(args.ckpt_dir), ple_dev)
            summary, mode_items = _eval_repr_one_mode(args, model, tokenizer, controller, collector, data)
            mode_items["resume_stamp"] = mode_stamp
            _save_json_atomic(item_file, mode_items)
            state["modes"][mode] = summary
            _save_json_atomic(out_path, state)
            print(f"[repr] {mode}: FewNERD_{mid_key}={summary['few_nerd']['pools']['final'][mid_key]['knn1_purity']:.3f} WiC_{mid_key}_AUC={summary['wic']['layers'][mid_key]['unsupervised_cos_auroc']:.3f} FLORES_ZH_{mid_key}={summary['flores']['pairs']['eng_Latn__cmn_Hans'][mid_key]['raw_r1_sym']:.3f}", flush=True)
            _release_gpu_memory()
    finally:
        collector.close()

    if not args.resume or not state.get("depth_geometry_and_stability"):
        state["depth_geometry_and_stability"] = _eval_repr_depth_geometry_and_stability(
            args, model, tokenizer, controller, ple_snap, ple_dev, list(state["modes"]),
        )
    state["bootstrap_stats"] = _build_repr_bootstrap_stats(
        per_item_dir, list(state["modes"]), mid_key, data, flores_clusters, args.include_paws, 1000 if args.smoke else args.n_reps,
    )
    _save_json_atomic(out_path, state)
    mirror_output_dir(out_path.parent)
    return state


def _parse_ruler_lengths(raw: str, smoke: bool) -> tuple[int, ...]:
    """
    Parse comma-separated Pass-D RULER context lengths, applying compact smoke defaults when `--smoke yes`.
    """
    if smoke:
        return (512, 1024)
    return tuple(int(x.strip()) for x in raw.split(",") if x.strip())


def _eval_ruler_one_mode(args, mode: str, model, tokenizer, controller, ruler_by_len: dict[int, list[dict]], brm_ref_counts: dict) -> tuple[dict, dict]:
    """
    Evaluate one mode across all Pass-D RULER MQ-NIAH context lengths with KV-cached stepwise BRM.
    """
    use_matched = mode.startswith(("uniform_matched_", "uniform_isocount_oracle_"))
    if use_matched:
        assert brm_ref_counts, "uniform_matched/isocount_oracle requires brm_n4_int4 lookup counts; run brm_n4_int4 first"

    bsz_map = {
        4096: min(args.long_batch_size, 4),
        8192: min(max(1, args.long_batch_size // 2), 2),
        16384: 1,
    }
    dec_targets = {str(k): brm_ref_counts[f"{k}_decode"] for k in ruler_by_len if f"{k}_decode" in brm_ref_counts} if use_matched else None
    dec_steps = {str(k): brm_ref_counts[f"{k}_decode_steps"] for k in ruler_by_len if f"{k}_decode_steps" in brm_ref_counts} if use_matched else None
    raw = score_ruler_mq_niah(
        model=model,
        controller=controller,
        tokenizer=tokenizer,
        ruler_by_len=ruler_by_len,
        batch_sizes=bsz_map,
        max_new_tokens=RULER_TOKENS_TO_GENERATE,
        target_counts_by_len=brm_ref_counts if use_matched else None,
        target_decode_by_len=dec_targets or None,
        target_decode_steps_by_len=dec_steps or None,
    )
    mode_items: dict = {"lookup_counts": {}, "per_item": {}, "generations": {}}
    for key, entry in raw.items():
        if key == "macro_avg":
            mode_items["per_item"]["ruler_recall_macro"] = entry.pop("per_item_recall")
            mode_items["per_item"]["ruler_strict_em_macro"] = entry.pop("per_item_strict_em")
            continue
        mode_items["lookup_counts"][key] = entry.pop("seq_lookups")
        mode_items["lookup_counts"][f"{key}_decode"] = entry.pop("decode_lookups")
        mode_items["lookup_counts"][f"{key}_decode_steps"] = entry.pop("decode_steps")
        mode_items["per_item"][f"ruler_recall_{key}"] = entry.pop("per_item_recall")
        mode_items["per_item"][f"ruler_strict_em_{key}"] = entry.pop("per_item_strict_em")
        mode_items["generations"][key] = entry.pop("generations")
    return raw, mode_items


def _run_ruler_pass(args, model, tokenizer, controller, ple_snap, ple_dev, runtime_env: dict) -> dict:
    """
    Run Pass D (`RULER MQ-NIAH`, 4K/8K/16K, 200 items/length) with KV-cached stepwise BRM routing.
    """
    out_path = Path(args.out_dir) / "qwen4_acl_pass_ruler.json"
    per_item_dir = Path(args.out_dir) / "per_item" / "ruler"
    per_item_dir.mkdir(parents=True, exist_ok=True)

    lengths = _parse_ruler_lengths(args.ruler_lengths, args.smoke)
    n_items = 4 if args.smoke else args.ruler_items_per_length
    ruler_by_len, ruler_man = load_ruler_mq_niah(
        tokenizer, context_lengths=lengths, items_per_length=n_items,
        tokens_to_generate=RULER_TOKENS_TO_GENERATE, seed=args.seed, dry_run=args.smoke, cache_dir=args.ruler_cache_dir,
    )
    pass_stamp = {
        "model_id": args.model_id, "pass": "ruler", "smoke": bool(args.smoke),
        "ruler_lengths": list(lengths), "ruler_items_per_length": int(n_items),
        "dataset_sha256": json_sha256(ruler_man), "transformers_git_sha": runtime_env["transformers_git_sha"],
    }
    state = validate_or_init_resume_state(out_path, args.resume, args.model_id, pass_stamp, lambda: {"modes": {}})
    state["manifests"], state["runtime_env"] = {"ruler_mq_niah": ruler_man}, runtime_env
    modes = [m.strip() for m in args.modes.split(",") if m.strip()] if args.modes else list(SMOKE_MODES if args.smoke else QWEN4_AXIS_MODES)
    _ensure_lexical_state_if_needed(modes, args, tokenizer, controller, state)
    _ensure_gaterq_calibration_if_needed(modes, args, model, tokenizer, controller, ple_snap, state)
    brm_ref_counts = _load_verified_brm_ref_counts(per_item_dir, pass_stamp, Path(args.ckpt_dir), args.resume)

    for mode in modes:
        item_file = per_item_dir / f"{mode}.json"
        mode_stamp = _build_mode_stamp(pass_stamp, mode, Path(args.ckpt_dir), controller)
        if args.resume and mode in state["modes"] and _mode_item_cache_matches(item_file, mode_stamp):
            continue
        _configure_qwen4_mode(mode, controller, ple_snap, Path(args.ckpt_dir), ple_dev)
        summary, mode_items = _eval_ruler_one_mode(args, mode, model, tokenizer, controller, ruler_by_len, brm_ref_counts)
        mode_items["resume_stamp"] = mode_stamp
        if mode == "brm_n4_int4":
            brm_ref_counts = mode_items["lookup_counts"]
        _save_json_atomic(item_file, mode_items)
        state["modes"][mode] = summary
        _save_json_atomic(out_path, state)
        print(f"[ruler] {mode}: macro_recall={summary['macro_avg']['ruler_recall']:.3f} strict_all4={summary['macro_avg']['strict_all4_em']:.3f}", flush=True)
        _release_gpu_memory()

    cached = _load_cached_per_item(per_item_dir, list(state["modes"]))
    n_reps = 1000 if args.smoke else args.n_reps
    boot_keys = [*(f"ruler_recall_{k}" for k in lengths), *(f"ruler_strict_em_{k}" for k in lengths), "ruler_recall_macro", "ruler_strict_em_macro"]
    state["bootstrap_stats"] = {
        tk: _compute_contrast_table({m: v[tk] for m, v in cached.items() if tk in v and v[tk]}, cluster_ids=None, n_reps=n_reps)
        for tk in boot_keys if any(tk in v for v in cached.values())
    }
    _save_json_atomic(out_path, state)
    mirror_output_dir(out_path.parent)
    return state


def _check_shared_lengths(args, tokenizer) -> dict[str, int]:
    """
    Verify zero-truncation across 7 BPB streams (511-byte cut) and all Pass-A MC/BLiMP/XWinograd items.
    """
    data, _ = _load_shared_datasets(args)
    stats: dict[str, int] = {}
    for dname, dtexts in data["domains"].items():
        qwen_texts = [truncate_utf8_char_boundary(t, 511) for t in dtexts]
        max_tok = max(len(tokenizer.encode(t, add_special_tokens=False)) for t in qwen_texts)
        assert max_tok <= 1024, f"BPB stream {dname} len {max_tok} > 1024"
        stats[f"bpb_{dname}_max_tok"] = max_tok

    for key_name, pert in (("clean", None), *[(p, p) for p in NOISY_PERTURBATIONS]):
        prompts = [r["perturbations"][pert] if pert else r["ctx_clean"] for r in data["hs_rows"] for _ in r["endings"]]
        conts = [e for r in data["hs_rows"] for e in r["endings"]]
        seqs, _, _ = _encode_strict_continuations(tokenizer, prompts, conts, max_length=1536)
        stats[f"hs_{key_name}_max_tok"] = max(len(s) for s in seqs)

    arc_p = [r["ctx"] for r in data["arc_rows"] for _ in r["endings"]]
    arc_c = [e for r in data["arc_rows"] for e in r["endings"]]
    stats["arc_max_tok"] = max(len(s) for s in _encode_strict_continuations(tokenizer, arc_p, arc_c, max_length=768)[0])

    xw_p, xw_c, n_mis = [], [], 0
    for r in data["xw_rows"]:
        p1, p2, suf = r["prefix"] + r["options"][0], r["prefix"] + r["options"][1], r["suffix"]
        sep1 = " " if (p1 and not p1.endswith((" ", "\n")) and not suf.startswith((" ", "\n"))) else ""
        sep2 = " " if (p2 and not p2.endswith((" ", "\n")) and not suf.startswith((" ", "\n"))) else ""
        s1 = tokenizer.encode(f"{p1}{sep1}{suf}", add_special_tokens=False)[len(tokenizer.encode(p1, add_special_tokens=False)) :]
        s2 = tokenizer.encode(f"{p2}{sep2}{suf}", add_special_tokens=False)[len(tokenizer.encode(p2, add_special_tokens=False)) :]
        n_mis += int(r["is_clean_483"] and s1 != s2)
        xw_p.extend([p1, p2])
        xw_c.extend([suf, suf])
    assert n_mis == 0, f"XWinograd-ZH suffix mismatch on {n_mis} clean items"
    stats["xw_max_tok"] = max(len(s) for s in _encode_strict_continuations(tokenizer, xw_p, xw_c, max_length=512)[0])

    bl_p = [BLIMP_QWEN4_PREFIX for _ in data["blimp_rows"] for _ in range(2)]
    bl_c = [s for r in data["blimp_rows"] for s in (r["sentence_good"], r["sentence_bad"])]
    stats["blimp_max_tok"] = max(len(s) for s in _encode_strict_continuations(tokenizer, bl_p, bl_c, max_length=128)[0])
    return stats


def _check_axis_and_repr_lengths(args, tokenizer) -> dict[str, int]:
    """
    Verify zero-truncation invariants across 100% of Pass-B and Pass-C Qwen4 items.
    """
    stats: dict[str, int] = {}
    if "axis" in args.passes:
        _choice_letter_token_ids(tokenizer)
        demos, popqa_rows, _ = load_popqa_stratified_1600(per_quartile=400, seed=args.seed)
        demo_block = "\n\n".join(f"Q: {d['question']}\nA: {d['possible_answers'][0]}" for d in demos)
        pop_max = max(len(tokenizer.encode(f"{demo_block}\n\nQ: {r['question']}\nA:", add_special_tokens=False)) for r in popqa_rows)
        assert pop_max + 12 <= 1024, f"PopQA prompt {pop_max}+12 > 1024"
        mmlu_rows, _ = load_mmlu_redux_clean()
        mmlu_max = max(len(tokenizer.encode(r["prompt"], add_special_tokens=False)) for r in mmlu_rows)
        assert mmlu_max <= 4096, f"MMLU prompt {mmlu_max} > 4096"
        race_rows, _ = load_race_high_full()
        race_max = max(len(tokenizer.encode(r["prompt"], add_special_tokens=False)) for r in race_rows)
        assert race_max <= 2048, f"RACE prompt {race_max} > 2048"
        stats.update({"popqa_max_tok": pop_max, "mmlu_max_tok": mmlu_max, "race_max_tok": race_max})

    if "repr" in args.passes:
        data, _, _ = _load_repr_datasets(args)
        fn_max = max(len(tokenizer.encode(r["text"], add_special_tokens=False)) for r in data["fn_rows"])
        assert fn_max <= 512, f"Few-NERD len {fn_max} > 512"
        wic_max = max(len(tokenizer.encode(s, add_special_tokens=False)) for r in (*data["wic_tr"], *data["wic_va"]) for s in (r["sentence1"], r["sentence2"]))
        assert wic_max <= 256, f"WiC len {wic_max} > 256"
        fl_max = max(len(tokenizer.encode(t, add_special_tokens=False)) for texts in data["flores_texts"].values() for t in texts)
        assert fl_max <= 512, f"FLORES len {fl_max} > 512"
        stats.update({"fewnerd_max_tok": fn_max, "wic_max_tok": wic_max, "flores_max_tok": fl_max})
        if args.include_paws:
            paws_max = max(len(tokenizer.encode(s, add_special_tokens=False)) for r in (*data["paws_tr"], *data["paws_va"]) for s in (r["sentence1"], r["sentence2"]))
            assert paws_max <= 256, f"PAWS len {paws_max} > 256"
            stats["paws_max_tok"] = paws_max

    if "ruler" in args.passes:
        lengths = _parse_ruler_lengths(args.ruler_lengths, args.smoke)
        _, ruler_man = load_ruler_mq_niah(
            tokenizer,
            context_lengths=lengths,
            items_per_length=4 if args.smoke else args.ruler_items_per_length,
            tokens_to_generate=RULER_TOKENS_TO_GENERATE,
            seed=args.seed,
            dry_run=args.smoke,
            cache_dir=args.ruler_cache_dir,
        )
        for k_str, linfo in ruler_man["by_length"].items():
            stats[f"ruler_{k_str}_max_tok"] = int(linfo["max_prompt_tokens"])
    return stats


def _dry_run_qwen4_lengths(args) -> None:
    """
    Load only the Qwen4 / Qwen3.8 tokenizer and verify zero truncation across 100% of selected passes.
    """
    # Tokenizer-only dry run avoids importing full model weights on CPU.
    from transformers import AutoTokenizer  # noqa: PLC0415

    tok_kwargs = {"subfolder": "tokenizer-compat"} if "Qwen4-35B" in args.model_id else {"trust_remote_code": True}
    tokenizer = AutoTokenizer.from_pretrained(args.model_id, **tok_kwargs)
    report: dict[str, int] = {}
    if "shared" in args.passes:
        report.update(_check_shared_lengths(args, tokenizer))
    report.update(_check_axis_and_repr_lengths(args, tokenizer))
    print(f"[dry-run-qwen4] ALL LENGTH CHECKS PASSED: {json.dumps(report, indent=2)}", flush=True)


def _merge_suite_output(
    out_file: Path,
    model_id: str,
    completed: dict[str, dict],
    cpu_profile: list[dict[str, float]] | None,
    runtime_env: dict | None = None,
) -> None:
    """
    Merge completed pass dictionaries and CPU sparse-gather microbenchmark into one model-verified JSON file.
    """
    if out_file.is_file():
        merged = json.loads(out_file.read_text(encoding="utf-8"))
        existing_model = merged.get("model_id")
        if existing_model != model_id:
            raise ValueError(
                f"Cross-model merge collision at {out_file}: existing model_id={existing_model!r} != {model_id!r}",
            )
    else:
        merged = {"model_id": model_id, "passes": {}}

    merged["model_id"] = model_id
    if runtime_env is not None:
        merged["runtime_env"] = runtime_env
    merged.setdefault("passes", {}).update(completed)
    if cpu_profile is not None:
        merged["cpu_sparse_gather_profile"] = cpu_profile
    _save_json_atomic(out_file, merged)


def parse_args() -> argparse.Namespace:
    """
    Parse CLI arguments for the frozen ACL 2027 Qwen4 / Qwen3.8 evaluation driver.
    """
    p = argparse.ArgumentParser(description="Frozen ACL 2027 evaluation suite for Qwen4-35B-A3B and Qwen3.8-Flash-Next.")
    p.add_argument("--model-id", default="Qwen/Qwen4-35B-A3B-FP8")
    p.add_argument("--ckpt-dir", default="auto")
    p.add_argument("--data-dir", default=".cache/data")
    p.add_argument("--out-dir", default="auto")
    p.add_argument("--output", default="auto")
    p.add_argument("--offload-dir", default=".cache/offload")
    p.add_argument("--lut-cache-dir", default=".cache/qwen38_lut")
    p.add_argument("--gpu-layers", type=int, default=40)
    p.add_argument("--cpu-layers", type=int, default=0)
    p.add_argument("--expert-quant", choices=("auto", "none", "nf4"), default="auto")
    p.add_argument("--passes", nargs="+", default=["shared"])
    p.add_argument("--repr-layers", default="auto")
    p.add_argument("--modes", default="")
    p.add_argument("--batch-size", type=int, default=0)
    p.add_argument("--long-batch-size", type=int, default=4)
    p.add_argument("--token-budget", type=int, default=8192)
    p.add_argument("--bpb-docs", type=int, default=500)
    p.add_argument("--hellaswag-n", type=int, default=1000)
    p.add_argument("--blimp-per-paradigm", type=int, default=200)
    p.add_argument("--ruler-lengths", default="4096,8192,16384")
    p.add_argument("--ruler-items-per-length", type=int, default=200)
    p.add_argument("--ruler-cache-dir", default=".cache/ruler")
    p.add_argument("--n-reps", type=int, default=10000)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--include-paws", choices=("yes", "no"), default="no")
    p.add_argument("--resume", choices=("yes", "no"), default="yes")
    p.add_argument("--smoke", choices=("yes", "no"), default="no")
    p.add_argument("--dry-run-lengths", choices=("yes", "no"), default="no")
    args = p.parse_args()
    args.passes = normalize_passes_arg(args.passes, ("shared", "axis", "repr", "ruler"))
    ckpt_p, out_p, out_str = resolve_qwen_suite_paths(args.model_id, args.ckpt_dir, args.out_dir, args.output)
    args.ckpt_dir, args.out_dir, args.output = str(ckpt_p), str(out_p), out_str
    if args.batch_size <= 0:
        args.batch_size = 8 if "Qwen3.8" in args.model_id else 16
    args.include_paws = args.include_paws == "yes"
    args.resume = args.resume == "yes"
    args.smoke = args.smoke == "yes"
    args.dry_run_lengths = args.dry_run_lengths == "yes"
    return args


def main() -> None:
    """
    Load official Qwen4 / Qwen3.8 once and run the requested frozen ACL evaluation passes.
    """
    args = parse_args()
    Path(args.out_dir).mkdir(parents=True, exist_ok=True)
    if args.dry_run_lengths:
        _dry_run_qwen4_lengths(args)
        return

    runtime_env = collect_runtime_env_metadata()
    model, tokenizer = load_qwen_engram_model(
        args.model_id,
        Path(args.offload_dir),
        gpu_layers=args.gpu_layers,
        cpu_layers=args.cpu_layers,
        expert_quant=args.expert_quant,
        lut_cache_dir=Path(args.lut_cache_dir),
    )
    controller = Qwen4ExtendedEngramController(model)
    ple_snap = snapshot_engram_projections(controller.ple)
    ple_dev = next(controller.ple.value_proj.parameters()).device

    cpu_profile: list[dict[str, float]] | None = None
    lut = getattr(getattr(controller.ple, "ple_embedding", None), "ngram_embedding", None)
    if lut is not None and lut.weight.device.type == "cpu":
        sample_ids = torch.randint(1, 5000, (4, 256), dtype=torch.long, device=input_device(model))
        cpu_profile = benchmark_sparse_cpu_lookup(model, sample_ids, rates=(1.0, 0.5, 0.25), repeats=10 if args.smoke else 20)
        _save_json_atomic(
            Path(args.out_dir) / "cpu_sparse_gather_profile.json",
            {"model_id": args.model_id, "runtime_env": runtime_env, "profile": cpu_profile},
        )

    completed: dict[str, dict] = {}
    for p_name in args.passes:
        if p_name == "shared":
            completed["shared"] = _run_shared_pass(args, model, tokenizer, controller, ple_snap, ple_dev, runtime_env)
        elif p_name == "axis":
            completed["axis"] = _run_axis_pass(args, model, tokenizer, controller, ple_snap, ple_dev, runtime_env)
        elif p_name == "repr":
            completed["repr"] = _run_repr_pass(args, model, tokenizer, controller, ple_snap, ple_dev, runtime_env)
        elif p_name == "ruler":
            completed["ruler"] = _run_ruler_pass(args, model, tokenizer, controller, ple_snap, ple_dev, runtime_env)

    if args.output:
        _merge_suite_output(Path(args.output), args.model_id, completed, cpu_profile, runtime_env=runtime_env)


if __name__ == "__main__":
    main()
