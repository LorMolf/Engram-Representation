"""
Zero-retraining ACL form-vs-meaning audit runner for Qwen4-35B-A3B-FP8 and Meta BLT-1B.

Extracts and caches per-item pooled embeddings (`target_final` and `target_mean`), exact span lookup
rates, sequence lookup counts, effective carried gates, PLE RMS, and matched same-config FineWeb-Edu
EN BPB across all prespecified regimes, then invokes `analyze_form_meaning_stats` for offline
10,000-replicate cluster-bootstrap CIs, Holm-corrected randomization tests, and FLORES crossover stats.

Usage:
    python -m evaluation.audit_form_meaning --model qwen4 \
        --ckpt-dir .cache/runs/qwen4_hnet_conv --data-dir .cache/data \
        --cache-dir .cache/runs/form_meaning_qwen4 --out-path results/qwen4_form_meaning_audit.json
"""

from __future__ import annotations

import argparse
import gc
import hashlib
import json
import math
from pathlib import Path
import time

import numpy as np
import torch
import torch.nn.functional as F

from data.eval_splits import FINEWEB_CAL_END, FINEWEB_CAL_START, FINEWEB_CHAR_CAP, read_jsonl_rows
from data.form_meaning_datasets import (
    load_flores_en_zh_997,
    load_magpie_pilot_exclusion_idioms,
    load_magpie_type_disjoint,
    load_wic_all_638,
)
from evaluation.acl_bootstrap_stats import (
    collect_runtime_env_metadata,
    json_sha256,
    model_slug_from_id,
    save_json_atomic,
    validate_or_init_resume_state,
)
from evaluation.acl_qwen4_scorers import _forward_hidden_or_logits, _row_ce_sum
from evaluation.analyze_form_meaning_stats import analyze_cache_dir
from evaluation.engram_adapters import (
    BLT_EVAL_MAX_BYTES,
    _encode_byte_batch,
    input_device,
    load_blt_model,
    load_qwen_engram_model,
)
from evaluation.form_meaning_collectors import (
    BLT_FM_STAGES,
    BLTFormMeaningCollector,
    BLTResampleOrQuantHashHook,
    QWEN38_FM_LAYERS,
    QWEN4_FM_LAYERS,
    Qwen4FormMeaningCollector,
    extract_blt_stream,
    extract_qwen4_stream,
    make_sorted_batches,
    qwen_decoder_taps_for_layers,
    qwen_fm_layers_for_taps,
    qwen_primary_layer_from_layers,
    run_qwen4_live_parity_check,
)
from evaluation.qwen4_router_ops import (
    LEXICAL_MODE_NAMES,
    ModeSpec,
    Qwen4ExtendedEngramController,
    build_batch_roll_donors,
    build_calibrated_lexical_state,
    build_uniform_matched_mask,
    calibrate_qwen4_mean_ple,
    load_brm_checkpoint,
    restore_engram_projections,
    snapshot_engram_projections,
)
from evaluation.train_hnet_engram import mirror_output_dir


QWEN4_DEFAULT_MODES = (
    "on",
    "off",
    "int4_all",
    "on_resample_1",
    "on_resample_2",
    "brm_n2_int4",
    "fixed_stride_n2_engram_int4",
    "brm_n4_int4",
    "brm_n4_int2",
    "brm_n4_postgate_int4_trained",
    "brm_n4_hardzero_int4",
    "brm_n4_ffill_int4",
    "fixed_stride_n4_engram_int4",
    "fixed_stride_n4_engram_ffill_int4",
    "causal_stride_n4_brmple_ffill_int4",
    "uniform_matched_n4",
    "uniform_matched_n4_ffill",
    "uniform_isocount_oracle_brmple_ffill_int4",
    "brm_n4_en_only_int4",
    "lexical_no_stopword_int4",
    "lexical_content_stride_n4_int4",
    "static_rarity_n4_int4",
    "mean_only",
    "remove_mean",
)
BLT_DEFAULT_MODES = (
    "on",
    "off",
    "mean_only",
    "int4_all",
    "on_resample_1",
    "on_resample_2",
    "brm_n2_multi_int4",
    "brm_n2_multi_ffill_int4",
    "fixed_stride_n2_ffill_int4",
    "brm_n4_multi_int4",
    "brm_n4_multi_ffill_int4",
    "brm_n4_multi_int2",
    "fixed_stride_n4_ffill_int4",
    "brm_n4_en_only_int4",
)
FLORES_ONLY_MODES: frozenset[str] = frozenset()


def resolve_form_meaning_paths(
    model_id: str,
    ckpt_dir: str | Path,
    cache_dir: str | Path,
    out_path: str | Path,
) -> tuple[Path, Path, Path]:
    """
    Resolve model-scoped checkpoint, cache, and output JSON paths when `"auto"` is specified.
    """
    slug = model_slug_from_id(model_id)
    ck = Path(".cache/runs") / f"{slug}_hnet_conv" if str(ckpt_dir).strip().lower() == "auto" else Path(ckpt_dir)
    ca = Path(".cache/runs") / f"form_meaning_{slug}" if str(cache_dir).strip().lower() == "auto" else Path(cache_dir)
    op = Path("results") / f"{slug}_form_meaning_audit.json" if str(out_path).strip().lower() == "auto" else Path(out_path)
    return ck, ca, op


def _sha256_file(path: Path | None) -> str:
    """
    Compute streaming SHA-256 digest for a checkpoint file (or empty string when None).
    """
    if path is None or not path.is_file():
        return ""
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _save_manifest(cache_dir: Path, manifest: dict) -> None:
    """
    Persist `<cache_dir>/manifest.json` atomically after each completed mode.
    """
    cache_dir.mkdir(parents=True, exist_ok=True)
    save_json_atomic(cache_dir / "manifest.json", manifest)
    mirror_output_dir(cache_dir)


def _pack_stream(prefix: str, res: dict, arrays: dict[str, np.ndarray]) -> None:
    """
    Flatten one extracted stream's embeddings and diagnostics into `arrays` for `.npz` serialization.
    """
    for pool in ("final", "mean"):
        for lay, mat in res[pool].items():
            arrays[f"{prefix}__{pool}__{lay}"] = mat
    arrays[f"{prefix}__span_rate"] = res["span_rate"]
    for opt_key in ("seq_counts", "span_eff_gate", "span_ple_rms", "ends_at_patch_boundary"):
        if opt_key in res and res[opt_key] is not None:
            arrays[f"{prefix}__{opt_key}"] = res[opt_key]


def _configure_qwen4_fm_mode(
    mode: str,
    controller: Qwen4ExtendedEngramController,
    ple_snap: dict[str, torch.Tensor],
    ckpt_dir: Path,
    ple_dev: torch.device,
) -> tuple[str, bool, int]:
    """
    Configure Qwen4 controller for one form-vs-meaning mode, returning `(ckpt_sha256, is_resample, offset)`.
    """
    restore_engram_projections(controller.ple, ple_snap)
    controller.official_router = None
    controller.force_dense = False
    d_hid = int(controller.ple.hidden_size)

    if mode == "on":
        controller.spec = ModeSpec("on", "all", "zero", 8)
        return "", False, 0
    if mode == "off":
        controller.spec = ModeSpec("off", "off", "zero", 8)
        return "", False, 0
    if mode == "mean_only":
        controller.spec = ModeSpec("mean_only", "mean_only", "zero", 8, 0.0, 0.0, "pre")
        return "", False, 0
    if mode == "remove_mean":
        controller.spec = ModeSpec("remove_mean", "remove_mean", "zero", 8, 0.0, 1.0, "pre")
        return "", False, 0
    if mode == "int4_all":
        controller.spec = ModeSpec("int4_all", "all", "zero", 4)
        return "", False, 0
    if mode.startswith("on_resample_"):
        off = int(mode.rsplit("_", 1)[1])
        controller.spec = ModeSpec(mode, "resample", "zero", 8, resample_offset=off)
        return "", True, off

    ckpt_specs = {
        "brm_n2_int4": ("brm_n2_int4.pt", "hnet_official", "ema", 4, 0.50),
        "fixed_stride_n2_engram_int4": ("fixed_stride_n2_engram_int4.pt", "fixed_stride", "ema", 4, 0.50),
        "brm_n4_int4": ("brm_n4_int4.pt", "hnet_official", "ema", 4, 0.25),
        "brm_n4_int2": ("brm_n4_int4.pt", "hnet_official", "ema", 2, 0.25),
        "brm_n4_postgate_int4_trained": ("brm_n4_postgate_int4.pt", "hnet_official", "ema", 4, 0.25),
        "brm_n4_hardzero_int4": ("brm_n4_int4.pt", "hnet_official", "zero", 4, 0.25),
        "brm_n4_ffill_int4": ("brm_n4_int4.pt", "hnet_official", "ffill", 4, 0.25),
        "brm_n4_en_only_int4": ("brm_n4_en_only_int4.pt", "hnet_official", "ema", 4, 0.25),
        "fixed_stride_n4_engram_int4": ("fixed_stride_n4_engram_int4.pt", "fixed_stride", "ema", 4, 0.25),
        "fixed_stride_n4_engram_ffill_int4": ("fixed_stride_n4_engram_int4.pt", "fixed_stride", "ffill", 4, 0.25),
        "causal_stride_n4_brmple_ffill_int4": ("brm_n4_int4.pt", "causal_stride", "ffill", 4, 0.25),
        "uniform_matched_n4": ("fixed_stride_n4_engram_int4.pt", "uniform_matched", "ema", 4, 0.25),
        "uniform_matched_n4_ffill": ("fixed_stride_n4_engram_int4.pt", "uniform_matched", "ffill", 4, 0.25),
        "uniform_isocount_oracle_brmple_ffill_int4": ("brm_n4_int4.pt", "uniform_isocount_oracle", "ffill", 4, 0.25),
        "lexical_no_stopword_int4": ("fixed_stride_n4_engram_int4.pt", "lexical_no_stopword", "ema", 4, 0.25),
        "lexical_content_stride_n4_int4": ("fixed_stride_n4_engram_int4.pt", "lexical_content_stride", "ema", 4, 0.25),
        "static_rarity_n4_int4": ("fixed_stride_n4_engram_int4.pt", "static_rarity", "ema", 4, 0.25),
    }
    assert mode in ckpt_specs, f"unknown Qwen4 form-meaning mode: {mode}"
    fname, router_kind, dechunk, bits, trate = ckpt_specs[mode]
    ckpt_path = ckpt_dir / fname
    rm, ple_proj, meta = load_brm_checkpoint(ckpt_path, d_hid, ple_dev)
    assert ple_proj is not None, f"expected adapted PLE weights in {ckpt_path}"
    restore_engram_projections(controller.ple, ple_proj)
    if dechunk == "ema" and meta.get("carry_mode") in ("ste_ffill", "ffill"):
        dechunk = "ffill"
    if router_kind == "hnet_official":
        assert rm is not None, f"expected router weights in {ckpt_path}"
        controller.official_router = rm.eval()
    controller.spec = ModeSpec(mode, router_kind, dechunk, bits, 0.5, trate, str(meta.get("dechunk_pos", "pre")), adapt_ple=True)
    return _sha256_file(ckpt_path), False, 0


def _eval_qwen4_en_bpb(
    model,
    tokenizer,
    controller: Qwen4ExtendedEngramController,
    collector: Qwen4FormMeaningCollector,
    fw_texts: list[str],
    batch_size: int,
    *,
    is_resample: bool = False,
    resample_offset: int = 1,
    target_counts: np.ndarray | None = None,
) -> tuple[float, float, np.ndarray]:
    """
    Evaluate exact same-config FineWeb-Edu EN BPB and per-doc lookup counts on Qwen4.
    """
    collector.enabled = False
    collector.early_stop = False
    controller.record_gate = False
    controller.reset_stats()
    dev = input_device(model)
    batches = make_sorted_batches(fw_texts, batch_size)
    seq_counts = np.zeros(len(fw_texts), dtype=np.int32)
    tot_nats, tot_bytes = 0.0, 0

    for idxs in batches:
        batch = tokenizer([fw_texts[i] for i in idxs], return_tensors="pt", padding=True, truncation=True, max_length=160)
        ids, attn = batch["input_ids"].to(dev), batch["attention_mask"].to(dev)
        controller.resample_donors = build_batch_roll_donors([f"fw_{i}" for i in idxs], offset=resample_offset) if is_resample else None
        controller.forced_lookup_mask = (
            build_uniform_matched_mask(attn.bool(), [int(target_counts[i]) for i in idxs])
            if target_counts is not None
            else None
        )
        with torch.no_grad():
            last_h, logits = _forward_hidden_or_logits(model, ids, attn)
            lm_np = controller.last_lookup_mask.cpu().numpy()
            vm_np = attn.cpu().numpy().astype(bool)
            for b_i, orig_i in enumerate(idxs):
                seq_counts[orig_i] = int(lm_np[b_i, vm_np[b_i]].sum())
                vm = attn[b_i, 1:].to(last_h.device if last_h is not None else logits.device).bool()
                if not vm.any():
                    continue
                row_t = ids[b_i, 1:].to(vm.device)[vm]
                tot_nats += _row_ce_sum(model, last_h, logits, b_i, vm, row_t)
                tot_bytes += max(len(tokenizer.decode(row_t.cpu().tolist()).encode("utf-8")), 1)

    controller.resample_donors = None
    controller.forced_lookup_mask = None
    return (tot_nats / math.log(2.0)) / max(tot_bytes, 1), controller.realized_lookup_rate(), seq_counts


def _build_fm_stream_specs(datasets: dict, flores_only: bool) -> list[tuple[str, list[str], list, list[str]]]:
    """
    Build ordered `(name, texts, spans, cluster_ids)` tuples for form-meaning extraction.
    """
    streams = [
        ("flores_en", [r["en"] for r in datasets["flores"]], [None] * len(datasets["flores"]), [r["cluster_id"] for r in datasets["flores"]]),
        ("flores_zh", [r["zh"] for r in datasets["flores"]], [None] * len(datasets["flores"]), [r["cluster_id"] for r in datasets["flores"]]),
    ]
    if flores_only:
        return streams
    return [
        ("magpie_train", [r["text"] for r in datasets["magpie_train"]], [r["spans"] for r in datasets["magpie_train"]], [r["cluster_id"] for r in datasets["magpie_train"]]),
        ("magpie_eval", [r["text"] for r in datasets["magpie_eval"]], [r["spans"] for r in datasets["magpie_eval"]], [r["cluster_id"] for r in datasets["magpie_eval"]]),
        ("wic_s1", [r["sentence1"] for r in datasets["wic"]], [[(r["start1"], r["end1"])] for r in datasets["wic"]], [r["cluster_id"] for r in datasets["wic"]]),
        ("wic_s2", [r["sentence2"] for r in datasets["wic"]], [[(r["start2"], r["end2"])] for r in datasets["wic"]], [r["cluster_id"] for r in datasets["wic"]]),
        *streams,
    ]


def _extract_qwen4_mode(
    mode: str,
    datasets: dict,
    model,
    tokenizer,
    controller: Qwen4ExtendedEngramController,
    collector: Qwen4FormMeaningCollector,
    args: argparse.Namespace,
    brm_counts: dict[str, np.ndarray] | None,
    is_resample: bool,
    res_offset: int,
) -> tuple[dict[str, np.ndarray], dict]:
    """
    Extract all streams and matched EN BPB for one Qwen4 mode, returning `(npz_arrays, meta_summary)`.
    """
    flores_only = mode in FLORES_ONLY_MODES
    arrays: dict[str, np.ndarray] = {}
    kw = dict(
        model=model, tokenizer=tokenizer, controller=controller, collector=collector,
        batch_size=args.batch_size, max_length=192, is_resample=is_resample, resample_offset=res_offset,
    )
    cnt = brm_counts or {}
    res_fracs, row_rms = [], []
    for name, texts, spans, cids in _build_fm_stream_specs(datasets, flores_only):
        stream_kw = {**kw, "max_length": 512, "strict_no_trunc": True} if name.startswith("flores_") else kw
        out = extract_qwen4_stream(texts, spans, cids, target_counts=cnt.get(name), **stream_kw)
        _pack_stream(name, out, arrays)
        if out["mean_resample_changed_frac"] is not None:
            res_fracs.append(out["mean_resample_changed_frac"])
        if out["mean_gathered_row_rms"] is not None:
            row_rms.append(out["mean_gathered_row_rms"])

    en_bpb, en_rate = None, None
    if not flores_only and not args.skip_bpb and datasets["fineweb_en"]:
        en_bpb, en_rate, fw_cnt = _eval_qwen4_en_bpb(
            model, tokenizer, controller, collector, datasets["fineweb_en"], min(args.batch_size, 16),
            is_resample=is_resample, resample_offset=res_offset, target_counts=cnt.get("fineweb_en"),
        )
        arrays["fineweb_en__seq_counts"] = fw_cnt

    meta = {
        "flores_only": flores_only,
        "en_bpb": en_bpb,
        "en_bpb_rate": en_rate,
        "mean_resample_changed_frac": float(np.mean(res_fracs)) if res_fracs else None,
        "mean_gathered_row_rms": float(np.mean(row_rms)) if row_rms else None,
    }
    return arrays, meta


def _load_brm_counts(
    cache_dir: Path,
    expected_model_id: str | None = None,
    expected_brm_sha: str | None = None,
) -> dict[str, np.ndarray]:
    """
    Load exact per-sequence lookup counts saved by `brm_n4_int4` after verifying model ID and checkpoint SHA-256.
    """
    man_path = cache_dir / "manifest.json"
    if expected_model_id is not None or expected_brm_sha is not None:
        assert man_path.is_file(), f"uniform_matched requires manifest.json at {man_path}"
        man = json.loads(man_path.read_text(encoding="utf-8"))
        if expected_model_id is not None and man.get("model_id") != expected_model_id:
            raise ValueError(
                f"uniform_matched manifest model_id={man.get('model_id')!r} != expected {expected_model_id!r}",
            )
        if expected_brm_sha is not None:
            saved_sha = man.get("modes_meta", {}).get("brm_n4_int4", {}).get("ckpt_sha256", "")
            if saved_sha != expected_brm_sha:
                raise ValueError(
                    f"uniform_matched brm_n4_int4 ckpt_sha256 mismatch: cached={saved_sha!r} != {expected_brm_sha!r}",
                )

    p = cache_dir / "brm_n4_int4.npz"
    assert p.is_file(), f"uniform_matched requires cached brm_n4_int4 counts at {p}"
    out: dict[str, np.ndarray] = {}
    with np.load(p) as npz:
        for k in npz.files:
            if k.endswith("__seq_counts"):
                out[k[: -len("__seq_counts")]] = npz[k].copy()
    return out


def _run_qwen4_mode_loop(
    args: argparse.Namespace,
    datasets: dict,
    manifest: dict,
    model,
    tokenizer,
    controller: Qwen4ExtendedEngramController,
    collector: Qwen4FormMeaningCollector,
    ple_snap: dict[str, torch.Tensor],
    ple_dev: torch.device,
) -> None:
    """
    Iterate over requested Qwen4 form-meaning modes, caching verified `.npz` outputs.
    """
    modes = [m.strip() for m in args.modes.split(",") if m.strip()] if args.modes else list(QWEN4_DEFAULT_MODES)
    lex_cal: dict[str, int | float | str] | None = None
    if any(m in LEXICAL_MODE_NAMES for m in modes):
        if controller.lexical_state is None:
            controller.lexical_state, lex_cal = build_calibrated_lexical_state(
                tokenizer, args.data_dir, target_rate=0.25, train_docs=64 if args.smoke else 3200,
            )
            print(f"[fm-qwen4] Calibrated lexical controls: {json.dumps(lex_cal)}", flush=True)
        else:
            lex_cal = dict(controller.lexical_state.calibration)

    if any(m in ("mean_only", "remove_mean") for m in modes) and controller.calibrated_mean_ple is None:
        fw_all = read_jsonl_rows(args.data_dir / "fineweb_edu_stream.jsonl", FINEWEB_CAL_END)
        cal_slice = fw_all[FINEWEB_CAL_START:FINEWEB_CAL_END]
        cal_texts = [r["text"][:FINEWEB_CHAR_CAP] for r in cal_slice[: (16 if args.smoke else min(64, len(cal_slice)))]]
        restore_engram_projections(controller.ple, ple_snap)
        collector.enabled = False
        _, mean_cal = calibrate_qwen4_mean_ple(model, tokenizer, controller, cal_texts, batch_size=min(args.batch_size, 16))
        manifest["mean_only_calibration"] = mean_cal
        print(f"[fm-qwen4] Calibrated mean_only on fw_cal: {json.dumps(mean_cal)}", flush=True)

    for mode in modes:
        t0 = time.time()
        ckpt_sha, is_res, res_off = _configure_qwen4_fm_mode(mode, controller, ple_snap, args.ckpt_dir, ple_dev)
        npz_path = args.cache_dir / f"{mode}.npz"
        prev = manifest["modes_meta"].get(mode, {})
        cal_sha = str(controller.lexical_state.calibration_sha256) if (mode in LEXICAL_MODE_NAMES and controller.lexical_state is not None) else ""
        cal_ok = (mode not in LEXICAL_MODE_NAMES) or (prev.get("lexical_calibration_sha256") == cal_sha)
        mean_ok = (mode not in ("mean_only", "remove_mean")) or (prev.get("mean_only_mu_sha256") == controller.calibrated_mean_sha256)
        is_matched = mode.startswith("uniform_matched_") or mode.startswith("uniform_isocount_oracle_")
        ref_brm_sha = _sha256_file(args.ckpt_dir / "brm_n4_int4.pt") if is_matched else ""
        ref_ok = (not is_matched) or (prev.get("ref_brm_n4_sha256") == ref_brm_sha)
        if not args.overwrite and npz_path.is_file() and prev.get("ckpt_sha256") == ckpt_sha and cal_ok and mean_ok and ref_ok:
            print(f"[fm-qwen4] Skipping verified cache: {mode}", flush=True)
            continue

        brm_cnt = (
            _load_brm_counts(args.cache_dir, expected_model_id=args.model_id, expected_brm_sha=ref_brm_sha)
            if is_matched
            else None
        )
        arrays, meta = _extract_qwen4_mode(mode, datasets, model, tokenizer, controller, collector, args, brm_cnt, is_res, res_off)
        np.savez(npz_path, **arrays)
        meta.update({"ckpt_sha256": ckpt_sha, "elapsed_seconds": time.time() - t0})
        if is_matched:
            meta["ref_brm_n4_sha256"] = ref_brm_sha
        if mode in LEXICAL_MODE_NAMES and lex_cal is not None:
            meta["lexical_calibration_sha256"] = cal_sha
            meta["lexical_calibration"] = lex_cal
        if mode in ("mean_only", "remove_mean"):
            meta["mean_only_mu_sha256"] = controller.calibrated_mean_sha256
        manifest["modes_meta"][mode] = meta
        _save_manifest(args.cache_dir, manifest)
        print(f"[fm-qwen4] Cached {mode:28s} | en_bpb={meta['en_bpb']} | {meta['elapsed_seconds']:.1f}s", flush=True)


def run_qwen4_audit(args: argparse.Namespace, datasets: dict, manifest: dict) -> None:
    """
    Execute parity verification and cached extraction across all requested Qwen4 modes.
    """
    model, tokenizer = load_qwen_engram_model(
        args.model_id, offload_dir=args.offload_dir, gpu_layers=args.gpu_layers, cpu_layers=args.cpu_layers,
        cluster_auto=(args.cluster_auto == "yes"), expert_quant=args.expert_quant, lut_cache_dir=args.lut_cache_dir,
    )
    num_layers = int(getattr(getattr(model.config, "text_config", model.config), "num_hidden_layers", 40))
    decoder_taps = qwen_decoder_taps_for_layers(num_layers)
    fm_layers = list(qwen_fm_layers_for_taps(decoder_taps))
    manifest["layers"] = fm_layers
    manifest["primary_layer"] = qwen_primary_layer_from_layers(fm_layers)
    _save_manifest(args.cache_dir, manifest)

    controller = Qwen4ExtendedEngramController(model)
    ple_snap = snapshot_engram_projections(controller.ple)
    ple_dev = controller.ple.value_proj.weight.device
    collector = Qwen4FormMeaningCollector(model, decoder_layers=decoder_taps)

    if args.parity_check:
        sample = [r["text"] for r in datasets["magpie_eval"][:16]] + [r["en"] for r in datasets["flores"][:16]]
        manifest["parity_check"] = run_qwen4_live_parity_check(
            model, tokenizer, controller, collector, ple_snap, args.ckpt_dir, input_device(model), sample,
        )
        _save_manifest(args.cache_dir, manifest)
        print(f"[fm-qwen4] Parity check PASSED: {json.dumps(manifest['parity_check'], indent=2)}", flush=True)
        if args.parity_only:
            collector.close()
            return

    _run_qwen4_mode_loop(args, datasets, manifest, model, tokenizer, controller, collector, ple_snap, ple_dev)
    collector.close()
    del model
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def _configure_blt_fm_mode(
    mode: str,
    blt_mod,
    orig_compute_hash,
    d_model: int,
    byte_group_sizes: list[int],
    ckpt_dir: Path,
    dev: torch.device,
    *,
    mean_vec: torch.Tensor | None = None,
) -> tuple[object | None, str, bool, int]:
    """
    Install the BLT hash-embedding hook for one mode, returning `(hook, ckpt_sha256, is_resample, resample_offset)`.
    """
    from evaluation.train_hnet_blt import _BLTComputeHashHook, load_blt_brm_module  # noqa: PLC0415

    if mode == "on":
        blt_mod.compute_hash_embeddings = orig_compute_hash
        return None, "", False, 0
    if mode == "off":
        blt_mod.compute_hash_embeddings = (
            lambda local_encoder_tokens, local_encoder, *_a, **_kw: local_encoder.tok_embeddings(local_encoder_tokens)
        )
        return None, "", False, 0
    if mode == "mean_only":
        from evaluation.eval_acl_blt_suite import _SimpleBLTHashHook  # noqa: PLC0415

        hook = _SimpleBLTHashHook("mean_only", 8, 1, blt_mod.byte_group_hash_function, mean_vec=mean_vec)
        blt_mod.compute_hash_embeddings = hook
        return hook, "", False, 0
    if mode == "int4_all":
        hook = BLTResampleOrQuantHashHook(blt_mod.byte_group_hash_function, mode="int4_all", bits=4)
        blt_mod.compute_hash_embeddings = hook
        return hook, "", False, 0
    if mode.startswith("on_resample_"):
        off = int(mode.rsplit("_", 1)[1])
        hook = BLTResampleOrQuantHashHook(blt_mod.byte_group_hash_function, mode="resample", bits=8, resample_offset=off)
        blt_mod.compute_hash_embeddings = hook
        return hook, "", True, off
    if mode in ("fixed_stride_n4_ffill_int4", "fixed_stride_n2_ffill_int4"):
        from evaluation.eval_acl_blt_suite import _SimpleBLTHashHook  # noqa: PLC0415

        stride = 4 if "n4" in mode else 2
        hook = _SimpleBLTHashHook("fixed_stride", 4, stride, blt_mod.byte_group_hash_function)
        blt_mod.compute_hash_embeddings = hook
        return hook, "", False, 0

    ckpt_map = {
        "brm_n2_multi_int4": ("brm_n2_multi_int4.pt", 4, None),
        "brm_n2_multi_int2": ("brm_n2_multi_int4.pt", 2, None),
        "brm_n2_multi_ffill_int4": ("brm_n2_multi_int4.pt", 4, "ffill"),
        "brm_n2_multi_ema_int4": ("brm_n2_multi_int4.pt", 4, "ema"),
        "brm_n4_multi_int4": ("brm_n4_multi_int4.pt", 4, None),
        "brm_n4_multi_int2": ("brm_n4_multi_int4.pt", 2, None),
        "brm_n4_multi_ffill_int4": ("brm_n4_multi_int4.pt", 4, "ffill"),
        "brm_n4_multi_ema_int4": ("brm_n4_multi_int4.pt", 4, "ema"),
        "brm_n4_en_only_int4": ("brm_n4_en_only_int4.pt", 4, None),
    }
    assert mode in ckpt_map, f"unknown BLT form-meaning mode: {mode}"
    fname, bits, carry_override = ckpt_map[mode]
    ckpt_path = ckpt_dir / fname
    mod, _ = load_blt_brm_module(
        ckpt_path,
        d_model=d_model,
        bits=bits,
        device=dev,
        byte_group_sizes=byte_group_sizes,
        carry_mode_override=carry_override,
    )
    hook = _BLTComputeHashHook(mod, blt_mod.byte_group_hash_function)
    blt_mod.compute_hash_embeddings = hook
    return hook, _sha256_file(ckpt_path), False, 0


def _eval_blt_en_bpb(
    model,
    tokenizer,
    patcher,
    collector: BLTFormMeaningCollector,
    fw_texts: list[str],
    batch_size: int,
    max_bytes: int,
    dev: torch.device,
    hook,
    is_resample: bool,
    is_off: bool,
    resample_offset: int = 1,
) -> tuple[float, float]:
    """
    Evaluate exact same-config FineWeb-Edu EN BPB on Meta BLT under the active compute_hash hook.
    """
    from evaluation.acl_blt_scorers import patch_blt_rows_isolated  # noqa: PLC0415

    collector.enabled = False
    if hook is not None and hasattr(hook, "reset_stats"):
        hook.reset_stats()
    tot_nats, tot_bytes = 0.0, 0
    for idxs in make_sorted_batches(fw_texts, batch_size):
        tokens, valid, b_cnt = _encode_byte_batch(tokenizer, [fw_texts[i] for i in idxs], max_bytes, dev)
        with torch.no_grad():
            pl = patch_blt_rows_isolated(tokens, valid, patcher, dev)
            if hook is not None:
                hook.valid_mask = valid
                if is_resample:
                    hook.resample_donors = build_batch_roll_donors([f"fw_{i}" for i in idxs], offset=resample_offset, strict_cluster_disjoint=True)
            logits = model(tokens, patch_lengths=pl)
        targets, v_pred = tokens[:, 1:], valid[:, 1:]
        for i in range(tokens.shape[0]):
            m = v_pred[i]
            if m.any():
                tot_nats += float(F.cross_entropy(logits[i, :-1][m].float(), targets[i][m], reduction="sum").item())
        tot_bytes += b_cnt

    rate = 0.0 if is_off else (hook.realized_lookup_rate() if (hook is not None and hasattr(hook, "realized_lookup_rate")) else 1.0)
    return (tot_nats / math.log(2.0)) / max(tot_bytes, 1), rate


def _blt_stream_specs(datasets: dict, flores_only: bool) -> list[tuple]:
    """
    Assemble `(name, texts, spans, cluster_ids)` extraction tuples for one BLT form-vs-meaning pass.
    """
    streams = [
        ("flores_en", [r["en"] for r in datasets["flores"]], [None] * len(datasets["flores"]), [r["cluster_id"] for r in datasets["flores"]]),
        ("flores_zh", [r["zh"] for r in datasets["flores"]], [None] * len(datasets["flores"]), [r["cluster_id"] for r in datasets["flores"]]),
    ]
    if flores_only:
        return streams
    return [
        ("magpie_train", [r["text"] for r in datasets["magpie_train"]], [r["spans"] for r in datasets["magpie_train"]], [r["cluster_id"] for r in datasets["magpie_train"]]),
        ("magpie_eval", [r["text"] for r in datasets["magpie_eval"]], [r["spans"] for r in datasets["magpie_eval"]], [r["cluster_id"] for r in datasets["magpie_eval"]]),
        ("wic_s1", [r["sentence1"] for r in datasets["wic"]], [[(r["start1"], r["end1"])] for r in datasets["wic"]], [r["cluster_id"] for r in datasets["wic"]]),
        ("wic_s2", [r["sentence2"] for r in datasets["wic"]], [[(r["start2"], r["end2"])] for r in datasets["wic"]], [r["cluster_id"] for r in datasets["wic"]]),
        *streams,
    ]


def _extract_blt_mode(
    mode: str,
    datasets: dict,
    model,
    tokenizer,
    patcher,
    collector: BLTFormMeaningCollector,
    args: argparse.Namespace,
    dev: torch.device,
    hook,
    is_res: bool,
    res_off: int,
    patch_cache: dict,
) -> tuple[dict[str, np.ndarray], dict]:
    """
    Extract all streams and matched EN BPB for one BLT mode, returning `(npz_arrays, meta_summary)`.
    """
    flores_only = mode in FLORES_ONLY_MODES
    arrays: dict[str, np.ndarray] = {}
    res_fracs, row_rms = [], []
    for name, texts, spans, cids in _blt_stream_specs(datasets, flores_only):
        out = extract_blt_stream(
            texts, spans, cids, model=model, tokenizer=tokenizer, patcher=patcher, collector=collector,
            batch_size=args.batch_size, max_bytes=BLT_EVAL_MAX_BYTES, dev=dev,
            hook=hook, is_off=(mode == "off"), is_resample=is_res, resample_offset=res_off,
            patch_cache=patch_cache, isolated_patching=True, prefix_causal_spans=True,
        )
        _pack_stream(name, out, arrays)
        if out["mean_resample_changed_frac"] is not None:
            res_fracs.append(out["mean_resample_changed_frac"])
        if out.get("mean_gathered_row_rms") is not None:
            row_rms.append(out["mean_gathered_row_rms"])

    en_bpb, en_rate = (None, None)
    if not flores_only and not args.skip_bpb and datasets["fineweb_en"]:
        en_bpb, en_rate = _eval_blt_en_bpb(
            model, tokenizer, patcher, collector, datasets["fineweb_en"], min(args.batch_size, 16),
            BLT_EVAL_MAX_BYTES, dev, hook, is_res, mode == "off", resample_offset=res_off,
        )
    meta = {
        "flores_only": flores_only,
        "en_bpb": en_bpb,
        "en_bpb_rate": en_rate,
        "mean_resample_changed_frac": float(np.mean(res_fracs)) if res_fracs else None,
        "mean_gathered_row_rms": float(np.mean(row_rms)) if row_rms else None,
        "isolated_patching": True,
        "prefix_causal_spans": True,
    }
    return arrays, meta


def run_blt_audit(args: argparse.Namespace, datasets: dict, manifest: dict) -> None:
    """
    Execute 5-stage cached extraction (including global_transformer patch tap) across Meta BLT modes.
    """
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, tokenizer, patcher = load_blt_model(args.model_id, None, dev, lut_device=args.lut_device)
    import bytelatent.model.blt as blt_mod  # noqa: PLC0415
    orig_compute_hash = blt_mod.compute_hash_embeddings
    d_model = int(model.local_encoder.tok_embeddings.embedding_dim)
    byte_group_sizes = [int(g) for g in model.encoder_hash_byte_group_size]
    manifest["byte_group_sizes"] = byte_group_sizes
    manifest["max_ngram_order"] = max(byte_group_sizes) if byte_group_sizes else 8
    _save_manifest(args.cache_dir, manifest)

    collector = BLTFormMeaningCollector(model)
    patch_cache: dict = {}
    modes = [m.strip() for m in args.modes.split(",") if m.strip()] if args.modes else list(BLT_DEFAULT_MODES)
    mean_vec, mean_sha = None, ""
    if "mean_only" in modes:
        from evaluation.eval_acl_blt_suite import calibrate_blt_mean_hash  # noqa: PLC0415

        fw_all = read_jsonl_rows(args.data_dir / "fineweb_edu_stream.jsonl", FINEWEB_CAL_END)
        cal_slice = fw_all[FINEWEB_CAL_START:FINEWEB_CAL_END]
        cal_texts = [r["text"][:FINEWEB_CHAR_CAP] for r in cal_slice[: (16 if args.smoke else min(64, len(cal_slice)))]]
        mean_vec, mean_cal = calibrate_blt_mean_hash(
            model, tokenizer, blt_mod, cal_texts, dev, batch_size=min(args.batch_size, 16), orig_compute_hash=orig_compute_hash,
        )
        mean_sha = str(mean_cal["mu_sha256"])
        manifest["mean_only_calibration"] = mean_cal
        print(f"[fm-blt] Calibrated mean_only on fw_cal: {json.dumps(mean_cal)}", flush=True)

    for mode in modes:
        t0 = time.time()
        hook, ckpt_sha, is_res, res_off = _configure_blt_fm_mode(
            mode, blt_mod, orig_compute_hash, d_model, byte_group_sizes, args.ckpt_dir, dev, mean_vec=mean_vec,
        )
        npz_path = args.cache_dir / f"{mode}.npz"
        prev = manifest["modes_meta"].get(mode, {})
        mean_ok = (mode != "mean_only") or (prev.get("mean_only_mu_sha256") == mean_sha)
        if not args.overwrite and npz_path.is_file() and prev.get("ckpt_sha256") == ckpt_sha and mean_ok:
            print(f"[fm-blt] Skipping verified cache: {mode}", flush=True)
            continue

        arrays, meta = _extract_blt_mode(
            mode, datasets, model, tokenizer, patcher, collector, args, dev, hook, is_res, res_off, patch_cache,
        )
        np.savez(npz_path, **arrays)
        meta.update({"ckpt_sha256": ckpt_sha, "elapsed_seconds": time.time() - t0})
        if mode == "mean_only":
            meta["mean_only_mu_sha256"] = mean_sha
        manifest["modes_meta"][mode] = meta
        _save_manifest(args.cache_dir, manifest)
        print(f"[fm-blt] Cached {mode:28s} | en_bpb={meta['en_bpb']} | {meta['elapsed_seconds']:.1f}s", flush=True)

    blt_mod.compute_hash_embeddings = orig_compute_hash
    collector.close()
    del model
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def _load_all_datasets(args: argparse.Namespace) -> tuple[dict, dict]:
    """
    Load unconfounded MAGPIE, WiC-638, FLORES-997, and 96-doc FineWeb-Edu EN split with manifests.
    """
    pilot_types = load_magpie_pilot_exclusion_idioms(max_items=400, seed=42)
    mg_tr, mg_ev, mg_man = load_magpie_type_disjoint(args.data_dir / "magpie", exclude_idioms=pilot_types)
    wic, wc_man = load_wic_all_638()
    flores, fl_man = load_flores_en_zh_997()
    fw_en = []
    if not args.skip_bpb:
        fw_en = [
            row["text"][:FINEWEB_CHAR_CAP]
            for row in read_jsonl_rows(args.data_dir / "fineweb_edu_stream.jsonl", args.bpb_docs)
        ]
    if args.smoke:
        mg_tr, mg_ev, wic, flores, fw_en = mg_tr[:32], mg_ev[:32], wic[:32], flores[:32], fw_en[:16]
    datasets = {
        "magpie_train": mg_tr,
        "magpie_eval": mg_ev,
        "wic": wic,
        "flores": flores,
        "fineweb_en": fw_en,
    }
    ds_manifests = {
        "magpie": mg_man,
        "wic": wc_man,
        "flores": fl_man,
        "bpb_docs": len(fw_en),
        "smoke": bool(args.smoke),
    }
    return datasets, ds_manifests


def parse_args() -> argparse.Namespace:
    """
    Parse CLI arguments for the ACL form-vs-meaning audit runner.
    """
    p = argparse.ArgumentParser(description="Run unconfounded ACL form-vs-meaning audit on Qwen4 or BLT.")
    p.add_argument("--model", choices=("qwen4", "blt"), required=True)
    p.add_argument("--model-id", default="")
    p.add_argument("--ckpt-dir", default="auto")
    p.add_argument("--data-dir", type=Path, default=Path(".cache/data"))
    p.add_argument("--cache-dir", default="auto")
    p.add_argument("--out-path", default="auto")
    p.add_argument("--offload-dir", type=Path, default=Path(".cache/offload"))
    p.add_argument("--lut-cache-dir", default=".cache/qwen38_lut")
    p.add_argument("--gpu-layers", type=int, default=40)
    p.add_argument("--cpu-layers", type=int, default=0)
    p.add_argument("--cluster-auto", choices=("yes", "no"), default="no")
    p.add_argument("--expert-quant", choices=("auto", "none", "nf4"), default="auto")
    p.add_argument("--lut-device", choices=("auto", "cpu", "cuda"), default="auto")
    p.add_argument("--batch-size", type=int, default=0)
    p.add_argument("--bpb-docs", type=int, default=96)
    p.add_argument("--n-reps", type=int, default=10000)
    p.add_argument("--modes", default="")
    p.add_argument("--parity-check", choices=("yes", "no"), default="no")
    p.add_argument("--parity-only", choices=("yes", "no"), default="no")
    p.add_argument("--skip-bpb", choices=("yes", "no"), default="no")
    p.add_argument("--overwrite", choices=("yes", "no"), default="no")
    p.add_argument("--smoke", choices=("yes", "no"), default="no")
    args = p.parse_args()
    if not args.model_id:
        args.model_id = "Qwen/Qwen4-35B-A3B-FP8" if args.model == "qwen4" else "facebook/blt-1b"
    args.ckpt_dir, args.cache_dir, args.out_path = resolve_form_meaning_paths(
        args.model_id, args.ckpt_dir, args.cache_dir, args.out_path,
    )
    if args.batch_size <= 0:
        args.batch_size = 32
    args.parity_check = args.parity_check == "yes"
    args.parity_only = args.parity_only == "yes"
    args.skip_bpb = args.skip_bpb == "yes"
    args.overwrite = args.overwrite == "yes"
    args.smoke = args.smoke == "yes"
    return args


def _init_form_meaning_manifest(args: argparse.Namespace, datasets: dict, ds_manifests: dict, runtime_env: dict) -> dict:
    """
    Validate or initialize `<cache_dir>/manifest.json` with strict model-ID and resume-stamp checks.
    """
    if args.model == "qwen4":
        init_layers = list(QWEN38_FM_LAYERS if "qwen3.8" in args.model_id.lower() else QWEN4_FM_LAYERS)
        init_primary = qwen_primary_layer_from_layers(init_layers)
    else:
        init_layers = list(BLT_FM_STAGES)
        init_primary = "global_out"

    fm_stamp = {
        "model_id": args.model_id,
        "model": args.model,
        "smoke": bool(args.smoke),
        "dataset_sha256": json_sha256(ds_manifests),
        "isolated_patching": args.model == "blt",
        "prefix_causal_spans": args.model == "blt",
        "transformers_git_sha": runtime_env["transformers_git_sha"],
    }
    if "qwen3.8" in args.model_id.lower():
        fm_stamp["expert_quant"] = args.expert_quant
    fresh_factory = lambda: {
        "model": args.model,
        "model_id": args.model_id,
        "layers": init_layers,
        "primary_layer": init_primary,
        "dataset_manifests": ds_manifests,
        "magpie_train_meta": datasets["magpie_train"],
        "magpie_eval_meta": datasets["magpie_eval"],
        "wic_meta": datasets["wic"],
        "flores_meta": datasets["flores"],
        "modes_meta": {},
    }
    man_path = args.cache_dir / "manifest.json"
    manifest = validate_or_init_resume_state(
        man_path, resume=(not args.overwrite), expected_model_id=args.model_id, expected_stamp=fm_stamp, empty_factory=fresh_factory,
    )
    if manifest.get("dataset_manifests") != ds_manifests:
        manifest = fresh_factory()
        manifest["resume_stamp"] = dict(fm_stamp)
    manifest["runtime_env"] = runtime_env
    _save_manifest(args.cache_dir, manifest)
    return manifest


def main() -> None:
    """
    Load benchmarks, run cached extraction, and compute final offline statistical audit JSON.
    """
    args = parse_args()
    if args.smoke:
        args.n_reps = 200
        if not args.modes:
            args.modes = "on,on_resample_1,brm_n4_int4,uniform_matched_n4" if args.model == "qwen4" else "on,on_resample_1,brm_n4_multi_int4"

    runtime_env = collect_runtime_env_metadata()
    datasets, ds_manifests = _load_all_datasets(args)
    manifest = _init_form_meaning_manifest(args, datasets, ds_manifests, runtime_env)

    print(
        f"[form-meaning] Loaded MAGPIE={len(datasets['magpie_train'])}/{len(datasets['magpie_eval'])}, "
        f"WiC={len(datasets['wic'])}, FLORES={len(datasets['flores'])}, FW_BPB={len(datasets['fineweb_en'])}",
        flush=True,
    )
    if args.model == "qwen4":
        run_qwen4_audit(args, datasets, manifest)
    else:
        run_blt_audit(args, datasets, manifest)

    if not args.parity_only:
        res = analyze_cache_dir(args.cache_dir, args.out_path, n_reps=args.n_reps)
        from evaluation.wandb_logger import log_form_meaning_to_wandb  # noqa: PLC0415

        log_form_meaning_to_wandb(res)
        print(f"[form-meaning] Finished offline stats -> {args.out_path} ({len(res['modes'])} modes)", flush=True)


if __name__ == "__main__":
    main()
