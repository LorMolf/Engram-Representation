"""
Unified reviewer-grounding evaluation suite for official Qwen/Qwen4-35B-A3B-FP8 (and Qwen3.8).

Executes five publication evaluations on strictly disjoint, configurable splits (`--resume yes`):
1. Five-domain Layer-2 gate & 4-stream anatomy (`fineweb_en`, `chinese_zh`, `python_code`,
   `math_gsm8k`, and `popqa` subject-entity vs. boilerplate across four `s_pop` quartiles)
   plus official H-Net concept clustering.
2. Row-only quantization (`int4_all`, `int2_all`, `gaterq_mixed_25`), sparse Pre-Gate controls
   (`fixed_stride`, `random_causal`, `hnet_zero`, `gate_oracle`), dechunking ablations
   (`hardzero`, `ffill`), and loaded `BRM` (`N=2`, `N=4`) across 4 domains + PopQA.
3. Live CPU-to-GPU sparse gather wall-clock latency on Qwen4's real 20.48 GB FP8 table.
4. 40-layer depth geometry (Anisotropy, TwoNN ID real vs. shuffled, dense-lookup Drift),
   5-corruption Noisy HellaSwag stability, and 5-fold PAWS/WiC linear probes (+ V-info over L0).
5. Six-benchmark downstream accuracy (`HellaSwag Clean / Drop / AntSpeak`, `ARC-Challenge`,
   `XWinograd-ZH`, and `NevIR`).

Usage:
    python -m evaluation.audit_qwen4_reviewer_suite \
        --model-id Qwen/Qwen4-35B-A3B-FP8 \
        --data-dir .cache/data \
        --out-dir .cache/runs/qwen4_reviewer
"""

from __future__ import annotations

import argparse
import gc
import hashlib
import json
import math
import random
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from data.eval_splits import (
    DEFAULT_DOMAIN_DOCS,
    DEFAULT_HELLASWAG_ROWS,
    DEFAULT_MC_ROWS,
    DEFAULT_POPQA_ROWS,
    DEFAULT_PROBE_ROWS,
    DEFAULT_XWINOGRAD_ROWS,
    load_unified_eval_data,
)
from evaluation.acl_bootstrap_stats import collect_runtime_env_metadata, save_json_atomic
from evaluation.analyze_representations import PERTURBATION_MODES, shuffle_words
from evaluation.audit_qwen4_engram import (
    LayerTapCollector,
    accumulate_batch_bpb,
    compute_depth_geometry,
    compute_layer_drift,
    compute_pair_probes,
    run_forward_collect_layers,
    score_perturbation_curves,
)
from evaluation.engram_adapters import (
    analyze_hnet_concept_clustering,
    input_device,
    load_qwen_engram_model,
)
from evaluation.qwen4_router_ops import (
    ModeSpec,
    Qwen4ExtendedEngramController,
    benchmark_sparse_cpu_lookup,
    load_brm_checkpoint,
    restore_engram_projections,
    snapshot_engram_projections,
)


# Modes using adapted Layer-2 PLE weights when saved inside the BRM checkpoint.
ADAPTED_PLE_MODES = frozenset({"brm_n2_int4", "brm_n4_int4", "brm_n4_int2", "brm_n4_postgate_int4"})

# Key modes evaluated for 40-layer geometry, stability, and PAWS/WiC probing.
REPR_PROBE_MODES = (
    "on",
    "brm_n2_int4",
    "brm_n4_int4",
    "fixed_stride_n4_ffill_int4",
    "off",
    "brm_n4_hardzero_int4",
)

# Headline modes evaluated first so core Table 1-2 numbers finish before secondary ablations.
CORE_DOWNSTREAM_MODES = (
    "on",
    "brm_n4_int2",
    "brm_n4_int4",
    "brm_n2_int4",
    "fixed_stride_n4_ffill_int4",
    "fixed_stride_n2_ffill_int4",
    "off",
    "int4_all",
)

# Paper priority order for 6-task downstream accuracy evaluation (headline modes first).
DOWNSTREAM_PRIORITY = (
    *CORE_DOWNSTREAM_MODES,
    "int2_all",
    "gaterq_mixed_25",
    "brm_n4_postgate_int4",
    "hnet_zero_n4_ema_int4",
    "gate_oracle_n4_ema_int4",
    "random_causal_n4_ffill_int4",
    "brm_n4_hardzero_int4",
    "brm_n4_ffill_int4",
)


def _lm_head_device(model) -> torch.device | None:
    """
    Resolve the execution device of `model.lm_head`, returning `None` when disk-offloaded.
    """
    hook = getattr(model.lm_head, "_hf_hook", None)
    if hook is not None and getattr(hook, "execution_device", None) is not None:
        return torch.device(hook.execution_device)
    param_dev = next(model.lm_head.parameters()).device
    return None if param_dev.type == "meta" else param_dev


def _forward_hidden_or_logits(model, ids: torch.Tensor, mask: torch.Tensor) -> tuple[torch.Tensor | None, torch.Tensor | None]:
    """
    Return `(last_hidden_state, None)` on Qwen4-style models to avoid full-batch `[B, L, V]` logits OOM,
    falling back to `(None, logits)` on generic causal LMs.
    """
    if hasattr(model, "model") and hasattr(model.model, "language_model") and hasattr(model, "lm_head"):
        out = model.model.language_model(input_ids=ids, attention_mask=mask, use_cache=False)
        return out.last_hidden_state, None
    return None, model(input_ids=ids, attention_mask=mask, use_cache=False).logits


def _row_ce_sum(
    model,
    last_hidden: torch.Tensor | None,
    logits: torch.Tensor | None,
    row_idx: int,
    sel_mask: torch.Tensor,
    row_targets: torch.Tensor,
) -> float:
    """
    Compute exact token cross-entropy sum for one row via chunked `lm_head` or precomputed logits.
    """
    if last_hidden is not None:
        h_sel = last_hidden[row_idx, :-1][sel_mask]
        lm_dev = _lm_head_device(model)
        row_logits = model.lm_head(h_sel.to(lm_dev) if lm_dev is not None else h_sel).float()
        return float(F.cross_entropy(row_logits, row_targets.to(row_logits.device), reduction="sum").item())
    assert logits is not None
    row_logits = logits[row_idx, :-1, :][sel_mask].float()
    return float(F.cross_entropy(row_logits, row_targets.to(row_logits.device), reduction="sum").item())


def _batch_ce_sums(
    model,
    last_hidden: torch.Tensor | None,
    logits: torch.Tensor | None,
    sel_masks: list[torch.Tensor],
    row_targets: list[torch.Tensor],
    chunk_tokens: int = 256,
) -> list[float]:
    """
    Compute exact per-row cross-entropy sums via bounded-memory chunked `lm_head` projections.
    """
    if last_hidden is not None:
        h_chunks = [last_hidden[i, :-1][m] for i, m in enumerate(sel_masks)]
        lengths = [int(h.shape[0]) for h in h_chunks]
        total_toks = sum(lengths)
        if total_toks == 0:
            return [0.0] * len(lengths)

        lm_dev = _lm_head_device(model)
        h_cat = torch.cat(h_chunks, dim=0)
        t_cat = torch.cat(row_targets, dim=0)
        loss_parts: list[torch.Tensor] = []
        for pos in range(0, total_toks, chunk_tokens):
            h_sl = h_cat[pos : pos + chunk_tokens]
            logits_sl = model.lm_head(h_sl.to(lm_dev) if lm_dev is not None else h_sl).float()
            t_sl = t_cat[pos : pos + chunk_tokens].to(logits_sl.device)
            loss_parts.append(F.cross_entropy(logits_sl, t_sl, reduction="none").cpu())
        tok_losses = torch.cat(loss_parts, dim=0)
        return [float(seg.sum().item()) for seg in tok_losses.split(lengths)]

    assert logits is not None
    return [
        float(F.cross_entropy(logits[i, :-1, :][m].float(), t.to(logits.device), reduction="sum").item())
        for i, (m, t) in enumerate(zip(sel_masks, row_targets))
    ]


def eval_bpb_stream(
    model,
    tokenizer,
    controller: Qwen4ExtendedEngramController,
    texts: list[str],
    spec: ModeSpec,
    batch_size: int,
    max_length: int = 160,
    record_gate: bool = False,
    cluster_tau: float | None = None,
) -> dict:
    """
    Evaluate exact UTF-8 Bits-Per-Byte, realized lookup rate, gate stats, and H-Net concept clustering.
    """
    controller.spec = spec
    controller.reset_stats()
    controller.record_gate = record_gate
    controller.record_hidden = record_gate and (cluster_tau is not None)
    tot_nats, tot_toks, tot_bytes = 0.0, 0, 0

    dev = input_device(model)
    ordered = texts if record_gate else sorted(texts, key=len)
    for start in range(0, len(ordered), batch_size):
        chunk = ordered[start : start + batch_size]
        batch = tokenizer(chunk, return_tensors="pt", padding=True, truncation=True, max_length=max_length)
        input_ids = batch["input_ids"].to(dev)
        attn_mask = batch["attention_mask"].to(dev)
        with torch.no_grad():
            last_h, logits = _forward_hidden_or_logits(model, input_ids, attn_mask)
            if last_h is None:
                bn, bt, bb = accumulate_batch_bpb(logits, input_ids, attn_mask, tokenizer)
                tot_nats += bn
                tot_toks += bt
                tot_bytes += bb
            else:
                for i in range(len(chunk)):
                    vm = attn_mask[i, 1:].to(last_h.device).bool()
                    if not vm.any():
                        continue
                    row_t = input_ids[i, 1:].to(last_h.device)[vm]
                    tot_nats += _row_ce_sum(model, last_h, None, i, vm, row_t)
                    tot_toks += int(vm.sum().item())
                    tot_bytes += max(len(tokenizer.decode(row_t.cpu().tolist()).encode("utf-8")), 1)

    controller.record_gate = False
    controller.record_hidden = False
    res = {
        "bpb": (tot_nats / math.log(2.0)) / max(tot_bytes, 1),
        "nll_nats_per_tok": tot_nats / max(tot_toks, 1),
        "pred_tokens": tot_toks,
        "utf8_bytes": tot_bytes,
        "realized_lookup_rate": controller.realized_lookup_rate(),
    }
    if record_gate:
        res["gate_summary"] = summarize_domain_gates(controller.gate_records)
        if cluster_tau is not None:
            res["concept_clustering"] = summarize_hnet_clustering(controller.gate_records, cluster_tau, tokenizer)
    return res


def summarize_hnet_clustering(records: list[dict], tau_zero: float, tokenizer) -> dict:
    """
    Compare official H-Net boundary concept clustering against a fixed-stride-4 control.
    """
    h_recs = [r for r in records if "h0_mean" in r]
    ids_l = [r["input_ids"] for r in h_recs]
    hid_l = [r["h0_mean"] for r in h_recs]
    val_l = [r["valid_mask"] for r in h_recs]
    hnet_m = [
        r["mask_official"] if r["mask_official"] is not None else (r["p_zero"] >= tau_zero)
        for r in h_recs
    ]
    stride_m = [((np.arange(r["input_ids"].shape[1])[None, :] % 4) == 0).repeat(r["input_ids"].shape[0], axis=0) for r in h_recs]
    return {
        "hnet_official_25": analyze_hnet_concept_clustering(ids_l, hid_l, hnet_m, val_l, tokenizer, max_examples=6),
        "fixed_stride_25": analyze_hnet_concept_clustering(ids_l, hid_l, stride_m, val_l, tokenizer, max_examples=3),
    }


def _pearson_and_spearman(x: np.ndarray, y: np.ndarray) -> tuple[float, float]:
    """
    Compute Pearson r and Spearman rank correlation between two 1-D arrays.
    """
    pr = float(np.corrcoef(x, y)[0, 1])
    rx = np.argsort(np.argsort(x)).astype(np.float64)
    ry = np.argsort(np.argsort(y)).astype(np.float64)
    return pr, float(np.corrcoef(rx, ry)[0, 1])


def summarize_domain_gates(records: list[dict]) -> dict:
    """
    Compute mean/std/quantiles, 4-stream HC averages, and zero-shot/official H-Net correlations.
    """
    a_list, s_list, pz_list, pl_list, nr_list = [], [], [], [], []
    for rec in records:
        valid = rec["valid_mask"].astype(bool)
        for b in range(valid.shape[0]):
            m = valid[b].copy()
            m[0] = False
            if not m.any():
                continue
            a_list.append(rec["alpha_mean"][b][m])
            s_list.append(rec["alpha_streams"][b][m])
            pz_list.append(rec["p_zero"][b][m])
            nr_list.append(rec["norm_ratio"][b][m])
            if rec["p_official"] is not None:
                pl_list.append(rec["p_official"][b][m])

    all_a, all_s = np.concatenate(a_list), np.concatenate(s_list, axis=0)
    all_pz, all_nr = np.concatenate(pz_list), np.concatenate(nr_list)
    r_zero, rho_zero = _pearson_and_spearman(all_a, all_pz)
    out = {
        "num_tokens": int(len(all_a)),
        "gate_mean": float(all_a.mean()),
        "gate_std": float(all_a.std()),
        "gate_q10": float(np.quantile(all_a, 0.10)),
        "gate_q50": float(np.quantile(all_a, 0.50)),
        "gate_q90": float(np.quantile(all_a, 0.90)),
        "stream_gate_means": [float(x) for x in all_s.mean(axis=0)],
        "norm_ratio_mean": float(all_nr.mean()),
        "pearson_zero_hnet": r_zero,
        "spearman_zero_hnet": rho_zero,
    }
    if pl_list:
        r_off, rho_off = _pearson_and_spearman(all_a, np.concatenate(pl_list))
        out["pearson_official_hnet"] = r_off
        out["spearman_official_hnet"] = rho_off
    return out


def _split_popqa_row_spans(
    valid: np.ndarray,
    alpha: np.ndarray,
    streams: np.ndarray,
    offsets: np.ndarray,
    p_char_end: int,
    s_start: int,
    s_end: int,
) -> tuple[float, float, float, np.ndarray]:
    """
    Partition one PopQA sequence's Layer-2 gates into subject entity, boilerplate, and answer spans.
    """
    e_vals, b_vals, a_vals, e_str = [], [], [], []
    for t in range(1, len(valid)):
        if not valid[t]:
            continue
        c0, c1 = int(offsets[t][0]), int(offsets[t][1])
        if c1 <= c0:
            continue
        if c0 >= p_char_end:
            a_vals.append(float(alpha[t]))
        elif s_start >= 0 and c1 > s_start and c0 < s_end:
            e_vals.append(float(alpha[t]))
            e_str.append(streams[t])
        else:
            b_vals.append(float(alpha[t]))
    return (
        float(np.mean(e_vals)) if e_vals else float("nan"),
        float(np.mean(b_vals)) if b_vals else float("nan"),
        float(np.mean(a_vals)) if a_vals else float("nan"),
        np.mean(e_str, axis=0) if e_str else np.full(4, np.nan),
    )


def summarize_popqa_quartiles(
    ent_g: list[float],
    boil_g: list[float],
    ans_g: list[float],
    ent_streams: list[np.ndarray],
    spops: list[int],
) -> dict:
    """
    Aggregate PopQA entity-only, boilerplate, and answer gates across 4 `s_pop` quartiles.
    """
    eg = np.array(ent_g, dtype=np.float64)
    bg = np.array(boil_g, dtype=np.float64)
    ag = np.array(ans_g, dtype=np.float64)
    es = np.array(ent_streams, dtype=np.float64)
    sp = np.array(spops, dtype=np.float64)

    edges = np.quantile(sp, [0.0, 0.25, 0.50, 0.75, 1.0])
    quartiles = []
    for qi in range(4):
        sel = (sp >= edges[qi]) & (sp <= edges[qi + 1] if qi == 3 else sp < edges[qi + 1])
        quartiles.append({
            "quartile": f"Q{qi + 1}",
            "s_pop_min": float(edges[qi]),
            "s_pop_max": float(edges[qi + 1]),
            "count": int(sel.sum()),
            "entity_gate": float(np.nanmean(eg[sel])),
            "boilerplate_gate": float(np.nanmean(bg[sel])),
            "answer_gate": float(np.nanmean(ag[sel])),
            "entity_stream_means": [float(x) for x in np.nanmean(es[sel], axis=0)],
        })

    valid = np.isfinite(eg) & (sp > 0)
    r_log_pop = float(np.corrcoef(np.log10(sp[valid]), eg[valid])[0, 1])
    return {
        "overall_entity_gate": float(np.nanmean(eg)),
        "overall_boilerplate_gate": float(np.nanmean(bg)),
        "overall_answer_gate": float(np.nanmean(ag)),
        "entity_stream_means": [float(x) for x in np.nanmean(es, axis=0)],
        "pearson_entity_gate_vs_log_spop": r_log_pop,
        "quartiles": quartiles,
    }


def eval_popqa_entity_anatomy(
    model,
    tokenizer,
    controller: Qwen4ExtendedEngramController,
    popqa_rows: list[dict],
    batch_size: int,
) -> dict:
    """
    Dissect Layer-2 Engram gates on exact PopQA subject-entity tokens vs. question boilerplate
    vs. answer tokens, stratified across four Wikipedia `s_pop` quartiles.
    """
    controller.spec = ModeSpec(name="on")
    controller.reset_stats()
    controller.record_gate = True

    texts, meta = [], []
    for row in popqa_rows:
        answers = json.loads(row["possible_answers"]) if isinstance(row["possible_answers"], str) else row["possible_answers"]
        prompt = f"Question: {row['question']}\nAnswer:"
        s_start = prompt.lower().find(row["subj"].lower())
        s_end = s_start + len(row["subj"]) if s_start >= 0 else -1
        texts.append(f"{prompt} {answers[0]}")
        meta.append((len(prompt), s_start, s_end, int(row["s_pop"])))

    ent_g, boil_g, ans_g, ent_streams, spops = [], [], [], [], []
    dev = input_device(model)
    for start in range(0, len(texts), batch_size):
        chunk, m_chunk = texts[start : start + batch_size], meta[start : start + batch_size]
        enc = tokenizer(chunk, return_tensors="pt", padding=True, truncation=True, max_length=128, return_offsets_mapping=True)
        offsets = enc.pop("offset_mapping").numpy()
        with torch.no_grad():
            _forward_hidden_or_logits(model, enc["input_ids"].to(dev), enc["attention_mask"].to(dev))

        rec = controller.gate_records[-1]
        for idx, (p_char_end, s_start, s_end, spop) in enumerate(m_chunk):
            eg, bg, ag, es = _split_popqa_row_spans(
                rec["valid_mask"][idx].astype(bool),
                rec["alpha_mean"][idx],
                rec["alpha_streams"][idx],
                offsets[idx],
                p_char_end,
                s_start,
                s_end,
            )
            ent_g.append(eg)
            boil_g.append(bg)
            ans_g.append(ag)
            ent_streams.append(es)
            spops.append(spop)

    controller.record_gate = False
    return summarize_popqa_quartiles(ent_g, boil_g, ans_g, ent_streams, spops)


def eval_popqa_causal_bpb(
    model,
    tokenizer,
    controller: Qwen4ExtendedEngramController,
    popqa_rows: list[dict],
    spec: ModeSpec,
    batch_size: int,
) -> dict:
    """
    Score gold-answer BPB on PopQA stratified into rare vs. popular halves for one causal mode.
    """
    controller.spec = spec
    controller.reset_stats()
    full_texts, prompt_lens, spops = [], [], []
    for row in popqa_rows:
        answers = json.loads(row["possible_answers"]) if isinstance(row["possible_answers"], str) else row["possible_answers"]
        prompt = f"Question: {row['question']}\nAnswer:"
        full_texts.append(f"{prompt} {answers[0]}")
        prompt_lens.append(len(tokenizer(prompt, add_special_tokens=True)["input_ids"]))
        spops.append(int(row["s_pop"]))

    order = sorted(range(len(full_texts)), key=lambda idx: len(full_texts[idx]))
    per_bpb = [float("nan")] * len(full_texts)
    dev = input_device(model)
    for start in range(0, len(order), batch_size):
        b_idx = order[start : start + batch_size]
        chunk = [full_texts[j] for j in b_idx]
        p_lens = [prompt_lens[j] for j in b_idx]
        batch = tokenizer(chunk, return_tensors="pt", padding=True, truncation=True, max_length=128)
        ids, mask = batch["input_ids"].to(dev), batch["attention_mask"].to(dev)
        with torch.no_grad():
            last_h, logits = _forward_hidden_or_logits(model, ids, mask)
        ref_dev = last_h.device if last_h is not None else logits.device
        for i, orig_idx in enumerate(b_idx):
            am = mask[i, 1:].to(ref_dev).bool().clone()
            am[: max(p_lens[i] - 1, 0)] = False
            if am.any():
                row_t = ids[i, 1:].to(ref_dev)[am]
                loss_sum = _row_ce_sum(model, last_h, logits, i, am, row_t)
                n_bytes = max(len(tokenizer.decode(row_t.cpu().tolist()).encode("utf-8")), 1)
                per_bpb[orig_idx] = (loss_sum / math.log(2.0)) / n_bytes

    arr = np.array(per_bpb, dtype=np.float64)
    sp = np.array(spops, dtype=np.float64)
    med = float(np.median(sp))
    return {
        "all_bpb": float(np.nanmean(arr)),
        "rare_bpb": float(np.nanmean(arr[sp <= med])),
        "popular_bpb": float(np.nanmean(arr[sp > med])),
        "realized_lookup_rate": controller.realized_lookup_rate(),
    }


def score_continuations_bpb(
    model,
    tokenizer,
    prompts: list[str],
    continuations: list[str],
    batch_size: int,
    max_length: int = 192,
) -> list[float]:
    """
    Compute byte-normalized continuation NLL (BPB) for a list of (prompt, continuation) pairs.
    """
    full_texts = [f"{p} {c}" if p else c for p, c in zip(prompts, continuations)]
    p_lens = [len(tokenizer(p, add_special_tokens=True)["input_ids"]) if p else 1 for p in prompts]
    order = sorted(range(len(full_texts)), key=lambda idx: len(full_texts[idx]))
    out_bpb = [0.0] * len(full_texts)

    dev = input_device(model)
    for start in range(0, len(order), batch_size):
        batch_idx = order[start : start + batch_size]
        chunk = [full_texts[j] for j in batch_idx]
        pl = [p_lens[j] for j in batch_idx]
        batch = tokenizer(chunk, return_tensors="pt", padding=True, truncation=True, max_length=max_length)
        ids, mask = batch["input_ids"].to(dev), batch["attention_mask"].to(dev)
        with torch.no_grad():
            last_h, logits = _forward_hidden_or_logits(model, ids, mask)
        ref_dev = last_h.device if last_h is not None else logits.device
        sel_masks, row_targets, n_bytes_list = [], [], []
        for i in range(len(batch_idx)):
            vm = mask[i, 1:].to(ref_dev).bool()
            cm = vm.clone()
            cm[: max(pl[i] - 1, 0)] = False
            if not cm.any():
                cm = vm
            row_t = ids[i, 1:].to(ref_dev)[cm]
            sel_masks.append(cm)
            row_targets.append(row_t)
            n_bytes_list.append(max(len(tokenizer.decode(row_t.cpu().tolist()).encode("utf-8")), 1))

        with torch.no_grad():
            loss_sums = _batch_ce_sums(model, last_h, logits, sel_masks, row_targets)
        for orig_idx, loss_sum, n_bytes in zip(batch_idx, loss_sums, n_bytes_list):
            out_bpb[orig_idx] = (loss_sum / math.log(2.0)) / n_bytes
    return out_bpb


def _file_sha256(path: str | Path) -> str:
    """
    Compute hex SHA-256 digest of a checkpoint file (or empty string when unset).
    """
    if not path:
        return ""
    h = hashlib.sha256()
    with Path(path).open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _eval_mc_acc_norm(
    model,
    tokenizer,
    rows: list[dict],
    ctx_key: str,
    batch_size: int,
    pert_key: str | None = None,
) -> tuple[float, list[int]]:
    """
    Evaluate multiple-choice `acc_norm` accuracy and per-item correctness via byte-normalized BPB.
    """
    prompts, conts, counts, labels = [], [], [], []
    for r in rows:
        ctx = r["perturbations"][pert_key] if pert_key is not None else r[ctx_key]
        for end in r["endings"]:
            prompts.append(ctx)
            conts.append(end)
        counts.append(len(r["endings"]))
        labels.append(int(r["label"]))
    scores = score_continuations_bpb(model, tokenizer, prompts, conts, batch_size)
    items, pos = [], 0
    for cnt, gold in zip(counts, labels):
        items.append(int(int(np.argmin(scores[pos : pos + cnt])) == gold))
        pos += cnt
    return sum(items) / max(len(items), 1), items


def eval_downstream_suite(
    model,
    tokenizer,
    controller: Qwen4ExtendedEngramController,
    data: dict,
    spec: ModeSpec,
    batch_size: int,
) -> dict:
    """
    Evaluate real downstream accuracy (`acc_norm` / pairwise accuracy) and per-item hits on 6 benchmarks.
    """
    controller.spec = spec
    controller.reset_stats()

    out: dict = {}
    per_item: dict[str, list[int]] = {}
    if data["noisy_hellaswag"]:
        out["hellaswag_clean"], per_item["hellaswag_clean"] = _eval_mc_acc_norm(model, tokenizer, data["noisy_hellaswag"], "ctx_clean", batch_size)
        out["noisy_hs_drop"], per_item["noisy_hs_drop"] = _eval_mc_acc_norm(model, tokenizer, data["noisy_hellaswag"], "ctx_clean", batch_size, pert_key="drop")
        out["noisy_hs_antspeak"], per_item["noisy_hs_antspeak"] = _eval_mc_acc_norm(model, tokenizer, data["noisy_hellaswag"], "ctx_clean", batch_size, pert_key="antspeak")
    if data["arc_challenge"]:
        out["arc_challenge"], per_item["arc_challenge"] = _eval_mc_acc_norm(model, tokenizer, data["arc_challenge"], "ctx", batch_size)
    if data["xwinograd_zh"]:
        xw_prompts = ["" for r in data["xwinograd_zh"] for _ in r["sentences"]]
        xw_conts = [s for r in data["xwinograd_zh"] for s in r["sentences"]]
        xw_scores = score_continuations_bpb(model, tokenizer, xw_prompts, xw_conts, batch_size)
        xw_hits = [int(int(np.argmin(xw_scores[2 * i : 2 * i + 2])) == r["label"]) for i, r in enumerate(data["xwinograd_zh"])]
        out["xwinograd_zh"] = sum(xw_hits) / max(len(xw_hits), 1)
        per_item["xwinograd_zh"] = xw_hits
    if data["nevir"]:
        nev_p, nev_c = [], []
        for r in data["nevir"]:
            nev_p.extend([f"Document: {r['doc1'][:400]}\nQuery:", f"Document: {r['doc2'][:400]}\nQuery:"])
            nev_c.extend([r["q1"], r["q1"]])
            nev_p.extend([f"Document: {r['doc2'][:400]}\nQuery:", f"Document: {r['doc1'][:400]}\nQuery:"])
            nev_c.extend([r["q2"], r["q2"]])
        nev_s = score_continuations_bpb(model, tokenizer, nev_p, nev_c, batch_size)
        nev_hits = [
            int((nev_s[4 * i] < nev_s[4 * i + 1]) and (nev_s[4 * i + 2] < nev_s[4 * i + 3]))
            for i in range(len(data["nevir"]))
        ]
        out["nevir_pairwise"] = sum(nev_hits) / max(len(nev_hits), 1)
        per_item["nevir_pairwise"] = nev_hits

    task_vals = list(out.values())
    out["mean_6task_acc"] = float(np.mean(task_vals)) if task_vals else 0.0
    out["realized_lookup_rate"] = controller.realized_lookup_rate()
    out["per_item_correct"] = per_item
    return out


def _build_mode_specs(
    tau_z25: float,
    tau_o25: float,
    has_n2: bool,
    has_n4: bool,
    has_postgate: bool = False,
    has_stride_n4: bool = False,
) -> list[ModeSpec]:
    """
    Build the canonical ACL Table 1–3 mode list including controlled trained Post-Gate and adapted Stride modes.
    """
    specs = [
        ModeSpec("on", "all", "zero", 8, 0.0, 1.0, "pre"),
        ModeSpec("int4_all", "all", "zero", 4, 0.0, 1.0, "pre"),
        ModeSpec("int2_all", "all", "zero", 2, 0.0, 1.0, "pre"),
        ModeSpec("gaterq_mixed_25", "gaterq_mixed", "zero", 8, tau_o25, 1.0, "pre"),
        ModeSpec("fixed_stride_n2_ffill_int4", "fixed_stride", "ffill", 4, 0.0, 0.50, "pre"),
    ]
    if has_n2:
        specs.append(ModeSpec("brm_n2_int4", "hnet_official", "ema", 4, 0.5, 0.50, "pre", ckpt_path="n2", adapt_ple=True))

    specs.extend([
        ModeSpec("random_causal_n4_ffill_int4", "random_causal", "ffill", 4, 0.0, 0.25, "pre"),
        ModeSpec("fixed_stride_n4_ffill_int4", "fixed_stride", "ffill", 4, 0.0, 0.25, "pre"),
        ModeSpec("hnet_zero_n4_ema_int4", "hnet_zero", "ema", 4, tau_z25, 0.25, "pre"),
        ModeSpec("gate_oracle_n4_ema_int4", "gate_oracle", "ema", 4, tau_o25, 0.25, "pre"),
    ])
    if has_stride_n4:
        specs.append(
            ModeSpec("fixed_stride_n4_engram_int4", "fixed_stride", "ema", 4, 0.0, 0.25, "pre", ckpt_path="stride_n4", adapt_ple=True)
        )
    if has_n4:
        specs.extend([
            ModeSpec("brm_n4_int4", "hnet_official", "ema", 4, 0.5, 0.25, "pre", ckpt_path="n4", adapt_ple=True),
            ModeSpec("brm_n4_int2", "hnet_official", "ema", 2, 0.5, 0.25, "pre", ckpt_path="n4", adapt_ple=True),
            ModeSpec("brm_n4_postgate_int4", "hnet_official", "ema", 4, 0.5, 0.25, "post", ckpt_path="n4", adapt_ple=True),
            ModeSpec("brm_n4_hardzero_int4", "hnet_official", "zero", 4, 0.5, 0.25, "pre", ckpt_path="n4", adapt_ple=False),
            ModeSpec("brm_n4_ffill_int4", "hnet_official", "ffill", 4, 0.5, 0.25, "pre", ckpt_path="n4", adapt_ple=False),
            ModeSpec("brm_n4_hardzero_adapted_int4", "hnet_official", "zero", 4, 0.5, 0.25, "pre", ckpt_path="n4", adapt_ple=True),
            ModeSpec("brm_n4_ffill_adapted_int4", "hnet_official", "ffill", 4, 0.5, 0.25, "pre", ckpt_path="n4", adapt_ple=True),
        ])
    if has_postgate:
        specs.append(
            ModeSpec("brm_n4_postgate_int4_trained", "hnet_official", "ema", 4, 0.5, 0.25, "post", ckpt_path="postgate", adapt_ple=True)
        )

    specs.append(ModeSpec("off", "off", "zero", 8, 0.0, 0.0, "pre"))
    return specs


def _prepare_controller_for_spec(
    controller: Qwen4ExtendedEngramController,
    spec: ModeSpec,
    ckpts: dict[str, dict],
    ple_snapshot: dict[str, torch.Tensor],
) -> None:
    """
    Restore base PLE projections and attach the explicit per-mode router and adapted PLE weights.
    """
    restore_engram_projections(controller.ple, ple_snapshot)
    controller.official_router = None
    key = spec.ckpt_path
    if not key and spec.router == "hnet_official":
        key = "n2" if spec.target_rate >= 0.4 else "n4"
    if not key:
        return

    assert key in ckpts, f"missing checkpoint '{key}' required by mode '{spec.name}'"
    entry = ckpts[key]
    if spec.router == "hnet_official":
        assert entry["router"] is not None, f"checkpoint '{key}' has no router for mode '{spec.name}'"
        controller.official_router = entry["router"]
    if spec.name == "brm_n4_postgate_int4_trained":
        assert entry["meta"].get("dechunk_pos") == "post", f"expected dechunk_pos=post, got {entry['meta']}"
    if spec.adapt_ple or (spec.name in ADAPTED_PLE_MODES):
        assert entry["ple_proj"] is not None, f"checkpoint '{key}' has no adapted PLE for mode '{spec.name}'"
        restore_engram_projections(controller.ple, entry["ple_proj"])


def _load_checkpoint_table(
    paths: dict[str, str],
    hidden_size: int,
    device: torch.device,
) -> tuple[dict[str, dict], dict[str, str]]:
    """
    Load all named BRM/stride checkpoints and compute their SHA-256 digests for provenance tracking.
    """
    ckpts: dict[str, dict] = {}
    hashes: dict[str, str] = {}
    for key, ckpt_path in paths.items():
        router, ple_proj, meta = load_brm_checkpoint(ckpt_path, hidden_size, device)
        ckpts[key] = {"router": router, "ple_proj": ple_proj, "meta": meta, "path": ckpt_path}
        if ckpt_path:
            hashes[key] = _file_sha256(ckpt_path)
    return ckpts, hashes


def _calibrate_zero_oracle_thresholds(
    model,
    tokenizer,
    controller: Qwen4ExtendedEngramController,
    fw_cal: list[str],
    batch_size: int,
) -> tuple[float, float, float]:
    """
    Calibrate zero-shot cosine and dense gate-oracle quantile thresholds on disjoint FineWeb-Edu docs.
    """
    controller.spec = ModeSpec(name="on")
    controller.reset_stats()
    controller.record_gate = True

    in_dev = input_device(model)
    for start in range(0, len(fw_cal), batch_size):
        chunk = fw_cal[start : start + batch_size]
        batch = tokenizer(chunk, return_tensors="pt", padding=True, truncation=True, max_length=160)
        with torch.no_grad():
            model.model.language_model(
                input_ids=batch["input_ids"].to(in_dev),
                attention_mask=batch["attention_mask"].to(in_dev),
                use_cache=False,
            )

    controller.record_gate = False
    pz_all, a_all = [], []
    for rec in controller.gate_records:
        v = rec["valid_mask"].astype(bool)
        for b in range(v.shape[0]):
            m = v[b].copy()
            m[0] = False
            if m.any():
                pz_all.append(rec["p_zero"][b][m])
                a_all.append(rec["alpha_mean"][b][m])
    pz_cat, a_cat = np.concatenate(pz_all), np.concatenate(a_all)
    return float(np.quantile(pz_cat, 0.50)), float(np.quantile(pz_cat, 0.75)), float(np.quantile(a_cat, 0.75))


def calibrate_and_load_brm(
    model,
    tokenizer,
    controller: Qwen4ExtendedEngramController,
    fw_cal: list[str],
    batch_size: int,
    brm_ckpt_n4: str = "",
    brm_ckpt_n2: str = "",
    brm_ckpt_postgate: str = "",
    stride_ckpt_n4: str = "",
) -> tuple[list[ModeSpec], dict[str, dict], dict]:
    """
    Calibrate zero-shot and gate-oracle thresholds on disjoint FineWeb-Edu docs and load named checkpoints.
    """
    tau_z50, tau_z25, tau_o25 = _calibrate_zero_oracle_thresholds(model, tokenizer, controller, fw_cal, batch_size)
    ple_dev = next(controller.ple.norm_conv.parameters()).device
    paths = {"n4": brm_ckpt_n4, "n2": brm_ckpt_n2, "postgate": brm_ckpt_postgate, "stride_n4": stride_ckpt_n4}
    ckpts, ckpt_hashes = _load_checkpoint_table(paths, int(controller.ple.hidden_size), ple_dev)
    r4 = ckpts["n4"]["router"]
    controller.official_router = r4

    cal_meta = {
        "brm_ckpt_n4": brm_ckpt_n4,
        "brm_ckpt_n2": brm_ckpt_n2,
        "brm_ckpt_postgate": brm_ckpt_postgate,
        "stride_ckpt_n4": stride_ckpt_n4,
        "checkpoint_sha256": ckpt_hashes,
        "router_params": sum(p.numel() for p in r4.parameters()) if r4 is not None else 0,
        "n4_has_adapted_ple": ckpts["n4"]["ple_proj"] is not None,
        "n2_has_adapted_ple": ckpts["n2"]["ple_proj"] is not None,
        "postgate_has_adapted_ple": ckpts["postgate"]["ple_proj"] is not None,
        "stride_n4_has_adapted_ple": ckpts["stride_n4"]["ple_proj"] is not None,
        "tau_zero_50": tau_z50,
        "tau_zero_25": tau_z25,
        "tau_oracle_25": tau_o25,
    }
    specs = _build_mode_specs(
        tau_z25,
        tau_o25,
        ckpts["n2"]["router"] is not None,
        ckpts["n4"]["router"] is not None,
        has_postgate=ckpts["postgate"]["router"] is not None,
        has_stride_n4=ckpts["stride_n4"]["ple_proj"] is not None,
    )
    return specs, ckpts, cal_meta


class Qwen4ReviewerSuiteRunner:
    """
    Executes all five reviewer-grounding evaluations on Qwen4/Qwen3.8 with incremental JSON resume.
    """

    def __init__(self, args: argparse.Namespace) -> None:
        self.args = args
        self.t_start = time.time()
        self.args.out_dir.mkdir(parents=True, exist_ok=True)
        self.out_path = self.args.out_dir / self.args.out_name
        self.only_modes = [m.strip() for m in args.only_modes.split(",") if m.strip()] if args.only_modes else []

        cluster_flag = args.cluster_auto == "yes"
        print(
            f"[rev] Loading {args.model_id} (gpu={args.gpu_layers}, cpu={args.cpu_layers}, "
            f"quant={args.expert_quant}, cluster={cluster_flag})...",
            flush=True,
        )
        self.model, self.tokenizer = load_qwen_engram_model(
            args.model_id,
            args.offload_dir,
            args.gpu_layers,
            args.cpu_layers,
            cluster_flag,
            expert_quant=args.expert_quant,
            lut_cache_dir=args.lut_cache_dir,
        )
        self.controller = Qwen4ExtendedEngramController(self.model)
        self.ple_snapshot = snapshot_engram_projections(self.controller.ple)
        self.tap = LayerTapCollector(self.model)
        self.tap.attach()
        print(f"[rev] Loaded in {time.time() - self.t_start:.1f}s | GPU VRAM={torch.cuda.memory_allocated() / 1e9:.2f} GB", flush=True)

        self.data = load_unified_eval_data(
            args.data_dir,
            max_domain_docs=args.max_domain_docs,
            max_popqa=args.max_popqa,
            max_mc=args.max_mc,
            max_hellaswag=args.max_hellaswag,
            max_xwinograd=args.max_xwinograd,
            max_probe=args.max_probe,
        )
        self.specs, self.ckpts, self.cal_meta = calibrate_and_load_brm(
            self.model,
            self.tokenizer,
            self.controller,
            self.data["fw_cal"],
            args.batch_size,
            brm_ckpt_n4=args.brm_ckpt_n4,
            brm_ckpt_n2=args.brm_ckpt_n2,
            brm_ckpt_postgate=args.brm_ckpt_postgate,
            stride_ckpt_n4=args.stride_ckpt_n4,
        )
        self.specs_by_name = {s.name: s for s in self.specs}
        for m in self.only_modes:
            assert m in self.specs_by_name, f"unknown mode in --only-modes: {m} (available: {list(self.specs_by_name)})"
        print(f"[rev] Dataset counts: {self.data['counts']} | only_modes={self.only_modes or 'ALL'}", flush=True)
        self.payload = self._init_payload()

    def _init_payload(self) -> dict:
        """
        Load an existing resumable payload when compatible, otherwise initialize a fresh one.
        """
        fresh = {
            "model_id": self.args.model_id,
            "runtime_env": collect_runtime_env_metadata(),
            "calibration_router": self.cal_meta,
            "dataset_counts": self.data["counts"],
            "domain_anatomy": {},
            "popqa_entity_anatomy": {},
            "domain_bpb_by_mode": {d: {} for d in self.data["domains"]},
            "popqa_bpb_by_mode": {},
            "cpu_sparse_lookup_benchmark": [],
            "depth_geometry_by_mode": {},
            "drift_by_mode": {},
            "dechunk_noisy_stability": {},
            "paws_probes": {},
            "wic_probes": {},
            "downstream_by_mode": {},
        }
        if self.args.resume == "yes" and self.out_path.is_file():
            existing = json.loads(self.out_path.read_text(encoding="utf-8"))
            if existing.get("model_id") == self.args.model_id and existing.get("dataset_counts") == self.data["counts"]:
                for key, default_val in fresh.items():
                    existing.setdefault(key, default_val)
                print(f"[rev] Resuming from {self.out_path}", flush=True)
                return existing
        return fresh

    def _save(self) -> None:
        """
        Persist current suite progress atomically to disk after each completed stage or mode.
        """
        self.payload["elapsed_seconds"] = time.time() - self.t_start
        save_json_atomic(self.out_path, self.payload)
        from evaluation.train_hnet_engram import mirror_output_dir  # noqa: PLC0415

        mirror_output_dir(self.out_path.parent)

    def run_gate_anatomy_and_cpu_bench(self) -> None:
        """
        Collect 5-domain gate anatomy, H-Net concept clustering, PopQA entity quartiles, and CPU gather timing.
        """
        restore_engram_projections(self.controller.ple, self.ple_snapshot)
        self.controller.official_router = self.ckpts["n4"]["router"]
        tau_z25 = self.cal_meta["tau_zero_25"]

        for d_name, d_texts in self.data["domains"].items():
            if d_name in self.payload["domain_anatomy"]:
                continue
            res = eval_bpb_stream(
                self.model,
                self.tokenizer,
                self.controller,
                d_texts,
                self.specs_by_name["on"],
                self.args.batch_size,
                record_gate=True,
                cluster_tau=tau_z25,
            )
            self.payload["domain_anatomy"][d_name] = res
            gs = res["gate_summary"]
            cc = res["concept_clustering"]["hnet_official_25"]
            sc = res["concept_clustering"]["fixed_stride_25"]
            print(
                f"[rev] Domain {d_name:12s} | BPB={res['bpb']:.4f} | gate={gs['gate_mean']:.4f} | "
                f"r_zero={gs['pearson_zero_hnet']:+.3f} | r_off={gs.get('pearson_official_hnet', 0.0):+.3f} | "
                f"cluster_gap={cc['semantic_clustering_gap']:+.3f} (stride={sc['semantic_clustering_gap']:+.3f})",
                flush=True,
            )
            self._save()

        if not self.payload["popqa_entity_anatomy"]:
            pq = eval_popqa_entity_anatomy(self.model, self.tokenizer, self.controller, self.data["popqa"], self.args.batch_size)
            self.payload["popqa_entity_anatomy"] = pq
            print(
                f"[rev] PopQA entity | ent={pq['overall_entity_gate']:.4f} | "
                f"boil={pq['overall_boilerplate_gate']:.4f} | ans={pq['overall_answer_gate']:.4f} | "
                f"r(ent,log_pop)={pq['pearson_entity_gate_vs_log_spop']:+.3f}",
                flush=True,
            )
            self._save()

        if not self.payload["cpu_sparse_lookup_benchmark"]:
            bench_batch = self.tokenizer(self.data["domains"]["fineweb_en"][:16], return_tensors="pt", padding=True, truncation=True, max_length=160)
            self.payload["cpu_sparse_lookup_benchmark"] = benchmark_sparse_cpu_lookup(
                self.model,
                bench_batch["input_ids"].to(input_device(self.model)),
            )
            self._save()

    def run_bpb_modes(self) -> None:
        """
        Evaluate 4-domain BPB and PopQA answer BPB for every selected mode with incremental persistence.
        """
        active = [s for s in self.specs if not self.only_modes or s.name in self.only_modes]
        for spec in active:
            done_domains = all(spec.name in self.payload["domain_bpb_by_mode"][d] for d in self.data["domains"])
            if done_domains and spec.name in self.payload["popqa_bpb_by_mode"]:
                continue
            _prepare_controller_for_spec(self.controller, spec, self.ckpts, self.ple_snapshot)
            for d_name, d_texts in self.data["domains"].items():
                self.payload["domain_bpb_by_mode"][d_name][spec.name] = eval_bpb_stream(
                    self.model, self.tokenizer, self.controller, d_texts, spec, self.args.batch_size,
                )
            self.payload["popqa_bpb_by_mode"][spec.name] = eval_popqa_causal_bpb(
                self.model, self.tokenizer, self.controller, self.data["popqa"], spec, self.args.batch_size,
            )
            fw_r = self.payload["domain_bpb_by_mode"]["fineweb_en"][spec.name]
            zh_r = self.payload["domain_bpb_by_mode"]["chinese_zh"][spec.name]
            cd_r = self.payload["domain_bpb_by_mode"]["python_code"][spec.name]
            ma_r = self.payload["domain_bpb_by_mode"]["math_gsm8k"][spec.name]
            pq_r = self.payload["popqa_bpb_by_mode"][spec.name]
            print(
                f"[rev] Mode {spec.name:28s} | rate={fw_r['realized_lookup_rate']:.3f} | "
                f"EN={fw_r['bpb']:.4f} | ZH={zh_r['bpb']:.4f} | CODE={cd_r['bpb']:.4f} | "
                f"MATH={ma_r['bpb']:.4f} | PopQA={pq_r['all_bpb']:.4f}",
                flush=True,
            )
            self._save()

    def _run_paws_wic_probes(self, modes: list[str]) -> None:
        """
        Evaluate 5-fold BOS-excluded PAWS and WiC linear probes across representation audit modes.
        """
        if not (self.data["paws"] and self.data["wic"]):
            return
        paws_labels = np.array([int(r["label"]) for r in self.data["paws"]], dtype=np.int64)
        wic_labels = np.array([int(r["label"]) for r in self.data["wic"]], dtype=np.int64)
        for m_name in modes:
            if m_name in self.payload["paws_probes"] and m_name in self.payload["wic_probes"]:
                continue
            t0 = time.time()
            spec = self.specs_by_name[m_name]
            _prepare_controller_for_spec(self.controller, spec, self.ckpts, self.ple_snapshot)
            self.controller.spec = spec
            p1, _ = run_forward_collect_layers(self.model, self.tokenizer, self.tap, [r["sentence1"] for r in self.data["paws"]], self.args.batch_size, 128)
            p2, _ = run_forward_collect_layers(self.model, self.tokenizer, self.tap, [r["sentence2"] for r in self.data["paws"]], self.args.batch_size, 128)
            self.payload["paws_probes"][m_name] = compute_pair_probes(p1, p2, paws_labels)

            w1, _ = run_forward_collect_layers(self.model, self.tokenizer, self.tap, [r["sentence1"] for r in self.data["wic"]], self.args.batch_size, 128)
            w2, _ = run_forward_collect_layers(self.model, self.tokenizer, self.tap, [r["sentence2"] for r in self.data["wic"]], self.args.batch_size, 128)
            self.payload["wic_probes"][m_name] = compute_pair_probes(w1, w2, wic_labels)

            p_peak = max(r["layer_acc"] for r in self.payload["paws_probes"][m_name])
            w_peak = max(r["layer_acc"] for r in self.payload["wic_probes"][m_name])
            print(f"[rev] Probes      mode={m_name:26s} | PAWS={p_peak:.3f} | WiC={w_peak:.3f} | {time.time() - t0:.1f}s", flush=True)
            self._save()

    def run_geometry_stability_and_probes(self) -> None:
        """
        Evaluate 40-layer depth geometry, dense-lookup drift, 5-corruption Noisy HellaSwag stability,
        and optional PAWS/WiC probing across selected modes.
        """
        modes = list(self.only_modes) if self.only_modes else [m for m in REPR_PROBE_MODES if m in self.specs_by_name]
        stab_rows = self.data["noisy_hellaswag"][: self.args.max_stab] if self.args.max_stab > 0 else self.data["noisy_hellaswag"]
        clean_texts = [r["ctx_clean"] for r in stab_rows]

        rng = random.Random(42)
        shuf_texts = [shuffle_words(t, rng) for t in clean_texts]
        shuf_layers_on: list[np.ndarray] | None = None
        clean_ref_on: list[np.ndarray] | None = None

        need_geom = any(m not in self.payload["depth_geometry_by_mode"] or m not in self.payload["dechunk_noisy_stability"] for m in modes)
        if need_geom and clean_texts:
            _prepare_controller_for_spec(self.controller, self.specs_by_name["on"], self.ckpts, self.ple_snapshot)
            self.controller.spec = self.specs_by_name["on"]
            if "on" in modes:
                shuf_layers_on, _ = run_forward_collect_layers(self.model, self.tokenizer, self.tap, shuf_texts, self.args.batch_size, 128)
            clean_ref_on, _ = run_forward_collect_layers(self.model, self.tokenizer, self.tap, clean_texts, self.args.batch_size, 128)

        for m_name in modes:
            if m_name in self.payload["depth_geometry_by_mode"] and m_name in self.payload["dechunk_noisy_stability"]:
                continue
            t0 = time.time()
            spec = self.specs_by_name[m_name]
            _prepare_controller_for_spec(self.controller, spec, self.ckpts, self.ple_snapshot)
            self.controller.spec = spec
            self.controller.reset_stats()

            clean_layers = clean_ref_on if (m_name == "on" and clean_ref_on is not None) else run_forward_collect_layers(
                self.model, self.tokenizer, self.tap, clean_texts, self.args.batch_size, 128
            )[0]
            self.payload["depth_geometry_by_mode"][m_name] = compute_depth_geometry(
                clean_layers, shuf_layers_on if m_name == "on" else None
            )
            if m_name != "on" and clean_ref_on is not None:
                self.payload["drift_by_mode"][m_name] = compute_layer_drift(clean_ref_on, clean_layers)

            pert_layers = {
                pmode: run_forward_collect_layers(
                    self.model, self.tokenizer, self.tap, [r["perturbations"][pmode] for r in stab_rows], self.args.batch_size, 160
                )[0]
                for pmode in PERTURBATION_MODES
            }
            curves = score_perturbation_curves(clean_layers, pert_layers)
            self.payload["dechunk_noisy_stability"][m_name] = curves
            mid = len(curves) // 2
            l_mid_aniso = self.payload["depth_geometry_by_mode"][m_name][mid]["anisotropy"]
            print(
                f"[rev] Repr/Stab   mode={m_name:28s} | L{mid}_aniso={l_mid_aniso:.3f} "
                f"| L{mid}_stab={curves[mid]['cos_mean']:.3f} | {time.time() - t0:.1f}s",
                flush=True,
            )
            self._save()

        if self.args.skip_probes != "yes":
            self._run_paws_wic_probes(modes)

    def run_downstream(self, mode_filter: set[str] | None = None) -> None:
        """
        Evaluate real 6-task downstream accuracy across selected modes in paper priority order.
        """
        rank = {name: i for i, name in enumerate(DOWNSTREAM_PRIORITY)}
        ordered_specs = sorted(self.specs, key=lambda s: rank.get(s.name, len(rank)))
        active_filter = set(self.only_modes) if self.only_modes else mode_filter
        for spec in ordered_specs:
            if active_filter is not None and spec.name not in active_filter:
                continue
            if spec.name in self.payload["downstream_by_mode"]:
                continue
            t0 = time.time()
            _prepare_controller_for_spec(self.controller, spec, self.ckpts, self.ple_snapshot)
            res = eval_downstream_suite(self.model, self.tokenizer, self.controller, self.data, spec, self.args.batch_size)
            self.payload["downstream_by_mode"][spec.name] = res
            print(
                f"[rev] Downstream  mode={spec.name:28s} | mean={res['mean_6task_acc']:.3f} | "
                f"HS={res['hellaswag_clean']:.3f} | Drop={res['noisy_hs_drop']:.3f} | "
                f"Ant={res['noisy_hs_antspeak']:.3f} | ARC={res['arc_challenge']:.3f} | "
                f"ZH={res['xwinograd_zh']:.3f} | NevIR={res['nevir_pairwise']:.3f} | {time.time() - t0:.1f}s",
                flush=True,
            )
            self._save()

    def run(self) -> Path:
        """
        Execute all requested stages end-to-end and release GPU memory.
        """
        if self.args.skip_anatomy != "yes":
            self.run_gate_anatomy_and_cpu_bench()
        self.run_bpb_modes()
        if self.only_modes:
            self.run_downstream()
            self.run_geometry_stability_and_probes()
        else:
            self.run_downstream(mode_filter=set(CORE_DOWNSTREAM_MODES))
            self.run_geometry_stability_and_probes()
            self.run_downstream()
        self._save()
        print(f"[rev] Wrote complete reviewer suite JSON to {self.out_path} ({time.time() - self.t_start:.1f}s)", flush=True)

        self.tap.detach()
        del self.model
        gc.collect()
        torch.cuda.empty_cache()
        return self.out_path


def parse_args() -> argparse.Namespace:
    """
    Parse CLI options for the Qwen4 / Qwen3.8 reviewer-grounding evaluation suite.
    """
    parser = argparse.ArgumentParser(description="Run Qwen4 / Qwen3.8 Engram reviewer-grounding experiments.")
    parser.add_argument("--model-id", default="Qwen/Qwen4-35B-A3B-FP8")
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--out-name", default="qwen4_reviewer_suite.json")
    parser.add_argument("--offload-dir", type=Path, default=Path("/content/offload"))
    parser.add_argument("--lut-cache-dir", type=Path, default=Path(".cache/qwen38_lut"))
    parser.add_argument("--gpu-layers", type=int, default=40)
    parser.add_argument("--cpu-layers", type=int, default=0)
    parser.add_argument("--expert-quant", choices=("auto", "none", "nf4"), default="auto")
    parser.add_argument("--cluster-auto", choices=("yes", "no"), default="no")
    parser.add_argument("--brm-ckpt-n4", default="")
    parser.add_argument("--brm-ckpt-n2", default="")
    parser.add_argument("--brm-ckpt-postgate", default="")
    parser.add_argument("--stride-ckpt-n4", default="")
    parser.add_argument("--only-modes", default="")
    parser.add_argument("--skip-anatomy", choices=("yes", "no"), default="no")
    parser.add_argument("--skip-probes", choices=("yes", "no"), default="no")
    parser.add_argument("--max-domain-docs", type=int, default=DEFAULT_DOMAIN_DOCS)
    parser.add_argument("--max-popqa", type=int, default=DEFAULT_POPQA_ROWS)
    parser.add_argument("--max-mc", type=int, default=DEFAULT_MC_ROWS)
    parser.add_argument("--max-hellaswag", type=int, default=DEFAULT_HELLASWAG_ROWS)
    parser.add_argument("--max-xwinograd", type=int, default=DEFAULT_XWINOGRAD_ROWS)
    parser.add_argument("--max-probe", type=int, default=DEFAULT_PROBE_ROWS)
    parser.add_argument("--max-stab", type=int, default=160)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--resume", choices=("yes", "no"), default="yes")
    return parser.parse_args()


def main() -> None:
    """
    Entry point for the unified Qwen4 / Qwen3.8 reviewer-grounding evaluation suite.
    """
    Qwen4ReviewerSuiteRunner(parse_args()).run()


if __name__ == "__main__":
    main()
