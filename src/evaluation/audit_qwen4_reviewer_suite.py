"""
Reviewer-grounding evaluation suite for official Qwen/Qwen4-35B-A3B-FP8.

Executes four reviewer-driven experiments in one GPU pass:
1. Five-domain Layer-2 gate & 4-stream anatomy (`fineweb_en`, `chinese`, `python_code`,
   `math_gsm8k`, and `popqa` subject-entity vs. boilerplate across four `s_pop` quartiles).
2. Evaluation of unsupervised official `goombalab/hnet` `RoutingModule` checkpoints (native
   `p_t > 0.5`) comparing hard zeroing vs. forward-fill vs. verbatim H-Net `DeChunkLayer` EMA
   on held-out BPB and 40-layer Noisy HellaSwag representation stability.
3. Compression baselines (`int4_all`, `int2_all`, `gaterq_mixed_25`) stacked with trained
   H-Net boundary routing (`hnet_learned_{50,25}_int4`) plus live CPU-to-GPU sparse gather
   wall-clock bandwidth profiling on the real 20.48 GB FP8 table.
4. Real downstream task accuracy (`acc_norm` / pairwise accuracy) across six off-the-shelf
   benchmarks (`HellaSwag`, `Noisy HellaSwag drop & antspeak`, `ARC-Challenge`, `NevIR`,
   and `XWinograd-zh`).

Usage:
    python -m evaluation.audit_qwen4_reviewer_suite \
        --model-id Qwen/Qwen4-35B-A3B-FP8 \
        --data-dir .cache/data \
        --out-dir .cache/runs/qwen4_reviewer
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from datasets import load_dataset

from evaluation.analyze_representations import PERTURBATION_MODES, read_jsonl
from evaluation.audit_qwen4_engram import (
    LayerTapCollector,
    accumulate_batch_bpb,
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
)
from memory.official_hnet import RoutingModule


def _select_split(dataset, cap: int):
    """
    Return the full dataset split when `cap <= 0`, otherwise the first `cap` examples.
    """
    return dataset if cap <= 0 else dataset.select(range(min(cap, len(dataset))))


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
        lm_dev = next(model.lm_head.parameters()).device
        row_logits = model.lm_head(h_sel.to(lm_dev)).float()
        return float(F.cross_entropy(row_logits, row_targets.to(lm_dev), reduction="sum").item())
    assert logits is not None
    row_logits = logits[row_idx, :-1, :][sel_mask].float()
    return float(F.cross_entropy(row_logits, row_targets.to(row_logits.device), reduction="sum").item())


def _load_downstream_benchmarks(data_dir: Path, max_mc: int, max_hellaswag: int | None = None) -> dict:
    """
    Load the six off-the-shelf downstream splits (`<= 0` loads the entire official test/val split).
    """
    hs_cap = max_mc if max_hellaswag is None else max_hellaswag
    noisy_rows = read_jsonl(data_dir / "noisy_hellaswag_val.jsonl", hs_cap)
    nevir_rows = read_jsonl(data_dir / "nevir_test.jsonl", max_mc)

    arc_ds = load_dataset("allenai/ai2_arc", "ARC-Challenge", split="test")
    arc_rows = [
        {
            "ctx": f"Question: {r['question']}\nAnswer:",
            "endings": r["choices"]["text"],
            "label": r["choices"]["label"].index(r["answerKey"]),
        }
        for r in _select_split(arc_ds, max_mc)
    ]

    xw_ds = load_dataset("Muennighoff/xwinograd", "zh", split="test")
    xw_rows = [
        {
            "sentences": [r["sentence"].replace("_", r["option1"]), r["sentence"].replace("_", r["option2"])],
            "label": int(r["answer"]) - 1,
        }
        for r in _select_split(xw_ds, max_mc)
    ]
    return {
        "noisy_hellaswag": noisy_rows,
        "nevir": nevir_rows,
        "arc_challenge": arc_rows,
        "xwinograd_zh": xw_rows,
    }


def load_multidomain_and_downstream(
    data_dir: Path,
    max_mc: int,
    max_popqa: int,
    max_domain_docs: int = 0,
    max_hellaswag: int | None = None,
) -> dict:
    """
    Load disjoint FineWeb-Edu calibration/eval splits, full MBPP/GSM8K/Chinese prose splits,
    and six off-the-shelf downstream benchmarks (`<= 0` uses entire official splits).
    """
    fw_all = [row["text"][:1000] for row in read_jsonl(data_dir / "fineweb_edu_stream.jsonl", 0)]
    assert len(fw_all) >= 220, f"need >=220 FineWeb-Edu docs for disjoint cal+eval, got {len(fw_all)}"
    if len(fw_all) >= 700:
        fw_cap = 500 if max_domain_docs <= 0 else min(max_domain_docs, 500)
        fw_eval, fw_cal = fw_all[:fw_cap], fw_all[500:700]
    else:
        fw_cap = 96 if max_domain_docs <= 0 else min(max_domain_docs, 96)
        fw_eval, fw_cal = fw_all[:fw_cap], fw_all[100:240]

    zh_cap = 500 if max_domain_docs <= 0 else max_domain_docs
    zh_stream = load_dataset("HuggingFaceFW/fineweb-2", name="cmn_Hani", split="train", streaming=True)
    zh_texts = [ex["text"][:450] for _, ex in zip(range(zh_cap), zh_stream)]

    mbpp = load_dataset("google-research-datasets/mbpp", "full", split="test")
    code_texts = [f"# {r['text']}\n{r['code']}"[:900] for r in _select_split(mbpp, max_domain_docs)]

    gsm = load_dataset("openai/gsm8k", "main", split="test")
    math_texts = [f"Question: {r['question']}\nSolution: {r['answer']}"[:900] for r in _select_split(gsm, max_domain_docs)]

    popqa_ds = load_dataset("akariasai/PopQA", split="test")
    popqa_rows = [
        {"question": r["question"], "subj": r["subj"], "possible_answers": r["possible_answers"], "s_pop": int(r["s_pop"])}
        for r in _select_split(popqa_ds, max_popqa)
    ]

    data = _load_downstream_benchmarks(data_dir, max_mc, max_hellaswag=max_hellaswag)
    data["fw_cal"] = fw_cal
    data["popqa"] = popqa_rows
    data["domains"] = {
        "fineweb_en": fw_eval,
        "chinese_zh": zh_texts,
        "python_code": code_texts,
        "math_gsm8k": math_texts,
    }
    return data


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
    Compute mean/std/quantiles, 4-stream HC averages, and zero-shot/learned H-Net correlations.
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
                rec["valid_mask"][idx].astype(bool), rec["alpha_mean"][idx], rec["alpha_streams"][idx],
                offsets[idx], p_char_end, s_start, s_end,
            )
            ent_g.append(eg)
            boil_g.append(bg)
            ans_g.append(ag)
            ent_streams.append(es)
            spops.append(spop)

    controller.record_gate = False
    return summarize_popqa_quartiles(ent_g, boil_g, ans_g, ent_streams, spops)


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
        for i, orig_idx in enumerate(batch_idx):
            vm = mask[i, 1:].to(ref_dev).bool()
            cm = vm.clone()
            cm[: max(pl[i] - 1, 0)] = False
            if not cm.any():
                cm = vm
            row_t = ids[i, 1:].to(ref_dev)[cm]
            loss_sum = _row_ce_sum(model, last_h, logits, i, cm, row_t)
            n_bytes = max(len(tokenizer.decode(row_t.cpu().tolist()).encode("utf-8")), 1)
            out_bpb[orig_idx] = (loss_sum / math.log(2.0)) / n_bytes
    return out_bpb


def _eval_mc_acc_norm(
    model,
    tokenizer,
    rows: list[dict],
    ctx_key: str,
    batch_size: int,
    pert_key: str | None = None,
) -> float:
    """
    Evaluate multiple-choice `acc_norm` accuracy using byte-normalized continuation BPB.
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
    correct, pos = 0, 0
    for cnt, gold in zip(counts, labels):
        correct += int(int(np.argmin(scores[pos : pos + cnt])) == gold)
        pos += cnt
    return correct / max(len(labels), 1)


def eval_downstream_suite(
    model,
    tokenizer,
    controller: Qwen4ExtendedEngramController,
    data: dict,
    spec: ModeSpec,
    batch_size: int,
) -> dict[str, float]:
    """
    Evaluate real downstream accuracy (`acc_norm` / pairwise accuracy) on loaded standard benchmarks.
    """
    controller.spec = spec
    controller.reset_stats()

    out: dict[str, float] = {}
    if data["noisy_hellaswag"]:
        out["hellaswag_clean"] = _eval_mc_acc_norm(model, tokenizer, data["noisy_hellaswag"], "ctx_clean", batch_size)
        out["noisy_hs_drop"] = _eval_mc_acc_norm(model, tokenizer, data["noisy_hellaswag"], "ctx_clean", batch_size, pert_key="drop")
        out["noisy_hs_antspeak"] = _eval_mc_acc_norm(model, tokenizer, data["noisy_hellaswag"], "ctx_clean", batch_size, pert_key="antspeak")
    if data["arc_challenge"]:
        out["arc_challenge"] = _eval_mc_acc_norm(model, tokenizer, data["arc_challenge"], "ctx", batch_size)
    if data["xwinograd_zh"]:
        xw_prompts = ["" for r in data["xwinograd_zh"] for _ in r["sentences"]]
        xw_conts = [s for r in data["xwinograd_zh"] for s in r["sentences"]]
        xw_scores = score_continuations_bpb(model, tokenizer, xw_prompts, xw_conts, batch_size)
        out["xwinograd_zh"] = sum(
            int(int(np.argmin(xw_scores[2 * i : 2 * i + 2])) == r["label"]) for i, r in enumerate(data["xwinograd_zh"])
        ) / max(len(data["xwinograd_zh"]), 1)
    if data["nevir"]:
        nev_p, nev_c = [], []
        for r in data["nevir"]:
            nev_p.extend([f"Document: {r['doc1'][:400]}\nQuery:", f"Document: {r['doc2'][:400]}\nQuery:"])
            nev_c.extend([r["q1"], r["q1"]])
            nev_p.extend([f"Document: {r['doc2'][:400]}\nQuery:", f"Document: {r['doc1'][:400]}\nQuery:"])
            nev_c.extend([r["q2"], r["q2"]])
        nev_s = score_continuations_bpb(model, tokenizer, nev_p, nev_c, batch_size)
        out["nevir_pairwise"] = sum(
            int((nev_s[4 * i] < nev_s[4 * i + 1]) and (nev_s[4 * i + 2] < nev_s[4 * i + 3]))
            for i in range(len(data["nevir"]))
        ) / max(len(data["nevir"]), 1)

    task_vals = list(out.values())
    out["mean_6task_acc"] = float(np.mean(task_vals)) if task_vals else 0.0
    out["realized_lookup_rate"] = controller.realized_lookup_rate()
    return out


def _build_mode_specs(
    tau_z25: float,
    tau_o25: float,
    has_router_n2: bool,
    has_router_n4: bool,
) -> list[ModeSpec]:
    """
    Construct the strictly causal routing, dechunking, and quantization mode specifications
    using official `goombalab/hnet` `RoutingModule` (`p_t > 0.5`) and rate-matched controls.
    """
    specs = [
        ModeSpec("on", "all", "zero", 8, 0.0, 1.0),
        ModeSpec("int4_all", "all", "zero", 4, 0.0, 1.0),
        ModeSpec("int2_all", "all", "zero", 2, 0.0, 1.0),
        ModeSpec("gaterq_mixed_25", "gaterq_mixed", "zero", 8, tau_o25, 1.0),
    ]
    if has_router_n2:
        specs.extend([
            ModeSpec("hnet_official_50", "hnet_official", "zero", 8, 0.5, 0.50),
            ModeSpec("hnet_official_50_int4", "hnet_official", "zero", 4, 0.5, 0.50),
            ModeSpec("hnet_official_ffill_50", "hnet_official", "ffill", 8, 0.5, 0.50),
            ModeSpec("hnet_official_ema_50", "hnet_official", "ema", 8, 0.5, 0.50),
            ModeSpec("hnet_official_ema_50_int4", "hnet_official", "ema", 4, 0.5, 0.50),
        ])
    specs.append(ModeSpec("gate_oracle_causal_25", "gate_oracle", "zero", 8, tau_o25, 0.25))
    if has_router_n4:
        specs.extend([
            ModeSpec("hnet_official_25", "hnet_official", "zero", 8, 0.5, 0.25),
            ModeSpec("hnet_official_25_int4", "hnet_official", "zero", 4, 0.5, 0.25),
            ModeSpec("hnet_official_ffill_25", "hnet_official", "ffill", 8, 0.5, 0.25),
            ModeSpec("hnet_official_ema_25", "hnet_official", "ema", 8, 0.5, 0.25),
            ModeSpec("hnet_official_ema_25_int4", "hnet_official", "ema", 4, 0.5, 0.25),
        ])
    specs.extend([
        ModeSpec("hnet_zero_25", "hnet_zero", "zero", 8, tau_z25, 0.25),
        ModeSpec("hnet_zero_ffill_25", "hnet_zero", "ffill", 8, tau_z25, 0.25),
        ModeSpec("fixed_stride_25", "fixed_stride", "zero", 8, 0.0, 0.25),
        ModeSpec("fixed_stride_ffill_25", "fixed_stride", "ffill", 8, 0.0, 0.25),
        ModeSpec("random_causal_25", "random_causal", "zero", 8, 0.0, 0.25),
        ModeSpec("random_causal_ffill_25", "random_causal", "ffill", 8, 0.0, 0.25),
        ModeSpec("off", "off", "zero", 8, 0.0, 0.0),
    ])
    return specs


def _load_official_router_ckpt(ckpt_path: str, hidden_size: int, device: torch.device) -> RoutingModule | None:
    """
    Load a trained verbatim `goombalab/hnet` `RoutingModule` state dict if a path is given.
    """
    if not ckpt_path:
        return None
    path = Path(ckpt_path)
    assert path.is_file(), f"official H-Net router checkpoint not found: {path}"
    router = RoutingModule(d_model=hidden_size).to(device)
    router.load_state_dict(torch.load(path, map_location=device, weights_only=True))
    return router.eval()


def _attach_router_for_spec(
    controller: Qwen4ExtendedEngramController,
    spec: ModeSpec,
    routers: dict[str, RoutingModule | None],
) -> None:
    """
    Bind the matching `N=2` or `N=4` official `RoutingModule` onto `controller` before running `spec`.
    """
    if spec.router != "hnet_official":
        return
    key = "n2" if spec.target_rate >= 0.4 else "n4"
    controller.official_router = routers[key]


def calibrate_and_build_specs(
    model,
    tokenizer,
    controller: Qwen4ExtendedEngramController,
    fw_cal: list[str],
    batch_size: int,
    hnet_ckpt_n4: str = "",
    hnet_ckpt_n2: str = "",
) -> tuple[list[ModeSpec], dict[str, RoutingModule | None], dict]:
    """
    Calibrate zero-shot and gate-oracle scalar thresholds on disjoint FineWeb-Edu docs and
    load optional unsupervised official `goombalab/hnet` `RoutingModule` checkpoints.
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
    tau_z50, tau_z25 = float(np.quantile(pz_cat, 0.50)), float(np.quantile(pz_cat, 0.75))
    tau_o25 = float(np.quantile(a_cat, 0.75))

    ple_dev = next(controller.ple.norm_conv.parameters()).device
    d_hid = int(controller.ple.hidden_size)
    routers = {
        "n4": _load_official_router_ckpt(hnet_ckpt_n4, d_hid, ple_dev),
        "n2": _load_official_router_ckpt(hnet_ckpt_n2, d_hid, ple_dev),
    }
    controller.official_router = routers["n4"]

    cal_meta = {
        "hnet_ckpt_n4": hnet_ckpt_n4,
        "hnet_ckpt_n2": hnet_ckpt_n2,
        "router_params": sum(p.numel() for p in routers["n4"].parameters()) if routers["n4"] is not None else 0,
        "tau_zero_50": tau_z50,
        "tau_zero_25": tau_z25,
        "tau_oracle_25": tau_o25,
    }
    specs = _build_mode_specs(tau_z25, tau_o25, routers["n2"] is not None, routers["n4"] is not None)
    return specs, routers, cal_meta


def eval_dechunk_stability(
    model,
    tokenizer,
    controller: Qwen4ExtendedEngramController,
    tap: LayerTapCollector,
    noisy_rows: list[dict],
    specs_by_name: dict[str, ModeSpec],
    routers: dict[str, RoutingModule | None],
    batch_size: int,
    max_stab: int = 256,
) -> dict[str, list[dict]]:
    """
    Compare 40-layer Noisy HellaSwag clean-vs-corrupted stability across hard zeroing,
    forward-fill, official H-Net EMA dechunking, INT4, and GateRQ mixed precision.
    """
    target_modes = [
        m
        for m in (
            "on",
            "int4_all",
            "gaterq_mixed_25",
            "hnet_official_50",
            "hnet_official_ffill_50",
            "hnet_official_ema_50_int4",
            "hnet_official_25",
            "hnet_official_ffill_25",
            "hnet_official_ema_25_int4",
            "fixed_stride_ffill_25",
            "off",
        )
        if m in specs_by_name
    ]
    stab_rows = noisy_rows if max_stab <= 0 else noisy_rows[:max_stab]
    clean_texts = [r["ctx_clean"] for r in stab_rows]
    out = {}
    for m_name in target_modes:
        t0 = time.time()
        spec = specs_by_name[m_name]
        _attach_router_for_spec(controller, spec, routers)
        controller.spec = spec
        controller.reset_stats()
        clean_layers, _ = run_forward_collect_layers(model, tokenizer, tap, clean_texts, batch_size, 128)
        pert_layers = {}
        for pmode in PERTURBATION_MODES:
            p_texts = [r["perturbations"][pmode] for r in stab_rows]
            pert_layers[pmode], _ = run_forward_collect_layers(model, tokenizer, tap, p_texts, batch_size, 160)
        curves = score_perturbation_curves(clean_layers, pert_layers)
        out[m_name] = curves
        mid = len(curves) // 2
        print(
            f"[rev] Noisy stab  mode={m_name:24s} | L{mid}={curves[mid]['cos_mean']:.3f} | "
            f"L{len(curves)-1}={curves[-1]['cos_mean']:.3f} | {time.time()-t0:.1f}s",
            flush=True,
        )
    return out


def parse_args() -> argparse.Namespace:
    """
    Parse CLI options for the Qwen4 / Qwen3.8 reviewer-grounding evaluation suite.
    """
    parser = argparse.ArgumentParser(description="Run Qwen4 / Qwen3.8 Engram reviewer-grounding experiments.")
    parser.add_argument("--model-id", default="Qwen/Qwen4-35B-A3B-FP8")
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--offload-dir", type=Path, default=Path("/content/offload"))
    parser.add_argument("--gpu-layers", type=int, default=40)
    parser.add_argument("--cpu-layers", type=int, default=0)
    parser.add_argument("--cluster-auto", choices=("yes", "no"), default="no")
    parser.add_argument("--hnet-ckpt-n4", default="")
    parser.add_argument("--hnet-ckpt-n2", default="")
    parser.add_argument("--max-mc", type=int, default=0)
    parser.add_argument("--max-hellaswag", type=int, default=-1)
    parser.add_argument("--max-popqa", type=int, default=0)
    parser.add_argument("--max-domain-docs", type=int, default=0)
    parser.add_argument("--max-stab", type=int, default=256)
    parser.add_argument("--batch-size", type=int, default=16)
    return parser.parse_args()


def run_domain_and_bpb_experiments(
    model,
    tokenizer,
    controller: Qwen4ExtendedEngramController,
    data: dict,
    specs: list[ModeSpec],
    routers: dict[str, RoutingModule | None],
    batch_size: int,
    tau_zero_25: float,
) -> tuple[dict, dict, dict, dict]:
    """
    Run 5-domain gate anatomy, official H-Net concept clustering, plus all strictly causal modes.
    """
    specs_by_name = {s.name: s for s in specs}
    controller.official_router = routers["n4"]
    domain_anatomy = {}
    for d_name, d_texts in data["domains"].items():
        res = eval_bpb_stream(
            model, tokenizer, controller, d_texts, specs_by_name["on"], batch_size, record_gate=True, cluster_tau=tau_zero_25
        )
        domain_anatomy[d_name] = res
        gs = res["gate_summary"]
        cc = res["concept_clustering"]["hnet_official_25"]
        sc = res["concept_clustering"]["fixed_stride_25"]
        print(
            f"[rev] Domain {d_name:12s} | BPB={res['bpb']:.4f} | gate={gs['gate_mean']:.4f} | "
            f"r_zero={gs['pearson_zero_hnet']:+.3f} | r_off={gs.get('pearson_official_hnet', 0.0):+.3f} | "
            f"cluster_gap={cc['semantic_clustering_gap']:+.3f} (stride={sc['semantic_clustering_gap']:+.3f}) | "
            f"streams={[round(x, 4) for x in gs['stream_gate_means']]}",
            flush=True,
        )
    popqa_entity = eval_popqa_entity_anatomy(model, tokenizer, controller, data["popqa"], batch_size)
    print(
        f"[rev] PopQA entity | ent={popqa_entity['overall_entity_gate']:.4f} | "
        f"boil={popqa_entity['overall_boilerplate_gate']:.4f} | ans={popqa_entity['overall_answer_gate']:.4f} | "
        f"r(ent,log_pop)={popqa_entity['pearson_entity_gate_vs_log_spop']:+.3f}",
        flush=True,
    )

    domain_bpb = {d: {} for d in data["domains"]}
    popqa_bpb = {}
    for spec in specs:
        _attach_router_for_spec(controller, spec, routers)
        for d_name, d_texts in data["domains"].items():
            domain_bpb[d_name][spec.name] = eval_bpb_stream(model, tokenizer, controller, d_texts, spec, batch_size)
        popqa_bpb[spec.name] = eval_popqa_causal_bpb(model, tokenizer, controller, data["popqa"], spec, batch_size)
        fw_r, zh_r, cd_r = domain_bpb["fineweb_en"][spec.name], domain_bpb["chinese_zh"][spec.name], domain_bpb["python_code"][spec.name]
        print(
            f"[rev] Mode {spec.name:24s} | rate={fw_r['realized_lookup_rate']:.3f} | "
            f"EN={fw_r['bpb']:.4f} | ZH={zh_r['bpb']:.4f} | CODE={cd_r['bpb']:.4f} | PopQA={popqa_bpb[spec.name]['all_bpb']:.4f}",
            flush=True,
        )
    return domain_anatomy, popqa_entity, domain_bpb, popqa_bpb


def run_downstream_experiments(
    model,
    tokenizer,
    controller: Qwen4ExtendedEngramController,
    data: dict,
    specs_by_name: dict[str, ModeSpec],
    routers: dict[str, RoutingModule | None],
    batch_size: int,
    out_path: Path | None = None,
    payload: dict | None = None,
) -> dict[str, dict[str, float]]:
    """
    Evaluate real downstream accuracy across key modes on all 6 standard benchmarks.
    """
    ds_modes = [
        m
        for m in (
            "on",
            "int4_all",
            "gaterq_mixed_25",
            "hnet_official_50",
            "hnet_official_ema_50_int4",
            "hnet_official_25",
            "hnet_official_ema_25",
            "hnet_official_ema_25_int4",
            "hnet_zero_ffill_25",
            "fixed_stride_ffill_25",
            "random_causal_ffill_25",
            "off",
        )
        if m in specs_by_name
    ]
    out = {}
    for m_name in ds_modes:
        t0 = time.time()
        spec = specs_by_name[m_name]
        _attach_router_for_spec(controller, spec, routers)
        res = eval_downstream_suite(model, tokenizer, controller, data, spec, batch_size)
        out[m_name] = res
        print(
            f"[rev] Downstream {m_name:24s} | mean={res['mean_6task_acc']:.3f} | HS={res['hellaswag_clean']:.3f} | "
            f"Drop={res['noisy_hs_drop']:.3f} | Ant={res['noisy_hs_antspeak']:.3f} | "
            f"ARC={res['arc_challenge']:.3f} | ZH={res['xwinograd_zh']:.3f} | NevIR={res['nevir_pairwise']:.3f} | {time.time()-t0:.1f}s",
            flush=True,
        )
        if out_path is not None and payload is not None:
            payload["downstream_by_mode"] = out
            out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return out


def main() -> None:
    """
    Execute all four reviewer-grounding experiments on official Qwen4 / Qwen3.8 Engram models.
    """
    args = parse_args()
    t_start = time.time()
    cluster_flag = args.cluster_auto == "yes"
    print(f"[rev] Loading {args.model_id} (gpu={args.gpu_layers}, cpu={args.cpu_layers}, cluster={cluster_flag})...", flush=True)
    model, tokenizer = load_qwen_engram_model(args.model_id, args.offload_dir, args.gpu_layers, args.cpu_layers, cluster_flag)
    controller = Qwen4ExtendedEngramController(model)
    tap = LayerTapCollector(model)
    tap.attach()
    print(f"[rev] Loaded in {time.time()-t_start:.1f}s | GPU VRAM={torch.cuda.memory_allocated()/1e9:.2f} GB", flush=True)

    hs_cap = None if args.max_hellaswag < 0 else args.max_hellaswag
    data = load_multidomain_and_downstream(args.data_dir, args.max_mc, args.max_popqa, args.max_domain_docs, hs_cap)
    specs, routers, cal_meta = calibrate_and_build_specs(
        model,
        tokenizer,
        controller,
        data["fw_cal"],
        args.batch_size,
        hnet_ckpt_n4=args.hnet_ckpt_n4,
        hnet_ckpt_n2=args.hnet_ckpt_n2,
    )
    specs_by_name = {s.name: s for s in specs}
    print(
        f"[rev] Dataset counts: EN={len(data['domains']['fineweb_en'])}, ZH={len(data['domains']['chinese_zh'])}, "
        f"MBPP={len(data['domains']['python_code'])}, GSM8K={len(data['domains']['math_gsm8k'])}, "
        f"PopQA={len(data['popqa'])}, ARC={len(data['arc_challenge'])}, XW-ZH={len(data['xwinograd_zh'])}, "
        f"NevIR={len(data['nevir'])}, NoisyHS={len(data['noisy_hellaswag'])}",
        flush=True,
    )

    args.out_dir.mkdir(parents=True, exist_ok=True)
    out_path = args.out_dir / "qwen4_reviewer_suite.json"
    payload = {
        "model_id": args.model_id,
        "calibration_router": cal_meta,
        "dataset_counts": {
            "fineweb_en": len(data["domains"]["fineweb_en"]),
            "chinese_zh": len(data["domains"]["chinese_zh"]),
            "python_code": len(data["domains"]["python_code"]),
            "math_gsm8k": len(data["domains"]["math_gsm8k"]),
            "popqa": len(data["popqa"]),
            "arc_challenge": len(data["arc_challenge"]),
            "xwinograd_zh": len(data["xwinograd_zh"]),
            "nevir": len(data["nevir"]),
            "noisy_hellaswag": len(data["noisy_hellaswag"]),
        },
    }

    domain_anatomy, popqa_entity, domain_bpb, popqa_bpb = run_domain_and_bpb_experiments(
        model, tokenizer, controller, data, specs, routers, args.batch_size, cal_meta["tau_zero_25"]
    )
    bench_batch = tokenizer(data["domains"]["fineweb_en"][:16], return_tensors="pt", padding=True, truncation=True, max_length=160)
    payload.update({
        "domain_anatomy": domain_anatomy,
        "popqa_entity_anatomy": popqa_entity,
        "domain_bpb_by_mode": domain_bpb,
        "popqa_bpb_by_mode": popqa_bpb,
        "cpu_sparse_lookup_benchmark": benchmark_sparse_cpu_lookup(model, bench_batch["input_ids"].to(input_device(model))),
    })
    out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    payload["dechunk_noisy_stability"] = eval_dechunk_stability(
        model, tokenizer, controller, tap, data["noisy_hellaswag"], specs_by_name, routers, args.batch_size, args.max_stab
    )
    out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    payload["downstream_by_mode"] = run_downstream_experiments(
        model, tokenizer, controller, data, specs_by_name, routers, args.batch_size, out_path=out_path, payload=payload
    )
    payload["elapsed_seconds"] = time.time() - t_start
    out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"[rev] Wrote complete reviewer suite JSON to {out_path} ({time.time()-t_start:.1f}s)", flush=True)

    tap.detach()
    del model
    gc.collect()
    torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
