"""
Checkpoint-driven mechanistic H-Net routing analyses for Qwen4 (context-gated token) and BLT (byte).

Computes five off-the-shelf, peer-reviewed diagnostics directly on saved BRM checkpoints:
1. Pre-Gate EMA causal gate suppression: Qwen4 native gate `alpha_t` on fresh boundaries vs.
   EMA-carried skipped tokens across EN, ZH, Code, Math, and PopQA.
2. Unsupervised router-to-gate alignment: Spearman rho, AUROC, and Top-25% IoU between pre-lookup
   `p_t` and post-lookup native `alpha_t` before (zero-shot `W=I`) vs. after unsupervised training.
3. Linguistic, PopQA entity (across `s_pop` quartiles), and UTF-8 lead/continuation byte boundary
   enrichment ratios plus concept-clustering coherence and qualitative `[chunk]` examples.
4. Adaptive chunk-length distributions (mean, median, IQR, entropy, histogram) across domains,
   PopQA rarity, and Noisy HellaSwag corruptions (Clean / Drop / AntSpeak).

Usage:
    python -m evaluation.analyze_hnet_routing --model qwen4 --data-dir .cache/data \
        --ckpt-dir .cache/runs/qwen4_hnet --out-path .cache/runs/qwen4_hnet/hnet_mechanistic_analysis.json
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
from scipy.stats import spearmanr
from sklearn.metrics import roc_auc_score

from data.eval_splits import (
    DEFAULT_DOMAIN_DOCS,
    DEFAULT_POPQA_ROWS,
    load_unified_eval_data,
)
from evaluation.acl_bootstrap_stats import collect_runtime_env_metadata, model_slug_from_id, save_json_atomic
from evaluation.engram_adapters import (
    BLT_EVAL_MAX_BYTES,
    _encode_byte_batch,
    analyze_hnet_concept_clustering,
    input_device,
    load_blt_model,
    load_qwen_engram_model,
)
from evaluation.qwen4_router_ops import (
    EN_STOPWORDS,
    QWEN4_GATE_EPS,
    classify_subword_token as _classify_subword,
    compute_hnet_cosine_boundary_score,
    expand_chunked_ffill,
    load_brm_checkpoint,
    quantize_engram_rows,
    restore_engram_projections,
    snapshot_engram_projections,
    sparse_gather_qwen4_engram,
)
from evaluation.train_hnet_blt import load_blt_brm_module
from evaluation.train_hnet_engram import OfficialHNetQwenEngram, _StopAfterLayer2


def compute_boundary_vs_carried_gate(
    alpha_vals: np.ndarray,
    boundary_mask: np.ndarray,
    valid_mask: np.ndarray,
) -> dict[str, float | int]:
    """
    Compare Qwen4's native context gate `alpha_t` on freshly fetched boundary tokens (`b_t = 1`)
    versus Pre-Gate EMA-carried skipped tokens (`b_t = 0` after the first boundary).
    """
    a = np.asarray(alpha_vals, dtype=np.float64)
    b = np.asarray(boundary_mask, dtype=bool)
    v = np.asarray(valid_mask, dtype=bool)
    has_prev = np.cumsum(b & v, axis=-1) > 0

    bound_vals = a[v & b]
    carry_vals = a[v & (~b) & has_prev]
    b_mean = float(np.mean(bound_vals)) if bound_vals.size else float("nan")
    c_mean = float(np.mean(carry_vals)) if carry_vals.size else float("nan")
    b_std = float(np.std(bound_vals)) if bound_vals.size else 0.0
    c_std = float(np.std(carry_vals)) if carry_vals.size else 0.0
    pooled = math.sqrt(0.5 * (b_std * b_std + c_std * c_std)) if (b_std > 0 or c_std > 0) else 1e-9
    return {
        "n_boundary": int(bound_vals.size),
        "n_carried": int(carry_vals.size),
        "boundary_alpha_mean": b_mean,
        "boundary_alpha_median": float(np.median(bound_vals)) if bound_vals.size else float("nan"),
        "carried_alpha_mean": c_mean,
        "carried_alpha_median": float(np.median(carry_vals)) if carry_vals.size else float("nan"),
        "carried_to_boundary_ratio": float(c_mean / max(b_mean, 1e-9)) if bound_vals.size and carry_vals.size else float("nan"),
        "cohens_d_boundary_minus_carried": float((b_mean - c_mean) / max(pooled, 1e-9)) if bound_vals.size and carry_vals.size else float("nan"),
    }


def compute_router_gate_alignment(
    p_scores: np.ndarray,
    alpha_vals: np.ndarray,
    valid_mask: np.ndarray,
    top_frac: float = 0.25,
) -> dict[str, float | int]:
    """
    Measure Spearman rho, Pearson r, AUROC (top-quartile gate prediction), and Top-k IoU
    between pre-lookup H-Net boundary score `p_t` and post-lookup native gate `alpha_t`.
    """
    v = np.asarray(valid_mask, dtype=bool)
    if v.ndim == 2:
        # Exclude position 0 where H-Net forces p_0 = 1.0 identically.
        v = v.copy()
        v[:, 0] = False
    p = np.asarray(p_scores, dtype=np.float64)[v]
    a = np.asarray(alpha_vals, dtype=np.float64)[v]
    if p.size < 8 or np.std(p) < 1e-12 or np.std(a) < 1e-12:
        return {
            "n_tokens": int(p.size),
            "spearman_rho": float("nan"),
            "pearson_r": float("nan"),
            "auroc_top25_gate": float("nan"),
            "top25_iou": float("nan"),
        }

    rho = float(spearmanr(p, a).statistic)
    pear = float(np.corrcoef(p, a)[0, 1])
    q_a = float(np.quantile(a, 1.0 - top_frac))
    q_p = float(np.quantile(p, 1.0 - top_frac))
    y_true = (a >= q_a).astype(int)
    auroc = float(roc_auc_score(y_true, p)) if 0 < int(y_true.sum()) < y_true.size else float("nan")
    pred_top = p >= q_p
    inter = int(np.sum(pred_top & (y_true == 1)))
    union = int(np.sum(pred_top | (y_true == 1)))
    return {
        "n_tokens": int(p.size),
        "spearman_rho": rho,
        "pearson_r": pear,
        "auroc_top25_gate": auroc,
        "top25_iou": float(inter / max(union, 1)),
    }


def compute_chunk_length_stats(
    boundary_masks: list[np.ndarray],
    valid_masks: list[np.ndarray],
) -> dict[str, object]:
    """
    Summarize learned chunk-length distributions (mean, median, IQR, entropy, and 1..8 / 9+ histogram).
    """
    lens: list[int] = []
    hits, total = 0, 0
    for bm_b, vm_b in zip(boundary_masks, valid_masks):
        for row in range(bm_b.shape[0]):
            vm = vm_b[row].astype(bool)
            bm = bm_b[row].astype(bool)[vm]
            if bm.size == 0:
                continue
            hits += int(bm.sum())
            total += int(bm.size)
            idx = np.flatnonzero(bm)
            if idx.size == 0 or idx[0] != 0:
                idx = np.concatenate(([0], idx))
            ends = np.append(idx[1:], bm.size)
            lens.extend((ends - idx).tolist())

    if not lens:
        return {"num_chunks": 0, "realized_rate": 0.0}
    arr = np.asarray(lens, dtype=np.float64)
    hist = {str(k): int(np.sum(arr == k)) for k in range(1, 9)}
    hist["9+"] = int(np.sum(arr >= 9))
    probs = np.array([v for v in hist.values() if v > 0], dtype=np.float64) / float(len(lens))
    entropy = float(-np.sum(probs * np.log2(probs)))
    p25, p50, p75, p90 = [float(x) for x in np.percentile(arr, [25, 50, 75, 90])]
    return {
        "num_chunks": int(len(lens)),
        "realized_rate": float(hits / max(total, 1)),
        "mean_len": float(np.mean(arr)),
        "std_len": float(np.std(arr)),
        "median_len": p50,
        "p25_len": p25,
        "p75_len": p75,
        "iqr_len": p75 - p25,
        "p90_len": p90,
        "entropy_bits": entropy,
        "histogram": hist,
    }


def compute_token_class_enrichment(
    token_str_rows: list[list[str]],
    boundary_rows: list[np.ndarray],
    entity_rows: list[np.ndarray] | None = None,
) -> dict[str, dict[str, float | int]]:
    """
    Compute boundary firing rates and enrichment ratios `P(b_t=1 | class) / overall_rate` for subwords.
    """
    counts: dict[str, list[int]] = {}
    tot_hits, tot_n = 0, 0
    for r_idx, (toks, bmask) in enumerate(zip(token_str_rows, boundary_rows)):
        ent = entity_rows[r_idx] if entity_rows is not None else None
        for pos in range(1, min(len(toks), len(bmask))):
            fired = int(bool(bmask[pos]))
            tot_hits += fired
            tot_n += 1
            cls = _classify_subword(toks[pos], pos)
            counts.setdefault(cls, [0, 0])
            counts[cls][0] += fired
            counts[cls][1] += 1
            if ent is not None and pos < len(ent):
                e_cls = "popqa_entity" if bool(ent[pos]) else "popqa_boilerplate"
                counts.setdefault(e_cls, [0, 0])
                counts[e_cls][0] += fired
                counts[e_cls][1] += 1

    base = tot_hits / max(tot_n, 1)
    out: dict[str, dict[str, float | int]] = {"overall": {"hits": tot_hits, "total": tot_n, "rate": base, "enrichment": 1.0}}
    for cls, (h, n) in sorted(counts.items()):
        rate = h / max(n, 1)
        out[cls] = {"hits": h, "total": n, "rate": rate, "enrichment": rate / max(base, 1e-9)}
    return out


def compute_utf8_byte_enrichment(
    byte_id_rows: list[np.ndarray],
    boundary_rows: list[np.ndarray],
    valid_rows: list[np.ndarray],
    byte_offset: int = 4,
) -> dict[str, dict[str, float | int]]:
    """
    Compute BLT byte-level firing rates and enrichment across UTF-8 lead/mid/final-continuation and ASCII classes.
    """
    counts: dict[str, list[int]] = {}
    tot_hits, tot_n = 0, 0
    for b_arr, m_arr, v_arr in zip(byte_id_rows, boundary_rows, valid_rows):
        for row in range(b_arr.shape[0]):
            vm = v_arr[row].astype(bool)
            bs = (b_arr[row][vm] - byte_offset).astype(int)
            ms = m_arr[row].astype(bool)[vm]
            expected_cont = 0
            for pos in range(bs.size):
                val = int(bs[pos])
                is_lead = 0xC0 <= val <= 0xF7
                is_cont = 0x80 <= val <= 0xBF
                if pos > 0 and 0 <= val <= 255:
                    prev, fired = int(bs[pos - 1]), int(bool(ms[pos]))
                    tot_hits += fired
                    tot_n += 1
                    if is_cont:
                        classes = ("utf8_continuation", "utf8_cont_mid" if expected_cont > 1 else "utf8_cont_final")
                    elif is_lead:
                        classes = ("utf8_lead",)
                    elif val < 128 and not chr(val).isalnum():
                        classes = ("ascii_space_punct",)
                    elif val < 128 and (prev >= 128 or prev < 0 or not chr(prev).isalnum()):
                        classes = ("ascii_word_start",)
                    else:
                        classes = ("ascii_word_mid",)
                    for cls in classes:
                        counts.setdefault(cls, [0, 0])
                        counts[cls][0] += fired
                        counts[cls][1] += 1
                if 0xC0 <= val <= 0xDF:
                    expected_cont = 1
                elif 0xE0 <= val <= 0xEF:
                    expected_cont = 2
                elif 0xF0 <= val <= 0xF7:
                    expected_cont = 3
                elif is_cont:
                    expected_cont = max(expected_cont - 1, 0)
                else:
                    expected_cont = 0

    base = tot_hits / max(tot_n, 1)
    out: dict[str, dict[str, float | int]] = {"overall": {"hits": tot_hits, "total": tot_n, "rate": base, "enrichment": 1.0}}
    for cls, (h, n) in sorted(counts.items()):
        rate = h / max(n, 1)
        out[cls] = {"hits": h, "total": n, "rate": rate, "enrichment": rate / max(base, 1e-9)}
    return out


def _compute_native_gate_4d(ple: torch.nn.Module, hidden_states: torch.Tensor, embs: torch.Tensor) -> torch.Tensor:
    """
    Compute Qwen4 Layer-2 signed-sqrt context gate tensor of shape `(B, T, hc, 1)`.
    """
    hc, hs = int(ple.hc_count), int(ple.hidden_size)
    q_norm = ple.norm_query(hidden_states).unflatten(-1, (hc, hs)).float()
    k_norm = ple.norm_key(ple.key_proj(embs)).unflatten(-1, (hc, hs)).float()
    gate = (k_norm * q_norm).sum(dim=-1, keepdim=True) / math.sqrt(hs)
    return torch.sigmoid(gate.abs().clamp_min(QWEN4_GATE_EPS).sqrt() * gate.sign())


def _compute_native_alpha_from_embs(ple: torch.nn.Module, hidden_states: torch.Tensor, embs: torch.Tensor) -> torch.Tensor:
    """
    Compute Qwen4 Layer-2 mean context gate `alpha_t` across Hyper-Connection streams for given embeddings.
    """
    return _compute_native_gate_4d(ple, hidden_states, embs).squeeze(-1).mean(dim=-1)


def compute_cross_validated_shared_energy(half_a: np.ndarray, half_b: np.ndarray) -> dict[str, float]:
    """
    Compute Wang et al. (2026) Appendix D.3 cross-validated shared energy `S_i` between two disjoint passage halves.

    Accepts either `(N, D)` arrays (reporting `overall`) or `(N, S, D)` arrays (reporting `overall` + `stream_0..`).
    """
    a = np.asarray(half_a, dtype=np.float64)
    b = np.asarray(half_b, dtype=np.float64)
    if a.size == 0 or b.size == 0:
        return {"overall": float("nan")}
    if a.ndim == 2:
        mu_a, mu_b = a.mean(axis=0, keepdims=True), b.mean(axis=0, keepdims=True)
        num = float(np.sum((a - mu_b) ** 2) + np.sum((b - mu_a) ** 2))
        den = float(np.sum(a**2) + np.sum(b**2))
        return {"overall": float(1.0 - num / max(den, 1e-12))}

    out: dict[str, float] = {}
    tot_num, tot_den = 0.0, 0.0
    for si in range(a.shape[1]):
        sa, sb = a[:, si, :], b[:, si, :]
        mu_a, mu_b = sa.mean(axis=0, keepdims=True), sb.mean(axis=0, keepdims=True)
        num = float(np.sum((sa - mu_b) ** 2) + np.sum((sb - mu_a) ** 2))
        den = float(np.sum(sa**2) + np.sum(sb**2))
        out[f"stream_{si}"] = float(1.0 - num / max(den, 1e-12))
        tot_num += num
        tot_den += den
    out["overall"] = float(1.0 - tot_num / max(tot_den, 1e-12))
    return out


def _ple_stage_tensors_one_batch(
    ple: torch.nn.Module,
    module: OfficialHNetQwenEngram | None,
    rec: dict[str, torch.Tensor],
    ple_dev: torch.device,
    ple_dtype: torch.dtype,
    dechunk_override: str | None = None,
) -> dict[str, torch.Tensor]:
    """
    Run one cached Layer-2 batch and return valid-masked `(lookup, direct, conv_in, conv_out, final)` tensors.
    """
    h_in = rec["h_in"].to(device=ple_dev, dtype=ple_dtype)
    ids = rec["input_ids"].to(device=ple_dev)
    vm = rec["valid"].to(device=ple_dev, dtype=torch.bool)
    lut_dev = ple.ple_embedding.ngram_embedding.weight.device

    if module is None:
        lookup = ple.ple_embedding(ids.to(lut_dev), None).to(device=ple_dev, dtype=ple_dtype)
        gate = _compute_native_gate_4d(ple, h_in, lookup)
        direct = (gate * ple.value_proj(lookup).float().unsqueeze(-2)).flatten(-2).to(ple_dtype)
    elif dechunk_override == "dense_mask_replay":
        bpred, _ = module.route(h_in, vm)
        bmask_f = (bpred.boundary_mask & vm).unsqueeze(-1).to(ple_dtype)
        lookup_full = ple.ple_embedding(ids.to(lut_dev), None).to(device=ple_dev, dtype=ple_dtype)
        gate_full = _compute_native_gate_4d(ple, h_in, lookup_full)
        direct_full = (gate_full * ple.value_proj(lookup_full).float().unsqueeze(-2)).flatten(-2).to(ple_dtype)
        lookup = lookup_full * bmask_f
        direct = direct_full * bmask_f
    else:
        bpred, _ = module.route(h_in, vm)
        bmask = bpred.boundary_mask & vm
        embs_c = sparse_gather_qwen4_engram(ple.ple_embedding, ids, bmask, vm, module.chunk_layer, ple_dev)
        pe = getattr(ple, "ple_embedding", None)
        n_heads = int(getattr(pe, "ngram_size", 3) - 1) * int(getattr(pe, "heads_per_ngram", 8))
        if embs_c.shape[-1] % max(n_heads, 1) != 0:
            n_heads = 1
        embs_q = quantize_engram_rows(embs_c, module.bits, num_heads=n_heads)
        if module.dechunk_pos == "post":
            lookup = expand_chunked_ffill(embs_q, bmask).to(ple_dtype)
            h_c, _, _, _ = module.chunk_layer(h_in, bmask, mask=vm)
            gate_c = _compute_native_gate_4d(ple, h_c, embs_q.to(ple_dtype))
            gv_c = (gate_c * ple.value_proj(embs_q.to(ple_dtype)).float().unsqueeze(-2)).flatten(-2)
            direct = module._carry_chunked(gv_c, bpred, vm).to(ple_dtype)
        else:
            if dechunk_override == "zero":
                lookup = (expand_chunked_ffill(embs_q, bmask) * bmask.unsqueeze(-1).to(embs_q.dtype)).to(ple_dtype)
            elif dechunk_override == "ffill":
                lookup = expand_chunked_ffill(embs_q, bmask).to(ple_dtype)
            else:
                lookup = module._carry_chunked(embs_q, bpred, vm).to(ple_dtype)
            gate = _compute_native_gate_4d(ple, h_in, lookup)
            direct = (gate * ple.value_proj(lookup).float().unsqueeze(-2)).flatten(-2).to(ple_dtype)
            if dechunk_override == "zero":
                direct = direct * bmask.unsqueeze(-1).to(ple_dtype)

    vm_f = vm.unsqueeze(-1).to(ple_dtype)
    direct = direct * vm_f
    conv_in = ple.norm_conv(direct) * vm_f
    conv_out = ple._short_conv(conv_in, None) * vm_f
    final = (direct + conv_out) * vm_f
    return {
        "lookup": lookup,
        "direct": direct,
        "conv_in": conv_in,
        "conv_out": conv_out,
        "final": final,
        "valid": vm,
    }


def _compute_mode_shared_energy(
    ple: torch.nn.Module,
    module: OfficialHNetQwenEngram | None,
    en_batches: list[dict[str, torch.Tensor]],
    ple_dev: torch.device,
    ple_dtype: torch.dtype,
    *,
    dechunk_override: str | None = None,
    max_passages: int = 32,
) -> dict[str, dict[str, float]]:
    """
    Compute cross-validated two-half shared energy `S_i` across all 5 Layer-2 PLE stages on `max_passages` docs.
    """
    hc, hs = int(ple.hc_count), int(ple.hidden_size)
    stages = ("lookup", "direct", "conv_in", "conv_out", "final")
    rows_by_stage: dict[str, list[np.ndarray]] = {s: [] for s in stages}
    seen = 0
    with torch.no_grad():
        for rec in en_batches:
            if seen >= max_passages:
                break
            out = _ple_stage_tensors_one_batch(ple, module, rec, ple_dev, ple_dtype, dechunk_override=dechunk_override)
            vm_np = out["valid"].cpu().numpy().astype(bool)
            for r in range(vm_np.shape[0]):
                if seen >= max_passages:
                    break
                r_vm = vm_np[r]
                if not r_vm.any():
                    continue
                for s in stages:
                    arr = out[s][r].detach().float().cpu().numpy()[r_vm]
                    rows_by_stage[s].append(arr if s == "lookup" else arr.reshape(-1, hc, hs))
                seen += 1

    half = seen // 2
    if half < 1:
        return {}
    return {
        s: compute_cross_validated_shared_energy(
            np.concatenate(rows_by_stage[s][:half], axis=0),
            np.concatenate(rows_by_stage[s][half : 2 * half], axis=0),
        )
        for s in stages
    }


def _compute_qwen4_shared_energy_suite(
    ple: torch.nn.Module,
    ple_snap: dict[str, torch.Tensor],
    ckpt_dir: Path,
    en_batches: list[dict[str, torch.Tensor]],
    ple_dev: torch.device,
) -> dict[str, dict[str, dict[str, float]]]:
    """
    Compute Layer-2 Shared Energy `S_i` across Native, BRM N=4 (EMA/FFill/HardZero/PostGate), and Stride N=4.
    """
    ple_dtype = next(ple.norm_conv.parameters()).dtype
    specs = [
        ("on", None, None, None),
        ("brm_n4_int4", "brm_n4_int4.pt", None, None),
        ("brm_n4_ffill_int4", "brm_n4_int4.pt", None, "ffill"),
        ("brm_n4_hardzero_int4", "brm_n4_int4.pt", None, "zero"),
        ("brm_n4_mask_replay_on_dense", "brm_n4_int4.pt", None, "dense_mask_replay"),
        ("brm_n4_postgate_int4_trained", "brm_n4_postgate_int4.pt", None, None),
        ("fixed_stride_n4_engram_int4", "fixed_stride_n4_engram_int4.pt", 4, None),
    ]
    out: dict[str, dict[str, dict[str, float]]] = {}
    for name, fname, fixed_stride, override in specs:
        restore_engram_projections(ple, ple_snap)
        if fname is None:
            mod = None
        else:
            cpath = ckpt_dir / fname
            if not cpath.is_file():
                continue
            mod = _load_qwen4_variant_module(cpath, ple, ple_dev, fixed_stride=fixed_stride)
            if override == "dense_mask_replay":
                restore_engram_projections(ple, ple_snap)
        out[name] = _compute_mode_shared_energy(ple, mod, en_batches, ple_dev, ple_dtype, dechunk_override=override)
    restore_engram_projections(ple, ple_snap)
    return out


class _Layer2StateCollector:
    """
    Captures Layer-2 inputs `h_in`, dense `alpha_dense`, `input_ids`, and `valid_mask` in one fast early-exit pass.
    """

    def __init__(self, ple: torch.nn.Module, orig_fn) -> None:
        self.ple = ple
        self.orig_fn = orig_fn
        self.records: list[dict[str, torch.Tensor]] = []

    def __call__(self, hidden_states: torch.Tensor, input_ids: torch.Tensor, cache, conv_mask=None, **kwargs):
        vm = conv_mask.bool() if conv_mask is not None else torch.ones(input_ids.shape, device=hidden_states.device, dtype=torch.bool)
        ple_dev = self.ple.ple_embedding.ngram_embedding.weight.device
        embs = self.ple.ple_embedding(input_ids.to(ple_dev), cache, **kwargs).to(hidden_states.device)
        alpha_dense = _compute_native_alpha_from_embs(self.ple, hidden_states, embs)
        self.records.append({
            "h_in": hidden_states.detach().to(dtype=torch.bfloat16, device="cpu"),
            "input_ids": input_ids.detach().cpu(),
            "valid": vm.detach().cpu(),
            "alpha_dense": alpha_dense.detach().float().cpu(),
        })
        raise _StopAfterLayer2()


def _collect_qwen4_layer2_stream(model, tokenizer, ple, texts: list[str], batch_size: int, max_length: int = 160) -> list[dict[str, torch.Tensor]]:
    """
    Collect Layer-2 hidden inputs and dense native gates cleanly without executing Layers 2..39.
    """
    orig_fwd = ple.forward
    col = _Layer2StateCollector(ple, orig_fwd)
    ple.forward = col
    in_dev = input_device(model)
    for start in range(0, len(texts), batch_size):
        enc = tokenizer(texts[start : start + batch_size], return_tensors="pt", padding=True, truncation=True, max_length=max_length)
        with torch.no_grad():
            try:
                model.model.language_model(
                    input_ids=enc["input_ids"].to(in_dev),
                    attention_mask=enc["attention_mask"].to(in_dev),
                    use_cache=False,
                )
            except _StopAfterLayer2:
                pass
    ple.forward = orig_fwd
    return col.records


def _build_popqa_entity_masks(tokenizer, popqa_rows: list[dict], batches: list[dict[str, torch.Tensor]]) -> list[np.ndarray]:
    """
    Mark tokens overlapping each PopQA row's subject entity string (`subj`) inside tokenized prompts.
    """
    masks: list[np.ndarray] = []
    idx = 0
    for rec in batches:
        ids_b = rec["input_ids"].numpy()
        vm_b = rec["valid"].numpy().astype(bool)
        for row in range(ids_b.shape[0]):
            subj = str(popqa_rows[idx].get("subj", "")).strip().lower()
            idx += 1
            valid_ids = ids_b[row][vm_b[row]]
            ent_mask = np.zeros(valid_ids.size, dtype=bool)
            if subj:
                pieces = [tokenizer.decode([int(t)]) for t in valid_ids]
                running = ""
                spans = []
                for p in pieces:
                    s0 = len(running)
                    running += p
                    spans.append((s0, len(running)))
                pos0 = running.lower().find(subj)
                if pos0 >= 0:
                    pos1 = pos0 + len(subj)
                    for ti, (s0, s1) in enumerate(spans):
                        if s1 > pos0 and s0 < pos1:
                            ent_mask[ti] = True
            masks.append(ent_mask)
    return masks


def _popqa_first_answer(row: dict) -> str:
    """
    Extract the primary gold answer string from a PopQA row (`possible_answers` or `answer`).
    """
    if "possible_answers" in row:
        raw = row["possible_answers"]
        parsed = json.loads(raw) if isinstance(raw, str) else raw
        return str(parsed[0]) if parsed else ""
    return str(row.get("answer", ""))


def _build_eval_streams(data: dict) -> dict[str, list[str]]:
    """
    Build the shared 8-stream text dictionary (4 domains + PopQA + 3 Noisy HellaSwag slices).
    """
    streams: dict[str, list[str]] = {k: list(v) for k, v in data["domains"].items()}
    streams["popqa"] = [f"Question: {r['question']}\nAnswer: {_popqa_first_answer(r)}" for r in data["popqa"]]
    if data["noisy_hellaswag"]:
        streams["hs_clean"] = [r["ctx_clean"] for r in data["noisy_hellaswag"][:120]]
        streams["hs_drop"] = [r["perturbations"]["drop"] for r in data["noisy_hellaswag"][:120]]
        streams["hs_antspeak"] = [r["perturbations"]["antspeak"] for r in data["noisy_hellaswag"][:120]]
    return streams


def _route_one_qwen4_batch(
    ple: torch.nn.Module,
    module: OfficialHNetQwenEngram | None,
    rec: dict[str, torch.Tensor],
    ple_dev: torch.device,
    ple_dtype: torch.dtype,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Compute `(p_scores, bmask, valid, alpha_pre, h_mean)` for one cached Layer-2 batch.
    """
    h_in = rec["h_in"].to(device=ple_dev, dtype=ple_dtype)
    ids = rec["input_ids"].to(device=ple_dev)
    vm = rec["valid"].to(device=ple_dev, dtype=torch.bool)
    h_mean = h_in.unflatten(-1, (int(ple.hc_count), int(ple.hidden_size))).mean(dim=-2)

    if module is None:
        p_b = compute_hnet_cosine_boundary_score(h_mean)
        bmask = (p_b >= 0.5) & vm
        bmask[:, 0] = vm[:, 0]
        a_pre = rec["alpha_dense"].numpy()
    else:
        bpred, _ = module.route(h_in, vm)
        p_b = bpred.boundary_prob[..., -1].float()
        bmask = bpred.boundary_mask & vm
        embs_chunk = sparse_gather_qwen4_engram(ple.ple_embedding, ids, bmask, vm, module.chunk_layer, ple_dev)
        pe = getattr(ple, "ple_embedding", None)
        n_heads = int(getattr(pe, "ngram_size", 3) - 1) * int(getattr(pe, "heads_per_ngram", 8))
        if embs_chunk.shape[-1] % max(n_heads, 1) != 0:
            n_heads = 1
        embs_q = quantize_engram_rows(embs_chunk, module.bits, num_heads=n_heads)
        embs_carried = module._carry_chunked(embs_q, bpred, vm).to(ple_dtype)
        a_pre = _compute_native_alpha_from_embs(ple, h_in, embs_carried).float().cpu().numpy()
    return p_b.float().cpu().numpy(), bmask.cpu().numpy(), vm.cpu().numpy(), a_pre, h_mean.float().cpu().numpy()


def _analyze_qwen4_stream_for_router(
    ple: torch.nn.Module,
    module: OfficialHNetQwenEngram | None,
    batches: list[dict[str, torch.Tensor]],
    tokenizer,
    ple_dev: torch.device,
    entity_masks: list[np.ndarray] | None = None,
) -> dict:
    """
    Run zero-shot (`module is None`) or trained BRM routing + Pre-Gate EMA gate logging on Layer-2 batches.
    """
    ple_dtype = next(ple.norm_conv.parameters()).dtype
    p_all, a_dense_all, a_pre_all, b_all, v_all = [], [], [], [], []
    ids_all, h_all, tok_str_rows, b_rows = [], [], [], []
    with torch.no_grad():
        for rec in batches:
            p_np, bm_np, vm_np, a_pre, h_np = _route_one_qwen4_batch(ple, module, rec, ple_dev, ple_dtype)
            p_all.append(p_np)
            a_dense_all.append(rec["alpha_dense"].numpy())
            a_pre_all.append(a_pre)
            b_all.append(bm_np)
            v_all.append(vm_np)
            ids_all.append(rec["input_ids"].numpy())
            h_all.append(h_np)
            for r in range(bm_np.shape[0]):
                v_ids = rec["input_ids"][r][rec["valid"][r]].tolist()
                tok_str_rows.append([tokenizer.decode([int(t)]) for t in v_ids])
                b_rows.append(bm_np[r][vm_np[r]])

    v_align_all = [np.where(np.arange(x.shape[1])[None, :] > 0, x, False) if x.ndim == 2 else x for x in v_all]
    p_cat = np.concatenate([x.reshape(-1) for x in p_all])
    a_den = np.concatenate([x.reshape(-1) for x in a_dense_all])
    v_cat = np.concatenate([x.reshape(-1) for x in v_all])
    v_align_cat = np.concatenate([x.reshape(-1) for x in v_align_all])
    a_pre_flat = np.concatenate([x.reshape(-1) for x in a_pre_all])
    b_flat = np.concatenate([x.reshape(-1) for x in b_all])
    return {
        "gate_alignment": compute_router_gate_alignment(p_cat, a_den, v_align_cat),
        "pregate_suppression": compute_boundary_vs_carried_gate(a_pre_flat, b_flat, v_cat),
        "chunk_lengths": compute_chunk_length_stats(b_all, v_all),
        "token_enrichment": compute_token_class_enrichment(tok_str_rows, b_rows, entity_rows=entity_masks),
        "concept_clustering": analyze_hnet_concept_clustering(ids_all[:4], h_all[:4], b_all[:4], v_all[:4], tokenizer, max_examples=6),
    }


def _load_qwen4_variant_module(
    ckpt_path: Path | None,
    ple: torch.nn.Module,
    ple_dev: torch.device,
    *,
    fixed_stride: int | None = None,
) -> OfficialHNetQwenEngram | None:
    """
    Load one saved Qwen4 BRM checkpoint (router + adapted PLE) or return `None` for zero-shot H-Net.
    """
    if ckpt_path is None:
        return None
    router, ple_proj, meta = load_brm_checkpoint(ckpt_path, hidden_size=int(ple.hidden_size), device=ple_dev)
    if ple_proj is not None:
        restore_engram_projections(ple, ple_proj)
    mod = OfficialHNetQwenEngram(
        hidden_size=int(ple.hidden_size),
        hc_count=int(ple.hc_count),
        bits=4,
        fixed_stride=fixed_stride,
        dechunk_pos=str(meta.get("dechunk_pos", "pre")),
        ple_embed_dim=int(ple.value_proj.in_features),
        carry_mode="ffill" if fixed_stride is not None else str(meta.get("carry_mode", "ema")),
    ).to(ple_dev)
    if router is not None:
        mod.routing_module.load_state_dict(router.state_dict())
    mod.eval()
    return mod


def run_qwen4_analysis(args: argparse.Namespace) -> dict:
    """
    Execute all Qwen4 mechanistic H-Net analyses using fast Layer-2 early-exit collection.
    """
    max_loaded = 1 if "qwen3.8" in args.model_id.lower() else None
    model, tokenizer = load_qwen_engram_model(
        args.model_id, args.offload_dir, args.gpu_layers, args.cpu_layers, args.cluster_auto == "yes",
        max_loaded_layer=max_loaded, lut_cache_dir=args.lut_cache_dir,
    )
    ple = model.model.language_model.layers[1].ple
    ple_dev, ple_snap = next(ple.norm_conv.parameters()).device, snapshot_engram_projections(ple)

    data = load_unified_eval_data(
        args.data_dir, max_domain_docs=args.max_domain_docs, max_popqa=args.max_popqa,
        max_mc=0, max_hellaswag=160, max_xwinograd=0, max_probe=-1,
    )
    streams = _build_eval_streams(data)
    cached = {s: _collect_qwen4_layer2_stream(model, tokenizer, ple, t, args.batch_size) for s, t in streams.items()}
    popqa_ent = _build_popqa_entity_masks(tokenizer, data["popqa"], cached["popqa"]) if data["popqa"] else None

    variants: dict[str, Path | None] = {"zero_shot_hnet": None}
    for vname, fname in (("brm_n2_int4", "brm_n2_int4.pt"), ("brm_n4_int4", "brm_n4_int4.pt"), ("brm_n4_en_only_int4", "brm_n4_en_only_int4.pt")):
        cpath = args.ckpt_dir / fname
        if not cpath.is_file():
            raise FileNotFoundError(f"Missing required Qwen4 BRM checkpoint for mechanistic analysis: {cpath}")
        variants[vname] = cpath

    out_variants = {}
    for vname, ckpt_path in variants.items():
        restore_engram_projections(ple, ple_snap)
        mod = _load_qwen4_variant_module(ckpt_path, ple, ple_dev)
        out_variants[vname] = {
            s: _analyze_qwen4_stream_for_router(ple, mod, b, tokenizer, ple_dev, entity_masks=(popqa_ent if s == "popqa" else None))
            for s, b in cached.items()
        }
        en_s = out_variants[vname]["fineweb_en"]
        print(
            f"[hnet-mech] {vname:22s} | EN rate={en_s['chunk_lengths']['realized_rate']:.3f} "
            f"| rho={en_s['gate_alignment']['spearman_rho']:.3f} | AUROC={en_s['gate_alignment']['auroc_top25_gate']:.3f} "
            f"| alpha(carry/bound)={en_s['pregate_suppression']['carried_to_boundary_ratio']:.3f}",
            flush=True,
        )

    shared_energy = _compute_qwen4_shared_energy_suite(ple, ple_snap, args.ckpt_dir, cached["fineweb_en"], ple_dev)
    if "on" in shared_energy:
        se_on = shared_energy["on"]
        print(
            f"[hnet-mech] shared_energy(on) | lookup={se_on['lookup']['overall']:.3f} "
            f"| direct={se_on['direct']['overall']:.3f} | conv_out={se_on['conv_out']['overall']:.3f} "
            f"| final={se_on['final']['overall']:.3f}",
            flush=True,
        )

    del model
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return {"model": "qwen4", "model_id": args.model_id, "variants": out_variants, "shared_energy": shared_energy}


def _summarize_p_hit(p_rows: list[np.ndarray]) -> dict[str, float | int]:
    """
    Summarize conditional boundary probability `p_t` on fired (`b_t = 1`, `t > 0`) positions.
    """
    vals = np.concatenate(p_rows) if p_rows else np.empty(0, dtype=np.float64)
    if vals.size == 0:
        return {
            "n_hits": 0,
            "p_hit_mean": float("nan"),
            "p_hit_q25": float("nan"),
            "p_hit_median": float("nan"),
            "p_hit_q75": float("nan"),
        }
    q25, q50, q75 = np.percentile(vals, [25.0, 50.0, 75.0])
    return {
        "n_hits": int(vals.size),
        "p_hit_mean": float(np.mean(vals)),
        "p_hit_q25": float(q25),
        "p_hit_median": float(q50),
        "p_hit_q75": float(q75),
    }


def _analyze_blt_checkpoint(
    cpath: Path,
    tok_emb: torch.nn.Module,
    tokenizer,
    streams: dict[str, list[str]],
    batch_size: int,
    byte_offset: int,
    dev: torch.device,
) -> dict:
    """
    Evaluate one saved BLT BRM checkpoint across all domains for UTF-8 enrichment, chunk stats, and `p_hit`.
    """
    mod, meta = load_blt_brm_module(cpath, d_model=int(tok_emb.embedding_dim), bits=4, device=dev)
    per_stream = {}
    for sname, stexts in streams.items():
        b_all, v_all, m_all, p_hit_all = [], [], [], []
        with torch.no_grad():
            for start in range(0, len(stexts), batch_size):
                toks, valid, _ = _encode_byte_batch(tokenizer, stexts[start : start + batch_size], BLT_EVAL_MAX_BYTES, dev)
                bpred = mod.route(tok_emb(toks), valid)
                b_all.append(toks.cpu().numpy())
                v_all.append(valid.cpu().numpy())
                m_all.append(bpred.boundary_mask.cpu().numpy())
                hit_non0 = bpred.boundary_mask & valid
                hit_non0[:, 0] = False
                if hit_non0.any():
                    p_hit_all.append(bpred.boundary_prob[..., -1][hit_non0].float().cpu().numpy())
        per_stream[sname] = {
            "chunk_lengths": compute_chunk_length_stats(m_all, v_all),
            "utf8_enrichment": compute_utf8_byte_enrichment(b_all, m_all, v_all, byte_offset=byte_offset),
            "boundary_confidence": _summarize_p_hit(p_hit_all),
            "router_conv_kernel": int(meta.get("router_conv_kernel", 0)),
            "carry_mode": str(meta.get("carry_mode", "ema")),
        }
    return per_stream


def run_blt_analysis(args: argparse.Namespace) -> dict:
    """
    Execute BLT-1B/7B byte-level H-Net routing analyses (UTF-8 enrichment, chunk lengths, noise shift).
    """
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, tokenizer, _ = load_blt_model(args.model_id, None, dev, lut_device=args.lut_device)
    tok_emb = model.local_encoder.tok_embeddings
    byte_offset = int(getattr(tokenizer, "offset", 4))

    data = load_unified_eval_data(
        args.data_dir, max_domain_docs=args.max_domain_docs, max_popqa=args.max_popqa,
        max_mc=0, max_hellaswag=160, max_xwinograd=0, max_probe=-1,
    )
    streams = _build_eval_streams(data)
    ckpt_names = (("brm_n2_multi_int4", "brm_n2_multi_int4.pt"), ("brm_n4_multi_int4", "brm_n4_multi_int4.pt"), ("brm_n4_en_only_int4", "brm_n4_en_only_int4.pt"))
    out_variants = {}
    for vname, fname in ckpt_names:
        cpath = args.ckpt_dir / fname
        if not cpath.is_file():
            raise FileNotFoundError(f"Missing required BLT BRM checkpoint for mechanistic analysis: {cpath}")
        per_stream = _analyze_blt_checkpoint(cpath, tok_emb, tokenizer, streams, args.batch_size, byte_offset, dev)
        out_variants[vname] = per_stream
        zh_u = per_stream["chinese_zh"]["utf8_enrichment"]
        print(
            f"[hnet-mech-blt] {vname:22s} | EN rate={per_stream['fineweb_en']['chunk_lengths']['realized_rate']:.3f} "
            f"| ZH rate={per_stream['chinese_zh']['chunk_lengths']['realized_rate']:.3f} "
            f"| ZH lead={zh_u.get('utf8_lead', {}).get('rate', float('nan')):.3f} "
            f"| mid={zh_u.get('utf8_cont_mid', {}).get('rate', float('nan')):.3f} "
            f"| final={zh_u.get('utf8_cont_final', {}).get('rate', float('nan')):.3f}",
            flush=True,
        )

    del model
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return {"model": "blt", "model_id": args.model_id, "variants": out_variants}


def resolve_hnet_routing_paths(
    model_id: str,
    ckpt_dir: str | Path,
    out_path: str | Path,
) -> tuple[Path, Path]:
    """
    Resolve model-scoped BRM checkpoint directory and mechanistic JSON output path when `"auto"` is specified.
    """
    slug = model_slug_from_id(model_id)
    ck = Path(".cache/runs") / f"{slug}_hnet_conv" if str(ckpt_dir).strip().lower() == "auto" else Path(ckpt_dir)
    op = Path("results") / f"{slug}_hnet_mechanistic.json" if str(out_path).strip().lower() == "auto" else Path(out_path)
    return ck, op


def parse_args() -> argparse.Namespace:
    """
    Parse CLI arguments for checkpoint-driven mechanistic H-Net routing analysis.
    """
    parser = argparse.ArgumentParser(description="Analyze trained official H-Net (BRM) checkpoints mechanistically.")
    parser.add_argument("--model", choices=("qwen4", "blt"), required=True)
    parser.add_argument("--model-id", default="")
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--ckpt-dir", default="auto")
    parser.add_argument("--out-path", default="auto")
    parser.add_argument("--offload-dir", type=Path, default=Path(".cache/offload"))
    parser.add_argument("--lut-cache-dir", default=".cache/qwen38_lut")
    parser.add_argument("--gpu-layers", type=int, default=40)
    parser.add_argument("--cpu-layers", type=int, default=0)
    parser.add_argument("--cluster-auto", choices=("yes", "no"), default="no")
    parser.add_argument("--lut-device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument("--max-domain-docs", type=int, default=DEFAULT_DOMAIN_DOCS)
    parser.add_argument("--max-popqa", type=int, default=DEFAULT_POPQA_ROWS)
    parser.add_argument("--batch-size", type=int, default=16)
    args = parser.parse_args()
    if not args.model_id:
        args.model_id = "Qwen/Qwen4-35B-A3B-FP8" if args.model == "qwen4" else "facebook/blt-1b"
    args.ckpt_dir, args.out_path = resolve_hnet_routing_paths(args.model_id, args.ckpt_dir, args.out_path)
    return args


def main() -> None:
    """
    Execute mechanistic H-Net routing analysis for Qwen4 or BLT and save JSON.
    """
    args = parse_args()
    runtime_env = collect_runtime_env_metadata()
    t0 = time.time()
    payload = run_qwen4_analysis(args) if args.model == "qwen4" else run_blt_analysis(args)
    payload["runtime_env"] = runtime_env
    payload["max_domain_docs"] = int(args.max_domain_docs)
    payload["max_popqa"] = int(args.max_popqa)
    payload["elapsed_seconds"] = time.time() - t0
    save_json_atomic(args.out_path, payload)
    from evaluation.wandb_logger import log_mechanistic_to_wandb  # noqa: PLC0415

    log_mechanistic_to_wandb(payload)
    print(f"[hnet-mech] Saved {args.out_path} ({payload['elapsed_seconds']:.1f}s)", flush=True)


if __name__ == "__main__":
    main()
