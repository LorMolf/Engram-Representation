"""
Fast Layer-0..1 diagnostic comparing trained H-Net routers (`brm_n4_int4`, `brm_n2_int4`) against
naive lexical/frequency routing baselines (`lexical_no_stopword`, `lexical_content_stride`, `static_rarity`).

Places Layers 0-1 on GPU (`< 5 GB` VRAM; Layers 2-39 disk-offloaded on Qwen4 via `gpu_layers=2, cpu_layers=0`,
(loaded with `gpu_layers=2` on Qwen4) and exits early right before `ple_embedding`
so forward passes perform zero CPU LUT gathers and zero Layers 2+ compute. Measures:
1. Exact token-level routing disagreement (Jaccard IoU, precision, recall, F1, Cohen's kappa,
   content-word skip rate, subword-continuation hit rate, rare-token skip rate, common-token hit rate)
   across FineWeb-Edu, PopQA, Python, Math, Chinese, and official 4-script FLORES+ (`EN, ZH, TR, AR, HI`).
2. Within-document contextual repetition test (1st-mention vs. 2nd+-mention lookup rate for exact
   repeated whole-word content token IDs at `pos >= 1`, marking `pos == 0` tokens as already seen,
   with FLORES sentence-clustered bootstrap 95% CIs plus a 16-token bin position-matched control).
3. Live per-token traces (`token`, `p_t`, `b_t`, plus all three heuristics) on 15 curated 7-10 token
   AI, biomedical (UMLS-style), and philosophy candidate sentences.

Usage:
    python -m evaluation.analyze_router_vs_lexical --model-id Qwen/Qwen4-35B-A3B-FP8 \
        --ckpt-dir auto --data-dir .cache/data --out-path auto
"""

from __future__ import annotations

import argparse
import gc
from pathlib import Path
import time

import numpy as np
import torch

from data.acl_benchmark_datasets import load_flores_official_multilang
from data.eval_splits import _load_continuous_domains_and_popqa
from evaluation.acl_bootstrap_stats import (
    bootstrap_paired_delta,
    collect_runtime_env_metadata,
    model_slug_from_id,
    save_json_atomic,
)
from evaluation.analyze_hnet_routing import _popqa_first_answer
from evaluation.engram_adapters import input_device, load_qwen_engram_model
from evaluation.qwen4_router_ops import (
    LEXICAL_ROUTER_KINDS,
    LexicalHeuristicState,
    build_calibrated_lexical_state,
    build_lexical_routing_mask,
    classify_subword_token,
    load_brm_checkpoint,
)
from evaluation.train_hnet_engram import _StopAfterLayer2, mirror_output_dir


CANDIDATE_TRACE_SENTENCES: tuple[dict[str, str], ...] = (
    {"id": "bio_umls_codes", "domain": "biomedical", "text": "UMLS links clinical terms to standard disease codes"},
    {"id": "bio_insulin_repeat", "domain": "biomedical", "text": "Insulin resistance drives diabetes when insulin signaling fails"},
    {"id": "bio_alphafold", "domain": "biomedical", "text": "AlphaFold predicts protein structure from amino acid sequences"},
    {"id": "ai_attention_clinical", "domain": "ai_biomedical", "text": "Attention weights link clinical symptoms to rare diseases"},
    {"id": "ai_neural_umls", "domain": "ai_biomedical", "text": "Neural memory aligns clinical UMLS concepts across languages"},
    {"id": "phil_hume_custom", "domain": "philosophy", "text": "Custom makes past experience guide future belief"},
    {"id": "phil_hume_causal", "domain": "philosophy", "text": "Hume traced causal inference in human thought to habit"},
    {"id": "phil_hume_short", "domain": "philosophy", "text": "Hume held that causality is a habit"},
    {"id": "ai_lm_context_shift", "domain": "ai", "text": "Language models retrieve static facts when context shifts"},
    {"id": "ai_clinical_umls", "domain": "ai_biomedical", "text": "Clinical models map UMLS concepts to patient diagnoses"},
    {"id": "ai_transformers_rare", "domain": "ai", "text": "Transformers store world facts and retrieve rare entities"},
    {"id": "bio_diabetes_glucose", "domain": "biomedical", "text": "Diabetes causes vascular injury when glucose stays high"},
    {"id": "ai_memory_clinical", "domain": "ai_biomedical", "text": "Memory lookup fires when new clinical concepts appear"},
    {"id": "bio_dopamine_repeat", "domain": "biomedical", "text": "Dopamine receptors regulate reward when dopamine levels rise"},
    {"id": "ai_engram_repeat", "domain": "ai", "text": "Engram tables store rare facts while engram gates filter"},
    {"id": "phil_kant_reason", "domain": "philosophy", "text": "Kant argued that pure reason cannot transcend human experience"},
)


def resolve_router_vs_lexical_paths(
    model_id: str,
    ckpt_dir: str | Path,
    out_path: str | Path,
) -> tuple[Path, Path]:
    """
    Resolve model-scoped checkpoint directory and output JSON path when `"auto"` is specified.
    """
    slug = model_slug_from_id(model_id)
    ck = Path(".cache/runs") / f"{slug}_hnet_conv" if str(ckpt_dir).strip().lower() == "auto" else Path(ckpt_dir)
    op = Path("results") / f"{slug}_router_vs_lexical.json" if str(out_path).strip().lower() == "auto" else Path(out_path)
    return ck, op


def _safe_rate(num: int, den: int) -> float:
    """
    Return `num / den` as a float, or `NaN` when the denominator is zero.
    """
    return float(num / den) if den > 0 else float("nan")


def _binary_confusion_metrics(b: np.ndarray, h: np.ndarray) -> dict[str, float | int]:
    """
    Compute binary overlap statistics (IoU, precision, recall, F1, agreement, Cohen's kappa) for two boolean arrays.
    """
    n = int(b.size)
    tp = int(np.sum(b & h))
    fp = int(np.sum(b & ~h))
    fn = int(np.sum(~b & h))
    tn = int(np.sum(~b & ~h))
    p_o = (tp + tn) / max(n, 1)
    p_e = (((tp + fp) * (tp + fn)) + ((fn + tn) * (fp + tn))) / max(n * n, 1)
    kappa = (p_o - p_e) / (1.0 - p_e) if abs(1.0 - p_e) > 1e-12 else 0.0
    return {
        "n_tokens": n,
        "tp": tp,
        "fp_brm_only": fp,
        "fn_heur_only": fn,
        "tn": tn,
        "brm_rate": float((tp + fp) / n),
        "heuristic_rate": float((tp + fn) / n),
        "agreement": float(p_o),
        "jaccard_iou": float(tp / max(tp + fp + fn, 1)),
        "precision": float(tp / max(tp + fp, 1)),
        "recall": float(tp / max(tp + fn, 1)),
        "f1": float((2 * tp) / max(2 * tp + fp + fn, 1)),
        "cohens_kappa": float(kappa),
    }


def compute_routing_disagreement(
    brm_rows: list[np.ndarray],
    heur_rows: list[np.ndarray],
    token_str_rows: list[list[str]],
    token_id_rows: list[np.ndarray],
    common_token_ids: frozenset[int] | set[int],
) -> dict[str, float | int]:
    """
    Compute exact binary routing disagreement and conditional linguistic/frequency rates over valid `pos >= 1` tokens.
    """
    b_list, h_list, tid_list, cls_list = [], [], [], []
    for bm, hm, toks, tids in zip(brm_rows, heur_rows, token_str_rows, token_id_rows):
        n_tok = min(len(bm), len(hm), len(toks), len(tids))
        if n_tok <= 1:
            continue
        b_list.append(np.asarray(bm[1:n_tok], dtype=bool))
        h_list.append(np.asarray(hm[1:n_tok], dtype=bool))
        tid_list.append(np.asarray(tids[1:n_tok], dtype=np.int64))
        cls_list.extend(classify_subword_token(toks[p], pos=p) for p in range(1, n_tok))

    if not b_list:
        return {"n_tokens": 0}

    b = np.concatenate(b_list)
    h = np.concatenate(h_list)
    tids = np.concatenate(tid_list)
    cls_arr = np.asarray(cls_list, dtype=object)

    w_init = cls_arr == "word_initial_content"
    sub_cont = cls_arr == "subword_continuation"
    stop_m = cls_arr == "stopword"
    punct_m = cls_arr == "punct_space"
    non_stop = w_init | sub_cont
    rare_m = np.fromiter((int(t) not in common_token_ids for t in tids.tolist()), dtype=bool, count=tids.size)
    comm_m = ~rare_m

    stats = _binary_confusion_metrics(b, h)
    stats.update({
        "n_word_init_content": int(w_init.sum()),
        "content_word_skip_rate": _safe_rate(int(np.sum((~b) & w_init)), int(w_init.sum())),
        "all_non_stopword_skip_rate": _safe_rate(int(np.sum((~b) & non_stop)), int(non_stop.sum())),
        "n_subword_cont": int(sub_cont.sum()),
        "subword_continuation_hit_rate": _safe_rate(int(np.sum(b & sub_cont)), int(sub_cont.sum())),
        "stopword_hit_rate": _safe_rate(int(np.sum(b & stop_m)), int(stop_m.sum())),
        "punct_hit_rate": _safe_rate(int(np.sum(b & punct_m)), int(punct_m.sum())),
        "n_rare": int(rare_m.sum()),
        "rare_token_skip_rate": _safe_rate(int(np.sum((~b) & rare_m)), int(rare_m.sum())),
        "n_common": int(comm_m.sum()),
        "common_token_hit_rate": _safe_rate(int(np.sum(b & comm_m)), int(comm_m.sum())),
    })
    return stats


def _scan_single_doc_mentions(
    bm: np.ndarray,
    tids: np.ndarray,
    toks: list[str],
    cid: str,
    whole_word_content_only: bool,
    pos_bin_size: int,
) -> tuple[dict[int, list[float]], list[tuple[str, int, bool, float]]]:
    """
    Collect per-token-ID mention hits and position-binned observations for one document (`pos == 0` marked seen).
    """
    n_tok = min(len(bm), len(tids), len(toks))
    if n_tok <= 2:
        return {}, []
    pos0_tid = int(tids[0])
    occ: dict[int, list[float]] = {}
    occ_pos: dict[int, list[tuple[int, float]]] = {}
    seen_tids: set[int] = {pos0_tid}

    for pos in range(1, n_tok):
        tid = int(tids[pos])
        if whole_word_content_only and classify_subword_token(toks[pos], pos=pos) != "word_initial_content":
            seen_tids.add(tid)
            continue
        fired = float(bool(bm[pos]))
        if tid == pos0_tid:
            continue
        occ.setdefault(tid, []).append(fired)
        occ_pos.setdefault(tid, []).append((pos // pos_bin_size, fired))
        seen_tids.add(tid)

    # Emit position-matched observations strictly for repeated word types (len >= 2) to exclude singletons.
    bin_obs: list[tuple[str, int, bool, float]] = []
    for tid, entries in occ_pos.items():
        if len(entries) < 2:
            continue
        for m_idx, (pbin, fired) in enumerate(entries):
            bin_obs.append((cid, pbin, m_idx >= 1, fired))
    return occ, bin_obs


def _collect_doc_repetition_observations(
    mask_rows: list[np.ndarray],
    token_id_rows: list[np.ndarray],
    token_str_rows: list[list[str]],
    cluster_ids: list[str] | None,
    whole_word_content_only: bool,
    pos_bin_size: int,
) -> dict[str, object]:
    """
    Collect within-doc paired 1st-vs-2nd+ rates and per-position-bin mentions across all documents.
    """
    doc_f, doc_r, doc_s, doc_cids = [], [], [], []
    pool_f, pool_r, pool_s = [], [], []
    bin_obs: list[tuple[str, int, bool, float]] = []

    for d_idx, (bm, tids, toks) in enumerate(zip(mask_rows, token_id_rows, token_str_rows)):
        cid = cluster_ids[d_idx] if cluster_ids is not None else f"doc_{d_idx}"
        occ, doc_bins = _scan_single_doc_mentions(bm, tids, toks, cid, whole_word_content_only, pos_bin_size)
        bin_obs.extend(doc_bins)
        d_f = [hits[0] for hits in occ.values() if len(hits) >= 2]
        d_r = [float(np.mean(hits[1:])) for hits in occ.values() if len(hits) >= 2]
        d_s = [hits[1] for hits in occ.values() if len(hits) >= 2]
        if d_f:
            doc_f.append(float(np.mean(d_f)))
            doc_r.append(float(np.mean(d_r)))
            doc_s.append(float(np.mean(d_s)))
            doc_cids.append(cid)
            pool_f.extend(d_f)
            pool_r.extend(d_r)
            pool_s.extend(d_s)

    return {
        "doc_f": doc_f,
        "doc_r": doc_r,
        "doc_s": doc_s,
        "doc_cids": doc_cids,
        "pool_f": pool_f,
        "pool_r": pool_r,
        "pool_s": pool_s,
        "bin_obs": bin_obs,
    }


def _build_pos_bin_tables(
    bin_obs: list[tuple[str, int, bool, float]],
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Aggregate `(cluster, pos_bin, is_repeat, fired)` observations into `(n_clusters, n_bins)` count/sum matrices.
    """
    cid_to_idx: dict[str, int] = {}
    max_bin = 0
    for cid, pbin, _, _ in bin_obs:
        if cid not in cid_to_idx:
            cid_to_idx[cid] = len(cid_to_idx)
        if pbin > max_bin:
            max_bin = pbin

    n_clust, n_bins = len(cid_to_idx), max_bin + 1
    f_sum = np.zeros((n_clust, n_bins), dtype=np.float64)
    f_cnt = np.zeros((n_clust, n_bins), dtype=np.float64)
    r_sum = np.zeros((n_clust, n_bins), dtype=np.float64)
    r_cnt = np.zeros((n_clust, n_bins), dtype=np.float64)
    for cid, pbin, is_rep, fired in bin_obs:
        ci = cid_to_idx[cid]
        if is_rep:
            r_sum[ci, pbin] += fired
            r_cnt[ci, pbin] += 1.0
        else:
            f_sum[ci, pbin] += fired
            f_cnt[ci, pbin] += 1.0
    return f_sum, f_cnt, r_sum, r_cnt


def _compute_position_matched_control(
    bin_obs: list[tuple[str, int, bool, float]],
    pos_bin_size: int,
    n_reps: int,
    seed: int,
) -> dict[str, float | int]:
    """
    Compare 1st-mention vs. 2nd+-mention lookup rates within matched sequence-position bins via cluster bootstrap.
    """
    if not bin_obs:
        return {"pos_bin_size": int(pos_bin_size), "n_matched_bins": 0, "n_repeat_mentions": 0}

    f_sum, f_cnt, r_sum, r_cnt = _build_pos_bin_tables(bin_obs)
    n_clust = int(f_sum.shape[0])
    tot_f_sum, tot_f_cnt = f_sum.sum(axis=0), f_cnt.sum(axis=0)
    tot_r_sum, tot_r_cnt = r_sum.sum(axis=0), r_cnt.sum(axis=0)
    ok = (tot_f_cnt > 0.0) & (tot_r_cnt > 0.0)
    if not np.any(ok):
        return {"pos_bin_size": int(pos_bin_size), "n_matched_bins": 0, "n_repeat_mentions": 0}

    w = tot_r_cnt[ok]
    w_sum = float(w.sum())
    obs_first = float(np.sum(w * (tot_f_sum[ok] / tot_f_cnt[ok])) / w_sum)
    obs_repeat = float(np.sum(w * (tot_r_sum[ok] / tot_r_cnt[ok])) / w_sum)
    obs_delta = obs_first - obs_repeat

    rng = np.random.default_rng(seed)
    deltas = np.empty(n_reps, dtype=np.float64)
    for start in range(0, n_reps, 500):
        m = min(500, n_reps - start)
        draws = rng.integers(0, n_clust, size=(m, n_clust))
        bf_s, bf_c = f_sum[draws].sum(axis=1), f_cnt[draws].sum(axis=1)
        br_s, br_c = r_sum[draws].sum(axis=1), r_cnt[draws].sum(axis=1)
        bw = np.where((bf_c > 0.0) & (br_c > 0.0), br_c, 0.0)
        b_diff = np.divide(bf_s, np.maximum(bf_c, 1.0)) - np.divide(br_s, np.maximum(br_c, 1.0))
        deltas[start : start + m] = (bw * b_diff).sum(axis=1) / np.maximum(bw.sum(axis=1), 1.0)

    lo, hi = np.percentile(deltas, [2.5, 97.5])
    p_val = float((np.sum(np.abs(deltas - deltas.mean()) >= abs(obs_delta)) + 1) / (n_reps + 1))
    return {
        "pos_bin_size": int(pos_bin_size),
        "n_clusters": n_clust,
        "n_matched_bins": int(ok.sum()),
        "n_first_mentions": int(tot_f_cnt[ok].sum()),
        "n_repeat_mentions": int(tot_r_cnt[ok].sum()),
        "matched_first_rate": obs_first,
        "matched_repeat_rate": obs_repeat,
        "delta": obs_delta,
        "ci_low": float(lo),
        "ci_high": float(hi),
        "se": float(deltas.std(ddof=1)),
        "p_value": p_val,
    }


def compute_contextual_repetition_stats(
    mask_rows: list[np.ndarray],
    token_id_rows: list[np.ndarray],
    token_str_rows: list[list[str]],
    *,
    cluster_ids: list[str] | None = None,
    whole_word_content_only: bool = True,
    pos_bin_size: int = 16,
    n_reps: int = 10000,
    seed: int = 42,
) -> dict[str, object]:
    """
    Measure 1st-mention vs. 2nd+-mention lookup rates on repeated whole-word content token IDs (`pos >= 1`).

    Marks `pos == 0` tokens as already seen so forced start boundaries cannot confound 1st mentions,
    clusters bootstrap replicates by `cluster_ids`, and includes a `pos_bin_size`-token position-matched
    control to separate genuine contextual novelty from sequence-position decay.
    """
    obs = _collect_doc_repetition_observations(
        mask_rows,
        token_id_rows,
        token_str_rows,
        cluster_ids=cluster_ids,
        whole_word_content_only=whole_word_content_only,
        pos_bin_size=pos_bin_size,
    )
    doc_f: list[float] = obs["doc_f"]
    doc_r: list[float] = obs["doc_r"]
    doc_s: list[float] = obs["doc_s"]
    doc_cids: list[str] = obs["doc_cids"]
    if not doc_f:
        return {"n_docs_with_repeats": 0, "n_repeated_token_types": 0}

    boot_rep = bootstrap_paired_delta(doc_f, doc_r, cluster_ids=doc_cids, n_reps=n_reps, seed=seed)
    boot_sec = bootstrap_paired_delta(doc_f, doc_s, cluster_ids=doc_cids, n_reps=n_reps, seed=seed + 1)
    pos_ctrl = _compute_position_matched_control(obs["bin_obs"], pos_bin_size=pos_bin_size, n_reps=n_reps, seed=seed + 2)
    first_doc_mean = float(np.mean(doc_f))
    rep_doc_mean = float(np.mean(doc_r))
    sec_doc_mean = float(np.mean(doc_s))
    first_pool = float(np.mean(obs["pool_f"]))
    rep_pool = float(np.mean(obs["pool_r"]))
    return {
        "n_docs_with_repeats": len(doc_f),
        "n_clusters_with_repeats": len(set(doc_cids)),
        "n_repeated_token_types": len(obs["pool_f"]),
        "doc_first_mention_rate": first_doc_mean,
        "doc_repeat_mention_rate": rep_doc_mean,
        "doc_second_mention_rate": sec_doc_mean,
        "doc_delta_first_minus_repeat": float(first_doc_mean - rep_doc_mean),
        "doc_rel_drop_pct": float(100.0 * (first_doc_mean - rep_doc_mean) / max(first_doc_mean, 1e-9)),
        "doc_paired_bootstrap_first_vs_repeat": boot_rep,
        "doc_paired_bootstrap_first_vs_second": boot_sec,
        "position_matched_control": pos_ctrl,
        "pooled_first_mention_rate": first_pool,
        "pooled_repeat_mention_rate": rep_pool,
        "pooled_second_mention_rate": float(np.mean(obs["pool_s"])),
        "pooled_delta_first_minus_repeat": float(first_pool - rep_pool),
    }


class _Layer2HiddenCollector:
    """
    Captures mean Layer-2 pre-PLE hidden inputs, `input_ids`, and `valid_mask` without touching the LUT.
    """

    def __init__(self, ple: torch.nn.Module) -> None:
        self.ple = ple
        self.records: list[dict[str, torch.Tensor]] = []

    def __call__(self, hidden_states: torch.Tensor, input_ids: torch.Tensor, cache, conv_mask=None, **kwargs):
        vm = conv_mask.bool() if conv_mask is not None else torch.ones(input_ids.shape, device=hidden_states.device, dtype=torch.bool)
        h_mean = hidden_states.unflatten(-1, (int(self.ple.hc_count), int(self.ple.hidden_size))).mean(dim=-2)
        self.records.append({
            "h_mean": h_mean.detach().to(dtype=torch.float32, device="cpu"),
            "input_ids": input_ids.detach().cpu(),
            "valid": vm.detach().cpu(),
        })
        raise _StopAfterLayer2()


def _collect_layer2_hidden_stream(
    model,
    tokenizer,
    ple: torch.nn.Module,
    texts: list[str],
    batch_size: int,
    max_length: int = 192,
) -> list[dict[str, torch.Tensor]]:
    """
    Collect Layer-2 hidden inputs for `texts` via fast early exit right before Layer-2 PLE.
    """
    orig_fwd = ple.forward
    col = _Layer2HiddenCollector(ple)
    ple.forward = col
    in_dev = input_device(model)
    try:
        for start in range(0, len(texts), batch_size):
            enc = tokenizer(
                texts[start : start + batch_size],
                return_tensors="pt",
                padding=True,
                truncation=True,
                max_length=max_length,
            )
            with torch.no_grad():
                try:
                    model.model.language_model(
                        input_ids=enc["input_ids"].to(in_dev),
                        attention_mask=enc["attention_mask"].to(in_dev),
                        use_cache=False,
                    )
                except _StopAfterLayer2:
                    pass
    finally:
        ple.forward = orig_fwd
    return col.records


def _unpack_stream_decisions(
    batches: list[dict[str, torch.Tensor]],
    cluster_ids: list[str],
    tokenizer,
    routers: dict[str, torch.nn.Module],
    lex_state: LexicalHeuristicState,
    dev: torch.device,
) -> dict[str, object]:
    """
    Evaluate all trained routers and all three naive lexical/frequency heuristics on cached Layer-2 batches.
    """
    tok_str_rows: list[list[str]] = []
    tok_id_rows: list[np.ndarray] = []
    router_masks: dict[str, list[np.ndarray]] = {k: [] for k in routers}
    heur_masks: dict[str, list[np.ndarray]] = {k: [] for k in LEXICAL_ROUTER_KINDS}

    with torch.no_grad():
        for rec in batches:
            h_mean = rec["h_mean"].to(dev)
            ids = rec["input_ids"]
            vm_cpu = rec["valid"].bool()
            vm_dev = vm_cpu.to(dev)

            brm_batch = {
                rname: (rm(h_mean, mask=vm_dev).boundary_mask & vm_dev).cpu().numpy()
                for rname, rm in routers.items()
            }
            heur_batch = {
                hkind: build_lexical_routing_mask(hkind, ids, vm_cpu, lex_state).cpu().numpy()
                for hkind in LEXICAL_ROUTER_KINDS
            }
            ids_np = ids.numpy()
            vm_np = vm_cpu.numpy()
            for r in range(vm_np.shape[0]):
                v_row = vm_np[r]
                row_ids = ids_np[r][v_row]
                tok_id_rows.append(row_ids)
                tok_str_rows.append([tokenizer.decode([int(t)]) for t in row_ids.tolist()])
                for rname, bm in brm_batch.items():
                    router_masks[rname].append(bm[r][v_row])
                for hkind, hm in heur_batch.items():
                    heur_masks[hkind].append(hm[r][v_row])

    assert len(cluster_ids) == len(tok_id_rows), f"cluster_ids len {len(cluster_ids)} != docs {len(tok_id_rows)}"
    return {
        "tok_str_rows": tok_str_rows,
        "tok_id_rows": tok_id_rows,
        "cluster_ids": list(cluster_ids),
        "router_masks": router_masks,
        "heur_masks": heur_masks,
    }


def _realized_rate_from_rows(mask_rows: list[np.ndarray], skip_pos0: bool = False) -> float:
    """
    Compute empirical token lookup rate over per-sequence boolean arrays.
    """
    hits, total = 0, 0
    for bm in mask_rows:
        arr = bm[1:] if skip_pos0 else bm
        hits += int(np.sum(arr))
        total += int(arr.size)
    return float(hits / max(total, 1))


def _summarize_one_stream(
    unpacked: dict[str, object],
    common_token_ids: frozenset[int],
    n_reps: int,
    seed: int,
) -> dict[str, object]:
    """
    Build disagreement tables, realized rates, and cluster-bootstrapped repetition statistics for one stream.
    """
    tok_strs: list[list[str]] = unpacked["tok_str_rows"]
    tok_ids: list[np.ndarray] = unpacked["tok_id_rows"]
    cids: list[str] = unpacked["cluster_ids"]
    r_masks: dict[str, list[np.ndarray]] = unpacked["router_masks"]
    h_masks: dict[str, list[np.ndarray]] = unpacked["heur_masks"]

    rates_all = {k: _realized_rate_from_rows(v, skip_pos0=False) for k, v in (*r_masks.items(), *h_masks.items())}
    rates_tail = {k: _realized_rate_from_rows(v, skip_pos0=True) for k, v in (*r_masks.items(), *h_masks.items())}
    disagreement = {
        rname: {
            hkind: compute_routing_disagreement(rm, h_masks[hkind], tok_strs, tok_ids, common_token_ids)
            for hkind in LEXICAL_ROUTER_KINDS
        }
        for rname, rm in r_masks.items()
    }
    rep_content = {
        name: compute_contextual_repetition_stats(
            mrows, tok_ids, tok_strs, cluster_ids=cids, whole_word_content_only=True, n_reps=n_reps, seed=seed,
        )
        for name, mrows in (*r_masks.items(), *h_masks.items())
    }
    rep_all = {
        name: compute_contextual_repetition_stats(
            mrows, tok_ids, tok_strs, cluster_ids=cids, whole_word_content_only=False, n_reps=n_reps, seed=seed + 10,
        )
        for name, mrows in (*r_masks.items(), *h_masks.items())
    }
    return {
        "n_docs": len(tok_ids),
        "n_clusters": len(set(cids)),
        "n_tokens": int(sum(arr.size for arr in tok_ids)),
        "realized_rates_all": rates_all,
        "realized_rates_pos_ge_1": rates_tail,
        "disagreement": disagreement,
        "repetition_content": rep_content,
        "repetition_all_tokens": rep_all,
    }


def _trace_candidate_sentences(
    model,
    tokenizer,
    ple: torch.nn.Module,
    routers: dict[str, torch.nn.Module],
    lex_state: LexicalHeuristicState,
    dev: torch.device,
    sentences: tuple[dict[str, str], ...] = CANDIDATE_TRACE_SENTENCES,
) -> list[dict[str, object]]:
    """
    Produce exact live per-token routing traces (`p_t`, `b_t`, plus all three heuristics) for candidate sentences.
    """
    traces: list[dict[str, object]] = []
    with torch.no_grad():
        for spec in sentences:
            batches = _collect_layer2_hidden_stream(model, tokenizer, ple, [spec["text"]], batch_size=1, max_length=128)
            rec = batches[0]
            ids = rec["input_ids"]
            vm_cpu = rec["valid"].bool()
            h_mean = rec["h_mean"].to(dev)
            vm_dev = vm_cpu.to(dev)

            r_out = {rname: rm(h_mean, mask=vm_dev) for rname, rm in routers.items()}
            h_out = {hkind: build_lexical_routing_mask(hkind, ids, vm_cpu, lex_state)[0].cpu().numpy() for hkind in LEXICAL_ROUTER_KINDS}
            v_len = int(vm_cpu[0].sum().item())
            tids = ids[0, :v_len].tolist()

            tok_entries: list[dict[str, object]] = []
            for pos, tid in enumerate(tids):
                t_str = tokenizer.decode([int(tid)])
                entry: dict[str, object] = {
                    "pos": pos,
                    "token_id": int(tid),
                    "token": t_str,
                    "token_class": classify_subword_token(t_str, pos=pos),
                    "is_rare_static": lex_state.is_rare_token_id(int(tid)),
                }
                for rname, rout in r_out.items():
                    entry[f"{rname}_p"] = float(rout.boundary_prob[0, pos, -1].item())
                    entry[f"{rname}_b"] = bool(rout.boundary_mask[0, pos].item())
                for hkind, hm in h_out.items():
                    entry[f"{hkind}_b"] = bool(hm[pos])
                tok_entries.append(entry)

            summary_rates = {
                rname: float(sum(int(e[f"{rname}_b"]) for e in tok_entries) / max(v_len, 1))
                for rname in routers
            }
            for hkind in LEXICAL_ROUTER_KINDS:
                summary_rates[hkind] = float(sum(int(e[f"{hkind}_b"]) for e in tok_entries) / max(v_len, 1))
            traces.append({
                "id": spec["id"],
                "domain": spec["domain"],
                "text": spec["text"],
                "n_tokens": v_len,
                "rates": summary_rates,
                "tokens": tok_entries,
            })
    return traces


def _build_diagnostic_streams(
    args: argparse.Namespace,
) -> tuple[dict[str, list[str]], dict[str, list[str]], dict[str, object]]:
    """
    Load disjoint domain streams and 4-script official FLORES+, sharing sentence cluster IDs across FLORES languages.
    """
    dom_cap = 24 if args.smoke else args.max_domain_docs
    pop_cap = 32 if args.smoke else args.max_popqa
    fl_cap = 24 if args.smoke else args.max_flores

    domains, _, popqa_rows = _load_continuous_domains_and_popqa(args.data_dir, dom_cap, pop_cap)
    streams: dict[str, list[str]] = {k: list(v) for k, v in domains.items()}
    streams["popqa"] = [f"Question: {r['question']}\nAnswer: {_popqa_first_answer(r)}" for r in popqa_rows]
    clusters: dict[str, list[str]] = {
        sname: [f"{sname}_{idx}" for idx in range(len(lines))]
        for sname, lines in streams.items()
    }

    flores_texts, _, flores_man = load_flores_official_multilang(args.data_dir / "flores_cache")
    for lang, lines in flores_texts.items():
        sliced = list(lines[:fl_cap] if fl_cap > 0 else lines)
        sname = f"flores_{lang}"
        streams[sname] = sliced
        clusters[sname] = [f"flores_sent_{idx}" for idx in range(len(sliced))]

    manifests = {
        "counts": {k: len(v) for k, v in streams.items()},
        "flores": flores_man,
        "smoke": bool(args.smoke),
    }
    return streams, clusters, manifests


def _load_trained_routers(ckpt_dir: Path, d_hid: int, dev: torch.device) -> dict[str, torch.nn.Module]:
    """
    Load available trained H-Net routers (`brm_n4_int4` required; `brm_n2_int4` optional) onto `dev`.
    """
    routers: dict[str, torch.nn.Module] = {}
    for rname, fname in (("brm_n4_int4", "brm_n4_int4.pt"), ("brm_n2_int4", "brm_n2_int4.pt")):
        cpath = ckpt_dir / fname
        if cpath.is_file():
            rm, _, _ = load_brm_checkpoint(cpath, d_hid, dev)
            assert rm is not None, f"expected trained router weights in {cpath}"
            routers[rname] = rm.eval()
    assert "brm_n4_int4" in routers, f"missing required checkpoint {ckpt_dir / 'brm_n4_int4.pt'}"
    return routers


def _print_diagnostic_summary(report: dict[str, object]) -> None:
    """
    Print a concise console summary of disagreement metrics, repetition drops, and live traces.
    """
    cal = report["lexical_calibration"]
    print(
        f"[router-vs-lexical] Calibrated k={cal['content_stride']} (EN={cal['en_content_stride_rate']:.3f}) "
        f"| rarity count<={cal['rarity_max_count']} (common={cal['n_common_vocab']}, "
        f"EN={cal['en_rarity_rate']:.3f}, multi={cal['multi_rarity_rate']:.3f})",
        flush=True,
    )
    for sname, sdata in report["streams"].items():
        dis = sdata["disagreement"]["brm_n4_int4"]
        rep = sdata["repetition_content"]["brm_n4_int4"]
        rep_s = sdata["repetition_content"]["static_rarity"]
        d_ns, d_sr = dis["lexical_no_stopword"], dis["static_rarity"]
        delta_brm = rep.get("doc_delta_first_minus_repeat", float("nan"))
        delta_pm = rep.get("position_matched_control", {}).get("delta", float("nan"))
        delta_sr = rep_s.get("doc_delta_first_minus_repeat", float("nan"))
        print(
            f"  {sname:18s} | brm={d_ns['brm_rate']:.3f} ns={d_ns['heuristic_rate']:.3f} sr={d_sr['heuristic_rate']:.3f} "
            f"| IoU(ns/sr)={d_ns['jaccard_iou']:.3f}/{d_sr['jaccard_iou']:.3f} "
            f"| kappa(ns/sr)={d_ns['cohens_kappa']:.3f}/{d_sr['cohens_kappa']:.3f} "
            f"| skip(CW/rare)={d_ns['content_word_skip_rate']:.3f}/{d_sr['rare_token_skip_rate']:.3f} "
            f"| rep1-2+(doc/pm/sr)={delta_brm:+.3f}/{delta_pm:+.3f}/{delta_sr:+.3f}",
            flush=True,
        )
    for tr in report["candidate_traces"]:
        parts = [
            f"[{t['token'].strip() or repr(t['token'])}:{t['brm_n4_int4_p']:.2f}]"
            if t["brm_n4_int4_b"]
            else f"{t['token'].strip() or repr(t['token'])}:{t['brm_n4_int4_p']:.2f}"
            for t in tr["tokens"]
        ]
        print(f"  [trace] {tr['id']:22s} | {' '.join(parts)}", flush=True)


def _evaluate_all_streams(
    model,
    tokenizer,
    ple: torch.nn.Module,
    routers: dict[str, torch.nn.Module],
    lex_state: LexicalHeuristicState,
    streams: dict[str, list[str]],
    clusters: dict[str, list[str]],
    dev: torch.device,
    args: argparse.Namespace,
) -> tuple[dict[str, object], dict[str, object]]:
    """
    Run Layer-0..1 collection and compute per-stream and pooled overall disagreement + repetition summaries.
    """
    stream_reports: dict[str, object] = {}
    agg = {
        "tok_str_rows": [],
        "tok_id_rows": [],
        "cluster_ids": [],
        "router_masks": {k: [] for k in routers},
        "heur_masks": {k: [] for k in LEXICAL_ROUTER_KINDS},
    }
    n_reps = 500 if args.smoke else args.n_reps
    for s_idx, (sname, texts) in enumerate(streams.items()):
        batches = _collect_layer2_hidden_stream(model, tokenizer, ple, texts, args.batch_size, max_length=args.max_length)
        unpacked = _unpack_stream_decisions(batches, clusters[sname], tokenizer, routers, lex_state, dev)
        stream_reports[sname] = _summarize_one_stream(
            unpacked, lex_state.common_token_ids, n_reps=n_reps, seed=args.seed + 100 * s_idx,
        )
        agg["tok_str_rows"].extend(unpacked["tok_str_rows"])
        agg["tok_id_rows"].extend(unpacked["tok_id_rows"])
        agg["cluster_ids"].extend(unpacked["cluster_ids"])
        for k in routers:
            agg["router_masks"][k].extend(unpacked["router_masks"][k])
        for k in LEXICAL_ROUTER_KINDS:
            agg["heur_masks"][k].extend(unpacked["heur_masks"][k])
    overall_summary = _summarize_one_stream(agg, lex_state.common_token_ids, n_reps=n_reps, seed=args.seed + 9999)
    return stream_reports, overall_summary


def run_router_vs_lexical_diagnostic(args: argparse.Namespace) -> dict[str, object]:
    """
    Execute the fast Layer-0..1 contextual-vs-lexical router diagnostic and write atomic JSON output.
    """
    t0 = time.time()
    runtime_env = collect_runtime_env_metadata()
    max_loaded = 1 if "qwen3.8" in args.model_id.lower() else None
    model, tokenizer = load_qwen_engram_model(
        args.model_id,
        args.offload_dir,
        gpu_layers=args.gpu_layers,
        cpu_layers=args.cpu_layers,
        cluster_auto=(args.cluster_auto == "yes"),
        max_loaded_layer=max_loaded,
        lut_cache_dir=args.lut_cache_dir,
    )
    tc = getattr(getattr(model, "config", None), "text_config", getattr(model, "config", None))
    ple_ids = getattr(tc, "ple_layer_ids", None)
    ple_idx = int(ple_ids[0]) - 1 if ple_ids else 1
    ple = model.model.language_model.layers[ple_idx].ple
    dev = next(ple.norm_conv.parameters()).device

    routers = _load_trained_routers(args.ckpt_dir, int(ple.hidden_size), dev)
    lex_state, cal = build_calibrated_lexical_state(tokenizer, args.data_dir, train_docs=64 if args.smoke else 3200)
    streams, clusters, manifests = _build_diagnostic_streams(args)
    stream_reports, overall_summary = _evaluate_all_streams(
        model, tokenizer, ple, routers, lex_state, streams, clusters, dev, args,
    )
    traces = _trace_candidate_sentences(model, tokenizer, ple, routers, lex_state, dev)

    del model
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    report: dict[str, object] = {
        "model_id": args.model_id,
        "ckpt_dir": str(args.ckpt_dir),
        "runtime_env": runtime_env,
        "manifests": manifests,
        "lexical_calibration": cal,
        "routers_evaluated": list(routers),
        "heuristics_evaluated": list(LEXICAL_ROUTER_KINDS),
        "overall": overall_summary,
        "streams": stream_reports,
        "candidate_traces": traces,
        "elapsed_seconds": float(time.time() - t0),
    }
    args.out_path.parent.mkdir(parents=True, exist_ok=True)
    save_json_atomic(args.out_path, report)
    mirror_output_dir(args.out_path.parent)
    from evaluation.wandb_logger import log_router_vs_lexical_to_wandb  # noqa: PLC0415

    log_router_vs_lexical_to_wandb(report)
    _print_diagnostic_summary(report)
    print(f"[router-vs-lexical] Wrote {args.out_path} in {report['elapsed_seconds']:.1f}s", flush=True)
    return report


def parse_args() -> argparse.Namespace:
    """
    Parse CLI arguments for the fast Layer-0..1 contextual-vs-lexical router diagnostic.
    """
    p = argparse.ArgumentParser(description="Fast Layer-0..1 contextual vs. lexical routing diagnostic for Qwen4.")
    p.add_argument("--model-id", default="Qwen/Qwen4-35B-A3B-FP8")
    p.add_argument("--ckpt-dir", default="auto")
    p.add_argument("--data-dir", type=Path, default=Path(".cache/data"))
    p.add_argument("--out-path", default="auto")
    p.add_argument("--offload-dir", type=Path, default=Path(".cache/offload"))
    p.add_argument("--lut-cache-dir", default=".cache/qwen38_lut")
    p.add_argument("--gpu-layers", type=int, default=2)
    p.add_argument("--cpu-layers", type=int, default=0)
    p.add_argument("--cluster-auto", choices=("yes", "no"), default="no")
    p.add_argument("--max-domain-docs", type=int, default=200)
    p.add_argument("--max-popqa", type=int, default=300)
    p.add_argument("--max-flores", type=int, default=250)
    p.add_argument("--max-length", type=int, default=192)
    p.add_argument("--batch-size", type=int, default=16)
    p.add_argument("--n-reps", type=int, default=10000)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--smoke", choices=("yes", "no"), default="no")
    args = p.parse_args()
    args.ckpt_dir, args.out_path = resolve_router_vs_lexical_paths(args.model_id, args.ckpt_dir, args.out_path)
    args.smoke = args.smoke == "yes"
    return args


def main() -> None:
    """
    Run the fast Layer-0..1 contextual-vs-lexical diagnostic and save its atomic JSON report.
    """
    run_router_vs_lexical_diagnostic(parse_args())


if __name__ == "__main__":
    main()
