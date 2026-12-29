"""
Strict zero-truncation Qwen4 scoring and representation diagnostics for the frozen ACL 2027 suite.

Provides reusable, per-item-logging scorers for:
- Seven-stream Domain BPB + exact gathered rows/bytes + dense-surprisal loss stratification
- Strict continuation BPB for balanced Noisy HellaSwag and full variable-choice ARC-Challenge
- `lm-eval` space-delimited suffix NLL for audited XWinograd-ZH (asserting identical suffix IDs)
- Common-prefix summed log-prob for BLiMP (`67 x 200` + equal-token-&-byte sensitivity)
- Single-token `A-D` logit MC for MMLU-Redux 2.0 (`max_length=4096`) and RACE-High (`max_length=2048`)
- Batched greedy 15-shot PopQA generation with dual strict alias EM and GateRQ first-line scoring
- Unconfounded Few-NERD (`4,000` unique unambiguous final-entity-token geometry, same-sentence banned)
- Official WiC (`train 5,428 -> val 638` target-span AUROC primary + train-fit linear probe)
- Official FLORES+ / FLORES-200 (`1,012` x 4 language pairs raw R@1, Mutual k-NN, L2-vs-L20 crossover)
- Optional appendix PAWS (`train -> val 8,000` fixed-layer probe)
"""

from __future__ import annotations

import math
import time

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, silhouette_score
from sklearn.model_selection import GroupKFold
import torch
import torch.nn.functional as F

from data.form_meaning_datasets import char_spans_to_bpe_mask, content_mask_qwen4, final_true_index_mask
from data.ruler_niah import RULER_TOKENS_TO_GENERATE, score_ruler_prediction
from evaluation.acl_bootstrap_stats import (
    popqa_first_line_match,
    popqa_strict_alias_em,
    summarize_surprisal_stratification,
)
from evaluation.audit_qwen4_reviewer_suite import _batch_ce_sums, _forward_hidden_or_logits, _lm_head_device, _row_ce_sum
from evaluation.engram_adapters import input_device
from evaluation.form_meaning_collectors import Qwen4FormMeaningCollector, _EarlyStopForward, make_sorted_batches
from evaluation.qwen4_router_ops import Qwen4ExtendedEngramController, build_uniform_matched_mask


BLIMP_QWEN4_PREFIX = "\n"
QWEN4_FIXED_LAYERS = (2, 12, 20, 28)
QWEN38_FIXED_LAYERS = (2, 14, 24, 34)
RULER_DEFAULT_BATCH_SIZES = {
    4096: 4,
    8192: 2,
    16384: 1,
}


def _build_gpt2_byte_decoder() -> dict[str, int]:
    """
    Build the exact 256-entry inverse byte-level BPE map used by GPT-2 and Qwen tokenizers.
    """
    bs = (
        list(range(ord("!"), ord("~") + 1))
        + list(range(ord("¡"), ord("¬") + 1))
        + list(range(ord("®"), ord("ÿ") + 1))
    )
    cs = list(bs)
    extra = 0
    for byte_val in range(256):
        if byte_val not in bs:
            bs.append(byte_val)
            cs.append(256 + extra)
            extra += 1
    return {chr(ch): b for b, ch in zip(bs, cs)}


_GPT2_BYTE_DECODER = _build_gpt2_byte_decoder()


def truncate_utf8_char_boundary(text: str, max_bytes: int = 511) -> str:
    """
    Truncate `text` to the longest valid UTF-8 prefix of at most `max_bytes` bytes.
    """
    raw = text.encode("utf-8")
    if len(raw) <= max_bytes:
        return text
    return raw[:max_bytes].decode("utf-8", errors="ignore")


def bpe_token_byte_length(tokenizer, token_id: int) -> int:
    """
    Compute raw UTF-8 byte length of a single token directly from byte-level BPE tokens without `U+FFFD` inflation.
    """
    tok = tokenizer.convert_ids_to_tokens(int(token_id)) if hasattr(tokenizer, "convert_ids_to_tokens") else None
    if isinstance(tok, bytes):
        return len(tok)
    if isinstance(tok, str) and tok and all(ch in _GPT2_BYTE_DECODER for ch in tok):
        return len(bytes(_GPT2_BYTE_DECODER[ch] for ch in tok))
    return len(tokenizer.decode([int(token_id)], skip_special_tokens=True).encode("utf-8"))


def _pack_id_batch_left(
    seqs: list[list[int]],
    pad: int,
    dev: torch.device,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    Left-pad variable-length prompt ID lists for exact KV-cached prefill (`last valid token at -1`).
    """
    mlen = max(len(s) for s in seqs)
    bsz = len(seqs)
    ids = torch.full((bsz, mlen), pad, dtype=torch.long, device=dev)
    attn = torch.zeros((bsz, mlen), dtype=torch.long, device=dev)
    lens = torch.zeros(bsz, dtype=torch.long, device=dev)
    for bi, seq in enumerate(seqs):
        n = len(seq)
        ids[bi, mlen - n :] = torch.tensor(seq, dtype=torch.long, device=dev)
        attn[bi, mlen - n :] = 1
        lens[bi] = n
    pos_ids = (attn.cumsum(dim=-1) - 1).clamp_min(0)
    return ids, attn, pos_ids, lens


def _forward_hidden_or_logits_kv(
    model,
    ids: torch.Tensor,
    attn: torch.Tensor,
    position_ids: torch.Tensor,
    cache,
) -> tuple[torch.Tensor | None, torch.Tensor | None, object]:
    """
    Execute one KV-cached forward pass returning `(last_hidden_state, logits, updated_cache)`.
    """
    if hasattr(model, "model") and hasattr(model.model, "language_model") and hasattr(model, "lm_head"):
        out = model.model.language_model(
            input_ids=ids,
            attention_mask=attn,
            position_ids=position_ids,
            past_key_values=cache,
            use_cache=True,
        )
        next_cache = getattr(out, "past_key_values", None)
        if next_cache is None:
            next_cache = getattr(out, "cache", None)
        return out.last_hidden_state, None, next_cache

    out = model(
        input_ids=ids,
        attention_mask=attn,
        position_ids=position_ids,
        past_key_values=cache,
        use_cache=True,
    )
    next_cache = getattr(out, "past_key_values", None)
    if next_cache is None:
        next_cache = getattr(out, "cache", None)
    return None, out.logits, next_cache


def _adaptive_batches(lengths: list[int], max_batch: int, token_budget: int = 8192) -> list[list[int]]:
    """
    Group indices sorted by sequence length into memory-bounded batches respecting `token_budget`.
    """
    order = sorted(range(len(lengths)), key=lambda i: lengths[i])
    batches, cur, cur_max = [], [], 0
    for idx in order:
        ln = max(int(lengths[idx]), 1)
        next_max = max(cur_max, ln)
        if cur and (len(cur) >= max_batch or next_max * (len(cur) + 1) > token_budget):
            batches.append(cur)
            cur, cur_max = [idx], ln
        else:
            cur.append(idx)
            cur_max = next_max
    if cur:
        batches.append(cur)
    return batches


def _pad_id(tokenizer) -> int:
    """
    Return integer padding token ID for `tokenizer`.
    """
    return int(tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id)


def _pack_id_batch(seqs: list[list[int]], pad: int, dev: torch.device) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    Pad variable-length token ID lists into `(ids, attn, last_pos)` tensors on `dev`.
    """
    mlen = max(len(s) for s in seqs)
    ids = torch.full((len(seqs), mlen), pad, dtype=torch.long, device=dev)
    attn = torch.zeros((len(seqs), mlen), dtype=torch.long, device=dev)
    last_pos = torch.zeros(len(seqs), dtype=torch.long, device=dev)
    for bi, seq in enumerate(seqs):
        ids[bi, : len(seq)] = torch.tensor(seq, dtype=torch.long, device=dev)
        attn[bi, : len(seq)] = 1
        last_pos[bi] = len(seq) - 1
    return ids, attn, last_pos


def _last_token_logits(model, last_h: torch.Tensor | None, logits: torch.Tensor | None, last_pos: torch.Tensor) -> torch.Tensor:
    """
    Extract `[B, V]` logits strictly at each sequence's final valid position `last_pos`.
    """
    ar = torch.arange(last_pos.shape[0], device=last_pos.device)
    if logits is not None:
        return logits[ar.to(logits.device), last_pos.to(logits.device)].float()
    assert last_h is not None, "expected hidden states when logits are None"
    h_sel = last_h[ar.to(last_h.device), last_pos.to(last_h.device)]
    hd = _lm_head_device(model)
    return model.lm_head(h_sel.to(hd) if hd is not None else h_sel).float()


def _l2_normalize(x: np.ndarray) -> np.ndarray:
    """
    Row-normalize a 2D float64 matrix to unit Euclidean length.
    """
    arr = np.asarray(x, dtype=np.float64)
    return arr / np.maximum(np.linalg.norm(arr, axis=-1, keepdims=True), 1e-12)


def _row_token_nlls(model, last_h: torch.Tensor | None, logits: torch.Tensor | None, ids: torch.Tensor, mask: torch.Tensor) -> np.ndarray:
    """
    Compute per-position negative log-likelihoods (nats) for positions where `mask[1:]` is True on one row.
    """
    vm = mask[1:].bool()
    if not vm.any():
        return np.zeros(0, dtype=np.float32)
    if logits is not None:
        dev = logits.device
        return F.cross_entropy(logits[:-1][vm.to(dev)].float(), ids[1:].to(dev)[vm.to(dev)], reduction="none").detach().cpu().numpy().astype(np.float32)

    assert last_h is not None
    dev, hd = last_h.device, _lm_head_device(model)
    h_sel, row_t = last_h[:-1][vm.to(dev)], ids[1:].to(dev)[vm.to(dev)]
    out = []
    for s in range(0, h_sel.shape[0], 256):
        hc, tc = h_sel[s : s + 256], row_t[s : s + 256]
        lc = model.lm_head(hc.to(hd) if hd is not None else hc).float()
        out.append(F.cross_entropy(lc, tc.to(lc.device), reduction="none").detach().cpu().numpy())
    return np.concatenate(out).astype(np.float32)


def _summarize_bpb_metrics(
    doc_nats: np.ndarray,
    doc_bytes: np.ndarray,
    doc_chars: np.ndarray,
    doc_tokens: np.ndarray,
    doc_lookups: np.ndarray,
    first_tok_bytes: np.ndarray,
    controller: Qwen4ExtendedEngramController,
    tok_nlls: list[np.ndarray] | None,
) -> dict:
    """
    Assemble scalar BPB, per-doc nats/bytes, realized rate, and gathered row/byte volume diagnostics for one stream.
    """
    tot_nats, tot_bytes = float(doc_nats.sum()), int(doc_bytes.sum())
    tot_chars = int(doc_chars.sum())
    ple_dim = int(controller.ple.value_proj.in_features)
    gathered_rows = int(doc_lookups.sum())
    res = {
        "bpb": float(tot_nats / max(tot_bytes * math.log(2.0), 1e-12)),
        "doc_bpb": [float(x) for x in (doc_nats / (doc_bytes * math.log(2.0))).tolist()],
        "doc_nats": [float(x) for x in doc_nats.tolist()],
        "doc_bytes": [int(x) for x in doc_bytes.tolist()],
        "first_tok_bytes": [int(x) for x in first_tok_bytes.tolist()],
        "doc_lookups": [int(x) for x in doc_lookups.tolist()],
        "doc_tokens": [int(x) for x in doc_tokens.tolist()],
        "utf8_bytes": tot_bytes,
        "total_tokens": int(doc_tokens.sum()),
        "bytes_per_char": float(tot_bytes / max(tot_chars, 1)),
        "tokens_per_byte": float(doc_tokens.sum() / max(tot_bytes, 1)),
        "realized_lookup_rate": float(controller.realized_lookup_rate()),
        "physical_lookup_rate": float(controller.physical_lookup_rate()),
        "physical_lookup_hits": int(controller.physical_lookup_hits),
        "lookup_total": int(controller.lookup_total),
        "gathered_rows": gathered_rows,
        "gathered_bytes_est": int(math.ceil(gathered_rows * ple_dim * int(controller.spec.bits) / 8.0)),
    }
    if tok_nlls is not None:
        res["token_nlls"] = tok_nlls
    return res


def _compute_doc_byte_char_counts(
    tokenizer,
    text: str,
    seq: list[int],
    truncated: bool,
) -> tuple[int, int, int]:
    """
    Compute `(first_tok_bytes, scored_utf8_bytes, scored_chars)` using byte-level BPE lengths (zero `U+FFFD` inflation).
    """
    k_first = bpe_token_byte_length(tokenizer, seq[0]) if seq else 0
    if not truncated:
        raw_utf8 = text.encode("utf-8")
        scored_b = max(len(raw_utf8) - k_first, 1)
        scored_c = max(len(raw_utf8[k_first:].decode("utf-8", errors="ignore")), 1)
        return k_first, scored_b, scored_c
    scored_b = max(sum(bpe_token_byte_length(tokenizer, tid) for tid in seq[1:]), 1)
    scored_c = max(len(tokenizer.decode(seq[1:], skip_special_tokens=True)), 1)
    return k_first, scored_b, scored_c


def score_qwen4_bpb_stream(
    model,
    tokenizer,
    controller: Qwen4ExtendedEngramController,
    texts: list[str],
    batch_size: int = 16,
    max_length: int = 256,
    target_counts: list[int] | None = None,
    return_token_nlls: bool = False,
    strict_no_trunc: bool = False,
) -> dict:
    """
    Evaluate UTF-8 BPB, per-doc nats/bytes, realized lookup rate, gathered row counts, and optional per-token NLLs.
    """
    dev, pad = input_device(model), _pad_id(tokenizer)
    controller.record_gate = False
    controller.reset_stats()

    raw_encoded = [tokenizer.encode(t, add_special_tokens=False) for t in texts]
    if strict_no_trunc:
        max_seen = max((len(s) for s in raw_encoded), default=0)
        assert max_seen <= max_length, f"BPB stream sequence len {max_seen} exceeds max_length={max_length}"
    encoded = raw_encoded if strict_no_trunc else [s[:max_length] for s in raw_encoded]
    was_truncated = [False] * len(texts) if strict_no_trunc else [len(r) > max_length for r in raw_encoded]

    batches = _adaptive_batches([len(s) for s in encoded], max_batch=batch_size, token_budget=batch_size * max_length)
    n = len(texts)
    doc_nats = np.zeros(n, dtype=np.float64)
    doc_bytes, doc_chars = np.zeros(n, dtype=np.int64), np.zeros(n, dtype=np.int64)
    doc_tokens, doc_lookups, first_tok_bytes = np.zeros(n, dtype=np.int64), np.zeros(n, dtype=np.int64), np.zeros(n, dtype=np.int64)
    tok_nlls: list[np.ndarray] | None = [np.zeros(0, dtype=np.float32) for _ in texts] if return_token_nlls else None

    for idxs in batches:
        seqs = [encoded[i] for i in idxs]
        ids, attn, _ = _pack_id_batch(seqs, pad, dev)
        controller.forced_lookup_mask = (
            build_uniform_matched_mask(attn.bool(), [int(target_counts[i]) for i in idxs]) if target_counts is not None else None
        )
        with torch.no_grad():
            last_h, logits = _forward_hidden_or_logits(model, ids, attn)
            lm_np, vm_np = controller.last_lookup_mask.cpu().numpy(), attn.cpu().numpy().astype(bool)
            ref_dev = last_h.device if last_h is not None else logits.device
            for bi, orig_i in enumerate(idxs):
                doc_lookups[orig_i], doc_tokens[orig_i] = int(lm_np[bi, vm_np[bi]].sum()), int(vm_np[bi].sum())
                first_tok_bytes[orig_i], doc_bytes[orig_i], doc_chars[orig_i] = _compute_doc_byte_char_counts(
                    tokenizer, texts[orig_i], seqs[bi], was_truncated[orig_i],
                )
                if return_token_nlls and tok_nlls is not None:
                    tok_nlls[orig_i] = _row_token_nlls(model, None if last_h is None else last_h[bi], None if logits is None else logits[bi], ids[bi], attn[bi])
                    doc_nats[orig_i] = float(tok_nlls[orig_i].sum())
                elif attn[bi, 1:].bool().any():
                    vm_row = attn[bi, 1:].to(ref_dev).bool()
                    doc_nats[orig_i] = _row_ce_sum(model, last_h, logits, bi, vm_row, ids[bi, 1:].to(ref_dev)[vm_row])
    controller.forced_lookup_mask = None
    return _summarize_bpb_metrics(
        doc_nats, doc_bytes, doc_chars, doc_tokens, doc_lookups, first_tok_bytes, controller, tok_nlls,
    )


def _resolve_prompt_token_boundary(tokenizer, p_clean: str, p_ids: list[int], full_ids: list[int]) -> int:
    """
    Return the exact token index starting the continuation span even if punctuation merges at the prompt boundary.
    """
    if full_ids[: len(p_ids)] == p_ids:
        return len(p_ids)
    target_bytes = len(p_clean.encode("utf-8"))
    cum_bytes = 0
    for idx, tid in enumerate(full_ids):
        cum_bytes += bpe_token_byte_length(tokenizer, tid)
        if cum_bytes > target_bytes:
            return idx
    return len(full_ids)


def _encode_strict_continuations(tokenizer, prompts: list[str], continuations: list[str], max_length: int) -> tuple[list[list[int]], list[int], list[int]]:
    """
    Tokenize `(prompt, continuation)` pairs verifying BPE prefix alignment, zero truncation, and non-empty continuations.
    """
    full_ids_list, prompt_lens, cont_bytes = [], [], []
    for p, c in zip(prompts, continuations):
        if p.endswith(" ") and not c.startswith((" ", "\n")):
            p_clean = p.rstrip(" ")
            sep = " " if p_clean else ""
        else:
            p_clean = p
            sep = " " if (p_clean and not p_clean.endswith((" ", "\n")) and not c.startswith((" ", "\n"))) else ""

        p_ids = tokenizer.encode(p_clean, add_special_tokens=False) if p_clean else []
        full_ids = tokenizer.encode(f"{p_clean}{sep}{c}", add_special_tokens=False)
        prompt_len = _resolve_prompt_token_boundary(tokenizer, p_clean, p_ids, full_ids)
        assert len(full_ids) <= max_length, f"Continuation sequence length {len(full_ids)} exceeds max_length={max_length}"
        assert len(full_ids) > prompt_len, f"Continuation collapsed to 0 tokens (full={len(full_ids)}, prompt={prompt_len})"
        full_ids_list.append(full_ids)
        prompt_lens.append(prompt_len)
        scored_bytes = sum(bpe_token_byte_length(tokenizer, tid) for tid in full_ids[prompt_len:])
        cont_bytes.append(max(scored_bytes, len(f"{sep}{c}".encode("utf-8")), 1))
    return full_ids_list, prompt_lens, cont_bytes


def score_qwen4_continuations_strict(
    model,
    tokenizer,
    controller: Qwen4ExtendedEngramController,
    prompts: list[str],
    continuations: list[str],
    batch_size: int = 16,
    max_length: int = 384,
    normalize_by_bytes: bool = True,
    target_counts: list[int] | None = None,
) -> tuple[list[float], list[int]]:
    """
    Score exact continuation NLL (or byte-normalized BPB) asserting ZERO truncation on every prompt+continuation.
    """
    assert len(prompts) == len(continuations)
    dev, pad = input_device(model), _pad_id(tokenizer)
    full_ids_list, prompt_lens, cont_bytes = _encode_strict_continuations(tokenizer, prompts, continuations, max_length)
    batches = _adaptive_batches([len(s) for s in full_ids_list], max_batch=batch_size, token_budget=min(batch_size * max_length, 4096))
    scores, seq_lookups = [0.0] * len(prompts), [0] * len(prompts)

    for idxs in batches:
        seqs = [full_ids_list[i] for i in idxs]
        ids, attn, _ = _pack_id_batch(seqs, pad, dev)
        mlen = ids.shape[1]
        controller.forced_lookup_mask = (
            build_uniform_matched_mask(attn.bool(), [int(target_counts[i]) for i in idxs])
            if target_counts is not None
            else None
        )
        with torch.no_grad():
            last_h, logits = _forward_hidden_or_logits(model, ids, attn)
            lm_np, vm_np = controller.last_lookup_mask.cpu().numpy(), attn.cpu().numpy().astype(bool)
            ref_dev = last_h.device if last_h is not None else logits.device
            sel_masks, row_targets = [], []
            for bi, orig_i in enumerate(idxs):
                seq_lookups[orig_i] = int(lm_np[bi, vm_np[bi]].sum())
                cm = torch.zeros(mlen - 1, dtype=torch.bool, device=ref_dev)
                cm[max(prompt_lens[orig_i] - 1, 0) : len(seqs[bi]) - 1] = True
                assert cm.any(), f"Empty scored continuation mask at idx={orig_i}"
                sel_masks.append(cm)
                row_targets.append(ids[bi, 1:].to(ref_dev)[cm])
            ce_sums = _batch_ce_sums(model, last_h, logits, sel_masks, row_targets)
            for orig_i, ce_nats in zip(idxs, ce_sums):
                scores[orig_i] = (ce_nats / (cont_bytes[orig_i] * math.log(2.0))) if normalize_by_bytes else ce_nats
    controller.forced_lookup_mask = None
    return scores, seq_lookups


def eval_qwen4_mc_acc_norm(
    model,
    tokenizer,
    controller: Qwen4ExtendedEngramController,
    rows: list[dict],
    ctx_key: str,
    batch_size: int = 16,
    max_length: int = 384,
    pert_key: str | None = None,
    target_counts: list[int] | None = None,
) -> dict:
    """
    Evaluate variable-choice MC `acc_norm` (byte-normalized continuation BPB) asserting zero truncation.
    """
    controller.record_gate = False
    controller.reset_stats()
    prompts, conts, counts, labels = [], [], [], []
    for r in rows:
        ctx = r["perturbations"][pert_key] if pert_key else r[ctx_key]
        prompts.extend([ctx] * len(r["endings"]))
        conts.extend(r["endings"])
        counts.append(len(r["endings"]))
        labels.append(int(r["label"]))

    scores, seq_lookups = score_qwen4_continuations_strict(
        model, tokenizer, controller, prompts, conts, batch_size=batch_size,
        max_length=max_length, normalize_by_bytes=True, target_counts=target_counts,
    )
    hits, pos = [], 0
    for cnt, gold in zip(counts, labels):
        hits.append(int(int(np.argmin(scores[pos : pos + cnt])) == gold))
        pos += cnt
    return {
        "accuracy": float(np.mean(hits)),
        "n_items": len(hits),
        "per_item_correct": hits,
        "seq_lookups": seq_lookups,
        "realized_lookup_rate": float(controller.realized_lookup_rate()),
        "physical_lookup_hits": int(controller.physical_lookup_hits),
        "lookup_total": int(controller.lookup_total),
        "gathered_rows": int(controller.lookup_hits),
    }


def eval_qwen4_xwinograd_zh(
    model,
    tokenizer,
    controller: Qwen4ExtendedEngramController,
    rows: list[dict],
    batch_size: int = 16,
    max_length: int = 256,
    target_counts: list[int] | None = None,
) -> dict:
    """
    Score audited XWinograd-ZH via `lm-eval` space-delimited suffix NLL, asserting identical suffix token IDs.
    """
    controller.record_gate = False
    controller.reset_stats()
    prompts, conts, n_mismatch = [], [], 0
    for r in rows:
        p1, p2, suf = r["prefix"] + r["options"][0], r["prefix"] + r["options"][1], r["suffix"]
        sep1 = " " if (p1 and not p1.endswith((" ", "\n")) and not suf.startswith((" ", "\n"))) else ""
        sep2 = " " if (p2 and not p2.endswith((" ", "\n")) and not suf.startswith((" ", "\n"))) else ""
        s1 = tokenizer.encode(f"{p1}{sep1}{suf}", add_special_tokens=False)[len(tokenizer.encode(p1, add_special_tokens=False)) :]
        s2 = tokenizer.encode(f"{p2}{sep2}{suf}", add_special_tokens=False)[len(tokenizer.encode(p2, add_special_tokens=False)) :]
        if r["is_clean_483"] and s1 != s2:
            n_mismatch += 1
        prompts.extend([p1, p2])
        conts.extend([suf, suf])

    assert n_mismatch == 0, f"XWinograd-ZH suffix token IDs differed on {n_mismatch} clean items"
    nlls, seq_lookups = score_qwen4_continuations_strict(
        model, tokenizer, controller, prompts, conts, batch_size=batch_size,
        max_length=max_length, normalize_by_bytes=False, target_counts=target_counts,
    )
    hits_all = [int(int(np.argmin(nlls[2 * i : 2 * i + 2])) == r["label"]) for i, r in enumerate(rows)]
    clean_mask = [bool(r["is_clean_483"]) for r in rows]
    hits_clean = [h for h, ok in zip(hits_all, clean_mask) if ok]
    return {
        "accuracy_clean_483": float(np.mean(hits_clean)),
        "accuracy_official_504": float(np.mean(hits_all)),
        "n_clean": len(hits_clean),
        "n_official": len(hits_all),
        "per_item_correct_all": hits_all,
        "clean_mask": clean_mask,
        "seq_lookups": seq_lookups,
        "realized_lookup_rate": float(controller.realized_lookup_rate()),
        "physical_lookup_hits": int(controller.physical_lookup_hits),
        "lookup_total": int(controller.lookup_total),
        "gathered_rows": int(controller.lookup_hits),
    }


def eval_qwen4_blimp(
    model,
    tokenizer,
    controller: Qwen4ExtendedEngramController,
    rows: list[dict],
    batch_size: int = 32,
    max_length: int = 128,
    target_counts: list[int] | None = None,
) -> dict:
    """
    Evaluate BLiMP zero-shot minimal pairs with a common conditioning prefix (`\\n`) and equal-length sensitivity.
    """
    controller.record_gate = False
    controller.reset_stats()
    prompts = [BLIMP_QWEN4_PREFIX for _ in rows for _ in range(2)]
    conts = [s for r in rows for s in (r["sentence_good"], r["sentence_bad"])]
    eq_tok_and_byte = [
        bool(
            r["equal_byte_len"]
            and len(tokenizer.encode(BLIMP_QWEN4_PREFIX + r["sentence_good"], add_special_tokens=False))
            == len(tokenizer.encode(BLIMP_QWEN4_PREFIX + r["sentence_bad"], add_special_tokens=False))
        )
        for r in rows
    ]

    nlls, seq_lookups = score_qwen4_continuations_strict(
        model, tokenizer, controller, prompts, conts, batch_size=batch_size,
        max_length=max_length, normalize_by_bytes=False, target_counts=target_counts,
    )
    hits = [int(nlls[2 * i] < nlls[2 * i + 1]) for i in range(len(rows))]
    eq_hits = [h for h, ok in zip(hits, eq_tok_and_byte) if ok]
    by_p: dict[str, list[int]] = {}
    for r, h in zip(rows, hits):
        by_p.setdefault(r["paradigm"], []).append(h)

    return {
        "accuracy_all": float(np.mean(hits)),
        "accuracy_paradigm_macro": float(np.mean([np.mean(v) for v in by_p.values()])),
        "accuracy_equal_tok_and_byte": float(np.mean(eq_hits)) if eq_hits else None,
        "n_items": len(hits),
        "n_equal_tok_and_byte": len(eq_hits),
        "blimp_common_prefix": BLIMP_QWEN4_PREFIX,
        "per_item_correct": hits,
        "equal_tok_and_byte_mask": eq_tok_and_byte,
        "seq_lookups": seq_lookups,
        "realized_lookup_rate": float(controller.realized_lookup_rate()),
        "physical_lookup_hits": int(controller.physical_lookup_hits),
        "lookup_total": int(controller.lookup_total),
        "gathered_rows": int(controller.lookup_hits),
    }


def _choice_letter_token_ids(tokenizer) -> torch.Tensor:
    """
    Verify and return single-token IDs for space-prefixed ` A`–` D` answer letters.
    """
    choice_ids = []
    for letter in (" A", " B", " C", " D"):
        toks = tokenizer.encode(letter, add_special_tokens=False)
        assert len(toks) == 1, f"expected single token for {letter!r}, got {toks}"
        choice_ids.append(int(toks[0]))
    return torch.tensor(choice_ids, dtype=torch.long)


def _summarize_single_token_mc(rows: list[dict], hits: list[int], preds: list[int], seq_lookups: list[int], max_seen: int, tot_toks: int, elapsed: float, controller: Qwen4ExtendedEngramController) -> dict:
    """
    Assemble micro/macro accuracy, throughput, and per-item predictions for single-token MC.
    """
    out = {
        "accuracy_micro": float(np.mean(hits)),
        "n_items": len(hits),
        "max_prompt_tokens": int(max_seen),
        "total_prompt_tokens": int(tot_toks),
        "tokens_per_sec": float(tot_toks / elapsed),
        "elapsed_seconds": float(elapsed),
        "per_item_correct": hits,
        "per_item_pred": preds,
        "seq_lookups": seq_lookups,
        "realized_lookup_rate": float(controller.realized_lookup_rate()),
        "physical_lookup_hits": int(controller.physical_lookup_hits),
        "lookup_total": int(controller.lookup_total),
        "gathered_rows": int(controller.lookup_hits),
    }
    if rows and "subject" in rows[0]:
        by_subj: dict[str, list[int]] = {}
        for r, h in zip(rows, hits):
            by_subj.setdefault(r["subject"], []).append(h)
        out["accuracy_subject_macro"] = float(np.mean([np.mean(v) for v in by_subj.values()]))
    return out


def eval_qwen4_single_token_mc(
    model,
    tokenizer,
    controller: Qwen4ExtendedEngramController,
    rows: list[dict],
    max_length: int,
    batch_size: int = 8,
    token_budget: int = 8192,
    target_counts: list[int] | None = None,
) -> dict:
    """
    Score single-token ` A`–` D` logit multiple choice (MMLU-Redux 2.0 / RACE-High) asserting ZERO truncation.
    """
    controller.record_gate = False
    controller.reset_stats()
    dev, pad = input_device(model), _pad_id(tokenizer)
    choice_tensor = _choice_letter_token_ids(tokenizer)

    encoded = [tokenizer.encode(r["prompt"], add_special_tokens=False) for r in rows]
    max_seen = max(len(s) for s in encoded)
    assert max_seen <= max_length, f"Prompt length {max_seen} exceeds max_length={max_length}"

    t0 = time.time()
    batches = _adaptive_batches([len(s) for s in encoded], max_batch=batch_size, token_budget=token_budget)
    hits, preds, seq_lookups = [0] * len(rows), [0] * len(rows), [0] * len(rows)

    for idxs in batches:
        ids, attn, last_pos = _pack_id_batch([encoded[i] for i in idxs], pad, dev)
        controller.forced_lookup_mask = (
            build_uniform_matched_mask(attn.bool(), [int(target_counts[i]) for i in idxs])
            if target_counts is not None
            else None
        )
        with torch.no_grad():
            last_h, logits = _forward_hidden_or_logits(model, ids, attn)
            lm_np, vm_np = controller.last_lookup_mask.cpu().numpy(), attn.cpu().numpy().astype(bool)
            end_logits = _last_token_logits(model, last_h, logits, last_pos)
            c_logits = end_logits[:, choice_tensor.to(end_logits.device)].cpu().numpy()
            for bi, orig_i in enumerate(idxs):
                seq_lookups[orig_i] = int(lm_np[bi, vm_np[bi]].sum())
                preds[orig_i] = int(np.argmax(c_logits[bi]))
                hits[orig_i] = int(preds[orig_i] == int(rows[orig_i]["label"]))
    controller.forced_lookup_mask = None
    return _summarize_single_token_mc(rows, hits, preds, seq_lookups, max_seen, sum(len(s) for s in encoded), max(time.time() - t0, 1e-6), controller)


def _greedy_decode_batch(
    model,
    tokenizer,
    controller: Qwen4ExtendedEngramController,
    seqs: list[list[int]],
    max_new_tokens: int,
    pad: int,
    eos_id: int,
    dev: torch.device,
    batch_targets: list[int] | None = None,
) -> tuple[list[str], list[int]]:
    """
    Decode one batch greedily (`use_cache=False` for exact BRM routing) stopping after the first non-empty line.
    """
    work = [list(s) for s in seqs]
    gen_toks: list[list[int]] = [[] for _ in seqs]
    finished = [False] * len(seqs)
    prompt_lookups = [0] * len(seqs)

    for step in range(max_new_tokens):
        active = [bi for bi, done in enumerate(finished) if not done]
        if not active:
            break
        ids, attn, last_pos = _pack_id_batch([work[bi] for bi in active], pad, dev)
        controller.forced_lookup_mask = (
            build_uniform_matched_mask(
                attn.bool(),
                [max(1, int(round(batch_targets[bi] * len(work[bi]) / max(len(seqs[bi]), 1)))) for bi in active],
            )
            if batch_targets is not None
            else None
        )
        with torch.no_grad():
            last_h, logits = _forward_hidden_or_logits(model, ids, attn)
            if step == 0:
                lm_np, vm_np = controller.last_lookup_mask.cpu().numpy(), attn.cpu().numpy().astype(bool)
                for ai, bi in enumerate(active):
                    prompt_lookups[bi] = int(lm_np[ai, vm_np[ai]].sum())
            next_ids = _last_token_logits(model, last_h, logits, last_pos).argmax(dim=-1).cpu().tolist()
        for ai, bi in enumerate(active):
            nxt = int(next_ids[ai])
            work[bi].append(nxt)
            gen_toks[bi].append(nxt)
            if nxt == eos_id:
                finished[bi] = True
            else:
                dec = tokenizer.decode(gen_toks[bi], skip_special_tokens=True)
                if "\n" in dec.lstrip():
                    finished[bi] = True
    controller.forced_lookup_mask = None
    return [tokenizer.decode(gt, skip_special_tokens=True).strip() for gt in gen_toks], prompt_lookups


def _build_decode_schedule(
    prompt_lens: list[int],
    batch_targets: list[int] | None,
    max_new_tokens: int,
    target_rate: float,
    dev: torch.device,
    batch_decode_targets: list[int] | None = None,
    batch_decode_steps: list[int] | None = None,
) -> torch.Tensor | None:
    """
    Build a deterministic per-step decode schedule for `uniform_matched` KV decode.

    When per-item `(batch_decode_targets, batch_decode_steps)` from `brm_n4_int4` are supplied,
    spaces `decode_targets[i]` evenly over `decode_steps[i]` steps (exact parity when generation lengths match).
    """
    if batch_decode_targets is not None:
        bsz = len(prompt_lens)
        sched = torch.zeros((bsz, max_new_tokens), dtype=torch.bool, device=dev)
        for bi, raw_k in enumerate(batch_decode_targets):
            span = min(int(batch_decode_steps[bi]) if batch_decode_steps is not None else max_new_tokens, max_new_tokens)
            k = max(0, min(int(raw_k), span))
            if k == 0 or span <= 0:
                continue
            if k == 1:
                sched[bi, 0] = True
                continue
            pos = torch.linspace(0, span - 1, steps=k, device=dev).floor().long().unique()
            sched[bi, pos] = True
        return sched

    if batch_targets is None:
        return None
    stride = max(1, int(round(1.0 / max(target_rate, 1e-4))))
    bsz = len(prompt_lens)
    sched = torch.zeros((bsz, max_new_tokens), dtype=torch.bool, device=dev)
    for bi, plen in enumerate(prompt_lens):
        steps = torch.arange(max_new_tokens, device=dev) + int(plen)
        sched[bi] = (steps % stride) == 0
    return sched


def _update_kv_finished(
    tok_list: list[int],
    gen_toks: list[list[int]],
    finished: list[bool],
    eos_id: int,
    stop_on_newline: bool,
    tokenizer,
) -> None:
    """
    Append newly sampled tokens to unfinished batch rows and mark EOS or first-line termination.
    """
    for bi, nxt in enumerate(tok_list):
        if finished[bi]:
            continue
        gen_toks[bi].append(int(nxt))
        if int(nxt) == eos_id:
            finished[bi] = True
        elif stop_on_newline:
            dec = tokenizer.decode(gen_toks[bi], skip_special_tokens=True)
            if "\n" in dec.lstrip():
                finished[bi] = True


def _greedy_generate_kv(
    model,
    tokenizer,
    controller: Qwen4ExtendedEngramController,
    seqs: list[list[int]],
    max_new_tokens: int,
    pad: int,
    eos_id: int,
    dev: torch.device,
    stop_on_newline: bool = True,
    batch_targets: list[int] | None = None,
    batch_decode_targets: list[int] | None = None,
    batch_decode_steps: list[int] | None = None,
) -> tuple[list[str], list[int], dict[str, float | int | list[int]]]:
    """
    Greedy autoregressive generation using KV-cached prefill + stepwise `RoutingModule.step()` and `step_dechunk_layer()`.
    """
    bsz = len(seqs)
    ids, attn, pos_ids, prompt_lens = _pack_id_batch_left(seqs, pad, dev)
    last_pos = torch.full((bsz,), ids.shape[1] - 1, dtype=torch.long, device=dev)
    ple_dtype = next(controller.ple.value_proj.parameters()).dtype
    decode_sched = _build_decode_schedule(
        [len(s) for s in seqs],
        batch_targets,
        max_new_tokens,
        controller.spec.target_rate,
        dev,
        batch_decode_targets=batch_decode_targets,
        batch_decode_steps=batch_decode_steps,
    )

    gen_toks: list[list[int]] = [[] for _ in seqs]
    finished = [False] * bsz
    prompt_lookups = [0] * bsz
    controller.begin_kv_session(batch_size=bsz, device=dev, dtype=ple_dtype, forced_decode_schedule=decode_sched)
    try:
        controller.forced_lookup_mask = build_uniform_matched_mask(attn.bool(), batch_targets) if batch_targets is not None else None
        with torch.no_grad():
            last_h, logits, cache = _forward_hidden_or_logits_kv(model, ids, attn, pos_ids, cache=None)
            lm_np, vm_np = controller.last_lookup_mask.cpu().numpy(), attn.cpu().numpy().astype(bool)
            for bi in range(bsz):
                prompt_lookups[bi] = int(lm_np[bi, vm_np[bi]].sum())
            next_tok = _last_token_logits(model, last_h, logits, last_pos).argmax(dim=-1)

        controller.forced_lookup_mask = None
        for step in range(max_new_tokens):
            _update_kv_finished(next_tok.cpu().tolist(), gen_toks, finished, eos_id, stop_on_newline, tokenizer)
            if all(finished) or step + 1 >= max_new_tokens:
                break
            controller.set_kv_active_mask(torch.tensor([not f for f in finished], dtype=torch.bool, device=dev))
            attn = torch.cat((attn, torch.ones((bsz, 1), dtype=torch.long, device=dev)), dim=1)
            step_pos = (prompt_lens + step).unsqueeze(1)
            with torch.no_grad():
                last_h, logits, cache = _forward_hidden_or_logits_kv(model, next_tok.unsqueeze(1).to(dev), attn, step_pos, cache=cache)
                next_tok = _last_token_logits(model, last_h, logits, torch.zeros(bsz, dtype=torch.long, device=dev)).argmax(dim=-1)
    finally:
        controller.forced_lookup_mask = None
        kv_stats = controller.end_kv_session()

    return [tokenizer.decode(gt, skip_special_tokens=True).strip() for gt in gen_toks], prompt_lookups, kv_stats


def _summarize_popqa_metrics(
    generations: list[str],
    rows: list[dict],
    seq_lookups: list[int],
    decode_lookups: list[int],
    decode_steps: list[int],
    target_decode_lookups: list[int] | None,
    elapsed: float,
    controller: Qwen4ExtendedEngramController,
) -> dict:
    """
    Compute strict alias EM, GateRQ first-line match, and popularity-quartile breakdown for PopQA.
    """
    strict_em = [popqa_strict_alias_em(g, r["possible_answers"]) for g, r in zip(generations, rows)]
    first_line = [popqa_first_line_match(g, r["possible_answers"]) for g, r in zip(generations, rows)]
    by_q = {
        f"Q{q_idx + 1}": {
            "n_items": len(q_sel),
            "strict_alias_em": float(np.mean([strict_em[i] for i in q_sel])) if q_sel else None,
            "gaterq_first_line": float(np.mean([first_line[i] for i in q_sel])) if q_sel else None,
        }
        for q_idx in range(4)
        for q_sel in ([i for i, r in enumerate(rows) if int(r["pop_quartile"]) == q_idx],)
    }
    unamb = [i for i, r in enumerate(rows) if r["is_unambiguous_question"]]
    out = {
        "strict_alias_em": float(np.mean(strict_em)),
        "gaterq_first_line": float(np.mean(first_line)),
        "strict_alias_em_unambiguous": float(np.mean([strict_em[i] for i in unamb])) if unamb else None,
        "gaterq_first_line_unambiguous": float(np.mean([first_line[i] for i in unamb])) if unamb else None,
        "by_popularity_quartile": by_q,
        "n_items": len(rows),
        "elapsed_seconds": float(elapsed),
        "per_item_strict_em": strict_em,
        "per_item_first_line": first_line,
        "seq_lookups": seq_lookups,
        "decode_lookups": decode_lookups,
        "decode_steps": decode_steps,
        "generations": generations,
        "realized_lookup_rate": float(controller.realized_lookup_rate()),
        "physical_lookup_hits": int(controller.physical_lookup_hits),
        "lookup_total": int(controller.lookup_total),
        "gathered_rows": int(controller.lookup_hits),
    }
    if target_decode_lookups is not None:
        out["target_decode_lookups"] = [int(v) for v in target_decode_lookups]
    return out


def eval_qwen4_popqa_15shot(
    model,
    tokenizer,
    controller: Qwen4ExtendedEngramController,
    demos: list[dict],
    rows: list[dict],
    batch_size: int = 8,
    max_new_tokens: int = 12,
    max_prompt_length: int = 1024,
    target_counts: list[int] | None = None,
    use_kv_cache: bool = True,
    target_decode_counts: list[int] | None = None,
    target_decode_steps: list[int] | None = None,
) -> dict:
    """
    Run 15-shot greedy PopQA generation (KV-cached stepwise BRM by default), scoring both strict EM and GateRQ match.
    """
    controller.record_gate = False
    controller.reset_stats()
    dev, pad = input_device(model), _pad_id(tokenizer)
    eos_id = int(tokenizer.eos_token_id) if tokenizer.eos_token_id is not None else pad

    demo_block = "\n\n".join(f"Q: {d['question']}\nA: {d['possible_answers'][0]}" for d in demos)
    encoded = [tokenizer.encode(f"{demo_block}\n\nQ: {r['question']}\nA:", add_special_tokens=False) for r in rows]
    max_p = max(len(s) for s in encoded)
    assert max_p + max_new_tokens <= max_prompt_length, f"PopQA prompt {max_p}+{max_new_tokens} > {max_prompt_length}"

    t0 = time.time()
    generations = [""] * len(rows)
    seq_lookups, decode_lookups, decode_steps = [0] * len(rows), [0] * len(rows), [0] * len(rows)
    for idxs in _adaptive_batches([len(s) for s in encoded], max_batch=batch_size, token_budget=batch_size * max_prompt_length):
        bt = [int(target_counts[i]) for i in idxs] if target_counts is not None else None
        bdt = [int(target_decode_counts[i]) for i in idxs] if target_decode_counts is not None else None
        bds = [int(target_decode_steps[i]) for i in idxs] if target_decode_steps is not None else None
        if use_kv_cache:
            decoded, plook, kv_stats = _greedy_generate_kv(
                model, tokenizer, controller, [encoded[i] for i in idxs],
                max_new_tokens, pad, eos_id, dev, stop_on_newline=True,
                batch_targets=bt, batch_decode_targets=bdt, batch_decode_steps=bds,
            )
            dlook = kv_stats["per_item_decode_hits"]
            dstep = kv_stats["per_item_decode_steps"]
        else:
            decoded, plook = _greedy_decode_batch(
                model, tokenizer, controller, [encoded[i] for i in idxs],
                max_new_tokens, pad, eos_id, dev, batch_targets=bt,
            )
            dlook, dstep = [0] * len(idxs), [0] * len(idxs)
        for orig_i, txt, cnt, dcnt, dst in zip(idxs, decoded, plook, dlook, dstep):
            generations[orig_i] = txt
            seq_lookups[orig_i] = int(cnt)
            decode_lookups[orig_i] = int(dcnt)
            decode_steps[orig_i] = int(dst)

    return _summarize_popqa_metrics(
        generations, rows, seq_lookups, decode_lookups, decode_steps, target_decode_counts, time.time() - t0, controller,
    )


def _build_span_batch_masks(
    offsets: np.ndarray,
    vm_np: np.ndarray,
    spans_batch: list[list[tuple[int, int]] | None],
) -> tuple[np.ndarray, np.ndarray]:
    """
    Build exact `mean` and `final` span masks for one tokenized Qwen4 batch without dropping position 0.
    """
    mean_m = np.zeros_like(vm_np, dtype=bool)
    final_m = np.zeros_like(vm_np, dtype=bool)
    for bi, sp in enumerate(spans_batch):
        if sp is None:
            m = content_mask_qwen4(vm_np[bi])
        else:
            off = [(int(a), int(b)) for a, b in offsets[bi]]
            m = char_spans_to_bpe_mask(off, sp, vm_np[bi])
        mean_m[bi] = m
        final_m[bi] = final_true_index_mask(m)
    return mean_m, final_m


def _extract_qwen4_span_states(
    model,
    tokenizer,
    controller: Qwen4ExtendedEngramController,
    collector: Qwen4FormMeaningCollector,
    texts: list[str],
    spans_list: list[list[tuple[int, int]] | None],
    batch_size: int = 32,
    max_length: int = 256,
) -> dict[str, dict[str, np.ndarray]]:
    """
    Extract both `final` and `mean` span-pooled states across `collector.tap_layers` asserting ZERO truncation.
    """
    dev, dim = input_device(model), int(model.config.text_config.hidden_size)
    pools = {p: {f"L{i}": np.empty((len(texts), dim), dtype=np.float32) for i in collector.decoder_layers} for p in ("final", "mean")}

    collector.enabled = True
    collector.early_stop = True
    controller.record_gate = False
    controller.reset_stats()

    for idxs in make_sorted_batches(texts, batch_size):
        enc = tokenizer(
            [texts[i] for i in idxs],
            return_tensors="pt", padding=True, truncation=False,
            return_offsets_mapping=True, add_special_tokens=False,
        )
        assert enc["input_ids"].shape[1] <= max_length, f"Span sequence len {enc['input_ids'].shape[1]} > {max_length}"
        ids, attn = enc["input_ids"].to(dev), enc["attention_mask"].to(dev)
        mean_m, final_m = _build_span_batch_masks(
            enc["offset_mapping"].numpy(), attn.cpu().numpy().astype(bool), [spans_list[i] for i in idxs],
        )
        collector.mean_mask = torch.from_numpy(mean_m)
        collector.final_mask = torch.from_numpy(final_m)
        collector.captured_final.clear()
        collector.captured_mean.clear()
        with torch.no_grad():
            try:
                model.model.language_model(input_ids=ids, attention_mask=attn, use_cache=False)
            except _EarlyStopForward:
                pass
        for lay in collector.decoder_layers:
            key = f"L{lay}"
            for bi, orig_i in enumerate(idxs):
                pools["final"][key][orig_i] = collector.captured_final[key][bi]
                pools["mean"][key][orig_i] = collector.captured_mean[key][bi]

    collector.enabled = False
    collector.early_stop = False
    return pools


def _fit_train_val_pair_probe(tr_h: np.ndarray, va_h: np.ndarray, y_tr: np.ndarray, y_va: np.ndarray) -> np.ndarray:
    """
    Fit L2-regularized logistic probe on `(|e1-e2|, e1*e2)` standardized strictly on `train` and return `val` hits.
    """
    x_tr = np.concatenate([np.abs(tr_h[0::2] - tr_h[1::2]), tr_h[0::2] * tr_h[1::2]], axis=-1)
    x_va = np.concatenate([np.abs(va_h[0::2] - va_h[1::2]), va_h[0::2] * va_h[1::2]], axis=-1)
    mu = x_tr.mean(axis=0, keepdims=True)
    sd = x_tr.std(axis=0, keepdims=True) + 1e-6
    clf = LogisticRegression(max_iter=2000, C=1.0).fit((x_tr - mu) / sd, y_tr)
    return (clf.predict((x_va - mu) / sd) == y_va).astype(np.int64)


def eval_qwen4_few_nerd(
    model,
    tokenizer,
    controller: Qwen4ExtendedEngramController,
    collector: Qwen4FormMeaningCollector,
    rows: list[dict],
    batch_size: int = 32,
) -> dict:
    """
    Evaluate Few-NERD entity geometry (Engram Sec. 6.1.2 final-token + span-mean) prohibiting same-sentence neighbors.
    """
    texts = [r["text"] for r in rows]
    spans = [[(int(r["char_start"]), int(r["char_end"]))] for r in rows]
    labels = np.asarray([int(r["coarse_id"]) for r in rows], dtype=np.int64)
    sent_ids = np.asarray([r["sentence_id"] for r in rows])

    pools = _extract_qwen4_span_states(model, tokenizer, controller, collector, texts, spans, batch_size=batch_size, max_length=512)
    out: dict = {"realized_lookup_rate": float(controller.realized_lookup_rate()), "pools": {}}
    same_sent = sent_ids[:, None] == sent_ids[None, :]

    for pool_name in ("final", "mean"):
        out["pools"][pool_name] = {}
        for lay in collector.decoder_layers:
            key = f"L{lay}"
            emb = _l2_normalize(pools[pool_name][key])
            sim = emb @ emb.T
            sim[same_sent] = -np.inf
            knn1 = (labels[np.argmax(sim, axis=1)] == labels).astype(np.int64)
            knn5 = (labels[np.argpartition(-sim, kth=5, axis=1)[:, :5]] == labels[:, None]).mean(axis=1)

            probe_hits = np.zeros(len(rows), dtype=np.int64)
            for tr, va in GroupKFold(n_splits=5).split(emb, labels, groups=sent_ids):
                mu, sd = emb[tr].mean(axis=0, keepdims=True), emb[tr].std(axis=0, keepdims=True) + 1e-6
                clf = LogisticRegression(max_iter=2000, C=1.0).fit((emb[tr] - mu) / sd, labels[tr])
                probe_hits[va] = (clf.predict((emb[va] - mu) / sd) == labels[va]).astype(np.int64)

            out["pools"][pool_name][key] = {
                "knn1_purity": float(knn1.mean()),
                "knn5_purity": float(knn5.mean()),
                "probe_acc": float(probe_hits.mean()),
                "silhouette_cosine": float(silhouette_score(emb, labels, metric="cosine")),
                "per_item_knn1": knn1.tolist(),
                "per_item_probe": probe_hits.tolist(),
            }
    return out


def eval_qwen4_wic_train_val(
    model,
    tokenizer,
    controller: Qwen4ExtendedEngramController,
    collector: Qwen4FormMeaningCollector,
    train_rows: list[dict],
    val_rows: list[dict],
    batch_size: int = 32,
) -> dict:
    """
    Evaluate WiC target-word polysemy: unsupervised cosine AUROC primary + `train 5,428 -> val 638` probe secondary.
    """
    tr_texts = [s for r in train_rows for s in (r["sentence1"], r["sentence2"])]
    tr_spans = [sp for r in train_rows for sp in ([(r["start1"], r["end1"])], [(r["start2"], r["end2"])])]
    va_texts = [s for r in val_rows for s in (r["sentence1"], r["sentence2"])]
    va_spans = [sp for r in val_rows for sp in ([(r["start1"], r["end1"])], [(r["start2"], r["end2"])])]

    tr_pools = _extract_qwen4_span_states(model, tokenizer, controller, collector, tr_texts, tr_spans, batch_size=batch_size, max_length=256)
    va_pools = _extract_qwen4_span_states(model, tokenizer, controller, collector, va_texts, va_spans, batch_size=batch_size, max_length=256)
    y_tr = np.asarray([int(r["label"]) for r in train_rows], dtype=np.int64)
    y_va = np.asarray([int(r["label"]) for r in val_rows], dtype=np.int64)

    out: dict = {"realized_lookup_rate": float(controller.realized_lookup_rate()), "layers": {}}
    for lay in collector.decoder_layers:
        key = f"L{lay}"
        tr_h, va_h = _l2_normalize(tr_pools["mean"][key]), _l2_normalize(va_pools["mean"][key])
        cos_va = np.sum(va_h[0::2] * va_h[1::2], axis=-1)
        hits = _fit_train_val_pair_probe(tr_h, va_h, y_tr, y_va)
        out["layers"][key] = {
            "unsupervised_cos_auroc": float(roc_auc_score(y_va, cos_va)),
            "intra_sense_cos": float(cos_va[y_va == 1].mean()),
            "inter_sense_cos": float(cos_va[y_va == 0].mean()),
            "sense_margin": float(cos_va[y_va == 1].mean() - cos_va[y_va == 0].mean()),
            "train_to_val_probe_acc": float(hits.mean()),
            "per_item_cos": [float(c) for c in cos_va.tolist()],
            "per_item_probe_correct": hits.tolist(),
        }
    return out


def eval_qwen4_flores_multilang(
    model,
    tokenizer,
    controller: Qwen4ExtendedEngramController,
    collector: Qwen4FormMeaningCollector,
    texts_by_lang: dict[str, list[str]],
    batch_size: int = 32,
) -> dict:
    """
    Evaluate multi-script FLORES alignment (`EN-ZH/TR/AR/HI`): raw R@1, Mutual k-NN@10, and language-island Silhouette.
    """
    by_lang, rates = {}, {}
    for lang, texts in texts_by_lang.items():
        by_lang[lang] = _extract_qwen4_span_states(model, tokenizer, controller, collector, texts, [None] * len(texts), batch_size=batch_size, max_length=512)["mean"]
        rates[lang] = float(controller.realized_lookup_rate())

    out: dict = {"lookup_rate_by_lang": rates, "pairs": {}}
    for tgt in texts_by_lang:
        if tgt == "eng_Latn":
            continue
        pair_name = f"eng_Latn__{tgt}"
        out["pairs"][pair_name] = {}
        for lay in collector.decoder_layers:
            key = f"L{lay}"
            en, tg = _l2_normalize(by_lang["eng_Latn"][key]), _l2_normalize(by_lang[tgt][key])
            n, ar = en.shape[0], np.arange(en.shape[0])
            sim = en @ tg.T
            fwd, bwd = (np.argmax(sim, axis=1) == ar).astype(np.float64), (np.argmax(sim.T, axis=1) == ar).astype(np.float64)
            sym = 0.5 * (fwd + bwd)

            en_c, tg_c = _l2_normalize(en - en.mean(axis=0, keepdims=True)), _l2_normalize(tg - tg.mean(axis=0, keepdims=True))
            s_en, s_tg = en_c @ en_c.T, tg_c @ tg_c.T
            np.fill_diagonal(s_en, -np.inf)
            np.fill_diagonal(s_tg, -np.inf)
            k = min(10, max(1, n - 1))
            kn_en, kn_tg = np.argpartition(-s_en, kth=k - 1, axis=1)[:, :k], np.argpartition(-s_tg, kth=k - 1, axis=1)[:, :k]
            mknn_per = [len(set(kn_en[i]).intersection(kn_tg[i])) / k for i in range(n)]

            joint = np.concatenate([en, tg], axis=0)
            lang_y = np.concatenate([np.zeros(n, dtype=np.int64), np.ones(n, dtype=np.int64)])
            out["pairs"][pair_name][key] = {
                "raw_r1_fwd": float(fwd.mean()),
                "raw_r1_bwd": float(bwd.mean()),
                "raw_r1_sym": float(sym.mean()),
                "mutual_knn_10": float(np.mean(mknn_per)),
                "language_island_silhouette": float(silhouette_score(joint, lang_y, metric="cosine")),
                "per_item_raw_r1": [float(x) for x in sym.tolist()],
                "per_item_mknn": [float(x) for x in mknn_per],
            }
    return out


def eval_qwen4_paws_train_val(
    model,
    tokenizer,
    controller: Qwen4ExtendedEngramController,
    collector: Qwen4FormMeaningCollector,
    train_rows: list[dict],
    val_rows: list[dict],
    batch_size: int = 32,
) -> dict:
    """
    Evaluate optional appendix PAWS fixed-layer probe fit strictly on `train` and scored on `validation`.
    """
    tr_texts = [s for r in train_rows for s in (r["sentence1"], r["sentence2"])]
    va_texts = [s for r in val_rows for s in (r["sentence1"], r["sentence2"])]
    tr_pools = _extract_qwen4_span_states(model, tokenizer, controller, collector, tr_texts, [None] * len(tr_texts), batch_size=batch_size, max_length=256)
    va_pools = _extract_qwen4_span_states(model, tokenizer, controller, collector, va_texts, [None] * len(va_texts), batch_size=batch_size, max_length=256)
    y_tr = np.asarray([int(r["label"]) for r in train_rows], dtype=np.int64)
    y_va = np.asarray([int(r["label"]) for r in val_rows], dtype=np.int64)

    out: dict = {"realized_lookup_rate": float(controller.realized_lookup_rate()), "layers": {}}
    for lay in collector.decoder_layers:
        key = f"L{lay}"
        hits = _fit_train_val_pair_probe(_l2_normalize(tr_pools["mean"][key]), _l2_normalize(va_pools["mean"][key]), y_tr, y_va)
        out["layers"][key] = {"probe_acc": float(hits.mean()), "per_item_correct": hits.tolist()}
    return out


def _summarize_ruler_length(
    items: list[dict],
    generations: list[str],
    seq_lookups: list[int],
    decode_lookups: list[int],
    decode_steps: list[int],
    target_decode_counts: list[int] | None,
    max_seen: int,
    rates: tuple[int, int, int, int],
    elapsed: float,
) -> dict:
    """
    Score all RULER MQ-NIAH generations for one context length and package per-item diagnostics.
    """
    recalls, strict_ems = [], []
    for pred, it in zip(generations, items):
        rec, sem = score_ruler_prediction(pred, it["outputs"])
        recalls.append(rec)
        strict_ems.append(sem)
    pf_h, pf_t, dc_h, dc_t = rates
    out = {
        "ruler_recall": float(np.mean(recalls)),
        "strict_all4_em": float(np.mean(strict_ems)),
        "n_items": len(items),
        "max_prompt_tokens": int(max_seen),
        "prefill_lookup_rate": float(pf_h / max(pf_t, 1)),
        "decode_lookup_rate": float(dc_h / max(dc_t, 1)),
        "elapsed_seconds": float(elapsed),
        "per_item_recall": recalls,
        "per_item_strict_em": strict_ems,
        "seq_lookups": seq_lookups,
        "decode_lookups": decode_lookups,
        "decode_steps": decode_steps,
        "generations": generations,
    }
    if target_decode_counts is not None:
        out["target_decode_lookups"] = [int(v) for v in target_decode_counts]
    return out


def _score_ruler_one_length(
    model,
    controller: Qwen4ExtendedEngramController,
    tokenizer,
    items: list[dict],
    max_len: int,
    batch_size: int,
    max_new_tokens: int,
    dev: torch.device,
    pad: int,
    eos_id: int,
    target_counts: list[int] | None,
    target_decode_counts: list[int] | None = None,
    target_decode_steps: list[int] | None = None,
) -> dict:
    """
    Evaluate all RULER MQ-NIAH items at one context length using KV-cached stepwise BRM decoding.
    """
    t0 = time.time()
    encoded = [tokenizer.encode(it["prompt"], add_special_tokens=False) for it in items]
    max_seen = max(len(s) for s in encoded)
    assert max_seen + max_new_tokens <= max_len, f"RULER prompt {max_seen}+{max_new_tokens} > {max_len}"

    n = len(items)
    generations, seq_lookups, decode_lookups, decode_steps = [""] * n, [0] * n, [0] * n, [0] * n
    pf_h, pf_t, dc_h, dc_t = 0, 0, 0, 0
    order = sorted(range(n), key=lambda i: len(encoded[i]))

    for start in range(0, n, batch_size):
        idxs = order[start : start + batch_size]
        bt = [int(target_counts[i]) for i in idxs] if target_counts is not None else None
        bdt = [int(target_decode_counts[i]) for i in idxs] if target_decode_counts is not None else None
        bds = [int(target_decode_steps[i]) for i in idxs] if target_decode_steps is not None else None
        decoded, plook, kv_stats = _greedy_generate_kv(
            model, tokenizer, controller, [encoded[i] for i in idxs],
            max_new_tokens, pad, eos_id, dev, stop_on_newline=False,
            batch_targets=bt, batch_decode_targets=bdt, batch_decode_steps=bds,
        )
        pf_h += int(kv_stats["prefill_hits"])
        pf_t += int(kv_stats["prefill_total"])
        dc_h += int(kv_stats["decode_hits"])
        dc_t += int(kv_stats["decode_total"])
        for orig_i, txt, cnt, dcnt, dst in zip(idxs, decoded, plook, kv_stats["per_item_decode_hits"], kv_stats["per_item_decode_steps"]):
            generations[orig_i], seq_lookups[orig_i], decode_lookups[orig_i], decode_steps[orig_i] = txt, int(cnt), int(dcnt), int(dst)

    return _summarize_ruler_length(
        items, generations, seq_lookups, decode_lookups, decode_steps, target_decode_counts,
        max_seen, (pf_h, pf_t, dc_h, dc_t), time.time() - t0,
    )


def score_ruler_mq_niah(
    model,
    controller: Qwen4ExtendedEngramController,
    tokenizer,
    ruler_by_len: dict[int, list[dict]],
    batch_sizes: dict[int, int] | None = None,
    max_new_tokens: int = RULER_TOKENS_TO_GENERATE,
    device: torch.device | None = None,
    target_counts_by_len: dict[str, list[int]] | None = None,
    target_decode_by_len: dict[str, list[int]] | None = None,
    target_decode_steps_by_len: dict[str, list[int]] | None = None,
) -> dict:
    """
    Evaluate Pass D `RULER MQ-NIAH` across all target context lengths using KV-cached stepwise BRM.
    """
    controller.record_gate = False
    controller.reset_stats()
    dev, pad = (device if device is not None else input_device(model)), _pad_id(tokenizer)
    eos_id = int(tokenizer.eos_token_id) if tokenizer.eos_token_id is not None else pad
    bsz_map = batch_sizes if batch_sizes is not None else RULER_DEFAULT_BATCH_SIZES

    by_length: dict[str, dict] = {}
    all_recalls, all_strict = [], []
    for ctx_len in sorted(ruler_by_len):
        k_str = str(ctx_len)
        res = _score_ruler_one_length(
            model, controller, tokenizer, ruler_by_len[ctx_len], ctx_len, int(bsz_map.get(ctx_len, 1)),
            max_new_tokens, dev, pad, eos_id,
            target_counts_by_len.get(k_str) if target_counts_by_len is not None else None,
            target_decode_counts=target_decode_by_len.get(k_str) if target_decode_by_len is not None else None,
            target_decode_steps=target_decode_steps_by_len.get(k_str) if target_decode_steps_by_len is not None else None,
        )
        by_length[k_str] = res
        all_recalls.extend(res["per_item_recall"])
        all_strict.extend(res["per_item_strict_em"])

    by_length["macro_avg"] = {
        "ruler_recall": float(np.mean([by_length[str(k)]["ruler_recall"] for k in sorted(ruler_by_len)])),
        "strict_all4_em": float(np.mean([by_length[str(k)]["strict_all4_em"] for k in sorted(ruler_by_len)])),
        "pooled_ruler_recall": float(np.mean(all_recalls)) if all_recalls else None,
        "pooled_strict_all4_em": float(np.mean(all_strict)) if all_strict else None,
        "n_items": len(all_recalls),
        "per_item_recall": all_recalls,
        "per_item_strict_em": all_strict,
        "realized_lookup_rate": float(controller.realized_lookup_rate()),
    }
    return by_length


def _center_and_normalize_rows(mat: np.ndarray) -> np.ndarray:
    """
    Mean-center and L2-normalize representation rows to remove anisotropy cone shifts.
    """
    c = np.asarray(mat, dtype=np.float64)
    c = c - c.mean(axis=0, keepdims=True)
    return c / np.maximum(np.linalg.norm(c, axis=1, keepdims=True), 1e-12)


def _anisotropy_cosine(mat: np.ndarray) -> float:
    """
    Compute mean off-diagonal raw cosine similarity (Ethayarajh 2019).
    """
    u = _l2_normalize(mat)
    sim = u @ u.T
    n = sim.shape[0]
    return float((sim.sum() - np.trace(sim)) / max(n * (n - 1), 1))


def _effective_rank_matrix(mat: np.ndarray) -> float:
    """
    Compute RankMe / matrix effective rank via exponential Shannon entropy of centered singular values.
    """
    c = np.asarray(mat, dtype=np.float64)
    c = c - c.mean(axis=0, keepdims=True)
    svals = np.linalg.svd(c, compute_uv=False)
    probs = svals / max(float(svals.sum()), 1e-12)
    probs = probs[probs > 1e-12]
    return float(np.exp(-np.sum(probs * np.log(probs))))


def _twonn_id_matrix(mat: np.ndarray) -> float:
    """
    Estimate intrinsic dimension via the TwoNN MLE (Facco et al. 2017; Valeriani et al. 2023).
    """
    x = np.asarray(mat, dtype=np.float64)
    if x.shape[0] < 6:
        return 0.0
    sq = np.sum(x * x, axis=1, keepdims=True)
    dists = np.sqrt(np.maximum(sq + sq.T - 2.0 * (x @ x.T), 0.0))
    np.fill_diagonal(dists, np.inf)
    nn2 = np.partition(dists, kth=1, axis=1)[:, :2]
    r1 = np.maximum(np.minimum(nn2[:, 0], nn2[:, 1]), 1e-12)
    r2 = np.maximum(np.maximum(nn2[:, 0], nn2[:, 1]), 1e-12)
    ratios = np.sort(r2 / r1)
    keep = max(2, int(0.9 * len(ratios)))
    return float(keep / np.sum(np.maximum(np.log(ratios[:keep]), 1e-12)))


class _AllLayerTap:
    """
    Lightweight forward hooks capturing BOS-excluded mean-pooled hidden states across every Qwen4 layer.
    """

    def __init__(self, model) -> None:
        self.lm = model.model.language_model
        self.hc_count = int(model.config.text_config.hc_count)
        self.hidden_size = int(model.config.text_config.hidden_size)
        self.attention_mask: torch.Tensor | None = None
        self.enabled = False
        self.current_batch: list[np.ndarray] = []
        self._handles: list = []

    def _pool(self, tensor: torch.Tensor) -> np.ndarray:
        assert self.attention_mask is not None
        x = (tensor[0] if isinstance(tensor, tuple) else tensor).detach().float()
        if x.shape[-1] == self.hc_count * self.hidden_size:
            x = x.unflatten(-1, (self.hc_count, self.hidden_size)).mean(dim=-2)
        mask = self.attention_mask.to(x.device).float()
        if mask.shape[1] > 1:
            no_bos = mask.clone()
            no_bos[:, 0] = 0.0
            mask = torch.where(no_bos.sum(dim=1, keepdim=True) > 0, no_bos, mask)
        denom = mask.sum(dim=1, keepdim=True).clamp_min(1.0)
        return ((x * mask.unsqueeze(-1)).sum(dim=1) / denom).cpu().numpy()

    def _capture(self, out) -> None:
        if self.enabled:
            self.current_batch.append(self._pool(out))

    def attach(self) -> None:
        self.detach()
        self._handles.append(self.lm.embed_tokens.register_forward_hook(lambda _m, _i, out: self._capture(out)))
        for layer in self.lm.layers:
            self._handles.append(layer.register_forward_hook(lambda _m, _i, out: self._capture(out)))
        self._handles.append(self.lm.hyper_connection_mixer.register_forward_hook(lambda _m, _i, out: self._capture(out)))

    def detach(self) -> None:
        for h in self._handles:
            h.remove()
        self._handles.clear()


def _collect_qwen4_all_layers(
    model,
    tokenizer,
    tap: _AllLayerTap,
    texts: list[str],
    batch_size: int = 32,
    max_length: int = 256,
) -> list[np.ndarray]:
    """
    Run no-grad forward passes capturing BOS-excluded mean-pooled hidden states at every layer `0..L+1`.
    """
    dev = input_device(model)
    per_layer: list[list[np.ndarray]] = []
    tap.enabled = True
    try:
        for start in range(0, len(texts), batch_size):
            enc = tokenizer(
                texts[start : start + batch_size],
                return_tensors="pt",
                padding=True,
                truncation=True,
                max_length=max_length,
                add_special_tokens=False,
            )
            ids, attn = enc["input_ids"].to(dev), enc["attention_mask"].to(dev)
            tap.attention_mask = attn
            tap.current_batch.clear()
            with torch.no_grad():
                model.model.language_model(input_ids=ids, attention_mask=attn, use_cache=False)
            if not per_layer:
                per_layer = [[] for _ in tap.current_batch]
            for li, arr in enumerate(tap.current_batch):
                per_layer[li].append(arr)
    finally:
        tap.enabled = False
    return [np.concatenate(chunks, axis=0) for chunks in per_layer]


def _summarize_layer_geometry_and_stability(
    clean_layers: list[np.ndarray],
    pert_layers: dict[str, list[np.ndarray]],
    perts: tuple[str, ...],
    clean_ref_layers: list[np.ndarray] | None,
) -> tuple[list[dict], list[dict], list[float]]:
    """
    Compute per-layer anisotropy, effective rank, TwoNN ID, cosine drift vs. `on`, and 5-corruption stability.
    """
    num_layers = max(len(clean_layers) - 1, 1)
    geom_rows, stab_rows, drift_vec = [], [], []
    for li, c_mat in enumerate(clean_layers):
        geom_rows.append({
            "layer": li,
            "norm_depth": li / num_layers,
            "anisotropy": _anisotropy_cosine(c_mat),
            "effective_rank": _effective_rank_matrix(c_mat),
            "twonn_id_real": _twonn_id_matrix(c_mat),
        })
        c_unit = _center_and_normalize_rows(c_mat)
        if clean_ref_layers is not None and li < len(clean_ref_layers):
            r_unit = _center_and_normalize_rows(clean_ref_layers[li])
            drift_vec.append(float(1.0 - np.mean(np.sum(r_unit * c_unit, axis=1))))
        s_rec: dict[str, float | int | None] = {"layer": li, "norm_depth": li / num_layers}
        p_scores = []
        for pm in perts:
            p_unit = _center_and_normalize_rows(pert_layers[pm][li])
            sim = float(np.mean(np.sum(c_unit * p_unit, axis=1)))
            s_rec[f"cos_{pm}"] = sim
            p_scores.append(sim)
        s_rec["cos_mean"] = float(np.mean(p_scores)) if p_scores else None
        stab_rows.append(s_rec)
    return geom_rows, stab_rows, drift_vec


def eval_qwen4_depth_geometry_and_stability(
    model,
    tokenizer,
    controller: Qwen4ExtendedEngramController,
    noisy_rows: list[dict],
    perts: tuple[str, ...],
    *,
    clean_ref_layers: list[np.ndarray] | None = None,
    batch_size: int = 32,
    max_length: int = 256,
) -> tuple[dict, list[np.ndarray]]:
    """
    Evaluate all-layer BOS-excluded depth geometry, Layer-20 drift vs. `on`, and 5-corruption cosine stability.
    """
    controller.record_gate = False
    controller.reset_stats()
    tap = _AllLayerTap(model)
    tap.attach()
    try:
        clean_layers = _collect_qwen4_all_layers(
            model, tokenizer, tap, [r["ctx_clean"] for r in noisy_rows], batch_size=batch_size, max_length=max_length,
        )
        pert_layers = {
            pm: _collect_qwen4_all_layers(
                model, tokenizer, tap, [r["perturbations"][pm] for r in noisy_rows], batch_size=batch_size, max_length=max_length,
            )
            for pm in perts
        }
    finally:
        tap.detach()

    geom_rows, stab_rows, drift_vec = _summarize_layer_geometry_and_stability(clean_layers, pert_layers, perts, clean_ref_layers)
    mid_idx = min(20, len(clean_layers) - 1)
    summary = {
        "n_rows": len(noisy_rows),
        "n_layers": len(clean_layers),
        "mid_layer": mid_idx,
        "l20_anisotropy": float(geom_rows[mid_idx]["anisotropy"]),
        "l20_effective_rank": float(geom_rows[mid_idx]["effective_rank"]),
        "l20_twonn_id": float(geom_rows[mid_idx]["twonn_id_real"]),
        "l20_drift_vs_on": float(drift_vec[mid_idx]) if drift_vec else 0.0,
        "l20_5corr_cos_mean": stab_rows[mid_idx]["cos_mean"],
        "mean_all_layers_5corr_cos": float(np.mean([r["cos_mean"] for r in stab_rows if r["cos_mean"] is not None])),
        "depth_geometry": geom_rows,
        "layer_drift_vs_on": drift_vec,
        "perturbation_stability": stab_rows,
        "realized_lookup_rate": float(controller.realized_lookup_rate()),
    }
    return summary, clean_layers


def _stop_after_ple_layer(_mod, _inp, _out) -> None:
    """
    Forward hook that halts execution immediately after Layer-2 PLE during GateRQ calibration.
    """
    raise _EarlyStopForward


def calibrate_gaterq_threshold(
    model,
    tokenizer,
    controller: Qwen4ExtendedEngramController,
    cal_texts: list[str],
    *,
    target_refine_frac: float = 0.25,
    batch_size: int = 16,
    max_length: int = 256,
) -> dict[str, float | int]:
    """
    Calibrate the GateRQ 2-bit-to-8-bit refinement threshold on disjoint unlabeled calibration documents.
    """
    from evaluation.qwen4_router_ops import ModeSpec  # noqa: PLC0415

    dev, prev_spec = input_device(model), controller.spec
    controller.spec = ModeSpec("gaterq_cal_int2", "all", "zero", 2, 0.0, 1.0, "pre")
    controller.record_gate = False
    controller.reset_stats()

    stop_handle = model.model.language_model.layers[1].register_forward_hook(_stop_after_ple_layer)
    gate_vals: list[np.ndarray] = []
    try:
        for start in range(0, len(cal_texts), batch_size):
            enc = tokenizer(
                cal_texts[start : start + batch_size], return_tensors="pt", padding=True,
                truncation=True, max_length=max_length, add_special_tokens=False,
            )
            ids, attn = enc["input_ids"].to(dev), enc["attention_mask"].to(dev)
            with torch.no_grad():
                try:
                    model.model.language_model(input_ids=ids, attention_mask=attn, use_cache=False)
                except _EarlyStopForward:
                    pass
            assert controller.last_effective_alpha is not None, "expected 2-bit gate alpha during GateRQ calibration"
            a_mean = controller.last_effective_alpha.mean(dim=-1)
            gate_vals.append(a_mean[attn.bool().to(a_mean.device)].float().cpu().numpy())
    finally:
        stop_handle.remove()
        controller.spec = prev_spec

    all_a = np.concatenate(gate_vals)
    assert all_a.size > 0, "empty calibration corpus for GateRQ threshold"
    tau = float(np.quantile(all_a, 1.0 - float(target_refine_frac)))
    return {
        "threshold": tau,
        "target_refine_frac": float(target_refine_frac),
        "realized_cal_refine_frac": float(np.mean(all_a >= tau)),
        "n_docs": len(cal_texts),
        "n_tokens": int(all_a.size),
    }
