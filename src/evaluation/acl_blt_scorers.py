"""
Pass-B (`axis`) and Pass-C (`repr`) scoring and representation diagnostics for Meta `facebook/blt-7b`.

Provides strict zero-truncation byte-level evaluators matching the Qwen4 / Qwen3.8 ACL 2027 suite:
- Single-pass `" A".." D"` byte-logit scorer for MMLU-Redux 2.0 (`5,330`) and RACE-High (`3,498`)
- Exact stepwise `patcher.patch` greedy UTF-8 byte decoder for 15-shot PopQA (`4 x 400`, dual alias EM + quartiles)
- Multi-stage (`enc_out`, `global_mid`, `global_out`, `dec_out`) representation suite for Few-NERD,
  SuperGLUE WiC (`train -> val`), FLORES+ multi-script alignment + linear CKA, and leak-free PAWS `train -> val` probe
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

from evaluation.acl_bootstrap_stats import popqa_first_line_match, popqa_strict_alias_em
from evaluation.audit_blt_engram import blt_compute_device
from evaluation.form_meaning_collectors import BLTFormMeaningCollector, extract_blt_stream


BLT_REPR_STAGES = ("enc_out", "global_mid", "global_out", "dec_out")


def _l2_normalize(x: np.ndarray) -> np.ndarray:
    """
    Row-normalize a 2D float64 matrix to unit Euclidean length.
    """
    arr = np.asarray(x, dtype=np.float64)
    return arr / np.maximum(np.linalg.norm(arr, axis=-1, keepdims=True), 1e-12)


def linear_cka(x: np.ndarray, y: np.ndarray) -> float:
    """
    Compute centered linear CKA similarity between two `(N, D)` representation matrices.
    """
    xc = np.asarray(x, dtype=np.float64)
    yc = np.asarray(y, dtype=np.float64)
    xc = xc - xc.mean(axis=0, keepdims=True)
    yc = yc - yc.mean(axis=0, keepdims=True)

    if xc.shape[0] <= xc.shape[1]:
        kx, ky = xc @ xc.T, yc @ yc.T
        hsic_xy = float(np.sum(kx * ky))
        hsic_xx = float(np.sum(kx * kx))
        hsic_yy = float(np.sum(ky * ky))
    else:
        hsic_xy = float(np.sum((xc.T @ yc) ** 2))
        hsic_xx = float(np.sum((xc.T @ xc) ** 2))
        hsic_yy = float(np.sum((yc.T @ yc) ** 2))
    return float(hsic_xy / max(math.sqrt(hsic_xx * hsic_yy), 1e-12))


def blt_letter_byte_ids(tokenizer) -> torch.Tensor:
    """
    Verify and return BLT byte token IDs for single-byte `A`–`D` continuations after a space byte.
    """
    sp_ids = tokenizer.encode(" ", add_bos=False, add_eos=False)
    assert len(sp_ids) == 1, f"expected 1 byte ID for space, got {sp_ids}"

    out: list[int] = []
    for letter in ("A", "B", "C", "D"):
        pair = tokenizer.encode(f" {letter}", add_bos=False, add_eos=False)
        assert len(pair) == 2 and pair[0] == sp_ids[0], f"unexpected byte encoding for ' {letter}': {pair}"
        out.append(int(pair[1]))
    return torch.tensor(out, dtype=torch.long)


def extend_blt_patch_lengths(
    patch_lengths: torch.Tensor,
    start_new_patch: torch.Tensor,
) -> torch.Tensor:
    """
    Extend each row's BLT `patch_lengths` by `+1` byte while preserving `first_patch == 1` and zero padding.
    """
    bsz, width = patch_lengths.shape
    assert start_new_patch.shape == (bsz,), f"start_new_patch shape {start_new_patch.shape} != ({bsz},)"

    nonzero_cnt = (patch_lengths > 0).sum(dim=1)
    assert torch.all(nonzero_cnt >= 1), "every row must have at least one active patch"
    need_extra_col = bool(((nonzero_cnt == width) & start_new_patch.to(patch_lengths.device)).any().item())
    if need_extra_col:
        zeros = torch.zeros((bsz, 1), dtype=patch_lengths.dtype, device=patch_lengths.device)
        out = torch.cat((patch_lengths, zeros), dim=1)
    else:
        out = patch_lengths.clone()

    flags = start_new_patch.to(device=patch_lengths.device, dtype=torch.bool)
    for row in range(bsz):
        cnt = int(nonzero_cnt[row].item())
        if bool(flags[row].item()):
            out[row, cnt] = 1
        else:
            out[row, cnt - 1] += 1
    return out


def _pack_blt_work_batch(
    work_tokens: list[list[int]],
    work_patches: list[list[int]],
    fill_id: int,
    dev: torch.device,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    Pack variable-length byte rows and patch lists into `(tokens, valid, patch_lengths, last_pos)`.
    """
    bsz = len(work_tokens)
    max_len = max(len(seq) for seq in work_tokens)
    tokens = torch.full((bsz, max_len), fill_id, dtype=torch.long, device=dev)
    valid = torch.zeros((bsz, max_len), dtype=torch.bool, device=dev)
    last_pos = torch.zeros(bsz, dtype=torch.long, device=dev)

    padded_patches: list[list[int]] = []
    for bi, (seq, pl) in enumerate(zip(work_tokens, work_patches)):
        n = len(seq)
        tokens[bi, :n] = torch.tensor(seq, dtype=torch.long, device=dev)
        valid[bi, :n] = True
        last_pos[bi] = n - 1
        pad_n = max_len - n
        row_pl = list(pl) + ([pad_n] if pad_n > 0 else [])
        assert sum(row_pl) == max_len + 1, f"patch sum {sum(row_pl)} != {max_len + 1}"
        padded_patches.append(row_pl)

    max_p = max(len(pl) for pl in padded_patches)
    patch_lengths = torch.zeros((bsz, max_p), dtype=torch.long, device=dev)
    for bi, pl in enumerate(padded_patches):
        patch_lengths[bi, : len(pl)] = torch.tensor(pl, dtype=torch.long, device=dev)
    return tokens, valid, patch_lengths, last_pos


def patch_blt_rows_isolated(
    tokens: torch.Tensor,
    valid: torch.Tensor,
    patcher,
    dev: torch.device,
) -> torch.Tensor:
    """
    Patch each row individually on its unpadded byte prefix so padding never alters entropy patch boundaries.
    """
    bsz, max_len = tokens.shape
    padded_patches: list[list[int]] = []
    for bi in range(bsz):
        row_len = max(int(valid[bi].sum().item()), 1)
        row_tok = tokens[bi : bi + 1, :row_len].to(dev)
        with torch.no_grad():
            pl_row, _ = patcher.patch(row_tok, include_next_token=True)
        nz = [int(v) for v in pl_row[0].cpu().tolist() if int(v) > 0]
        pad_n = max_len - row_len
        row_pl = nz + ([pad_n] if pad_n > 0 else [])
        assert sum(row_pl) == max_len + 1, f"isolated patch sum {sum(row_pl)} != {max_len + 1}"
        padded_patches.append(row_pl)

    max_p = max(len(pl) for pl in padded_patches)
    patch_lengths = torch.zeros((bsz, max_p), dtype=torch.long, device=dev)
    for bi, pl in enumerate(padded_patches):
        patch_lengths[bi, : len(pl)] = torch.tensor(pl, dtype=torch.long, device=dev)
    return patch_lengths


def _adaptive_byte_batches(lengths: list[int], max_batch: int, max_batch_bytes: int = 16384) -> list[list[int]]:
    """
    Sort item indices by byte length and pack memory-bounded batches (`B = 1` automatically above `max_batch_bytes // 2`).
    """
    order = sorted(range(len(lengths)), key=lambda i: lengths[i])
    batches: list[list[int]] = []
    cur: list[int] = []
    cur_max = 0
    for idx in order:
        ln = max(int(lengths[idx]), 1)
        next_max = max(cur_max, ln)
        if cur and (len(cur) >= max_batch or next_max * (len(cur) + 1) > max_batch_bytes):
            batches.append(cur)
            cur, cur_max = [idx], ln
        else:
            cur.append(idx)
            cur_max = next_max
    if cur:
        batches.append(cur)
    return batches


def _precompute_single_row_patches(
    seqs: list[list[int]],
    patcher,
    dev: torch.device,
    cache: dict | None,
    cache_tag: str,
) -> list[list[int]]:
    """
    Compute or retrieve exact per-row non-zero `patch_lengths` lists (`sum == len(seq) + 1`).
    """
    out: list[list[int]] = []
    for idx, seq in enumerate(seqs):
        ckey = (cache_tag, idx) if cache_tag else None
        if cache is not None and ckey is not None and ckey in cache:
            out.append(list(cache[ckey]))
            continue
        tok = torch.tensor([seq], dtype=torch.long, device=dev)
        with torch.no_grad():
            pl, _ = patcher.patch(tok, include_next_token=True)
        nz = [int(v) for v in pl[0].cpu().tolist() if int(v) > 0]
        assert sum(nz) == len(seq) + 1, f"patch sum {sum(nz)} != {len(seq) + 1}"
        if cache is not None and ckey is not None:
            cache[ckey] = tuple(nz)
        out.append(nz)
    return out


def _summarize_blt_single_mc(
    rows: list[dict],
    hits: list[int],
    preds: list[int],
    max_seen: int,
    tot_bytes: int,
    elapsed: float,
    rate: float,
) -> dict:
    """
    Assemble micro/subject-macro accuracy, throughput, and per-item outputs for BLT single-letter MC.
    """
    out = {
        "accuracy_micro": float(np.mean(hits)),
        "n_items": len(hits),
        "max_prompt_bytes": int(max_seen),
        "total_prompt_bytes": int(tot_bytes),
        "bytes_per_sec": float(tot_bytes / elapsed),
        "elapsed_seconds": float(elapsed),
        "per_item_correct": hits,
        "per_item_pred": preds,
        "realized_lookup_rate": float(rate),
    }
    if rows and "subject" in rows[0]:
        by_subj: dict[str, list[int]] = {}
        for row, hit in zip(rows, hits):
            by_subj.setdefault(row["subject"], []).append(hit)
        out["accuracy_subject_macro"] = float(np.mean([np.mean(v) for v in by_subj.values()]))
    return out


def _score_blt_mc_batch(
    model,
    patcher,
    hook,
    encoded: list[list[int]],
    idxs: list[int],
    choice_ids: torch.Tensor,
    fill_id: int,
    dev: torch.device,
    patch_cache: dict | None,
    ckey: tuple,
    isolated_patching: bool = True,
) -> tuple[np.ndarray, int]:
    """
    Run one byte-budgeted BLT forward pass and return `((B, 4) choice log-probs, n_rows_over_4096_patches)`.
    """
    mlen = max(len(encoded[i]) for i in idxs)
    tokens = torch.full((len(idxs), mlen), fill_id, dtype=torch.long, device=dev)
    valid = torch.zeros((len(idxs), mlen), dtype=torch.bool, device=dev)
    last_pos = torch.zeros(len(idxs), dtype=torch.long, device=dev)
    for bi, orig_i in enumerate(idxs):
        seq = encoded[orig_i]
        tokens[bi, : len(seq)] = torch.tensor(seq, dtype=torch.long, device=dev)
        valid[bi, : len(seq)] = True
        last_pos[bi] = len(seq) - 1

    with torch.no_grad():
        if patch_cache is not None and ckey in patch_cache:
            patch_lengths = patch_cache[ckey].to(dev)
        else:
            if isolated_patching:
                patch_lengths = patch_blt_rows_isolated(tokens, valid, patcher, dev)
            else:
                patch_lengths, _ = patcher.patch(tokens, include_next_token=True)
            if patch_cache is not None and ckey[0]:
                patch_cache[ckey] = patch_lengths.cpu()
        n_over_4k = int(((patch_lengths > 0).sum(dim=1) > 4096).sum().item())
        if hook is not None:
            hook.valid_mask = valid
            if hasattr(hook, "patch_lengths"):
                hook.patch_lengths = patch_lengths
        logits = model(tokens, patch_lengths=patch_lengths)
        ar = torch.arange(len(idxs), device=logits.device)
        end_lp = F.log_softmax(logits[ar, last_pos.to(logits.device)].float(), dim=-1)
        return end_lp[:, choice_ids.to(end_lp.device)].cpu().numpy(), n_over_4k


def _score_one_blt_mc_parity_row(model, tokenizer, patcher, hook, row: dict, choice_ids: torch.Tensor, dev: torch.device) -> tuple[int, float]:
    """
    Compare single-pass `" A".." D"` choice logits against 4 full continuations on one row.
    """
    base = row["prompt"] if row["prompt"].endswith(" ") else f"{row['prompt']} "
    base_ids = tokenizer.encode(base, add_bos=True, add_eos=False)
    tok_b = torch.tensor([base_ids], dtype=torch.long, device=dev)
    with torch.no_grad():
        pl_b, _ = patcher.patch(tok_b, include_next_token=True)
        if hook is not None:
            hook.valid_mask = torch.ones_like(tok_b, dtype=torch.bool)
            if hasattr(hook, "patch_lengths"):
                hook.patch_lengths = pl_b
        lg_b = model(tok_b, patch_lengths=pl_b)
        lp_single = F.log_softmax(lg_b[0, -1].float(), dim=-1)[choice_ids.to(lg_b.device)].cpu().numpy()

    lp_four = np.zeros(4, dtype=np.float64)
    for ci, letter in enumerate(("A", "B", "C", "D")):
        full_ids = tokenizer.encode(f"{base}{letter}", add_bos=True, add_eos=False)
        tok_f = torch.tensor([full_ids], dtype=torch.long, device=dev)
        with torch.no_grad():
            pl_f, _ = patcher.patch(tok_f, include_next_token=True)
            if hook is not None:
                hook.valid_mask = torch.ones_like(tok_f, dtype=torch.bool)
                if hasattr(hook, "patch_lengths"):
                    hook.patch_lengths = pl_f
            lg_f = model(tok_f, patch_lengths=pl_f)
            lp_four[ci] = float(F.log_softmax(lg_f[0, len(base_ids) - 1].float(), dim=-1)[int(full_ids[-1])].item())

    agree = int(int(np.argmax(lp_single)) == int(np.argmax(lp_four)))
    diff = float(np.max(np.abs((lp_single - lp_single.mean()) - (lp_four - lp_four.mean()))))
    return agree, diff


def verify_blt_single_pass_mc_parity(
    model,
    tokenizer,
    patcher,
    blt_mod,
    hook,
    rows: list[dict],
    dev: torch.device,
    n_items: int = 16,
) -> dict[str, float | int]:
    """
    Verify single-pass `" A".." D"` choice logits against 4 separate full continuation forwards on `n_items` rows.
    """
    sample = rows[: min(int(n_items), len(rows))]
    choice_ids = blt_letter_byte_ids(tokenizer).to(dev)
    orig_fn = blt_mod.compute_hash_embeddings
    if hook is not None:
        blt_mod.compute_hash_embeddings = hook

    n_agree, max_centered_diff = 0, 0.0
    try:
        for row in sample:
            agree, diff = _score_one_blt_mc_parity_row(model, tokenizer, patcher, hook, row, choice_ids, dev)
            n_agree += agree
            max_centered_diff = max(max_centered_diff, diff)
    finally:
        if hook is not None:
            blt_mod.compute_hash_embeddings = orig_fn

    agree_rate = float(n_agree / max(len(sample), 1))
    assert agree_rate >= 0.90, f"BLT single-pass vs 4-continuation MC parity failed: {n_agree}/{len(sample)}"
    return {
        "n_items": len(sample),
        "n_agree": int(n_agree),
        "agreement_rate": agree_rate,
        "max_centered_lp_diff": float(max_centered_diff),
    }


def probe_blt_longest_prompt_vram(
    model,
    tokenizer,
    patcher,
    rows: list[dict],
    dev: torch.device,
) -> dict[str, float | int]:
    """
    Run one no-grad forward pass on the single longest prompt to verify RoPE capacity and peak VRAM before Pass B.
    """
    longest = max(rows, key=lambda r: len(r["prompt"].encode("utf-8")))
    prompt = longest["prompt"] if longest["prompt"].endswith(" ") else f"{longest['prompt']} "
    seq = tokenizer.encode(prompt, add_bos=True, add_eos=False)
    toks = torch.tensor([seq], dtype=torch.long, device=dev)
    if dev.type == "cuda":
        torch.cuda.reset_peak_memory_stats(dev)
    with torch.no_grad():
        pl, _ = patcher.patch(toks, include_next_token=True)
        n_patches = int((pl[0] > 0).sum().item())
        _ = model(toks, patch_lengths=pl)
    peak_gb = float(torch.cuda.max_memory_allocated(dev) / (1024**3)) if dev.type == "cuda" else 0.0
    return {
        "max_prompt_bytes": len(seq),
        "max_prompt_patches": n_patches,
        "peak_vram_gb": peak_gb,
    }


def score_blt_single_letter_mc(
    model,
    tokenizer,
    patcher,
    blt_mod,
    hook,
    rows: list[dict],
    batch_size: int = 4,
    max_bytes: int = 32768,
    max_batch_bytes: int = 16384,
    patch_cache: dict | None = None,
    cache_tag: str = "",
    isolated_patching: bool = True,
) -> dict:
    """
    Score MMLU-Redux 2.0 or RACE-High on BLT in one forward pass per item over `prompt + " "`.
    """
    dev = blt_compute_device(model)
    orig_fn = blt_mod.compute_hash_embeddings
    choice_ids = blt_letter_byte_ids(tokenizer).to(dev)
    fill_id = int(tokenizer.eos_id)

    encoded = [
        tokenizer.encode(r["prompt"] if r["prompt"].endswith(" ") else f"{r['prompt']} ", add_bos=True, add_eos=False)
        for r in rows
    ]
    max_seen = max(len(s) for s in encoded)
    assert max_seen <= max_bytes, f"BLT prompt length {max_seen} exceeds max_bytes={max_bytes}"

    if hook is not None:
        hook.reset_stats()
        blt_mod.compute_hash_embeddings = hook

    t0 = time.time()
    batches = _adaptive_byte_batches([len(s) for s in encoded], max_batch=batch_size, max_batch_bytes=max_batch_bytes)
    hits, preds = [0] * len(rows), [0] * len(rows)
    n_over_4k = 0
    try:
        for bi_idx, idxs in enumerate(batches):
            ckey = (cache_tag, bool(isolated_patching), bi_idx)
            c_lp, batch_over = _score_blt_mc_batch(
                model, patcher, hook, encoded, idxs, choice_ids, fill_id, dev,
                patch_cache, ckey, isolated_patching=isolated_patching,
            )
            n_over_4k += batch_over
            for bi, orig_i in enumerate(idxs):
                preds[orig_i] = int(np.argmax(c_lp[bi]))
                hits[orig_i] = int(preds[orig_i] == int(rows[orig_i]["label"]))
    finally:
        if hook is not None:
            blt_mod.compute_hash_embeddings = orig_fn

    rate = float(hook.realized_lookup_rate()) if hook is not None else 1.0
    out = _summarize_blt_single_mc(rows, hits, preds, max_seen, sum(len(s) for s in encoded), max(time.time() - t0, 1e-6), rate)
    out["n_items_over_4096_patches"] = int(n_over_4k)
    return out


def _decode_blt_popqa_batch(
    model,
    tokenizer,
    patcher,
    hook,
    prompt_seqs: list[list[int]],
    prompt_patches: list[list[int]],
    max_new_bytes: int,
    dev: torch.device,
) -> list[str]:
    """
    Greedily decode up to `max_new_bytes` UTF-8 bytes per PopQA item with exact per-step `patcher.patch` re-patching.
    """
    eos_id = int(tokenizer.eos_id)
    work_toks = [list(s) for s in prompt_seqs]
    work_pl = [list(p) for p in prompt_patches]
    gen_ids: list[list[int]] = [[] for _ in prompt_seqs]
    finished = [False] * len(prompt_seqs)

    for _ in range(max_new_bytes):
        active = [bi for bi, done in enumerate(finished) if not done]
        if not active:
            break

        tokens, valid, pl, last_pos = _pack_blt_work_batch(
            [work_toks[bi] for bi in active],
            [work_pl[bi] for bi in active],
            eos_id,
            dev,
        )
        with torch.no_grad():
            if hook is not None:
                hook.valid_mask = valid
                if hasattr(hook, "patch_lengths"):
                    hook.patch_lengths = pl
            logits = model(tokens, patch_lengths=pl)
            ar = torch.arange(len(active), device=logits.device)
            next_ids = logits[ar, last_pos.to(logits.device)].argmax(dim=-1).cpu().tolist()

        for ai, bi in enumerate(active):
            nxt = int(next_ids[ai])
            work_toks[bi].append(nxt)
            gen_ids[bi].append(nxt)

            if nxt == eos_id:
                finished[bi] = True
                continue
            dec = tokenizer.decode(gen_ids[bi])
            if "\n" in dec.lstrip():
                finished[bi] = True
                continue

            row_tok = torch.tensor([work_toks[bi]], dtype=torch.long, device=dev)
            with torch.no_grad():
                pl_row, _ = patcher.patch(row_tok, include_next_token=True)
            work_pl[bi] = [int(v) for v in pl_row[0].cpu().tolist() if int(v) > 0]

    return [tokenizer.decode(g).strip() for g in gen_ids]


def _summarize_blt_popqa(generations: list[str], rows: list[dict], elapsed: float, hook) -> dict:
    """
    Compute strict alias EM, GateRQ first-line match, and popularity-quartile summary for BLT PopQA.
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
    return {
        "strict_alias_em": float(np.mean(strict_em)),
        "gaterq_first_line": float(np.mean(first_line)),
        "strict_alias_em_unambiguous": float(np.mean([strict_em[i] for i in unamb])) if unamb else None,
        "gaterq_first_line_unambiguous": float(np.mean([first_line[i] for i in unamb])) if unamb else None,
        "by_popularity_quartile": by_q,
        "n_items": len(rows),
        "elapsed_seconds": float(elapsed),
        "per_item_strict_em": strict_em,
        "per_item_first_line": first_line,
        "generations": generations,
        "realized_lookup_rate": float(hook.realized_lookup_rate()) if hook is not None else 1.0,
    }


def score_blt_popqa(
    model,
    tokenizer,
    patcher,
    blt_mod,
    hook,
    demos: list[dict],
    rows: list[dict],
    batch_size: int = 4,
    max_new_bytes: int = 48,
    max_prompt_bytes: int = 24576,
    max_batch_bytes: int = 16384,
    prompt_patch_cache: dict | None = None,
) -> dict:
    """
    Evaluate 15-shot PopQA on BLT via exact stepwise `patcher.patch` greedy byte decode with dual EM and quartiles.
    """
    dev = blt_compute_device(model)
    orig_fn = blt_mod.compute_hash_embeddings

    demo_block = "\n\n".join(f"Q: {d['question']}\nA: {d['possible_answers'][0]}" for d in demos)
    encoded = [tokenizer.encode(f"{demo_block}\n\nQ: {r['question']}\nA:", add_bos=True, add_eos=False) for r in rows]
    max_p = max(len(s) for s in encoded)
    assert max_p + max_new_bytes <= max_prompt_bytes, f"BLT PopQA prompt {max_p}+{max_new_bytes} > {max_prompt_bytes}"

    prompt_patches = _precompute_single_row_patches(encoded, patcher, dev, prompt_patch_cache, "popqa_prompt")
    if hook is not None:
        hook.reset_stats()
        blt_mod.compute_hash_embeddings = hook

    t0 = time.time()
    batches = _adaptive_byte_batches([len(s) for s in encoded], max_batch=batch_size, max_batch_bytes=max_batch_bytes)
    generations = [""] * len(rows)
    try:
        for idxs in batches:
            decoded = _decode_blt_popqa_batch(
                model, tokenizer, patcher, hook,
                [encoded[i] for i in idxs], [prompt_patches[i] for i in idxs], max_new_bytes, dev,
            )
            for orig_i, txt in zip(idxs, decoded):
                generations[orig_i] = txt
    finally:
        if hook is not None:
            blt_mod.compute_hash_embeddings = orig_fn

    out = _summarize_blt_popqa(generations, rows, time.time() - t0, hook)
    out["n_items_over_4096_patches"] = int(sum(1 for pl in prompt_patches if len(pl) > 4096))
    return out


def _score_blt_few_nerd(
    extracted: dict,
    rows: list[dict],
    stages: tuple[str, ...],
) -> dict:
    """
    Score Few-NERD entity geometry across BLT stages prohibiting same-sentence neighbors.
    """
    labels = np.asarray([int(r["coarse_id"]) for r in rows], dtype=np.int64)
    sent_ids = np.asarray([r["sentence_id"] for r in rows])
    same_sent = sent_ids[:, None] == sent_ids[None, :]
    n_splits = min(5, len(set(sent_ids.tolist())))

    out: dict = {"realized_lookup_rate": float(extracted["span_rate"].mean()), "pools": {}}
    for pool_name in ("final", "mean"):
        out["pools"][pool_name] = {}
        for stage in stages:
            emb = _l2_normalize(extracted[pool_name][stage])
            sim = emb @ emb.T
            sim[same_sent] = -np.inf
            knn1 = (labels[np.argmax(sim, axis=1)] == labels).astype(np.int64)
            k_eff = min(5, max(1, emb.shape[0] - 1))
            knn5 = (labels[np.argpartition(-sim, kth=k_eff - 1, axis=1)[:, :k_eff]] == labels[:, None]).mean(axis=1)

            probe_hits = np.zeros(len(rows), dtype=np.int64)
            for tr, va in GroupKFold(n_splits=n_splits).split(emb, labels, groups=sent_ids):
                mu = emb[tr].mean(axis=0, keepdims=True)
                sd = emb[tr].std(axis=0, keepdims=True) + 1e-6
                clf = LogisticRegression(max_iter=2000, C=1.0).fit((emb[tr] - mu) / sd, labels[tr])
                probe_hits[va] = (clf.predict((emb[va] - mu) / sd) == labels[va]).astype(np.int64)

            sil = float(silhouette_score(emb, labels, metric="cosine")) if len(np.unique(labels)) >= 2 else None
            out["pools"][pool_name][stage] = {
                "knn1_purity": float(knn1.mean()),
                "knn5_purity": float(knn5.mean()),
                "probe_acc": float(probe_hits.mean()),
                "silhouette_cosine": sil,
                "per_item_knn1": knn1.tolist(),
                "per_item_probe": probe_hits.tolist(),
            }
    return out


def _score_blt_wic(
    tr_ext: dict,
    va_ext: dict,
    train_rows: list[dict],
    val_rows: list[dict],
    stages: tuple[str, ...],
) -> dict:
    """
    Score WiC unsupervised cosine AUROC and `train -> val` pair probe across BLT stages.
    """
    y_tr = np.asarray([int(r["label"]) for r in train_rows], dtype=np.int64)
    y_va = np.asarray([int(r["label"]) for r in val_rows], dtype=np.int64)

    out: dict = {"realized_lookup_rate": float(va_ext["span_rate"].mean()), "layers": {}}
    for stage in stages:
        tr_h = _l2_normalize(tr_ext["mean"][stage])
        va_h = _l2_normalize(va_ext["mean"][stage])
        cos_va = np.sum(va_h[0::2] * va_h[1::2], axis=-1)

        x_tr = np.concatenate([np.abs(tr_h[0::2] - tr_h[1::2]), tr_h[0::2] * tr_h[1::2]], axis=-1)
        x_va = np.concatenate([np.abs(va_h[0::2] - va_h[1::2]), va_h[0::2] * va_h[1::2]], axis=-1)
        mu = x_tr.mean(axis=0, keepdims=True)
        sd = x_tr.std(axis=0, keepdims=True) + 1e-6
        clf = LogisticRegression(max_iter=2000, C=1.0).fit((x_tr - mu) / sd, y_tr)
        hits = (clf.predict((x_va - mu) / sd) == y_va).astype(np.int64)

        out["layers"][stage] = {
            "unsupervised_cos_auroc": float(roc_auc_score(y_va, cos_va)),
            "intra_sense_cos": float(cos_va[y_va == 1].mean()),
            "inter_sense_cos": float(cos_va[y_va == 0].mean()),
            "sense_margin": float(cos_va[y_va == 1].mean() - cos_va[y_va == 0].mean()),
            "train_to_val_probe_acc": float(hits.mean()),
            "per_item_cos": [float(c) for c in cos_va.tolist()],
            "per_item_probe_correct": hits.tolist(),
        }
    return out


def _score_blt_flores(
    by_lang: dict[str, dict],
    stages: tuple[str, ...],
    ref_flores: dict[str, dict[str, np.ndarray]] | None = None,
) -> tuple[dict, dict[str, dict[str, np.ndarray]]]:
    """
    Score multi-script FLORES+ retrieval R@1, Mutual k-NN@10, language-island Silhouette, and optional CKA.
    """
    rates = {lang: float(ext["span_rate"].mean()) for lang, ext in by_lang.items()}
    mean_mats = {lang: {s: ext["mean"][s].astype(np.float32) for s in stages} for lang, ext in by_lang.items()}

    out: dict = {"lookup_rate_by_lang": rates, "pairs": {}}
    if ref_flores is not None:
        out["cka_vs_on"] = {
            lang: {s: linear_cka(mean_mats[lang][s], ref_flores[lang][s]) for s in stages}
            for lang in mean_mats
            if lang in ref_flores
        }

    for tgt in by_lang:
        if tgt == "eng_Latn":
            continue
        pair_name = f"eng_Latn__{tgt}"
        out["pairs"][pair_name] = {}
        for stage in stages:
            en = _l2_normalize(mean_mats["eng_Latn"][stage])
            tg = _l2_normalize(mean_mats[tgt][stage])
            n, ar = en.shape[0], np.arange(en.shape[0])
            sim = en @ tg.T
            fwd = (np.argmax(sim, axis=1) == ar).astype(np.float64)
            bwd = (np.argmax(sim.T, axis=1) == ar).astype(np.float64)
            sym = 0.5 * (fwd + bwd)

            en_c = _l2_normalize(en - en.mean(axis=0, keepdims=True))
            tg_c = _l2_normalize(tg - tg.mean(axis=0, keepdims=True))
            s_en, s_tg = en_c @ en_c.T, tg_c @ tg_c.T
            np.fill_diagonal(s_en, -np.inf)
            np.fill_diagonal(s_tg, -np.inf)
            k = min(10, max(1, n - 1))
            kn_en = np.argpartition(-s_en, kth=k - 1, axis=1)[:, :k]
            kn_tg = np.argpartition(-s_tg, kth=k - 1, axis=1)[:, :k]
            mknn = [len(set(kn_en[i]).intersection(kn_tg[i])) / k for i in range(n)]

            joint = np.concatenate([en, tg], axis=0)
            lang_y = np.concatenate([np.zeros(n, dtype=np.int64), np.ones(n, dtype=np.int64)])
            out["pairs"][pair_name][stage] = {
                "raw_r1_fwd": float(fwd.mean()),
                "raw_r1_bwd": float(bwd.mean()),
                "raw_r1_sym": float(sym.mean()),
                "mutual_knn_10": float(np.mean(mknn)),
                "language_island_silhouette": float(silhouette_score(joint, lang_y, metric="cosine")),
                "per_item_raw_r1": [float(x) for x in sym.tolist()],
                "per_item_mknn": [float(x) for x in mknn],
            }
    return out, mean_mats


def _score_blt_paws_train_val(
    tr_ext: dict,
    va_ext: dict,
    train_rows: list[dict],
    val_rows: list[dict],
    stages: tuple[str, ...],
) -> dict:
    """
    Fit leak-free L2 logistic probe on `[|u - v|, u * v]` standardized on PAWS `train` and scored on `validation`.
    """
    y_tr = np.asarray([int(r["label"]) for r in train_rows], dtype=np.int64)
    y_va = np.asarray([int(r["label"]) for r in val_rows], dtype=np.int64)

    out: dict = {"realized_lookup_rate": float(va_ext["span_rate"].mean()), "layers": {}}
    for stage in stages:
        tr_h = _l2_normalize(tr_ext["mean"][stage])
        va_h = _l2_normalize(va_ext["mean"][stage])
        x_tr = np.concatenate([np.abs(tr_h[0::2] - tr_h[1::2]), tr_h[0::2] * tr_h[1::2]], axis=-1)
        x_va = np.concatenate([np.abs(va_h[0::2] - va_h[1::2]), va_h[0::2] * va_h[1::2]], axis=-1)
        mu = x_tr.mean(axis=0, keepdims=True)
        sd = x_tr.std(axis=0, keepdims=True) + 1e-6
        clf = LogisticRegression(max_iter=2000, C=1.0).fit((x_tr - mu) / sd, y_tr)
        hits = (clf.predict((x_va - mu) / sd) == y_va).astype(np.int64)
        out["layers"][stage] = {
            "probe_acc": float(hits.mean()),
            "per_item_correct": hits.tolist(),
        }
    return out


def _extract_blt_repr_streams(
    few_nerd_rows: list[dict],
    wic_train: list[dict],
    wic_val: list[dict],
    flores_by_lang: dict[str, list[str]],
    paws_train: list[dict] | None,
    paws_val: list[dict] | None,
    ext_kw: dict,
) -> tuple[dict, dict, dict, dict[str, dict], dict | None, dict | None]:
    """
    Extract multi-stage BLT hidden states for Few-NERD, WiC, FLORES+, and optional PAWS `train -> val`.
    """
    fn_ext = extract_blt_stream(
        [r["text"] for r in few_nerd_rows],
        [[(int(r["char_start"]), int(r["char_end"]))] for r in few_nerd_rows],
        [r["sentence_id"] for r in few_nerd_rows],
        **ext_kw,
    )
    wic_tr_ext = extract_blt_stream(
        [s for r in wic_train for s in (r["sentence1"], r["sentence2"])],
        [sp for r in wic_train for sp in ([(r["start1"], r["end1"])], [(r["start2"], r["end2"])])],
        [r["cluster_id"] for r in wic_train for _ in range(2)],
        **ext_kw,
    )
    wic_va_ext = extract_blt_stream(
        [s for r in wic_val for s in (r["sentence1"], r["sentence2"])],
        [sp for r in wic_val for sp in ([(r["start1"], r["end1"])], [(r["start2"], r["end2"])])],
        [r["cluster_id"] for r in wic_val for _ in range(2)],
        **ext_kw,
    )
    flores_ext = {
        lang: extract_blt_stream(texts, [None] * len(texts), [f"fl_{i}" for i in range(len(texts))], **ext_kw)
        for lang, texts in flores_by_lang.items()
    }
    paws_tr_ext = (
        extract_blt_stream(
            [s for r in paws_train for s in (r["sentence1"], r["sentence2"])],
            [None] * (2 * len(paws_train)),
            [r["item_id"] for r in paws_train for _ in range(2)],
            **ext_kw,
        )
        if paws_train
        else None
    )
    paws_va_ext = (
        extract_blt_stream(
            [s for r in paws_val for s in (r["sentence1"], r["sentence2"])],
            [None] * (2 * len(paws_val)),
            [r["item_id"] for r in paws_val for _ in range(2)],
            **ext_kw,
        )
        if paws_val
        else None
    )
    return fn_ext, wic_tr_ext, wic_va_ext, flores_ext, paws_tr_ext, paws_va_ext


def score_blt_repr_suite(
    model,
    tokenizer,
    patcher,
    blt_mod,
    hook,
    *,
    is_off: bool,
    few_nerd_rows: list[dict],
    wic_train: list[dict],
    wic_val: list[dict],
    flores_by_lang: dict[str, list[str]],
    paws_train: list[dict] | None = None,
    paws_val: list[dict] | None = None,
    stages: tuple[str, ...] = BLT_REPR_STAGES,
    batch_size: int = 16,
    max_bytes: int = 2048,
    dev: torch.device | None = None,
    patch_cache: dict | None = None,
    ref_flores: dict[str, dict[str, np.ndarray]] | None = None,
    isolated_patching: bool = True,
    prefix_causal_spans: bool = True,
) -> tuple[dict, dict[str, dict[str, np.ndarray]]]:
    """
    Extract multi-stage BLT representations and score Few-NERD, WiC, FLORES+, and optional leak-free PAWS.
    """
    run_dev = dev if dev is not None else blt_compute_device(model)
    orig_fn = blt_mod.compute_hash_embeddings
    collector = BLTFormMeaningCollector(model)
    if hook is not None:
        hook.reset_stats()
        blt_mod.compute_hash_embeddings = hook

    ext_kw = {
        "model": model, "tokenizer": tokenizer, "patcher": patcher, "collector": collector,
        "batch_size": batch_size, "max_bytes": max_bytes, "dev": run_dev,
        "hook": hook, "is_off": is_off, "patch_cache": patch_cache,
        "isolated_patching": isolated_patching,
        "prefix_causal_spans": prefix_causal_spans,
    }
    try:
        fn_ext, wic_tr_ext, wic_va_ext, flores_ext, paws_tr_ext, paws_va_ext = _extract_blt_repr_streams(
            few_nerd_rows, wic_train, wic_val, flores_by_lang, paws_train, paws_val, ext_kw,
        )
    finally:
        collector.close()
        if hook is not None:
            blt_mod.compute_hash_embeddings = orig_fn

    flores_res, flores_mats = _score_blt_flores(flores_ext, stages, ref_flores=ref_flores)
    has_paws = paws_tr_ext is not None and paws_va_ext is not None and paws_train and paws_val
    return {
        "few_nerd": _score_blt_few_nerd(fn_ext, few_nerd_rows, stages),
        "wic": _score_blt_wic(wic_tr_ext, wic_va_ext, wic_train, wic_val, stages),
        "flores": flores_res,
        "paws": _score_blt_paws_train_val(paws_tr_ext, paws_va_ext, paws_train, paws_val, stages) if has_paws else None,
    }, flores_mats
