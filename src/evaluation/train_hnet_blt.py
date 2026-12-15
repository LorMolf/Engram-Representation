"""
End-to-end unsupervised official `goombalab/hnet` dynamic chunking (BRM) training for Meta BLT-1B / BLT-7B.

Uses verbatim `RoutingModule`, `ChunkLayer`, `DeChunkLayer`, `ste_func`, and `load_balancing_loss`
from `third_party/hnet` coupled directly to `facebook/blt-1b`'s 6 byte hash n-gram tables
(`n=3..8`, 3.07B params) with 100% of BLT transformer and table weights frozen. Trains strictly
unsupervised on raw unlabeled UTF-8 text using exact H-Net paper loss:
    L = L_LM(next-byte CE) + alpha_ratio * load_balancing_loss(router_output, N)
with native `p_t > 0.5` boundaries and optional n-gram order pruning (`n <= 6`).

Usage:
    python -m evaluation.train_hnet_blt \
        --model-id facebook/blt-1b \
        --data-dir .cache/data \
        --out-dir .cache/runs/blt_1b_hnet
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
import torch.nn as nn
import torch.nn.functional as F

from data.eval_splits import (
    DEFAULT_DOMAIN_DOCS,
    DEFAULT_HELLASWAG_ROWS,
    DEFAULT_MC_ROWS,
    DEFAULT_POPQA_ROWS,
    DEFAULT_XWINOGRAD_ROWS,
    build_multilingual_train_corpora,
    load_unified_eval_data,
)
from evaluation.audit_blt_engram import (
    BLT_EVAL_MAX_BYTES,
    BLT_FIVE_TASK_KEYS,
    BLT_SIX_TASK_KEYS,
    _encode_byte_batch,
    load_blt_model,
)
from evaluation.qwen4_router_ops import quantize_engram_rows
from evaluation.train_hnet_engram import (
    _attach_val_summary,
    _fixed_stride_routing_output,
    _maybe_trigger_decay,
    _record_val_check,
    _should_eval_step,
    _split_train_val_items,
    _summarize_train_history,
    mirror_output_dir,
)
from memory.official_hnet import (
    ChunkLayer,
    ConvergenceWSDScheduler,
    DualRateController,
    HNET_RATIO_LOSS_ALPHA,
    RoutingModule,
    RoutingModuleOutput,
    build_hnet_param_groups,
    make_official_dechunk_layer,
    official_load_balancing_loss,
    select_rate_feasible_checkpoint,
    ste_func,
)


# Maximum UTF-8 bytes per unlabeled training sequence for BLT (matched to BLT_EVAL_MAX_BYTES = 512).
BLT_TRAIN_MAX_BYTES = 512


class OfficialHNetBLTEngram(nn.Module):
    """
    Wraps Meta BLT's 6-order byte hash n-gram tables with verbatim `goombalab/hnet`
    `RoutingModule`, `ChunkLayer`, `DeChunkLayer`, `ste_func`, and optional order pruning.
    """

    def __init__(
        self,
        d_model: int,
        bits: int = 4,
        fixed_stride: int | None = None,
        max_ngram_order: int = 8,
        byte_group_sizes: list[int] | None = None,
    ) -> None:
        """
        Instantiate official H-Net dynamic chunking layers for BLT byte embeddings.

        Args:
            d_model: BLT local encoder embedding dimension (1024 on BLT-1B).
            bits: Rowwise quantization bitwidth applied to gathered byte hash rows (`4` or `8`).
            fixed_stride: Optional deterministic stride `N` for the rate-matched control.
            max_ngram_order: Highest byte n-gram order queried (`6` prunes `n=7,8`; `8` keeps all 6 tables).
            byte_group_sizes: Optional ordered list of byte n-gram sizes matching `encoder_hash_tok_embedding`.
        """
        super().__init__()
        self.d_model = int(d_model)
        self.bits = int(bits)
        self.fixed_stride = fixed_stride
        self.max_ngram_order = int(max_ngram_order)
        self.byte_group_sizes = [int(g) for g in byte_group_sizes] if byte_group_sizes is not None else None

        self.routing_module = RoutingModule(d_model=self.d_model)
        self.chunk_layer = ChunkLayer()
        self.dechunk_layer = make_official_dechunk_layer(d_model=self.d_model, dtype=torch.float32)

    def route(self, base_emb: torch.Tensor, valid_mask: torch.Tensor) -> RoutingModuleOutput:
        """
        Compute strictly causal byte boundaries (`p_t > 0.5`) from raw byte embeddings.
        """
        if self.fixed_stride is not None:
            return _fixed_stride_routing_output(valid_mask, self.fixed_stride)
        return self.routing_module(base_emb.float(), mask=valid_mask)

    def combine_hash_tables(
        self,
        base_emb: torch.Tensor,
        hash_tables: nn.ModuleList,
        hash_ids_list: list[torch.Tensor | None],
        valid_mask: torch.Tensor,
        byte_group_sizes: list[int] | None = None,
    ) -> tuple[torch.Tensor, RoutingModuleOutput]:
        """
        Query active byte hash tables strictly at `boundary_mask` bytes and restore via `DeChunkLayer` + STE.
        """
        bpred = self.route(base_emb, valid_mask)
        sizes = byte_group_sizes if byte_group_sizes is not None else self.byte_group_sizes
        chunk_sum: torch.Tensor | None = None
        for idx, (tbl, h_ids) in enumerate(zip(hash_tables, hash_ids_list)):
            if h_ids is None:
                continue
            if sizes is not None and int(sizes[idx % len(sizes)]) > self.max_ngram_order:
                continue
            c_ids, _, _, _ = self.chunk_layer(h_ids.unsqueeze(-1), bpred.boundary_mask, mask=valid_mask)
            rows = quantize_engram_rows(tbl(c_ids.squeeze(-1)), self.bits, num_heads=1)
            chunk_sum = rows.float() if chunk_sum is None else (chunk_sum + rows.float())

        assert chunk_sum is not None, f"no active byte hash tables for max_ngram_order={self.max_ngram_order}"
        dechunked = self.dechunk_layer(chunk_sum, bpred.boundary_mask, bpred.boundary_prob, mask=valid_mask)
        ste_out = (dechunked.float() * ste_func(bpred.selected_probs.float())).to(base_emb.dtype)
        return base_emb + ste_out, bpred


def _align_valid_mask(valid_mask: torch.Tensor | None, bsz: int, seq_len: int, device: torch.device) -> torch.Tensor:
    """
    Align a boolean non-padding mask to `(bsz, seq_len)` even when BLT prepends BOE tokens.
    """
    if valid_mask is None:
        return torch.ones((bsz, seq_len), device=device, dtype=torch.bool)
    vm = valid_mask.to(device=device, dtype=torch.bool)
    if vm.shape[1] == seq_len:
        return vm
    if vm.shape[1] > seq_len:
        return vm[:, :seq_len]
    pad = torch.zeros((bsz, seq_len - vm.shape[1]), device=device, dtype=torch.bool)
    return torch.cat((vm, pad), dim=1)


class _BLTComputeHashHook:
    """
    Replaces `bytelatent.model.blt.compute_hash_embeddings` with `OfficialHNetBLTEngram` during a run.
    """

    def __init__(self, module: OfficialHNetBLTEngram, hash_fn) -> None:
        self.module = module
        self.hash_fn = hash_fn
        self.valid_mask: torch.Tensor | None = None
        self.last_routing_output: RoutingModuleOutput | None = None
        self.last_valid_mask: torch.Tensor | None = None
        self.active_tables = 0
        self.total_tables = 0
        self.hits = 0
        self.total = 0

    def reset_stats(self) -> None:
        self.hits = 0
        self.total = 0

    def realized_lookup_rate(self) -> float:
        return self.hits / max(self.total, 1)

    def __call__(
        self,
        local_encoder_tokens: torch.Tensor,
        local_encoder,
        encoder_hash_tok_embedding: nn.ModuleList,
        encoder_hash_byte_group_nb_functions: int,
        encoder_hash_byte_group_size: list,
        encoder_hash_byte_group_vocab: int,
    ) -> torch.Tensor:
        base_emb = local_encoder.tok_embeddings(local_encoder_tokens)
        vm = _align_valid_mask(
            self.valid_mask,
            local_encoder_tokens.shape[0],
            local_encoder_tokens.shape[1],
            local_encoder_tokens.device,
        )
        sizes = [int(g) for g in encoder_hash_byte_group_size]
        hash_ids_list: list[torch.Tensor | None] = []
        active = 0
        for f_nb in range(encoder_hash_byte_group_nb_functions):
            for g_size in sizes:
                if g_size > self.module.max_ngram_order:
                    hash_ids_list.append(None)
                else:
                    hash_ids_list.append(
                        self.hash_fn(
                            local_encoder_tokens,
                            g_size,
                            hash_func_nb=f_nb,
                            max_hash=encoder_hash_byte_group_vocab,
                        )
                    )
                    active += 1

        combined, bpred = self.module.combine_hash_tables(
            base_emb,
            encoder_hash_tok_embedding,
            hash_ids_list,
            vm,
            byte_group_sizes=sizes,
        )
        self.last_routing_output = bpred
        self.last_valid_mask = vm
        self.active_tables = active
        self.total_tables = len(encoder_hash_tok_embedding)
        self.hits += int(bpred.boundary_mask.sum().item())
        self.total += int(vm.sum().item())
        return combined


def _eval_blt_val_lm(
    model: nn.Module,
    tokenizer,
    patcher,
    hook: _BLTComputeHashHook,
    val_texts: list[str],
    batch_size: int,
    max_bytes: int,
    dev: torch.device,
) -> tuple[float, float]:
    """
    Compute mean next-byte CE loss and realized lookup rate on the held-out 10% validation split.
    """
    was_training = hook.module.training
    hook.module.eval()
    losses, hits, total = [], 0, 0
    with torch.no_grad():
        for start in range(0, len(val_texts), batch_size):
            tokens, valid, _ = _encode_byte_batch(tokenizer, val_texts[start : start + batch_size], max_bytes, dev)
            patch_lengths, _ = patcher.patch(tokens, include_next_token=True)
            hook.valid_mask = valid
            logits = model(tokens, patch_lengths=patch_lengths)
            targets = tokens[:, 1:].masked_fill(~valid[:, 1:], -100)
            loss = F.cross_entropy(logits[:, :-1].float().reshape(-1, logits.shape[-1]), targets.reshape(-1), ignore_index=-100)
            losses.append(float(loss.item()))
            assert hook.last_routing_output is not None and hook.last_valid_mask is not None
            hits += int(hook.last_routing_output.boundary_mask[hook.last_valid_mask].sum().item())
            total += int(hook.last_valid_mask.sum().item())
    if was_training:
        hook.module.train()
    return float(np.mean(losses)), float(hits / max(total, 1))


def _blt_accum_step(
    model: nn.Module,
    tokenizer,
    patcher,
    hook: _BLTComputeHashHook,
    train_texts: list[str],
    step: int,
    batch_size: int,
    grad_accum: int,
    compression_ratio: float,
    alpha: float,
    max_bytes: int,
    dev: torch.device,
) -> tuple[float, float, float]:
    """
    Execute one gradient-accumulated BLT LM + `load_balancing_loss` backward pass.
    """
    n_batches = max(1, (len(train_texts) + batch_size - 1) // batch_size)
    lm_sum, ratio_sum, rate_sum = 0.0, 0.0, 0.0
    for micro in range(grad_accum):
        idx = (step * grad_accum + micro) % n_batches
        tokens, valid, _ = _encode_byte_batch(tokenizer, train_texts[idx * batch_size : (idx + 1) * batch_size], max_bytes, dev)
        with torch.no_grad():
            patch_lengths, _ = patcher.patch(tokens, include_next_token=True)
        hook.valid_mask = valid
        logits = model(tokens, patch_lengths=patch_lengths)
        targets = tokens[:, 1:].masked_fill(~valid[:, 1:], -100)
        lm_loss = F.cross_entropy(logits[:, :-1].float().reshape(-1, logits.shape[-1]), targets.reshape(-1), ignore_index=-100)
        assert hook.last_routing_output is not None and hook.last_valid_mask is not None
        ratio_loss = official_load_balancing_loss(hook.last_routing_output, hook.last_valid_mask, compression_ratio)
        ((lm_loss + alpha * ratio_loss.to(lm_loss.device)) / float(grad_accum)).backward()
        lm_sum += float(lm_loss.item())
        ratio_sum += float(ratio_loss.item())
        rate_sum += float(hook.last_routing_output.boundary_mask[hook.last_valid_mask].float().mean().item())
    return lm_sum / grad_accum, ratio_sum / grad_accum, rate_sum / grad_accum


def _run_blt_train_loop(
    model: nn.Module,
    tokenizer,
    patcher,
    hook: _BLTComputeHashHook,
    tr_texts: list[str],
    val_texts: list[str],
    trainable: list[nn.Parameter],
    opt: torch.optim.Optimizer,
    sched: ConvergenceWSDScheduler,
    dual: DualRateController,
    compression_ratio: float,
    steps: int,
    batch_size: int,
    eval_batch_size: int,
    grad_accum: int,
    max_bytes: int,
    eval_every: int,
    patience: int,
    dev: torch.device,
) -> tuple[list[float], list[float], list[float], list[dict], int]:
    """
    Run convergence-triggered WSD + deadband primal-dual steps on BLT with a full cosine decay tail.
    """
    lm_hist, ratio_hist, rate_hist, val_records = [], [], [], []
    best_feasible, stagnant, stopped_step = float("inf"), 0, 0
    for step in range(steps):
        sched.step(step)
        if sched.in_decay(step):
            dual.freeze()
        opt.zero_grad(set_to_none=True)
        lm_v, rat_v, rate = _blt_accum_step(
            model, tokenizer, patcher, hook, tr_texts, step, batch_size, grad_accum, compression_ratio, dual.alpha, max_bytes, dev,
        )
        torch.nn.utils.clip_grad_norm_(trainable, 1.0)
        opt.step()
        dual.update(step, rate)
        lm_hist.append(lm_v)
        ratio_hist.append(rat_v)
        rate_hist.append(rate)
        stopped_step = step + 1

        if _should_eval_step(step, sched, eval_every):
            v_loss, v_rate = _eval_blt_val_lm(model, tokenizer, patcher, hook, val_texts, eval_batch_size, max_bytes, dev)
            snap = {k: v.detach().cpu().clone() for k, v in hook.module.routing_module.state_dict().items()}
            best_feasible, stagnant = _record_val_check(
                val_records, step, v_loss, v_rate, dual.alpha, snap, dual.target_rate, best_feasible, stagnant,
            )
            _maybe_trigger_decay("blt-brm", step, v_loss, v_rate, best_feasible, stagnant, patience, sched, dual)
        if sched.is_finished(step + 1):
            break
    return lm_hist, ratio_hist, rate_hist, val_records, stopped_step


def train_official_hnet_blt_lm(
    model: nn.Module,
    tokenizer,
    patcher,
    blt_mod,
    module: OfficialHNetBLTEngram,
    train_texts: list[str],
    compression_ratio: float,
    steps: int = 5000,
    batch_size: int = 4,
    lr: float = 1e-3,
    ratio_alpha: float = HNET_RATIO_LOSS_ALPHA,
    max_bytes: int = BLT_TRAIN_MAX_BYTES,
    grad_accum: int = 2,
    eval_batch_size: int = 16,
    warmup_steps: int = 60,
    decay_steps: int = 200,
    patience: int = 6,
    eval_every: int = 50,
) -> dict[str, object]:
    """
    Train verbatim official `RoutingModule` on frozen BLT-1B/7B via next-byte CE + `load_balancing_loss`
    with convergence-triggered WSD, `AdamW(beta2=0.95)`, deadband dual control, and 10% val checkpointing.
    """
    model.requires_grad_(False)
    module.routing_module.requires_grad_(True)
    groups, trainable = build_hnet_param_groups(module.routing_module, [], base_lr=lr, router_lr_mult=1.0, weight_decay=0.01)
    opt = torch.optim.AdamW(groups, betas=(0.9, 0.95), eps=1e-8)
    eff_warmup = min(warmup_steps, max(1, steps // 10)) if steps >= 10 else 0
    eff_decay = min(decay_steps, max(1, steps // 4))
    eff_eval = min(eval_every, max(1, steps // 2))
    sched = ConvergenceWSDScheduler(opt, max_steps=steps, warmup_steps=eff_warmup, decay_steps=eff_decay)
    dual = DualRateController(1.0 / float(compression_ratio), ratio_alpha, total_steps=steps, warmup_steps=eff_warmup)

    tr_texts, val_texts = _split_train_val_items(train_texts, val_frac=0.10)
    dev, orig_fn = next(model.parameters()).device, blt_mod.compute_hash_embeddings
    hook = _BLTComputeHashHook(module, blt_mod.byte_group_hash_function)
    blt_mod.compute_hash_embeddings = hook
    module.train()
    lm_hist, ratio_hist, rate_hist, val_records, stopped_step = _run_blt_train_loop(
        model, tokenizer, patcher, hook, tr_texts, val_texts, trainable, opt, sched, dual,
        compression_ratio, steps, batch_size, eval_batch_size, grad_accum, max_bytes, eff_eval, patience, dev,
    )

    best = select_rate_feasible_checkpoint(val_records, target_rate=dual.target_rate, tol=0.03)
    module.routing_module.load_state_dict({k: v.to(dev) for k, v in best["state"].items()})
    blt_mod.compute_hash_embeddings = orig_fn
    module.eval()
    stats = _summarize_train_history("lm", "lm_loss", "router", compression_ratio, trainable, lm_hist, ratio_hist, rate_hist)
    stats["ratio_alpha"] = float(ratio_alpha)
    stats["max_ngram_order"] = int(module.max_ngram_order)
    return _attach_val_summary(stats, best, val_records, dual.alpha, sched.decay_start_step, stopped_step)


def _eval_blt_domain_bpb(
    model,
    tokenizer,
    patcher,
    blt_mod,
    hook: _BLTComputeHashHook | None,
    texts: list[str],
    batch_size: int,
    max_bytes: int = BLT_EVAL_MAX_BYTES,
) -> dict[str, float | int]:
    """
    Evaluate exact UTF-8 BPB and padding-aware lookup rate on BLT with or without an official H-Net hook.
    """
    dev = next(model.parameters()).device
    orig_fn = blt_mod.compute_hash_embeddings
    if hook is not None:
        hook.reset_stats()
        blt_mod.compute_hash_embeddings = hook

    tot_nats, tot_bytes = 0.0, 0
    for start in range(0, len(texts), batch_size):
        tokens, valid, b_cnt = _encode_byte_batch(tokenizer, texts[start : start + batch_size], max_bytes, dev)
        with torch.no_grad():
            patch_lengths, _ = patcher.patch(tokens, include_next_token=True)
            if hook is not None:
                hook.valid_mask = valid
            logits = model(tokens, patch_lengths=patch_lengths)
        targets, v_pred = tokens[:, 1:], valid[:, 1:]
        for row in range(tokens.shape[0]):
            if v_pred[row].any():
                tot_nats += float(F.cross_entropy(logits[row, :-1][v_pred[row]].float(), targets[row][v_pred[row]], reduction="sum").item())
        tot_bytes += b_cnt

    if hook is not None:
        blt_mod.compute_hash_embeddings = orig_fn
    total_tbls = len(model.encoder_hash_tok_embedding)
    active_tbls = hook.active_tables if hook is not None else total_tbls
    return {
        "bpb": (tot_nats / math.log(2.0)) / max(tot_bytes, 1),
        "utf8_bytes": tot_bytes,
        "realized_lookup_rate": hook.realized_lookup_rate() if hook is not None else 1.0,
        "active_tables": int(active_tbls),
        "total_tables": int(total_tbls),
    }


def _eval_blt_popqa(
    model,
    tokenizer,
    patcher,
    blt_mod,
    hook: _BLTComputeHashHook | None,
    popqa_rows: list[dict],
    batch_size: int,
    max_bytes: int = BLT_EVAL_MAX_BYTES,
) -> dict[str, float]:
    """
    Score gold-answer UTF-8 BPB on PopQA stratified into rare vs. popular halves for BLT.
    """
    dev = next(model.parameters()).device
    orig_fn = blt_mod.compute_hash_embeddings
    if hook is not None:
        hook.reset_stats()
        blt_mod.compute_hash_embeddings = hook

    texts, p_lens, spops = [], [], []
    for row in popqa_rows:
        ans = json.loads(row["possible_answers"]) if isinstance(row["possible_answers"], str) else row["possible_answers"]
        prompt = f"Question: {row['question']}\nAnswer:"
        texts.append(f"{prompt} {ans[0]}")
        p_lens.append(len(tokenizer.encode(prompt, add_bos=True, add_eos=False)))
        spops.append(int(row["s_pop"]))

    per_bpb = []
    for start in range(0, len(texts), batch_size):
        chunk, pl_c = texts[start : start + batch_size], p_lens[start : start + batch_size]
        tokens, valid, _ = _encode_byte_batch(tokenizer, chunk, max_bytes, dev)
        with torch.no_grad():
            patch_lengths, _ = patcher.patch(tokens, include_next_token=True)
            if hook is not None:
                hook.valid_mask = valid
            logits = model(tokens, patch_lengths=patch_lengths)
        for i in range(len(chunk)):
            m = valid[i, 1:].clone()
            m[: max(pl_c[i] - 1, 0)] = False
            if m.any():
                loss_sum = float(F.cross_entropy(logits[i, :-1][m].float(), tokens[i, 1:][m], reduction="sum").item())
                per_bpb.append((loss_sum / math.log(2.0)) / int(m.sum().item()))
            else:
                per_bpb.append(float("nan"))

    if hook is not None:
        blt_mod.compute_hash_embeddings = orig_fn
    arr, sp = np.array(per_bpb, dtype=np.float64), np.array(spops, dtype=np.float64)
    med = float(np.median(sp))
    return {
        "all_bpb": float(np.nanmean(arr)),
        "rare_bpb": float(np.nanmean(arr[sp <= med])),
        "popular_bpb": float(np.nanmean(arr[sp > med])),
        "realized_lookup_rate": hook.realized_lookup_rate() if hook is not None else 1.0,
    }


def _score_blt_continuations(
    model,
    tokenizer,
    patcher,
    blt_mod,
    hook: _BLTComputeHashHook | None,
    prompts: list[str],
    continuations: list[str],
    batch_size: int,
    max_bytes: int = BLT_EVAL_MAX_BYTES,
) -> list[float]:
    """
    Compute length-sorted batched byte-normalized continuation BPB on BLT.
    """
    dev, orig_fn = next(model.parameters()).device, blt_mod.compute_hash_embeddings
    if hook is not None:
        hook.reset_stats()
        blt_mod.compute_hash_embeddings = hook

    fulls = [f"{p} {c}" if p else c for p, c in zip(prompts, continuations)]
    p_lens = [len(tokenizer.encode(p, add_bos=True, add_eos=False)) if p else 1 for p in prompts]
    order = sorted(range(len(fulls)), key=lambda idx: len(fulls[idx]))
    scores = [0.0] * len(fulls)

    for start in range(0, len(order), batch_size):
        b_idx = order[start : start + batch_size]
        chunk = [fulls[j] for j in b_idx]
        pl = [p_lens[j] for j in b_idx]
        tokens, valid, _ = _encode_byte_batch(tokenizer, chunk, max_bytes, dev)
        with torch.no_grad():
            patch_lengths, _ = patcher.patch(tokens, include_next_token=True)
            if hook is not None:
                hook.valid_mask = valid
            logits = model(tokens, patch_lengths=patch_lengths)
        for i, orig_idx in enumerate(b_idx):
            cm = valid[i, 1:].clone()
            cm[: max(pl[i] - 1, 0)] = False
            m_use = cm if cm.any() else valid[i, 1:]
            nll = float(F.cross_entropy(logits[i, :-1][m_use].float(), tokens[i, 1:][m_use], reduction="sum").item())
            scores[orig_idx] = (nll / math.log(2.0)) / max(int(m_use.sum().item()), 1)

    if hook is not None:
        blt_mod.compute_hash_embeddings = orig_fn
    return scores


def _eval_blt_mc(
    model,
    tokenizer,
    patcher,
    blt_mod,
    hook: _BLTComputeHashHook | None,
    rows: list[dict],
    batch_size: int,
    pert_key: str | None = None,
) -> float:
    """
    Evaluate batched BLT byte-level multiple-choice `acc_norm` under an official H-Net hook or ON.
    """
    prompts, conts, counts, labels = [], [], [], []
    for row in rows:
        ctx = row["perturbations"][pert_key] if pert_key is not None else (row["ctx_clean"] if "ctx_clean" in row else row["ctx"])
        for end in row["endings"]:
            prompts.append(ctx)
            conts.append(end)
        counts.append(len(row["endings"]))
        labels.append(int(row["label"]))
    scores = _score_blt_continuations(model, tokenizer, patcher, blt_mod, hook, prompts, conts, batch_size)
    correct, pos = 0, 0
    for cnt, gold in zip(counts, labels):
        correct += int(int(np.argmin(scores[pos : pos + cnt])) == gold)
        pos += cnt
    return correct / max(len(rows), 1)


def _eval_blt_xwinograd(model, tokenizer, patcher, blt_mod, hook: _BLTComputeHashHook | None, rows: list[dict], batch_size: int) -> float:
    """
    Evaluate batched Chinese XWinograd pairwise accuracy on BLT under an official H-Net hook or ON.
    """
    prompts = ["" for row in rows for _ in row["sentences"]]
    conts = [sent for row in rows for sent in row["sentences"]]
    scores = _score_blt_continuations(model, tokenizer, patcher, blt_mod, hook, prompts, conts, batch_size)
    correct = sum(int(int(np.argmin(scores[2 * i : 2 * i + 2])) == int(row["label"])) for i, row in enumerate(rows))
    return correct / max(len(rows), 1)


def _eval_blt_nevir(model, tokenizer, patcher, blt_mod, hook: _BLTComputeHashHook | None, rows: list[dict], batch_size: int) -> float:
    """
    Evaluate batched NevIR paired negation retrieval accuracy on BLT.
    """
    prompts, conts = [], []
    for row in rows:
        prompts.extend([f"Document: {row['doc1'][:300]}\nQuery:", f"Document: {row['doc2'][:300]}\nQuery:"])
        conts.extend([row["q1"], row["q1"]])
        prompts.extend([f"Document: {row['doc2'][:300]}\nQuery:", f"Document: {row['doc1'][:300]}\nQuery:"])
        conts.extend([row["q2"], row["q2"]])
    scores = _score_blt_continuations(model, tokenizer, patcher, blt_mod, hook, prompts, conts, batch_size)
    correct = sum(
        int((scores[4 * i] < scores[4 * i + 1]) and (scores[4 * i + 2] < scores[4 * i + 3]))
        for i in range(len(rows))
    )
    return correct / max(len(rows), 1)


def _eval_blt_suite(
    model,
    tokenizer,
    patcher,
    blt_mod,
    hook: _BLTComputeHashHook | None,
    data: dict,
    batch_size: int,
) -> dict:
    """
    Evaluate full 4-domain byte BPB, PopQA BPB, and 6-task downstream accuracy for one BLT configuration.
    """
    domains = {
        d_name: _eval_blt_domain_bpb(model, tokenizer, patcher, blt_mod, hook, txt, batch_size)
        for d_name, txt in data["domains"].items()
    }
    popqa = _eval_blt_popqa(model, tokenizer, patcher, blt_mod, hook, data["popqa"], batch_size)
    ds = {
        "hellaswag_clean": _eval_blt_mc(model, tokenizer, patcher, blt_mod, hook, data["noisy_hellaswag"], batch_size),
        "noisy_hs_drop": _eval_blt_mc(model, tokenizer, patcher, blt_mod, hook, data["noisy_hellaswag"], batch_size, "drop"),
        "noisy_hs_antspeak": _eval_blt_mc(model, tokenizer, patcher, blt_mod, hook, data["noisy_hellaswag"], batch_size, "antspeak"),
        "arc_challenge": _eval_blt_mc(model, tokenizer, patcher, blt_mod, hook, data["arc_challenge"], batch_size),
        "xwinograd_zh": _eval_blt_xwinograd(model, tokenizer, patcher, blt_mod, hook, data["xwinograd_zh"], batch_size),
        "nevir_pairwise": _eval_blt_nevir(model, tokenizer, patcher, blt_mod, hook, data["nevir"], batch_size),
    }
    ds["mean_5task_acc"] = float(np.mean([ds[k] for k in BLT_FIVE_TASK_KEYS]))
    ds["mean_6task_acc"] = float(np.mean([ds[k] for k in BLT_SIX_TASK_KEYS]))
    return {"domain_bpb": domains, "popqa_bpb": popqa, "downstream": ds}


def _check_blt_batch_parity(model, tokenizer, patcher, blt_mod, data: dict, eval_batch_size: int) -> tuple[float, float]:
    """
    Verify batch_size=1 vs. batched continuation and domain BPB scoring agree on Meta BLT.
    """
    sample_rows = data["noisy_hellaswag"][:4]
    prompts = [row["ctx_clean"] for row in sample_rows for _ in row["endings"]]
    conts = [end for row in sample_rows for end in row["endings"]]
    s_b1 = _score_blt_continuations(model, tokenizer, patcher, blt_mod, None, prompts, conts, batch_size=1)
    s_bn = _score_blt_continuations(model, tokenizer, patcher, blt_mod, None, prompts, conts, batch_size=eval_batch_size)
    mc_max_diff = float(np.max(np.abs(np.array(s_b1) - np.array(s_bn))))

    en_b1 = _eval_blt_domain_bpb(model, tokenizer, patcher, blt_mod, None, data["domains"]["fineweb_en"][:8], batch_size=1)
    en_bn = _eval_blt_domain_bpb(model, tokenizer, patcher, blt_mod, None, data["domains"]["fineweb_en"][:8], batch_size=eval_batch_size)
    return mc_max_diff, abs(float(en_b1["bpb"]) - float(en_bn["bpb"]))


def _run_blt_smoke_check(
    model,
    tokenizer,
    patcher,
    blt_mod,
    data: dict,
    multi_texts: list[str],
    args: argparse.Namespace,
    dev: torch.device,
) -> Path:
    """
    Step 0 live check: verify batch parity, `max_ngram_order=6` gradients, and PopQA + NevIR on BLT.
    """
    mc_max_diff, bpb_diff = _check_blt_batch_parity(model, tokenizer, patcher, blt_mod, data, args.eval_batch_size)
    d_model = int(model.local_encoder.tok_embeddings.embedding_dim)
    sizes = list(model.encoder_hash_byte_group_size)
    mod = OfficialHNetBLTEngram(d_model=d_model, bits=args.bits, max_ngram_order=6, byte_group_sizes=sizes).to(dev)
    tbl_ref = model.encoder_hash_tok_embedding[0].weight[:8].detach().cpu().clone()
    train_stats = train_official_hnet_blt_lm(
        model,
        tokenizer,
        patcher,
        blt_mod,
        mod,
        multi_texts[:16],
        compression_ratio=2.0,
        steps=2,
        batch_size=min(args.batch_size, 2),
        lr=args.lr,
        ratio_alpha=0.5,
    )
    tbl_unchanged = bool(torch.equal(tbl_ref, model.encoder_hash_tok_embedding[0].weight[:8].detach().cpu()))
    hook = _BLTComputeHashHook(mod, blt_mod.byte_group_hash_function)
    payload = {
        "model_id": args.model_id,
        "batch1_vs_batchN_mc_max_abs_diff": mc_max_diff,
        "batch1_vs_batchN_en_bpb_abs_diff": bpb_diff,
        "n6_active_tables": hook.active_tables,
        "total_tables": hook.total_tables,
        "hash_table_unchanged": tbl_unchanged,
        "train_2step_stats": train_stats,
        "smoke_popqa": _eval_blt_popqa(model, tokenizer, patcher, blt_mod, hook, data["popqa"][:16], args.eval_batch_size),
        "smoke_nevir": _eval_blt_nevir(model, tokenizer, patcher, blt_mod, hook, data["nevir"][:8], args.eval_batch_size),
    }
    out_path = args.out_dir / "blt_smoke_check.json"
    out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    mirror_output_dir(out_path.parent)
    print(f"[blt-smoke] {json.dumps(payload, indent=2)}", flush=True)
    return out_path


def parse_args() -> argparse.Namespace:
    """
    Parse CLI options for end-to-end unsupervised official H-Net (BRM) training on Meta BLT-1B/7B.
    """
    parser = argparse.ArgumentParser(description="Train verbatim official H-Net unsupervised on frozen Meta BLT.")
    parser.add_argument("--model-id", default="facebook/blt-1b")
    parser.add_argument("--entropy-repo", default=None)
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--bits", type=int, default=4)
    parser.add_argument("--steps", type=int, default=5000)
    parser.add_argument("--warmup-steps", type=int, default=60)
    parser.add_argument("--decay-steps", type=int, default=200)
    parser.add_argument("--patience", type=int, default=6)
    parser.add_argument("--eval-every", type=int, default=50)
    parser.add_argument("--train-docs", type=int, default=3200)
    parser.add_argument("--schedule", choices=("full", "canonical"), default="full")
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--grad-accum", type=int, default=2)
    parser.add_argument("--eval-batch-size", type=int, default=16)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--max-domain-docs", type=int, default=DEFAULT_DOMAIN_DOCS)
    parser.add_argument("--max-popqa", type=int, default=DEFAULT_POPQA_ROWS)
    parser.add_argument("--max-mc", type=int, default=DEFAULT_MC_ROWS)
    parser.add_argument("--max-hellaswag", type=int, default=DEFAULT_HELLASWAG_ROWS)
    parser.add_argument("--max-xwinograd", type=int, default=DEFAULT_XWINOGRAD_ROWS)
    parser.add_argument("--resume", choices=("yes", "no"), default="yes")
    parser.add_argument("--smoke-only", choices=("yes", "no"), default="no")
    return parser.parse_args()


def _save_blt_progress(
    out_path: Path,
    model_id: str,
    bits: int,
    dataset_counts: dict[str, int],
    training_summary: dict,
    results: dict,
    t0: float,
) -> None:
    """
    Persist progressive BLT official H-Net (BRM) training and evaluation metrics to JSON.
    """
    payload = {
        "model_id": model_id,
        "max_bytes": BLT_EVAL_MAX_BYTES,
        "backbone_weights_trained": 0,
        "bits": bits,
        "dataset_counts": dataset_counts,
        "training_summary": training_summary,
        "results": results,
        "elapsed_seconds": time.time() - t0,
    }
    out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    mirror_output_dir(out_path.parent)


def _blt_schedule(schedule: str) -> list[tuple[str, str, float, float, int | None, int, str | None]]:
    """
    Build ordered `(name, corpus_key, N, alpha, fixed_stride, max_ngram_order, ckpt_name)` schedule.
    """
    canonical = [
        ("brm_n2_multi_int4", "multilingual", 2.0, 0.5, None, 8, "brm_n2_multi_int4.pt"),
        ("brm_n2_multi_n6_int4", "multilingual", 2.0, 0.5, None, 6, "brm_n2_multi_n6_int4.pt"),
        ("brm_n4_multi_int4", "multilingual", 4.0, 2.0, None, 8, "brm_n4_multi_int4.pt"),
    ]
    if schedule == "canonical":
        return canonical
    return canonical + [
        ("brm_n4_en_only_int4", "en", 4.0, 2.0, None, 8, "brm_n4_en_only_int4.pt"),
        ("fixed_stride_n2_ffill_int4", "none", 2.0, 0.0, 2, 8, None),
        ("fixed_stride_n4_ffill_int4", "none", 4.0, 0.0, 4, 8, None),
    ]


def _save_blt_router_ckpt(
    path: Path,
    routing_module: RoutingModule,
    name: str,
    corpus: str,
    ratio: float,
    alpha: float,
    max_order: int,
    bits: int,
) -> None:
    """
    Save a BLT BRM `RoutingModule` checkpoint with its training configuration metadata.
    """
    payload = {
        "routing_module": {k: v.detach().cpu() for k, v in routing_module.state_dict().items()},
        "metadata": {
            "name": name,
            "corpus": corpus,
            "compression_ratio": ratio,
            "ratio_alpha": alpha,
            "max_ngram_order": max_order,
            "bits": bits,
        },
    }
    torch.save(payload, path)


def _log_blt_variant(name: str, res: dict, tag: str) -> None:
    """
    Print a compact single-line summary for one evaluated BLT BRM or stride condition.
    """
    en, zh = res["domain_bpb"]["fineweb_en"], res["domain_bpb"]["chinese_zh"]
    pq, ds = res["popqa_bpb"]["all_bpb"], res["downstream"]
    print(
        f"[blt-brm] {name:28s} | rate={en['realized_lookup_rate']:.3f} ({tag}) | "
        f"EN={en['bpb']:.4f} | ZH={zh['bpb']:.4f} | PopQA={pq:.4f} | 6t={ds['mean_6task_acc']:.3f} | ARC={ds['arc_challenge']:.3f}",
        flush=True,
    )


def _run_blt_schedule_loop(
    model,
    tokenizer,
    patcher,
    blt_mod,
    data: dict,
    corpora: dict[str, list[str]],
    args: argparse.Namespace,
    dev: torch.device,
    out_path: Path,
    results: dict,
    training_summary: dict,
    t0: float,
) -> None:
    """
    Execute the ordered BLT BRM and fixed-stride schedule with checkpoint persistence and resume.
    """
    d_model = int(model.local_encoder.tok_embeddings.embedding_dim)
    sizes = list(model.encoder_hash_byte_group_size)
    for name, c_key, ratio, alpha, stride, max_order, ckpt in _blt_schedule(args.schedule):
        ckpt_ready = ckpt is None or (args.out_dir / ckpt).is_file()
        if name in results and ckpt_ready:
            print(f"[blt-brm] Skipping completed variant: {name}", flush=True)
            continue

        mod = OfficialHNetBLTEngram(
            d_model=d_model, bits=args.bits, fixed_stride=stride, max_ngram_order=max_order, byte_group_sizes=sizes,
        ).to(dev)
        if stride is None:
            training_summary[name] = train_official_hnet_blt_lm(
                model, tokenizer, patcher, blt_mod, mod, corpora[c_key], ratio,
                args.steps, args.batch_size, args.lr, alpha, BLT_TRAIN_MAX_BYTES, args.grad_accum,
                args.eval_batch_size, args.warmup_steps, args.decay_steps, args.patience, args.eval_every,
            )
            assert ckpt is not None
            _save_blt_router_ckpt(args.out_dir / ckpt, mod.routing_module, name, c_key, ratio, alpha, max_order, args.bits)
        hook = _BLTComputeHashHook(mod, blt_mod.byte_group_hash_function)
        results[name] = _eval_blt_suite(model, tokenizer, patcher, blt_mod, hook, data, args.eval_batch_size)
        en = results[name]["domain_bpb"]["fineweb_en"]
        _log_blt_variant(name, results[name], f"{en['active_tables']}/{en['total_tables']}")
        _save_blt_progress(out_path, args.model_id, args.bits, data["counts"], training_summary, results, t0)

        int2_name = name.replace("_int4", "_int2")
        if name in ("brm_n2_multi_int4", "brm_n4_multi_int4") and int2_name not in results:
            mod.bits = 2
            results[int2_name] = _eval_blt_suite(model, tokenizer, patcher, blt_mod, hook, data, args.eval_batch_size)
            _log_blt_variant(int2_name, results[int2_name], "INT2")
            _save_blt_progress(out_path, args.model_id, args.bits, data["counts"], training_summary, results, t0)


def main() -> None:
    """
    Train and evaluate verbatim official `goombalab/hnet` (BRM) across rate-distortion and
    order-pruning operating points vs. fixed-stride (`N=2`, `N=4`) and full ON on Meta BLT.
    """
    args = parse_args()
    t0 = time.time()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, tokenizer, patcher = load_blt_model(args.model_id, args.entropy_repo, dev)
    model.requires_grad_(False)

    # Imported after load_blt_model ensures `third_party/blt` is on sys.path.
    import bytelatent.model.blt as blt_mod  # noqa: PLC0415

    data = load_unified_eval_data(
        args.data_dir,
        max_domain_docs=args.max_domain_docs,
        max_popqa=args.max_popqa,
        max_mc=args.max_mc,
        max_hellaswag=args.max_hellaswag,
        max_xwinograd=args.max_xwinograd,
        max_probe=-1,
    )
    print(f"[blt-brm] Unified dataset counts: {data['counts']}", flush=True)
    en_texts, multi_texts = build_multilingual_train_corpora(args.data_dir, args.train_docs)
    corpora = {"en": en_texts, "multilingual": multi_texts}

    if args.smoke_only == "yes":
        _run_blt_smoke_check(model, tokenizer, patcher, blt_mod, data, multi_texts, args, dev)
    else:
        out_path = args.out_dir / "blt_official_hnet_training.json"
        prior = json.loads(out_path.read_text(encoding="utf-8")) if (args.resume == "yes" and out_path.is_file()) else {}
        results, training_summary = dict(prior.get("results", {})), dict(prior.get("training_summary", {}))
        if "on" not in results:
            results["on"] = _eval_blt_suite(model, tokenizer, patcher, blt_mod, None, data, args.eval_batch_size)
            _save_blt_progress(out_path, args.model_id, args.bits, data["counts"], training_summary, results, t0)
        _run_blt_schedule_loop(model, tokenizer, patcher, blt_mod, data, corpora, args, dev, out_path, results, training_summary, t0)
        print(f"[blt-brm] Saved {out_path} ({time.time() - t0:.1f}s)", flush=True)

    del model
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
