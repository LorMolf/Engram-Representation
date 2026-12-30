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
import shutil
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.utils.checkpoint

from data.eval_splits import (
    DEFAULT_DOMAIN_DOCS,
    DEFAULT_HELLASWAG_ROWS,
    DEFAULT_MC_ROWS,
    DEFAULT_POPQA_ROWS,
    DEFAULT_XWINOGRAD_ROWS,
    build_multilingual_train_corpora,
    build_multilingual_train_corpora_splits,
    load_unified_eval_data,
)
from evaluation.acl_bootstrap_stats import (
    collect_runtime_env_metadata,
    model_slug_from_id,
    save_json_atomic,
    validate_or_init_resume_state,
)
from evaluation.engram_adapters import (
    BLT_EVAL_MAX_BYTES,
    CPUHashEmbedding,
    _encode_byte_batch,
    blt_compute_device,
    load_blt_model,
)
from evaluation.qwen4_router_ops import expand_chunked_ffill, quantize_engram_rows
from evaluation.train_hnet_engram import (
    _attach_val_summary,
    _fixed_stride_routing_output,
    _log_train_step_wb,
    _log_val_step_wb,
    _maybe_trigger_decay,
    _record_val_check,
    _should_eval_step,
    _split_train_val_items,
    _summarize_train_history,
    compute_per_stream_ratio_loss,
    mirror_output_dir,
    seed_everything,
)
from evaluation.wandb_logger import WandbTracker
from memory.official_hnet import (
    ChunkLayer,
    ConvergenceWSDScheduler,
    DualRateController,
    HNET_RATIO_LOSS_ALPHA,
    PerStreamDualRateController,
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

# Five-task and six-task downstream key sets for optional inline BLT verification.
BLT_FIVE_TASK_KEYS = (
    "hellaswag_clean",
    "noisy_hs_drop",
    "noisy_hs_antspeak",
    "arc_challenge",
    "xwinograd_zh",
)
BLT_SIX_TASK_KEYS = BLT_FIVE_TASK_KEYS + ("nevir_pairwise",)


class CausalByteContextEncoder(nn.Module):
    """
    Strictly causal k-byte local context encoder (`depthwise Conv1d + LayerNorm + SiLU bottleneck`)
    giving BLT Layer-0 `RoutingModule` multi-byte UTF-8 and word context while leaving backbone & LUT frozen.
    """

    def __init__(self, d_model: int, kernel_size: int = 8, bottleneck_ratio: int = 4) -> None:
        super().__init__()
        self.kernel_size = int(kernel_size)
        hidden = max(64, int(d_model) // max(int(bottleneck_ratio), 1))
        self.dw_conv = nn.Conv1d(d_model, d_model, kernel_size=self.kernel_size, groups=d_model, bias=True)
        self.norm = nn.LayerNorm(d_model)
        self.fc1 = nn.Linear(d_model, hidden)
        self.fc2 = nn.Linear(hidden, d_model, bias=False)
        nn.init.zeros_(self.fc2.weight)

    def forward(self, base_emb: torch.Tensor, valid_mask: torch.Tensor) -> torch.Tensor:
        """
        Compute causal residual context `x + delta(x_{t-k+1:t})` with zero padding bleed.
        """
        vm = valid_mask.unsqueeze(-1).to(dtype=torch.float32)
        x = base_emb.float() * vm
        x_pad = F.pad(x.transpose(1, 2), (self.kernel_size - 1, 0))
        conv_out = self.dw_conv(x_pad).transpose(1, 2)
        delta = self.fc2(F.silu(self.fc1(self.norm(conv_out))))
        return x + delta * vm


class OfficialHNetBLTEngram(nn.Module):
    """
    Wraps Meta BLT's 6-order byte hash n-gram tables with verbatim `goombalab/hnet`
    `RoutingModule`, `ChunkLayer`, `DeChunkLayer`, `ste_func`, optional causal byte context, and order pruning.
    """

    def __init__(
        self,
        d_model: int,
        bits: int = 4,
        fixed_stride: int | None = None,
        max_ngram_order: int = 8,
        byte_group_sizes: list[int] | None = None,
        router_conv_kernel: int = 0,
        carry_mode: str = "ema",
    ) -> None:
        """
        Instantiate official H-Net dynamic chunking layers for BLT byte embeddings.
        """
        super().__init__()
        assert carry_mode in ("ema", "ste_ffill", "ffill"), f"unsupported carry_mode: {carry_mode}"
        self.d_model = int(d_model)
        self.bits = int(bits)
        self.fixed_stride = fixed_stride
        self.max_ngram_order = int(max_ngram_order)
        self.byte_group_sizes = [int(g) for g in byte_group_sizes] if byte_group_sizes is not None else None
        self.router_conv_kernel = int(router_conv_kernel)
        self.carry_mode = str(carry_mode)

        self.router_context = CausalByteContextEncoder(self.d_model, kernel_size=self.router_conv_kernel) if self.router_conv_kernel > 0 else None
        self.routing_module = RoutingModule(d_model=self.d_model)
        self.chunk_layer = ChunkLayer()
        self.dechunk_layer = make_official_dechunk_layer(d_model=self.d_model, dtype=torch.float32)
        self.last_physical_rows = 0

    def route(self, base_emb: torch.Tensor, valid_mask: torch.Tensor) -> RoutingModuleOutput:
        """
        Compute strictly causal byte boundaries (`p_t > 0.5`) from raw or causally contextualized byte embeddings.
        """
        if self.fixed_stride is not None:
            return _fixed_stride_routing_output(valid_mask, self.fixed_stride)
        router_in = self.router_context(base_emb, valid_mask) if self.router_context is not None else base_emb.float()
        return self.routing_module(router_in, mask=valid_mask)

    def _carry_chunk_sum(
        self,
        chunk_sum: torch.Tensor,
        bpred: RoutingModuleOutput,
        valid_mask: torch.Tensor,
    ) -> torch.Tensor:
        """
        Reconstruct sequence-length hash vectors via H-Net EMA, exact forward-fill, or straight-through forward-fill.
        """
        if self.carry_mode == "ffill":
            return expand_chunked_ffill(chunk_sum, bpred.boundary_mask)
        if self.carry_mode == "ste_ffill":
            z_ffill = expand_chunked_ffill(chunk_sum, bpred.boundary_mask)
            if not torch.is_grad_enabled():
                return z_ffill
            z_ema = self.dechunk_layer(chunk_sum, bpred.boundary_mask, bpred.boundary_prob, mask=valid_mask)
            return z_ffill + (z_ema - z_ema.detach())
        return self.dechunk_layer(chunk_sum, bpred.boundary_mask, bpred.boundary_prob, mask=valid_mask)

    def combine_hash_tables(
        self,
        base_emb: torch.Tensor,
        hash_tables: nn.ModuleList,
        hash_ids_list: list[torch.Tensor | None],
        valid_mask: torch.Tensor,
        byte_group_sizes: list[int] | None = None,
    ) -> tuple[torch.Tensor, RoutingModuleOutput]:
        """
        Query active byte hash tables strictly at active 1D `boundary_mask & valid_mask` bytes
        via `ChunkLayer`'s `next_mask` (zero padded host gathers) and restore via selected carry + STE.
        """
        bpred = self.route(base_emb, valid_mask)
        sizes = byte_group_sizes if byte_group_sizes is not None else self.byte_group_sizes
        chunk_sum: torch.Tensor | None = None
        n_physical = 0
        for idx, (tbl, h_ids) in enumerate(zip(hash_tables, hash_ids_list)):
            if h_ids is None:
                continue
            if sizes is not None and int(sizes[idx % len(sizes)]) > self.max_ngram_order:
                continue
            c_ids, _, _, next_mask = self.chunk_layer(h_ids.unsqueeze(-1), bpred.boundary_mask, mask=valid_mask)
            assert next_mask is not None, "ChunkLayer must return next_mask for padded batches"
            flat_ids = c_ids[next_mask].squeeze(-1)
            n_physical = int(flat_ids.shape[0])
            if n_physical > 0:
                flat_rows = quantize_engram_rows(tbl(flat_ids), self.bits, num_heads=1).float()
                rows = torch.zeros(
                    (c_ids.shape[0], c_ids.shape[1], flat_rows.shape[-1]),
                    dtype=torch.float32,
                    device=flat_rows.device,
                )
                rows[next_mask.to(flat_rows.device)] = flat_rows
            else:
                rows = torch.zeros(
                    (c_ids.shape[0], c_ids.shape[1], self.d_model),
                    dtype=torch.float32,
                    device=base_emb.device,
                )
            chunk_sum = rows if chunk_sum is None else (chunk_sum + rows)

        assert chunk_sum is not None, f"no active byte hash tables for max_ngram_order={self.max_ngram_order}"
        self.last_physical_rows = n_physical
        dechunked = self._carry_chunk_sum(chunk_sum, bpred, valid_mask)
        ste_out = (dechunked.float() * ste_func(bpred.selected_probs.float())).to(base_emb.dtype)
        return base_emb + ste_out, bpred


def load_blt_brm_module(
    ckpt_path: Path,
    d_model: int,
    bits: int,
    device: torch.device,
    *,
    byte_group_sizes: list[int] | None = None,
    carry_mode_override: str | None = None,
) -> tuple[OfficialHNetBLTEngram, dict]:
    """
    Load a saved BLT BRM checkpoint (supporting both legacy bigram and causal-conv routers) onto `device`.
    """
    payload = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    meta = dict(payload.get("metadata", {}))
    conv_k = int(meta.get("router_conv_kernel", 0))
    carry = str(carry_mode_override or meta.get("carry_mode", "ema"))
    mod = OfficialHNetBLTEngram(
        d_model=d_model,
        bits=bits,
        fixed_stride=None,
        max_ngram_order=int(meta.get("max_ngram_order", 8)),
        byte_group_sizes=byte_group_sizes,
        router_conv_kernel=conv_k,
        carry_mode=carry,
    ).to(device)
    mod.routing_module.load_state_dict(payload["routing_module"], strict=True)
    if mod.router_context is not None:
        assert "router_context" in payload and payload["router_context"] is not None, f"missing router_context in {ckpt_path}"
        mod.router_context.load_state_dict(payload["router_context"], strict=True)
    mod.eval()
    return mod, meta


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
        self.physical_hits = 0
        self.total = 0

    def reset_stats(self) -> None:
        self.hits = 0
        self.physical_hits = 0
        self.total = 0

    def realized_lookup_rate(self) -> float:
        return self.hits / max(self.total, 1)

    def physical_lookup_rate(self) -> float:
        return self.physical_hits / max(self.total, 1)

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
        self.physical_hits += int(self.module.last_physical_rows)
        self.total += int(vm.sum().item())
        return combined


def _patch_blt_isolated(
    patcher,
    tokens: torch.Tensor,
    valid: torch.Tensor,
    dev: torch.device,
    *,
    texts: list[str] | None = None,
    row_patch_cache: dict[tuple[str, int], list[int]] | None = None,
) -> torch.Tensor:
    """
    Patch each BLT row individually on its unpadded byte prefix so batch padding never alters boundaries,
    optionally memoizing deterministic per-row patch lengths across repeated training epochs and val checks.
    """
    bsz, max_len = tokens.shape
    padded_patches: list[list[int]] = []
    for bi in range(bsz):
        row_len = max(int(valid[bi].sum().item()), 1)
        ckey = (texts[bi], row_len) if (texts is not None and row_patch_cache is not None) else None
        if ckey is not None and ckey in row_patch_cache:
            nz = row_patch_cache[ckey]
        else:
            row_tok = tokens[bi : bi + 1, :row_len].to(dev)
            with torch.no_grad():
                pl_row, _ = patcher.patch(row_tok, include_next_token=True)
            nz = [int(v) for v in pl_row[0].cpu().tolist() if int(v) > 0]
            if ckey is not None:
                row_patch_cache[ckey] = nz
        pad_n = max_len - row_len
        padded_patches.append(nz + ([pad_n] if pad_n > 0 else []))

    max_p = max(len(pl) for pl in padded_patches)
    patch_lengths = torch.zeros((bsz, max_p), dtype=torch.long, device=dev)
    for bi, pl in enumerate(padded_patches):
        patch_lengths[bi, : len(pl)] = torch.tensor(pl, dtype=torch.long, device=dev)
    return patch_lengths


def _unpack_tagged_items(chunk: list) -> tuple[list[str], list[str] | None]:
    """
    Split a slice of either raw strings or `(domain_tag, text)` pairs into `(texts, optional_tags)`.
    """
    if chunk and isinstance(chunk[0], tuple):
        return [str(x[1]) for x in chunk], [str(x[0]) for x in chunk]
    return [str(x) for x in chunk], None


def _eval_blt_val_lm(
    model: nn.Module,
    tokenizer,
    patcher,
    hook: _BLTComputeHashHook,
    val_items: list,
    batch_size: int,
    max_bytes: int,
    dev: torch.device,
    row_patch_cache: dict[tuple[str, int], list[int]] | None = None,
) -> tuple[float, float, dict[str, float]]:
    """
    Compute mean next-byte CE loss, overall lookup rate, and per-stream rates on held-out validation rows.
    """
    was_training = hook.module.training
    hook.module.eval()
    losses, hits, total = [], 0, 0
    s_hits: dict[str, int] = {}
    s_total: dict[str, int] = {}
    with torch.no_grad():
        for start in range(0, len(val_items), batch_size):
            texts, tags = _unpack_tagged_items(val_items[start : start + batch_size])
            tokens, valid, _ = _encode_byte_batch(tokenizer, texts, max_bytes, dev)
            patch_lengths = _patch_blt_isolated(patcher, tokens, valid, dev, texts=texts, row_patch_cache=row_patch_cache)
            hook.valid_mask = valid
            logits = model(tokens, patch_lengths=patch_lengths)
            targets = tokens[:, 1:].masked_fill(~valid[:, 1:], -100)
            loss = F.cross_entropy(logits[:, :-1].float().reshape(-1, logits.shape[-1]), targets.reshape(-1), ignore_index=-100)
            losses.append(float(loss.item()))
            assert hook.last_routing_output is not None and hook.last_valid_mask is not None
            bmask, vm = hook.last_routing_output.boundary_mask, hook.last_valid_mask
            hits += int(bmask[vm].sum().item())
            total += int(vm.sum().item())
            if tags:
                for row_i, tag in enumerate(tags):
                    r_vm = vm[row_i]
                    s_hits[tag] = s_hits.get(tag, 0) + int(bmask[row_i][r_vm].sum().item())
                    s_total[tag] = s_total.get(tag, 0) + int(r_vm.sum().item())
    if was_training:
        hook.module.train()
    stream_rates = {tag: float(s_hits[tag] / max(s_total[tag], 1)) for tag in sorted(s_total)}
    return float(np.mean(losses)), float(hits / max(total, 1)), stream_rates


def _blt_accum_step(
    model: nn.Module,
    tokenizer,
    patcher,
    hook: _BLTComputeHashHook,
    train_items: list,
    step: int,
    batch_size: int,
    grad_accum: int,
    compression_ratio: float,
    alpha_or_dual: float | DualRateController | PerStreamDualRateController,
    max_bytes: int,
    dev: torch.device,
    row_patch_cache: dict[tuple[str, int], list[int]] | None = None,
) -> tuple[float, float, float, dict[str, float]]:
    """
    Execute one gradient-accumulated BLT LM + per-stream `load_balancing_loss` backward pass.
    """
    n_batches = max(1, (len(train_items) + batch_size - 1) // batch_size)
    lm_sum, ratio_sum, rate_sum = 0.0, 0.0, 0.0
    s_rate_sum: dict[str, float] = {}
    s_rate_cnt: dict[str, int] = {}
    for micro in range(grad_accum):
        idx = (step * grad_accum + micro) % n_batches
        texts, tags = _unpack_tagged_items(train_items[idx * batch_size : (idx + 1) * batch_size])
        tokens, valid, _ = _encode_byte_batch(tokenizer, texts, max_bytes, dev)
        patch_lengths = _patch_blt_isolated(patcher, tokens, valid, dev, texts=texts, row_patch_cache=row_patch_cache)
        hook.valid_mask = valid
        logits = model(tokens, patch_lengths=patch_lengths)
        targets = tokens[:, 1:].masked_fill(~valid[:, 1:], -100)
        lm_loss = F.cross_entropy(logits[:, :-1].float().reshape(-1, logits.shape[-1]), targets.reshape(-1), ignore_index=-100)
        assert hook.last_routing_output is not None and hook.last_valid_mask is not None
        if isinstance(alpha_or_dual, (DualRateController, PerStreamDualRateController)):
            weighted_ratio, r_val, s_rates = compute_per_stream_ratio_loss(
                hook.last_routing_output, hook.last_valid_mask, tags, compression_ratio, alpha_or_dual,
            )
            ((lm_loss + weighted_ratio.to(lm_loss.device)) / float(grad_accum)).backward()
            ratio_sum += r_val
            for sk, sv in s_rates.items():
                s_rate_sum[sk] = s_rate_sum.get(sk, 0.0) + sv
                s_rate_cnt[sk] = s_rate_cnt.get(sk, 0) + 1
        else:
            ratio_loss = official_load_balancing_loss(hook.last_routing_output, hook.last_valid_mask, compression_ratio)
            ((lm_loss + float(alpha_or_dual) * ratio_loss.to(lm_loss.device)) / float(grad_accum)).backward()
            ratio_sum += float(ratio_loss.item())
        lm_sum += float(lm_loss.item())
        rate_sum += float(hook.last_routing_output.boundary_mask[hook.last_valid_mask].float().mean().item())
    mean_s_rates = {sk: s_rate_sum[sk] / max(s_rate_cnt[sk], 1) for sk in sorted(s_rate_sum)}
    return lm_sum / grad_accum, ratio_sum / grad_accum, rate_sum / grad_accum, mean_s_rates


def _snapshot_blt_brm_state(module: OfficialHNetBLTEngram) -> dict[str, dict[str, torch.Tensor] | None]:
    """
    Snapshot BLT router and optional causal byte context encoder weights onto CPU for checkpoint selection.
    """
    return {
        "routing_module": {k: v.detach().cpu().clone() for k, v in module.routing_module.state_dict().items()},
        "router_context": (
            {k: v.detach().cpu().clone() for k, v in module.router_context.state_dict().items()}
            if module.router_context is not None
            else None
        ),
    }


def _restore_blt_brm_state(module: OfficialHNetBLTEngram, snap: dict, dev: torch.device) -> None:
    """
    Restore BLT router (and optional causal byte context encoder) weights from a validation snapshot.
    """
    if "routing_module" in snap and isinstance(snap["routing_module"], dict):
        module.routing_module.load_state_dict({k: v.to(dev) for k, v in snap["routing_module"].items()})
        if module.router_context is not None and snap.get("router_context") is not None:
            module.router_context.load_state_dict({k: v.to(dev) for k, v in snap["router_context"].items()})
    else:
        module.routing_module.load_state_dict({k: v.to(dev) for k, v in snap.items()})


def _run_blt_train_loop(
    model: nn.Module,
    tokenizer,
    patcher,
    hook: _BLTComputeHashHook,
    tr_items: list,
    val_items: list,
    trainable: list[nn.Parameter],
    opt: torch.optim.Optimizer,
    sched: ConvergenceWSDScheduler,
    dual: DualRateController | PerStreamDualRateController,
    compression_ratio: float,
    steps: int,
    batch_size: int,
    eval_batch_size: int,
    grad_accum: int,
    max_bytes: int,
    eval_every: int,
    patience: int,
    dev: torch.device,
    wb: WandbTracker | None = None,
    row_patch_cache: dict[tuple[str, int], list[int]] | None = None,
) -> tuple[list[float], list[float], list[float], list[dict], int]:
    """
    Run convergence-triggered WSD + per-stream deadband primal-dual steps on BLT with a full cosine decay tail.
    """
    lm_hist, ratio_hist, rate_hist, val_records = [], [], [], []
    best_patience, stagnant, stopped_step = float("inf"), 0, 0
    prev_alpha: float | dict[str, float] | None = None
    for step in range(steps):
        sched.step(step)
        if sched.in_decay(step):
            dual.freeze()
        opt.zero_grad(set_to_none=True)
        lm_v, rat_v, rate, s_rates = _blt_accum_step(
            model, tokenizer, patcher, hook, tr_items, step, batch_size, grad_accum, compression_ratio, dual, max_bytes, dev,
            row_patch_cache=row_patch_cache,
        )
        torch.nn.utils.clip_grad_norm_(trainable, 1.0)
        opt.step()
        if isinstance(dual, PerStreamDualRateController):
            dual.update(step, s_rates)
        else:
            dual.update(step, rate)
        lm_hist.append(lm_v)
        ratio_hist.append(rat_v)
        rate_hist.append(rate)
        stopped_step = step + 1
        if wb is not None and ((step + 1) % 10 == 0 or step == 0):
            phase = "decay" if sched.in_decay(step) else ("warmup" if step < sched.warmup_steps else "stable")
            _log_train_step_wb(wb, step, lm_v, rat_v, rate, float(opt.param_groups[0]["lr"]), dual, s_rates, phase)

        if _should_eval_step(step, sched, eval_every):
            v_loss, v_rate, stream_val_rates = _eval_blt_val_lm(
                model, tokenizer, patcher, hook, val_items, eval_batch_size, max_bytes, dev,
                row_patch_cache=row_patch_cache,
            )
            snap = _snapshot_blt_brm_state(hook.module)
            alpha_snap = dual.alphas() if isinstance(dual, PerStreamDualRateController) else dual.alpha
            best_patience, stagnant = _record_val_check(
                val_records,
                step,
                v_loss,
                v_rate,
                alpha_snap,
                snap,
                dual.target_rate,
                best_patience,
                stagnant,
                stream_val_rates=stream_val_rates or None,
                prev_alpha=prev_alpha,
            )
            prev_alpha = dict(alpha_snap) if isinstance(alpha_snap, dict) else float(alpha_snap)
            _log_val_step_wb(wb, step, v_loss, v_rate, stream_val_rates or None, best_patience, stagnant, val_records[-1])
            _maybe_trigger_decay(
                "blt-brm", step, v_loss, v_rate, best_patience, stagnant, patience, sched, dual,
                stream_val_rates=stream_val_rates or None,
            )
        if sched.is_finished(step + 1):
            break
    return lm_hist, ratio_hist, rate_hist, val_records, stopped_step


class _CheckpointedForward:
    """
    Wraps a frozen transformer layer forward in non-reentrant activation checkpointing during training.
    """

    def __init__(self, orig_fn) -> None:
        self.orig_fn = orig_fn

    def __call__(self, *args, **kwargs):
        if torch.is_grad_enabled() and any(torch.is_tensor(a) and a.requires_grad for a in args):
            return torch.utils.checkpoint.checkpoint(self.orig_fn, *args, use_reentrant=False, **kwargs)
        return self.orig_fn(*args, **kwargs)


def resolve_blt_grad_checkpoint(model: nn.Module, setting: str) -> bool:
    """
    Resolve `--grad-checkpoint auto|yes|no` (`auto` activates when BLT hash LUTs reside on CPU).
    """
    mode = str(setting).strip().lower()
    assert mode in ("auto", "yes", "no"), f"unsupported grad_checkpoint={setting!r}; expected auto|yes|no"
    if mode == "yes":
        return True
    if mode == "no":
        return False
    tables = getattr(model, "encoder_hash_tok_embedding", None)
    if not tables:
        return False
    return isinstance(tables[0], CPUHashEmbedding) or (
        tables[0].weight.device.type == "cpu" and blt_compute_device(model).type == "cuda"
    )


def _install_global_grad_checkpoint(model: nn.Module, enabled: bool) -> list[tuple[nn.Module, object]]:
    """
    Install non-reentrant checkpointing wrappers on frozen `global_transformer.layers` when `enabled` is True.
    """
    saved: list[tuple[nn.Module, object]] = []
    global_tx = getattr(model, "global_transformer", None)
    layers = getattr(global_tx, "layers", None)
    if not enabled or layers is None:
        return saved
    for layer in layers:
        saved.append((layer, layer.forward))
        layer.forward = _CheckpointedForward(layer.forward)
    return saved


def _restore_global_grad_checkpoint(saved: list[tuple[nn.Module, object]]) -> None:
    """
    Restore unwrapped `forward` methods on `global_transformer.layers`.
    """
    for layer, orig_fn in saved:
        layer.forward = orig_fn


def _build_blt_dual_controller(
    tr_items: list,
    target_rate: float,
    ratio_alpha: float,
    steps: int,
    eff_warmup: int,
) -> DualRateController | PerStreamDualRateController:
    """
    Build per-stream dual rate controller with noise-robust deadband and smooth EMA when domain tags exist.
    """
    kwargs = dict(
        total_steps=steps,
        warmup_steps=eff_warmup,
        decay_frac=0.0,
        lr_dual=0.05,
        ema_beta=0.96,
        deadband=0.010,
        max_alpha=25.0,
    )
    if tr_items and isinstance(tr_items[0], tuple):
        stream_names = sorted({str(x[0]) for x in tr_items})
        return PerStreamDualRateController(stream_names, target_rate, ratio_alpha, **kwargs)
    return DualRateController(target_rate, ratio_alpha, **kwargs)


def train_official_hnet_blt_lm(
    model: nn.Module,
    tokenizer,
    patcher,
    blt_mod,
    module: OfficialHNetBLTEngram,
    train_texts: list,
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
    patience: int = 8,
    eval_every: int = 50,
    grad_checkpoint: bool = False,
    val_texts: list | None = None,
    require_feasible: bool | None = None,
    wb: WandbTracker | None = None,
    row_patch_cache: dict[tuple[str, int], list[int]] | None = None,
) -> dict[str, object]:
    """
    Train verbatim official `RoutingModule` (plus optional causal byte context encoder) on frozen BLT-1B/7B
    via next-byte CE + per-stream `load_balancing_loss` with convergence-triggered WSD and isolated patching.
    """
    model.requires_grad_(False)
    module.routing_module.requires_grad_(True)
    ctx_params = list(module.router_context.named_parameters()) if module.router_context is not None else []
    if module.router_context is not None:
        module.router_context.requires_grad_(True)
    groups, trainable = build_hnet_param_groups(module.routing_module, ctx_params, base_lr=lr, router_lr_mult=1.0, weight_decay=0.01)
    opt = torch.optim.AdamW(groups, betas=(0.9, 0.95), eps=1e-8)
    eff_warmup, eff_decay, eff_eval = (min(warmup_steps, max(1, steps // 10)) if steps >= 10 else 0), min(decay_steps, max(1, steps // 4)), min(eval_every, max(1, steps // 2))
    sched = ConvergenceWSDScheduler(opt, max_steps=steps, warmup_steps=eff_warmup, decay_steps=eff_decay)
    tr_items, va_items = _split_train_val_items(train_texts, val_frac=0.10) if val_texts is None else (list(train_texts), list(val_texts))
    dual = _build_blt_dual_controller(tr_items, 1.0 / float(compression_ratio), ratio_alpha, steps, eff_warmup)

    dev, orig_fn = blt_compute_device(model), blt_mod.compute_hash_embeddings
    hook = _BLTComputeHashHook(module, blt_mod.byte_group_hash_function)
    saved_ckpt = _install_global_grad_checkpoint(model, grad_checkpoint)
    blt_mod.compute_hash_embeddings = hook
    module.train()
    try:
        lm_hist, ratio_hist, rate_hist, val_records, stopped_step = _run_blt_train_loop(
            model, tokenizer, patcher, hook, tr_items, va_items, trainable, opt, sched, dual,
            compression_ratio, steps, batch_size, eval_batch_size, grad_accum, max_bytes, eff_eval, patience, dev,
            wb=wb, row_patch_cache=row_patch_cache,
        )
    finally:
        blt_mod.compute_hash_embeddings = orig_fn
        _restore_global_grad_checkpoint(saved_ckpt)

    per_stream_tol = 0.015 if isinstance(dual, PerStreamDualRateController) else None
    enforce_feasible = (module.fixed_stride is None and steps >= 200) if require_feasible is None else bool(require_feasible)
    best = select_rate_feasible_checkpoint(
        val_records, target_rate=dual.target_rate, tol=0.01, per_stream_tol=per_stream_tol, require_feasible=enforce_feasible,
    )
    assert best.get("state") is not None, "selected validation snapshot state was unexpectedly pruned"
    _restore_blt_brm_state(module, best["state"], dev)
    module.eval()
    stats = _summarize_train_history("lm", "lm_loss", "router", compression_ratio, trainable, lm_hist, ratio_hist, rate_hist)
    stats.update({
        "ratio_alpha": float(ratio_alpha),
        "max_ngram_order": int(module.max_ngram_order),
        "grad_checkpoint": bool(grad_checkpoint),
        "router_conv_kernel": int(module.router_conv_kernel),
        "carry_mode": str(module.carry_mode),
    })
    final_alpha = dual.alphas() if isinstance(dual, PerStreamDualRateController) else dual.alpha
    return _attach_val_summary(stats, best, val_records, final_alpha, sched.decay_start_step, stopped_step)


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
    dev = blt_compute_device(model)
    orig_fn = blt_mod.compute_hash_embeddings
    if hook is not None:
        hook.reset_stats()
        blt_mod.compute_hash_embeddings = hook

    tot_nats, tot_bytes = 0.0, 0
    for start in range(0, len(texts), batch_size):
        tokens, valid, b_cnt = _encode_byte_batch(tokenizer, texts[start : start + batch_size], max_bytes, dev)
        with torch.no_grad():
            patch_lengths = _patch_blt_isolated(patcher, tokens, valid, dev)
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
    dev = blt_compute_device(model)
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
            patch_lengths = _patch_blt_isolated(patcher, tokens, valid, dev)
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
    dev, orig_fn = blt_compute_device(model), blt_mod.compute_hash_embeddings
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
            patch_lengths = _patch_blt_isolated(patcher, tokens, valid, dev)
            if hook is not None:
                hook.valid_mask = valid
            logits = model(tokens, patch_lengths=patch_lengths)
        for i, orig_idx in enumerate(b_idx):
            cm = valid[i, 1:].clone()
            cm[: max(pl[i] - 1, 0)] = False
            assert cm.any(), f"continuation truncated completely for item {orig_idx} (max_bytes={max_bytes})"
            nll = float(F.cross_entropy(logits[i, :-1][cm].float(), tokens[i, 1:][cm], reduction="sum").item())
            scores[orig_idx] = (nll / math.log(2.0)) / max(int(cm.sum().item()), 1)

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
    grad_ckpt = resolve_blt_grad_checkpoint(model, args.grad_checkpoint)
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
        grad_checkpoint=grad_ckpt,
    )
    tbl_unchanged = bool(torch.equal(tbl_ref, model.encoder_hash_tok_embedding[0].weight[:8].detach().cpu()))
    hook = _BLTComputeHashHook(mod, blt_mod.byte_group_hash_function)
    smoke_popqa = _eval_blt_popqa(model, tokenizer, patcher, blt_mod, hook, data["popqa"][:16], args.eval_batch_size)
    smoke_nevir = _eval_blt_nevir(model, tokenizer, patcher, blt_mod, hook, data["nevir"][:8], args.eval_batch_size)
    payload = {
        "model_id": args.model_id,
        "batch1_vs_batchN_mc_max_abs_diff": mc_max_diff,
        "batch1_vs_batchN_en_bpb_abs_diff": bpb_diff,
        "n6_active_tables": hook.active_tables,
        "total_tables": hook.total_tables,
        "hash_table_unchanged": tbl_unchanged,
        "train_2step_stats": train_stats,
        "smoke_popqa": smoke_popqa,
        "smoke_nevir": smoke_nevir,
    }
    out_path = args.out_dir / "blt_smoke_check.json"
    payload["runtime_env"] = collect_runtime_env_metadata()
    save_json_atomic(out_path, payload)
    mirror_output_dir(out_path.parent)
    print(f"[blt-smoke] {json.dumps(payload, indent=2)}", flush=True)
    return out_path


def resolve_train_blt_out_dir(model_id: str, out_dir: str | Path) -> Path:
    """
    Resolve a model-scoped BLT training output directory when `--out-dir auto` is requested.
    """
    if str(out_dir).strip().lower() == "auto":
        return Path(".cache/runs") / f"{model_slug_from_id(model_id)}_hnet_conv"
    return Path(out_dir)


def parse_args() -> argparse.Namespace:
    """
    Parse CLI options for end-to-end unsupervised official H-Net (BRM) training on Meta BLT-1B/7B.
    """
    parser = argparse.ArgumentParser(description="Train verbatim official H-Net unsupervised on frozen Meta BLT.")
    parser.add_argument("--model-id", default="facebook/blt-1b")
    parser.add_argument("--entropy-repo", default=None)
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--out-dir", default="auto")
    parser.add_argument("--bits", type=int, default=4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--steps", type=int, default=5000)
    parser.add_argument("--warmup-steps", type=int, default=60)
    parser.add_argument("--decay-steps", type=int, default=200)
    parser.add_argument("--patience", type=int, default=8)
    parser.add_argument("--eval-every", type=int, default=50)
    parser.add_argument("--train-docs", type=int, default=3200)
    parser.add_argument("--train-max-bytes", type=int, default=BLT_TRAIN_MAX_BYTES)
    parser.add_argument("--alpha-n2", type=float, default=0.5)
    parser.add_argument("--alpha-n4", type=float, default=2.0)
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
    parser.add_argument("--lut-device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument("--grad-checkpoint", choices=("auto", "yes", "no"), default="auto")
    parser.add_argument("--router-conv-kernel", type=int, default=8)
    parser.add_argument("--carry-mode", choices=("ste_ffill", "ema"), default="ste_ffill")
    parser.add_argument("--variants", default="")
    parser.add_argument("--resume", choices=("yes", "no"), default="yes")
    parser.add_argument("--smoke-only", choices=("yes", "no"), default="no")
    parser.add_argument("--train-only", choices=("yes", "no"), default="no")
    args = parser.parse_args()
    args.out_dir = resolve_train_blt_out_dir(args.model_id, args.out_dir)
    return args


def _save_blt_progress(
    out_path: Path,
    model_id: str,
    bits: int,
    dataset_counts: dict[str, int],
    training_summary: dict,
    results: dict,
    t0: float,
    resume_stamp: dict,
    runtime_env: dict,
) -> None:
    """
    Persist progressive BLT official H-Net (BRM) training and evaluation metrics atomically to JSON.
    """
    payload = {
        "model_id": model_id,
        "resume_stamp": resume_stamp,
        "runtime_env": runtime_env,
        "max_bytes": BLT_EVAL_MAX_BYTES,
        "backbone_weights_trained": 0,
        "bits": bits,
        "dataset_counts": dataset_counts,
        "training_summary": training_summary,
        "results": results,
        "elapsed_seconds": time.time() - t0,
    }
    save_json_atomic(out_path, payload)
    mirror_output_dir(out_path.parent)


def _blt_schedule(
    schedule: str,
    alpha_n2: float = 0.5,
    alpha_n4: float = 2.0,
) -> list[tuple[str, str, float, float, int | None, int, str | None]]:
    """
    Build ordered `(name, corpus_key, N, alpha, fixed_stride, max_ngram_order, ckpt_name)` schedule.
    """
    canonical = [
        ("brm_n2_multi_int4", "multilingual", 2.0, float(alpha_n2), None, 8, "brm_n2_multi_int4.pt"),
        ("brm_n2_multi_n6_int4", "multilingual", 2.0, float(alpha_n2), None, 6, "brm_n2_multi_n6_int4.pt"),
        ("brm_n4_multi_int4", "multilingual", 4.0, float(alpha_n4), None, 8, "brm_n4_multi_int4.pt"),
    ]
    if schedule == "canonical":
        return canonical
    return canonical + [
        ("brm_n4_en_only_int4", "en", 4.0, float(alpha_n4), None, 8, "brm_n4_en_only_int4.pt"),
        ("fixed_stride_n2_ffill_int4", "none", 2.0, 0.0, 2, 8, None),
        ("fixed_stride_n4_ffill_int4", "none", 4.0, 0.0, 4, 8, None),
    ]


def _save_blt_router_ckpt(
    path: Path,
    module: OfficialHNetBLTEngram,
    name: str,
    corpus: str,
    ratio: float,
    alpha: float,
    max_order: int,
    bits: int,
    rate_feasible: bool | None = None,
    feasibility_tier: str = "",
) -> None:
    """
    Save a BLT BRM router (and optional causal byte context encoder) checkpoint with metadata.
    """
    payload = {
        "routing_module": {k: v.detach().cpu() for k, v in module.routing_module.state_dict().items()},
        "router_context": (
            {k: v.detach().cpu() for k, v in module.router_context.state_dict().items()}
            if module.router_context is not None
            else None
        ),
        "metadata": {
            "name": name,
            "corpus": corpus,
            "compression_ratio": ratio,
            "ratio_alpha": alpha,
            "max_ngram_order": max_order,
            "bits": bits,
            "router_conv_kernel": int(module.router_conv_kernel),
            "carry_mode": str(module.carry_mode),
            "rate_feasible": bool(rate_feasible) if rate_feasible is not None else False,
            "feasibility_tier": str(feasibility_tier),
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


def _fit_or_reload_blt_variant(
    mod: OfficialHNetBLTEngram,
    ckpt_path: Path,
    name: str,
    c_key: str,
    ratio: float,
    alpha: float,
    max_order: int,
    model,
    tokenizer,
    patcher,
    blt_mod,
    corpora: dict,
    args: argparse.Namespace,
    dev: torch.device,
    training_summary: dict,
    row_patch_cache: dict[tuple[str, int], list[int]],
) -> None:
    """
    Reload a saved BLT router checkpoint under `--resume yes` or train and persist it from scratch.
    """
    if args.resume == "yes" and ckpt_path.is_file() and name in training_summary:
        sd = torch.load(ckpt_path, map_location=dev, weights_only=True)
        _restore_blt_brm_state(mod, sd, dev)
        mod.eval()
        print(f"[blt-brm] Reloaded saved checkpoint for eval resume: {ckpt_path.name}", flush=True)
        return
    grad_ckpt = resolve_blt_grad_checkpoint(model, args.grad_checkpoint)
    tr_items, va_items = corpora[c_key]
    slug = model_slug_from_id(args.model_id)
    wb_cfg = {
        "variant": name,
        "corpus": c_key,
        "compression_ratio": float(ratio),
        "ratio_alpha": float(alpha),
        "max_ngram_order": int(max_order),
        "bits": int(args.bits),
        "steps": int(args.steps),
        "patience": int(args.patience),
        "lr": float(args.lr),
        "seed": int(args.seed),
        "router_conv_kernel": int(args.router_conv_kernel),
        "carry_mode": str(args.carry_mode),
    }
    with WandbTracker(stage="train", model_id=args.model_id, name=f"{slug}/train/{name}", config=wb_cfg, tags=(name,)) as wb:
        summary = train_official_hnet_blt_lm(
            model, tokenizer, patcher, blt_mod, mod, tr_items, ratio,
            args.steps, args.batch_size, args.lr, alpha, args.train_max_bytes, args.grad_accum,
            args.eval_batch_size, args.warmup_steps, args.decay_steps, args.patience, args.eval_every,
            grad_checkpoint=grad_ckpt, val_texts=va_items, wb=wb, row_patch_cache=row_patch_cache,
        )
        wb.log_summary({k: v for k, v in summary.items() if isinstance(v, (int, float, bool, str))})
    training_summary[name] = summary
    _save_blt_router_ckpt(
        ckpt_path, mod, name, c_key, ratio, alpha, max_order, args.bits,
        rate_feasible=summary.get("rate_feasible"), feasibility_tier=str(summary.get("feasibility_tier", "")),
    )


def _run_blt_schedule_loop(
    model, tokenizer, patcher, blt_mod, data: dict, corpora: dict, args: argparse.Namespace,
    dev: torch.device, out_path: Path, results: dict, training_summary: dict, t0: float,
    resume_stamp: dict, runtime_env: dict,
) -> None:
    """
    Execute the ordered BLT BRM and fixed-stride schedule with checkpoint-load resume and persistence.
    """
    d_model, sizes = int(model.local_encoder.tok_embeddings.embedding_dim), list(model.encoder_hash_byte_group_size)
    row_patch_cache: dict[tuple[str, int], list[int]] = {}
    only_variants = {v.strip() for v in str(getattr(args, "variants", "")).split(",") if v.strip()}
    for name, c_key, ratio, alpha, stride, max_order, ckpt in _blt_schedule(args.schedule, alpha_n2=args.alpha_n2, alpha_n4=args.alpha_n4):
        if only_variants and name not in only_variants:
            continue
        ckpt_path = (args.out_dir / ckpt) if ckpt is not None else None
        ckpt_ready = ckpt_path is None or ckpt_path.is_file()
        train_done = ckpt_path is not None and ckpt_ready and name in training_summary and args.resume == "yes"
        if (args.train_only == "yes" and (stride is not None or train_done)) or (name in results and ckpt_ready):
            continue
        seed_everything(args.seed)
        mod = OfficialHNetBLTEngram(
            d_model=d_model,
            bits=args.bits,
            fixed_stride=stride,
            max_ngram_order=max_order,
            byte_group_sizes=sizes,
            router_conv_kernel=0 if stride is not None else int(args.router_conv_kernel),
            carry_mode="ffill" if stride is not None else str(args.carry_mode),
        ).to(dev)
        if stride is None:
            assert ckpt_path is not None
            _fit_or_reload_blt_variant(
                mod, ckpt_path, name, c_key, ratio, alpha, max_order, model, tokenizer, patcher, blt_mod, corpora,
                args, dev, training_summary, row_patch_cache,
            )
        if args.train_only == "yes":
            t_s = training_summary.get(name, {})
            print(f"[blt-train] {name:28s} | best_step={t_s.get('best_step')} | val_loss={t_s.get('best_val_loss', 0.0):.4f} | val_rate={t_s.get('best_val_rate', 0.0):.3f}", flush=True)
            _save_blt_progress(out_path, args.model_id, args.bits, data["counts"], training_summary, results, t0, resume_stamp, runtime_env)
            continue
        hook = _BLTComputeHashHook(mod, blt_mod.byte_group_hash_function)
        results[name] = _eval_blt_suite(model, tokenizer, patcher, blt_mod, hook, data, args.eval_batch_size)
        en = results[name]["domain_bpb"]["fineweb_en"]
        _log_blt_variant(name, results[name], f"{en['active_tables']}/{en['total_tables']}")
        _save_blt_progress(out_path, args.model_id, args.bits, data["counts"], training_summary, results, t0, resume_stamp, runtime_env)
        int2_name = name.replace("_int4", "_int2")
        if name in ("brm_n2_multi_int4", "brm_n4_multi_int4") and int2_name not in results:
            mod.bits = 2
            results[int2_name] = _eval_blt_suite(model, tokenizer, patcher, blt_mod, hook, data, args.eval_batch_size)
            _log_blt_variant(int2_name, results[int2_name], "INT2")
            _save_blt_progress(out_path, args.model_id, args.bits, data["counts"], training_summary, results, t0, resume_stamp, runtime_env)


def _blt_resume_stamp(args: argparse.Namespace, runtime_env: dict) -> dict:
    """
    Build deterministic resume-stamp dictionary for BLT BRM training runs.
    """
    return {
        "model_id": args.model_id,
        "schedule": args.schedule,
        "bits": int(args.bits),
        "seed": int(args.seed),
        "steps": int(args.steps),
        "warmup_steps": int(args.warmup_steps),
        "decay_steps": int(args.decay_steps),
        "patience": int(args.patience),
        "eval_every": int(args.eval_every),
        "lr": float(args.lr),
        "batch_size": int(args.batch_size),
        "grad_accum": int(args.grad_accum),
        "train_docs": int(args.train_docs),
        "train_max_bytes": int(args.train_max_bytes),
        "alpha_n2": float(args.alpha_n2),
        "alpha_n4": float(args.alpha_n4),
        "router_conv_kernel": int(args.router_conv_kernel),
        "carry_mode": str(args.carry_mode),
        "per_stream_rate": True,
        "leak_free_mbpp": True,
        "isolated_patching": True,
        "transformers_git_sha": runtime_env["transformers_git_sha"],
    }


def main() -> None:
    """
    Train and evaluate verbatim official `goombalab/hnet` (BRM) across rate-distortion and
    order-pruning operating points vs. fixed-stride (`N=2`, `N=4`) and full ON on Meta BLT.
    """
    args, t0 = parse_args(), time.time()
    seed_everything(args.seed)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    runtime_env, dev = collect_runtime_env_metadata(), torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, tokenizer, patcher = load_blt_model(args.model_id, args.entropy_repo, dev, lut_device=args.lut_device)
    model.requires_grad_(False)
    import bytelatent.model.blt as blt_mod  # noqa: PLC0415

    if args.train_only == "yes" and args.smoke_only != "yes":
        data = {"counts": {}}
    else:
        data = load_unified_eval_data(
            args.data_dir, max_domain_docs=args.max_domain_docs, max_popqa=args.max_popqa,
            max_mc=args.max_mc, max_hellaswag=args.max_hellaswag, max_xwinograd=args.max_xwinograd, max_probe=-1,
        )
        print(f"[blt-brm] Unified dataset counts: {data['counts']}", flush=True)
    splits = build_multilingual_train_corpora_splits(args.data_dir, args.train_docs)
    corpora = {"en": (splits["en_train"], splits["en_val"]), "multilingual": (splits["multi_train"], splits["multi_val"])}

    if args.smoke_only == "yes":
        _run_blt_smoke_check(model, tokenizer, patcher, blt_mod, data, [t for _, t in splits["multi_train"]], args, dev)
    else:
        out_path, resume_stamp = args.out_dir / "blt_official_hnet_training.json", _blt_resume_stamp(args, runtime_env)
        prior = validate_or_init_resume_state(out_path, resume=(args.resume == "yes"), expected_model_id=args.model_id, expected_stamp=resume_stamp, empty_factory=lambda: {"results": {}, "training_summary": {}})
        results, training_summary = dict(prior.get("results", {})), dict(prior.get("training_summary", {}))
        if args.train_only != "yes" and "on" not in results:
            results["on"] = _eval_blt_suite(model, tokenizer, patcher, blt_mod, None, data, args.eval_batch_size)
            _save_blt_progress(out_path, args.model_id, args.bits, data["counts"], training_summary, results, t0, resume_stamp, runtime_env)
        _run_blt_schedule_loop(model, tokenizer, patcher, blt_mod, data, corpora, args, dev, out_path, results, training_summary, t0, resume_stamp, runtime_env)
        results_copy = Path("results") / f"{model_slug_from_id(args.model_id)}_official_hnet_training.json"
        results_copy.parent.mkdir(parents=True, exist_ok=True)
        if out_path.is_file():
            shutil.copy2(out_path, results_copy)
        print(f"[blt-brm] Saved {out_path} -> {results_copy} ({time.time() - t0:.1f}s)", flush=True)

    del model
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
