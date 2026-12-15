"""
Unsupervised official `goombalab/hnet` dynamic chunking (BRM) training for frozen-backbone Engram LLMs.

Uses verbatim `RoutingModule`, `ChunkLayer`, `DeChunkLayer`, `ste_func`, and `load_balancing_loss`
from `third_party/hnet` (Hwang, Wang & Gu, arXiv:2507.07955) with 100% of LLM backbone weights and
the giant CPU-pinned Engram table frozen. Trains strictly unsupervised on raw unlabeled text using:
    L = L_LM(next-token CE) + alpha_ratio * load_balancing_loss(router_output, N)
with native `p_t > 0.5` boundaries, Pre-Gate EMA dechunking (carrying retrieved memory vectors before
the native context gate), and full checkpoint persistence (`routing_module` + adapted PLE projections).

Usage:
    python -m evaluation.train_hnet_engram \
        --model-id Qwen/Qwen4-35B-A3B-FP8 \
        --data-dir .cache/data \
        --out-dir .cache/runs/qwen4_hnet \
        --objective lm
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import os
import shutil
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.utils.checkpoint as ckpt_utils
from transformers.models.qwen4_moe.modeling_qwen4_moe import apply_mask_to_padding_states

from data.eval_splits import (
    DEFAULT_DOMAIN_DOCS,
    DEFAULT_HELLASWAG_ROWS,
    DEFAULT_MC_ROWS,
    DEFAULT_POPQA_ROWS,
    DEFAULT_XWINOGRAD_ROWS,
    FINEWEB_TRAIN_START,
    build_multilingual_train_corpora,
    load_unified_eval_data,
)
from evaluation.analyze_representations import PERTURBATION_MODES
from evaluation.audit_qwen4_engram import (
    LayerTapCollector,
    QWEN4_GATE_EPS,
    run_forward_collect_layers,
    score_perturbation_curves,
)
from evaluation.audit_qwen4_reviewer_suite import (
    eval_bpb_stream,
    eval_downstream_suite,
    eval_popqa_causal_bpb,
)
from evaluation.engram_adapters import (
    analyze_hnet_concept_clustering,
    input_device,
    load_qwen_engram_model,
)
from evaluation.qwen4_router_ops import (
    ModeSpec,
    Qwen4ExtendedEngramController,
    engram_projection_params,
    quantize_engram_rows,
    restore_engram_projections,
    save_brm_checkpoint,
    snapshot_engram_projections,
    sparse_gather_qwen4_engram,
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
    make_wsd_scheduler,
    official_load_balancing_loss,
    select_rate_feasible_checkpoint,
    ste_func,
)


# First FineWeb-Edu document index reserved for training (disjoint from eval and calibration).
TRAIN_DOC_START_INDEX = FINEWEB_TRAIN_START

# Maximum tokens per unlabeled training sequence.
TRAIN_MAX_TOKENS = 256

# H-Net App. C outer-stage router learning-rate multiplier relative to pretrained PLE projections.
HNET_ROUTER_LR_MULT = 3.0


def _fixed_stride_routing_output(valid_mask: torch.Tensor, stride: int) -> RoutingModuleOutput:
    """
    Build a deterministic stride-`N` `RoutingModuleOutput` matching official `RoutingModule` schema.
    """
    bsz, seq_len = valid_mask.shape
    mask = ((torch.arange(seq_len, device=valid_mask.device) % stride) == 0).unsqueeze(0).expand(bsz, -1) & valid_mask
    p_pos = mask.float()
    boundary_prob = torch.stack((1.0 - p_pos, p_pos), dim=-1)
    selected_probs = torch.ones((bsz, seq_len, 1), device=valid_mask.device, dtype=torch.float32)
    return RoutingModuleOutput(
        boundary_prob=boundary_prob,
        boundary_mask=mask,
        selected_probs=selected_probs,
    )


class OfficialHNetQwenEngram(nn.Module):
    """
    Couples verbatim `goombalab/hnet` `RoutingModule`, `ChunkLayer`, `DeChunkLayer`, and `ste_func`
    directly around Qwen4 / Qwen3.8 Layer-2 PLE with Pre-Gate (default) or Post-Gate EMA dechunking.
    """

    def __init__(
        self,
        hidden_size: int,
        hc_count: int = 4,
        bits: int = 4,
        fixed_stride: int | None = None,
        dechunk_pos: str = "pre",
        ple_embed_dim: int | None = None,
    ) -> None:
        """
        Instantiate official H-Net dynamic chunking modules for Layer-2 PLE.

        Args:
            hidden_size: Per-stream model hidden dimension `D` (2048 on Qwen4).
            hc_count: Number of Hyper-Connection streams (4 on Qwen4).
            bits: Rowwise quantization bitwidth applied to gathered boundary embeddings (`4` or `8`).
            fixed_stride: Optional deterministic stride `N` for the rate-matched non-learned control.
            dechunk_pos: Placement of `DeChunkLayer` relative to the native gate (`"pre"` or `"post"`).
            ple_embed_dim: Raw PLE embedding width (defaults to `hidden_size`).
        """
        super().__init__()
        assert dechunk_pos in ("pre", "post"), f"unknown dechunk_pos: {dechunk_pos}"
        self.hidden_size = int(hidden_size)
        self.hc_count = int(hc_count)
        self.bits = int(bits)
        self.fixed_stride = fixed_stride
        self.dechunk_pos = dechunk_pos
        self.ple_embed_dim = int(ple_embed_dim if ple_embed_dim is not None else hidden_size)

        self.routing_module = RoutingModule(d_model=self.hidden_size)
        self.chunk_layer = ChunkLayer()
        dechunk_dim = self.ple_embed_dim if dechunk_pos == "pre" else (self.hc_count * self.hidden_size)
        self.dechunk_layer = make_official_dechunk_layer(d_model=dechunk_dim, dtype=torch.float32)

    def route(self, hidden_states: torch.Tensor, valid_mask: torch.Tensor) -> tuple[RoutingModuleOutput, torch.Tensor]:
        """
        Predict strictly causal chunk boundaries (`p_t > 0.5`) from stream-averaged Layer-0 states.
        """
        h0_mean = hidden_states.unflatten(-1, (self.hc_count, self.hidden_size)).mean(dim=-2)
        if self.fixed_stride is not None:
            return _fixed_stride_routing_output(valid_mask, self.fixed_stride), h0_mean
        return self.routing_module(h0_mean.float(), mask=valid_mask), h0_mean

    def apply_chunked_ple(
        self,
        ple: nn.Module,
        hidden_states: torch.Tensor,
        embs_chunk: torch.Tensor,
        bpred: RoutingModuleOutput,
        valid_mask: torch.Tensor,
        cache=None,
        conv_mask: torch.Tensor | None = None,
        kwargs: dict | None = None,
    ) -> torch.Tensor:
        """
        Apply Pre-Gate or Post-Gate `DeChunkLayer` + STE around Qwen4's native signed-sqrt gate and ShortConv.
        """
        h_dtype = hidden_states.dtype
        embs_q = quantize_engram_rows(embs_chunk, self.bits).to(h_dtype)
        ste_scale = ste_func(bpred.selected_probs.float())

        if self.dechunk_pos == "pre":
            embs_dechunk = self.dechunk_layer(embs_q.float(), bpred.boundary_mask, bpred.boundary_prob, mask=valid_mask)
            embs_ste = (embs_dechunk.float() * ste_scale).to(h_dtype)

            q_norm = ple.norm_query(hidden_states).unflatten(-1, (self.hc_count, self.hidden_size)).float()
            k_norm = ple.norm_key(ple.key_proj(embs_ste)).unflatten(-1, (self.hc_count, self.hidden_size)).float()
            gate = (k_norm * q_norm).sum(dim=-1, keepdim=True) / math.sqrt(self.hidden_size)
            gate = torch.sigmoid(gate.abs().clamp_min(QWEN4_GATE_EPS).sqrt() * gate.sign())
            gv_ste = (gate * ple.value_proj(embs_ste).float().unsqueeze(-2)).flatten(-2).to(h_dtype)
        else:
            hidden_chunk, _, _, _ = self.chunk_layer(hidden_states, bpred.boundary_mask, mask=valid_mask)
            q_norm = ple.norm_query(hidden_chunk).unflatten(-1, (self.hc_count, self.hidden_size)).float()
            k_norm = ple.norm_key(ple.key_proj(embs_q)).unflatten(-1, (self.hc_count, self.hidden_size)).float()
            gate = (k_norm * q_norm).sum(dim=-1, keepdim=True) / math.sqrt(self.hidden_size)
            gate = torch.sigmoid(gate.abs().clamp_min(QWEN4_GATE_EPS).sqrt() * gate.sign())
            gv_chunk = (gate * ple.value_proj(embs_q).float().unsqueeze(-2)).flatten(-2)

            gv_dechunk = self.dechunk_layer(gv_chunk, bpred.boundary_mask, bpred.boundary_prob, mask=valid_mask)
            gv_ste = (gv_dechunk.float() * ste_scale).to(h_dtype)

        gv_norm = ple.norm_conv(gv_ste)
        if conv_mask is not None:
            gv_ste = apply_mask_to_padding_states(gv_ste, conv_mask)
            gv_norm = apply_mask_to_padding_states(gv_norm, conv_mask)

        out = gv_ste + ple._short_conv(gv_norm, cache, **(kwargs or {}))
        return apply_mask_to_padding_states(out, conv_mask) if conv_mask is not None else out

    def forward_from_full_embs(
        self,
        ple: nn.Module,
        hidden_states: torch.Tensor,
        embs_full: torch.Tensor,
        valid_mask: torch.Tensor,
        cache=None,
        conv_mask: torch.Tensor | None = None,
        kwargs: dict | None = None,
    ) -> tuple[torch.Tensor, RoutingModuleOutput]:
        """
        Route, pack pre-fetched embeddings via verbatim `ChunkLayer`, and run chunked PLE + `DeChunkLayer`.
        """
        bpred, _ = self.route(hidden_states, valid_mask)
        embs_chunk, _, _, _ = self.chunk_layer(embs_full, bpred.boundary_mask, mask=valid_mask)
        out = self.apply_chunked_ple(ple, hidden_states, embs_chunk, bpred, valid_mask, cache, conv_mask, kwargs)
        return out, bpred

    def forward_sparse(
        self,
        ple: nn.Module,
        hidden_states: torch.Tensor,
        input_ids: torch.Tensor,
        valid_mask: torch.Tensor,
        cache=None,
        conv_mask: torch.Tensor | None = None,
        kwargs: dict | None = None,
    ) -> tuple[torch.Tensor, RoutingModuleOutput, torch.Tensor]:
        """
        Route and fetch Engram rows strictly at `boundary_mask` positions from Qwen4's CPU LUT.
        """
        bpred, h0_mean = self.route(hidden_states, valid_mask)
        if hasattr(ple, "ple_embedding") and hasattr(ple.ple_embedding, "ngram_embedding"):
            embs_chunk = sparse_gather_qwen4_engram(
                ple.ple_embedding,
                input_ids,
                bpred.boundary_mask,
                valid_mask,
                self.chunk_layer,
                hidden_states.device,
            )
        else:
            embs_full = ple.ple_embedding(input_ids, cache, **(kwargs or {})).to(hidden_states.device)
            embs_chunk, _, _, _ = self.chunk_layer(embs_full, bpred.boundary_mask, mask=valid_mask)

        out = self.apply_chunked_ple(ple, hidden_states, embs_chunk, bpred, valid_mask, cache, conv_mask, kwargs)
        return out, bpred, h0_mean


class OfficialHNetPLEHook:
    """
    Replaces `ple.forward` with `OfficialHNetQwenEngram` for training, evaluation, and chunk logging.
    """

    def __init__(self, ple: nn.Module, module: OfficialHNetQwenEngram) -> None:
        self.ple = ple
        self.module = module
        self.hits = 0
        self.total = 0
        self.last_routing_output: RoutingModuleOutput | None = None
        self.last_valid_mask: torch.Tensor | None = None
        self.record_clusters = False
        self.cluster_records: list[dict] = []

    def reset_stats(self) -> None:
        self.hits = 0
        self.total = 0
        self.cluster_records.clear()

    def realized_lookup_rate(self) -> float:
        return self.hits / max(self.total, 1)

    def __call__(
        self,
        hidden_states: torch.Tensor,
        input_ids: torch.Tensor,
        cache,
        conv_mask: torch.Tensor | None = None,
        **kwargs,
    ) -> torch.Tensor:
        valid_mask = (
            conv_mask.bool()
            if conv_mask is not None
            else torch.ones(input_ids.shape, device=hidden_states.device, dtype=torch.bool)
        )
        out, bpred, h0_mean = self.module.forward_sparse(
            self.ple,
            hidden_states,
            input_ids,
            valid_mask,
            cache=cache,
            conv_mask=conv_mask,
            kwargs=kwargs,
        )
        self.last_routing_output = bpred
        self.last_valid_mask = valid_mask
        self.hits += int(bpred.boundary_mask.sum().item())
        self.total += int(valid_mask.sum().item())

        if self.record_clusters and len(self.cluster_records) < 4:
            self.cluster_records.append({
                "input_ids": input_ids.detach().cpu().numpy(),
                "h0_mean": h0_mean.detach().float().cpu().numpy(),
                "mask": bpred.boundary_mask.detach().cpu().numpy(),
                "valid": valid_mask.detach().cpu().numpy(),
            })
        return out


class _StopAfterLayer2(Exception):
    """
    Early-exit sentinel raised right after Layer-2 PLE capture so deeper layers are skipped.
    """


class _TeacherCaptureHook:
    """
    Captures Layer-2 PLE inputs, full embeddings, and dense PLE outputs for `--objective layer_recon`,
    spilling each batch to SSD when `cache_dir` is given so host RAM stays constant.
    """

    def __init__(self, ple: nn.Module, orig_fn, cache_dir: Path | None = None) -> None:
        self.ple = ple
        self.orig_fn = orig_fn
        self.cache_dir = cache_dir
        self.batches: list[dict[str, torch.Tensor] | Path] = []
        if self.cache_dir is not None:
            self.cache_dir.mkdir(parents=True, exist_ok=True)

    def __call__(
        self,
        hidden_states: torch.Tensor,
        input_ids: torch.Tensor,
        cache,
        conv_mask: torch.Tensor | None = None,
        **kwargs,
    ) -> torch.Tensor:
        valid_mask = (
            conv_mask.bool()
            if conv_mask is not None
            else torch.ones(input_ids.shape, device=hidden_states.device, dtype=torch.bool)
        )
        ple_dev = self.ple.ple_embedding.ngram_embedding.weight.device
        embs = self.ple.ple_embedding(input_ids.to(ple_dev), cache, **kwargs).to(hidden_states.device)
        out = self.orig_fn(hidden_states, input_ids, cache, conv_mask=conv_mask, **kwargs)
        payload = {
            "h_in": hidden_states.detach().to(dtype=torch.bfloat16, device="cpu"),
            "embs": embs.detach().to(dtype=torch.bfloat16, device="cpu"),
            "teacher": out.detach().to(dtype=torch.bfloat16, device="cpu"),
            "mask": valid_mask.detach().cpu(),
        }
        if self.cache_dir is not None:
            out_file = self.cache_dir / f"batch_{len(self.batches):04d}.pt"
            torch.save(payload, out_file)
            self.batches.append(out_file)
        else:
            self.batches.append(payload)
        raise _StopAfterLayer2()


def _load_recon_batch(item: dict[str, torch.Tensor] | Path) -> dict[str, torch.Tensor]:
    """
    Load one cached Layer-2 batch from SSD path or return an in-memory dict directly.
    """
    return torch.load(item, map_location="cpu", weights_only=True) if isinstance(item, Path) else item


def mirror_output_dir(out_dir: Path) -> None:
    """
    Mirror saved JSONs and `.pt` checkpoints into Google Drive when mounted so zero progress is lost.
    """
    drive_env = os.environ.get("DRIVE_BACKUP_DIR", "").strip()
    drive_root = Path(drive_env) if drive_env else Path("/content/drive/MyDrive/Engram-Representation-Runs")
    if not drive_root.parent.is_dir():
        return
    dst = drive_root / out_dir.name
    dst.mkdir(parents=True, exist_ok=True)
    for src in out_dir.iterdir():
        if src.is_file() and src.suffix in (".json", ".pt", ".png"):
            shutil.copy2(src, dst / src.name)


def _configure_trainable_param_groups(
    model: nn.Module | None,
    ple: nn.Module,
    module: OfficialHNetQwenEngram,
    train_scope: str,
    base_lr: float,
    router_lr_mult: float = HNET_ROUTER_LR_MULT,
) -> tuple[list[dict], list[nn.Parameter]]:
    """
    Freeze 100% of LLM backbone and CPU LUT weights; group router (`3x` LR) and PLE (`1x` LR)
    with zero weight decay on norms, biases, and 1D convs per official H-Net `group_params`.
    """
    if model is not None:
        model.requires_grad_(False)
    ple.requires_grad_(False)
    module.requires_grad_(False)

    router_mod = module.routing_module if module.fixed_stride is None else None
    if router_mod is not None:
        router_mod.requires_grad_(True)

    engram_named: list[tuple[str, nn.Parameter]] = []
    if train_scope == "router+engram":
        engram_named = [(n, p) for n, p in ple.named_parameters() if not n.startswith("ple_embedding.")]
        for _, param in engram_named:
            param.requires_grad_(True)

    return build_hnet_param_groups(router_mod, engram_named, base_lr=base_lr, router_lr_mult=router_lr_mult)


def _configure_trainable_params(
    model: nn.Module | None,
    ple: nn.Module,
    module: OfficialHNetQwenEngram,
    train_scope: str,
) -> list[nn.Parameter]:
    """
    Backward-compatible helper returning flat list of trainable router/PLE parameters.
    """
    _, params = _configure_trainable_param_groups(model, ple, module, train_scope, base_lr=3e-4)
    return params


def _set_lm_gradient_checkpointing(model: nn.Module, enabled: bool) -> None:
    """
    Toggle non-reentrant gradient checkpointing on the frozen language model for low-VRAM LM backprop.
    """
    lm = getattr(getattr(model, "model", model), "language_model", model)
    if enabled and hasattr(lm, "gradient_checkpointing_enable"):
        lm.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    elif not enabled and hasattr(lm, "gradient_checkpointing_disable"):
        lm.gradient_checkpointing_disable()


class _RowLMHeadCE(nn.Module):
    """
    Checkpointed single-row `lm_head` cross-entropy helper avoiding full `[B, T, V]` float32 logits.
    """

    def __init__(self, lm_head: nn.Module) -> None:
        super().__init__()
        self.lm_head = lm_head

    def forward(self, row_hidden: torch.Tensor, row_labels: torch.Tensor) -> torch.Tensor:
        row_logits = self.lm_head(row_hidden).float()
        return F.cross_entropy(row_logits, row_labels, ignore_index=-100, reduction="sum")


def _compute_lm_ce_loss(
    model: nn.Module,
    ids: torch.Tensor,
    attn: torch.Tensor,
) -> torch.Tensor:
    """
    Compute exact next-token cross-entropy with checkpointed row-wise `lm_head` projection on Qwen4/3.8.
    """
    if hasattr(model, "model") and hasattr(model.model, "language_model") and hasattr(model, "lm_head"):
        hidden = model.model.language_model(input_ids=ids, attention_mask=attn, use_cache=False).last_hidden_state
        lm_dev = next(model.lm_head.parameters()).device
        shift_h = hidden[:, :-1].to(lm_dev)
        shift_labels = ids[:, 1:].to(lm_dev).masked_fill(attn[:, 1:].to(lm_dev) == 0, -100)
        n_valid = int((shift_labels != -100).sum().item())
        assert n_valid > 0, "training batch has zero valid next-token labels"

        row_ce = _RowLMHeadCE(model.lm_head)
        loss_sum = torch.zeros((), device=lm_dev, dtype=torch.float32)
        for row_idx in range(shift_h.shape[0]):
            loss_sum = loss_sum + ckpt_utils.checkpoint(
                row_ce,
                shift_h[row_idx],
                shift_labels[row_idx],
                use_reentrant=False,
            )
        return loss_sum / float(n_valid)

    logits = model(input_ids=ids, attention_mask=attn, use_cache=False).logits
    labels = ids[:, 1:].to(logits.device).masked_fill(attn[:, 1:].to(logits.device) == 0, -100)
    return F.cross_entropy(logits[:, :-1].float().reshape(-1, logits.shape[-1]), labels.reshape(-1), ignore_index=-100)


def _step_official_hnet_lm(
    model: nn.Module,
    tokenizer,
    hook: OfficialHNetPLEHook,
    texts: list[str],
    compression_ratio: float,
    ratio_alpha: float,
    max_length: int,
    in_dev: torch.device,
) -> tuple[torch.Tensor, float, float, float]:
    """
    Run one unsupervised next-token CE + official H-Net `load_balancing_loss` forward step.
    """
    enc = tokenizer(texts, return_tensors="pt", padding=True, truncation=True, max_length=max_length)
    ids, attn = enc["input_ids"].to(in_dev), enc["attention_mask"].to(in_dev)
    lm_loss = _compute_lm_ce_loss(model, ids, attn)

    assert hook.last_routing_output is not None and hook.last_valid_mask is not None
    bpred, vm = hook.last_routing_output, hook.last_valid_mask
    if hook.module.fixed_stride is None:
        ratio_loss = official_load_balancing_loss(bpred, vm, compression_ratio)
        total = lm_loss + ratio_alpha * ratio_loss.to(lm_loss.device)
    else:
        ratio_loss = torch.zeros((), device=lm_loss.device)
        total = lm_loss

    rate = float(bpred.boundary_mask[vm].float().mean().item())
    return total, float(lm_loss.item()), float(ratio_loss.item()), rate


def _summarize_train_history(
    objective: str,
    loss_key: str,
    train_scope: str,
    compression_ratio: float,
    trainable: list[nn.Parameter],
    loss_hist: list[float],
    ratio_hist: list[float],
    rate_hist: list[float],
) -> dict[str, float | int | str]:
    """
    Build the standardized training summary dictionary shared by LM and layer_recon objectives.
    """
    return {
        "objective": objective,
        "train_scope": train_scope,
        "compression_ratio": float(compression_ratio),
        "trainable_params": sum(p.numel() for p in trainable),
        f"{loss_key}_step_0": loss_hist[0],
        f"{loss_key}_final": loss_hist[-1],
        f"{loss_key}_mean_last20": float(np.mean(loss_hist[-20:])),
        "ratio_loss_step_0": ratio_hist[0],
        "ratio_loss_final": ratio_hist[-1],
        "lookup_rate_step_0": rate_hist[0],
        "lookup_rate_final": rate_hist[-1],
    }


def _split_train_val_items(items: list, val_frac: float = 0.10) -> tuple[list, list]:
    """
    Deterministically hold out the trailing 10% of unlabeled training items for validation selection.
    """
    if len(items) < 2:
        return list(items), list(items)
    n_val = max(1, int(round(len(items) * val_frac)))
    n_val = min(n_val, len(items) - 1)
    return list(items[:-n_val]), list(items[-n_val:])


def _snapshot_module_and_ple(
    module: OfficialHNetQwenEngram,
    ple: nn.Module,
    train_scope: str,
) -> dict[str, dict[str, torch.Tensor]]:
    """
    Copy trainable router and optional PLE projection weights to CPU for best-val restoration.
    """
    snap: dict[str, dict[str, torch.Tensor]] = {
        "router": {k: v.detach().cpu().clone() for k, v in module.routing_module.state_dict().items()}
    }
    if train_scope == "router+engram":
        snap["ple"] = snapshot_engram_projections(ple)
    return snap


def _restore_module_and_ple(
    module: OfficialHNetQwenEngram,
    ple: nn.Module,
    snap: dict[str, dict[str, torch.Tensor]],
) -> None:
    """
    Restore a CPU validation snapshot back into the router and optional PLE projections.
    """
    dev = next(module.routing_module.parameters()).device
    module.routing_module.load_state_dict({k: v.to(dev) for k, v in snap["router"].items()})
    if "ple" in snap:
        restore_engram_projections(ple, snap["ple"])


def _eval_layer_recon_val(
    ple: nn.Module,
    module: OfficialHNetQwenEngram,
    val_batches: list[dict[str, torch.Tensor]],
    device: torch.device,
    ple_dtype: torch.dtype,
) -> tuple[float, float]:
    """
    Compute mean Layer-2 reconstruction loss and realized lookup rate on held-out validation batches.
    """
    was_training = module.training
    module.eval()
    losses, hits, total = [], 0, 0
    with torch.no_grad():
        for raw_batch in val_batches:
            batch = _load_recon_batch(raw_batch)
            h_in = batch["h_in"].to(device=device, dtype=ple_dtype)
            embs = batch["embs"].to(device=device, dtype=ple_dtype)
            target = batch["teacher"].to(device=device, dtype=torch.float32)
            vm = batch["mask"].to(device=device)
            pred, bpred = module.forward_from_full_embs(ple, h_in, embs, vm, conv_mask=vm)
            p_val, t_val = pred.float()[vm], target[vm]
            loss = F.mse_loss(p_val, t_val) + 0.25 * (1.0 - F.cosine_similarity(p_val, t_val, dim=-1)).mean()
            losses.append(float(loss.item()))
            hits += int(bpred.boundary_mask[vm].sum().item())
            total += int(vm.sum().item())
    if was_training:
        module.train()
    return float(np.mean(losses)), float(hits / max(total, 1))


def train_official_hnet_lm(
    model: nn.Module,
    tokenizer,
    ple: nn.Module,
    module: OfficialHNetQwenEngram,
    train_texts: list[str],
    compression_ratio: float,
    train_scope: str = "router+engram",
    steps: int = 400,
    batch_size: int = 4,
    lr: float = 3e-4,
    ratio_alpha: float = HNET_RATIO_LOSS_ALPHA,
    max_length: int = TRAIN_MAX_TOKENS,
) -> dict[str, object]:
    """
    Train verbatim official H-Net `RoutingModule` (+ optional existing PLE projections) unsupervised
    via next-token CE + `load_balancing_loss` with WSD schedule, `3x/1x` LR, and dual rate control.
    """
    groups, trainable = _configure_trainable_param_groups(model, ple, module, train_scope, base_lr=lr)
    opt = torch.optim.AdamW(groups, betas=(0.9, 0.95), eps=1e-8)
    sched = make_wsd_scheduler(opt, total_steps=steps)
    dual = DualRateController(1.0 / float(compression_ratio), ratio_alpha, total_steps=steps)

    orig_fwd, hook, in_dev = ple.forward, OfficialHNetPLEHook(ple, module), input_device(model)
    ple.forward = hook
    _set_lm_gradient_checkpointing(model, True)
    module.train()

    lm_hist, ratio_hist, rate_hist = [], [], []
    n_batches = max(1, (len(train_texts) + batch_size - 1) // batch_size)
    for step in range(steps):
        start = (step % n_batches) * batch_size
        loss, lm_val, ratio_val, rate = _step_official_hnet_lm(
            model, tokenizer, hook, train_texts[start : start + batch_size],
            compression_ratio, dual.alpha, max_length, in_dev,
        )
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(trainable, 1.0)
        opt.step()
        sched.step()
        if module.fixed_stride is None:
            dual.update(step, rate)
        lm_hist.append(lm_val)
        ratio_hist.append(ratio_val)
        rate_hist.append(rate)

    _set_lm_gradient_checkpointing(model, False)
    ple.forward = orig_fwd
    module.eval()
    stats = _summarize_train_history("lm", "lm_loss", train_scope, compression_ratio, trainable, lm_hist, ratio_hist, rate_hist)
    stats["final_alpha"] = float(dual.alpha)
    return stats


def capture_layer2_recon_batches(
    model,
    tokenizer,
    ple: nn.Module,
    texts: list[str],
    batch_size: int,
    cache_dir: Path | None = None,
) -> list[dict[str, torch.Tensor] | Path]:
    """
    Cache Layer-2 inputs, raw embeddings, and dense PLE outputs once for `--objective layer_recon`,
    reusing existing SSD shard files when already present.
    """
    n_expected = (len(texts) + batch_size - 1) // batch_size
    if cache_dir is not None and cache_dir.is_dir():
        existing = sorted(cache_dir.glob("batch_*.pt"))
        if len(existing) == n_expected:
            print(f"[brm] Reusing {len(existing)} cached SSD recon batches in {cache_dir}", flush=True)
            return list(existing)

    orig_fwd = ple.forward
    cap = _TeacherCaptureHook(ple, orig_fwd, cache_dir=cache_dir)
    ple.forward = cap

    in_dev = input_device(model)
    for start in range(0, len(texts), batch_size):
        chunk = texts[start : start + batch_size]
        enc = tokenizer(chunk, return_tensors="pt", padding=True, truncation=True, max_length=TRAIN_MAX_TOKENS)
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
    return cap.batches


def _step_layer_recon(
    ple: nn.Module,
    module: OfficialHNetQwenEngram,
    raw_batch: dict[str, torch.Tensor] | Path,
    device: torch.device,
    ple_dtype: torch.dtype,
    compression_ratio: float,
    alpha: float,
) -> tuple[torch.Tensor, float, float, float]:
    """
    Run one Layer-2 reconstruction + official `load_balancing_loss` forward step.
    """
    batch = _load_recon_batch(raw_batch)
    h_in = batch["h_in"].to(device=device, dtype=ple_dtype)
    embs = batch["embs"].to(device=device, dtype=ple_dtype)
    target, vm = batch["teacher"].to(device=device, dtype=torch.float32), batch["mask"].to(device=device)
    pred, bpred = module.forward_from_full_embs(ple, h_in, embs, vm, conv_mask=vm)
    p_val, t_val = pred.float()[vm], target[vm]
    recon_loss = F.mse_loss(p_val, t_val) + 0.25 * (1.0 - F.cosine_similarity(p_val, t_val, dim=-1)).mean()
    ratio_loss = (
        official_load_balancing_loss(bpred, vm, compression_ratio)
        if module.fixed_stride is None
        else torch.zeros((), device=device)
    )
    rate = float(bpred.boundary_mask[vm].float().mean().item())
    return recon_loss + alpha * ratio_loss, float(recon_loss.item()), float(ratio_loss.item()), rate


def _record_val_check(
    val_records: list[dict],
    step: int,
    v_loss: float,
    v_rate: float,
    alpha: float,
    state: dict,
    target_rate: float,
    best_feasible_loss: float,
    stagnant: int,
) -> tuple[float, int]:
    """
    Record a held-out validation snapshot and update rate-feasible early-stopping counters.
    """
    val_records.append({
        "step": step + 1,
        "val_loss": v_loss,
        "val_rate": v_rate,
        "alpha": float(alpha),
        "state": state,
    })
    if abs(v_rate - target_rate) <= 0.03:
        stagnant = 0 if v_loss < best_feasible_loss - 1e-4 else (stagnant + 1)
        best_feasible_loss = min(best_feasible_loss, v_loss)
    return best_feasible_loss, stagnant


def _attach_val_summary(
    stats: dict[str, object],
    best: dict,
    val_records: list[dict],
    final_alpha: float,
    decay_start_step: int | None = None,
    stopped_step: int | None = None,
) -> dict[str, object]:
    """
    Attach constrained best-validation selection metadata, decay timeline, and curve to stats.
    """
    stats.update({
        "best_step": int(best["step"]),
        "best_val_loss": float(best["val_loss"]),
        "best_val_rate": float(best["val_rate"]),
        "final_alpha": float(final_alpha),
        "decay_start_step": int(decay_start_step) if decay_start_step is not None else None,
        "stopped_step": int(stopped_step) if stopped_step is not None else int(val_records[-1]["step"]),
        "val_curve": [{k: v for k, v in rec.items() if k != "state"} for rec in val_records],
    })
    return stats


def _should_eval_step(step: int, sched: ConvergenceWSDScheduler, eval_every: int) -> bool:
    """
    Return True when `step` should trigger a held-out validation snapshot.
    """
    cadence = min(eval_every, 50) if sched.in_decay(step) else eval_every
    return ((step + 1) % cadence == 0) or sched.is_finished(step + 1)


def _maybe_trigger_decay(
    tag: str,
    step: int,
    v_loss: float,
    v_rate: float,
    best_feasible: float,
    stagnant: int,
    patience: int,
    sched: ConvergenceWSDScheduler,
    dual: DualRateController,
) -> None:
    """
    Log held-out validation progress and trigger cosine decay + alpha freeze once patience expires.
    """
    phase = "decay" if sched.in_decay(step) else "stable"
    print(
        f"[{tag}] step={step + 1:5d} ({phase:6s}) | val_loss={v_loss:.5f} | "
        f"val_rate={v_rate:.4f} | alpha={dual.alpha:.4f} | stag={stagnant}/{patience}",
        flush=True,
    )
    if not sched.in_decay(step) and step >= sched.warmup_steps and stagnant >= patience:
        sched.trigger_decay(step + 1)
        dual.freeze()
        print(
            f"[{tag}] Triggered cosine decay at step {step + 1} "
            f"(best_val={best_feasible:.5f}, rate={v_rate:.4f}, alpha={dual.alpha:.4f})",
            flush=True,
        )


def _train_official_hnet_layer_recon_loop(
    ple: nn.Module,
    module: OfficialHNetQwenEngram,
    train_batches: list,
    val_batches: list,
    device: torch.device,
    ple_dtype: torch.dtype,
    compression_ratio: float,
    train_scope: str,
    trainable: list[nn.Parameter],
    opt: torch.optim.Optimizer,
    sched: ConvergenceWSDScheduler,
    dual: DualRateController,
    steps: int,
    eval_every: int,
    patience: int,
) -> tuple[list[float], list[float], list[float], list[dict], int]:
    """
    Execute convergence-triggered WSD Layer-2 reconstruction steps with a full cosine decay tail.
    """
    recon_hist, ratio_hist, rate_hist, val_records = [], [], [], []
    best_feasible_loss, stagnant, stopped_step = float("inf"), 0, 0
    for step in range(steps):
        sched.step(step)
        if sched.in_decay(step):
            dual.freeze()
        loss, r_val, l_val, rate = _step_layer_recon(
            ple, module, train_batches[step % len(train_batches)], device, ple_dtype, compression_ratio, dual.alpha,
        )
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(trainable, 1.0)
        opt.step()
        if module.fixed_stride is None:
            dual.update(step, rate)
        recon_hist.append(r_val)
        ratio_hist.append(l_val)
        rate_hist.append(rate)
        stopped_step = step + 1

        if _should_eval_step(step, sched, eval_every):
            v_loss, v_rate = _eval_layer_recon_val(ple, module, val_batches, device, ple_dtype)
            snap = _snapshot_module_and_ple(module, ple, train_scope)
            best_feasible_loss, stagnant = _record_val_check(
                val_records, step, v_loss, v_rate, dual.alpha, snap, dual.target_rate, best_feasible_loss, stagnant,
            )
            _maybe_trigger_decay("brm", step, v_loss, v_rate, best_feasible_loss, stagnant, patience, sched, dual)
        if sched.is_finished(step + 1):
            break
    return recon_hist, ratio_hist, rate_hist, val_records, stopped_step


def train_official_hnet_layer_recon(
    ple: nn.Module,
    module: OfficialHNetQwenEngram,
    cached_batches: list[dict[str, torch.Tensor]],
    device: torch.device,
    compression_ratio: float,
    train_scope: str = "router+engram",
    steps: int = 10000,
    lr: float = 3e-4,
    ratio_alpha: float = HNET_RATIO_LOSS_ALPHA,
    warmup_steps: int = 100,
    decay_steps: int = 400,
    patience: int = 6,
    eval_every: int = 100,
) -> dict[str, object]:
    """
    Single-layer low-VRAM training: optimize verbatim official H-Net `RoutingModule` (+ optional
    PLE projections) via Layer-2 reconstruction + convergence-triggered WSD + deadband dual rate.
    """
    train_batches, val_batches = _split_train_val_items(cached_batches, val_frac=0.10)
    groups, trainable = _configure_trainable_param_groups(None, ple, module, train_scope, base_lr=lr)
    opt = torch.optim.AdamW(groups, betas=(0.9, 0.95), eps=1e-8)
    eff_warmup = min(warmup_steps, max(1, steps // 10)) if steps >= 10 else 0
    eff_decay = min(decay_steps, max(1, steps // 4))
    eff_eval = min(eval_every, max(1, steps // 2))
    sched = ConvergenceWSDScheduler(opt, max_steps=steps, warmup_steps=eff_warmup, decay_steps=eff_decay)
    target_rate = 1.0 / float(compression_ratio)
    dual = DualRateController(target_rate, ratio_alpha, total_steps=steps, warmup_steps=eff_warmup)
    ple_dtype = next(ple.norm_conv.parameters()).dtype

    module.train()
    recon_hist, ratio_hist, rate_hist, val_records, stopped_step = _train_official_hnet_layer_recon_loop(
        ple, module, train_batches, val_batches, device, ple_dtype, compression_ratio, train_scope,
        trainable, opt, sched, dual, steps, eff_eval, patience,
    )

    best = select_rate_feasible_checkpoint(val_records, target_rate=target_rate, tol=0.03)
    _restore_module_and_ple(module, ple, best["state"])
    module.eval()
    stats = _summarize_train_history("layer_recon", "recon_loss", train_scope, compression_ratio, trainable, recon_hist, ratio_hist, rate_hist)
    return _attach_val_summary(stats, best, val_records, dual.alpha, sched.decay_start_step, stopped_step)


class OfficialHNetExperiment:
    """
    Runs unsupervised official H-Net (BRM) training, ablation variants, cross-domain BPB,
    PopQA, 6-task downstream accuracy, 40-layer Noisy HellaSwag stability, and concept clustering.
    """

    def __init__(self, args: argparse.Namespace) -> None:
        self.args = args
        self.args.out_dir.mkdir(parents=True, exist_ok=True)
        self.model, self.tokenizer = load_qwen_engram_model(
            args.model_id,
            args.offload_dir,
            args.gpu_layers,
            args.cpu_layers,
            args.cluster_auto == "yes",
        )
        self.tokenizer.padding_side = "right"
        self.model.requires_grad_(False)

        self.ctrl = Qwen4ExtendedEngramController(self.model)
        self.ple = self.ctrl.ple
        self.ple_dev = next(self.ple.norm_conv.parameters()).device
        self.ple_embed_dim = int(self.ple.value_proj.in_features)
        self.ple_snapshot = snapshot_engram_projections(self.ple)
        self.tap = LayerTapCollector(self.model)
        self.tap.attach()

        self.data = load_unified_eval_data(
            args.data_dir,
            max_domain_docs=args.max_domain_docs,
            max_popqa=args.max_popqa,
            max_mc=args.max_mc,
            max_hellaswag=args.max_hellaswag,
            max_xwinograd=args.max_xwinograd,
            max_probe=-1,
        )
        en_texts, multi_texts = build_multilingual_train_corpora(args.data_dir, args.train_docs)
        self.corpora = {"en": en_texts, "multilingual": multi_texts}
        self.cached_batches: dict[str, list[dict[str, torch.Tensor]]] = {}

    def _get_recon_batches(self, corpus_key: str) -> list[dict[str, torch.Tensor] | Path]:
        """
        Lazily capture Layer-2 teacher batches onto SSD for `--objective layer_recon` (0 GB host RAM).
        """
        if corpus_key not in self.cached_batches:
            restore_engram_projections(self.ple, self.ple_snapshot)
            self.ple.forward = self.ctrl._orig_forward
            cache_dir = self.args.offload_dir / "recon_cache" / corpus_key
            self.cached_batches[corpus_key] = capture_layer2_recon_batches(
                self.model,
                self.tokenizer,
                self.ple,
                self.corpora[corpus_key],
                self.args.train_batch_size,
                cache_dir=cache_dir,
            )
            self.ple.forward = self.ctrl._wrapped_forward
        return self.cached_batches[corpus_key]

    def _eval_domains_and_clusters(self, hook_or_ctrl, eval_spec: ModeSpec, is_hnet_hook: bool) -> tuple[dict, dict]:
        """
        Score 4-domain BPB and capture unsupervised H-Net concept clustering coherence.
        """
        domain_bpb, clustering = {}, {}
        for d_name, d_texts in self.data["domains"].items():
            if is_hnet_hook:
                hook_or_ctrl.record_clusters = True
            domain_bpb[d_name] = eval_bpb_stream(
                self.model,
                self.tokenizer,
                hook_or_ctrl,
                d_texts,
                eval_spec,
                self.args.eval_batch_size,
            )
            if is_hnet_hook:
                hook_or_ctrl.record_clusters = False
                recs = hook_or_ctrl.cluster_records
                clustering[d_name] = analyze_hnet_concept_clustering(
                    [r["input_ids"] for r in recs],
                    [r["h0_mean"] for r in recs],
                    [r["mask"] for r in recs],
                    [r["valid"] for r in recs],
                    self.tokenizer,
                    max_examples=6,
                )
        return domain_bpb, clustering

    def evaluate_condition(self, hook_or_ctrl, spec: ModeSpec | None = None) -> dict:
        """
        Evaluate 4-domain BPB, PopQA, 6 downstream tasks, Noisy HellaSwag stability, and clustering.
        """
        orig_fwd = self.ple.forward
        is_hnet_hook = isinstance(hook_or_ctrl, OfficialHNetPLEHook)
        eval_spec = ModeSpec("official_hnet") if is_hnet_hook else spec
        if is_hnet_hook:
            self.ple.forward = hook_or_ctrl

        domain_bpb, clustering = self._eval_domains_and_clusters(hook_or_ctrl, eval_spec, is_hnet_hook)
        popqa_bpb = (
            eval_popqa_causal_bpb(
                self.model,
                self.tokenizer,
                hook_or_ctrl,
                self.data["popqa"],
                eval_spec,
                self.args.eval_batch_size,
            )
            if self.data["popqa"]
            else {}
        )
        downstream = eval_downstream_suite(
            self.model,
            self.tokenizer,
            hook_or_ctrl,
            self.data,
            eval_spec,
            self.args.eval_batch_size,
        )

        noisy_stab: list[dict] = []
        if self.data["noisy_hellaswag"] and self.args.max_stab >= 0:
            stab_rows = (
                self.data["noisy_hellaswag"]
                if self.args.max_stab == 0
                else self.data["noisy_hellaswag"][: self.args.max_stab]
            )
            clean_texts = [row["ctx_clean"] for row in stab_rows]
            if not is_hnet_hook:
                hook_or_ctrl.spec = eval_spec
            hook_or_ctrl.reset_stats()
            clean_layers, _ = run_forward_collect_layers(
                self.model,
                self.tokenizer,
                self.tap,
                clean_texts,
                self.args.eval_batch_size,
                128,
            )
            pert_layers = {
                pmode: run_forward_collect_layers(
                    self.model,
                    self.tokenizer,
                    self.tap,
                    [row["perturbations"][pmode] for row in stab_rows],
                    self.args.eval_batch_size,
                    160,
                )[0]
                for pmode in PERTURBATION_MODES
            }
            noisy_stab = score_perturbation_curves(clean_layers, pert_layers)

        if is_hnet_hook:
            self.ple.forward = orig_fwd
        return {
            "domain_bpb": domain_bpb,
            "popqa_bpb": popqa_bpb,
            "downstream": downstream,
            "noisy_stability": noisy_stab,
            "concept_clustering": clustering,
        }

    def _probe_lm_backward_step(self) -> dict[str, object]:
        """
        Execute one live `OBJECTIVE=lm` step to test FP8Linear backward support, VRAM, and frozen weights.
        """
        lm_probe: dict[str, object] = {"gpu_layers": self.args.gpu_layers, "cpu_layers": self.args.cpu_layers}
        restore_engram_projections(self.ple, self.ple_snapshot)
        probe_mod = OfficialHNetQwenEngram(
            hidden_size=int(self.ple.hidden_size),
            hc_count=int(self.ple.hc_count),
            bits=self.args.bits,
            dechunk_pos="pre",
            ple_embed_dim=self.ple_embed_dim,
        ).to(self.ple_dev)

        embed_ref = self.model.model.language_model.embed_tokens.weight.detach().cpu().clone()
        lut_ref = self.ple.ple_embedding.ngram_embedding.weight[:8].detach().cpu().clone()
        trainable = _configure_trainable_params(self.model, self.ple, probe_mod, "router+engram")
        opt = torch.optim.AdamW(trainable, lr=self.args.lr, weight_decay=1e-2)
        hook = OfficialHNetPLEHook(self.ple, probe_mod)
        self.ple.forward = hook
        _set_lm_gradient_checkpointing(self.model, True)
        probe_mod.train()

        if torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats()
        t_step = time.time()
        try:
            loss, lm_val, ratio_val, rate = _step_official_hnet_lm(
                self.model, self.tokenizer, hook, self.corpora["multilingual"][: min(self.args.train_batch_size, 2)],
                4.0, self.args.ratio_alpha, TRAIN_MAX_TOKENS, input_device(self.model),
            )
            opt.zero_grad(set_to_none=True)
            loss.backward()
            router_gn = float(sum(p.grad.float().norm().item() for p in probe_mod.routing_module.parameters() if p.grad is not None))
            ple_gn = float(sum(p.grad.float().norm().item() for p in engram_projection_params(self.ple) if p.grad is not None))
            opt.step()
            lm_probe.update({
                "ok": True,
                "step_seconds": time.time() - t_step,
                "peak_vram_gb": (torch.cuda.max_memory_allocated() / 1e9) if torch.cuda.is_available() else 0.0,
                "lm_loss": lm_val,
                "ratio_loss": ratio_val,
                "lookup_rate": rate,
                "router_grad_norm": router_gn,
                "ple_grad_norm": ple_gn,
                "backbone_embed_unchanged": bool(torch.equal(embed_ref, self.model.model.language_model.embed_tokens.weight.detach().cpu())),
                "cpu_lut_unchanged": bool(torch.equal(lut_ref, self.ple.ple_embedding.ngram_embedding.weight[:8].detach().cpu())),
            })
        except Exception as exc:  # noqa: BLE001
            lm_probe.update({"ok": False, "step_seconds": time.time() - t_step, "error_type": type(exc).__name__, "error": str(exc)})
        finally:
            _set_lm_gradient_checkpointing(self.model, False)
            restore_engram_projections(self.ple, self.ple_snapshot)
            self.ple.forward = self.ctrl._wrapped_forward
        return lm_probe

    def run_smoke_check(self) -> Path:
        """
        Step 0 live sanity check: compare Pre-Gate vs Post-Gate carry on 32 EN docs + 64 PopQA rows
        and probe 1-step `OBJECTIVE=lm` backprop through native Qwen4 FP8 blocks.
        """
        restore_engram_projections(self.ple, self.ple_snapshot)
        self.ple.forward = self.ctrl._wrapped_forward

        en_sub, pq_sub = self.data["domains"]["fineweb_en"][:32], self.data["popqa"][:64]
        smoke_specs = [
            ModeSpec("on", "all", "zero", 8, 0.0, 1.0, "pre"),
            ModeSpec("fixed_stride_n4_pregate_int4", "fixed_stride", "ffill", 4, 0.0, 0.25, "pre"),
            ModeSpec("fixed_stride_n4_postgate_int4", "fixed_stride", "ffill", 4, 0.0, 0.25, "post"),
            ModeSpec("off", "off", "zero", 8, 0.0, 0.0, "pre"),
        ]
        gate_check = {}
        for spec in smoke_specs:
            en_res = eval_bpb_stream(self.model, self.tokenizer, self.ctrl, en_sub, spec, self.args.eval_batch_size)
            pq_res = eval_popqa_causal_bpb(self.model, self.tokenizer, self.ctrl, pq_sub, spec, self.args.eval_batch_size)
            gate_check[spec.name] = {"en_bpb": en_res["bpb"], "rate": en_res["realized_lookup_rate"], "popqa": pq_res}
            print(
                f"[smoke] {spec.name:30s} | rate={en_res['realized_lookup_rate']:.3f} | "
                f"EN={en_res['bpb']:.4f} | PopQA={pq_res['all_bpb']:.4f}",
                flush=True,
            )

        lm_probe = self._probe_lm_backward_step()
        out_path = self.args.out_dir / "qwen4_smoke_check.json"
        out_path.write_text(json.dumps({"model_id": self.args.model_id, "gate_check": gate_check, "lm_backward_probe": lm_probe}, indent=2), encoding="utf-8")
        print(f"[smoke] LM backward probe: {lm_probe}", flush=True)
        print(f"[smoke] Saved {out_path}", flush=True)
        return out_path

    def _train_variant_module(
        self,
        module: OfficialHNetQwenEngram,
        compression_ratio: float,
        fixed_stride: int | None,
        scope: str,
        dechunk_pos: str,
        corpus_key: str,
    ) -> dict[str, float | int | str]:
        """
        Optimize one BRM or stride-control module under `lm` or `layer_recon` and tag metadata.
        """
        if fixed_stride is not None and scope == "router":
            stats: dict[str, float | int | str] = {
                "objective": self.args.objective,
                "train_scope": scope,
                "compression_ratio": float(compression_ratio),
                "trainable_params": 0,
            }
        elif self.args.objective == "lm":
            stats = train_official_hnet_lm(
                self.model, self.tokenizer, self.ple, module, self.corpora[corpus_key], compression_ratio,
                scope, self.args.steps, self.args.train_batch_size, self.args.lr, self.args.ratio_alpha,
            )
        else:
            stats = train_official_hnet_layer_recon(
                self.ple, module, self._get_recon_batches(corpus_key), self.ple_dev, compression_ratio,
                scope, self.args.steps, self.args.lr, self.args.ratio_alpha,
                self.args.warmup_steps, self.args.decay_steps, self.args.patience, self.args.eval_every,
            )
        stats["dechunk_pos"] = dechunk_pos
        stats["corpus"] = corpus_key
        return stats

    def run_variant(
        self,
        name: str,
        compression_ratio: float,
        fixed_stride: int | None,
        ckpt_name: str | None,
        scope: str,
        dechunk_pos: str,
        corpus_key: str,
    ) -> tuple[dict, dict, OfficialHNetQwenEngram]:
        """
        Train one official H-Net (BRM) or matched stride control from a clean PLE snapshot and evaluate it.
        """
        restore_engram_projections(self.ple, self.ple_snapshot)
        module = OfficialHNetQwenEngram(
            hidden_size=int(self.ple.hidden_size),
            hc_count=int(self.ple.hc_count),
            bits=self.args.bits,
            fixed_stride=fixed_stride,
            dechunk_pos=dechunk_pos,
            ple_embed_dim=self.ple_embed_dim,
        ).to(self.ple_dev)
        train_stats = self._train_variant_module(module, compression_ratio, fixed_stride, scope, dechunk_pos, corpus_key)

        if ckpt_name is not None:
            save_brm_checkpoint(
                path=self.args.out_dir / ckpt_name,
                routing_module=module.routing_module if fixed_stride is None else None,
                ple=self.ple if scope == "router+engram" else None,
                metadata={
                    "name": name,
                    "compression_ratio": float(compression_ratio),
                    "fixed_stride": int(fixed_stride or 0),
                    "train_scope": scope,
                    "dechunk_pos": dechunk_pos,
                    "corpus": corpus_key,
                    "objective": self.args.objective,
                    "bits": int(self.args.bits),
                },
            )
        eval_res = {} if self.args.train_only == "yes" else self.evaluate_condition(OfficialHNetPLEHook(self.ple, module))
        return train_stats, eval_res, module

    def _eval_saved_int2_variant(self, module: OfficialHNetQwenEngram) -> dict:
        """
        Evaluate an already-trained BRM module under 2-bit table quantization (zero extra training).
        """
        orig_bits = module.bits
        module.bits = 2
        res = self.evaluate_condition(OfficialHNetPLEHook(self.ple, module))
        module.bits = orig_bits
        return res

    def _log_variant(self, name: str, e_res: dict) -> None:
        """
        Print a compact single-line summary for one completed Qwen4 BRM or baseline condition.
        """
        l20 = e_res["noisy_stability"][20]["cos_mean"] if len(e_res["noisy_stability"]) > 20 else float("nan")
        pq = e_res["popqa_bpb"].get("all_bpb", float("nan"))
        print(
            f"[brm] {name:28s} | rate={e_res['domain_bpb']['fineweb_en']['realized_lookup_rate']:.3f} | "
            f"EN={e_res['domain_bpb']['fineweb_en']['bpb']:.4f} | ZH={e_res['domain_bpb']['chinese_zh']['bpb']:.4f} | "
            f"PopQA={pq:.4f} | 6t={e_res['downstream']['mean_6task_acc']:.3f} | L20={l20:.3f}",
            flush=True,
        )

    def _variant_plan(self) -> list[tuple[str, float, int | None, str | None, str, str, str]]:
        """
        Build the ordered `(name, N, stride, ckpt_name, scope, dechunk_pos, corpus_key)` schedule.
        """
        canonical = [
            ("brm_n2_int4", 2.0, None, "brm_n2_int4.pt", "router+engram", "pre", "multilingual"),
            ("brm_n4_int4", 4.0, None, "brm_n4_int4.pt", "router+engram", "pre", "multilingual"),
        ]
        if self.args.schedule == "canonical":
            return canonical
        return canonical + [
            ("brm_n4_router_only_int4", 4.0, None, "brm_n4_router_only_int4.pt", "router", "pre", "multilingual"),
            ("brm_n4_postgate_int4", 4.0, None, "brm_n4_postgate_int4.pt", "router+engram", "post", "multilingual"),
            ("brm_n4_en_only_int4", 4.0, None, "brm_n4_en_only_int4.pt", "router+engram", "pre", "en"),
            ("fixed_stride_n4_engram_int4", 4.0, 4, "fixed_stride_n4_engram_int4.pt", "router+engram", "pre", "multilingual"),
        ]

    def _save_progress(self, out_path: Path, training_summary: dict, results: dict, t0: float) -> None:
        """
        Persist progressive training and evaluation results after each finished condition.
        """
        payload = {
            "model_id": self.args.model_id,
            "backbone_weights_trained": 0,
            "objective": self.args.objective,
            "schedule": self.args.schedule,
            "bits": self.args.bits,
            "ratio_alpha": self.args.ratio_alpha,
            "train_docs_en": len(self.corpora["en"]),
            "train_docs_multilingual": len(self.corpora["multilingual"]),
            "dataset_counts": self.data["counts"],
            "training_summary": training_summary,
            "results": results,
            "elapsed_seconds": time.time() - t0,
        }
        out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        mirror_output_dir(out_path.parent)

    def run(self) -> Path:
        """
        Execute the smoke check or full BRM training + ablation suite with incremental checkpointing.
        """
        if self.args.smoke_only == "yes":
            out_path = self.run_smoke_check()
        else:
            t0 = time.time()
            out_path = self.args.out_dir / "official_hnet_engram_training.json"
            prior = json.loads(out_path.read_text(encoding="utf-8")) if (self.args.resume == "yes" and out_path.is_file()) else {}
            results, training_summary = dict(prior.get("results", {})), dict(prior.get("training_summary", {}))

            for name, ratio, stride, ckpt, scope, dechunk_pos, corpus_key in self._variant_plan():
                ckpt_exists = ckpt is None or (self.args.out_dir / ckpt).is_file()
                if self.args.train_only == "yes" and ckpt is not None and ckpt_exists and self.args.resume == "yes":
                    print(f"[brm] Skipping already-saved checkpoint: {ckpt}", flush=True)
                    continue
                if name in results and ckpt_exists:
                    print(f"[brm] Skipping completed variant: {name}", flush=True)
                    continue
                self.ple.forward = self.ctrl._orig_forward
                t_stats, e_res, trained_mod = self.run_variant(name, ratio, stride, ckpt, scope, dechunk_pos, corpus_key)
                training_summary[name] = t_stats
                if self.args.train_only == "yes":
                    print(
                        f"[brm-train] {name:28s} | best_step={t_stats.get('best_step')} "
                        f"| val_loss={t_stats.get('best_val_loss', float('nan')):.4f} "
                        f"| val_rate={t_stats.get('best_val_rate', float('nan')):.3f}",
                        flush=True,
                    )
                    self._save_progress(out_path, training_summary, results, t0)
                    continue
                results[name] = e_res
                self._log_variant(name, results[name])
                self._save_progress(out_path, training_summary, results, t0)
                if name == "brm_n4_int4" and "brm_n4_int2" not in results:
                    results["brm_n4_int2"] = self._eval_saved_int2_variant(trained_mod)
                    self._log_variant("brm_n4_int2", results["brm_n4_int2"])
                    self._save_progress(out_path, training_summary, results, t0)

            if self.args.train_only != "yes":
                restore_engram_projections(self.ple, self.ple_snapshot)
                self.ple.forward = self.ctrl._wrapped_forward
                for base_name, base_spec in (("on", ModeSpec("on")), ("off", ModeSpec("off", "off"))):
                    if base_name in results:
                        continue
                    results[base_name] = self.evaluate_condition(self.ctrl, base_spec)
                    self._log_variant(base_name, results[base_name])
                    self._save_progress(out_path, training_summary, results, t0)
            print(f"[brm] Saved {out_path} ({time.time() - t0:.1f}s)", flush=True)

        self.tap.detach()
        del self.model
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        return out_path


def parse_args() -> argparse.Namespace:
    """
    Parse CLI options for unsupervised official H-Net (BRM) training on Qwen4 / Qwen3.8.
    """
    parser = argparse.ArgumentParser(description="Train verbatim official H-Net dynamic chunking on frozen Engram LLMs.")
    parser.add_argument("--model-id", default="Qwen/Qwen4-35B-A3B-FP8")
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--offload-dir", type=Path, default=Path("/content/offload"))
    parser.add_argument("--gpu-layers", type=int, default=40)
    parser.add_argument("--cpu-layers", type=int, default=0)
    parser.add_argument("--cluster-auto", choices=("yes", "no"), default="no")
    parser.add_argument("--objective", choices=("lm", "layer_recon"), default="lm")
    parser.add_argument("--schedule", choices=("full", "canonical"), default="full")
    parser.add_argument("--bits", type=int, default=4)
    parser.add_argument("--steps", type=int, default=10000)
    parser.add_argument("--warmup-steps", type=int, default=100)
    parser.add_argument("--decay-steps", type=int, default=400)
    parser.add_argument("--patience", type=int, default=6)
    parser.add_argument("--eval-every", type=int, default=100)
    parser.add_argument("--train-docs", type=int, default=3200)
    parser.add_argument("--train-batch-size", type=int, default=8)
    parser.add_argument("--eval-batch-size", type=int, default=16)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--ratio-alpha", type=float, default=HNET_RATIO_LOSS_ALPHA)
    parser.add_argument("--max-domain-docs", type=int, default=DEFAULT_DOMAIN_DOCS)
    parser.add_argument("--max-popqa", type=int, default=DEFAULT_POPQA_ROWS)
    parser.add_argument("--max-mc", type=int, default=DEFAULT_MC_ROWS)
    parser.add_argument("--max-hellaswag", type=int, default=DEFAULT_HELLASWAG_ROWS)
    parser.add_argument("--max-xwinograd", type=int, default=DEFAULT_XWINOGRAD_ROWS)
    parser.add_argument("--max-stab", type=int, default=160)
    parser.add_argument("--resume", choices=("yes", "no"), default="yes")
    parser.add_argument("--smoke-only", choices=("yes", "no"), default="no")
    parser.add_argument("--train-only", choices=("yes", "no"), default="no")
    return parser.parse_args()


def main() -> None:
    """
    Run the unsupervised official `goombalab/hnet` (BRM) training and evaluation suite.
    """
    OfficialHNetExperiment(parse_args()).run()


if __name__ == "__main__":
    main()
