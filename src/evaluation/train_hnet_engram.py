"""
Unsupervised official `goombalab/hnet` dynamic chunking training for frozen-backbone Engram LLMs.

Uses verbatim `RoutingModule`, `ChunkLayer`, `DeChunkLayer`, `ste_func`, and `load_balancing_loss`
from `third_party/hnet` (Hwang, Wang & Gu, arXiv:2507.07955) with 100% of LLM backbone weights and
the giant CPU-pinned Engram table frozen. Trains strictly unsupervised on raw unlabeled text using:
    L = L_LM(next-token CE) + alpha_ratio * load_balancing_loss(router_output, N)
with native `p_t > 0.5` boundaries (no gate labels, no manual threshold, no custom adapter layers).
Also supports `--objective layer_recon` as a single-layer low-VRAM ablation with zero gate labels.

Usage:
    python -m evaluation.train_hnet_engram \
        --model-id Qwen/Qwen4-35B-A3B-FP8 \
        --data-dir .cache/data \
        --out-dir .cache/runs/qwen4_hnet \
        --objective lm \
        --train-scope router+engram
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
from transformers.models.qwen4_moe.modeling_qwen4_moe import apply_mask_to_padding_states

from evaluation.analyze_representations import PERTURBATION_MODES, read_jsonl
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
    load_multidomain_and_downstream,
)
from evaluation.engram_adapters import (
    analyze_hnet_concept_clustering,
    input_device,
    load_qwen_engram_model,
)
from evaluation.qwen4_router_ops import (
    ModeSpec,
    Qwen4ExtendedEngramController,
    quantize_engram_rows,
    sparse_gather_qwen4_engram,
)
from memory.official_hnet import (
    ChunkLayer,
    HNET_RATIO_LOSS_ALPHA,
    RoutingModule,
    RoutingModuleOutput,
    make_official_dechunk_layer,
    official_load_balancing_loss,
    ste_func,
)


# FineWeb-Edu docs 0..95 are reserved for held-out evaluation; training reads strictly from 100+.
TRAIN_DOC_START_INDEX = 100

# Maximum tokens per unlabeled training sequence.
TRAIN_MAX_TOKENS = 160


def engram_projection_params(ple: nn.Module) -> list[nn.Parameter]:
    """
    Return the existing GPU-resident Layer-2 PLE projection parameters, excluding the giant LUT.
    """
    return [param for name, param in ple.named_parameters() if not name.startswith("ple_embedding.")]


def snapshot_engram_projections(ple: nn.Module) -> dict[str, torch.Tensor]:
    """
    Copy existing Layer-2 PLE projection weights to CPU so each experiment starts from clean weights.
    """
    return {
        name: param.detach().cpu().clone()
        for name, param in ple.named_parameters()
        if not name.startswith("ple_embedding.")
    }


def restore_engram_projections(ple: nn.Module, snapshot: dict[str, torch.Tensor]) -> None:
    """
    Restore Layer-2 PLE projection weights from a CPU snapshot without touching `ple_embedding`.
    """
    with torch.no_grad():
        for name, param in ple.named_parameters():
            if name in snapshot:
                param.copy_(snapshot[name].to(device=param.device, dtype=param.dtype))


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
    directly around Qwen4 / Qwen3.8 Layer-2 PLE with zero invented adapter layers.
    """

    def __init__(
        self,
        hidden_size: int,
        hc_count: int = 4,
        bits: int = 4,
        fixed_stride: int | None = None,
    ) -> None:
        """
        Instantiate official H-Net dynamic chunking modules for Layer-2 PLE.

        Args:
            hidden_size: Per-stream model hidden dimension `D` (2048 on Qwen4).
            hc_count: Number of Hyper-Connection streams (4 on Qwen4).
            bits: Rowwise quantization bitwidth applied to gathered boundary embeddings (`4` or `8`).
            fixed_stride: Optional deterministic stride `N` for the rate-matched non-learned control.
        """
        super().__init__()
        self.hidden_size = int(hidden_size)
        self.hc_count = int(hc_count)
        self.bits = int(bits)
        self.fixed_stride = fixed_stride

        self.routing_module = RoutingModule(d_model=self.hidden_size)
        self.chunk_layer = ChunkLayer()
        self.dechunk_layer = make_official_dechunk_layer(
            d_model=self.hc_count * self.hidden_size,
            dtype=torch.float32,
        )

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
        Run existing PLE projections on boundary chunks, then restore via official `DeChunkLayer` + STE.
        """
        h_dtype = hidden_states.dtype
        embs_q = quantize_engram_rows(embs_chunk, self.bits).to(h_dtype)
        hidden_chunk, _, _, _ = self.chunk_layer(hidden_states, bpred.boundary_mask, mask=valid_mask)

        q_norm = ple.norm_query(hidden_chunk).unflatten(-1, (self.hc_count, self.hidden_size)).float()
        k_norm = ple.norm_key(ple.key_proj(embs_q)).unflatten(-1, (self.hc_count, self.hidden_size)).float()
        gate = (k_norm * q_norm).sum(dim=-1, keepdim=True) / math.sqrt(self.hidden_size)
        gate = torch.sigmoid(gate.abs().clamp_min(QWEN4_GATE_EPS).sqrt() * gate.sign())
        gv_chunk = (gate * ple.value_proj(embs_q).float().unsqueeze(-2)).flatten(-2)

        gv_dechunk = self.dechunk_layer(gv_chunk, bpred.boundary_mask, bpred.boundary_prob, mask=valid_mask)
        gv_ste = (gv_dechunk.float() * ste_func(bpred.selected_probs.float())).to(h_dtype)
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
    Early-exit sentinel raised right after Layer-2 PLE capture so deeper offloaded layers are skipped.
    """


class _TeacherCaptureHook:
    """
    Captures Layer-2 PLE inputs, full FP8 embeddings, and un-chunked PLE outputs for `--objective layer_recon`.
    """

    def __init__(self, ple: nn.Module, orig_fn) -> None:
        self.ple = ple
        self.orig_fn = orig_fn
        self.batches: list[dict[str, torch.Tensor]] = []

    def __call__(self, hidden_states: torch.Tensor, input_ids: torch.Tensor, cache, conv_mask: torch.Tensor | None = None, **kwargs) -> torch.Tensor:
        valid_mask = conv_mask.bool() if conv_mask is not None else torch.ones(input_ids.shape, device=hidden_states.device, dtype=torch.bool)
        ple_dev = self.ple.ple_embedding.ngram_embedding.weight.device
        embs = self.ple.ple_embedding(input_ids.to(ple_dev), cache, **kwargs).to(hidden_states.device)
        out = self.orig_fn(hidden_states, input_ids, cache, conv_mask=conv_mask, **kwargs)
        self.batches.append({
            "h_in": hidden_states.detach().to(dtype=torch.bfloat16, device="cpu"),
            "embs": embs.detach().to(dtype=torch.bfloat16, device="cpu"),
            "teacher": out.detach().to(dtype=torch.bfloat16, device="cpu"),
            "mask": valid_mask.detach().cpu(),
        })
        raise _StopAfterLayer2()


def _configure_trainable_params(
    model: nn.Module | None,
    ple: nn.Module,
    module: OfficialHNetQwenEngram,
    train_scope: str,
) -> list[nn.Parameter]:
    """
    Freeze 100% of LLM backbone and CPU LUT weights; enable gradients only on the chosen H-Net / PLE scope.
    """
    if model is not None:
        model.requires_grad_(False)
    ple.requires_grad_(False)
    module.requires_grad_(False)

    trainable: list[nn.Parameter] = []
    if module.fixed_stride is None:
        for param in module.routing_module.parameters():
            param.requires_grad_(True)
            trainable.append(param)

    if train_scope == "router+engram":
        for param in engram_projection_params(ple):
            param.requires_grad_(True)
            trainable.append(param)

    assert len(trainable) > 0, f"no trainable parameters for train_scope={train_scope}, fixed_stride={module.fixed_stride}"
    return trainable


def _set_lm_gradient_checkpointing(model: nn.Module, enabled: bool) -> None:
    """
    Toggle non-reentrant gradient checkpointing on the frozen language model for low-VRAM LM backprop.
    """
    lm = getattr(getattr(model, "model", model), "language_model", model)
    if enabled and hasattr(lm, "gradient_checkpointing_enable"):
        lm.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    elif not enabled and hasattr(lm, "gradient_checkpointing_disable"):
        lm.gradient_checkpointing_disable()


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
    logits = model(input_ids=ids, attention_mask=attn, use_cache=False).logits
    labels = ids[:, 1:].to(logits.device).masked_fill(attn[:, 1:].to(logits.device) == 0, -100)
    lm_loss = F.cross_entropy(logits[:, :-1].float().reshape(-1, logits.shape[-1]), labels.reshape(-1), ignore_index=-100)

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


def train_official_hnet_lm(
    model: nn.Module,
    tokenizer,
    ple: nn.Module,
    module: OfficialHNetQwenEngram,
    train_texts: list[str],
    compression_ratio: float,
    train_scope: str = "router+engram",
    steps: int = 200,
    batch_size: int = 4,
    lr: float = 3e-4,
    ratio_alpha: float = HNET_RATIO_LOSS_ALPHA,
    max_length: int = TRAIN_MAX_TOKENS,
) -> dict[str, float | int | str]:
    """
    Train verbatim official H-Net `RoutingModule` (+ optional existing PLE projections) unsupervised
    via next-token CE + official `load_balancing_loss` with 100% of LLM backbone weights frozen.
    """
    trainable = _configure_trainable_params(model, ple, module, train_scope)
    opt = torch.optim.AdamW(trainable, lr=lr, weight_decay=1e-2)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(steps, 1), eta_min=lr * 0.1)
    orig_fwd, hook, in_dev = ple.forward, OfficialHNetPLEHook(ple, module), input_device(model)
    ple.forward = hook
    _set_lm_gradient_checkpointing(model, True)
    module.train()

    lm_hist, ratio_hist, rate_hist = [], [], []
    n_batches = max(1, (len(train_texts) + batch_size - 1) // batch_size)
    for step in range(steps):
        start = (step % n_batches) * batch_size
        loss, lm_val, ratio_val, rate = _step_official_hnet_lm(
            model, tokenizer, hook, train_texts[start : start + batch_size], compression_ratio, ratio_alpha, max_length, in_dev
        )
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(trainable, 1.0)
        opt.step()
        sched.step()
        lm_hist.append(lm_val)
        ratio_hist.append(ratio_val)
        rate_hist.append(rate)

    _set_lm_gradient_checkpointing(model, False)
    ple.forward = orig_fwd
    module.eval()
    return _summarize_train_history("lm", "lm_loss", train_scope, compression_ratio, trainable, lm_hist, ratio_hist, rate_hist)


def capture_layer2_recon_batches(model, tokenizer, ple: nn.Module, texts: list[str], batch_size: int) -> list[dict[str, torch.Tensor]]:
    """
    Cache Layer-2 inputs, raw embeddings, and un-chunked PLE outputs once for `--objective layer_recon`.
    """
    orig_fwd = ple.forward
    cap = _TeacherCaptureHook(ple, orig_fwd)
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


def train_official_hnet_layer_recon(
    ple: nn.Module,
    module: OfficialHNetQwenEngram,
    cached_batches: list[dict[str, torch.Tensor]],
    device: torch.device,
    compression_ratio: float,
    train_scope: str = "router+engram",
    steps: int = 240,
    lr: float = 5e-4,
    ratio_alpha: float = HNET_RATIO_LOSS_ALPHA,
) -> dict[str, float]:
    """
    Low-VRAM single-layer ablation: train verbatim official H-Net `RoutingModule` (+ optional existing
    PLE projections) via Layer-2 output reconstruction + official `load_balancing_loss` (zero gate labels).
    """
    trainable = _configure_trainable_params(None, ple, module, train_scope)
    opt = torch.optim.AdamW(trainable, lr=lr, weight_decay=1e-2)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(steps, 1), eta_min=lr * 0.1)
    ple_dtype = next(ple.norm_conv.parameters()).dtype

    recon_hist, ratio_hist, rate_hist = [], [], []
    module.train()
    for step in range(steps):
        batch = cached_batches[step % len(cached_batches)]
        h_in = batch["h_in"].to(device=device, dtype=ple_dtype)
        embs = batch["embs"].to(device=device, dtype=ple_dtype)
        target, vm = batch["teacher"].to(device=device, dtype=torch.float32), batch["mask"].to(device=device)

        pred, bpred = module.forward_from_full_embs(ple, h_in, embs, vm, conv_mask=vm)
        p_val, t_val = pred.float()[vm], target[vm]
        recon_loss = F.mse_loss(p_val, t_val) + 0.25 * (1.0 - F.cosine_similarity(p_val, t_val, dim=-1)).mean()
        ratio_loss = official_load_balancing_loss(bpred, vm, compression_ratio) if module.fixed_stride is None else torch.zeros((), device=device)
        loss = recon_loss + ratio_alpha * ratio_loss

        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(trainable, 1.0)
        opt.step()
        sched.step()
        recon_hist.append(float(recon_loss.item()))
        ratio_hist.append(float(ratio_loss.item()))
        rate_hist.append(float(bpred.boundary_mask[vm].float().mean().item()))

    module.eval()
    return _summarize_train_history("layer_recon", "recon_loss", train_scope, compression_ratio, trainable, recon_hist, ratio_hist, rate_hist)


class OfficialHNetExperiment:
    """
    Runs unsupervised official H-Net training, rate-matched stride controls, cross-domain BPB,
    40-layer Noisy HellaSwag stability, 6-task downstream accuracy, and concept clustering.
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
        self.ple_snapshot = snapshot_engram_projections(self.ple)
        self.tap = LayerTapCollector(self.model)
        self.tap.attach()

        skip_hs = args.skip_hellaswag == "yes"
        skip_pq = args.skip_popqa == "yes"
        hs_cap = None if args.max_hellaswag < 0 else args.max_hellaswag
        self.data = load_multidomain_and_downstream(
            args.data_dir,
            args.max_mc,
            max(args.max_popqa, 0),
            args.max_domain_docs,
            0 if skip_hs else hs_cap,
        )
        if skip_hs:
            self.data["noisy_hellaswag"] = []
        if skip_pq:
            self.data["popqa"] = []
        fw_rows = read_jsonl(args.data_dir / "fineweb_edu_stream.jsonl", 0)
        train_start = 500 if len(fw_rows) >= 700 else TRAIN_DOC_START_INDEX
        self.train_texts = [row["text"][:1000] for row in fw_rows[train_start : train_start + args.train_docs]]
        assert len(self.train_texts) >= 64, f"expected >=64 unlabeled training docs after index {train_start}"

        self.cached_batches = None
        if args.objective == "layer_recon":
            self.ple.forward = self.ctrl._orig_forward
            self.cached_batches = capture_layer2_recon_batches(self.model, self.tokenizer, self.ple, self.train_texts, args.eval_batch_size)
            self.ple.forward = self.ctrl._wrapped_forward

    def _eval_domains_and_clusters(self, hook_or_ctrl, eval_spec: ModeSpec, is_hnet_hook: bool) -> tuple[dict, dict]:
        """
        Score 4-domain BPB and capture unsupervised H-Net concept clustering coherence.
        """
        domain_bpb, clustering = {}, {}
        for d_name, d_texts in self.data["domains"].items():
            if is_hnet_hook:
                hook_or_ctrl.record_clusters = True
            domain_bpb[d_name] = eval_bpb_stream(self.model, self.tokenizer, hook_or_ctrl, d_texts, eval_spec, self.args.eval_batch_size)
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
            eval_popqa_causal_bpb(self.model, self.tokenizer, hook_or_ctrl, self.data["popqa"], eval_spec, self.args.eval_batch_size)
            if self.data["popqa"]
            else {}
        )
        downstream = eval_downstream_suite(self.model, self.tokenizer, hook_or_ctrl, self.data, eval_spec, self.args.eval_batch_size)

        noisy_stab: list[dict] = []
        if self.data["noisy_hellaswag"] and self.args.max_stab >= 0:
            stab_rows = self.data["noisy_hellaswag"] if self.args.max_stab == 0 else self.data["noisy_hellaswag"][: self.args.max_stab]
            clean_texts = [r["ctx_clean"] for r in stab_rows]
            if not is_hnet_hook:
                hook_or_ctrl.spec = eval_spec
            hook_or_ctrl.reset_stats()
            clean_layers, _ = run_forward_collect_layers(self.model, self.tokenizer, self.tap, clean_texts, self.args.eval_batch_size, 128)
            pert_layers = {
                pmode: run_forward_collect_layers(
                    self.model, self.tokenizer, self.tap, [r["perturbations"][pmode] for r in stab_rows], self.args.eval_batch_size, 160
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

    def run_variant(
        self,
        compression_ratio: float,
        fixed_stride: int | None,
        ckpt_name: str | None,
        scope: str,
    ) -> tuple[dict, dict]:
        """
        Train one official H-Net (or stride control) variant from a clean PLE snapshot and evaluate it.
        """
        restore_engram_projections(self.ple, self.ple_snapshot)
        module = OfficialHNetQwenEngram(int(self.ple.hidden_size), int(self.ple.hc_count), self.args.bits, fixed_stride).to(self.ple_dev)

        if fixed_stride is not None and scope == "router":
            train_stats = {"objective": self.args.objective, "train_scope": scope, "compression_ratio": float(compression_ratio), "trainable_params": 0}
        elif self.args.objective == "lm":
            train_stats = train_official_hnet_lm(
                self.model, self.tokenizer, self.ple, module, self.train_texts, compression_ratio,
                scope, self.args.steps, self.args.train_batch_size, self.args.lr, self.args.ratio_alpha,
            )
        else:
            assert self.cached_batches is not None
            train_stats = train_official_hnet_layer_recon(
                self.ple, module, self.cached_batches, self.ple_dev, compression_ratio,
                scope, self.args.steps, self.args.lr, self.args.ratio_alpha,
            )

        if ckpt_name is not None and fixed_stride is None:
            torch.save(module.routing_module.state_dict(), self.args.out_dir / ckpt_name)
        return train_stats, self.evaluate_condition(OfficialHNetPLEHook(self.ple, module))

    def _variant_plan(self) -> list[tuple[str, float, int | None, str | None, str]]:
        """
        Build the ordered `(name, N, fixed_stride, ckpt_name, train_scope)` schedule.
        """
        plan: list[tuple[str, float, int | None, str | None, str]] = []
        if self.args.train_scope in ("router", "both"):
            plan.extend([
                ("hnet_n4_router_int4", 4.0, None, "hnet_router_n4.pt", "router"),
                ("hnet_n2_router_int4", 2.0, None, "hnet_router_n2.pt", "router"),
                ("fixed_stride_n4_router_int4", 4.0, 4, None, "router"),
            ])
        if self.args.train_scope in ("router+engram", "both"):
            plan.extend([
                ("hnet_n4_int4", 4.0, None, "hnet_router_n4_engram.pt", "router+engram"),
                ("hnet_n2_int4", 2.0, None, "hnet_router_n2_engram.pt", "router+engram"),
                ("fixed_stride_n4_int4", 4.0, 4, None, "router+engram"),
            ])
        return plan

    def _save_progress(self, out_path: Path, training_summary: dict, results: dict, t0: float) -> None:
        """
        Persist progressive training and evaluation results after each finished condition.
        """
        payload = {
            "model_id": self.args.model_id,
            "backbone_weights_trained": 0,
            "objective": self.args.objective,
            "train_scope": self.args.train_scope,
            "bits": self.args.bits,
            "ratio_alpha": self.args.ratio_alpha,
            "train_docs": len(self.train_texts),
            "dataset_counts": {
                "fineweb_en": len(self.data["domains"]["fineweb_en"]),
                "chinese_zh": len(self.data["domains"]["chinese_zh"]),
                "python_code": len(self.data["domains"]["python_code"]),
                "math_gsm8k": len(self.data["domains"]["math_gsm8k"]),
                "popqa": len(self.data["popqa"]),
                "arc_challenge": len(self.data["arc_challenge"]),
                "xwinograd_zh": len(self.data["xwinograd_zh"]),
                "nevir": len(self.data["nevir"]),
                "noisy_hellaswag": len(self.data["noisy_hellaswag"]),
            },
            "training_summary": training_summary,
            "results": results,
            "elapsed_seconds": time.time() - t0,
        }
        out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    def run(self) -> Path:
        """
        Execute official H-Net (`N=4`, `N=2`), fixed-stride-4 controls, plus ON and OFF baselines.
        """
        t0 = time.time()
        results: dict[str, dict] = {}
        training_summary: dict[str, dict] = {}
        out_path = self.args.out_dir / "official_hnet_engram_training.json"
        for name, ratio, stride, ckpt, scope in self._variant_plan():
            self.ple.forward = self.ctrl._orig_forward
            t_stats, e_res = self.run_variant(ratio, stride, ckpt, scope)
            training_summary[name], results[name] = t_stats, e_res
            l20 = e_res["noisy_stability"][20]["cos_mean"] if len(e_res["noisy_stability"]) > 20 else float("nan")
            print(
                f"[hnet] {name:28s} | rate={e_res['domain_bpb']['fineweb_en']['realized_lookup_rate']:.3f} | "
                f"EN={e_res['domain_bpb']['fineweb_en']['bpb']:.4f} | ZH={e_res['domain_bpb']['chinese_zh']['bpb']:.4f} | "
                f"mean_acc={e_res['downstream']['mean_6task_acc']:.3f} | L20_stab={l20:.3f}",
                flush=True,
            )
            self._save_progress(out_path, training_summary, results, t0)

        restore_engram_projections(self.ple, self.ple_snapshot)
        self.ple.forward = self.ctrl._wrapped_forward
        for base_name, base_spec in (("on", ModeSpec("on")), ("off", ModeSpec("off", "off"))):
            e_res = self.evaluate_condition(self.ctrl, base_spec)
            results[base_name] = e_res
            l20 = e_res["noisy_stability"][20]["cos_mean"] if len(e_res["noisy_stability"]) > 20 else float("nan")
            print(
                f"[hnet] {base_name:28s} | rate={e_res['domain_bpb']['fineweb_en']['realized_lookup_rate']:.3f} | "
                f"EN={e_res['domain_bpb']['fineweb_en']['bpb']:.4f} | ZH={e_res['domain_bpb']['chinese_zh']['bpb']:.4f} | "
                f"mean_acc={e_res['downstream']['mean_6task_acc']:.3f} | L20_stab={l20:.3f}",
                flush=True,
            )
            self._save_progress(out_path, training_summary, results, t0)

        print(f"[hnet] Saved {out_path} ({time.time() - t0:.1f}s)", flush=True)
        self.tap.detach()
        del self.model
        gc.collect()
        torch.cuda.empty_cache()
        return out_path


def parse_args() -> argparse.Namespace:
    """
    Parse CLI options for unsupervised official H-Net + Engram training.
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
    parser.add_argument("--train-scope", choices=("router", "router+engram", "both"), default="both")
    parser.add_argument("--bits", type=int, default=4)
    parser.add_argument("--steps", type=int, default=200)
    parser.add_argument("--train-docs", type=int, default=400)
    parser.add_argument("--train-batch-size", type=int, default=4)
    parser.add_argument("--eval-batch-size", type=int, default=16)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--ratio-alpha", type=float, default=HNET_RATIO_LOSS_ALPHA)
    parser.add_argument("--max-mc", type=int, default=0)
    parser.add_argument("--max-hellaswag", type=int, default=-1)
    parser.add_argument("--max-popqa", type=int, default=0)
    parser.add_argument("--max-domain-docs", type=int, default=0)
    parser.add_argument("--max-stab", type=int, default=256)
    parser.add_argument("--skip-hellaswag", choices=("yes", "no"), default="no")
    parser.add_argument("--skip-popqa", choices=("yes", "no"), default="no")
    return parser.parse_args()


def main() -> None:
    """
    Run the unsupervised official `goombalab/hnet` + Engram training and evaluation suite.
    """
    OfficialHNetExperiment(parse_args()).run()


if __name__ == "__main__":
    main()
