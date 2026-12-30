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
import copy
import gc
import hashlib
import json
import math
import os
import random
import shutil
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.utils.checkpoint as ckpt_utils

from data.eval_splits import (
    FINEWEB_TRAIN_START,
    build_multilingual_train_corpora,
    build_multilingual_train_corpora_splits,
    read_jsonl_rows,
)
from evaluation.acl_bootstrap_stats import (
    collect_runtime_env_metadata,
    json_sha256,
    model_slug_from_id,
    save_json_atomic,
    validate_or_init_resume_state,
)
from evaluation.acl_qwen4_scorers import score_qwen4_bpb_stream
from evaluation.engram_adapters import (
    input_device,
    load_qwen_engram_model,
)
from evaluation.qwen4_router_ops import (
    ModeSpec,
    QWEN4_GATE_EPS,
    Qwen4ExtendedEngramController,
    apply_mask_to_padding_states,
    engram_projection_params,
    expand_chunked_ffill,
    quantize_engram_rows,
    restore_engram_projections,
    save_brm_checkpoint,
    snapshot_engram_projections,
    sparse_gather_qwen4_engram,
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
    make_wsd_scheduler,
    official_load_balancing_loss,
    prune_val_record_states,
    select_rate_feasible_checkpoint,
    ste_func,
)


# First FineWeb-Edu document index reserved for training (disjoint from eval and calibration).
TRAIN_DOC_START_INDEX = FINEWEB_TRAIN_START

# Maximum tokens per unlabeled training sequence.
TRAIN_MAX_TOKENS = 256

# H-Net App. C outer-stage router learning-rate multiplier relative to pretrained PLE projections.
HNET_ROUTER_LR_MULT = 3.0

# Canonical training domain tags for per-stream rate balancing.
TRAIN_STREAM_NAMES = ("en", "zh", "code")
TRAIN_STREAM_TO_ID = {name: idx for idx, name in enumerate(TRAIN_STREAM_NAMES)}


def seed_everything(seed: int) -> None:
    """
    Seed Python, NumPy, and PyTorch RNGs deterministically across CPU and CUDA.
    """
    random.seed(int(seed))
    np.random.seed(int(seed))
    torch.manual_seed(int(seed))
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(int(seed))


def compute_per_stream_ratio_loss(
    bpred: RoutingModuleOutput,
    valid_mask: torch.Tensor,
    domain_tags: list[str] | None,
    compression_ratio: float,
    dual: DualRateController | PerStreamDualRateController,
) -> tuple[torch.Tensor, float, dict[str, float]]:
    """
    Compute weighted `official_load_balancing_loss` separately per training domain stream in a batch.
    """
    dev = valid_mask.device
    if not isinstance(dual, PerStreamDualRateController) or not domain_tags:
        r_loss = official_load_balancing_loss(bpred, valid_mask, compression_ratio)
        rate = float(bpred.boundary_mask[valid_mask].float().mean().item())
        return dual.alpha * r_loss, float(r_loss.item()), {"all": rate}

    bsz = int(valid_mask.shape[0])
    weighted_sum = torch.zeros((), device=dev, dtype=torch.float32)
    unweighted_sum = 0.0
    stream_rates: dict[str, float] = {}
    for s_name in sorted(set(domain_tags)):
        idx = [i for i, tag in enumerate(domain_tags) if tag == s_name]
        row_t = torch.tensor(idx, device=dev, dtype=torch.long)
        sub_bpred = RoutingModuleOutput(
            boundary_prob=bpred.boundary_prob[row_t],
            boundary_mask=bpred.boundary_mask[row_t],
            selected_probs=bpred.selected_probs[row_t],
        )
        sub_vm = valid_mask[row_t]
        s_loss = official_load_balancing_loss(sub_bpred, sub_vm, compression_ratio)
        w = len(idx) / float(max(bsz, 1))
        alpha_s = dual.alpha_for(s_name) if s_name in dual.controllers else dual.mean_alpha()
        weighted_sum = weighted_sum + (alpha_s * w) * s_loss
        unweighted_sum += w * float(s_loss.item())
        stream_rates[s_name] = float(sub_bpred.boundary_mask[sub_vm].float().mean().item())
    return weighted_sum, unweighted_sum, stream_rates


def resolve_train_engram_out_dir(model_id: str, out_dir: str | Path) -> Path:
    """
    Resolve a model-scoped training output directory when `--out-dir auto` is requested.
    """
    if str(out_dir).strip().lower() == "auto":
        return Path(".cache/runs") / f"{model_slug_from_id(model_id)}_hnet_conv"
    return Path(out_dir)


def recon_cache_dir(
    out_dir: Path,
    model_id: str,
    corpus_key: str,
    max_tokens: int,
    batch_size: int,
) -> Path:
    """
    Return the model- and corpus-scoped SSD directory storing Layer-2 teacher reconstruction batches.
    """
    slug = model_slug_from_id(model_id)
    return out_dir / "recon_cache" / f"{slug}_{corpus_key}_t{int(max_tokens)}_b{int(batch_size)}"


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
    directly around Qwen4 Layer-2 PLE with Pre-Gate (default) or Post-Gate EMA dechunking.
    """

    def __init__(
        self,
        hidden_size: int,
        hc_count: int = 4,
        bits: int = 4,
        fixed_stride: int | None = None,
        dechunk_pos: str = "pre",
        ple_embed_dim: int | None = None,
        carry_mode: str = "ema",
    ) -> None:
        """
        Instantiate official H-Net dynamic chunking modules for Layer-2 PLE.
        """
        super().__init__()
        assert dechunk_pos in ("pre", "post"), f"unknown dechunk_pos: {dechunk_pos}"
        assert carry_mode in ("ema", "ste_ffill", "ffill"), f"unknown carry_mode: {carry_mode}"
        self.hidden_size = int(hidden_size)
        self.hc_count = int(hc_count)
        self.bits = int(bits)
        self.fixed_stride = fixed_stride
        self.dechunk_pos = dechunk_pos
        self.carry_mode = str(carry_mode)
        self.ple_embed_dim = int(ple_embed_dim if ple_embed_dim is not None else hidden_size)

        self.routing_module = RoutingModule(d_model=self.hidden_size)
        self.chunk_layer = ChunkLayer()
        dechunk_dim = self.ple_embed_dim if dechunk_pos == "pre" else (self.hc_count * self.hidden_size)
        self.dechunk_layer = make_official_dechunk_layer(d_model=dechunk_dim, dtype=torch.float32)

    def _carry_chunked(
        self,
        chunk_vals: torch.Tensor,
        bpred: RoutingModuleOutput,
        valid_mask: torch.Tensor,
    ) -> torch.Tensor:
        """
        Reconstruct sequence-length vectors via H-Net EMA, exact forward-fill, or straight-through forward-fill.
        """
        if self.carry_mode == "ffill":
            return expand_chunked_ffill(chunk_vals, bpred.boundary_mask)
        if self.carry_mode == "ste_ffill":
            z_ffill = expand_chunked_ffill(chunk_vals, bpred.boundary_mask)
            if not torch.is_grad_enabled():
                return z_ffill
            z_ema = self.dechunk_layer(chunk_vals, bpred.boundary_mask, bpred.boundary_prob, mask=valid_mask)
            return z_ffill + (z_ema - z_ema.detach())
        return self.dechunk_layer(chunk_vals, bpred.boundary_mask, bpred.boundary_prob, mask=valid_mask)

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
        Apply Pre-Gate or Post-Gate dechunking + STE around Qwen4's native signed-sqrt gate and ShortConv.
        """
        h_dtype = hidden_states.dtype
        pe = getattr(ple, "ple_embedding", None)
        n_heads = int(getattr(pe, "ngram_size", 3) - 1) * int(getattr(pe, "heads_per_ngram", 8))
        if self.ple_embed_dim % max(n_heads, 1) != 0:
            n_heads = 1
        embs_q = quantize_engram_rows(embs_chunk, self.bits, num_heads=n_heads).to(h_dtype)
        ste_scale = ste_func(bpred.selected_probs.float())

        if self.dechunk_pos == "pre":
            embs_dechunk = self._carry_chunked(embs_q.float(), bpred, valid_mask)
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

            gv_dechunk = self._carry_chunked(gv_chunk, bpred, valid_mask)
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


class _PrecomputedEmbStub(nn.Module):
    """
    Lightweight stub replacing `ple.ple_embedding` inside a frozen `teacher_ple` clone to inject cached embeddings.
    """

    def __init__(self) -> None:
        super().__init__()
        self.embs: torch.Tensor | None = None

    def forward(self, input_ids: torch.Tensor, cache=None, **kwargs) -> torch.Tensor:
        del input_ids, cache, kwargs
        assert self.embs is not None
        return self.embs


def _build_frozen_teacher_ple(ple: nn.Module) -> nn.Module:
    """
    Clone `ple`'s lightweight GPU projections without its CPU LUT so dense teachers recompute bit-identically on GPU.
    """
    saved_emb = ple.ple_embedding
    saved_fwd = ple.__dict__.pop("forward", None)
    ple.ple_embedding = _PrecomputedEmbStub()
    try:
        teacher = copy.deepcopy(ple)
    finally:
        ple.ple_embedding = saved_emb
        if saved_fwd is not None:
            ple.__dict__["forward"] = saved_fwd
    teacher.requires_grad_(False).eval()
    return teacher


def _compute_frozen_ple_teacher(
    teacher_ple: nn.Module,
    h_in: torch.Tensor,
    embs: torch.Tensor,
    vm: torch.Tensor,
) -> torch.Tensor:
    """
    Recompute exact dense PLE teacher outputs on GPU using the frozen base `teacher_ple` clone.
    """
    stub = teacher_ple.ple_embedding
    assert isinstance(stub, _PrecomputedEmbStub)
    stub.embs = embs
    try:
        with torch.no_grad():
            return teacher_ple(h_in, None, None, conv_mask=vm).float()
    finally:
        stub.embs = None


class _TeacherCaptureHook:
    """
    Captures Layer-2 PLE inputs and full embeddings for `--objective layer_recon`,
    spilling valid-only packed tensors to SSD (omitting recomputable teachers) when `cache_dir` is given.
    """

    def __init__(self, ple: nn.Module, orig_fn, cache_dir: Path | None = None) -> None:
        self.ple = ple
        self.orig_fn = orig_fn
        self.cache_dir = cache_dir
        self.current_domain_ids: torch.Tensor | None = None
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
        if self.cache_dir is not None:
            payload: dict[str, torch.Tensor] = {
                "h_in_packed": hidden_states.detach()[valid_mask].to(dtype=torch.bfloat16, device="cpu"),
                "embs_packed": embs.detach()[valid_mask].to(dtype=torch.bfloat16, device="cpu"),
                "mask": valid_mask.detach().cpu(),
            }
        else:
            out = self.orig_fn(hidden_states, input_ids, cache, conv_mask=conv_mask, **kwargs)
            payload = {
                "h_in": hidden_states.detach().to(dtype=torch.bfloat16, device="cpu"),
                "embs": embs.detach().to(dtype=torch.bfloat16, device="cpu"),
                "teacher": out.detach().to(dtype=torch.bfloat16, device="cpu"),
                "mask": valid_mask.detach().cpu(),
            }
        if self.current_domain_ids is not None:
            payload["domain_ids"] = self.current_domain_ids.detach().cpu()
        if self.cache_dir is not None:
            out_file = self.cache_dir / f"batch_{len(self.batches):04d}.pt"
            torch.save(payload, out_file)
            self.batches.append(out_file)
        else:
            self.batches.append(payload)
        raise _StopAfterLayer2()


def _load_recon_batch(item: dict[str, torch.Tensor] | Path) -> dict[str, torch.Tensor]:
    """
    Load one cached Layer-2 batch from SSD path (unpacking valid-only tensors if packed) or return an in-memory dict.
    """
    raw = torch.load(item, map_location="cpu", weights_only=True) if isinstance(item, Path) else item
    if "h_in_packed" not in raw:
        return raw
    mask = raw["mask"].bool()
    h_p, e_p = raw["h_in_packed"], raw["embs_packed"]
    h_in = torch.zeros((*mask.shape, h_p.shape[-1]), dtype=h_p.dtype)
    embs = torch.zeros((*mask.shape, e_p.shape[-1]), dtype=e_p.dtype)
    h_in[mask] = h_p
    embs[mask] = e_p
    out: dict[str, torch.Tensor] = {"h_in": h_in, "embs": embs, "mask": mask}
    if "domain_ids" in raw:
        out["domain_ids"] = raw["domain_ids"]
    return out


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


def _decode_batch_domain_tags(batch: dict[str, torch.Tensor]) -> list[str] | None:
    """
    Decode optional integer `domain_ids` tensor inside a cached recon batch back to stream tag names.
    """
    if "domain_ids" not in batch:
        return None
    ids = batch["domain_ids"].tolist()
    return [TRAIN_STREAM_NAMES[int(i)] for i in ids]


def _eval_layer_recon_val(
    ple: nn.Module,
    module: OfficialHNetQwenEngram,
    val_batches: list[dict[str, torch.Tensor]],
    device: torch.device,
    ple_dtype: torch.dtype,
    teacher_ple: nn.Module | None = None,
) -> tuple[float, float, dict[str, float]]:
    """
    Compute mean Layer-2 reconstruction loss, overall lookup rate, and per-stream validation rates.
    """
    was_training = module.training
    module.eval()
    losses, hits, total = [], 0, 0
    s_hits: dict[str, int] = {}
    s_total: dict[str, int] = {}
    with torch.no_grad():
        for raw_batch in val_batches:
            batch = _load_recon_batch(raw_batch)
            h_in = batch["h_in"].to(device=device, dtype=ple_dtype)
            embs = batch["embs"].to(device=device, dtype=ple_dtype)
            vm = batch["mask"].to(device=device)
            if "teacher" in batch:
                target = batch["teacher"].to(device=device, dtype=torch.float32)
            else:
                assert teacher_ple is not None, "teacher_ple required for packed recon caches without stored teacher"
                target = _compute_frozen_ple_teacher(teacher_ple, h_in, embs, vm)
            pred, bpred = module.forward_from_full_embs(ple, h_in, embs, vm, conv_mask=vm)
            p_val, t_val = pred.float()[vm], target[vm]
            loss = F.mse_loss(p_val, t_val) + 0.25 * (1.0 - F.cosine_similarity(p_val, t_val, dim=-1)).mean()
            losses.append(float(loss.item()))
            hits += int(bpred.boundary_mask[vm].sum().item())
            total += int(vm.sum().item())
            tags = _decode_batch_domain_tags(batch)
            if tags:
                for row_i, tag in enumerate(tags):
                    r_vm = vm[row_i]
                    s_hits[tag] = s_hits.get(tag, 0) + int(bpred.boundary_mask[row_i][r_vm].sum().item())
                    s_total[tag] = s_total.get(tag, 0) + int(r_vm.sum().item())
    if was_training:
        module.train()
    stream_rates = {tag: float(s_hits[tag] / max(s_total[tag], 1)) for tag in sorted(s_total)}
    return float(np.mean(losses)), float(hits / max(total, 1)), stream_rates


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


def _recon_cache_valid(cache_dir: Path, n_expected: int, cache_meta: dict[str, object] | None) -> list[Path] | None:
    """
    Return existing cached recon shard paths only when `meta.json` matches all expected fields and counts.
    """
    if not cache_dir.is_dir():
        return None
    meta_path = cache_dir / "meta.json"
    existing = sorted(cache_dir.glob("batch_*.pt"))
    if len(existing) != n_expected or not meta_path.is_file():
        return None
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    if cache_meta is not None:
        for key, expected in cache_meta.items():
            if meta.get(key) != expected:
                return None
    return list(existing)


def capture_layer2_recon_batches(
    model,
    tokenizer,
    ple: nn.Module,
    texts: list[str] | list[tuple[str, str]],
    batch_size: int,
    cache_dir: Path | None = None,
    max_length: int = TRAIN_MAX_TOKENS,
    cache_meta: dict[str, object] | None = None,
) -> list[dict[str, torch.Tensor] | Path]:
    """
    Cache Layer-2 inputs, raw embeddings, and dense PLE outputs once for `--objective layer_recon`,
    reusing existing SSD shard files only when `meta.json` matches all expected keys and batch counts.
    """
    n_expected = (len(texts) + batch_size - 1) // batch_size
    if cache_dir is not None:
        reused = _recon_cache_valid(cache_dir, n_expected, cache_meta)
        if reused is not None:
            print(f"[brm] Reusing {len(reused)} cached SSD recon batches in {cache_dir}", flush=True)
            return reused
        if cache_dir.is_dir():
            shutil.rmtree(cache_dir, ignore_errors=True)

    orig_fwd = ple.forward
    cap = _TeacherCaptureHook(ple, orig_fwd, cache_dir=cache_dir)
    ple.forward = cap

    in_dev = input_device(model)
    for start in range(0, len(texts), batch_size):
        raw_chunk = texts[start : start + batch_size]
        if raw_chunk and isinstance(raw_chunk[0], tuple):
            chunk_tags = [str(item[0]) for item in raw_chunk]
            chunk = [str(item[1]) for item in raw_chunk]
            cap.current_domain_ids = torch.tensor([TRAIN_STREAM_TO_ID[t] for t in chunk_tags], dtype=torch.long)
        else:
            chunk = [str(item) for item in raw_chunk]
            cap.current_domain_ids = None
        enc = tokenizer(chunk, return_tensors="pt", padding=True, truncation=True, max_length=max_length)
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
    if cache_dir is not None and len(cap.batches) == n_expected:
        meta = dict(cache_meta or {})
        meta.setdefault("n_docs", len(texts))
        meta.setdefault("batch_size", int(batch_size))
        meta.setdefault("max_length", int(max_length))
        meta["n_batches"] = n_expected
        save_json_atomic(cache_dir / "meta.json", meta)
    return cap.batches


def _step_layer_recon(
    ple: nn.Module,
    module: OfficialHNetQwenEngram,
    raw_batch: dict[str, torch.Tensor] | Path,
    device: torch.device,
    ple_dtype: torch.dtype,
    compression_ratio: float,
    dual: DualRateController | PerStreamDualRateController,
    teacher_ple: nn.Module | None = None,
) -> tuple[torch.Tensor, float, float, float, dict[str, float]]:
    """
    Run one Layer-2 reconstruction + per-stream official `load_balancing_loss` forward step.
    """
    batch = _load_recon_batch(raw_batch)
    h_in = batch["h_in"].to(device=device, dtype=ple_dtype)
    embs = batch["embs"].to(device=device, dtype=ple_dtype)
    vm = batch["mask"].to(device=device)
    if "teacher" in batch:
        target = batch["teacher"].to(device=device, dtype=torch.float32)
    else:
        assert teacher_ple is not None, "teacher_ple required for packed recon caches without stored teacher"
        target = _compute_frozen_ple_teacher(teacher_ple, h_in, embs, vm)
    pred, bpred = module.forward_from_full_embs(ple, h_in, embs, vm, conv_mask=vm)
    p_val, t_val = pred.float()[vm], target[vm]
    recon_loss = F.mse_loss(p_val, t_val) + 0.25 * (1.0 - F.cosine_similarity(p_val, t_val, dim=-1)).mean()
    rate = float(bpred.boundary_mask[vm].float().mean().item())
    if module.fixed_stride is None:
        tags = _decode_batch_domain_tags(batch)
        weighted_ratio, ratio_val, stream_rates = compute_per_stream_ratio_loss(
            bpred, vm, tags, compression_ratio, dual,
        )
        return recon_loss + weighted_ratio, float(recon_loss.item()), ratio_val, rate, stream_rates
    return recon_loss, float(recon_loss.item()), 0.0, rate, {}


def _max_alpha_rel_change(
    prev_alpha: float | dict[str, float] | None,
    cur_alpha: float | dict[str, float],
) -> float:
    """
    Compute maximum relative change across dual rate multipliers since the previous validation check.
    """
    if prev_alpha is None:
        return 0.0
    if isinstance(cur_alpha, dict) and isinstance(prev_alpha, dict):
        diffs = [
            abs(float(cur_alpha[k]) - float(prev_alpha.get(k, cur_alpha[k]))) / max(abs(float(prev_alpha.get(k, cur_alpha[k]))), 1e-6)
            for k in cur_alpha
        ]
        return max(diffs, default=0.0)
    p = float(sum(prev_alpha.values()) / max(len(prev_alpha), 1)) if isinstance(prev_alpha, dict) else float(prev_alpha)
    c = float(sum(cur_alpha.values()) / max(len(cur_alpha), 1)) if isinstance(cur_alpha, dict) else float(cur_alpha)
    return abs(c - p) / max(abs(p), 1e-6)


def _log_train_step_wb(
    wb: WandbTracker | None,
    step: int,
    loss_val: float,
    ratio_val: float,
    rate: float,
    lr: float,
    dual: DualRateController | PerStreamDualRateController,
    stream_rates: dict[str, float] | None,
    phase: str,
) -> None:
    """
    Emit one training step snapshot (loss, rate, LR, and per-stream dual multipliers) to W&B.
    """
    if wb is None or not wb.active:
        return
    alpha_mean = dual.mean_alpha() if isinstance(dual, PerStreamDualRateController) else dual.alpha
    payload: dict[str, object] = {
        "train/task_loss": float(loss_val),
        "train/ratio_loss": float(ratio_val),
        "train/rate": float(rate),
        "train/lr": float(lr),
        "train/alpha_mean": float(alpha_mean),
        "train/in_decay": 1 if phase == "decay" else 0,
    }
    if isinstance(dual, PerStreamDualRateController):
        for k, a_val in dual.alphas().items():
            payload[f"train/alpha_{k}"] = float(a_val)
    if stream_rates:
        for k, r_val in stream_rates.items():
            payload[f"train/rate_{k}"] = float(r_val)
    wb.log(payload, step=step + 1)


def _log_val_step_wb(
    wb: WandbTracker | None,
    step: int,
    v_loss: float,
    v_rate: float,
    stream_val_rates: dict[str, float] | None,
    best_patience_loss: float,
    stagnant: int,
    rec: dict[str, object],
) -> None:
    """
    Emit one held-out validation snapshot to W&B including feasibility and dual-stationarity flags.
    """
    if wb is None or not wb.active:
        return
    payload: dict[str, object] = {
        "val/loss": float(v_loss),
        "val/rate": float(v_rate),
        "val/best_patience_loss": float(best_patience_loss),
        "val/stagnant": int(stagnant),
        "val/rate_feasible": 1 if rec.get("rate_feasible_step") else 0,
        "val/dual_stationary": 1 if rec.get("dual_stationary") else 0,
    }
    if stream_val_rates:
        for k, r_val in stream_val_rates.items():
            payload[f"val/rate_{k}"] = float(r_val)
    wb.log(payload, step=step + 1)


def _record_val_check(
    val_records: list[dict],
    step: int,
    v_loss: float,
    v_rate: float,
    alpha: float | dict[str, float],
    state: dict,
    target_rate: float,
    best_patience_loss: float,
    stagnant: int,
    *,
    stream_val_rates: dict[str, float] | None = None,
    prev_alpha: float | dict[str, float] | None = None,
    max_alpha_rel_tol: float = 0.15,
    tol: float = 0.01,
    per_stream_tol: float | None = 0.015,
) -> tuple[float, int]:
    """
    Record a held-out validation snapshot and update the stationary-dual rate-feasible patience counter.
    """
    alpha_val = float(sum(alpha.values()) / max(len(alpha), 1)) if isinstance(alpha, dict) else float(alpha)
    streams_ok = True
    if per_stream_tol is not None and stream_val_rates:
        streams_ok = all(abs(float(v) - target_rate) <= per_stream_tol for v in stream_val_rates.values())
    is_feasible = abs(v_rate - target_rate) <= tol and streams_ok
    dual_stationary = _max_alpha_rel_change(prev_alpha, alpha) <= max_alpha_rel_tol

    rec: dict[str, object] = {
        "step": step + 1,
        "val_loss": v_loss,
        "val_rate": v_rate,
        "alpha": alpha_val,
        "rate_feasible_step": is_feasible,
        "dual_stationary": dual_stationary,
        "state": state,
    }
    if isinstance(alpha, dict):
        rec["stream_alphas"] = {k: float(v) for k, v in alpha.items()}
    if stream_val_rates:
        rec["stream_val_rates"] = {k: float(v) for k, v in stream_val_rates.items()}
    val_records.append(rec)
    prune_val_record_states(
        val_records,
        target_rate=target_rate,
        tol=tol,
        per_stream_tol=per_stream_tol if stream_val_rates else None,
    )

    if not dual_stationary:
        # Dual multiplier is still actively ramping (>15% shift); re-anchor patience cleanly.
        return (v_loss if is_feasible else float("inf")), 0
    if is_feasible and v_loss < best_patience_loss - 1e-4:
        return v_loss, 0
    if math.isfinite(best_patience_loss):
        stagnant += 1
    return best_patience_loss, stagnant


def _attach_val_summary(
    stats: dict[str, object],
    best: dict,
    val_records: list[dict],
    final_alpha: float | dict[str, float],
    decay_start_step: int | None = None,
    stopped_step: int | None = None,
) -> dict[str, object]:
    """
    Attach constrained best-validation selection metadata, decay timeline, and curve to stats.
    """
    mean_alpha = (
        float(sum(final_alpha.values()) / max(len(final_alpha), 1))
        if isinstance(final_alpha, dict)
        else float(final_alpha)
    )
    stats.update({
        "best_step": int(best["step"]),
        "best_val_loss": float(best["val_loss"]),
        "best_val_rate": float(best["val_rate"]),
        "rate_feasible": bool(best.get("rate_feasible", False)),
        "feasibility_tier": str(best.get("feasibility_tier", "unknown")),
        "best_stream_val_rates": dict(best.get("stream_val_rates") or {}),
        "final_alpha": mean_alpha,
        "final_stream_alphas": dict(final_alpha) if isinstance(final_alpha, dict) else {},
        "decay_start_step": int(decay_start_step) if decay_start_step is not None else None,
        "stopped_step": int(stopped_step) if stopped_step is not None else int(val_records[-1]["step"]),
        "val_curve": [{k: v for k, v in rec.items() if k != "state"} for rec in val_records],
    })
    return stats


def _should_eval_step(step: int, sched: ConvergenceWSDScheduler, eval_every: int) -> bool:
    """
    Return True when `step` should trigger a held-out validation snapshot (finer 25-step cadence during decay).
    """
    cadence = min(eval_every, 25) if sched.in_decay(step) else eval_every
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
    dual: DualRateController | PerStreamDualRateController,
    stream_val_rates: dict[str, float] | None = None,
) -> None:
    """
    Log held-out validation progress and trigger cosine decay + alpha freeze once patience expires.
    """
    phase = "decay" if sched.in_decay(step) else "stable"
    alpha_disp = dual.mean_alpha() if isinstance(dual, PerStreamDualRateController) else dual.alpha
    sr_str = ""
    if stream_val_rates:
        sr_str = " | streams=" + ",".join(f"{k}:{v:.3f}" for k, v in sorted(stream_val_rates.items()))
    print(
        f"[{tag}] step={step + 1:5d} ({phase:6s}) | val_loss={v_loss:.5f} | "
        f"val_rate={v_rate:.4f}{sr_str} | alpha={alpha_disp:.4f} | stag={stagnant}/{patience}",
        flush=True,
    )
    if not sched.in_decay(step) and step >= sched.warmup_steps and stagnant >= patience:
        sched.trigger_decay(step + 1)
        dual.freeze()
        print(
            f"[{tag}] Triggered cosine decay at step {step + 1} "
            f"(best_val={best_feasible:.5f}, rate={v_rate:.4f}, alpha={alpha_disp:.4f})",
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
    dual: DualRateController | PerStreamDualRateController,
    steps: int,
    eval_every: int,
    patience: int,
    wb: WandbTracker | None = None,
    teacher_ple: nn.Module | None = None,
) -> tuple[list[float], list[float], list[float], list[dict], int]:
    """
    Execute convergence-triggered WSD Layer-2 reconstruction steps with per-stream rate balancing.
    """
    recon_hist, ratio_hist, rate_hist, val_records = [], [], [], []
    best_patience_loss, stagnant, stopped_step = float("inf"), 0, 0
    prev_alpha: float | dict[str, float] | None = None
    for step in range(steps):
        sched.step(step)
        if sched.in_decay(step):
            dual.freeze()
        loss, r_val, l_val, rate, stream_rates = _step_layer_recon(
            ple, module, train_batches[step % len(train_batches)], device, ple_dtype, compression_ratio, dual,
            teacher_ple=teacher_ple,
        )
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(trainable, 1.0)
        opt.step()
        if module.fixed_stride is None:
            if isinstance(dual, PerStreamDualRateController):
                dual.update(step, stream_rates)
            else:
                dual.update(step, rate)
        recon_hist.append(r_val)
        ratio_hist.append(l_val)
        rate_hist.append(rate)
        stopped_step = step + 1
        if wb is not None and ((step + 1) % 10 == 0 or step == 0):
            phase = "decay" if sched.in_decay(step) else ("warmup" if step < sched.warmup_steps else "stable")
            _log_train_step_wb(wb, step, r_val, l_val, rate, float(opt.param_groups[0]["lr"]), dual, stream_rates, phase)

        if _should_eval_step(step, sched, eval_every):
            v_loss, v_rate, stream_val_rates = _eval_layer_recon_val(
                ple, module, val_batches, device, ple_dtype, teacher_ple=teacher_ple,
            )
            snap = _snapshot_module_and_ple(module, ple, train_scope)
            alpha_snap = dual.alphas() if isinstance(dual, PerStreamDualRateController) else dual.alpha
            best_patience_loss, stagnant = _record_val_check(
                val_records,
                step,
                v_loss,
                v_rate,
                alpha_snap,
                snap,
                dual.target_rate,
                best_patience_loss,
                stagnant,
                stream_val_rates=stream_val_rates if module.fixed_stride is None else None,
                prev_alpha=prev_alpha,
            )
            prev_alpha = dict(alpha_snap) if isinstance(alpha_snap, dict) else float(alpha_snap)
            _log_val_step_wb(wb, step, v_loss, v_rate, stream_val_rates if module.fixed_stride is None else None, best_patience_loss, stagnant, val_records[-1])
            _maybe_trigger_decay(
                "brm", step, v_loss, v_rate, best_patience_loss, stagnant, patience, sched, dual,
                stream_val_rates=stream_val_rates if module.fixed_stride is None else None,
            )
        if sched.is_finished(step + 1):
            break
    return recon_hist, ratio_hist, rate_hist, val_records, stopped_step


def _build_recon_dual_controller(
    train_batches: list,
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
    first_tags = _decode_batch_domain_tags(_load_recon_batch(train_batches[0]))
    if first_tags:
        seen_streams: set[str] = set()
        for raw_b in train_batches[: min(8, len(train_batches))]:
            tags = _decode_batch_domain_tags(_load_recon_batch(raw_b))
            if tags:
                seen_streams.update(tags)
        return PerStreamDualRateController(sorted(seen_streams), target_rate, ratio_alpha, **kwargs)
    return DualRateController(target_rate, ratio_alpha, **kwargs)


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
    patience: int = 8,
    eval_every: int = 100,
    val_batches: list[dict[str, torch.Tensor]] | None = None,
    require_feasible: bool | None = None,
    wb: WandbTracker | None = None,
) -> dict[str, object]:
    """
    Single-layer low-VRAM training: optimize verbatim official H-Net `RoutingModule` (+ optional
    PLE projections) via Layer-2 reconstruction + convergence-triggered WSD + per-stream dual rate.
    """
    train_batches, val_batches = _split_train_val_items(cached_batches, val_frac=0.10) if val_batches is None else (list(cached_batches), val_batches)
    groups, trainable = _configure_trainable_param_groups(None, ple, module, train_scope, base_lr=lr)
    opt = torch.optim.AdamW(groups, betas=(0.9, 0.95), eps=1e-8)
    eff_warmup, eff_decay, eff_eval = (min(warmup_steps, max(1, steps // 10)) if steps >= 10 else 0), min(decay_steps, max(1, steps // 4)), min(eval_every, max(1, steps // 2))
    sched = ConvergenceWSDScheduler(opt, max_steps=steps, warmup_steps=eff_warmup, decay_steps=eff_decay)
    target_rate = 1.0 / float(compression_ratio)
    dual = _build_recon_dual_controller(train_batches, target_rate, ratio_alpha, steps, eff_warmup)
    ple_dtype = next(ple.norm_conv.parameters()).dtype
    teacher_ple = _build_frozen_teacher_ple(ple) if hasattr(ple, "ple_embedding") else None

    module.train()
    recon_hist, ratio_hist, rate_hist, val_records, stopped_step = _train_official_hnet_layer_recon_loop(
        ple, module, train_batches, val_batches, device, ple_dtype, compression_ratio, train_scope,
        trainable, opt, sched, dual, steps, eff_eval, patience, wb=wb, teacher_ple=teacher_ple,
    )

    per_stream_tol = 0.015 if (module.fixed_stride is None and isinstance(dual, PerStreamDualRateController)) else None
    enforce_feasible = (module.fixed_stride is None and steps >= 200) if require_feasible is None else bool(require_feasible)
    best = select_rate_feasible_checkpoint(
        val_records, target_rate=target_rate, tol=0.01, per_stream_tol=per_stream_tol, require_feasible=enforce_feasible,
    )
    assert best.get("state") is not None, "selected validation snapshot state was unexpectedly pruned"
    _restore_module_and_ple(module, ple, best["state"])
    module.eval()
    stats = _summarize_train_history("layer_recon", "recon_loss", train_scope, compression_ratio, trainable, recon_hist, ratio_hist, rate_hist)
    final_alpha = dual.alphas() if isinstance(dual, PerStreamDualRateController) else dual.alpha
    return _attach_val_summary(stats, best, val_records, final_alpha, sched.decay_start_step, stopped_step)


def _engram_resume_stamp(args: argparse.Namespace, runtime_env: dict) -> dict:
    """
    Build deterministic resume-stamp dictionary for Qwen4 BRM training runs.
    """
    return {
        "model_id": args.model_id,
        "objective": args.objective,
        "schedule": args.schedule,
        "bits": int(args.bits),
        "seed": int(args.seed),
        "steps": int(args.steps),
        "warmup_steps": int(args.warmup_steps),
        "decay_steps": int(args.decay_steps),
        "patience": int(args.patience),
        "eval_every": int(args.eval_every),
        "lr": float(args.lr),
        "ratio_alpha": float(args.ratio_alpha),
        "train_docs": int(args.train_docs),
        "train_max_tokens": int(args.train_max_tokens),
        "train_batch_size": int(args.train_batch_size),
        "train_only": args.train_only,
        "expert_quant": str(args.expert_quant),
        "carry_mode": str(args.carry_mode),
        "per_stream_rate": True,
        "leak_free_mbpp": True,
        "transformers_git_sha": runtime_env["transformers_git_sha"],
    }


class OfficialHNetExperiment:
    """
    Runs unsupervised official H-Net (BRM) training and checkpoint persistence for Qwen4-35B-A3B.
    """

    def __init__(self, args: argparse.Namespace) -> None:
        self.args = args
        seed_everything(args.seed)
        self.args.out_dir = resolve_train_engram_out_dir(args.model_id, args.out_dir)
        self.args.out_dir.mkdir(parents=True, exist_ok=True)
        self.runtime_env = collect_runtime_env_metadata()
        self.resume_stamp = _engram_resume_stamp(args, self.runtime_env)
        max_loaded = 1 if (args.objective == "layer_recon" and "qwen3.8" in args.model_id.lower()) else None
        self.model, self.tokenizer = load_qwen_engram_model(
            args.model_id,
            args.offload_dir,
            args.gpu_layers,
            args.cpu_layers,
            args.cluster_auto == "yes",
            expert_quant=args.expert_quant,
            max_loaded_layer=max_loaded,
            lut_cache_dir=args.lut_cache_dir,
            stream_load=args.stream_load,
        )
        self.tokenizer.padding_side = "right"
        self.model.requires_grad_(False)

        self.ctrl = Qwen4ExtendedEngramController(self.model)
        self.ple = self.ctrl.ple
        self.ple_dev = next(self.ple.norm_conv.parameters()).device
        self.ple_embed_dim = int(self.ple.value_proj.in_features)
        self.ple_snapshot = snapshot_engram_projections(self.ple)

        splits = build_multilingual_train_corpora_splits(args.data_dir, args.train_docs)
        self.corpus_splits = {"en": (splits["en_train"], splits["en_val"]), "multilingual": (splits["multi_train"], splits["multi_val"])}
        self.corpora = {"en": [t for _, t in splits["en_train"]], "multilingual": [t for _, t in splits["multi_train"]]}
        self.cached_batches: dict[str, tuple[list[dict[str, torch.Tensor] | Path], list[dict[str, torch.Tensor] | Path]]] = {}

    def _get_recon_batches(self, corpus_key: str) -> tuple[list[dict[str, torch.Tensor] | Path], list[dict[str, torch.Tensor] | Path]]:
        """
        Lazily capture strictly disjoint train and validation Layer-2 teacher batches onto SSD.
        """
        if corpus_key not in self.cached_batches:
            restore_engram_projections(self.ple, self.ple_snapshot)
            self.ple.forward = self.ctrl._orig_forward
            tr_items, val_items = self.corpus_splits[corpus_key]
            base_dir = recon_cache_dir(
                self.args.out_dir,
                self.args.model_id,
                corpus_key,
                self.args.train_max_tokens,
                self.args.train_batch_size,
            )
            tr_sha = json_sha256([[d, hashlib.sha256(t.encode("utf-8")).hexdigest()] for d, t in tr_items])
            va_sha = json_sha256([[d, hashlib.sha256(t.encode("utf-8")).hexdigest()] for d, t in val_items])
            tr_meta = {
                "model_id": self.args.model_id,
                "corpus_key": f"{corpus_key}_train",
                "n_docs": len(tr_items),
                "corpus_sha256": tr_sha,
                "batch_size": int(self.args.train_batch_size),
                "max_length": int(self.args.train_max_tokens),
                "hidden_size": int(self.ple.hidden_size),
                "hc_count": int(self.ple.hc_count),
                "expert_quant": str(self.args.expert_quant),
                "packed_no_teacher": True,
                "leak_free_mbpp": True,
            }
            va_meta = dict(tr_meta, corpus_key=f"{corpus_key}_val", n_docs=len(val_items), corpus_sha256=va_sha)
            tr_batches = capture_layer2_recon_batches(
                self.model,
                self.tokenizer,
                self.ple,
                tr_items,
                self.args.train_batch_size,
                cache_dir=base_dir / "train",
                max_length=self.args.train_max_tokens,
                cache_meta=tr_meta,
            )
            va_batches = capture_layer2_recon_batches(
                self.model,
                self.tokenizer,
                self.ple,
                val_items,
                self.args.train_batch_size,
                cache_dir=base_dir / "val",
                max_length=self.args.train_max_tokens,
                cache_meta=va_meta,
            )
            self.cached_batches[corpus_key] = (tr_batches, va_batches)
            self.ple.forward = self.ctrl._wrapped_forward
        return self.cached_batches[corpus_key]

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
        Step 0 live sanity check: compare Pre-Gate vs Post-Gate carry on 32 EN docs
        and probe 1-step `OBJECTIVE=lm` backprop through native Qwen4 FP8 blocks.
        """
        restore_engram_projections(self.ple, self.ple_snapshot)
        self.ple.forward = self.ctrl._wrapped_forward

        en_sub = [row["text"][:1024] for row in read_jsonl_rows(self.args.data_dir / "fineweb_edu_stream.jsonl", 32)]
        smoke_specs = [
            ModeSpec("on", "all", "zero", 8, 0.0, 1.0, "pre"),
            ModeSpec("fixed_stride_n4_pregate_int4", "fixed_stride", "ffill", 4, 0.0, 0.25, "pre"),
            ModeSpec("fixed_stride_n4_postgate_int4", "fixed_stride", "ffill", 4, 0.0, 0.25, "post"),
            ModeSpec("off", "off", "zero", 8, 0.0, 0.0, "pre"),
        ]
        gate_check = {}
        for spec in smoke_specs:
            self.ctrl.spec = spec
            en_res = score_qwen4_bpb_stream(
                self.model, self.tokenizer, self.ctrl, en_sub, batch_size=self.args.eval_batch_size,
            )
            gate_check[spec.name] = {
                "en_bpb": en_res["bpb"],
                "rate": en_res["realized_lookup_rate"],
                "physical_rate": en_res["physical_lookup_rate"],
            }
            print(
                f"[smoke] {spec.name:30s} | rate={en_res['realized_lookup_rate']:.3f} | "
                f"phys={en_res['physical_lookup_rate']:.3f} | EN={en_res['bpb']:.4f}",
                flush=True,
            )

        lm_probe = self._probe_lm_backward_step()
        out_path = self.args.out_dir / "qwen4_smoke_check.json"
        save_json_atomic(
            out_path,
            {
                "model_id": self.args.model_id,
                "runtime_env": self.runtime_env,
                "gate_check": gate_check,
                "lm_backward_probe": lm_probe,
            },
        )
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
        wb: WandbTracker | None = None,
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
            tr_batches, va_batches = self._get_recon_batches(corpus_key)
            stats = train_official_hnet_layer_recon(
                self.ple, module, tr_batches, self.ple_dev, compression_ratio,
                scope, self.args.steps, self.args.lr, self.args.ratio_alpha,
                self.args.warmup_steps, self.args.decay_steps, self.args.patience, self.args.eval_every,
                val_batches=va_batches, wb=wb,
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
    ) -> tuple[dict, OfficialHNetQwenEngram]:
        """
        Train one official H-Net (BRM) or matched stride control from a clean PLE snapshot and save its checkpoint.
        """
        seed_everything(self.args.seed)
        restore_engram_projections(self.ple, self.ple_snapshot)
        module = OfficialHNetQwenEngram(
            hidden_size=int(self.ple.hidden_size),
            hc_count=int(self.ple.hc_count),
            bits=self.args.bits,
            fixed_stride=fixed_stride,
            dechunk_pos=dechunk_pos,
            ple_embed_dim=self.ple_embed_dim,
            carry_mode="ffill" if fixed_stride is not None else str(self.args.carry_mode),
        ).to(self.ple_dev)
        slug = model_slug_from_id(self.args.model_id)
        wb_cfg = {
            "variant": name,
            "compression_ratio": float(compression_ratio),
            "fixed_stride": int(fixed_stride or 0),
            "train_scope": scope,
            "dechunk_pos": dechunk_pos,
            "carry_mode": str(module.carry_mode),
            "corpus": corpus_key,
            "bits": int(self.args.bits),
            "steps": int(self.args.steps),
            "patience": int(self.args.patience),
            "lr": float(self.args.lr),
            "seed": int(self.args.seed),
            "cuda_device": self.runtime_env.get("cuda_device"),
        }
        with WandbTracker(stage="train", model_id=self.args.model_id, name=f"{slug}/train/{name}", config=wb_cfg, tags=(name,)) as wb:
            train_stats = self._train_variant_module(module, compression_ratio, fixed_stride, scope, dechunk_pos, corpus_key, wb=wb)
            wb.log_summary({k: v for k, v in train_stats.items() if isinstance(v, (int, float, bool, str))})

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
                    "carry_mode": str(module.carry_mode),
                    "corpus": corpus_key,
                    "objective": self.args.objective,
                    "bits": int(self.args.bits),
                    "rate_feasible": bool(train_stats.get("rate_feasible", fixed_stride is not None)),
                    "feasibility_tier": str(train_stats.get("feasibility_tier", "fixed_stride" if fixed_stride is not None else "unknown")),
                },
            )
        return train_stats, module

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
            ("fixed_stride_n2_engram_int4", 2.0, 2, "fixed_stride_n2_engram_int4.pt", "router+engram", "pre", "multilingual"),
            ("brm_n4_router_only_int4", 4.0, None, "brm_n4_router_only_int4.pt", "router", "pre", "multilingual"),
            ("brm_n4_postgate_int4", 4.0, None, "brm_n4_postgate_int4.pt", "router+engram", "post", "multilingual"),
            ("fixed_stride_n4_engram_int4", 4.0, 4, "fixed_stride_n4_engram_int4.pt", "router+engram", "pre", "multilingual"),
            ("brm_n4_en_only_int4", 4.0, None, "brm_n4_en_only_int4.pt", "router+engram", "pre", "en"),
        ]

    def _save_progress(self, out_path: Path, training_summary: dict, t0: float) -> None:
        """
        Persist progressive training summary after each finished checkpoint.
        """
        payload = {
            "model_id": self.args.model_id,
            "resume_stamp": self.resume_stamp,
            "runtime_env": self.runtime_env,
            "backbone_weights_trained": 0,
            "objective": self.args.objective,
            "schedule": self.args.schedule,
            "bits": self.args.bits,
            "ratio_alpha": self.args.ratio_alpha,
            "train_docs_en": len(self.corpora["en"]),
            "train_docs_multilingual": len(self.corpora["multilingual"]),
            "training_summary": training_summary,
            "elapsed_seconds": time.time() - t0,
        }
        save_json_atomic(out_path, payload)
        mirror_output_dir(out_path.parent)

    def run(self) -> Path:
        """
        Execute the smoke check or full Qwen4 BRM checkpoint training schedule with resume support.
        """
        if self.args.smoke_only == "yes":
            out_path = self.run_smoke_check()
        else:
            t0 = time.time()
            out_path = self.args.out_dir / "official_hnet_engram_training.json"
            prior = validate_or_init_resume_state(
                out_path,
                resume=(self.args.resume == "yes"),
                expected_model_id=self.args.model_id,
                expected_stamp=self.resume_stamp,
                empty_factory=lambda: {"training_summary": {}},
            )
            training_summary = dict(prior.get("training_summary", {}))
            cleanup_cache = self.args.cleanup_recon_cache in ("auto", "yes")

            only_variants = {v.strip() for v in str(getattr(self.args, "variants", "")).split(",") if v.strip()}
            last_corpus: str | None = None
            for name, ratio, stride, ckpt, scope, dechunk_pos, corpus_key in self._variant_plan():
                if only_variants and name not in only_variants:
                    continue
                if cleanup_cache and last_corpus is not None and corpus_key != last_corpus:
                    stale_dir = recon_cache_dir(
                        self.args.out_dir, self.args.model_id, last_corpus,
                        self.args.train_max_tokens, self.args.train_batch_size,
                    )
                    shutil.rmtree(stale_dir, ignore_errors=True)
                    self.cached_batches.pop(last_corpus, None)
                last_corpus = corpus_key

                ckpt_exists = ckpt is not None and (self.args.out_dir / ckpt).is_file()
                if ckpt_exists and name in training_summary and self.args.resume == "yes":
                    print(f"[brm] Skipping already-saved checkpoint: {ckpt}", flush=True)
                    continue
                self.ple.forward = self.ctrl._orig_forward
                t_stats, _ = self.run_variant(name, ratio, stride, ckpt, scope, dechunk_pos, corpus_key)
                training_summary[name] = t_stats
                print(
                    f"[brm-train] {name:28s} | best_step={t_stats.get('best_step')} "
                    f"| val_loss={t_stats.get('best_val_loss', float('nan')):.4f} "
                    f"| val_rate={t_stats.get('best_val_rate', float('nan')):.3f}",
                    flush=True,
                )
                self._save_progress(out_path, training_summary, t0)

            if cleanup_cache:
                shutil.rmtree(self.args.out_dir / "recon_cache", ignore_errors=True)
            results_copy = Path("results") / f"{model_slug_from_id(self.args.model_id)}_official_hnet_training.json"
            results_copy.parent.mkdir(parents=True, exist_ok=True)
            if out_path.is_file():
                shutil.copy2(out_path, results_copy)
            print(f"[brm] Saved {out_path} -> {results_copy} ({time.time() - t0:.1f}s)", flush=True)

        del self.model
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        return out_path


def parse_args() -> argparse.Namespace:
    """
    Parse CLI options for unsupervised official H-Net (BRM) training on Qwen4-35B-A3B.
    """
    parser = argparse.ArgumentParser(description="Train verbatim official H-Net dynamic chunking on frozen Qwen4-35B-A3B.")
    parser.add_argument("--model-id", default="Qwen/Qwen4-35B-A3B-FP8")
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--out-dir", default="auto")
    parser.add_argument("--offload-dir", type=Path, default=Path(".cache/offload"))
    parser.add_argument("--lut-cache-dir", default=".cache/qwen38_lut")
    parser.add_argument("--gpu-layers", type=int, default=40)
    parser.add_argument("--cpu-layers", type=int, default=0)
    parser.add_argument("--cluster-auto", choices=("yes", "no"), default="no")
    parser.add_argument("--expert-quant", choices=("auto", "none", "nf4"), default="auto")
    parser.add_argument("--stream-load", choices=("auto", "yes", "no"), default="auto")
    parser.add_argument("--objective", choices=("lm", "layer_recon"), default="layer_recon")
    parser.add_argument("--schedule", choices=("full", "canonical"), default="full")
    parser.add_argument("--carry-mode", choices=("ema", "ste_ffill"), default="ema")
    parser.add_argument("--variants", default="")
    parser.add_argument("--bits", type=int, default=4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--steps", type=int, default=10000)
    parser.add_argument("--warmup-steps", type=int, default=100)
    parser.add_argument("--decay-steps", type=int, default=400)
    parser.add_argument("--patience", type=int, default=8)
    parser.add_argument("--eval-every", type=int, default=100)
    parser.add_argument("--train-docs", type=int, default=3200)
    parser.add_argument("--train-max-tokens", type=int, default=TRAIN_MAX_TOKENS)
    parser.add_argument("--train-batch-size", type=int, default=8)
    parser.add_argument("--eval-batch-size", type=int, default=16)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--ratio-alpha", type=float, default=HNET_RATIO_LOSS_ALPHA)
    parser.add_argument("--resume", choices=("yes", "no"), default="yes")
    parser.add_argument("--smoke-only", choices=("yes", "no"), default="no")
    parser.add_argument("--train-only", choices=("yes", "no"), default="yes")
    parser.add_argument("--cleanup-recon-cache", choices=("auto", "yes", "no"), default="auto")
    return parser.parse_args()


def main() -> None:
    """
    Run the unsupervised official `goombalab/hnet` (BRM) training and evaluation suite.
    """
    OfficialHNetExperiment(parse_args()).run()


if __name__ == "__main__":
    main()
