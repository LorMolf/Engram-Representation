"""
Frozen-backbone Layer-2 Engram + H-Net adapter distillation for Qwen4 / Qwen3.8 Engram LLMs.

Implements `freeze-backbone-adapt-engram-hnet`: freezes 100% of LLM weights (attention, MoE,
lm_head, and the giant CPU-resident Engram lookup table) and trains ONLY a lightweight ~2.2M
parameter plug-in Engram + H-Net adapter (low-rank key/value INT4 compensation, per-stream
learnable EMA dechunking, context-conditioned interior modulation, and causal ShortConv
residual) via single-layer feature distillation on disjoint FineWeb-Edu calibration docs.

Also trains a parameter-matched `adapted_off_control` (0% table lookups) to prove gains come
from sparse 25% Engram boundary lookups + learned dechunking, not from the 2.2M adapter alone.

Usage:
    python -m evaluation.train_engram_hnet_adapter \
        --model-id Qwen/Qwen4-35B-A3B-FP8 \
        --data-dir .cache/data \
        --out-dir .cache/runs/qwen4_adapter
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import time
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers.models.qwen4_moe.modeling_qwen4_moe import apply_mask_to_padding_states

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
    load_multidomain_and_downstream,
)
from evaluation.engram_adapters import input_device, load_qwen_engram_model
from evaluation.qwen4_router_ops import (
    LearnedHNetRouter,
    ModeSpec,
    Qwen4ExtendedEngramController,
    hnet_ema_dechunk,
    quantize_engram_rows,
    train_hnet_router,
)


class EngramHNetResidualAdapter(nn.Module):
    """
    Lightweight plug-in adapter (~2.2M params, 0 backbone weights modified) compensating INT4
    table quantization and sparse H-Net boundary dechunking inside Qwen4/Qwen3.8 Layer-2 PLE.
    Initialized strictly at identity with respect to unadapted sparse EMA + INT4.
    """

    def __init__(self, hidden_size: int, ple_embed_dim: int, hc_count: int = 4, rank: int = 64, router_rank: int = 32) -> None:
        """
        Build low-rank key/value adapters, per-stream EMA parameters, interior gate, and causal conv.
        """
        super().__init__()
        self.hidden_size = hidden_size
        self.ple_embed_dim = ple_embed_dim
        self.hc_count = hc_count
        self.total_dim = hc_count * hidden_size

        self.router = LearnedHNetRouter(hidden_size=hidden_size, rank=router_rank)
        self.key_down = nn.Linear(ple_embed_dim, rank, bias=False)
        self.key_up = nn.Linear(rank, self.total_dim, bias=False)
        self.val_down = nn.Linear(ple_embed_dim, rank, bias=False)
        self.val_up = nn.Linear(rank, hidden_size, bias=False)
        self.ema_gain = nn.Parameter(torch.ones(hc_count))
        self.ema_bias = nn.Parameter(torch.zeros(hc_count))
        self.stream_scale = nn.Parameter(torch.ones(hc_count))

        self.interior_in = nn.Linear(hidden_size, rank)
        self.interior_out = nn.Linear(rank, hc_count)
        self.conv_down = nn.Linear(self.total_dim, rank, bias=False)
        self.conv_depth = nn.Conv1d(rank, rank, kernel_size=4, padding=3, groups=rank)
        self.conv_up = nn.Linear(rank, self.total_dim, bias=False)

        with torch.no_grad():
            nn.init.zeros_(self.key_up.weight)
            nn.init.zeros_(self.val_up.weight)
            nn.init.zeros_(self.interior_out.weight)
            nn.init.zeros_(self.interior_out.bias)
            nn.init.zeros_(self.conv_up.weight)

    def _causal_conv_residual(self, gv_flat: torch.Tensor) -> torch.Tensor:
        """
        Compute strictly causal 4-tap depthwise low-rank residual over the 4-stream gated values.
        """
        seq_len = gv_flat.shape[1]
        z = self.conv_down(gv_flat.float()).transpose(1, 2)
        z = F.silu(self.conv_depth(z)[:, :, :seq_len]).transpose(1, 2)
        return self.conv_up(z)

    def _per_stream_ema(self, x: torch.Tensor, mask: torch.Tensor, p_stream: torch.Tensor) -> torch.Tensor:
        """
        Differentiable per-HC-stream EMA dechunking without in-place autograd writes.
        """
        state = torch.zeros_like(x[:, 0])
        outs = []
        for t in range(x.shape[1]):
            m_t = mask[:, t].view(-1, 1, 1)
            p_t = p_stream[:, t].clamp(0.05, 1.0).unsqueeze(-1)
            updated = p_t * x[:, t] + (1.0 - p_t) * state
            state = torch.where(m_t, updated, state)
            outs.append(state)
        return torch.stack(outs, dim=1)

    def forward_from_cached(
        self,
        ple: nn.Module,
        hidden_states: torch.Tensor,
        embs_q: torch.Tensor,
        valid_mask: torch.Tensor,
        tau: float,
        cache=None,
        conv_mask: torch.Tensor | None = None,
        kwargs: dict | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """
        Run sparse INT4 Engram lookup + adapted per-stream EMA dechunking with frozen PLE weights.
        """
        h_dtype = hidden_states.dtype
        h0_mean = hidden_states.unflatten(-1, (self.hc_count, self.hidden_size)).mean(dim=-2)
        p_raw = self.router(h0_mean)
        mask = (p_raw >= tau) & valid_mask

        with torch.no_grad():
            base_k = ple.key_proj(embs_q).float()
            base_v = ple.value_proj(embs_q).float()
            q_norm = ple.norm_query(hidden_states).unflatten(-1, (self.hc_count, self.hidden_size)).float()

        embs_f = embs_q.float()
        k_corr = base_k + self.key_up(self.key_down(embs_f))
        v_corr = base_v + self.val_up(self.val_down(embs_f))
        k_norm = ple.norm_key(k_corr.to(h_dtype)).float().unflatten(-1, (self.hc_count, self.hidden_size))

        g = (k_norm * q_norm).sum(dim=-1, keepdim=True) / math.sqrt(self.hidden_size)
        g = g.abs().clamp_min(QWEN4_GATE_EPS).sqrt() * g.sign()
        gv_all = torch.sigmoid(g) * v_corr.unsqueeze(-2)

        p_logit = torch.logit(p_raw.clamp(1e-4, 1.0 - 1e-4)).unsqueeze(-1)
        p_stream = torch.sigmoid(p_logit * self.ema_gain.view(1, 1, -1) + self.ema_bias.view(1, 1, -1))
        gv_ema = self._per_stream_ema(gv_all, mask, p_stream)

        mod_raw = self.interior_out(F.silu(self.interior_in(h0_mean.float())))
        interior_mult = 1.0 + torch.tanh(mod_raw)
        mult = torch.where(mask.unsqueeze(-1), torch.ones_like(interior_mult), interior_mult)
        gv_mod = gv_ema * (mult * self.stream_scale.view(1, 1, -1)).unsqueeze(-1)

        gv_flat = gv_mod.flatten(-2)
        gv_norm = ple.norm_conv(gv_flat.to(h_dtype))
        gv_cast = gv_flat.to(h_dtype)
        if conv_mask is not None:
            gv_cast = apply_mask_to_padding_states(gv_cast, conv_mask)
            gv_norm = apply_mask_to_padding_states(gv_norm, conv_mask)
        short_out = ple._short_conv(gv_norm, cache, **(kwargs or {}))
        out = (gv_cast.float() + short_out.float() + self._causal_conv_residual(gv_cast)).to(h_dtype)
        if conv_mask is not None:
            out = apply_mask_to_padding_states(out, conv_mask)
        return out, mask


class OffControlAdapter(nn.Module):
    """
    Parameter-matched 0%-lookup causal adapter predicting Layer-2 PLE output from Layer-0 states
    alone, proving adapted sparse Engram gains cannot be replicated without table lookups.
    """

    def __init__(self, total_dim: int, rank: int = 128) -> None:
        """
        Build a low-rank causal conv + MLP bottleneck matched to EngramHNetResidualAdapter size.
        """
        super().__init__()
        self.down = nn.Linear(total_dim, rank)
        self.conv = nn.Conv1d(rank, rank, kernel_size=4, padding=3, groups=rank)
        self.mid = nn.Linear(rank, rank)
        self.up = nn.Linear(rank, total_dim)
        with torch.no_grad():
            nn.init.zeros_(self.up.weight)
            nn.init.zeros_(self.up.bias)

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        """
        Predict Layer-2 delta strictly causally from Layer-0 hidden states without table access.
        """
        seq_len = hidden_states.shape[1]
        z = F.silu(self.down(hidden_states.float()))
        z_c = F.silu(self.conv(z.transpose(1, 2))[:, :, :seq_len].transpose(1, 2))
        return self.up(F.silu(self.mid(z + z_c))).to(hidden_states.dtype)


class AdaptedEngramHook:
    """
    Replaces `ple.forward` with either an `EngramHNetResidualAdapter` or `OffControlAdapter`.
    """

    def __init__(self, ple: nn.Module, adapter: nn.Module, tau: float, bits: int = 4, is_off_control: bool = False) -> None:
        self.ple = ple
        self.adapter = adapter
        self.tau = tau
        self.bits = bits
        self.is_off_control = is_off_control
        self.hits = 0
        self.total = 0

    def reset_stats(self) -> None:
        self.hits = 0
        self.total = 0

    def realized_lookup_rate(self) -> float:
        return self.hits / max(self.total, 1)

    def __call__(self, hidden_states: torch.Tensor, input_ids: torch.Tensor, cache, conv_mask: torch.Tensor | None = None, **kwargs) -> torch.Tensor:
        valid_mask = conv_mask.bool() if conv_mask is not None else torch.ones(input_ids.shape, device=hidden_states.device, dtype=torch.bool)
        if self.is_off_control:
            self.total += int(valid_mask.sum().item())
            out = self.adapter(hidden_states)
            return apply_mask_to_padding_states(out, conv_mask) if conv_mask is not None else out

        ple_dev = self.ple.ple_embedding.ngram_embedding.weight.device
        embs = self.ple.ple_embedding(input_ids.to(ple_dev), cache, **kwargs).to(hidden_states.device)
        embs_q = quantize_engram_rows(embs, self.bits)
        out, mask = self.adapter.forward_from_cached(self.ple, hidden_states, embs_q, valid_mask, self.tau, cache, conv_mask, kwargs)
        self.hits += int(mask.sum().item())
        self.total += int(valid_mask.sum().item())
        return out


class _TeacherCaptureHook:
    """
    Captures Layer-2 PLE inputs, raw FP8 table embeddings, gates, and teacher outputs once.
    """

    def __init__(self, ple: nn.Module, orig_fn) -> None:
        self.ple = ple
        self.orig_fn = orig_fn
        self.batches: list[dict[str, torch.Tensor]] = []

    def __call__(self, hidden_states: torch.Tensor, input_ids: torch.Tensor, cache, conv_mask: torch.Tensor | None = None, **kwargs) -> torch.Tensor:
        ple = self.ple
        valid_mask = conv_mask.bool() if conv_mask is not None else torch.ones(input_ids.shape, device=hidden_states.device, dtype=torch.bool)
        ple_dev = ple.ple_embedding.ngram_embedding.weight.device
        embs = ple.ple_embedding(input_ids.to(ple_dev), cache, **kwargs).to(hidden_states.device)

        q_norm = ple.norm_query(hidden_states).unflatten(-1, (ple.hc_count, ple.hidden_size))
        k_norm = ple.norm_key(ple.key_proj(embs)).unflatten(-1, (ple.hc_count, ple.hidden_size))
        g = (k_norm * q_norm).sum(dim=-1, keepdim=True) / math.sqrt(ple.hidden_size)
        alpha_mean = torch.sigmoid(g.abs().clamp_min(QWEN4_GATE_EPS).sqrt() * g.sign()).squeeze(-1).mean(dim=-1)

        out = self.orig_fn(hidden_states, input_ids, cache, conv_mask=conv_mask, **kwargs)
        self.batches.append({
            "h_in": hidden_states.detach().to(dtype=torch.bfloat16, device="cpu"),
            "embs": embs.detach().to(dtype=torch.bfloat16, device="cpu"),
            "teacher": out.detach().to(dtype=torch.bfloat16, device="cpu"),
            "alpha": alpha_mean.detach().float().cpu(),
            "mask": valid_mask.detach().cpu(),
        })
        return out


def capture_teacher_layer2_batches(model, tokenizer, ple: nn.Module, cal_texts: list[str], batch_size: int) -> list[dict[str, torch.Tensor]]:
    """
    Run one frozen pass over disjoint calibration docs to cache Layer-2 PLE inputs and targets.
    """
    orig_fwd = ple.forward
    cap = _TeacherCaptureHook(ple, orig_fwd)
    ple.forward = cap

    dev = input_device(model)
    for start in range(0, len(cal_texts), batch_size):
        chunk = cal_texts[start : start + batch_size]
        batch = tokenizer(chunk, return_tensors="pt", padding=True, truncation=True, max_length=160)
        with torch.no_grad():
            model.model.language_model(input_ids=batch["input_ids"].to(dev), attention_mask=batch["attention_mask"].to(dev), use_cache=False)

    ple.forward = orig_fwd
    return cap.batches


def _run_adapter_distill_loop(
    adapter: EngramHNetResidualAdapter,
    ple: nn.Module,
    batches: list[dict[str, torch.Tensor]],
    device: torch.device,
    tau: float,
    bits: int,
    steps: int,
    lr: float,
) -> list[float]:
    """
    Run cosine-decayed AdamW distillation of `EngramHNetResidualAdapter` on cached Layer-2 batches.
    """
    opt = torch.optim.AdamW([p for p in adapter.parameters() if p.requires_grad], lr=lr, weight_decay=1e-2)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps, eta_min=lr * 0.1)
    ple_dtype = next(ple.norm_conv.parameters()).dtype
    losses = []

    adapter.train()
    for step in range(steps):
        b = batches[step % len(batches)]
        h_in = b["h_in"].to(device=device, dtype=ple_dtype)
        embs_q = quantize_engram_rows(b["embs"].to(device=device, dtype=ple_dtype), bits)
        target = b["teacher"].to(device=device, dtype=torch.float32)
        vm = b["mask"].to(device=device)

        pred, _ = adapter.forward_from_cached(ple, h_in, embs_q, vm, tau, cache=None, conv_mask=vm)
        p_v, t_v = pred.float()[vm], target[vm]
        loss = F.mse_loss(p_v, t_v) + 0.25 * (1.0 - F.cosine_similarity(p_v, t_v, dim=-1)).mean()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(adapter.parameters(), 1.0)
        opt.step()
        sched.step()
        losses.append(float(loss.item()))

    adapter.eval()
    return losses


def distill_engram_hnet_adapter(
    ple: nn.Module,
    batches: list[dict[str, torch.Tensor]],
    device: torch.device,
    bits: int = 4,
    target_rate: float = 0.25,
    rank: int = 64,
    steps: int = 320,
    lr: float = 5e-4,
) -> tuple[EngramHNetResidualAdapter, float, dict]:
    """
    Warm-start H-Net router and distill `EngramHNetResidualAdapter` to match full FP8 PLE output
    under sparse INT4 lookup + EMA dechunking with zero backbone parameters modified.
    """
    hc, d_hid = int(ple.hc_count), int(ple.hidden_size)
    e_dim = int(batches[0]["embs"].shape[-1])
    h_means = [b["h_in"].unflatten(-1, (hc, d_hid)).mean(dim=-2) for b in batches]
    warm_router, r_stats = train_hnet_router(h_means, [b["alpha"] for b in batches], [b["mask"] for b in batches], device=device)
    tau = r_stats["tau_25"] if target_rate <= 0.35 else r_stats["tau_50"]

    adapter = EngramHNetResidualAdapter(d_hid, e_dim, hc_count=hc, rank=rank).to(device)
    adapter.router.load_state_dict(warm_router.state_dict())
    for p in adapter.router.parameters():
        p.requires_grad_(False)

    losses = _run_adapter_distill_loop(adapter, ple, batches, device, float(tau), bits, steps, lr)
    stats = {
        "router_stats": r_stats,
        "tau": float(tau),
        "adapter_trainable_params": sum(p.numel() for p in adapter.parameters() if p.requires_grad),
        "adapter_total_params": sum(p.numel() for p in adapter.parameters()),
        "loss_step_0": losses[0],
        "loss_step_final": losses[-1],
        "loss_mean_last20": float(sum(losses[-20:]) / max(len(losses[-20:]), 1)),
    }
    return adapter, float(tau), stats


def distill_off_control(
    batches: list[dict[str, torch.Tensor]],
    device: torch.device,
    steps: int = 320,
    lr: float = 5e-4,
) -> tuple[OffControlAdapter, dict]:
    """
    Train parameter-matched `OffControlAdapter` (0% lookups) on the exact same calibration batches.
    """
    total_dim = int(batches[0]["h_in"].shape[-1])
    ctrl = OffControlAdapter(total_dim=total_dim, rank=128).to(device)
    opt = torch.optim.AdamW(ctrl.parameters(), lr=lr, weight_decay=1e-2)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps, eta_min=lr * 0.1)

    losses = []
    ctrl.train()
    for step in range(steps):
        b = batches[step % len(batches)]
        h_in = b["h_in"].to(device=device)
        target = b["teacher"].to(device=device, dtype=torch.float32)
        vm = b["mask"].to(device=device)

        pred = ctrl(h_in).float()
        p_v, t_v = pred[vm], target[vm]
        loss = F.mse_loss(p_v, t_v) + 0.25 * (1.0 - F.cosine_similarity(p_v, t_v, dim=-1)).mean()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(ctrl.parameters(), 1.0)
        opt.step()
        sched.step()
        losses.append(float(loss.item()))

    ctrl.eval()
    return ctrl, {
        "trainable_params": sum(p.numel() for p in ctrl.parameters()),
        "loss_step_0": losses[0],
        "loss_step_final": losses[-1],
    }


def eval_condition_suite(model, tokenizer, ple: nn.Module, hook_or_ctrl, tap: LayerTapCollector, data: dict, batch_size: int, spec: ModeSpec | None = None) -> dict:
    """
    Evaluate one Engram condition across 4 domains, PopQA, 40-layer Noisy HellaSwag stability, and 6 downstream tasks.
    """
    orig_fwd = ple.forward
    if spec is not None:
        controller = hook_or_ctrl
        ple.forward = controller._wrapped_forward
        dom_bpb = {d: eval_bpb_stream(model, tokenizer, controller, texts[: (64 if d == "fineweb_en" else 32)], spec, batch_size) for d, texts in data["domains"].items()}
        pq = eval_popqa_causal_bpb(model, tokenizer, controller, data["popqa"][:128], spec, batch_size)
        ds = eval_downstream_suite(model, tokenizer, controller, data, spec, batch_size)
        controller.spec = spec
        controller.reset_stats()
    else:
        ple.forward = hook_or_ctrl
        dummy = _AdapterEvalShim(hook_or_ctrl)
        dom_bpb = {d: eval_bpb_stream(model, tokenizer, dummy, texts[: (64 if d == "fineweb_en" else 32)], ModeSpec("adapted"), batch_size) for d, texts in data["domains"].items()}
        pq = eval_popqa_causal_bpb(model, tokenizer, dummy, data["popqa"][:128], ModeSpec("adapted"), batch_size)
        ds = eval_downstream_suite(model, tokenizer, dummy, data, ModeSpec("adapted"), batch_size)

    clean_layers, _ = run_forward_collect_layers(model, tokenizer, tap, [r["ctx_clean"] for r in data["noisy_hellaswag"][:64]], batch_size, 128)
    pert_layers = {pm: run_forward_collect_layers(model, tokenizer, tap, [r["perturbations"][pm] for r in data["noisy_hellaswag"][:64]], batch_size, 160)[0] for pm in PERTURBATION_MODES}
    curves = score_perturbation_curves(clean_layers, pert_layers)
    ple.forward = orig_fwd
    return {"domain_bpb": dom_bpb, "popqa_bpb": pq, "downstream": ds, "noisy_stability": curves}


class _AdapterEvalShim:
    """
    Minimal controller interface delegating `reset_stats` and `realized_lookup_rate` to `AdaptedEngramHook`.
    """

    def __init__(self, hook: AdaptedEngramHook) -> None:
        self.hook = hook
        self.spec = ModeSpec("adapted")
        self.record_gate = False
        self.record_hidden = False
        self.gate_records: list[dict] = []

    def reset_stats(self) -> None:
        self.hook.reset_stats()

    def realized_lookup_rate(self) -> float:
        return self.hook.realized_lookup_rate()


def parse_args() -> argparse.Namespace:
    """
    Parse CLI options for frozen-backbone Engram + H-Net adapter distillation.
    """
    parser = argparse.ArgumentParser(description="Distill frozen-backbone Layer-2 Engram + H-Net adapter.")
    parser.add_argument("--model-id", default="Qwen/Qwen4-35B-A3B-FP8")
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--offload-dir", type=Path, default=Path("/content/offload"))
    parser.add_argument("--gpu-layers", type=int, default=40)
    parser.add_argument("--cpu-layers", type=int, default=0)
    parser.add_argument("--cluster-auto", choices=("yes", "no"), default="no")
    parser.add_argument("--rank", type=int, default=64)
    parser.add_argument("--steps", type=int, default=320)
    parser.add_argument("--max-mc", type=int, default=160)
    parser.add_argument("--max-popqa", type=int, default=240)
    parser.add_argument("--batch-size", type=int, default=16)
    return parser.parse_args()


def main() -> None:
    """
    Freeze 100% of backbone weights, distill sparse INT4+EMA Layer-2 Engram adapters, and evaluate.
    """
    args = parse_args()
    t0 = time.time()
    model, tokenizer = load_qwen_engram_model(
        args.model_id, args.offload_dir, args.gpu_layers, args.cpu_layers, cluster_auto=(args.cluster_auto == "yes")
    )
    model.requires_grad_(False)
    assert sum(p.numel() for p in model.parameters() if p.requires_grad) == 0, "backbone must remain 100% frozen"

    ple_idx = int(getattr(getattr(model.config, "text_config", model.config), "ple_layer_ids", [2])[0]) - 1
    ple = model.model.language_model.layers[ple_idx].ple
    data = load_multidomain_and_downstream(args.data_dir, args.max_mc, args.max_popqa)

    batches = capture_teacher_layer2_batches(model, tokenizer, ple, data["fw_cal"], args.batch_size)
    controller = Qwen4ExtendedEngramController(model, ple_layer_idx=ple_idx)
    tap = LayerTapCollector(model)
    tap.attach()
    dev = next(ple.norm_conv.parameters()).device
    adapter_25, tau_25, stats_25 = distill_engram_hnet_adapter(ple, batches, dev, bits=4, target_rate=0.25, rank=args.rank, steps=args.steps)
    adapter_50, tau_50, stats_50 = distill_engram_hnet_adapter(ple, batches, dev, bits=4, target_rate=0.50, rank=args.rank, steps=args.steps)
    off_ctrl, stats_off = distill_off_control(batches, dev, steps=args.steps)
    print(f"[adapt] Distilled 25% ({stats_25['loss_step_0']:.4f}->{stats_25['loss_step_final']:.4f}), 50% ({stats_50['loss_step_0']:.4f}->{stats_50['loss_step_final']:.4f}), off-ctrl ({stats_off['loss_step_0']:.4f}->{stats_off['loss_step_final']:.4f})", flush=True)

    controller.learned_router = adapter_25.router
    results = {
        "on": eval_condition_suite(model, tokenizer, ple, controller, tap, data, args.batch_size, ModeSpec("on", "all", "zero", 8)),
        "unadapted_ema_25_int4": eval_condition_suite(model, tokenizer, ple, controller, tap, data, args.batch_size, ModeSpec("unadapted_ema_25_int4", "hnet_learned", "ema", 4, tau_25, 0.25)),
        "adapted_ema_25_int4": eval_condition_suite(model, tokenizer, ple, AdaptedEngramHook(ple, adapter_25, tau_25, bits=4), tap, data, args.batch_size),
        "adapted_ema_50_int4": eval_condition_suite(model, tokenizer, ple, AdaptedEngramHook(ple, adapter_50, tau_50, bits=4), tap, data, args.batch_size),
        "adapted_off_control": eval_condition_suite(model, tokenizer, ple, AdaptedEngramHook(ple, off_ctrl, 1.0, is_off_control=True), tap, data, args.batch_size),
        "off": eval_condition_suite(model, tokenizer, ple, controller, tap, data, args.batch_size, ModeSpec("off", "off", "zero", 8)),
    }

    args.out_dir.mkdir(parents=True, exist_ok=True)
    torch.save({"adapter_25": adapter_25.state_dict(), "tau_25": tau_25, "adapter_50": adapter_50.state_dict(), "tau_50": tau_50}, args.out_dir / "adapted_ple_hnet_int4.pt")
    payload = {
        "model_id": args.model_id,
        "backbone_trainable_params": 0,
        "distill_stats_25": stats_25,
        "distill_stats_50": stats_50,
        "distill_stats_off_control": stats_off,
        "results": results,
        "elapsed_seconds": time.time() - t0,
    }
    out_path = args.out_dir / "engram_hnet_adaptation.json"
    out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    for name, res in results.items():
        mid = len(res["noisy_stability"]) // 2
        print(f"[adapt] {name:22s} | EN={res['domain_bpb']['fineweb_en']['bpb']:.4f} | ZH={res['domain_bpb']['chinese_zh']['bpb']:.4f} | CODE={res['domain_bpb']['python_code']['bpb']:.4f} | PopQA={res['popqa_bpb']['all_bpb']:.4f} | L{mid}={res['noisy_stability'][mid]['cos_mean']:.3f} | 6-Task={res['downstream']['mean_6task_acc']:.3f}", flush=True)
    tap.detach()
    del model
    gc.collect()
    torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
