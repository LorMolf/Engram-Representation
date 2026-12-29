"""
Verbatim loader and helpers for official `goombalab/hnet` dynamic chunking modules.

Imports `RoutingModule`, `RoutingModuleOutput`, `ChunkLayer`, `DeChunkLayer`, `STE`, `ste_func`,
and `load_balancing_loss` directly from `third_party/hnet` without modifying upstream code. Uses
Triton `mamba_chunk_scan_combined` whenever `mamba_ssm` is installed, and otherwise binds an exact
differentiable PyTorch SSD scan backend so upstream `dc.py` executes unmodified on any device.

Usage:
    from memory.official_hnet import (
        ChunkLayer,
        DeChunkLayer,
        RoutingModule,
        RoutingModuleOutput,
        dechunk_with_official_hnet,
        make_official_dechunk_layer,
        official_load_balancing_loss,
        ste_func,
    )
"""

from __future__ import annotations

import importlib.util
import math
import sys
import types
from pathlib import Path

import torch
import torch.nn as nn


# Official H-Net ratio-loss coefficient from Hwang, Wang & Gu (arXiv:2507.07955, Section 2.3).
HNET_RATIO_LOSS_ALPHA = 0.03

# Default Mamba-2 scan head width expected by upstream `DeChunkLayer`.
HNET_DEFAULT_HEADDIM = 32

# Root path of the verbatim `goombalab/hnet` package.
_HNET_PACKAGE_ROOT = Path(__file__).resolve().parents[2] / "third_party" / "hnet" / "hnet"


def pytorch_mamba_chunk_scan_combined(
    x: torch.Tensor,
    dt: torch.Tensor,
    A: torch.Tensor,
    B: torch.Tensor,
    C: torch.Tensor,
    chunk_size: int = 256,
    seq_idx: torch.Tensor | None = None,
) -> torch.Tensor:
    """
    Compute the exact differentiable Mamba-2 SSD scan recurrence in PyTorch for `DeChunkLayer`.

    Args:
        x: Scaled chunk inputs of shape `(batch, chunks, nheads, headdim)`.
        dt: Discretization step sizes of shape `(batch, chunks, nheads)`.
        A: Decay parameters of shape `(nheads,)`.
        B: Input weights of shape `(batch, chunks, 1, 1)`.
        C: Output weights of shape `(batch, chunks, 1, 1)`.
        chunk_size: Unused scan block size matching the Triton signature.
        seq_idx: Optional packed sequence indices of shape `(batch, chunks)`.

    Returns:
        EMA-smoothed chunk states of shape `(batch, chunks, nheads, headdim)`.
    """
    del chunk_size
    bsz, seq_len, nheads, headdim = x.shape
    state = torch.zeros((bsz, nheads, headdim), device=x.device, dtype=torch.float32)
    a_decay = A.float().view(1, nheads, 1)
    outputs = []

    for step in range(seq_len):
        if seq_idx is not None and step > 0:
            same_seq = (seq_idx[:, step] == seq_idx[:, step - 1]).view(bsz, 1, 1)
            state = torch.where(same_seq, state, torch.zeros_like(state))
        dt_step = dt[:, step].float().unsqueeze(-1)
        decay = torch.exp(dt_step * a_decay)
        state = decay * state + (dt_step * B[:, step].float()) * x[:, step].float()
        outputs.append(state * C[:, step].float())

    return torch.stack(outputs, dim=1).to(x.dtype)


def _register_pytorch_mamba_scan_backend() -> None:
    """
    Register the exact PyTorch SSD scan backend when `mamba_ssm` is not installed.
    """
    if importlib.util.find_spec("mamba_ssm") is not None:
        return

    for mod_name in ("mamba_ssm", "mamba_ssm.ops", "mamba_ssm.ops.triton", "mamba_ssm.ops.triton.ssd_combined"):
        if mod_name not in sys.modules:
            sys.modules[mod_name] = types.ModuleType(mod_name)
    sys.modules["mamba_ssm.ops.triton.ssd_combined"].mamba_chunk_scan_combined = pytorch_mamba_chunk_scan_combined


def _prepare_hnet_namespace_without_flash_attn() -> None:
    """
    Expose verbatim `third_party/hnet` subpackages without executing unused `flash_attn` imports.
    """
    if importlib.util.find_spec("flash_attn") is not None and importlib.util.find_spec("optree") is not None:
        return

    assert _HNET_PACKAGE_ROOT.is_dir(), f"official goombalab/hnet missing at {_HNET_PACKAGE_ROOT}; run fetch_baselines.sh"
    package_dirs = {
        "hnet": _HNET_PACKAGE_ROOT,
        "hnet.modules": _HNET_PACKAGE_ROOT / "modules",
        "hnet.models": _HNET_PACKAGE_ROOT / "models",
        "hnet.utils": _HNET_PACKAGE_ROOT / "utils",
    }
    for pkg_name, pkg_dir in package_dirs.items():
        if pkg_name not in sys.modules:
            pkg = types.ModuleType(pkg_name)
            pkg.__path__ = [str(pkg_dir)]
            sys.modules[pkg_name] = pkg

    # `hnet.models.hnet` and `hnet.utils.train` only reference these for backbone blocks/type hints.
    if "hnet.modules.isotropic" not in sys.modules:
        iso_stub = types.ModuleType("hnet.modules.isotropic")
        iso_stub.Isotropic = object
        iso_stub.IsotropicInferenceParams = object
        sys.modules["hnet.modules.isotropic"] = iso_stub
    if "hnet.models.mixer_seq" not in sys.modules:
        mixer_stub = types.ModuleType("hnet.models.mixer_seq")
        mixer_stub.HNetForCausalLM = object
        sys.modules["hnet.models.mixer_seq"] = mixer_stub


_register_pytorch_mamba_scan_backend()
_prepare_hnet_namespace_without_flash_attn()

# Imports follow backend/namespace setup so verbatim `third_party/hnet` modules load cleanly.
from hnet.models.hnet import STE, ste_func  # noqa: E402
from hnet.modules.dc import (  # noqa: E402
    ChunkLayer,
    DeChunkLayer,
    DeChunkState,
    RoutingModule,
    RoutingModuleOutput,
    RoutingModuleState,
)
from hnet.utils.train import load_balancing_loss  # noqa: E402


# EMA probability clamp matching `third_party/hnet/hnet/modules/dc.py:DeChunkLayer`.
HNET_EMA_PROB_EPS = 1e-4


def make_official_dechunk_layer(d_model: int, dtype: torch.dtype = torch.float32) -> DeChunkLayer:
    """
    Construct a verbatim `DeChunkLayer` with a head width dividing `d_model`.
    """
    headdim = HNET_DEFAULT_HEADDIM if d_model % HNET_DEFAULT_HEADDIM == 0 else d_model
    return DeChunkLayer(d_model=d_model, dtype=dtype, headdim=headdim)


def official_load_balancing_loss(
    router_output: RoutingModuleOutput,
    valid_mask: torch.Tensor,
    compression_ratio: float,
) -> torch.Tensor:
    """
    Compute verbatim official `hnet.utils.train.load_balancing_loss` restricted to non-padding tokens.

    Args:
        router_output: Output of `hnet.modules.dc.RoutingModule`.
        valid_mask: Boolean mask of shape `(batch, seq_len)` marking real tokens.
        compression_ratio: Target chunking ratio `N > 1` (e.g., `4.0` for 25% lookup rate).

    Returns:
        Scalar ratio loss tensor with gradients flowing into `router_output.boundary_prob`.
    """
    assert compression_ratio > 1.0, f"compression_ratio must be > 1.0, got {compression_ratio}"
    masked = RoutingModuleOutput(
        boundary_prob=router_output.boundary_prob[valid_mask],
        boundary_mask=router_output.boundary_mask[valid_mask],
        selected_probs=router_output.selected_probs[valid_mask],
    )
    return load_balancing_loss(masked, float(compression_ratio))


def dechunk_with_official_hnet(
    values: torch.Tensor,
    boundary_mask: torch.Tensor,
    boundary_prob: torch.Tensor,
    valid_mask: torch.Tensor | None = None,
    chunk_layer: ChunkLayer | None = None,
    dechunk_layer: DeChunkLayer | None = None,
) -> torch.Tensor:
    """
    Chunk `values` at `boundary_mask` and apply verbatim `DeChunkLayer` EMA smoothing + expansion.

    Args:
        values: Dense per-position tensor of shape `(batch, seq_len, ...)` with trailing feature dims.
        boundary_mask: Boolean boundary mask of shape `(batch, seq_len)`.
        boundary_prob: Boundary probabilities of shape `(batch, seq_len)` or `(batch, seq_len, 2)`.
        valid_mask: Optional boolean non-padding mask of shape `(batch, seq_len)`.
        chunk_layer: Optional pre-instantiated verbatim `ChunkLayer`.
        dechunk_layer: Optional pre-instantiated verbatim `DeChunkLayer`.

    Returns:
        EMA-dechunked tensor matching `values.shape` and `values.dtype`.
    """
    orig_shape = values.shape
    flat_values = values.flatten(2)
    bsz, seq_len, d_model = flat_values.shape

    vm = valid_mask.bool() if valid_mask is not None else torch.ones((bsz, seq_len), device=values.device, dtype=torch.bool)
    mask = boundary_mask.bool() & vm
    mask = mask.clone()
    mask[:, 0] = vm[:, 0]
    assert mask[:, 0].all(), "official H-Net DeChunkLayer requires token 0 to be a valid boundary (right-padding)"

    if boundary_prob.ndim == 2:
        p_pos = boundary_prob.clamp(0.0, 1.0)
        b_prob = torch.stack((1.0 - p_pos, p_pos), dim=-1)
    else:
        b_prob = boundary_prob

    chunker = chunk_layer if chunk_layer is not None else ChunkLayer()
    dechunker = dechunk_layer if dechunk_layer is not None else make_official_dechunk_layer(d_model, dtype=torch.float32)

    chunked, _, _, _ = chunker(flat_values, mask, mask=vm)
    restored = dechunker(chunked, mask, b_prob, mask=vm)
    return restored.view(orig_shape).to(values.dtype)


def step_dechunk_layer(
    dechunk_layer: DeChunkLayer,
    hidden_states: torch.Tensor,
    boundary_mask: torch.Tensor,
    boundary_prob: torch.Tensor,
    dechunk_state: DeChunkState,
) -> torch.Tensor:
    """
    Execute one KV-cached autoregressive `DeChunkLayer` EMA step for arbitrary batch size `B >= 1`.

    Args:
        dechunk_layer: Verbatim `DeChunkLayer` instance.
        hidden_states: Selected boundary embeddings of shape `(B_selected, 1, D)` or `(B_selected, D)`.
        boundary_mask: Boolean boundary mask of shape `(B,)`.
        boundary_prob: Boundary probabilities of shape `(B, 2)` or `(B,)`.
        dechunk_state: Mutable `DeChunkState` holding `last_value` of shape `(B, D)`.

    Returns:
        EMA-updated step output of shape `(B, 1, D)`.
    """
    bsz = int(boundary_mask.shape[0])
    dtype = dechunk_state.last_value.dtype
    device = dechunk_state.last_value.device

    h_step = hidden_states if hidden_states.ndim == 3 else hidden_states.unsqueeze(1)
    b_prob = (
        boundary_prob
        if boundary_prob.ndim == 2
        else torch.stack((1.0 - boundary_prob.float(), boundary_prob.float()), dim=-1)
    )
    if bsz == 1:
        return dechunk_layer.step(
            h_step.to(device=device, dtype=dtype),
            boundary_mask.to(device=device),
            b_prob.to(device=device, dtype=dtype),
            dechunk_state,
        )

    mask_dev = boundary_mask.to(device=device, dtype=torch.bool)
    p = torch.zeros((bsz, 1), device=device, dtype=dtype)
    current = torch.zeros((bsz, dechunk_state.last_value.shape[-1]), device=device, dtype=dtype)
    if mask_dev.any():
        p[mask_dev, 0] = b_prob[mask_dev, -1].to(device=device, dtype=dtype).clamp(
            min=HNET_EMA_PROB_EPS,
            max=1.0 - HNET_EMA_PROB_EPS,
        )
        current[mask_dev] = h_step.squeeze(1).to(device=device, dtype=dtype)

    result = p * current + (1.0 - p) * dechunk_state.last_value
    dechunk_state.last_value.copy_(result)
    return result.unsqueeze(1)


def _is_no_decay_param(name: str, param: nn.Parameter) -> bool:
    """
    Match verbatim `third_party/hnet/hnet/utils/train.py:group_params` zero-decay exclusions.
    """
    lower = name.lower()
    return param.ndim <= 1 or lower.endswith(".bias") or lower == "bias" or "norm" in lower


def _append_decay_groups(
    named: list[tuple[str, nn.Parameter]],
    lr: float,
    weight_decay: float,
    groups: list[dict],
    all_params: list[nn.Parameter],
) -> None:
    """
    Append decay and zero-decay AdamW parameter groups for one named parameter slice.
    """
    decay = [p for n, p in named if not _is_no_decay_param(n, p)]
    no_decay = [p for n, p in named if _is_no_decay_param(n, p)]
    if decay:
        groups.append({"params": decay, "lr": float(lr), "weight_decay": float(weight_decay)})
        all_params.extend(decay)
    if no_decay:
        groups.append({"params": no_decay, "lr": float(lr), "weight_decay": 0.0})
        all_params.extend(no_decay)


def build_hnet_param_groups(
    router_module: nn.Module | None,
    engram_named_params: list[tuple[str, nn.Parameter]],
    base_lr: float,
    router_lr_mult: float = 3.0,
    weight_decay: float = 0.01,
) -> tuple[list[dict], list[nn.Parameter]]:
    """
    Build AdamW parameter groups following H-Net App. C (`3x` outer router LR, `wd=0` on norms/biases).
    """
    groups: list[dict] = []
    all_params: list[nn.Parameter] = []

    if router_module is not None:
        _append_decay_groups(list(router_module.named_parameters()), base_lr * router_lr_mult, weight_decay, groups, all_params)
    if engram_named_params:
        _append_decay_groups(engram_named_params, base_lr, weight_decay, groups, all_params)
    assert all_params, "build_hnet_param_groups requires at least one trainable parameter"
    return groups, all_params


def make_wsd_scheduler(
    optimizer: torch.optim.Optimizer,
    total_steps: int,
    warmup_frac: float = 0.10,
    decay_frac: float = 0.20,
    min_lr_ratio: float = 0.10,
) -> torch.optim.lr_scheduler.LambdaLR:
    """
    Official H-Net Warmup-Stable-Decay (WSD) schedule: 10% linear warmup, 70% stable, 20% smooth decay.
    """
    steps = max(int(total_steps), 1)
    warmup = max(1, int(round(steps * warmup_frac))) if steps >= 10 else 0
    decay = max(1, int(round(steps * decay_frac))) if steps >= 10 else 0
    decay_start = max(warmup, steps - decay)

    def _lr_mult(step: int) -> float:
        if warmup > 0 and step < warmup:
            return float(step + 1) / float(warmup)
        if decay > 0 and step >= decay_start:
            progress = min(1.0, float(step - decay_start) / float(max(decay, 1)))
            return float(min_lr_ratio + 0.5 * (1.0 - min_lr_ratio) * (1.0 + math.cos(math.pi * progress)))
        return 1.0

    return torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=_lr_mult)


class ConvergenceWSDScheduler:
    """
    Warmup-Stable-Decay scheduler whose cosine decay tail starts when validation converges
    (or at `max_steps - decay_steps`) and always runs the full decay length before stopping.
    """

    def __init__(
        self,
        optimizer: torch.optim.Optimizer,
        max_steps: int,
        warmup_steps: int,
        decay_steps: int,
        min_lr_ratio: float = 0.10,
    ) -> None:
        self.optimizer = optimizer
        self.max_steps = max(int(max_steps), 1)
        self.warmup_steps = max(0, min(int(warmup_steps), self.max_steps))
        self.decay_steps = max(1, min(int(decay_steps), self.max_steps))
        self.min_lr_ratio = float(min_lr_ratio)
        self.base_lrs = [float(group["lr"]) for group in optimizer.param_groups]
        self.latest_decay_start = max(self.warmup_steps, self.max_steps - self.decay_steps)
        self.decay_start_step: int | None = None

    def trigger_decay(self, step: int) -> None:
        """
        Lock the start of the cosine decay phase at `max(step, warmup_steps)` if not yet decaying.
        """
        if self.decay_start_step is None:
            self.decay_start_step = min(max(int(step), self.warmup_steps), self.latest_decay_start)

    def in_decay(self, step: int) -> bool:
        """
        Return True once `step` has entered the cosine decay tail.
        """
        start = self.decay_start_step if self.decay_start_step is not None else self.latest_decay_start
        return int(step) >= start

    def is_finished(self, completed_steps: int) -> bool:
        """
        Return True once the full cosine decay tail or `max_steps` ceiling has completed.
        """
        if int(completed_steps) >= self.max_steps:
            return True
        if self.decay_start_step is None:
            return False
        return int(completed_steps) >= self.decay_start_step + self.decay_steps

    def lr_multiplier(self, step: int) -> float:
        """
        Compute the WSD learning-rate multiplier for zero-indexed `step`.
        """
        idx = int(step)
        if self.warmup_steps > 0 and idx < self.warmup_steps:
            return float(idx + 1) / float(self.warmup_steps)
        if self.decay_start_step is None and idx >= self.latest_decay_start:
            self.decay_start_step = self.latest_decay_start
        if self.decay_start_step is not None and idx >= self.decay_start_step:
            progress = min(1.0, float(idx - self.decay_start_step) / float(self.decay_steps))
            return float(self.min_lr_ratio + 0.5 * (1.0 - self.min_lr_ratio) * (1.0 + math.cos(math.pi * progress)))
        return 1.0

    def step(self, step_idx: int) -> float:
        """
        Apply the WSD learning rate for `step_idx` to every optimizer parameter group.
        """
        mult = self.lr_multiplier(step_idx)
        for group, base_lr in zip(self.optimizer.param_groups, self.base_lrs):
            group["lr"] = base_lr * mult
        return mult


class DualRateController:
    """
    Primal-dual multiplier on `official_load_balancing_loss`: held during WSD warmup, updated
    with a deadband during the stable plateau to lock realized rate onto `1 / N`, and frozen
    throughout cosine decay.
    """

    def __init__(
        self,
        target_rate: float,
        init_alpha: float,
        total_steps: int,
        warmup_frac: float = 0.10,
        decay_frac: float = 0.20,
        lr_dual: float = 0.10,
        ema_beta: float = 0.90,
        min_alpha: float = 0.01,
        max_alpha: float = 20.0,
        deadband: float = 0.01,
        warmup_steps: int | None = None,
    ) -> None:
        steps = max(int(total_steps), 1)
        self.target_rate = float(target_rate)
        self.alpha = float(init_alpha)
        self.warmup_steps = int(round(steps * warmup_frac)) if warmup_steps is None else max(0, int(warmup_steps))
        self.freeze_step = max(self.warmup_steps, steps - int(round(steps * decay_frac)))
        self.lr_dual = float(lr_dual)
        self.ema_beta = float(ema_beta)
        self.min_alpha = float(min_alpha)
        self.max_alpha = float(max_alpha)
        self.deadband = float(deadband)
        self.frozen = False
        self.ema_rate: float | None = None

    def freeze(self) -> None:
        """
        Permanently freeze `alpha` once cosine decay begins.
        """
        self.frozen = True

    def update(self, step: int, batch_rate: float) -> float:
        """
        Update smoothed rate and adjust `alpha` outside the deadband during the stable phase.
        """
        r = float(batch_rate)
        self.ema_rate = r if self.ema_rate is None else (self.ema_beta * self.ema_rate + (1.0 - self.ema_beta) * r)
        if not self.frozen and self.warmup_steps <= step < self.freeze_step:
            err = self.ema_rate - self.target_rate
            if abs(err) > self.deadband:
                updated = self.alpha * math.exp(self.lr_dual * err)
                self.alpha = float(min(self.max_alpha, max(self.min_alpha, updated)))
        return self.alpha


class PerStreamDualRateController:
    """
    Per-domain primal-dual rate controllers locking every seen training stream (`en`, `zh`, `code`)
    individually onto `target_rate` so multilingual routers cannot starve one script to overspend on another.
    """

    def __init__(
        self,
        stream_names: tuple[str, ...] | list[str],
        target_rate: float,
        init_alpha: float,
        total_steps: int,
        warmup_frac: float = 0.10,
        decay_frac: float = 0.20,
        lr_dual: float = 0.10,
        ema_beta: float = 0.90,
        min_alpha: float = 0.01,
        max_alpha: float = 50.0,
        deadband: float = 0.003,
        warmup_steps: int | None = None,
    ) -> None:
        self.target_rate = float(target_rate)
        self.controllers: dict[str, DualRateController] = {
            str(name): DualRateController(
                target_rate=target_rate,
                init_alpha=init_alpha,
                total_steps=total_steps,
                warmup_frac=warmup_frac,
                decay_frac=decay_frac,
                lr_dual=lr_dual,
                ema_beta=ema_beta,
                min_alpha=min_alpha,
                max_alpha=max_alpha,
                deadband=deadband,
                warmup_steps=warmup_steps,
            )
            for name in stream_names
        }

    def freeze(self) -> None:
        """
        Permanently freeze every per-stream dual multiplier when cosine decay begins.
        """
        for ctrl in self.controllers.values():
            ctrl.freeze()

    def alpha_for(self, stream_name: str) -> float:
        """
        Return the current dual multiplier for `stream_name`.
        """
        return float(self.controllers[stream_name].alpha)

    def alphas(self) -> dict[str, float]:
        """
        Return a snapshot mapping each stream name to its current dual multiplier.
        """
        return {k: float(c.alpha) for k, c in self.controllers.items()}

    def mean_alpha(self) -> float:
        """
        Return the mean dual multiplier across all active streams.
        """
        vals = [c.alpha for c in self.controllers.values()]
        return float(sum(vals) / max(len(vals), 1))

    def update(self, step: int, stream_rates: dict[str, float]) -> dict[str, float]:
        """
        Update each observed stream controller outside its deadband during the stable plateau.
        """
        for name, rate in stream_rates.items():
            if name in self.controllers:
                self.controllers[name].update(step, float(rate))
        return self.alphas()


def _streams_within_tolerance(rec: dict, target_rate: float, per_stream_tol: float | None) -> bool:
    """
    Return whether every per-stream validation rate in `rec` satisfies `|r_s - target_rate| <= per_stream_tol`.
    """
    sr = rec.get("stream_val_rates")
    if per_stream_tol is None or not sr:
        return True
    return all(abs(float(v) - target_rate) <= per_stream_tol for v in sr.values())


def _max_stream_dev(rec: dict, target_rate: float) -> float:
    """
    Return the worst absolute per-stream rate deviation from `target_rate` in `rec`.
    """
    sr = rec.get("stream_val_rates") or {}
    return max((abs(float(v) - target_rate) for v in sr.values()), default=0.0)


def select_rate_feasible_checkpoint(
    records: list[dict],
    target_rate: float,
    tol: float = 0.01,
    per_stream_tol: float | None = 0.015,
    tight_tol: float = 0.005,
    tight_loss_slack: float = 1e-4,
    require_feasible: bool = False,
) -> dict:
    """
    Choose the validation snapshot with lowest `val_loss` within `|val_rate - target_rate| <= tol`
    and optional per-stream feasibility `|r_s - target_rate| <= per_stream_tol`, tagging explicit
    feasibility metadata and optionally raising `RuntimeError` when no feasible checkpoint exists.
    """
    assert records, "validation records must be non-empty"

    feasible = [
        rec for rec in records
        if abs(float(rec["val_rate"]) - target_rate) <= tol
        and _streams_within_tolerance(rec, target_rate, per_stream_tol)
    ]
    if feasible:
        best = min(feasible, key=lambda rec: (float(rec["val_loss"]), abs(float(rec["val_rate"]) - target_rate)))
        tight = [
            rec for rec in feasible
            if abs(float(rec["val_rate"]) - target_rate) <= tight_tol
            and float(rec["val_loss"]) <= float(best["val_loss"]) + tight_loss_slack
        ]
        chosen = min(tight, key=lambda rec: (float(rec["val_loss"]), abs(float(rec["val_rate"]) - target_rate))) if tight else best
        return {**chosen, "rate_feasible": True, "feasibility_tier": "strict_per_stream"}

    overall_feasible = [rec for rec in records if abs(float(rec["val_rate"]) - target_rate) <= tol]
    if overall_feasible:
        chosen = min(overall_feasible, key=lambda rec: (_max_stream_dev(rec, target_rate), float(rec["val_loss"])))
        tier = "fallback_aggregate_only"
    else:
        chosen = min(records, key=lambda rec: (abs(float(rec["val_rate"]) - target_rate), float(rec["val_loss"])))
        tier = "fallback_nearest_infeasible"

    if require_feasible:
        raise RuntimeError(
            f"No rate-feasible checkpoint found for target_rate={target_rate:.4f} (tol=±{tol:.4f}, "
            f"per_stream_tol={per_stream_tol}); closest step={chosen['step']} "
            f"val_rate={float(chosen['val_rate']):.4f} stream_val_rates={chosen.get('stream_val_rates')} tier={tier}",
        )
    return {**chosen, "rate_feasible": False, "feasibility_tier": tier}


def prune_val_record_states(
    records: list[dict],
    target_rate: float,
    tol: float = 0.01,
    per_stream_tol: float | None = 0.015,
    tight_tol: float = 0.005,
) -> int:
    """
    Release CPU weight snapshots on validation records strictly dominated across all selection tiers,
    keeping at most 4 live snapshots in memory with identical `select_rate_feasible_checkpoint` output.
    """
    live = [(idx, rec) for idx, rec in enumerate(records) if rec.get("state") is not None]
    if len(live) <= 1:
        return 0

    keep: set[int] = set()
    strict = [
        (idx, rec) for idx, rec in live
        if abs(float(rec["val_rate"]) - target_rate) <= tol
        and _streams_within_tolerance(rec, target_rate, per_stream_tol)
    ]
    if strict:
        keep.add(min(strict, key=lambda x: (float(x[1]["val_loss"]), abs(float(x[1]["val_rate"]) - target_rate)))[0])
        tight = [(idx, rec) for idx, rec in strict if abs(float(rec["val_rate"]) - target_rate) <= tight_tol]
        if tight:
            keep.add(min(tight, key=lambda x: (float(x[1]["val_loss"]), abs(float(x[1]["val_rate"]) - target_rate)))[0])
    overall = [(idx, rec) for idx, rec in live if abs(float(rec["val_rate"]) - target_rate) <= tol]
    if overall:
        keep.add(min(overall, key=lambda x: (_max_stream_dev(x[1], target_rate), float(x[1]["val_loss"])))[0])
    keep.add(min(live, key=lambda x: (abs(float(x[1]["val_rate"]) - target_rate), float(x[1]["val_loss"])))[0])

    pruned = 0
    for idx, rec in live:
        if idx not in keep:
            rec["state"] = None
            pruned += 1
    return pruned


__all__ = [
    "ChunkLayer",
    "ConvergenceWSDScheduler",
    "DeChunkLayer",
    "DeChunkState",
    "DualRateController",
    "HNET_DEFAULT_HEADDIM",
    "HNET_EMA_PROB_EPS",
    "HNET_RATIO_LOSS_ALPHA",
    "PerStreamDualRateController",
    "RoutingModule",
    "RoutingModuleOutput",
    "RoutingModuleState",
    "STE",
    "build_hnet_param_groups",
    "dechunk_with_official_hnet",
    "load_balancing_loss",
    "make_official_dechunk_layer",
    "make_wsd_scheduler",
    "official_load_balancing_loss",
    "prune_val_record_states",
    "pytorch_mamba_chunk_scan_combined",
    "select_rate_feasible_checkpoint",
    "ste_func",
    "step_dechunk_layer",
]
