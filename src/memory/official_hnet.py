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
import sys
import types
from pathlib import Path

import torch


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
    RoutingModule,
    RoutingModuleOutput,
)
from hnet.utils.train import load_balancing_loss  # noqa: E402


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


__all__ = [
    "ChunkLayer",
    "DeChunkLayer",
    "HNET_DEFAULT_HEADDIM",
    "HNET_RATIO_LOSS_ALPHA",
    "RoutingModule",
    "RoutingModuleOutput",
    "STE",
    "dechunk_with_official_hnet",
    "load_balancing_loss",
    "make_official_dechunk_layer",
    "official_load_balancing_loss",
    "pytorch_mamba_chunk_scan_combined",
    "ste_func",
]
