"""
Shard-streamed loader, packed NF4 MoE expert bank, direct-slice FP8 LUT cache, and Q38-0 parity gate
for `Qwen/Qwen3.8-Flash-Next-FP8` on a single 102 GB G4 GPU.

Supports:
1. Stage A partial loading (`max_loaded_layer=1`, 39 shards, native block-FP8, `< 11 GB` VRAM).
2. Stage B full 48-layer loading (`expert_quant="nf4"`, `gpu_layers=48, cpu_layers=0`, `~74.8 GB` VRAM)
   using `int32` `F.embedding` byte-pair NF4 unpacking, 64-expert tiled grouped GEMM, zero-sync `bmm`
   small-token decode, and optional local packed-backbone caching keyed by HF revision and group size.
3. Direct slice ingestion into a pre-allocated CPU `FP8EmbeddingTable(320_001_536, 160)` with flat `.bin`
   cache reload and `_CPULUTForwardHook` CPU-to-GPU wrapping.
4. G4-only `Q38-0` native-FP8 vs. `PackedNF4Experts` BPB, relative BPB, top-1, and KL parity gate.
"""

from __future__ import annotations

import argparse
import gc
import json
import math
from pathlib import Path
import re
import shutil
import time

import numpy as np
from safetensors import safe_open
from safetensors.torch import save_file
import torch
import torch.nn as nn
import torch.nn.functional as F

from evaluation.acl_bootstrap_stats import collect_runtime_env_metadata, save_json_atomic


# Canonical 16-entry NormalFloat (NF4) quantile codebook.
NF4_CODEBOOK_VALUES = (
    -1.0,
    -0.6961928009986877,
    -0.5250730514526367,
    -0.39491748809814453,
    -0.28444138169288635,
    -0.18477343022823334,
    -0.09105003625154495,
    0.0,
    0.07958029955625534,
    0.16093020141124725,
    0.24611230194568634,
    0.33791524171829224,
    0.44070982933044434,
    0.5626170039176941,
    0.7229568362236023,
    1.0,
)

FP8_BLOCK_SIZE = (128, 128)
NF4_DEFAULT_GROUP_SIZE = 64
SMALL_BMM_TOKEN_THRESHOLD = 8
EXPERT_TILE_SIZE = 64
Q38_PARITY_MAX_DELTA_BPB = 0.005
Q38_PARITY_MAX_REL_BPB = 0.01
Q38_PARITY_MIN_TOP1 = 0.93
Q38_PARITY_MAX_KL = 0.06
G4_MIN_VRAM_BYTES = 90 * (1024**3)
LUT_CACHE_MIN_FREE_MARGIN_BYTES = 12 * (1024**3)
PACKED_BACKBONE_MIN_FREE_BYTES = 82 * (1024**3)

_LUT_SHARD_RE = re.compile(r"^model\.language_model\.layers\.(\d+)\.ple\.ple_embedding\.ngram_embedding\.shard_(\d+)\.weight$")
_EXPERT_KEY_RE = re.compile(
    r"^model\.language_model\.layers\.(\d+)\.mlp\.experts\.(\d+)\.(gate_proj|up_proj|down_proj)\.(weight|weight_scale_inv)$"
)
_LAYER_KEY_RE = re.compile(r"^model\.language_model\.layers\.(\d+)\.")
_PLE_HASH_BUFFERS = frozenset({"layer_multipliers", "ngram_heads_vocab_sizes", "ngram_heads_offsets"})


def nf4_codebook(device: torch.device | str = "cpu", dtype: torch.dtype = torch.float32) -> torch.Tensor:
    """
    Return the 16-entry NormalFloat quantile codebook tensor on `device` in `dtype`.
    """
    return torch.tensor(NF4_CODEBOOK_VALUES, device=device, dtype=dtype)


def build_nf4_byte_pair_lut(device: torch.device | str = "cpu", dtype: torch.dtype = torch.bfloat16) -> torch.Tensor:
    """
    Build the `(256, 2)` byte-pair lookup table mapping each packed `uint8` byte to `(low_nibble, high_nibble)`.
    """
    cb = nf4_codebook(device="cpu", dtype=torch.float32)
    vals = torch.arange(256, dtype=torch.int64)
    low = cb[vals & 0x0F]
    high = cb[(vals >> 4) & 0x0F]
    return torch.stack((low, high), dim=-1).to(device=device, dtype=dtype)


def _normalize_block_size(block_size: int | tuple[int, int]) -> tuple[int, int]:
    """
    Normalize scalar or 2-tuple block-FP8 quantization sizes to `(row_blk, col_blk)`.
    """
    if isinstance(block_size, int):
        return (int(block_size), int(block_size))
    return (int(block_size[0]), int(block_size[1]))


def dequantize_block_fp8(
    weight_fp8: torch.Tensor,
    scale_inv: torch.Tensor,
    block_size: int | tuple[int, int] = FP8_BLOCK_SIZE,
    out_dtype: torch.dtype = torch.bfloat16,
) -> torch.Tensor:
    """
    Dequantize a 2D or 3D block-FP8 weight tensor using `[row_blk, col_blk]` inverse scales.
    """
    rows, cols = weight_fp8.shape[-2], weight_fp8.shape[-1]
    row_blk, col_blk = _normalize_block_size(block_size)
    weight = weight_fp8.to(out_dtype)

    scale = scale_inv.to(device=weight.device, dtype=out_dtype)
    scale = scale.repeat_interleave(row_blk, dim=-2)[..., :rows, :]
    scale = scale.repeat_interleave(col_blk, dim=-1)[..., :, :cols]
    return weight * scale


def pack_nf4_groupwise(weight: torch.Tensor, group_size: int = NF4_DEFAULT_GROUP_SIZE) -> tuple[torch.Tensor, torch.Tensor]:
    """
    Quantize `weight` along contiguous input-channel groups to canonical NF4 and pack two 4-bit indices per byte.
    """
    in_features = int(weight.shape[-1])
    assert in_features % group_size == 0, f"in_features={in_features} not divisible by group_size={group_size}"
    assert group_size % 2 == 0, f"group_size={group_size} must be even for nibble packing"

    w_f = weight.float()
    lead_shape = w_f.shape[:-1]
    grouped = w_f.reshape(*lead_shape, in_features // group_size, group_size)
    scales = grouped.abs().amax(dim=-1, keepdim=True).clamp_min(1e-8)
    normed = (grouped / scales).clamp(-1.0, 1.0)

    cb = nf4_codebook(device=w_f.device, dtype=torch.float32)
    q_idx = (normed.unsqueeze(-1) - cb).abs().argmin(dim=-1).to(torch.uint8)
    flat_q = q_idx.reshape(*lead_shape, in_features)
    packed = (flat_q[..., 0::2] & 0x0F) | ((flat_q[..., 1::2] & 0x0F) << 4)
    return packed.contiguous(), scales.squeeze(-1).to(torch.bfloat16).contiguous()


def unpack_nf4_groupwise(
    packed: torch.Tensor,
    scales: torch.Tensor,
    codebook: torch.Tensor | None = None,
    group_size: int = NF4_DEFAULT_GROUP_SIZE,
    out_dtype: torch.dtype = torch.bfloat16,
    byte_pair_lut: torch.Tensor | None = None,
) -> torch.Tensor:
    """
    Unpack `uint8` NF4 indices strictly in `int32` via `F.embedding` byte-pair LUT and rescale by `scales`.
    """
    del codebook
    lut = (
        byte_pair_lut.to(device=packed.device, dtype=out_dtype)
        if byte_pair_lut is not None
        else build_nf4_byte_pair_lut(device=packed.device, dtype=out_dtype)
    )
    vals = F.embedding(packed.int(), lut).flatten(-2)
    in_features = int(vals.shape[-1])
    grouped = vals.reshape(*vals.shape[:-1], in_features // group_size, group_size)
    return (grouped * scales.to(device=packed.device, dtype=out_dtype).unsqueeze(-1)).reshape(*vals.shape)


def _supports_cuda_grouped_mm(selected_x: torch.Tensor, weights_3d: torch.Tensor) -> bool:
    """
    Return True when `torch._grouped_mm` is supported on the active CUDA device and PyTorch build.
    """
    if not (
        selected_x.is_cuda
        and selected_x.dtype == torch.bfloat16
        and weights_3d.dtype == torch.bfloat16
        and hasattr(torch, "_grouped_mm")
    ):
        return False
    ver_parts = torch.__version__.split("+")[0].split(".")[:2]
    torch_mm = (int(ver_parts[0]), int(ver_parts[1]))
    sm_major = int(torch.cuda.get_device_capability(selected_x.device)[0])
    return sm_major == 9 or (sm_major >= 8 and torch_mm >= (2, 9))


class PackedNF4Experts(nn.Module):
    """
    Drop-in 4-bit NormalFloat MoE expert bank replacing `Qwen4ExpTextExperts` in GPU HBM.

    Uses zero-sync batched `torch.bmm` for small batches (`B * T <= 8`) and 64-expert tiled
    grouped GEMM for larger batches, unpacking strictly via `int32` `F.embedding` byte-pair LUT.
    """

    def __init__(
        self,
        num_experts: int,
        hidden_dim: int,
        intermediate_dim: int,
        group_size: int = NF4_DEFAULT_GROUP_SIZE,
        device: torch.device | str = "cpu",
    ) -> None:
        super().__init__()
        assert hidden_dim % group_size == 0 and intermediate_dim % group_size == 0
        self.num_experts = int(num_experts)
        self.hidden_dim = int(hidden_dim)
        self.intermediate_dim = int(intermediate_dim)
        self.group_size = int(group_size)
        self.force_path = "auto"

        dev = torch.device(device)
        self.register_buffer("byte_pair_lut", build_nf4_byte_pair_lut(device=dev, dtype=torch.bfloat16), persistent=False)
        self.register_buffer(
            "gate_up_packed",
            torch.empty((self.num_experts, 2 * self.intermediate_dim, self.hidden_dim // 2), dtype=torch.uint8, device=dev),
        )
        self.register_buffer(
            "gate_up_scales",
            torch.empty((self.num_experts, 2 * self.intermediate_dim, self.hidden_dim // self.group_size), dtype=torch.bfloat16, device=dev),
        )
        self.register_buffer(
            "down_packed",
            torch.empty((self.num_experts, self.hidden_dim, self.intermediate_dim // 2), dtype=torch.uint8, device=dev),
        )
        self.register_buffer(
            "down_scales",
            torch.empty((self.num_experts, self.hidden_dim, self.intermediate_dim // self.group_size), dtype=torch.bfloat16, device=dev),
        )

    @torch.no_grad()
    def set_expert_from_bf16(
        self,
        expert_idx: int,
        gate_proj: torch.Tensor,
        up_proj: torch.Tensor,
        down_proj: torch.Tensor,
    ) -> None:
        """
        Pack one expert's `(gate_proj, up_proj, down_proj)` BF16/FP32 matrices directly into NF4 buffers.
        """
        dev = self.gate_up_packed.device
        gate_up = torch.cat((gate_proj.to(dev), up_proj.to(dev)), dim=0)
        gu_p, gu_s = pack_nf4_groupwise(gate_up, group_size=self.group_size)
        dn_p, dn_s = pack_nf4_groupwise(down_proj.to(dev), group_size=self.group_size)
        self.gate_up_packed[expert_idx].copy_(gu_p)
        self.gate_up_scales[expert_idx].copy_(gu_s)
        self.down_packed[expert_idx].copy_(dn_p)
        self.down_scales[expert_idx].copy_(dn_s)

    @torch.no_grad()
    def set_expert_from_fp8(
        self,
        expert_idx: int,
        gate_w: torch.Tensor,
        gate_s: torch.Tensor,
        up_w: torch.Tensor,
        up_s: torch.Tensor,
        down_w: torch.Tensor,
        down_s: torch.Tensor,
        block_size: int | tuple[int, int] = FP8_BLOCK_SIZE,
    ) -> None:
        """
        Dequantize one expert's block-FP8 weights on the target device and pack them into NF4 buffers.
        """
        dev = self.gate_up_packed.device
        gate_bf16 = dequantize_block_fp8(gate_w.to(dev), gate_s.to(dev), block_size=block_size, out_dtype=torch.bfloat16)
        up_bf16 = dequantize_block_fp8(up_w.to(dev), up_s.to(dev), block_size=block_size, out_dtype=torch.bfloat16)
        down_bf16 = dequantize_block_fp8(down_w.to(dev), down_s.to(dev), block_size=block_size, out_dtype=torch.bfloat16)
        self.set_expert_from_bf16(expert_idx, gate_bf16, up_bf16, down_bf16)

    def _unpack_slice(self, packed: torch.Tensor, scales: torch.Tensor, out_dtype: torch.dtype) -> torch.Tensor:
        """
        Unpack a slice of packed NF4 weights using the module's `byte_pair_lut` strictly in `int32`.
        """
        lut = self.byte_pair_lut if self.byte_pair_lut.dtype == out_dtype else self.byte_pair_lut.to(out_dtype)
        return unpack_nf4_groupwise(
            packed,
            scales,
            group_size=self.group_size,
            out_dtype=out_dtype,
            byte_pair_lut=lut,
        )

    def _forward_small_bmm(
        self,
        hidden_states: torch.Tensor,
        top_k_index: torch.Tensor,
        top_k_weights: torch.Tensor,
    ) -> torch.Tensor:
        """
        Zero-sync small-batch (`B * T <= 8`) decode path using batched `torch.bmm` over selected experts.
        """
        n_tok, hidden_dim = hidden_states.shape
        k_top = int(top_k_index.shape[-1])
        compute_dtype = hidden_states.dtype

        valid_slot = (top_k_index >= 0) & (top_k_index < self.num_experts)
        safe_idx = top_k_index.clamp(0, self.num_experts - 1).reshape(-1)

        w_gu = self._unpack_slice(self.gate_up_packed[safe_idx], self.gate_up_scales[safe_idx], compute_dtype)
        x_rep = hidden_states.unsqueeze(1).expand(n_tok, k_top, hidden_dim).reshape(n_tok * k_top, 1, hidden_dim)
        proj = torch.bmm(x_rep, w_gu.transpose(1, 2)).squeeze(1)
        del w_gu

        gate, up = proj.chunk(2, dim=-1)
        act = (F.silu(gate) * up).unsqueeze(1)
        del proj, gate, up

        w_dn = self._unpack_slice(self.down_packed[safe_idx], self.down_scales[safe_idx], compute_dtype)
        out = torch.bmm(act, w_dn.transpose(1, 2)).squeeze(1).view(n_tok, k_top, hidden_dim)
        del w_dn, act

        eff_w = (top_k_weights.to(compute_dtype) * valid_slot.to(compute_dtype)).unsqueeze(-1)
        return (out * eff_w).sum(dim=1).to(hidden_states.dtype)

    def _grouped_linear(
        self,
        selected_x: torch.Tensor,
        weights_3d: torch.Tensor,
        offsets: torch.Tensor,
    ) -> torch.Tensor:
        """
        Execute grouped matrix multiplication via capability-gated `torch._grouped_mm` or slice matmuls.
        """
        if _supports_cuda_grouped_mm(selected_x, weights_3d):
            return torch._grouped_mm(selected_x, weights_3d.transpose(1, 2), offs=offsets)

        out = selected_x.new_empty((selected_x.shape[0], weights_3d.shape[1]))
        offs_cpu = offsets.cpu().tolist()
        prev = 0
        for exp_idx, end in enumerate(offs_cpu):
            if end > prev:
                out[prev:end] = F.linear(selected_x[prev:end], weights_3d[exp_idx])
            prev = end
        return out

    def _forward_grouped(
        self,
        hidden_states: torch.Tensor,
        top_k_index: torch.Tensor,
        top_k_weights: torch.Tensor,
    ) -> torch.Tensor:
        """
        Prefill / large-batch path processing active experts in `EXPERT_TILE_SIZE`-expert BF16 tiles.
        """
        compute_dtype = hidden_states.dtype
        num_top_k = int(top_k_index.shape[-1])
        flat_exp = top_k_index.reshape(-1)
        flat_w = top_k_weights.reshape(-1)

        valid_mask = (flat_exp >= 0) & (flat_exp < self.num_experts)
        flat_exp = flat_exp[valid_mask]
        flat_w = flat_w[valid_mask]
        flat_tok = torch.arange(top_k_index.numel(), device=hidden_states.device)[valid_mask] // num_top_k
        if flat_exp.numel() == 0:
            return torch.zeros_like(hidden_states)

        exp_sorted, perm = torch.sort(flat_exp)
        tok_sorted = flat_tok[perm]
        w_sorted = flat_w[perm]
        sel_h = hidden_states[tok_sorted]

        counts = torch.bincount(exp_sorted, minlength=self.num_experts)
        starts = torch.zeros(self.num_experts + 1, dtype=torch.int64, device=hidden_states.device)
        starts[1:] = torch.cumsum(counts, dim=0)
        final = torch.zeros_like(hidden_states)

        for tile_lo in range(0, self.num_experts, EXPERT_TILE_SIZE):
            tile_hi = min(tile_lo + EXPERT_TILE_SIZE, self.num_experts)
            tok_lo, tok_hi = int(starts[tile_lo].item()), int(starts[tile_hi].item())
            if tok_hi == tok_lo:
                continue

            tile_offs = torch.cumsum(counts[tile_lo:tile_hi], dim=0, dtype=torch.int32)
            w_gu = self._unpack_slice(self.gate_up_packed[tile_lo:tile_hi], self.gate_up_scales[tile_lo:tile_hi], compute_dtype)
            proj = self._grouped_linear(sel_h[tok_lo:tok_hi], w_gu, tile_offs)
            del w_gu

            gate, up = proj.chunk(2, dim=-1)
            act = F.silu(gate) * up
            del proj, gate, up

            w_dn = self._unpack_slice(self.down_packed[tile_lo:tile_hi], self.down_scales[tile_lo:tile_hi], compute_dtype)
            out = self._grouped_linear(act, w_dn, tile_offs)
            del w_dn, act

            weighted = out * w_sorted[tok_lo:tok_hi].to(compute_dtype).unsqueeze(-1)
            final.index_add_(0, tok_sorted[tok_lo:tok_hi], weighted.to(final.dtype))
        return final

    def forward(
        self,
        hidden_states: torch.Tensor,
        top_k_index: torch.Tensor,
        top_k_weights: torch.Tensor,
    ) -> torch.Tensor:
        """
        Compute routed SwiGLU MoE expert outputs matching `Qwen4ExpTextExperts.forward`.
        """
        if hidden_states.shape[0] == 0:
            return torch.zeros_like(hidden_states)
        if self.force_path == "decode" or (self.force_path == "auto" and hidden_states.shape[0] <= SMALL_BMM_TOKEN_THRESHOLD):
            return self._forward_small_bmm(hidden_states, top_k_index, top_k_weights)
        return self._forward_grouped(hidden_states, top_k_index, top_k_weights)


class NativeFP8Experts(nn.Module):
    """
    Exact native block-FP8 (`W8A16` BF16-dequant) MoE expert bank for Stage A (`L0..L1`) and Q38-0 parity checks.
    """

    def __init__(
        self,
        num_experts: int,
        hidden_dim: int,
        intermediate_dim: int,
        block_size: int | tuple[int, int] = FP8_BLOCK_SIZE,
        device: torch.device | str = "cpu",
    ) -> None:
        super().__init__()
        self.num_experts = int(num_experts)
        self.hidden_dim = int(hidden_dim)
        self.intermediate_dim = int(intermediate_dim)
        self.block_size = _normalize_block_size(block_size)
        assert self.intermediate_dim % self.block_size[0] == 0, "intermediate_dim must be divisible by row block_size"

        dev = torch.device(device)
        gu_sr = (2 * self.intermediate_dim + self.block_size[0] - 1) // self.block_size[0]
        gu_sc = (self.hidden_dim + self.block_size[1] - 1) // self.block_size[1]
        dn_sr = (self.hidden_dim + self.block_size[0] - 1) // self.block_size[0]
        dn_sc = (self.intermediate_dim + self.block_size[1] - 1) // self.block_size[1]

        self.register_buffer("gate_up_weight", torch.empty((self.num_experts, 2 * self.intermediate_dim, self.hidden_dim), dtype=torch.float8_e4m3fn, device=dev))
        self.register_buffer("gate_up_scale_inv", torch.empty((self.num_experts, gu_sr, gu_sc), dtype=torch.float32, device=dev))
        self.register_buffer("down_weight", torch.empty((self.num_experts, self.hidden_dim, self.intermediate_dim), dtype=torch.float8_e4m3fn, device=dev))
        self.register_buffer("down_scale_inv", torch.empty((self.num_experts, dn_sr, dn_sc), dtype=torch.float32, device=dev))

    @torch.no_grad()
    def set_expert_from_fp8(
        self,
        expert_idx: int,
        gate_w: torch.Tensor,
        gate_s: torch.Tensor,
        up_w: torch.Tensor,
        up_s: torch.Tensor,
        down_w: torch.Tensor,
        down_s: torch.Tensor,
    ) -> None:
        """
        Copy one expert's native block-FP8 weights and inverse scales directly into storage buffers.
        """
        dev = self.gate_up_weight.device
        self.gate_up_weight[expert_idx].copy_(torch.cat((gate_w, up_w), dim=0).to(device=dev, dtype=torch.float8_e4m3fn))
        self.gate_up_scale_inv[expert_idx].copy_(torch.cat((gate_s, up_s), dim=0).to(device=dev, dtype=torch.float32))
        self.down_weight[expert_idx].copy_(down_w.to(device=dev, dtype=torch.float8_e4m3fn))
        self.down_scale_inv[expert_idx].copy_(down_s.to(device=dev, dtype=torch.float32))

    def forward(
        self,
        hidden_states: torch.Tensor,
        top_k_index: torch.Tensor,
        top_k_weights: torch.Tensor,
    ) -> torch.Tensor:
        """
        Compute exact `W8A16` block-FP8 SwiGLU MoE expert outputs for all active experts.
        """
        if hidden_states.shape[0] == 0:
            return torch.zeros_like(hidden_states)

        final = torch.zeros_like(hidden_states)
        out_dev = hidden_states.device
        out_dtype = hidden_states.dtype
        hit_experts = torch.unique(top_k_index)
        hit_experts = hit_experts[(hit_experts >= 0) & (hit_experts < self.num_experts)]

        for exp_id in hit_experts.tolist():
            tok_idx, k_pos = torch.where(top_k_index == exp_id)
            w_gu = dequantize_block_fp8(
                self.gate_up_weight[exp_id].to(out_dev),
                self.gate_up_scale_inv[exp_id].to(out_dev),
                block_size=self.block_size,
                out_dtype=out_dtype,
            )
            w_dn = dequantize_block_fp8(
                self.down_weight[exp_id].to(out_dev),
                self.down_scale_inv[exp_id].to(out_dev),
                block_size=self.block_size,
                out_dtype=out_dtype,
            )
            gate, up = F.linear(hidden_states[tok_idx], w_gu).chunk(2, dim=-1)
            out = F.linear(F.silu(gate) * up, w_dn) * top_k_weights[tok_idx, k_pos, None].to(out_dtype)
            final.index_add_(0, tok_idx, out.to(final.dtype))
        return final


class FP8EmbeddingTable(nn.Module):
    """
    CPU-resident FP8 n-gram table supporting direct slice ingestion and revision-keyed flat cache reload.
    """

    def __init__(
        self,
        num_embeddings: int,
        embedding_dim: int,
        weight_tensor: torch.Tensor | None = None,
        scale_dtype: torch.dtype = torch.bfloat16,
    ) -> None:
        super().__init__()
        self.num_embeddings = int(num_embeddings)
        self.embedding_dim = int(embedding_dim)
        raw = (
            weight_tensor
            if weight_tensor is not None
            else torch.empty((self.num_embeddings, self.embedding_dim), dtype=torch.float8_e4m3fn, device="cpu")
        )
        self.weight = nn.Parameter(raw, requires_grad=False)
        self.weight_scale = nn.Parameter(torch.ones((1,), dtype=scale_dtype, device="cpu"), requires_grad=False)

    @torch.no_grad()
    def copy_shard(self, shard_idx: int, tensor: torch.Tensor, split_parts: int) -> tuple[int, int]:
        """
        Copy one checkpoint shard directly into its pre-allocated row slice without `torch.cat` duplication.
        """
        chunk_rows = math.ceil(self.num_embeddings / int(split_parts))
        start = int(shard_idx) * chunk_rows
        end = start + int(tensor.shape[0])
        assert end <= self.num_embeddings, f"LUT shard {shard_idx} end={end} exceeds num_embeddings={self.num_embeddings}"
        self.weight.data[start:end].copy_(tensor.to(device="cpu", dtype=torch.float8_e4m3fn))
        return start, end

    def save_flat_cache(
        self,
        cache_dir: Path,
        *,
        model_id: str = "",
        revision: str = "",
        min_free_bytes: int | None = None,
    ) -> bool:
        """
        Persist raw FP8 LUT bytes, per-tensor scale, and provenance `meta.json` when disk headroom suffices.
        """
        cache_dir.parent.mkdir(parents=True, exist_ok=True)
        table_bytes = int(self.weight.numel() * self.weight.element_size())
        req_free = int(min_free_bytes) if min_free_bytes is not None else (
            table_bytes + LUT_CACHE_MIN_FREE_MARGIN_BYTES if table_bytes >= (1024**3) else table_bytes
        )
        free_bytes = int(shutil.disk_usage(cache_dir.parent).free)
        if free_bytes < req_free:
            print(
                f"[qwen38-stream] Skipping flat LUT disk cache at {cache_dir} "
                f"(free={free_bytes / (1024**3):.1f} GiB < required={req_free / (1024**3):.1f} GiB)",
                flush=True,
            )
            return False

        cache_dir.mkdir(parents=True, exist_ok=True)
        bin_path = cache_dir / "ngram_fp8.bin"
        tmp_bin = cache_dir / "ngram_fp8.tmp.bin"
        self.weight.data.view(torch.uint8).numpy().tofile(tmp_bin)
        tmp_bin.replace(bin_path)

        torch.save({"weight_scale": self.weight_scale.detach().cpu()}, cache_dir / "ngram_scale.pt")
        meta = {
            "model_id": str(model_id),
            "revision": str(revision),
            "num_embeddings": self.num_embeddings,
            "embedding_dim": self.embedding_dim,
            "scale_dtype": str(self.weight_scale.dtype),
        }
        save_json_atomic(cache_dir / "meta.json", meta)
        return True

    @classmethod
    def load_flat_cache(
        cls,
        cache_dir: Path,
        mmap: bool = False,
        *,
        expected_model_id: str = "",
        expected_revision: str = "",
    ) -> FP8EmbeddingTable | None:
        """
        Load a cached flat FP8 LUT from `cache_dir` validating `model_id` and `revision` when supplied.
        """
        bin_path = cache_dir / "ngram_fp8.bin"
        scale_path = cache_dir / "ngram_scale.pt"
        meta_path = cache_dir / "meta.json"
        if not (bin_path.is_file() and scale_path.is_file() and meta_path.is_file()):
            return None

        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        if expected_model_id and meta.get("model_id") and meta.get("model_id") != expected_model_id:
            return None
        if expected_revision and meta.get("revision") and meta.get("revision") != expected_revision:
            return None

        rows, dim = int(meta["num_embeddings"]), int(meta["embedding_dim"])
        if mmap:
            arr = np.memmap(bin_path, dtype=np.uint8, mode="c", shape=(rows, dim))
        else:
            arr = np.fromfile(bin_path, dtype=np.uint8).reshape(rows, dim)

        scale_payload = torch.load(scale_path, map_location="cpu", weights_only=True)
        scale = scale_payload["weight_scale"]
        table = cls(rows, dim, weight_tensor=torch.from_numpy(arr).view(torch.float8_e4m3fn), scale_dtype=scale.dtype)
        table.weight_scale.data.copy_(scale)
        return table

    def forward(self, indices: torch.Tensor) -> torch.Tensor:
        """
        Gather FP8 rows at `indices` and rescale by the per-tensor `weight_scale`.
        """
        rows = F.embedding(indices, self.weight)
        return rows.to(self.weight_scale.dtype) * self.weight_scale


class _StreamedCPULUTHook:
    """
    Callable wrapper executing CPU-pinned `ple_embedding.forward` and returning results on activation device.
    """

    _is_cpu_lut_wrapped = True

    def __init__(self, orig_fn) -> None:
        self.orig_fn = orig_fn

    def __call__(self, input_ids: torch.Tensor, cache=None, **kwargs) -> torch.Tensor:
        src_dev = input_ids.device
        out = self.orig_fn(input_ids.to("cpu"), cache, **kwargs)
        return out.to(src_dev, non_blocking=False)


class _NoOpDecoderLayer(nn.Module):
    """
    Zero-memory placeholder for unloaded decoder layers during Stage A Layer-2 `layer_recon` training.
    """

    def forward(self, hidden_states: torch.Tensor, *args, **kwargs) -> torch.Tensor:
        del args, kwargs
        return hidden_states


def _set_nested_tensor(root: nn.Module, dotted_name: str, tensor: torch.Tensor, target_device: torch.device) -> None:
    """
    Assign a materialized parameter or buffer onto its owning submodule preserving checkpoint dtype verbatim.
    """
    parts = dotted_name.split(".")
    owner = root
    for attr in parts[:-1]:
        owner = getattr(owner, attr)
    leaf = parts[-1]
    materialized = tensor.to(device=target_device)

    if leaf in owner._parameters:
        owner._parameters[leaf] = nn.Parameter(materialized, requires_grad=False)
        return
    if leaf in owner._buffers:
        owner._buffers[leaf] = materialized
        return
    raise KeyError(f"Unknown parameter/buffer {dotted_name!r} on {type(owner).__name__}")


def _resolve_target_device_for_key(key: str, exec_device: torch.device) -> torch.device:
    """
    Keep all non-expert language-model weights on `exec_device` and pin `ple_embedding` buffers on CPU.
    """
    if ".ple.ple_embedding." in key:
        return torch.device("cpu")
    return exec_device


def _resolve_hf_revision(model_id: str, local_dir: Path | None) -> str:
    """
    Resolve the exact HuggingFace commit SHA for `model_id` (or `"local"` for local directories).
    """
    if local_dir is not None:
        return f"local:{local_dir.resolve()}"
    try:
        from huggingface_hub import HfApi  # noqa: PLC0415

        info = HfApi().model_info(model_id)
        return str(getattr(info, "sha", "") or "main")
    except Exception:
        return "main"


def _rebuild_ple_hash_buffers_if_missing(model: nn.Module, weight_map: dict[str, str], ple_idx: int) -> None:
    """
    Materialize deterministic PLE hash buffers on CPU only when absent from `weight_map`.
    """
    lm = model.model.language_model
    ple_emb = lm.layers[ple_idx].ple.ple_embedding
    prefix = f"model.language_model.layers.{ple_idx}.ple.ple_embedding"
    missing = [b for b in _PLE_HASH_BUFFERS if b in ple_emb._buffers and f"{prefix}.{b}" not in weight_map]
    if not missing:
        return
    rebuilt = type(ple_emb)(config=lm.config, layer_idx=ple_idx)
    for b_name in missing:
        ple_emb._buffers[b_name] = rebuilt._buffers[b_name].detach().to(device="cpu").clone()


def audit_weight_map_coverage(
    model: nn.Module,
    weight_map: dict[str, str],
    max_loaded_layer: int | None,
) -> None:
    """
    Verify before downloading shard 1 that every active non-expert parameter/persistent buffer is covered by `weight_map`.
    """
    lm = model.model.language_model
    missing: list[str] = []
    for name, param in lm.named_parameters():
        full = f"model.language_model.{name}"
        if max_loaded_layer is not None and name.startswith("hyper_connection_mixer."):
            continue
        if ".mlp.experts." in name or ".ple.ple_embedding.ngram_embedding." in name:
            continue
        if param.device.type == "meta" and full not in weight_map:
            missing.append(full)

    for name, buf in lm.named_buffers():
        full = f"model.language_model.{name}"
        if max_loaded_layer is not None and name.startswith("hyper_connection_mixer."):
            continue
        if ".mlp.experts." in name or ".ple.ple_embedding.ngram_embedding." in name or name.startswith("rotary_emb."):
            continue
        if buf.device.type == "meta" and full not in weight_map:
            missing.append(full)

    if max_loaded_layer is None and hasattr(model, "lm_head"):
        for name, param in model.lm_head.named_parameters():
            full = f"lm_head.{name}"
            if param.device.type == "meta" and full not in weight_map:
                missing.append(full)

    if missing:
        raise KeyError(f"Pre-stream weight_map audit found missing active checkpoint tensors: {missing[:8]}")


class Qwen38ShardIngestor:
    """
    Streams `Qwen/Qwen3.8-Flash-Next-FP8` safetensors shards into a meta-initialized model,
    persisting `pending_experts` across adjacent sorted shards so split experts ingest cleanly.
    """

    def __init__(
        self,
        model: nn.Module,
        weight_map: dict[str, str],
        lut_table: FP8EmbeddingTable,
        split_parts: int,
        gpu_layers: int,
        expert_quant: str,
        exec_device: torch.device,
        max_loaded_layer: int | None = None,
        skip_lut_shards: bool = False,
        block_size: int | tuple[int, int] = FP8_BLOCK_SIZE,
    ) -> None:
        self.model = model
        self.weight_map = weight_map
        self.lut_table = lut_table
        self.split_parts = int(split_parts)
        self.gpu_layers = int(gpu_layers)
        self.expert_quant = expert_quant
        self.exec_device = exec_device
        self.max_loaded_layer = max_loaded_layer
        self.skip_lut_shards = skip_lut_shards
        self.block_size = _normalize_block_size(block_size)
        self.pending_experts: dict[tuple[int, int], dict[str, torch.Tensor]] = {}
        self.lut_shards_loaded = 0
        self.experts_loaded = 0

    def is_needed_key(self, key: str) -> bool:
        """
        Return True when checkpoint tensor `key` belongs to the active language-model subset.
        """
        if key.startswith("model.visual.") or key.startswith("mtp."):
            return False
        if self.skip_lut_shards and (_LUT_SHARD_RE.match(key) or key.endswith(".ngram_embedding.weight_scale")):
            return False
        if self.max_loaded_layer is not None:
            if key.startswith("lm_head.") or key.startswith("model.language_model.hyper_connection_mixer."):
                return False
            layer_m = _LAYER_KEY_RE.match(key)
            if layer_m is not None and int(layer_m.group(1)) > self.max_loaded_layer:
                return False
        return True

    def needed_shards(self) -> list[str]:
        """
        Return strictly sorted unique safetensors shard filenames containing at least one needed tensor.
        """
        return sorted({shard for key, shard in self.weight_map.items() if self.is_needed_key(key)})

    def _ingest_expert_group(self, layer_idx: int, expert_idx: int, parts: dict[str, torch.Tensor]) -> None:
        """
        Populate one routed MoE expert from its 6 block-FP8 tensors (`gate/up/down` weight and scale_inv).
        """
        required = (
            "gate_proj.weight",
            "gate_proj.weight_scale_inv",
            "up_proj.weight",
            "up_proj.weight_scale_inv",
            "down_proj.weight",
            "down_proj.weight_scale_inv",
        )
        assert all(req in parts for req in required), f"incomplete expert tensors at L{layer_idx}.E{expert_idx}: {sorted(parts)}"

        experts_mod = self.model.model.language_model.layers[layer_idx].mlp.experts
        if isinstance(experts_mod, PackedNF4Experts):
            experts_mod.set_expert_from_fp8(
                expert_idx,
                parts["gate_proj.weight"],
                parts["gate_proj.weight_scale_inv"],
                parts["up_proj.weight"],
                parts["up_proj.weight_scale_inv"],
                parts["down_proj.weight"],
                parts["down_proj.weight_scale_inv"],
                block_size=self.block_size,
            )
        else:
            experts_mod.set_expert_from_fp8(
                expert_idx,
                parts["gate_proj.weight"],
                parts["gate_proj.weight_scale_inv"],
                parts["up_proj.weight"],
                parts["up_proj.weight_scale_inv"],
                parts["down_proj.weight"],
                parts["down_proj.weight_scale_inv"],
            )
        self.experts_loaded += 1

    def ingest_shard(self, shard_path: Path) -> None:
        """
        Read one safetensors shard and copy every needed tensor directly into target memory.
        """
        with safe_open(str(shard_path), framework="pt", device="cpu") as fh:
            for key in fh.keys():
                if not self.is_needed_key(key):
                    continue

                lut_m = _LUT_SHARD_RE.match(key)
                if lut_m is not None:
                    self.lut_table.copy_shard(int(lut_m.group(2)), fh.get_tensor(key), self.split_parts)
                    self.lut_shards_loaded += 1
                    continue

                if key.endswith(".ngram_embedding.weight_scale"):
                    self.lut_table.weight_scale = nn.Parameter(fh.get_tensor(key).to(device="cpu"), requires_grad=False)
                    continue

                exp_m = _EXPERT_KEY_RE.match(key)
                if exp_m is not None:
                    l_idx, e_idx, proj_name, suffix = int(exp_m.group(1)), int(exp_m.group(2)), exp_m.group(3), exp_m.group(4)
                    bucket = self.pending_experts.setdefault((l_idx, e_idx), {})
                    bucket[f"{proj_name}.{suffix}"] = fh.get_tensor(key)
                    if len(bucket) == 6:
                        self._ingest_expert_group(l_idx, e_idx, bucket)
                        del self.pending_experts[(l_idx, e_idx)]
                    continue

                target_dev = _resolve_target_device_for_key(key, self.exec_device)
                _set_nested_tensor(self.model, key, fh.get_tensor(key), target_dev)

    def assert_complete(self) -> None:
        """
        Verify zero incomplete cross-shard experts remain after all needed shards have been streamed.
        """
        assert not self.pending_experts, f"Incomplete cross-shard experts remain: {list(self.pending_experts)[:6]}"


def _make_expert_bank(text_cfg, expert_quant: str, nf4_group_size: int, device: torch.device) -> nn.Module:
    """
    Instantiate a single layer's `PackedNF4Experts` or `NativeFP8Experts` bank on `device`.
    """
    common = dict(
        num_experts=int(text_cfg.num_experts),
        hidden_dim=int(text_cfg.hidden_size),
        intermediate_dim=int(text_cfg.moe_intermediate_size),
        device=device,
    )
    if expert_quant == "nf4":
        return PackedNF4Experts(group_size=nf4_group_size, **common)
    return NativeFP8Experts(block_size=FP8_BLOCK_SIZE, **common)


def _replace_qwen38_experts_and_lut(
    model: nn.Module,
    text_cfg,
    gpu_layers: int,
    expert_quant: str,
    exec_device: torch.device,
    max_loaded_layer: int | None,
    lut_cache_dir: Path | None,
    mmap_lut: bool,
    nf4_group_size: int,
    *,
    model_id: str = "",
    revision: str = "",
) -> tuple[FP8EmbeddingTable, bool, int]:
    """
    Replace meta-initialized expert banks and Layer-2 LUT with `PackedNF4Experts`/`NativeFP8Experts` and `FP8EmbeddingTable`.
    """
    lm = model.model.language_model
    num_layers = int(text_cfg.num_hidden_layers)
    last_layer = (num_layers - 1) if max_loaded_layer is None else int(max_loaded_layer)
    ple_idx = int(text_cfg.ple_layer_ids[0]) - 1 if getattr(text_cfg, "ple_layer_ids", None) else 1

    if hasattr(model.model, "visual"):
        model.model.visual = None
    for idx in range(last_layer + 1, num_layers):
        lm.layers[idx] = _NoOpDecoderLayer()
    for idx in range(last_layer + 1):
        layer_dev = exec_device if idx < gpu_layers else torch.device("cpu")
        # Keep prefix layers up through PLE in native FP8 so Stage-A training and Stage-B eval see identical Layer-2 inputs.
        layer_quant = "none" if idx <= ple_idx else expert_quant
        lm.layers[idx].mlp.experts = _make_expert_bank(text_cfg, layer_quant, nf4_group_size, layer_dev)

    lm.rotary_emb = type(lm.rotary_emb)(config=text_cfg).to(exec_device)
    ple_emb = lm.layers[ple_idx].ple.ple_embedding
    num_emb, emb_dim = int(ple_emb.ngram_embedding.num_embeddings), int(ple_emb.ngram_embedding.embedding_dim)
    cached_lut = (
        FP8EmbeddingTable.load_flat_cache(
            lut_cache_dir, mmap=mmap_lut, expected_model_id=model_id, expected_revision=revision,
        )
        if lut_cache_dir is not None
        else None
    )
    loaded = cached_lut is not None and cached_lut.num_embeddings == num_emb and cached_lut.embedding_dim == emb_dim
    lut_table = cached_lut if loaded else FP8EmbeddingTable(num_emb, emb_dim)
    ple_emb.ngram_embedding = lut_table
    return lut_table, loaded, ple_idx


def _install_cpu_lut_hook(model: nn.Module, ple_idx: int) -> None:
    """
    Wrap `ple_embedding.forward` once so CPU-pinned LUT and hash buffers interoperate with GPU activations.
    """
    pe = model.model.language_model.layers[ple_idx].ple.ple_embedding
    if not getattr(pe.forward, "_is_cpu_lut_wrapped", False):
        pe.forward = _StreamedCPULUTHook(pe.forward)


def _assert_no_active_meta_and_all_bf16(model: nn.Module, max_loaded_layer: int | None) -> None:
    """
    Assert zero active meta tensors remain and every active non-expert floating-point parameter is BF16.
    """
    lm = model.model.language_model
    meta_names: list[str] = []
    non_bf16: list[str] = []

    for name, param in lm.named_parameters():
        if max_loaded_layer is not None and name.startswith("hyper_connection_mixer."):
            continue
        if param.device.type == "meta":
            meta_names.append(f"model.language_model.{name}")
            continue
        if ".ple.ple_embedding.ngram_embedding." in name or ".mlp.experts." in name:
            continue
        if param.is_floating_point() and param.dtype != torch.bfloat16:
            non_bf16.append(f"model.language_model.{name}:{param.dtype}")

    for name, buf in lm.named_buffers():
        if max_loaded_layer is not None and name.startswith("hyper_connection_mixer."):
            continue
        if buf.device.type == "meta":
            meta_names.append(f"model.language_model.{name}")

    if max_loaded_layer is None and hasattr(model, "lm_head"):
        for name, param in model.lm_head.named_parameters():
            if param.device.type == "meta":
                meta_names.append(f"lm_head.{name}")
            elif param.is_floating_point() and param.dtype != torch.bfloat16:
                non_bf16.append(f"lm_head.{name}:{param.dtype}")

    assert not meta_names, f"Unmaterialized meta tensors remain after streaming load: {meta_names[:8]}"
    assert not non_bf16, f"Non-BF16 active non-expert floating-point parameters detected: {non_bf16[:8]}"


def _save_packed_nf4_backbone_cache(
    model: nn.Module,
    cache_dir: Path,
    *,
    model_id: str,
    revision: str,
    nf4_group_size: int,
    num_layers: int,
) -> bool:
    """
    Persist packed NF4 expert buffers and BF16 non-expert weights locally when free disk is `>= 82 GiB`.
    """
    cache_dir.parent.mkdir(parents=True, exist_ok=True)
    if shutil.disk_usage(cache_dir.parent).free < PACKED_BACKBONE_MIN_FREE_BYTES:
        return False

    cache_dir.mkdir(parents=True, exist_ok=True)
    tensors: dict[str, torch.Tensor] = {}
    for name, tensor in [*model.named_parameters(), *model.named_buffers()]:
        if ".ple.ple_embedding.ngram_embedding." in name or name.endswith(".byte_pair_lut") or ".rotary_emb." in name:
            continue
        tensors[name] = tensor.detach().cpu().contiguous()

    tmp_st = cache_dir / "backbone.tmp.safetensors"
    save_file(tensors, str(tmp_st))
    tmp_st.replace(cache_dir / "backbone.safetensors")
    save_json_atomic(
        cache_dir / "meta.json",
        {
            "model_id": str(model_id),
            "revision": str(revision),
            "nf4_group_size": int(nf4_group_size),
            "num_layers": int(num_layers),
            "n_tensors": len(tensors),
        },
    )
    return True


def _try_load_packed_nf4_backbone_cache(
    model: nn.Module,
    cache_dir: Path,
    exec_device: torch.device,
    *,
    model_id: str,
    revision: str,
    nf4_group_size: int,
    num_layers: int,
) -> bool:
    """
    Reload a locally persisted NF4 + BF16 backbone when all 4 provenance keys match exactly.
    """
    st_path = cache_dir / "backbone.safetensors"
    meta_path = cache_dir / "meta.json"
    if not (st_path.is_file() and meta_path.is_file()):
        return False

    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    if (
        meta.get("model_id") != str(model_id)
        or meta.get("revision") != str(revision)
        or int(meta.get("nf4_group_size", -1)) != int(nf4_group_size)
        or int(meta.get("num_layers", -1)) != int(num_layers)
    ):
        return False

    with safe_open(str(st_path), framework="pt", device="cpu") as fh:
        for key in fh.keys():
            target_dev = _resolve_target_device_for_key(key, exec_device)
            _set_nested_tensor(model, key, fh.get_tensor(key), target_dev)
    return True


def _unlink_downloaded_shard(shard_path: Path) -> None:
    """
    Remove a freshly downloaded HuggingFace cache shard symlink and its underlying blob to bound disk usage.
    """
    resolved = shard_path.resolve()
    if shard_path.is_symlink():
        shard_path.unlink(missing_ok=True)
    if resolved.is_file():
        resolved.unlink(missing_ok=True)


def _prepare_qwen38_meta_skeleton(
    model_id: str,
    gpu_layers: int,
    cpu_layers: int,
    expert_quant: str,
    max_loaded_layer: int | None,
) -> tuple[nn.Module, object, object, dict[str, str]]:
    """
    Load Qwen3.8 config, tokenizer, safetensors index, and BF16 meta-initialized model skeleton.
    """
    from huggingface_hub import hf_hub_download  # noqa: PLC0415
    from transformers import AutoConfig, AutoModelForImageTextToText, AutoTokenizer  # noqa: PLC0415

    local_dir = Path(model_id) if Path(model_id).is_dir() else None
    cfg = AutoConfig.from_pretrained(model_id, trust_remote_code=True)
    text_cfg = getattr(cfg, "text_config", cfg)
    num_layers = int(text_cfg.num_hidden_layers)
    if max_loaded_layer is None:
        assert gpu_layers + cpu_layers == num_layers, f"gpu_layers({gpu_layers}) + cpu_layers({cpu_layers}) != {num_layers}"
        if expert_quant == "nf4":
            assert gpu_layers == num_layers and cpu_layers == 0, (
                f"NF4 inference requires gpu_layers=={num_layers} and cpu_layers==0; got ({gpu_layers}, {cpu_layers})"
            )

    tokenizer = AutoTokenizer.from_pretrained(model_id, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "right"

    index_file = (
        local_dir / "model.safetensors.index.json"
        if local_dir is not None
        else Path(hf_hub_download(model_id, "model.safetensors.index.json"))
    )
    weight_map: dict[str, str] = json.loads(index_file.read_text(encoding="utf-8"))["weight_map"]

    if hasattr(cfg, "quantization_config"):
        delattr(cfg, "quantization_config")
    with torch.device("meta"):
        model = AutoModelForImageTextToText.from_config(cfg, dtype=torch.bfloat16, trust_remote_code=True)
    return model, tokenizer, text_cfg, weight_map


def _stream_qwen38_shards(
    ingestor: Qwen38ShardIngestor,
    model_id: str,
    local_dir: Path | None,
    stream_cleanup_shards: bool,
) -> None:
    """
    Download and ingest each needed `Qwen3.8-Flash-Next` safetensors shard sequentially with optional cleanup.
    """
    from huggingface_hub import hf_hub_download  # noqa: PLC0415

    shards = ingestor.needed_shards()
    t0 = time.time()
    for idx, shard_name in enumerate(shards, start=1):
        shard_path = local_dir / shard_name if local_dir is not None else Path(hf_hub_download(model_id, shard_name))
        ingestor.ingest_shard(shard_path)
        if local_dir is None and stream_cleanup_shards:
            _unlink_downloaded_shard(shard_path)
        if idx % 10 == 0 or idx == len(shards):
            print(
                f"[qwen38-stream] {idx}/{len(shards)} shards | experts={ingestor.experts_loaded} "
                f"| lut_shards={ingestor.lut_shards_loaded} | pending={len(ingestor.pending_experts)} | {time.time() - t0:.1f}s",
                flush=True,
            )
    ingestor.assert_complete()


def _stream_and_cache_qwen38(
    model: nn.Module,
    text_cfg,
    weight_map: dict[str, str],
    lut_table: FP8EmbeddingTable,
    *,
    model_id: str,
    revision: str,
    local_dir: Path | None,
    cache_path: Path | None,
    backbone_dir: Path | None,
    ple_idx: int,
    gpu_layers: int,
    expert_quant: str,
    exec_device: torch.device,
    max_loaded_layer: int | None,
    lut_cached: bool,
    stream_cleanup_shards: bool,
    nf4_group_size: int,
) -> None:
    """
    Audit weight-map coverage, stream required safetensors shards, and persist LUT + NF4 backbone caches.
    """
    _rebuild_ple_hash_buffers_if_missing(model, weight_map, ple_idx)
    audit_weight_map_coverage(model, weight_map, max_loaded_layer=max_loaded_layer)
    split_parts = int(getattr(text_cfg, "split_ngram_parts", 128))
    ingestor = Qwen38ShardIngestor(
        model=model, weight_map=weight_map, lut_table=lut_table, split_parts=split_parts,
        gpu_layers=gpu_layers, expert_quant=expert_quant, exec_device=exec_device,
        max_loaded_layer=max_loaded_layer, skip_lut_shards=lut_cached, block_size=FP8_BLOCK_SIZE,
    )
    _stream_qwen38_shards(ingestor, model_id, local_dir, stream_cleanup_shards)
    if cache_path is not None and not lut_cached and ingestor.lut_shards_loaded == split_parts:
        lut_table.save_flat_cache(cache_path, model_id=model_id, revision=revision)
    if backbone_dir is not None and expert_quant == "nf4" and max_loaded_layer is None:
        _save_packed_nf4_backbone_cache(
            model, backbone_dir, model_id=model_id, revision=revision,
            nf4_group_size=nf4_group_size, num_layers=int(text_cfg.num_hidden_layers),
        )


def load_qwen38_streamed(
    model_id: str = "Qwen/Qwen3.8-Flash-Next-FP8",
    gpu_layers: int = 48,
    cpu_layers: int = 0,
    expert_quant: str = "nf4",
    max_loaded_layer: int | None = None,
    lut_cache_dir: str | Path = ".cache/qwen38_lut",
    stream_cleanup_shards: bool = True,
    mmap_lut: bool = False,
    nf4_group_size: int = NF4_DEFAULT_GROUP_SIZE,
) -> tuple[nn.Module, object]:
    """
    Stream-load official `Qwen/Qwen3.8-Flash-Next-FP8` one shard at a time into GPU HBM + CPU LUT.
    """
    assert expert_quant in ("nf4", "none"), f"unsupported expert_quant: {expert_quant}"
    exec_device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    local_dir = Path(model_id) if Path(model_id).is_dir() else None
    raw_cache = str(lut_cache_dir).strip() if lut_cache_dir is not None else ""
    cache_path = None if raw_cache.lower() in ("", "none", "off") else Path(raw_cache)
    revision = _resolve_hf_revision(model_id, local_dir)

    model, tokenizer, text_cfg, weight_map = _prepare_qwen38_meta_skeleton(
        model_id, gpu_layers, cpu_layers, expert_quant, max_loaded_layer,
    )
    lut_table, lut_cached, ple_idx = _replace_qwen38_experts_and_lut(
        model, text_cfg, gpu_layers, expert_quant, exec_device, max_loaded_layer,
        cache_path, mmap_lut, nf4_group_size, model_id=model_id, revision=revision,
    )
    backbone_dir = (cache_path / "packed_nf4_backbone") if cache_path is not None else None
    backbone_loaded = (
        lut_cached
        and expert_quant == "nf4"
        and max_loaded_layer is None
        and backbone_dir is not None
        and _try_load_packed_nf4_backbone_cache(
            model, backbone_dir, exec_device, model_id=model_id, revision=revision,
            nf4_group_size=nf4_group_size, num_layers=int(text_cfg.num_hidden_layers),
        )
    )
    if not backbone_loaded:
        _stream_and_cache_qwen38(
            model, text_cfg, weight_map, lut_table, model_id=model_id, revision=revision,
            local_dir=local_dir, cache_path=cache_path, backbone_dir=backbone_dir, ple_idx=ple_idx,
            gpu_layers=gpu_layers, expert_quant=expert_quant, exec_device=exec_device,
            max_loaded_layer=max_loaded_layer, lut_cached=lut_cached,
            stream_cleanup_shards=stream_cleanup_shards, nf4_group_size=nf4_group_size,
        )

    _install_cpu_lut_hook(model, ple_idx)
    _assert_no_active_meta_and_all_bf16(model, max_loaded_layer=max_loaded_layer)
    model.eval()
    return model, tokenizer


def _collect_parity_logprobs(
    model,
    tokenizer,
    texts: list[str],
    batch_size: int,
    max_length: int,
    max_kl_docs: int = 32,
    spool_dir: Path | None = None,
) -> list[torch.Tensor | Path]:
    """
    Collect next-token float32 log-probabilities (in RAM or spooled per-doc to disk) for `max_kl_docs`.
    """
    from evaluation.acl_qwen4_scorers import _forward_hidden_or_logits, _lm_head_device  # noqa: PLC0415
    from evaluation.engram_adapters import input_device  # noqa: PLC0415

    dev = input_device(model)
    subset = texts[:max_kl_docs]
    if spool_dir is not None:
        spool_dir.mkdir(parents=True, exist_ok=True)
    out: list[torch.Tensor | Path] = []

    for start in range(0, len(subset), batch_size):
        chunk = subset[start : start + batch_size]
        enc = tokenizer(chunk, return_tensors="pt", padding=True, truncation=True, max_length=max_length, add_special_tokens=False)
        ids, attn = enc["input_ids"].to(dev), enc["attention_mask"].to(dev)
        with torch.no_grad():
            last_h, logits = _forward_hidden_or_logits(model, ids, attn)
            for bi in range(len(chunk)):
                vm = attn[bi, 1:].bool()
                if not vm.any():
                    continue
                if logits is not None:
                    row_lg = logits[bi, :-1][vm.to(logits.device)].float()
                else:
                    hd = _lm_head_device(model)
                    h_sel = last_h[bi, :-1][vm.to(last_h.device)]
                    row_lg = model.lm_head(h_sel.to(hd) if hd is not None else h_sel).float()
                lp = F.log_softmax(row_lg, dim=-1).cpu()
                if spool_dir is not None:
                    lp_path = spool_dir / f"doc_{len(out):04d}.pt"
                    torch.save(lp, lp_path)
                    out.append(lp_path)
                else:
                    out.append(lp)
    return out


def _compute_top1_and_kl(
    fp8_lps: list[torch.Tensor | Path],
    nf4_lps: list[torch.Tensor | Path],
) -> tuple[float, float]:
    """
    Compute token-level top-1 argmax agreement and mean `KL(P_fp8 || P_nf4)` in nats.
    """
    assert len(fp8_lps) == len(nf4_lps) and fp8_lps, "mismatched log-prob lists in Q38-0 parity"
    match, total, kl_sum = 0, 0, 0.0
    for ref_item, cmp_item in zip(fp8_lps, nf4_lps):
        lp_ref = torch.load(ref_item, map_location="cpu", weights_only=True) if isinstance(ref_item, Path) else ref_item
        lp_cmp = torch.load(cmp_item, map_location="cpu", weights_only=True) if isinstance(cmp_item, Path) else cmp_item
        assert lp_ref.shape == lp_cmp.shape
        match += int((lp_ref.argmax(dim=-1) == lp_cmp.argmax(dim=-1)).sum().item())
        total += int(lp_ref.shape[0])
        kl_sum += float((lp_ref.exp() * (lp_ref - lp_cmp)).sum(dim=-1).sum().item())
    return float(match / max(total, 1)), float(kl_sum / max(total, 1))


def _run_parity_arm(
    model_id: str,
    texts: list[str],
    lut_cache_dir: Path,
    expert_quant: str,
    gpu_layers: int,
    cpu_layers: int,
    batch_size: int,
    max_length: int,
    cleanup_shards: bool,
    spool_dir: Path | None = None,
) -> tuple[dict[str, float], list[torch.Tensor | Path]]:
    """
    Evaluate one Q38-0 parity arm (`native_fp8` or `packed_nf4`) for `on`/`off` BPB and leading log-probs.
    """
    from evaluation.acl_qwen4_scorers import score_qwen4_bpb_stream  # noqa: PLC0415
    from evaluation.qwen4_router_ops import ModeSpec, Qwen4ExtendedEngramController  # noqa: PLC0415

    model, tokenizer = load_qwen38_streamed(
        model_id=model_id, gpu_layers=gpu_layers, cpu_layers=cpu_layers, expert_quant=expert_quant,
        lut_cache_dir=lut_cache_dir, stream_cleanup_shards=cleanup_shards,
    )
    ctrl = Qwen4ExtendedEngramController(model)
    ctrl.spec = ModeSpec("on", "all", "zero", 8, 0.0, 1.0, "pre")
    bpb_on = float(score_qwen4_bpb_stream(model, tokenizer, ctrl, texts, batch_size=batch_size, max_length=max_length)["bpb"])
    lps = _collect_parity_logprobs(model, tokenizer, texts, batch_size=batch_size, max_length=max_length, spool_dir=spool_dir)
    ctrl.spec = ModeSpec("off", "off", "zero", 8, 0.0, 0.0, "pre")
    bpb_off = float(score_qwen4_bpb_stream(model, tokenizer, ctrl, texts, batch_size=batch_size, max_length=max_length)["bpb"])
    del model, ctrl
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return {"bpb_on": bpb_on, "bpb_off": bpb_off, "delta_on_minus_off": bpb_on - bpb_off}, lps


def run_qwen38_nf4_parity_check(
    model_id: str,
    texts: list[str],
    out_path: Path,
    lut_cache_dir: Path = Path(".cache/qwen38_lut"),
    gpu_layers_fp8: int = 32,
    cpu_layers_fp8: int = 16,
    batch_size: int = 2,
    max_length: int = 512,
    cleanup_shards: bool = True,
) -> dict:
    """
    Execute the G4-only Q38-0 native-FP8 vs. `PackedNF4Experts` BPB, top-1, and KL parity gate.
    """
    assert len(texts) >= 2, "Q38-0 parity check requires at least 2 evaluation documents"
    if torch.cuda.is_available():
        vram = int(torch.cuda.get_device_properties(0).total_memory)
        assert vram >= G4_MIN_VRAM_BYTES, f"Q38-0 32-GPU-layer FP8 arm requires a >=90 GiB GPU (G4); detected {vram / 1e9:.1f} GB"

    spool_root = out_path.parent / f".{out_path.stem}_lp_spool"
    try:
        fp8_res, fp8_lps = _run_parity_arm(
            model_id, texts, lut_cache_dir, "none", gpu_layers_fp8, cpu_layers_fp8, batch_size, max_length, cleanup_shards,
            spool_dir=spool_root / "fp8",
        )
        nf4_res, nf4_lps = _run_parity_arm(
            model_id, texts, lut_cache_dir, "nf4", gpu_layers_fp8 + cpu_layers_fp8, 0, batch_size, max_length, cleanup_shards,
            spool_dir=None,
        )
        delta_gap = abs(fp8_res["delta_on_minus_off"] - nf4_res["delta_on_minus_off"])
        rel_on_gap = abs(nf4_res["bpb_on"] - fp8_res["bpb_on"]) / max(fp8_res["bpb_on"], 1e-6)
        top1_agree, mean_kl = _compute_top1_and_kl(fp8_lps, nf4_lps)
    finally:
        shutil.rmtree(spool_root, ignore_errors=True)
    passed = bool(
        delta_gap < Q38_PARITY_MAX_DELTA_BPB and rel_on_gap < Q38_PARITY_MAX_REL_BPB
        and top1_agree >= Q38_PARITY_MIN_TOP1 and mean_kl <= Q38_PARITY_MAX_KL
    )
    payload = {
        "model_id": model_id,
        "runtime_env": collect_runtime_env_metadata(),
        "n_docs": len(texts),
        "max_length": int(max_length),
        "native_fp8": fp8_res,
        "packed_nf4": nf4_res,
        "delta_bpb_abs_diff": float(delta_gap),
        "rel_bpb_on_diff": float(rel_on_gap),
        "top1_agreement": float(top1_agree),
        "mean_kl_nats": float(mean_kl),
        "thresholds": {
            "max_delta_bpb": Q38_PARITY_MAX_DELTA_BPB,
            "max_rel_bpb_on": Q38_PARITY_MAX_REL_BPB,
            "min_top1_agreement": Q38_PARITY_MIN_TOP1,
            "max_kl_nats": Q38_PARITY_MAX_KL,
        },
        "passed": passed,
    }
    save_json_atomic(out_path, payload)
    from evaluation.wandb_logger import WandbTracker  # noqa: PLC0415

    with WandbTracker(stage="q38_nf4_parity", model_id=model_id, config={"n_docs": len(texts), "max_length": int(max_length)}) as wb:
        wb.log_summary({
            "passed": passed,
            "fp8_bpb_on": fp8_res["bpb_on"],
            "nf4_bpb_on": nf4_res["bpb_on"],
            "delta_bpb_abs_diff": float(delta_gap),
            "rel_bpb_on_diff": float(rel_on_gap),
            "top1_agreement": float(top1_agree),
            "mean_kl_nats": float(mean_kl),
        })
    assert passed, f"Q38-0 NF4 parity gate failed: {json.dumps(payload, indent=2)}"
    return payload


def parse_args() -> argparse.Namespace:
    """
    Parse CLI arguments for the G4-only Q38-0 native-FP8 vs. PackedNF4 parity gate.
    """
    parser = argparse.ArgumentParser(description="Run Q38-0 native-FP8 vs PackedNF4 parity check on Qwen3.8.")
    parser.add_argument("--model-id", default="Qwen/Qwen3.8-Flash-Next-FP8")
    parser.add_argument("--data-dir", type=Path, default=Path(".cache/data"))
    parser.add_argument("--lut-cache-dir", type=Path, default=Path(".cache/qwen38_lut"))
    parser.add_argument("--out-path", type=Path, default=Path("results/qwen38_nf4_parity.json"))
    parser.add_argument("--n-docs", type=int, default=128)
    parser.add_argument("--max-length", type=int, default=512)
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--gpu-layers-fp8", type=int, default=32)
    parser.add_argument("--cpu-layers-fp8", type=int, default=16)
    parser.add_argument("--cleanup-shards", choices=("yes", "no"), default="yes")
    return parser.parse_args()


def main() -> None:
    """
    Load disjoint FineWeb-Edu calibration documents (`FINEWEB_CAL_START..`) and execute the Q38-0 NF4 parity gate.
    """
    from data.eval_splits import FINEWEB_CAL_END, FINEWEB_CAL_START, FINEWEB_CHAR_CAP, read_jsonl_rows  # noqa: PLC0415

    args = parse_args()
    cal_rows = read_jsonl_rows(args.data_dir / "fineweb_edu_stream.jsonl", FINEWEB_CAL_END)[FINEWEB_CAL_START:FINEWEB_CAL_END]
    texts = [row["text"][:FINEWEB_CHAR_CAP] for row in cal_rows[: args.n_docs]]
    report = run_qwen38_nf4_parity_check(
        model_id=args.model_id,
        texts=texts,
        out_path=args.out_path,
        lut_cache_dir=args.lut_cache_dir,
        gpu_layers_fp8=args.gpu_layers_fp8,
        cpu_layers_fp8=args.cpu_layers_fp8,
        batch_size=args.batch_size,
        max_length=args.max_length,
        cleanup_shards=(args.cleanup_shards == "yes"),
    )
    print(f"[Q38-0] Parity PASSED: {json.dumps(report, indent=2)}", flush=True)


if __name__ == "__main__":
    main()
