"""
Thin bridge coupling official upstream H-Net / ConceptMoE dynamic chunking with official
DeepSeek Engram conditional memory lookup tables.

Imports upstream modules directly from third_party/ (Engram, ConceptMoE, hnet) without
rewriting their hash mappings, gating math, or dechunking logic. Adds only:
- Sparse lookup gating so MultiHeadEmbedding fetches rows strictly at active boundary steps.
- Rate-matched non-learned boundary controls (all, fixed_stride, spacebyte, circular_shift).

Usage:
    from memory.hnet_engram_bridge import HNetGatedEngram, make_control_boundary_mask
"""

from __future__ import annotations

import importlib.util
import math
from pathlib import Path
from types import ModuleType

import numpy as np
import torch
import torch.nn as nn


# UTF-8 whitespace and punctuation delimiters used by the SpaceByte byte-boundary control.
SPACEBYTE_DELIMITERS = frozenset(b" \t\n\r.,;:!?()[]{}\"'/-")

# Default repository root containing third_party/ upstream baseline clones.
DEFAULT_REPO_ROOT = Path(__file__).resolve().parents[2]


def load_upstream_module(module_name: str, file_path: Path) -> ModuleType:
    """
    Load a single-file upstream reference module from third_party/ by its exact path.

    Args:
        module_name: Unique name registered in sys.modules-style spec.
        file_path: Path to the cloned upstream Python file.

    Returns:
        Imported upstream Python module.
    """
    assert file_path.is_file(), f"missing upstream file {file_path}; run bash scripts/setup/fetch_baselines.sh"
    spec = importlib.util.spec_from_file_location(module_name, file_path)
    assert spec is not None and spec.loader is not None, f"cannot build import spec for {file_path}"
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def make_control_boundary_mask(
    input_ids: torch.Tensor,
    mode: str,
    stride: int = 4,
    reference_mask: torch.Tensor | None = None,
    generator: torch.Generator | None = None,
) -> torch.Tensor:
    """
    Build deterministic or rate-matched non-learned boolean boundary masks for causal ablations.

    Args:
        input_ids: Token or UTF-8 byte IDs of shape (batch, seq_len).
        mode: One of "all", "fixed_stride", "spacebyte", or "circular_shift".
        stride: Compression stride R for "fixed_stride".
        reference_mask: Learned boolean mask required when mode is "circular_shift".
        generator: Optional torch.Generator for reproducible circular shifts.

    Returns:
        Boolean mask of shape (batch, seq_len) indicating positions that query the n-gram table.
    """
    batch_size, seq_len = input_ids.shape
    device = input_ids.device

    if mode == "all":
        return torch.ones((batch_size, seq_len), device=device, dtype=torch.bool)

    if mode == "fixed_stride":
        assert stride >= 1, "stride must be at least 1"
        mask_1d = (torch.arange(seq_len, device=device) % stride) == 0
        return mask_1d.unsqueeze(0).expand(batch_size, -1).clone()

    if mode == "spacebyte":
        delimiters = torch.tensor(sorted(SPACEBYTE_DELIMITERS), device=device, dtype=input_ids.dtype)
        is_delim = torch.isin(input_ids, delimiters)
        mask = torch.zeros((batch_size, seq_len), device=device, dtype=torch.bool)
        mask[:, 0] = True
        mask[:, 1:] = is_delim[:, :-1]
        return mask

    if mode == "circular_shift":
        assert reference_mask is not None, "circular_shift requires reference_mask"
        assert seq_len > 1, "circular_shift requires seq_len > 1"
        shifted = torch.empty_like(reference_mask, dtype=torch.bool)
        offsets = torch.randint(1, seq_len, (batch_size,), generator=generator).tolist()
        for row_idx, offset in enumerate(offsets):
            shifted[row_idx] = torch.roll(reference_mask[row_idx].bool(), shifts=offset, dims=0)
        return shifted

    raise ValueError(f"unsupported boundary control mode: {mode}")


class HNetGatedEngram(nn.Module):
    """
    Wraps official upstream Engram (MultiHeadEmbedding, ShortConv, signed-sqrt context gate)
    with official upstream ConceptMoE / H-Net dynamic chunking (ChunkModule, DechunkModule)
    so lookups execute only at active chunk boundaries.
    """

    def __init__(
        self,
        hidden_size: int,
        list_of_head_vocab_sizes: list[int],
        head_embed_dim: int,
        routing_mode: str = "hnet_boundary",
        compress_ratio: int = 4,
        hc_mult: int = 1,
        kernel_size: int = 4,
        dilation: int = 3,
        repo_root: Path = DEFAULT_REPO_ROOT,
    ) -> None:
        """
        Instantiate upstream Engram embedding/conv blocks and upstream ConceptMoE chunking blocks.

        Args:
            hidden_size: Backbone residual dimension D.
            list_of_head_vocab_sizes: Prime table sizes per hash head (matches Engram MultiHeadEmbedding).
            head_embed_dim: Per-head embedding width (controls table RAM and lookup payload).
            routing_mode: "hnet_boundary" or control mode ("all", "fixed_stride", "spacebyte", "circular_shift").
            compress_ratio: Target compression factor R.
            hc_mult: Hyper-connection stream multiplicity (1 for standard Transformers, 4 for mHC).
            kernel_size: Upstream Engram ShortConv kernel width.
            dilation: Upstream Engram ShortConv dilation (matches max_ngram_size).
            repo_root: Repository root holding third_party/Engram and third_party/ConceptMoE.
        """
        super().__init__()
        self.hidden_size = hidden_size
        self.hc_mult = hc_mult
        self.routing_mode = routing_mode
        self.compress_ratio = compress_ratio
        self.num_heads = len(list_of_head_vocab_sizes)
        self.head_embed_dim = head_embed_dim
        self.engram_hidden_size = self.num_heads * head_embed_dim

        # import verbatim upstream building blocks from pinned third_party/ clones
        engram_mod = load_upstream_module("upstream_engram", repo_root / "third_party/Engram/engram_demo_v1.py")
        cmoe_mod = load_upstream_module("upstream_conceptmoe", repo_root / "third_party/ConceptMoE/ConceptMoE_demo.py")

        self.multi_head_embedding = engram_mod.MultiHeadEmbedding(
            list_of_N=list_of_head_vocab_sizes,
            D=head_embed_dim,
        )
        self.short_conv = engram_mod.ShortConv(
            hidden_size=hidden_size,
            kernel_size=kernel_size,
            dilation=dilation,
            hc_mult=hc_mult,
        )
        self.value_proj = nn.Linear(self.engram_hidden_size, hidden_size)
        self.key_projs = nn.ModuleList([nn.Linear(self.engram_hidden_size, hidden_size) for _ in range(hc_mult)])
        self.norm1 = nn.ModuleList([nn.RMSNorm(hidden_size) for _ in range(hc_mult)])
        self.norm2 = nn.ModuleList([nn.RMSNorm(hidden_size) for _ in range(hc_mult)])

        # upstream ConceptMoE ChunkModule + DechunkModule (exact H-Net cosine routing & EMA dechunking)
        if routing_mode == "hnet_boundary":
            self.chunk_module = cmoe_mod.ChunkModule(hidden_size=hidden_size, compress_ratio=compress_ratio)
            headdim = 32 if self.engram_hidden_size % 32 == 0 else self.engram_hidden_size
            self.dechunk_module = cmoe_mod.DechunkModule(headdim=headdim, hidden_size=self.engram_hidden_size)
            self.ste_func = cmoe_mod.ste_func
        else:
            self.chunk_module = None
            self.dechunk_module = None
            self.ste_func = None

    def forward(
        self,
        hidden_states: torch.Tensor,
        hash_input_ids: torch.Tensor,
        raw_input_ids: torch.Tensor | None = None,
        reference_mask: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        """
        Execute sparse boundary-gated lookup followed by verbatim DeepSeek Engram context gating.

        Args:
            hidden_states: Residual states of shape (batch, seq_len, hc_mult, hidden_size).
            hash_input_ids: Precomputed upstream hash indices of shape (batch, seq_len, num_heads).
            raw_input_ids: Original token or byte IDs of shape (batch, seq_len) for control masks.
            reference_mask: Optional learned boundary mask for "circular_shift" ablation.

        Returns:
            Dict with "output", "gates", "boundary_mask", "aux_loss", and "lookup_fraction".
        """
        batch_size, seq_len, hc_mult, _ = hidden_states.shape
        assert hc_mult == self.hc_mult, f"expected hc_mult={self.hc_mult}, got {hc_mult}"
        device = hidden_states.device
        aux_loss = torch.zeros((), device=device, dtype=hidden_states.dtype)

        # determine active lookup positions via upstream H-Net/ConceptMoE router or control mask
        if self.chunk_module is not None:
            _, boundary_mask, selected_probs, aux_loss = self.chunk_module(hidden_states[:, :, 0, :])
        else:
            control_ids = raw_input_ids if raw_input_ids is not None else hash_input_ids[:, :, 0]
            boundary_mask = make_control_boundary_mask(
                input_ids=control_ids,
                mode=self.routing_mode,
                stride=self.compress_ratio,
                reference_mask=reference_mask,
            )
            selected_probs = None

        # sparse gather: invoke upstream MultiHeadEmbedding only on active boundary rows
        if self.routing_mode == "all":
            embeddings = self.multi_head_embedding(hash_input_ids).flatten(start_dim=-2)
        elif self.dechunk_module is not None:
            # dechunk per batch item using upstream ConceptMoE DechunkModule
            reconstructed = []
            for row_idx in range(batch_size):
                row_mask = boundary_mask[row_idx : row_idx + 1]
                active_ids = hash_input_ids[row_idx][row_mask[0]]
                active_embs = self.multi_head_embedding(active_ids).flatten(start_dim=-2).unsqueeze(0)
                row_probs = selected_probs[row_idx : row_idx + 1]
                merged = self.dechunk_module(active_embs, row_probs, row_mask)
                reconstructed.append(merged * self.ste_func(row_probs))
            embeddings = torch.cat(reconstructed, dim=0)
        else:
            sparse_embs = torch.zeros(
                (batch_size, seq_len, self.engram_hidden_size),
                device=device,
                dtype=self.multi_head_embedding.embedding.weight.dtype,
            )
            if boundary_mask.any():
                sparse_embs[boundary_mask] = self.multi_head_embedding(hash_input_ids[boundary_mask]).flatten(start_dim=-2)
            embeddings = _forward_fill_sparse(sparse_embs, boundary_mask)

        embeddings = embeddings.to(hidden_states.dtype)

        # exact DeepSeek Engram signed-sqrt gating + ShortConv fusion
        gates = []
        for hc_idx in range(self.hc_mult):
            key = self.key_projs[hc_idx](embeddings)
            normed_key = self.norm1[hc_idx](key)
            normed_query = self.norm2[hc_idx](hidden_states[:, :, hc_idx, :])
            gate = (normed_key * normed_query).sum(dim=-1) / math.sqrt(self.hidden_size)
            gate = gate.abs().clamp_min(1e-6).sqrt() * gate.sign()
            gates.append(gate.sigmoid().unsqueeze(-1))
        gates_tensor = torch.stack(gates, dim=2)

        value = gates_tensor * self.value_proj(embeddings).unsqueeze(2)
        output = value + self.short_conv(value)

        return {
            "output": output,
            "gates": gates_tensor.squeeze(-1),
            "boundary_mask": boundary_mask,
            "aux_loss": aux_loss,
            "lookup_fraction": boundary_mask.float().mean(),
        }


def _forward_fill_sparse(values: torch.Tensor, active_mask: torch.Tensor) -> torch.Tensor:
    """
    Hold the most recent boundary lookup across intra-chunk control steps.
    """
    batch_size, seq_len, dim = values.shape
    outputs = []
    current = torch.zeros((batch_size, dim), device=values.device, dtype=values.dtype)
    for step in range(seq_len):
        step_active = active_mask[:, step].unsqueeze(-1)
        current = torch.where(step_active, values[:, step, :], current)
        outputs.append(current)
    return torch.stack(outputs, dim=1)


def compute_rolling_byte_hashes(
    byte_ids: np.ndarray,
    orders: tuple[int, ...] = (3, 4, 5, 6),
    head_vocab_sizes: list[int] | None = None,
) -> torch.Tensor:
    """
    Lightweight byte-level polynomial rolling hash helper for standalone microbenchmarks
    when BLT's full bytelatent package is not installed.
    """
    batch_size, seq_len = byte_ids.shape
    vocab_sizes = head_vocab_sizes or [500009 + 2 * i for i in range(len(orders))]
    assert len(vocab_sizes) == len(orders), "head_vocab_sizes must match orders length"
    hashes = []
    for idx, order in enumerate(orders):
        mod = vocab_sizes[idx]
        padded = np.pad(byte_ids.astype(np.int64), ((0, 0), (order - 1, 0)), constant_values=0)
        acc = np.zeros((batch_size, seq_len), dtype=np.int64)
        for offset in range(order):
            acc = (acc * 257 + padded[:, offset : offset + seq_len] + 1) % mod
        hashes.append(acc)
    return torch.from_numpy(np.stack(hashes, axis=-1))
