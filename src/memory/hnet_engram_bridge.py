"""
Thin bridge coupling verbatim upstream H-Net / ConceptMoE dynamic chunking with verbatim
upstream DeepSeek Engram conditional memory lookup tables.

Requires scripts/environment.sh (or pytest pythonpath) so third_party/Engram and
third_party/ConceptMoE are importable as normal Python modules. Adds only sparse boundary
lookup dispatch and rate-matched non-learned controls (all, fixed_stride, spacebyte,
circular_shift).

Usage:
    from memory.hnet_engram_bridge import HNetGatedEngram, make_control_boundary_mask
"""

from __future__ import annotations

import math

import ConceptMoE_demo
import engram_demo_v1
import numpy as np
import torch
import torch.nn as nn


# UTF-8 whitespace and punctuation delimiters used by the SpaceByte byte-boundary control.
SPACEBYTE_DELIMITERS = frozenset(b" \t\n\r.,;:!?()[]{}\"'/-")

# Polynomial base coprime to raw UTF-8 byte values (0..255).
POLY_HASH_BASE = 257

# Clamp floor matching upstream DeepSeek Engram signed-sqrt gating.
GATE_SQRT_EPS = 1e-6

# Default head width for upstream ConceptMoE DechunkModule scan kernels.
DECHUNK_DEFAULT_HEADDIM = 32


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


def forward_fill_sparse(values: torch.Tensor, active_mask: torch.Tensor) -> torch.Tensor:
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


def dechunk_ema_autograd(
    concept: torch.Tensor,
    selected_probs: torch.Tensor,
    boundary_mask: torch.Tensor,
) -> torch.Tensor:
    """
    Out-of-place equivalent of upstream ConceptMoE DechunkModule EMA when mamba_ssm is absent.
    """
    concept_prob = selected_probs[boundary_mask].unsqueeze(0)
    steps = [concept[:, 0]]
    for idx in range(1, concept.shape[1]):
        prob = concept_prob[:, idx]
        steps.append(steps[-1] * (1.0 - prob) + concept[:, idx] * prob)
    concept_merge = torch.stack(steps, dim=1).squeeze(0)
    plug_back_idx = boundary_mask.squeeze(0).cumsum(dim=0) - 1
    expanded = torch.gather(
        concept_merge,
        dim=0,
        index=plug_back_idx.unsqueeze(-1).expand(-1, concept.shape[-1]),
    )
    return expanded.unsqueeze(0)


def compute_rolling_byte_hashes(
    byte_ids: np.ndarray,
    orders: tuple[int, ...] = (3, 4, 5, 6),
    head_vocab_sizes: list[int] | None = None,
) -> torch.Tensor:
    """
    Compute multi-order polynomial rolling hashes over raw byte or token arrays.

    Args:
        byte_ids: Integer IDs of shape (batch, seq_len).
        orders: Suffix n-gram lengths to hash.
        head_vocab_sizes: Prime bucket counts, one per order.

    Returns:
        Hash indices tensor of shape (batch, seq_len, len(orders)).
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
            acc = (acc * POLY_HASH_BASE + padded[:, offset : offset + seq_len] + 1) % mod
        hashes.append(acc)
    return torch.from_numpy(np.stack(hashes, axis=-1))


class HNetGatedEngram(nn.Module):
    """
    Wraps verbatim upstream Engram (MultiHeadEmbedding, ShortConv, signed-sqrt context gate)
    with verbatim upstream ConceptMoE / H-Net dynamic chunking (ChunkModule, DechunkModule)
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
    ) -> None:
        """
        Instantiate verbatim upstream Engram and ConceptMoE building blocks.

        Args:
            hidden_size: Backbone residual dimension D.
            list_of_head_vocab_sizes: Prime table sizes per hash head.
            head_embed_dim: Per-head embedding width.
            routing_mode: "hnet_boundary" or control ("all", "fixed_stride", "spacebyte", "circular_shift").
            compress_ratio: Target compression factor R.
            hc_mult: Hyper-connection stream multiplicity.
            kernel_size: Upstream Engram ShortConv kernel width.
            dilation: Upstream Engram ShortConv dilation.
        """
        super().__init__()
        self.hidden_size = hidden_size
        self.hc_mult = hc_mult
        self.routing_mode = routing_mode
        self.compress_ratio = compress_ratio
        self.head_embed_dim = head_embed_dim
        self.engram_hidden_size = len(list_of_head_vocab_sizes) * head_embed_dim

        # verbatim upstream Engram table and ShortConv
        self.multi_head_embedding = engram_demo_v1.MultiHeadEmbedding(
            list_of_N=list_of_head_vocab_sizes,
            D=head_embed_dim,
        )
        self.short_conv = engram_demo_v1.ShortConv(
            hidden_size=hidden_size,
            kernel_size=kernel_size,
            dilation=dilation,
            hc_mult=hc_mult,
        )
        self.value_proj = nn.Linear(self.engram_hidden_size, hidden_size)
        self.key_projs = nn.ModuleList([nn.Linear(self.engram_hidden_size, hidden_size) for _ in range(hc_mult)])
        self.norm1 = nn.ModuleList([nn.RMSNorm(hidden_size) for _ in range(hc_mult)])
        self.norm2 = nn.ModuleList([nn.RMSNorm(hidden_size) for _ in range(hc_mult)])

        # verbatim upstream ConceptMoE ChunkModule + DechunkModule
        self.chunk_module = (
            ConceptMoE_demo.ChunkModule(hidden_size=hidden_size, compress_ratio=compress_ratio)
            if routing_mode == "hnet_boundary"
            else None
        )
        headdim = DECHUNK_DEFAULT_HEADDIM if self.engram_hidden_size % DECHUNK_DEFAULT_HEADDIM == 0 else self.engram_hidden_size
        self.dechunk_module = (
            ConceptMoE_demo.DechunkModule(headdim=headdim, hidden_size=self.engram_hidden_size)
            if routing_mode == "hnet_boundary"
            else None
        )

    def _gather_embeddings(
        self,
        hash_input_ids: torch.Tensor,
        boundary_mask: torch.Tensor,
        selected_probs: torch.Tensor | None,
    ) -> torch.Tensor:
        """
        Fetch upstream MultiHeadEmbedding rows strictly at active boundary steps and expand.
        """
        batch_size, seq_len = boundary_mask.shape
        if self.routing_mode == "all":
            return self.multi_head_embedding(hash_input_ids).flatten(start_dim=-2)

        if self.dechunk_module is not None:
            reconstructed = []
            for row_idx in range(batch_size):
                row_mask = boundary_mask[row_idx : row_idx + 1]
                active_ids = hash_input_ids[row_idx][row_mask[0]]
                active_embs = self.multi_head_embedding(active_ids).flatten(start_dim=-2).unsqueeze(0)
                row_probs = selected_probs[row_idx : row_idx + 1]
                if ConceptMoE_demo.mamba_chunk_scan_combined is not None:
                    merged = self.dechunk_module(active_embs, row_probs, row_mask)
                else:
                    merged = dechunk_ema_autograd(active_embs, row_probs, row_mask)
                reconstructed.append(merged * ConceptMoE_demo.ste_func(row_probs))
            return torch.cat(reconstructed, dim=0)

        sparse_embs = torch.zeros(
            (batch_size, seq_len, self.engram_hidden_size),
            device=hash_input_ids.device,
            dtype=self.multi_head_embedding.embedding.weight.dtype,
        )
        if boundary_mask.any():
            sparse_embs[boundary_mask] = self.multi_head_embedding(hash_input_ids[boundary_mask]).flatten(start_dim=-2)
        return forward_fill_sparse(sparse_embs, boundary_mask)

    def _apply_engram_gate(self, hidden_states: torch.Tensor, embeddings: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """
        Apply verbatim DeepSeek Engram signed-sqrt context gating and ShortConv fusion.
        """
        gates = []
        for hc_idx in range(self.hc_mult):
            normed_key = self.norm1[hc_idx](self.key_projs[hc_idx](embeddings))
            normed_query = self.norm2[hc_idx](hidden_states[:, :, hc_idx, :])
            gate = (normed_key * normed_query).sum(dim=-1) / math.sqrt(self.hidden_size)
            gate = gate.abs().clamp_min(GATE_SQRT_EPS).sqrt() * gate.sign()
            gates.append(gate.sigmoid().unsqueeze(-1))

        gates_tensor = torch.stack(gates, dim=2)
        value = gates_tensor * self.value_proj(embeddings).unsqueeze(2)
        output = value + self.short_conv(value)
        return output, gates_tensor.squeeze(-1)

    def forward(
        self,
        hidden_states: torch.Tensor,
        hash_input_ids: torch.Tensor,
        raw_input_ids: torch.Tensor | None = None,
        reference_mask: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        """
        Execute sparse boundary-gated lookup followed by verbatim Engram context gating.

        Args:
            hidden_states: Residual states of shape (batch, seq_len, hc_mult, hidden_size).
            hash_input_ids: Precomputed upstream hash indices of shape (batch, seq_len, num_heads).
            raw_input_ids: Original token or byte IDs of shape (batch, seq_len) for control masks.
            reference_mask: Optional learned boundary mask for "circular_shift" ablation.

        Returns:
            Dict with "output", "gates", "boundary_mask", "aux_loss", and "lookup_fraction".
        """
        assert hidden_states.shape[2] == self.hc_mult, f"expected hc_mult={self.hc_mult}, got {hidden_states.shape[2]}"
        aux_loss = torch.zeros((), device=hidden_states.device, dtype=hidden_states.dtype)

        # route active lookup positions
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

        # sparse gather and verbatim Engram gating
        embeddings = self._gather_embeddings(hash_input_ids, boundary_mask, selected_probs).to(hidden_states.dtype)
        output, gates = self._apply_engram_gate(hidden_states, embeddings)

        return {
            "output": output,
            "gates": gates,
            "boundary_mask": boundary_mask,
            "aux_loss": aux_loss,
            "lookup_fraction": boundary_mask.float().mean(),
        }
