"""
Official H-Net dynamic chunking routing, Pre-/Post-Gate dechunking, sparse CPU table lookup,
and low-bit quantization operators for Qwen4 / Qwen3.8 Layer-2 Engram modules.

Uses verbatim `RoutingModule`, `ChunkLayer`, and `DeChunkLayer` from `third_party/hnet` via
`memory.official_hnet`. Supports both Pre-Gate EMA/FFill (carrying retrieved memory vectors
before the model's native context gate) and Post-Gate EMA/FFill ablations.
"""

from __future__ import annotations

import math
import time
from dataclasses import dataclass
from pathlib import Path

import torch
import torch.nn as nn
from transformers.models.qwen4_moe import Qwen4MoeForConditionalGeneration
from transformers.models.qwen4_moe.modeling_qwen4_moe import apply_mask_to_padding_states

from evaluation.audit_qwen4_engram import (
    EPS,
    QWEN4_GATE_EPS,
    compute_hnet_cosine_boundary_score,
)
from memory.official_hnet import (
    ChunkLayer,
    RoutingModule,
    dechunk_with_official_hnet,
    make_official_dechunk_layer,
)


# Number of multi-head n-gram slices in Qwen4 Layer-2 PLE embeddings (`2 orders * 8 heads`).
QWEN4_NGRAM_HEADS = 16

# Per-head FP8 embedding width in Qwen4 Layer-2 PLE (`2048 / 16`).
QWEN4_HEAD_BYTES_FP8 = 128


def forward_fill_chunk(x: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    """
    Carry the most recent selected boundary tensor across subsequent skipped tokens (strictly causal).
    """
    bsz, seq_len = mask.shape
    pos = torch.arange(seq_len, device=x.device).unsqueeze(0).expand(bsz, -1)
    idx = torch.where(mask, pos, torch.zeros_like(pos)).cummax(dim=1).values
    has_prev = mask.int().cumsum(dim=1) > 0
    view_shape = (bsz, seq_len) + (1,) * (x.ndim - 2)
    gather_idx = idx.view(view_shape).expand_as(x)
    return x.gather(dim=1, index=gather_idx) * has_prev.view(view_shape).to(x.dtype)


def expand_chunked_ffill(chunk_vals: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    """
    Expand `ChunkLayer`-packed boundary vectors across skipped positions via exact causal forward-fill.
    """
    has_prev = mask.int().cumsum(dim=1) > 0
    plug_idx = (mask.int().cumsum(dim=1) - 1).clamp_min(0)
    gather_idx = plug_idx.unsqueeze(-1).expand(-1, -1, chunk_vals.shape[-1])
    return torch.gather(chunk_vals, dim=1, index=gather_idx) * has_prev.unsqueeze(-1).to(chunk_vals.dtype)


def scatter_chunked_zero(chunk_vals: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    """
    Scatter `ChunkLayer`-packed boundary vectors back to their sequence positions with zeros elsewhere.
    """
    bsz, seq_len = mask.shape
    out = chunk_vals.new_zeros((bsz, seq_len, chunk_vals.shape[-1]))
    plug_idx = (mask.int().cumsum(dim=1) - 1).clamp_min(0)
    gathered = torch.gather(chunk_vals, dim=1, index=plug_idx.unsqueeze(-1).expand(-1, -1, chunk_vals.shape[-1]))
    return torch.where(mask.unsqueeze(-1), gathered, out)


def hnet_ema_dechunk(
    x: torch.Tensor,
    mask: torch.Tensor,
    p_bound: torch.Tensor,
    valid_mask: torch.Tensor | None = None,
) -> torch.Tensor:
    """
    Apply verbatim official `goombalab/hnet` `ChunkLayer` + `DeChunkLayer` EMA smoothing.
    """
    return dechunk_with_official_hnet(x, mask, p_bound, valid_mask=valid_mask)


def quantize_engram_rows(embs: torch.Tensor, bits: int, num_heads: int = QWEN4_NGRAM_HEADS) -> torch.Tensor:
    """
    Simulate per-row symmetric quantization on gathered multi-head Engram embeddings (INT4 or 2-bit).
    """
    if bits >= 8:
        return embs

    orig_dtype = embs.dtype
    x = embs.float().unflatten(-1, (num_heads, -1))
    if bits == 2:
        std = x.std(dim=-1, keepdim=True).clamp_min(1e-6)
        normed = (x / std).clamp(-1.8, 1.8)
        quant = (torch.round(normed + 0.5) - 0.5).clamp(-1.5, 1.5)
        return (quant * std).flatten(-2).to(orig_dtype)

    qmax = float((1 << (bits - 1)) - 1)
    scale = x.abs().amax(dim=-1, keepdim=True).clamp_min(1e-6) / qmax
    quant = torch.round(x / scale).clamp(-qmax, qmax)
    return (quant * scale).flatten(-2).to(orig_dtype)


def compute_qwen4_ngram_hash_ids(ple_embedding: torch.nn.Module, input_ids: torch.Tensor) -> torch.Tensor:
    """
    Compute Qwen4 Layer-2 multi-head bigram+trigram hash table indices without querying the LUT.

    Args:
        ple_embedding: Official `Qwen4MoeTextNGramEmbedding` module (`ple.ple_embedding`).
        input_ids: Token IDs of shape `(batch, seq_len)`.

    Returns:
        Integer hash table offsets of shape `(batch, seq_len, total_heads)` on the LUT device.
    """
    lut_dev = ple_embedding.ngram_embedding.weight.device
    ids_dev = input_ids.long().to(lut_dev)
    prev_ctx = ids_dev.new_full((ids_dev.shape[0], ple_embedding.context_len), ple_embedding.eos_token_id)
    hist = torch.cat([prev_ctx, ids_dev], dim=-1)
    shifted = [ple_embedding._shift_right_ignore_eos(hist, shift) for shift in range(ple_embedding.ngram_size)]

    blocks = []
    for order in range(2, ple_embedding.ngram_size + 1):
        start_i = (order - 2) * ple_embedding.heads_per_ngram
        end_i = (order - 1) * ple_embedding.heads_per_ngram
        mixed = shifted[0] * ple_embedding.layer_multipliers[0]
        for pos in range(1, order):
            mixed = torch.bitwise_xor(mixed, shifted[pos] * ple_embedding.layer_multipliers[pos])
        vocab_slice = ple_embedding.ngram_heads_vocab_sizes[start_i:end_i].view(1, 1, -1)
        offset_slice = ple_embedding.ngram_heads_offsets[start_i:end_i].view(1, 1, -1)
        blocks.append(torch.remainder(mixed.unsqueeze(-1), vocab_slice) + offset_slice)

    return torch.cat(blocks, dim=-1)[:, -input_ids.shape[1] :]


def sparse_gather_qwen4_engram(
    ple_embedding: torch.nn.Module,
    input_ids: torch.Tensor,
    boundary_mask: torch.Tensor,
    valid_mask: torch.Tensor,
    chunk_layer: ChunkLayer,
    target_device: torch.device,
) -> torch.Tensor:
    """
    Fetch Qwen4 Layer-2 Engram rows strictly at `boundary_mask` positions via verbatim `ChunkLayer`.

    Args:
        ple_embedding: Official `Qwen4MoeTextNGramEmbedding` module carrying `ngram_embedding`.
        input_ids: Token IDs of shape `(batch, seq_len)`.
        boundary_mask: Boolean boundary mask of shape `(batch, seq_len)`.
        valid_mask: Boolean non-padding mask of shape `(batch, seq_len)`.
        chunk_layer: Verbatim `hnet.modules.dc.ChunkLayer`.
        target_device: Destination device for gathered boundary embeddings.

    Returns:
        Chunk-packed Engram embeddings of shape `(batch, max_chunks, ple_embed_dim)` on `target_device`.
    """
    full_ngram_ids = compute_qwen4_ngram_hash_ids(ple_embedding, input_ids)
    lut_dev = full_ngram_ids.device
    chunk_ids, _, _, _ = chunk_layer(
        full_ngram_ids,
        boundary_mask.to(lut_dev),
        mask=valid_mask.to(lut_dev),
    )
    gathered = ple_embedding.ngram_embedding(chunk_ids).flatten(-2)
    return gathered.to(target_device)


def _to_boundary_prob_pair(p_score: torch.Tensor) -> torch.Tensor:
    """
    Convert scalar boundary scores `(B, L)` into 2-class probabilities `(B, L, 2)` for `DeChunkLayer`.
    """
    if p_score.ndim == 3:
        return p_score
    p_pos = p_score.float().clamp(0.0, 1.0)
    return torch.stack((1.0 - p_pos, p_pos), dim=-1)


@dataclass
class ModeSpec:
    """
    Configuration for one strictly causal Engram routing, dechunking, order-pruning, and bitwidth condition.
    """

    name: str
    router: str = "all"
    dechunk: str = "zero"
    bits: int = 8
    threshold: float = 0.0
    target_rate: float = 1.0
    dechunk_pos: str = "pre"
    max_ngram_order: int = 8


class Qwen4ExtendedEngramController:
    """
    Non-invasive Layer-2 PLE wrapper supporting official `goombalab/hnet` `RoutingModule` +
    `DeChunkLayer`, Pre-/Post-Gate EMA and forward-fill, sparse CPU gather, INT4/INT2/GateRQ
    quantization, and gate logging.
    """

    def __init__(self, model: Qwen4MoeForConditionalGeneration, ple_layer_idx: int | None = None) -> None:
        """
        Wrap `model.model.language_model.layers[ple_layer_idx].ple.forward`.
        """
        if ple_layer_idx is None:
            tc = getattr(getattr(model, "config", None), "text_config", getattr(model, "config", None))
            ple_ids = getattr(tc, "ple_layer_ids", None)
            ple_layer_idx = int(ple_ids[0]) - 1 if ple_ids else 1

        self.ple_layer_idx = ple_layer_idx
        self.ple = model.model.language_model.layers[ple_layer_idx].ple
        self._orig_forward = self.ple.forward
        self.spec = ModeSpec(name="on")
        self.official_router: RoutingModule | None = None
        self.chunk_layer = ChunkLayer()
        ple_embed_dim = int(self.ple.value_proj.in_features)
        self.pre_dechunk_layer = make_official_dechunk_layer(d_model=ple_embed_dim, dtype=torch.float32)
        self.post_dechunk_layer = make_official_dechunk_layer(
            d_model=int(self.ple.hc_count * self.ple.hidden_size),
            dtype=torch.float32,
        )
        self.record_gate = False
        self.record_hidden = False
        self.seed = 42
        self.gate_records: list[dict] = []
        self.lookup_hits = 0
        self.lookup_total = 0
        self.ple.forward = self._wrapped_forward

    def reset_stats(self) -> None:
        """
        Reset accumulated lookup counters and recorded gate batches.
        """
        self.gate_records.clear()
        self.lookup_hits = 0
        self.lookup_total = 0

    def realized_lookup_rate(self) -> float:
        """
        Return empirical fraction of valid tokens that queried the 20.5B table.
        """
        return self.lookup_hits / max(self.lookup_total, 1)

    def _signed_gate(self, embs: torch.Tensor, q_norm: torch.Tensor) -> torch.Tensor:
        """
        Compute official Qwen4 4-stream signed-sqrt sigmoid gate.
        """
        ple = self.ple
        k_norm = ple.norm_key(ple.key_proj(embs)).unflatten(-1, (ple.hc_count, ple.hidden_size))
        gate = (k_norm * q_norm).sum(dim=-1, keepdim=True) / math.sqrt(ple.hidden_size)
        gate = gate.abs().clamp_min(QWEN4_GATE_EPS).sqrt() * gate.sign()
        return torch.sigmoid(gate)

    def _finish_ple(self, gated_value: torch.Tensor, cache, conv_mask: torch.Tensor | None, kwargs: dict) -> torch.Tensor:
        """
        Apply Qwen4 PLE norm_conv, padding mask, and causal dilated ShortConv.
        """
        ple = self.ple
        gv_flat = gated_value.flatten(-2)
        gv_norm = ple.norm_conv(gv_flat)
        if conv_mask is not None:
            gv_flat = apply_mask_to_padding_states(gv_flat, conv_mask)
            gv_norm = apply_mask_to_padding_states(gv_norm, conv_mask)
        return gv_flat + ple._short_conv(gv_norm, cache, **kwargs)

    def _select_causal_mask(
        self,
        p_zero: torch.Tensor,
        bpred_official,
        alpha_mean: torch.Tensor | None,
        valid_mask: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """
        Produce a strictly causal boolean lookup mask and boundary probability tensor without control leakage.
        """
        spec = self.spec
        bsz, seq_len = valid_mask.shape
        dev = valid_mask.device

        if spec.router == "all":
            return valid_mask, valid_mask.float()
        if spec.router == "off":
            return torch.zeros_like(valid_mask), torch.zeros_like(valid_mask, dtype=torch.float32)
        if spec.router == "fixed_stride":
            stride = max(1, int(round(1.0 / max(spec.target_rate, 1e-4))))
            mask = ((torch.arange(seq_len, device=dev) % stride) == 0).unsqueeze(0).expand(bsz, -1) & valid_mask
            return mask, mask.float()
        if spec.router == "random_causal":
            gen = torch.Generator(device="cpu").manual_seed(self.seed + self.lookup_total)
            mask = (torch.rand((bsz, seq_len), generator=gen).to(dev) < spec.target_rate) & valid_mask
            mask[:, 0] = valid_mask[:, 0]
            return mask, mask.float()
        if spec.router == "hnet_zero":
            mask = (p_zero >= spec.threshold) & valid_mask
            mask[:, 0] = valid_mask[:, 0]
            return mask, p_zero
        if spec.router == "hnet_official":
            assert bpred_official is not None, "official_router must be attached before hnet_official mode"
            return bpred_official.boundary_mask, bpred_official.boundary_prob
        if spec.router == "gate_oracle":
            assert alpha_mean is not None, "gate_oracle requires dense Layer-2 gate scores"
            mask = (alpha_mean >= spec.threshold) & valid_mask
            mask[:, 0] = valid_mask[:, 0]
            return mask, alpha_mean
        raise ValueError(f"unknown router: {spec.router}")

    def _gated_value_from_sparse_chunks(
        self,
        embs_chunk: torch.Tensor,
        q_norm: torch.Tensor,
        mask: torch.Tensor,
        p_score: torch.Tensor,
        valid_mask: torch.Tensor,
    ) -> torch.Tensor:
        """
        Apply quantization and Pre-/Post-Gate dechunking directly on sparsely gathered boundary chunks.
        """
        spec = self.spec
        embs_q = quantize_engram_rows(embs_chunk, spec.bits).to(q_norm.dtype)

        if spec.dechunk == "zero":
            embs_zero = scatter_chunked_zero(embs_q, mask)
            alpha_q = self._signed_gate(embs_zero, q_norm)
            gv = alpha_q * self.ple.value_proj(embs_zero).unsqueeze(-2)
            return gv * mask.unsqueeze(-1).unsqueeze(-1).to(gv.dtype)

        if spec.dechunk_pos == "pre":
            if spec.dechunk == "ffill":
                embs_carried = expand_chunked_ffill(embs_q, mask)
            else:
                b_prob = _to_boundary_prob_pair(p_score)
                embs_carried = self.pre_dechunk_layer(embs_q.float(), mask, b_prob, mask=valid_mask).to(q_norm.dtype)
            alpha_q = self._signed_gate(embs_carried, q_norm)
            return alpha_q * self.ple.value_proj(embs_carried).unsqueeze(-2)

        q_flat = q_norm.flatten(-2)
        q_chunk, _, _, _ = self.chunk_layer(q_flat, mask, mask=valid_mask)
        q_chunk_4d = q_chunk.unflatten(-1, (self.ple.hc_count, self.ple.hidden_size))
        alpha_c = self._signed_gate(embs_q, q_chunk_4d)
        gv_chunk = (alpha_c * self.ple.value_proj(embs_q).unsqueeze(-2)).flatten(-2)
        if spec.dechunk == "ffill":
            gv_out = expand_chunked_ffill(gv_chunk, mask)
        else:
            b_prob = _to_boundary_prob_pair(p_score)
            gv_out = self.post_dechunk_layer(gv_chunk.float(), mask, b_prob, mask=valid_mask).to(q_norm.dtype)
        return gv_out.unflatten(-1, (self.ple.hc_count, self.ple.hidden_size))

    def _compute_gated_value_dense(
        self,
        embs: torch.Tensor,
        q_norm: torch.Tensor,
        alpha_full: torch.Tensor,
        mask: torch.Tensor,
        p_score: torch.Tensor,
        valid_mask: torch.Tensor,
    ) -> torch.Tensor:
        """
        Compute per-stream gated value from dense embeddings (used for full-rate, GateRQ, oracle, or logging).
        """
        spec = self.spec
        if spec.router == "gaterq_mixed":
            embs_2b = quantize_engram_rows(embs, 2)
            a_2b = self._signed_gate(embs_2b, q_norm)
            hi = (a_2b.squeeze(-1).mean(dim=-1) >= spec.threshold).unsqueeze(-1)
            embs_mix = torch.where(hi, embs, embs_2b)
            a_mix = self._signed_gate(embs_mix, q_norm)
            return a_mix * self.ple.value_proj(embs_mix).unsqueeze(-2)

        embs_q = quantize_engram_rows(embs, spec.bits)
        if spec.router == "all" and spec.bits >= 8:
            return alpha_full * self.ple.value_proj(embs_q).unsqueeze(-2)
        if spec.router == "all":
            alpha_q = self._signed_gate(embs_q, q_norm)
            return alpha_q * self.ple.value_proj(embs_q).unsqueeze(-2)

        if spec.dechunk == "zero":
            alpha_q = alpha_full if spec.bits >= 8 else self._signed_gate(embs_q, q_norm)
            gv_all = alpha_q * self.ple.value_proj(embs_q).unsqueeze(-2)
            return gv_all * mask.unsqueeze(-1).unsqueeze(-1).to(gv_all.dtype)

        if spec.dechunk_pos == "pre":
            if spec.dechunk == "ffill":
                embs_carried = forward_fill_chunk(embs_q, mask)
            else:
                embs_carried = dechunk_with_official_hnet(
                    embs_q,
                    mask,
                    p_score,
                    valid_mask=valid_mask,
                    chunk_layer=self.chunk_layer,
                    dechunk_layer=self.pre_dechunk_layer,
                )
            alpha_q = self._signed_gate(embs_carried, q_norm)
            return alpha_q * self.ple.value_proj(embs_carried).unsqueeze(-2)

        alpha_q = alpha_full if spec.bits >= 8 else self._signed_gate(embs_q, q_norm)
        gv_all = alpha_q * self.ple.value_proj(embs_q).unsqueeze(-2)
        if spec.dechunk == "ffill":
            return forward_fill_chunk(gv_all, mask)
        return dechunk_with_official_hnet(
            gv_all,
            mask,
            p_score,
            valid_mask=valid_mask,
            chunk_layer=self.chunk_layer,
            dechunk_layer=self.post_dechunk_layer,
        )

    def _record_gate_batch(
        self,
        input_ids: torch.Tensor,
        valid_mask: torch.Tensor,
        alpha: torch.Tensor,
        alpha_mean: torch.Tensor,
        p_zero: torch.Tensor,
        bpred_official,
        h0_mean: torch.Tensor,
        output: torch.Tensor,
        hidden_states: torch.Tensor,
    ) -> None:
        """
        Append one batch of gate, boundary, and optional pre-memory hidden state records.
        """
        out_n = output.float().norm(dim=-1)
        hid_n = hidden_states.float().norm(dim=-1).clamp_min(EPS)
        rec = {
            "input_ids": input_ids.detach().cpu().numpy(),
            "valid_mask": valid_mask.detach().cpu().numpy(),
            "alpha_streams": alpha.squeeze(-1).detach().float().cpu().numpy(),
            "alpha_mean": alpha_mean.detach().float().cpu().numpy(),
            "p_zero": p_zero.detach().float().cpu().numpy(),
            "p_official": bpred_official.boundary_prob[..., -1].detach().float().cpu().numpy() if bpred_official is not None else None,
            "mask_official": bpred_official.boundary_mask.detach().cpu().numpy() if bpred_official is not None else None,
            "norm_ratio": (out_n / hid_n).detach().cpu().numpy(),
        }
        if self.record_hidden and len(self.gate_records) < 4:
            rec["h0_mean"] = h0_mean.detach().float().cpu().numpy()
        self.gate_records.append(rec)

    def _wrapped_forward(
        self,
        hidden_states: torch.Tensor,
        input_ids: torch.Tensor,
        cache,
        conv_mask: torch.Tensor | None = None,
        **kwargs,
    ) -> torch.Tensor:
        """
        Run official Layer-2 PLE with strictly causal routing, sparse CPU gather, dechunking, and logging.
        """
        ple = self.ple
        valid_mask = (
            conv_mask.bool()
            if conv_mask is not None
            else torch.ones(input_ids.shape, device=hidden_states.device, dtype=torch.bool)
        )

        # Short-circuit table-off mode without touching the 20.48 GB CPU table when not logging gates.
        if self.spec.router == "off" and not self.record_gate:
            self.lookup_total += int(valid_mask.sum().item())
            return torch.zeros_like(hidden_states)

        h0_mean = hidden_states.unflatten(-1, (ple.hc_count, ple.hidden_size)).mean(dim=-2)
        p_zero = compute_hnet_cosine_boundary_score(h0_mean)
        bpred_official = self.official_router(h0_mean.float(), mask=valid_mask) if self.official_router is not None else None

        # True sparse CPU gather path when gate logging and dense oracle scores are not needed.
        can_sparse_gather = (
            not self.record_gate
            and self.spec.router in ("hnet_official", "hnet_zero", "fixed_stride", "random_causal")
            and hasattr(ple.ple_embedding, "ngram_embedding")
        )
        if can_sparse_gather:
            lookup_mask, p_score = self._select_causal_mask(p_zero, bpred_official, None, valid_mask)
            embs_chunk = sparse_gather_qwen4_engram(
                ple.ple_embedding,
                input_ids,
                lookup_mask,
                valid_mask,
                self.chunk_layer,
                hidden_states.device,
            )
            q_norm = ple.norm_query(hidden_states).unflatten(-1, (ple.hc_count, ple.hidden_size))
            gv = self._gated_value_from_sparse_chunks(embs_chunk, q_norm, lookup_mask, p_score, valid_mask)
            self.lookup_hits += int(lookup_mask.sum().item())
            self.lookup_total += int(valid_mask.sum().item())
            return self._finish_ple(gv, cache, conv_mask, kwargs)

        ple_dev = ple.ple_embedding.ngram_embedding.weight.device
        embs = ple.ple_embedding(input_ids.to(ple_dev), cache, **kwargs).to(hidden_states.device)
        q_norm = ple.norm_query(hidden_states).unflatten(-1, (ple.hc_count, ple.hidden_size))
        alpha = self._signed_gate(embs, q_norm)
        alpha_mean = alpha.squeeze(-1).mean(dim=-1)

        if self.spec.router == "off":
            lookup_mask = torch.zeros_like(valid_mask)
            output = torch.zeros_like(hidden_states)
        elif self.spec.router == "gaterq_mixed":
            lookup_mask = valid_mask
            gv = self._compute_gated_value_dense(embs, q_norm, alpha, lookup_mask, p_zero, valid_mask)
            output = self._finish_ple(gv, cache, conv_mask, kwargs)
        else:
            lookup_mask, p_score = self._select_causal_mask(p_zero, bpred_official, alpha_mean, valid_mask)
            gv = self._compute_gated_value_dense(embs, q_norm, alpha, lookup_mask, p_score, valid_mask)
            output = self._finish_ple(gv, cache, conv_mask, kwargs)

        self.lookup_hits += int(lookup_mask.sum().item())
        self.lookup_total += int(valid_mask.sum().item())
        if self.record_gate:
            self._record_gate_batch(
                input_ids,
                valid_mask,
                alpha,
                alpha_mean,
                p_zero,
                bpred_official,
                h0_mean,
                output,
                hidden_states,
            )
        return output


def benchmark_sparse_cpu_lookup(
    model: Qwen4MoeForConditionalGeneration,
    input_ids: torch.Tensor,
    rates: tuple[float, ...] = (1.0, 0.5, 0.25, 0.125),
    repeats: int = 20,
) -> list[dict[str, float]]:
    """
    Benchmark real wall-clock CPU gather + PCIe GPU transfer on Qwen4's live 20.48 GB
    FP8 Engram table when skipping non-boundary positions vs. dense 100% lookup.
    """
    pe = model.model.language_model.layers[1].ple.ple_embedding
    lut = pe.ngram_embedding
    assert lut.weight.device.type == "cpu", "expected CPU-pinned Engram LUT"

    with torch.no_grad():
        full_ngram_ids = compute_qwen4_ngram_hash_ids(pe, input_ids)

    bsz, seq_len, n_heads = full_ngram_ids.shape
    flat_ids = full_ngram_ids.reshape(bsz * seq_len, n_heads)
    total_toks = bsz * seq_len
    results = []
    for rate in rates:
        count = max(1, int(round(total_toks * rate)))
        sel_ids = flat_ids[:count].contiguous()
        for _ in range(3):
            _ = lut(sel_ids).to(input_ids.device, non_blocking=False)
        torch.cuda.synchronize()

        t0 = time.perf_counter()
        for _ in range(repeats):
            gathered = lut(sel_ids).to(input_ids.device, non_blocking=False).flatten(-2)
        torch.cuda.synchronize()
        ms = (time.perf_counter() - t0) * 1000.0 / repeats
        bytes_fp8 = count * n_heads * QWEN4_HEAD_BYTES_FP8
        results.append({
            "lookup_rate": float(rate),
            "queried_tokens": int(count),
            "total_tokens": int(total_toks),
            "cpu_gather_pcie_ms": float(ms),
            "fp8_kb_transferred": float(bytes_fp8 / 1024.0),
            "effective_gb_per_s": float((bytes_fp8 / 1e9) / max(ms / 1000.0, 1e-9)),
            "output_shape_last": int(gathered.shape[-1]),
        })
    return results


def engram_projection_params(ple: nn.Module) -> list[nn.Parameter]:
    """
    Return the existing GPU-resident Layer-2 PLE projection parameters, excluding the giant LUT.
    """
    return [param for name, param in ple.named_parameters() if not name.startswith("ple_embedding.")]


def snapshot_engram_projections(ple: nn.Module) -> dict[str, torch.Tensor]:
    """
    Copy existing Layer-2 PLE projection weights to CPU so every experiment starts from clean weights.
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


def save_brm_checkpoint(
    path: Path,
    routing_module: RoutingModule | None,
    ple: nn.Module | None,
    metadata: dict[str, str | int | float],
) -> None:
    """
    Save a BRM checkpoint containing `routing_module` weights, optional adapted PLE projections,
    and run metadata (`compression_ratio`, `dechunk_pos`, `train_scope`, `bits`).
    """
    payload = {
        "metadata": metadata,
        "routing_module": (
            {k: v.detach().cpu() for k, v in routing_module.state_dict().items()}
            if routing_module is not None
            else None
        ),
        "ple_projections": snapshot_engram_projections(ple) if ple is not None else None,
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(payload, path)


def load_brm_checkpoint(
    ckpt_path: str | Path,
    hidden_size: int,
    device: torch.device,
) -> tuple[RoutingModule | None, dict[str, torch.Tensor] | None, dict]:
    """
    Load a BRM checkpoint (supporting both full `{routing_module, ple_projections}` dicts and
    raw `RoutingModule` state dicts) onto `device`.

    Args:
        ckpt_path: Path to `.pt` checkpoint file (empty string returns `(None, None, {})`).
        hidden_size: Per-stream model hidden dimension `D`.
        device: Target device for the loaded `RoutingModule`.

    Returns:
        Tuple `(router, ple_projections, metadata)`.
    """
    if not ckpt_path:
        return None, None, {}
    path = Path(ckpt_path)
    assert path.is_file(), f"BRM checkpoint not found: {path}"
    raw = torch.load(path, map_location="cpu", weights_only=True)

    if isinstance(raw, dict) and "routing_module" in raw:
        router_sd = raw["routing_module"]
        ple_proj = raw.get("ple_projections")
        meta = dict(raw.get("metadata", {}))
    else:
        router_sd = raw
        ple_proj = None
        meta = {}

    router: RoutingModule | None = None
    if router_sd is not None:
        router = RoutingModule(d_model=hidden_size).to(device)
        router.load_state_dict(router_sd)
        router.eval()
    return router, ple_proj, meta
