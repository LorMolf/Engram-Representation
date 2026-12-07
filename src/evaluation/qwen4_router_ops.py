"""
Official H-Net dynamic chunking routing, dechunking, sparse CPU table lookup, and low-bit
quantization operators for Qwen4 / Qwen3.8 Layer-2 Engram modules.

Uses verbatim `RoutingModule`, `ChunkLayer`, and `DeChunkLayer` from `third_party/hnet` via
`memory.official_hnet` — no manual router rewrites or supervised gate distillation.
"""

from __future__ import annotations

import math
import time
from dataclasses import dataclass

import torch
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


@dataclass
class ModeSpec:
    """
    Configuration for one strictly causal Engram routing, dechunking, and bitwidth condition.
    """

    name: str
    router: str = "all"
    dechunk: str = "zero"
    bits: int = 8
    threshold: float = 0.0
    target_rate: float = 1.0


class Qwen4ExtendedEngramController:
    """
    Non-invasive Layer-2 PLE wrapper supporting official `goombalab/hnet` `RoutingModule` +
    `DeChunkLayer`, forward-fill/zero controls, INT4/INT2/GateRQ quantization, and gate logging.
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
        self.dechunk_layer = make_official_dechunk_layer(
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
        h0_mean: torch.Tensor,
        alpha_mean: torch.Tensor,
        valid_mask: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """
        Produce a strictly causal boolean lookup mask and boundary probability tensor.
        """
        spec = self.spec
        bsz, seq_len = valid_mask.shape
        dev = valid_mask.device

        if spec.router == "all":
            return valid_mask, p_zero
        if spec.router == "off":
            return torch.zeros_like(valid_mask), p_zero
        if spec.router == "fixed_stride":
            stride = max(1, int(round(1.0 / max(spec.target_rate, 1e-4))))
            mask = ((torch.arange(seq_len, device=dev) % stride) == 0).unsqueeze(0).expand(bsz, -1)
            return mask & valid_mask, p_zero
        if spec.router == "random_causal":
            gen = torch.Generator(device="cpu").manual_seed(self.seed + self.lookup_total)
            mask = (torch.rand((bsz, seq_len), generator=gen).to(dev) < spec.target_rate) & valid_mask
            mask[:, 0] = valid_mask[:, 0]
            return mask, p_zero
        if spec.router == "hnet_zero":
            mask = (p_zero >= spec.threshold) & valid_mask
            mask[:, 0] = valid_mask[:, 0]
            return mask, p_zero
        if spec.router == "hnet_official":
            assert self.official_router is not None, "official_router must be attached before hnet_official mode"
            bpred = self.official_router(h0_mean.float(), mask=valid_mask)
            return bpred.boundary_mask, bpred.boundary_prob
        if spec.router == "gate_oracle":
            mask = (alpha_mean >= spec.threshold) & valid_mask
            mask[:, 0] = valid_mask[:, 0]
            return mask, alpha_mean
        raise ValueError(f"unknown router: {spec.router}")

    def _compute_gated_value(
        self,
        embs: torch.Tensor,
        q_norm: torch.Tensor,
        alpha_full: torch.Tensor,
        mask: torch.Tensor,
        p_score: torch.Tensor,
        valid_mask: torch.Tensor,
    ) -> torch.Tensor:
        """
        Compute per-stream gated value under quantization, GateRQ mixed precision, and official dechunking.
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

        alpha_q = alpha_full if spec.bits >= 8 else self._signed_gate(embs_q, q_norm)
        gv_all = alpha_q * self.ple.value_proj(embs_q).unsqueeze(-2)
        if spec.dechunk == "ffill":
            return forward_fill_chunk(gv_all, mask)
        if spec.dechunk == "ema":
            return dechunk_with_official_hnet(
                gv_all,
                mask,
                p_score,
                valid_mask=valid_mask,
                chunk_layer=self.chunk_layer,
                dechunk_layer=self.dechunk_layer,
            )
        return gv_all * mask.unsqueeze(-1).unsqueeze(-1).to(gv_all.dtype)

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
        Append one batch of gate, boundary, and optional Layer-0 hidden state records.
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
        if self.record_hidden and len(self.gate_records) < 2:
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
        Run official Layer-2 PLE with strictly causal routing, official dechunking, and logging.
        """
        ple = self.ple
        valid_mask = (
            conv_mask.bool()
            if conv_mask is not None
            else torch.ones(input_ids.shape, device=hidden_states.device, dtype=torch.bool)
        )
        h0_mean = hidden_states.unflatten(-1, (ple.hc_count, ple.hidden_size)).mean(dim=-2)
        p_zero = compute_hnet_cosine_boundary_score(h0_mean)
        bpred_official = self.official_router(h0_mean.float(), mask=valid_mask) if self.official_router is not None else None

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
            gv = self._compute_gated_value(embs, q_norm, alpha, lookup_mask, p_zero, valid_mask)
            output = self._finish_ple(gv, cache, conv_mask, kwargs)
        else:
            lookup_mask, p_score = self._select_causal_mask(p_zero, h0_mean, alpha_mean, valid_mask)
            gv = self._compute_gated_value(embs, q_norm, alpha, lookup_mask, p_score, valid_mask)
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
