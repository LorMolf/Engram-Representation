"""
Strictly causal H-Net RoutingModule, chunk dechunking (forward-fill and EMA),
low-bit quantization simulation (INT4, INT2, GateRQ mixed precision), and
extended Layer-2 Engram controller for official Qwen/Qwen4-35B-A3B-FP8.
"""

from __future__ import annotations

import math
import time
from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers.models.qwen4_moe import Qwen4MoeForConditionalGeneration
from transformers.models.qwen4_moe.modeling_qwen4_moe import apply_mask_to_padding_states

from evaluation.audit_qwen4_engram import (
    EPS,
    QWEN4_GATE_EPS,
    compute_hnet_cosine_boundary_score,
)


class LearnedHNetRouter(nn.Module):
    """
    Lightweight H-Net RoutingModule computing strictly causal boundary probabilities
    p_t = (1 - cos(W_q h_{t-1}, W_k h_t)) / 2 from Layer-0 hidden states.
    """

    def __init__(self, hidden_size: int = 2048, rank: int = 128) -> None:
        """
        Initialize low-rank query/key projections aligned on the leading subspace.
        """
        super().__init__()
        self.q_proj = nn.Linear(hidden_size, rank, bias=False)
        self.k_proj = nn.Linear(hidden_size, rank, bias=False)
        with torch.no_grad():
            eye = torch.eye(rank, hidden_size)
            self.q_proj.weight.copy_(eye)
            self.k_proj.weight.copy_(eye)

    def forward(self, hidden_mean: torch.Tensor) -> torch.Tensor:
        """
        Return strictly causal H-Net boundary probabilities in [0, 1] with p[:, 0] = 1.
        """
        x = hidden_mean.float()
        q = F.normalize(self.q_proj(x[:, :-1]), dim=-1)
        k = F.normalize(self.k_proj(x[:, 1:]), dim=-1)
        cos_sim = (q * k).sum(dim=-1)
        p_tail = ((1.0 - cos_sim) / 2.0).clamp(0.0, 1.0)
        return F.pad(p_tail, (1, 0), value=1.0)


def _eval_router_calibration(
    router: LearnedHNetRouter,
    h_dev: list[torch.Tensor],
    a_dev: list[torch.Tensor],
    m_dev: list[torch.Tensor],
) -> dict[str, float]:
    """
    Compute calibration correlation and causal 50%/25% scalar thresholds for a trained router.
    """
    router.eval()
    with torch.no_grad():
        preds = torch.cat([router(h)[m] for h, m in zip(h_dev, m_dev)])
        trues = torch.cat([a[m] for a, m in zip(a_dev, m_dev)])
        pc, tc = preds - preds.mean(), trues - trues.mean()
        cal_r = float(((pc * tc).sum() / (pc.norm() * tc.norm() + 1e-8)).item())
    return {
        "cal_tokens": int(preds.numel()),
        "cal_pearson_r": cal_r,
        "tau_50": float(torch.quantile(preds, 0.50).item()),
        "tau_25": float(torch.quantile(preds, 0.75).item()),
        "router_params": sum(p.numel() for p in router.parameters()),
    }


def train_hnet_router(
    h_seqs: list[torch.Tensor],
    alpha_seqs: list[torch.Tensor],
    mask_seqs: list[torch.Tensor],
    device: torch.device,
    rank: int = 32,
    steps: int = 220,
    lr: float = 3e-3,
) -> tuple[LearnedHNetRouter, dict[str, float]]:
    """
    Distill a low-rank H-Net RoutingModule on disjoint calibration sequences to predict
    Qwen4's Layer-2 Engram gate from Layer-0 states without accessing the 20.5B table.
    """
    router = LearnedHNetRouter(hidden_size=int(h_seqs[0].shape[-1]), rank=rank).to(device)
    opt = torch.optim.AdamW(router.parameters(), lr=lr, weight_decay=1e-2)

    h_dev = [h.to(device=device, dtype=torch.float32) for h in h_seqs]
    a_dev = [a.to(device=device, dtype=torch.float32) for a in alpha_seqs]
    m_dev = [m.to(device=device).bool().clone() for m in mask_seqs]
    for mm in m_dev:
        mm[:, 0] = False

    all_a = torch.cat([a[m] for a, m in zip(a_dev, m_dev)])
    a_med, a_std = float(all_a.median().item()), max(float(all_a.std().item()), 1e-4)

    for step in range(steps):
        idx = step % len(h_dev)
        pv = router(h_dev[idx])[m_dev[idx]]
        av = a_dev[idx][m_dev[idx]]
        target = torch.sigmoid((av - a_med) / (0.6 * a_std))
        bce = F.binary_cross_entropy(pv.clamp(1e-5, 1.0 - 1e-5), target)
        pv_c, av_c = pv - pv.mean(), av - av.mean()
        corr = (pv_c * av_c).sum() / (pv_c.norm() * av_c.norm() + 1e-8)
        loss = bce + 0.5 * (1.0 - corr)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()

    return router, _eval_router_calibration(router, h_dev, a_dev, m_dev)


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


def hnet_ema_dechunk(x: torch.Tensor, mask: torch.Tensor, p_bound: torch.Tensor) -> torch.Tensor:
    """
    Apply H-Net DeChunkLayer EMA recurrence: update z_t = p_t * x_t + (1 - p_t) * z_{t-1}
    at selected boundaries and hold z_t = z_{t-1} on skipped interior tokens.
    """
    bsz, seq_len = mask.shape
    out = torch.empty_like(x)
    state = torch.zeros_like(x[:, 0])
    view_tail = (bsz,) + (1,) * (x.ndim - 2)

    for t in range(seq_len):
        m_t = mask[:, t].view(view_tail)
        p_t = p_bound[:, t].to(x.dtype).view(view_tail).clamp(0.05, 1.0)
        updated = p_t * x[:, t] + (1.0 - p_t) * state
        state = torch.where(m_t, updated, state)
        out[:, t] = state
    return out


def quantize_engram_rows(embs: torch.Tensor, bits: int, num_heads: int = 16) -> torch.Tensor:
    """
    Simulate per-row symmetric quantization on gathered 16-head Engram embeddings (INT4 or 2-bit Gaussian).
    """
    if bits >= 8:
        return embs
    orig_dtype = embs.dtype
    x = embs.float().unflatten(-1, (num_heads, -1))
    if bits == 2:
        std = x.std(dim=-1, keepdim=True).clamp_min(1e-6)
        normed = (x / std).clamp(-1.8, 1.8)
        q = (torch.round(normed + 0.5) - 0.5).clamp(-1.5, 1.5)
        return (q * std).flatten(-2).to(orig_dtype)

    qmax = float((1 << (bits - 1)) - 1)
    scale = x.abs().amax(dim=-1, keepdim=True).clamp_min(1e-6) / qmax
    q = torch.round(x / scale).clamp(-qmax, qmax)
    return (q * scale).flatten(-2).to(orig_dtype)


@dataclass
class ModeSpec:
    """
    Configuration for one strictly causal Qwen4 Engram routing, dechunking, and bitwidth condition.
    """

    name: str
    router: str = "all"
    dechunk: str = "zero"
    bits: int = 8
    threshold: float = 0.0
    target_rate: float = 1.0


class Qwen4ExtendedEngramController:
    """
    Non-invasive Layer-2 PLE wrapper supporting strictly causal threshold routing, learned
    H-Net Router, forward-fill/EMA dechunking, INT4/INT2/GateRQ quantization, and calibration capture.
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
        self.learned_router: LearnedHNetRouter | None = None
        self.record_gate = False
        self.record_hidden = False
        self.record_cal = False
        self.seed = 42
        self.gate_records: list[dict] = []
        self.cal_h: list[torch.Tensor] = []
        self.cal_a: list[torch.Tensor] = []
        self.cal_m: list[torch.Tensor] = []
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
        g = (k_norm * q_norm).sum(dim=-1, keepdim=True) / math.sqrt(ple.hidden_size)
        g = g.abs().clamp_min(QWEN4_GATE_EPS).sqrt() * g.sign()
        return torch.sigmoid(g)

    def _finish_ple(self, gated_value: torch.Tensor, cache, conv_mask: torch.Tensor | None, kwargs: dict) -> torch.Tensor:
        """
        Apply Qwen4 PLE norm_conv, padding mask, and causal dilated ShortConv.
        """
        ple = self.ple
        gv_norm = ple.norm_conv(gated_value.flatten(-2))
        gv_flat = gated_value.flatten(-2)
        if conv_mask is not None:
            gv_flat = apply_mask_to_padding_states(gv_flat, conv_mask)
            gv_norm = apply_mask_to_padding_states(gv_norm, conv_mask)
        return gv_flat + ple._short_conv(gv_norm, cache, **kwargs)

    def _select_causal_mask(
        self,
        p_zero: torch.Tensor,
        p_learned: torch.Tensor | None,
        alpha_mean: torch.Tensor,
        valid_mask: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """
        Produce a strictly causal boolean lookup mask and associated boundary confidence score.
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
            m = ((torch.arange(seq_len, device=dev) % stride) == 0).unsqueeze(0).expand(bsz, -1)
            return m & valid_mask, p_zero
        if spec.router == "random_causal":
            gen = torch.Generator(device="cpu").manual_seed(self.seed + self.lookup_total)
            u = torch.rand((bsz, seq_len), generator=gen).to(dev)
            return (u < spec.target_rate) & valid_mask, p_zero
        if spec.router == "hnet_zero":
            return (p_zero >= spec.threshold) & valid_mask, p_zero
        if spec.router == "hnet_learned":
            assert p_learned is not None, "learned_router must be attached before hnet_learned mode"
            return (p_learned >= spec.threshold) & valid_mask, p_learned
        if spec.router == "gate_oracle":
            return (alpha_mean >= spec.threshold) & valid_mask, alpha_mean
        raise ValueError(f"unknown router: {spec.router}")

    def _compute_gated_value(
        self,
        embs: torch.Tensor,
        q_norm: torch.Tensor,
        alpha_full: torch.Tensor,
        mask: torch.Tensor,
        p_score: torch.Tensor,
    ) -> torch.Tensor:
        """
        Compute per-stream gated value under quantization, GateRQ mixed precision, and dechunking.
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
            return hnet_ema_dechunk(gv_all, mask, p_score)
        return gv_all * mask.unsqueeze(-1).unsqueeze(-1).to(gv_all.dtype)

    def _record_gate_batch(
        self,
        input_ids: torch.Tensor,
        valid_mask: torch.Tensor,
        alpha: torch.Tensor,
        alpha_mean: torch.Tensor,
        p_zero: torch.Tensor,
        p_learned: torch.Tensor | None,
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
            "p_learned": p_learned.detach().float().cpu().numpy() if p_learned is not None else None,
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
        Run official Layer-2 PLE with strictly causal routing, dechunking, and logging.
        """
        ple = self.ple
        valid_mask = (
            conv_mask.bool()
            if conv_mask is not None
            else torch.ones(input_ids.shape, device=hidden_states.device, dtype=torch.bool)
        )
        h0_mean = hidden_states.unflatten(-1, (ple.hc_count, ple.hidden_size)).mean(dim=-2)
        p_zero = compute_hnet_cosine_boundary_score(h0_mean)
        p_learned = self.learned_router(h0_mean) if self.learned_router is not None else None

        ple_dev = ple.ple_embedding.ngram_embedding.weight.device
        embs = ple.ple_embedding(input_ids.to(ple_dev), cache, **kwargs).to(hidden_states.device)
        q_norm = ple.norm_query(hidden_states).unflatten(-1, (ple.hc_count, ple.hidden_size))
        alpha = self._signed_gate(embs, q_norm)
        alpha_mean = alpha.squeeze(-1).mean(dim=-1)

        if self.record_cal:
            self.cal_h.append(h0_mean.detach().cpu())
            self.cal_a.append(alpha_mean.detach().float().cpu())
            self.cal_m.append(valid_mask.detach().cpu())

        if self.spec.router == "off":
            lookup_mask = torch.zeros_like(valid_mask)
            output = torch.zeros_like(hidden_states)
        elif self.spec.router == "gaterq_mixed":
            lookup_mask = valid_mask
            gv = self._compute_gated_value(embs, q_norm, alpha, lookup_mask, p_zero)
            output = self._finish_ple(gv, cache, conv_mask, kwargs)
        else:
            lookup_mask, p_score = self._select_causal_mask(p_zero, p_learned, alpha_mean, valid_mask)
            gv = self._compute_gated_value(embs, q_norm, alpha, lookup_mask, p_score)
            output = self._finish_ple(gv, cache, conv_mask, kwargs)

        self.lookup_hits += int(lookup_mask.sum().item())
        self.lookup_total += int(valid_mask.sum().item())
        if self.record_gate:
            self._record_gate_batch(input_ids, valid_mask, alpha, alpha_mean, p_zero, p_learned, h0_mean, output, hidden_states)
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
        cpu_ids = input_ids.long().to("cpu")
        prev_ctx = cpu_ids.new_full((cpu_ids.shape[0], pe.context_len), pe.eos_token_id)
        hist = torch.cat([prev_ctx, cpu_ids], dim=-1)
        shifted = [pe._shift_right_ignore_eos(hist, s) for s in range(pe.ngram_size)]
        blocks = []
        for ng in range(2, pe.ngram_size + 1):
            s_i, e_i = (ng - 2) * pe.heads_per_ngram, (ng - 1) * pe.heads_per_ngram
            mix = shifted[0] * pe.layer_multipliers[0]
            for pos in range(1, ng):
                mix = torch.bitwise_xor(mix, shifted[pos] * pe.layer_multipliers[pos])
            n_ids = torch.remainder(mix.unsqueeze(-1), pe.ngram_heads_vocab_sizes[s_i:e_i].view(1, 1, -1))
            blocks.append(n_ids + pe.ngram_heads_offsets[s_i:e_i].view(1, 1, -1))
        full_ngram_ids = torch.cat(blocks, dim=-1)[:, -input_ids.shape[1] :]

    bsz, seq_len, n_heads = full_ngram_ids.shape
    flat_ids = full_ngram_ids.reshape(bsz * seq_len, n_heads)
    total_toks = bsz * seq_len
    results = []
    for rate in rates:
        k = max(1, int(round(total_toks * rate)))
        sel_ids = flat_ids[:k].contiguous()
        for _ in range(3):
            _ = lut(sel_ids).to(input_ids.device, non_blocking=False)
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        for _ in range(repeats):
            gathered = lut(sel_ids).to(input_ids.device, non_blocking=False).flatten(-2)
        torch.cuda.synchronize()
        ms = (time.perf_counter() - t0) * 1000.0 / repeats
        bytes_fp8 = k * n_heads * 128
        results.append({
            "lookup_rate": float(rate),
            "queried_tokens": int(k),
            "total_tokens": int(total_toks),
            "cpu_gather_pcie_ms": float(ms),
            "fp8_kb_transferred": float(bytes_fp8 / 1024.0),
            "effective_gb_per_s": float((bytes_fp8 / 1e9) / max(ms / 1000.0, 1e-9)),
            "output_shape_last": int(gathered.shape[-1]),
        })
    return results
