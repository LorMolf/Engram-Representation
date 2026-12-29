"""
Causal Engram table and representation audit for official Qwen/Qwen4-35B-A3B-FP8.

Hooks the native 20.5B Layer-2 hashed bigram+trigram table (`layers.1.ple`) in official
Qwen4-35B-A3B-FP8 (kept in host CPU RAM via explicit device_map while decoder layers run on GPU)
to measure:
- Layer-2 gate anatomy: trained 4-stream signed-sqrt gate distribution, correlation with
  unsupervised H-Net cosine boundary surprisal, rare vs popular PopQA entity gates, and
  surface-perturbation gate shifts on Noisy HellaSwag.
- Causal table ablations & sparse boundary gating: exact FineWeb-Edu Bits-Per-Byte (BPB),
  PopQA rare-vs-popular answer NLL, BOS-excluded 40-layer depth geometry (TwoNN ID, Effective
  Rank, Anisotropy), layer-wise representation drift, PAWS/WiC linear probes, and Noisy
  HellaSwag invariance across `on`, `off`, `gate_oracle_top25`, `hnet_top50`, `hnet_top25`,
  `fixed_stride_25`, and `circular_shift_25`.

Usage:
    python -m evaluation.audit_qwen4_engram \
        --model-id Qwen/Qwen4-35B-A3B-FP8 \
        --data-dir .cache/data \
        --out-dir .cache/runs/qwen4_engram \
        --smoke-only
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import random
import time
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np
import torch
import torch.nn.functional as F
from sklearn.model_selection import StratifiedKFold
from transformers import AutoTokenizer

if TYPE_CHECKING:
    from transformers.models.qwen4_moe import Qwen4MoeForConditionalGeneration

from evaluation.analyze_representations import (
    EPS,
    PERTURBATION_MODES,
    anisotropy_score,
    center_and_normalize,
    cross_val_logistic_metrics,
    effective_rank,
    linear_probe_with_baseline_gain,
    read_jsonl,
    shuffle_words,
    twonn_intrinsic_dimension,
)


# Official Qwen4 signed-sqrt clamp matching modeling_qwen4_moe.py.
QWEN4_GATE_EPS = 1e-6

# Causal Engram sparsity modes compared at matched lookup budgets.
ABLATION_MODES = (
    "on",
    "gate_oracle_top25",
    "hnet_top50",
    "hnet_top25",
    "fixed_stride_25",
    "circular_shift_25",
    "off",
)

# Subset of modes audited for 40-layer geometry and residual drift.
REPRESENTATION_MODES = (
    "on",
    "gate_oracle_top25",
    "hnet_top50",
    "hnet_top25",
    "fixed_stride_25",
    "circular_shift_25",
    "off",
)

# Subset of modes audited for Noisy HellaSwag stability and PAWS/WiC linear probes.
PROBE_MODES = ("on", "gate_oracle_top25", "hnet_top50", "hnet_top25", "off")


def apply_mask_to_padding_states(hidden_states: torch.Tensor, attention_mask: torch.Tensor | None) -> torch.Tensor:
    """
    Zero out padded sequence positions in `hidden_states` using 2D boolean/binary `attention_mask`.
    """
    if attention_mask is not None:
        return (hidden_states * attention_mask[:, :, None]).to(hidden_states.dtype)
    return hidden_states


def build_qwen4_device_map(gpu_layers: int = 18, cpu_layers: int = 22, num_layers: int = 40) -> dict[str, int | str]:
    """
    Build a deterministic single-GPU device map placing the Engram LUT permanently in CPU RAM,
    first `gpu_layers` decoder blocks on GPU VRAM, next `cpu_layers` in CPU RAM, and
    overflow tail blocks on disk offload.
    """
    assert 2 <= gpu_layers <= num_layers, f"gpu_layers must be between 2 and {num_layers}"
    assert cpu_layers >= 0 and gpu_layers + cpu_layers <= num_layers, f"gpu_layers + cpu_layers must be <= {num_layers}"

    dmap: dict[str, int | str] = {
        "model.visual": "disk",
        "model.language_model.embed_tokens": 0,
        "model.language_model.rotary_emb": 0,
        "model.language_model.layers.0": 0,
        "model.language_model.layers.1.linear_attn": 0,
        "model.language_model.layers.1.mlp": 0,
        "model.language_model.layers.1.attn_hyper_connection": 0,
        "model.language_model.layers.1.mlp_hyper_connection": 0,
        "model.language_model.layers.1.ple.ple_embedding": "cpu",
        "model.language_model.layers.1.ple.key_proj": 0,
        "model.language_model.layers.1.ple.value_proj": 0,
        "model.language_model.layers.1.ple.norm_key": 0,
        "model.language_model.layers.1.ple.norm_query": 0,
        "model.language_model.layers.1.ple.norm_conv": 0,
        "model.language_model.layers.1.ple.conv1d": 0,
    }

    for idx in range(2, num_layers):
        target: int | str = 0 if idx < gpu_layers else ("cpu" if idx < gpu_layers + cpu_layers else "disk")
        dmap[f"model.language_model.layers.{idx}"] = target

    tail_dev: int | str = 0 if gpu_layers == num_layers else ("cpu" if gpu_layers + cpu_layers == num_layers else "disk")
    dmap["model.language_model.hyper_connection_mixer"] = tail_dev
    dmap["lm_head"] = tail_dev
    return dmap


def compute_hnet_cosine_boundary_score(hidden_mean: torch.Tensor) -> torch.Tensor:
    """
    Compute unsupervised H-Net boundary surprisal p_t = (1 - cos(h_t, h_{t-1})) / 2 in [0, 1].
    """
    normed = F.normalize(hidden_mean.float(), dim=-1)
    cos_sim = (normed[:, 1:] * normed[:, :-1]).sum(dim=-1)
    p_tail = ((1.0 - cos_sim) / 2.0).clamp(0.0, 1.0)
    return F.pad(p_tail, (1, 0), value=1.0)


def make_sparse_lookup_mask(
    mode: str,
    p_hnet: torch.Tensor,
    alpha_mean: torch.Tensor,
    valid_mask: torch.Tensor,
    seed: int = 42,
) -> torch.Tensor:
    """
    Build a boolean lookup mask over valid tokens for each causal Engram sparsity mode.
    """
    batch_size, seq_len = p_hnet.shape
    device = p_hnet.device

    if mode == "on":
        return valid_mask.bool()
    if mode == "off":
        return torch.zeros((batch_size, seq_len), device=device, dtype=torch.bool)
    if mode == "fixed_stride_25":
        stride_mask = (torch.arange(seq_len, device=device) % 4) == 0
        return stride_mask.unsqueeze(0).expand(batch_size, -1) & valid_mask.bool()

    assert mode in ("hnet_top25", "hnet_top50", "gate_oracle_top25", "circular_shift_25"), f"unknown mode: {mode}"
    keep_frac = 0.50 if mode == "hnet_top50" else 0.25
    scores = alpha_mean if mode == "gate_oracle_top25" else p_hnet
    mask = torch.zeros((batch_size, seq_len), device=device, dtype=torch.bool)
    gen = torch.Generator(device="cpu").manual_seed(seed)

    for row_idx in range(batch_size):
        valid_pos = torch.nonzero(valid_mask[row_idx].bool(), as_tuple=False).squeeze(-1)
        n_valid = int(valid_pos.numel())
        if n_valid == 0:
            continue
        k = max(1, int(round(n_valid * keep_frac)))
        top_local = torch.topk(scores[row_idx, valid_pos], k=k, largest=True).indices
        row_sel = torch.zeros(n_valid, device=device, dtype=torch.bool)
        row_sel[top_local] = True
        if mode == "circular_shift_25" and n_valid > 1:
            shift = int(torch.randint(1, n_valid, (1,), generator=gen).item())
            row_sel = torch.roll(row_sel, shifts=shift, dims=0)
        mask[row_idx, valid_pos] = row_sel
    return mask


class Qwen4EngramController:
    """
    Non-invasive wrapper around official `layers[1].ple` enabling live gate logging and
    zero-shot causal ablation / sparse boundary lookup masking.
    """

    def __init__(self, model: Qwen4MoeForConditionalGeneration) -> None:
        """
        Attach to `model.model.language_model.layers[1].ple`.
        """
        self.ple = model.model.language_model.layers[1].ple
        self._orig_forward = self.ple.forward
        self.mode = "on"
        self.record = False
        self.seed = 42
        self.records: list[dict] = []
        self.ple.forward = self._wrapped_forward

    def reset_records(self) -> None:
        """
        Clear accumulated token-level gate and boundary diagnostics.
        """
        self.records.clear()

    def _compute_signed_gate(
        self,
        embeddings: torch.Tensor,
        query_normed: torch.Tensor,
    ) -> torch.Tensor:
        """
        Compute official Qwen4 4-stream signed-sqrt sigmoid context gate.
        """
        ple = self.ple
        key_normed = ple.norm_key(ple.key_proj(embeddings)).unflatten(-1, (ple.hc_count, ple.hidden_size))
        gate = (key_normed * query_normed).sum(dim=-1, keepdim=True) / math.sqrt(ple.hidden_size)
        gate = gate.abs().clamp_min(QWEN4_GATE_EPS).sqrt() * gate.sign()
        return torch.sigmoid(gate)

    def _finish_ple_output(
        self,
        gated_value: torch.Tensor,
        cache,
        conv_mask: torch.Tensor | None,
        kwargs: dict,
    ) -> torch.Tensor:
        """
        Apply official Qwen4 PLE ConvNorm, padding mask, and dilated depthwise ShortConv.
        """
        ple = self.ple
        gated_value_normed = ple.norm_conv(gated_value.flatten(-2))
        gated_value_flat = gated_value.flatten(-2)
        if conv_mask is not None:
            gated_value_flat = apply_mask_to_padding_states(gated_value_flat, conv_mask)
            gated_value_normed = apply_mask_to_padding_states(gated_value_normed, conv_mask)
        return gated_value_flat + ple._short_conv(gated_value_normed, cache, **kwargs)

    def _log_batch(
        self,
        input_ids: torch.Tensor,
        valid_mask: torch.Tensor,
        alpha: torch.Tensor,
        alpha_mean: torch.Tensor,
        p_hnet: torch.Tensor,
        lookup_mask: torch.Tensor,
        output: torch.Tensor,
        hidden_states: torch.Tensor,
    ) -> None:
        """
        Append CPU numpy diagnostics for the current batch.
        """
        out_norm = output.float().norm(dim=-1)
        hid_norm = hidden_states.float().norm(dim=-1).clamp_min(EPS)
        self.records.append({
            "input_ids": input_ids.detach().cpu().numpy(),
            "valid_mask": valid_mask.detach().cpu().numpy(),
            "alpha_streams": alpha.squeeze(-1).detach().float().cpu().numpy(),
            "alpha_mean": alpha_mean.detach().float().cpu().numpy(),
            "p_hnet": p_hnet.detach().float().cpu().numpy(),
            "lookup_mask": lookup_mask.detach().cpu().numpy(),
            "norm_ratio": (out_norm / hid_norm).detach().cpu().numpy(),
        })

    def _wrapped_forward(
        self,
        hidden_states: torch.Tensor,
        input_ids: torch.Tensor,
        cache,
        conv_mask: torch.Tensor | None = None,
        **kwargs,
    ) -> torch.Tensor:
        """
        Execute official Qwen4 PLE math with optional logging and sparse lookup masking.
        """
        ple = self.ple
        valid_mask = (
            conv_mask.bool()
            if conv_mask is not None
            else torch.ones(input_ids.shape, device=hidden_states.device, dtype=torch.bool)
        )

        h0_mean = hidden_states.unflatten(-1, (ple.hc_count, ple.hidden_size)).mean(dim=-2)
        p_hnet = compute_hnet_cosine_boundary_score(h0_mean)
        ple_dev = ple.ple_embedding.ngram_embedding.weight.device
        embeddings = ple.ple_embedding(input_ids.to(ple_dev), cache, **kwargs).to(hidden_states.device)
        query_normed = ple.norm_query(hidden_states).unflatten(-1, (ple.hc_count, ple.hidden_size))
        alpha = self._compute_signed_gate(embeddings, query_normed)
        alpha_mean = alpha.squeeze(-1).mean(dim=-1)

        if self.mode == "off":
            output = torch.zeros_like(hidden_states)
            lookup_mask = torch.zeros(input_ids.shape, device=hidden_states.device, dtype=torch.bool)
        else:
            lookup_mask = make_sparse_lookup_mask(self.mode, p_hnet, alpha_mean, valid_mask, seed=self.seed)
            if self.mode == "on":
                gated_value = alpha * ple.value_proj(embeddings).unsqueeze(-2)
            else:
                masked_embs = embeddings * lookup_mask.unsqueeze(-1).to(embeddings.dtype)
                alpha_m = self._compute_signed_gate(masked_embs, query_normed)
                gated_value = alpha_m * ple.value_proj(masked_embs).unsqueeze(-2)
                gated_value = gated_value * lookup_mask.unsqueeze(-1).unsqueeze(-1).to(gated_value.dtype)
            output = self._finish_ple_output(gated_value, cache, conv_mask, kwargs)

        if self.record:
            self._log_batch(input_ids, valid_mask, alpha, alpha_mean, p_hnet, lookup_mask, output, hidden_states)
        return output


class LayerTapCollector:
    """
    Lightweight forward hooks capturing BOS-excluded mean-pooled 2048-dim states across all
    40 Qwen4 layers without storing full sequence hidden tensors in VRAM.
    """

    def __init__(self, model: Qwen4MoeForConditionalGeneration) -> None:
        """
        Register hooks on embed_tokens, every decoder layer, and hyper_connection_mixer.
        """
        self.lm = model.model.language_model
        self.hc_count = model.config.text_config.hc_count
        self.hidden_size = model.config.text_config.hidden_size
        self.attention_mask: torch.Tensor | None = None
        self.enabled = False
        self.current_batch: list[np.ndarray] = []
        self._handles = []

    def _capture(self, tensor: torch.Tensor) -> None:
        """
        Record one pooled layer array when layer tapping is active.
        """
        if self.enabled:
            self.current_batch.append(self._pool(tensor))

    def _pool(self, tensor: torch.Tensor) -> np.ndarray:
        """
        Pool sequence positions skipping index 0 (BOS/sink exclusion) and collapse HC streams.
        """
        assert self.attention_mask is not None, "attention_mask must be set before forward"
        x = tensor.detach().float()
        if x.shape[-1] == self.hc_count * self.hidden_size:
            x = x.unflatten(-1, (self.hc_count, self.hidden_size)).mean(dim=-2)

        mask = self.attention_mask.to(x.device).float()
        if mask.shape[1] > 1:
            no_bos = mask.clone()
            no_bos[:, 0] = 0.0
            use_mask = torch.where(no_bos.sum(dim=1, keepdim=True) > 0, no_bos, mask)
        else:
            use_mask = mask

        denom = use_mask.sum(dim=1, keepdim=True).clamp_min(1.0)
        return ((x * use_mask.unsqueeze(-1)).sum(dim=1) / denom).cpu().numpy()

    def attach(self) -> None:
        """
        Attach hooks capturing Layer 0 (embed) through Layer 40 (post-mixer).
        """
        self.detach()
        self._handles.append(self.lm.embed_tokens.register_forward_hook(lambda _m, _i, out: self._capture(out)))
        for layer in self.lm.layers:
            self._handles.append(layer.register_forward_hook(lambda _m, _i, out: self._capture(out)))
        self._handles.append(
            self.lm.hyper_connection_mixer.register_forward_hook(lambda _m, _i, out: self._capture(out))
        )

    def detach(self) -> None:
        """
        Remove all active forward hooks.
        """
        for handle in self._handles:
            handle.remove()
        self._handles.clear()


def pin_engram_lut_on_cpu(model: Qwen4MoeForConditionalGeneration) -> None:
    """
    Keep `layers[1].ple.ple_embedding` (including the 20.5B FP8Embedding table and hash buffers)
    permanently materialized in CPU RAM so accelerate never copies it onto GPU 0.
    """
    from accelerate.hooks import remove_hook_from_module

    pe = model.model.language_model.layers[1].ple.ple_embedding
    for mod in (pe, pe.ngram_embedding):
        if hasattr(mod, "_hf_hook"):
            hook = mod._hf_hook
            wmap = getattr(hook, "weights_map", None)
            saved = {}
            if wmap is not None:
                for name, _ in mod.named_parameters(recurse=False):
                    if name in wmap:
                        saved[name] = wmap[name].to("cpu")
            hook.execution_device = torch.device("cpu")
            remove_hook_from_module(mod)
            for name, tensor in saved.items():
                setattr(mod, name, torch.nn.Parameter(tensor, requires_grad=False))
    pe.to("cpu")
    for name, param in pe.ngram_embedding.named_parameters(recurse=False):
        assert param.device.type == "cpu", f"expected Engram LUT {name} on cpu, got {param.device}"


def load_qwen4(model_id: str, offload_dir: Path, gpu_layers: int, cpu_layers: int):
    """
    Load official Qwen4-35B-A3B-FP8 with CPU-resident 20.5B Engram LUT and explicit device_map.
    """
    # Optional transformers main model class installed in .venvs/qwen4.
    from transformers.models.qwen4_moe import Qwen4MoeForConditionalGeneration  # noqa: PLC0415

    offload_dir.mkdir(parents=True, exist_ok=True)
    tokenizer = AutoTokenizer.from_pretrained(model_id, subfolder="tokenizer-compat")
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    dmap = build_qwen4_device_map(gpu_layers=gpu_layers, cpu_layers=cpu_layers)
    model = Qwen4MoeForConditionalGeneration.from_pretrained(
        model_id,
        device_map=dmap,
        offload_folder=str(offload_dir),
        offload_buffers=True,
        low_cpu_mem_usage=True,
        use_kernels=False,
    )
    pin_engram_lut_on_cpu(model)
    model.eval()
    return model, tokenizer


def accumulate_batch_bpb(
    logits: torch.Tensor,
    input_ids: torch.Tensor,
    attn_mask: torch.Tensor,
    tokenizer,
) -> tuple[float, int, int]:
    """
    Compute summed cross-entropy nats, predicted token count, and UTF-8 byte total row by row
    to avoid materializing a multi-gigabyte FP32 logits copy on 24 GB GPUs.
    """
    nll_nats, n_tokens, n_bytes = 0.0, 0, 0
    for row_idx in range(logits.shape[0]):
        row_mask = attn_mask[row_idx, 1:].to(logits.device).bool()
        if not row_mask.any():
            continue
        row_targets = input_ids[row_idx, 1:].to(logits.device)[row_mask]
        row_logits = logits[row_idx, :-1, :][row_mask].float()
        nll_nats += float(F.cross_entropy(row_logits, row_targets, reduction="sum").item())
        n_tokens += int(row_targets.numel())
        n_bytes += max(len(tokenizer.decode(row_targets.cpu().tolist()).encode("utf-8")), 1)
    return nll_nats, n_tokens, n_bytes


def run_forward_collect_layers(
    model: Qwen4MoeForConditionalGeneration,
    tokenizer,
    tap: LayerTapCollector,
    texts: list[str],
    batch_size: int,
    max_length: int,
    compute_loss: bool = False,
) -> tuple[list[np.ndarray], dict[str, float]]:
    """
    Run Qwen4 forward passes over texts, returning pooled layer arrays and optional BPB metrics.
    """
    per_layer: list[list[np.ndarray]] = []
    total_nats, total_toks, total_bytes = 0.0, 0, 0

    for start in range(0, len(texts), batch_size):
        chunk = texts[start : start + batch_size]
        batch = tokenizer(chunk, return_tensors="pt", padding=True, truncation=True, max_length=max_length)
        input_ids = batch["input_ids"].to(0)
        attn_mask = batch["attention_mask"].to(0)
        tap.attention_mask = attn_mask
        tap.current_batch = []
        tap.enabled = True

        with torch.no_grad():
            if compute_loss:
                out = model(input_ids=input_ids, attention_mask=attn_mask, use_cache=False)
                b_nats, b_toks, b_bytes = accumulate_batch_bpb(out.logits, input_ids, attn_mask, tokenizer)
                total_nats += b_nats
                total_toks += b_toks
                total_bytes += b_bytes
            else:
                model.model.language_model(input_ids=input_ids, attention_mask=attn_mask, use_cache=False)
        tap.enabled = False

        if not per_layer:
            per_layer = [[] for _ in tap.current_batch]
        for idx, arr in enumerate(tap.current_batch):
            per_layer[idx].append(arr)

    layers = [np.concatenate(chunks, axis=0) for chunks in per_layer]
    lm_stats = {}
    if compute_loss and total_toks > 0:
        lm_stats = {
            "nll_nats_per_tok": total_nats / total_toks,
            "bpb": (total_nats / math.log(2.0)) / max(total_bytes, 1),
            "pred_tokens": total_toks,
            "utf8_bytes": total_bytes,
        }
    return layers, lm_stats


def prepare_popqa_inputs(popqa_rows: list[dict], tokenizer) -> tuple[list[str], list[int], list[int]]:
    """
    Format PopQA question-answer strings alongside prompt token lengths and Wikipedia `s_pop`.
    """
    full_texts, prompt_lens, spops = [], [], []
    for row in popqa_rows:
        answers = json.loads(row["possible_answers"]) if isinstance(row["possible_answers"], str) else row["possible_answers"]
        prompt = f"Question: {row['question']}\nAnswer:"
        full_texts.append(f"{prompt} {answers[0]}")
        prompt_lens.append(len(tokenizer(prompt, add_special_tokens=True)["input_ids"]))
        spops.append(int(row["s_pop"]))
    return full_texts, prompt_lens, spops


def eval_popqa_answer_nll(
    model: Qwen4MoeForConditionalGeneration,
    tokenizer,
    controller: Qwen4EngramController,
    popqa_rows: list[dict],
    mode: str,
    batch_size: int,
) -> dict:
    """
    Measure exact gold-answer BPB and Layer-2 Engram gates on PopQA stratified by `s_pop`.
    """
    controller.mode = mode
    controller.reset_records()
    controller.record = True
    full_texts, prompt_lens, spops = prepare_popqa_inputs(popqa_rows, tokenizer)

    per_bpb, per_q_gate, per_a_gate, per_q_keep, per_a_keep = [], [], [], [], []
    for start in range(0, len(full_texts), batch_size):
        chunk = full_texts[start : start + batch_size]
        p_lens = prompt_lens[start : start + batch_size]
        batch = tokenizer(chunk, return_tensors="pt", padding=True, truncation=True, max_length=128)
        input_ids = batch["input_ids"].to(0)
        attn_mask = batch["attention_mask"].to(0)

        with torch.no_grad():
            out = model(input_ids=input_ids, attention_mask=attn_mask, use_cache=False)
            logits = out.logits[:, :-1, :].float()
            targets = input_ids[:, 1:].to(logits.device)
            mask = attn_mask[:, 1:].to(logits.device).bool()
            losses = F.cross_entropy(logits.reshape(-1, logits.shape[-1]), targets.reshape(-1), reduction="none").view_as(targets)

        rec = controller.records[-1]
        for idx in range(len(chunk)):
            ans_mask = mask[idx].clone()
            ans_mask[: max(p_lens[idx] - 1, 0)] = False
            if ans_mask.any():
                ans_bytes = max(len(tokenizer.decode(targets[idx][ans_mask].cpu().tolist()).encode("utf-8")), 1)
                per_bpb.append((float(losses[idx][ans_mask].sum().item()) / math.log(2.0)) / ans_bytes)
            else:
                per_bpb.append(float("nan"))

            valid = rec["valid_mask"][idx].astype(bool)
            q_end = min(p_lens[idx], len(valid))
            q_keep, a_keep = rec["lookup_mask"][idx][:q_end][valid[:q_end]], rec["lookup_mask"][idx][q_end:][valid[q_end:]]
            per_q_keep.append(float(q_keep.mean()) if len(q_keep) else float("nan"))
            per_a_keep.append(float(a_keep.mean()) if len(a_keep) else float("nan"))
            if mode == "on":
                alpha = rec["alpha_mean"][idx]
                q_vals, a_vals = alpha[:q_end][valid[:q_end]], alpha[q_end:][valid[q_end:]]
                per_q_gate.append(float(q_vals.mean()) if len(q_vals) else float("nan"))
                per_a_gate.append(float(a_vals.mean()) if len(a_vals) else float("nan"))

    controller.record = False
    return aggregate_popqa_stratified(mode, per_bpb, spops, per_q_gate, per_a_gate, per_q_keep, per_a_keep)


def aggregate_popqa_stratified(
    mode: str,
    per_bpb: list[float],
    spops: list[int],
    per_q_gate: list[float],
    per_a_gate: list[float],
    per_q_keep: list[float],
    per_a_keep: list[float],
) -> dict:
    """
    Stratify PopQA answer BPB, medians, lookup rates, and gate averages into rare vs popular halves.
    """
    bpb_arr = np.array(per_bpb, dtype=np.float64)
    spop_arr = np.array(spops, dtype=np.float64)
    median_pop = float(np.median(spop_arr))
    rare_idx = spop_arr <= median_pop
    pop_idx = spop_arr > median_pop

    result: dict = {
        "mode": mode,
        "median_s_pop": median_pop,
        "all_answer_bpb": float(np.nanmean(bpb_arr)),
        "rare_answer_bpb": float(np.nanmean(bpb_arr[rare_idx])),
        "popular_answer_bpb": float(np.nanmean(bpb_arr[pop_idx])),
        "all_answer_bpb_median": float(np.nanmedian(bpb_arr)),
        "rare_answer_bpb_median": float(np.nanmedian(bpb_arr[rare_idx])),
        "popular_answer_bpb_median": float(np.nanmedian(bpb_arr[pop_idx])),
        "question_lookup_rate": float(np.nanmean(per_q_keep)),
        "answer_lookup_rate": float(np.nanmean(per_a_keep)),
    }
    if per_q_gate:
        q_arr = np.array(per_q_gate, dtype=np.float64)
        a_arr = np.array(per_a_gate, dtype=np.float64)
        result["rare_question_gate"] = float(np.nanmean(q_arr[rare_idx]))
        result["popular_question_gate"] = float(np.nanmean(q_arr[pop_idx]))
        result["rare_answer_gate"] = float(np.nanmean(a_arr[rare_idx]))
        result["popular_answer_gate"] = float(np.nanmean(a_arr[pop_idx]))
    return result


def collect_gate_arrays(
    controller: Qwen4EngramController,
    tokenizer,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, list[tuple[float, float, str]]]:
    """
    Flatten valid non-BOS token gate arrays and sample decoded token examples.
    """
    alphas, phnets, ratios, streams = [], [], [], []
    examples: list[tuple[float, float, str]] = []

    for rec in controller.records:
        valid = rec["valid_mask"].astype(bool)
        for b in range(valid.shape[0]):
            pos_mask = valid[b].copy()
            pos_mask[0] = False
            if not pos_mask.any():
                continue
            a = rec["alpha_mean"][b][pos_mask]
            p = rec["p_hnet"][b][pos_mask]
            alphas.append(a)
            phnets.append(p)
            ratios.append(rec["norm_ratio"][b][pos_mask])
            streams.append(rec["alpha_streams"][b][pos_mask])
            if len(examples) < 1500:
                ids = rec["input_ids"][b][pos_mask]
                for tok_id, av, pv in zip(ids[:64], a[:64], p[:64]):
                    examples.append((float(av), float(pv), tokenizer.decode([int(tok_id)])))

    return (
        np.concatenate(alphas),
        np.concatenate(phnets),
        np.concatenate(ratios),
        np.concatenate(streams, axis=0),
        examples,
    )


def summarize_gate_anatomy(controller: Qwen4EngramController, tokenizer) -> dict:
    """
    Aggregate recorded Layer-2 Engram gates, H-Net boundary correlation, and token examples.
    """
    all_a, all_p, all_r, all_s, examples = collect_gate_arrays(controller, tokenizer)
    pearson = float(np.corrcoef(all_a, all_p)[0, 1])
    rank_a = np.argsort(np.argsort(all_a)).astype(np.float64)
    rank_p = np.argsort(np.argsort(all_p)).astype(np.float64)
    spearman = float(np.corrcoef(rank_a, rank_p)[0, 1])

    edges = np.quantile(all_p, np.linspace(0.0, 1.0, 11))
    binned_p, binned_a = [], []
    for idx in range(10):
        in_bin = (all_p >= edges[idx]) & (all_p <= edges[idx + 1] if idx == 9 else all_p < edges[idx + 1])
        if in_bin.any():
            binned_p.append(float(all_p[in_bin].mean()))
            binned_a.append(float(all_a[in_bin].mean()))

    hist_counts, hist_edges = np.histogram(all_a, bins=30, range=(0.0, 0.12))
    examples.sort(key=lambda item: item[0])

    return {
        "num_tokens": int(len(all_a)),
        "gate_mean": float(all_a.mean()),
        "gate_std": float(all_a.std()),
        "gate_quantiles": {str(q): float(np.quantile(all_a, q)) for q in (0.1, 0.25, 0.5, 0.75, 0.9)},
        "stream_gate_means": [float(x) for x in all_s.mean(axis=0)],
        "ple_to_hidden_norm_ratio_mean": float(all_r.mean()),
        "pearson_gate_vs_hnet": pearson,
        "spearman_gate_vs_hnet": spearman,
        "decile_hnet_p": binned_p,
        "decile_qwen4_gate": binned_a,
        "gate_hist_counts": [int(x) for x in hist_counts],
        "gate_hist_edges": [float(x) for x in hist_edges],
        "lowest_gate_tokens": [{"gate": g, "p_hnet": p, "token": t} for g, p, t in examples[:15]],
        "highest_gate_tokens": [{"gate": g, "p_hnet": p, "token": t} for g, p, t in examples[-15:]],
    }


def compute_depth_geometry(real_layers: list[np.ndarray], shuf_layers: list[np.ndarray] | None = None) -> list[dict]:
    """
    Compute TwoNN ID (real and optional shuffled), Effective Rank, and Anisotropy per layer.
    """
    num_layers = len(real_layers) - 1
    out = []
    for idx, mat in enumerate(real_layers):
        rec = {
            "layer": idx,
            "norm_depth": idx / max(num_layers, 1),
            "twonn_id_real": twonn_intrinsic_dimension(mat),
            "effective_rank": effective_rank(mat),
            "anisotropy": anisotropy_score(mat),
        }
        if shuf_layers is not None:
            rec["twonn_id_shuffled"] = twonn_intrinsic_dimension(shuf_layers[idx])
        out.append(rec)
    return out


def compute_layer_drift(layers_ref: list[np.ndarray], layers_alt: list[np.ndarray]) -> list[float]:
    """
    Compute mean-centered cosine drift (1 - cos) between an ablated mode and full Engram ON.
    """
    drifts = []
    for ref, alt in zip(layers_ref, layers_alt):
        u_ref = center_and_normalize(ref)
        u_alt = center_and_normalize(alt)
        drifts.append(1.0 - float(np.mean(np.sum(u_ref * u_alt, axis=1))))
    return drifts


def compute_pair_probes(s1_layers: list[np.ndarray], s2_layers: list[np.ndarray], labels: np.ndarray) -> list[dict]:
    """
    Compute 5-fold PAWS/WiC linear probe accuracy and V-info gain over Layer 0 across depth.
    """
    pair_mats = [np.concatenate([np.abs(u - v), u * v], axis=1) for u, v in zip(s1_layers, s2_layers)]
    baseline = pair_mats[0]
    splits = list(StratifiedKFold(n_splits=5, shuffle=True, random_state=42).split(baseline, labels))
    base_cache = cross_val_logistic_metrics(baseline, labels, splits)
    num_layers = len(pair_mats) - 1

    keep = sorted({0, 1, 2, num_layers} | set(range(0, len(pair_mats), 2)))
    records = []
    for idx in keep:
        scores = linear_probe_with_baseline_gain(pair_mats[idx], baseline, labels, baseline_cache=base_cache)
        scores["layer"] = idx
        scores["norm_depth"] = idx / max(num_layers, 1)
        records.append(scores)
    return records


def audit_language_modeling_and_popqa(
    model: Qwen4MoeForConditionalGeneration,
    tokenizer,
    controller: Qwen4EngramController,
    tap: LayerTapCollector,
    fw_texts: list[str],
    popqa_rows: list[dict],
    batch_size: int,
) -> tuple[dict, dict, dict]:
    """
    Run all seven causal Engram sparsity modes on FineWeb-Edu BPB and PopQA answer BPB.
    """
    fineweb_bpb: dict[str, dict] = {}
    gate_anatomy: dict = {}
    for mode in ABLATION_MODES:
        t0 = time.time()
        controller.mode = mode
        controller.reset_records()
        controller.record = mode == "on"
        _, stats = run_forward_collect_layers(model, tokenizer, tap, fw_texts, batch_size, 160, compute_loss=True)
        fineweb_bpb[mode] = stats
        if mode == "on":
            gate_anatomy = summarize_gate_anatomy(controller, tokenizer)
        controller.record = False
        print(f"[qwen4] FineWeb-Edu mode={mode:18s} | BPB={stats['bpb']:.4f} | {time.time()-t0:.1f}s", flush=True)

    popqa_res: dict[str, dict] = {}
    for mode in ABLATION_MODES:
        t0 = time.time()
        popqa_res[mode] = eval_popqa_answer_nll(model, tokenizer, controller, popqa_rows, mode, batch_size)
        print(
            f"[qwen4] PopQA       mode={mode:18s} | rare={popqa_res[mode]['rare_answer_bpb']:.4f} | "
            f"pop={popqa_res[mode]['popular_answer_bpb']:.4f} | {time.time()-t0:.1f}s",
            flush=True,
        )
    return fineweb_bpb, gate_anatomy, popqa_res


def audit_geometry_and_perturbations(
    model: Qwen4MoeForConditionalGeneration,
    tokenizer,
    controller: Qwen4EngramController,
    tap: LayerTapCollector,
    noisy_rows: list[dict],
    batch_size: int,
) -> tuple[dict, dict, dict, dict]:
    """
    Audit 40-layer depth geometry, layer-wise drift, and 5-corruption Noisy HellaSwag stability.
    """
    clean_texts = [row["ctx_clean"] for row in noisy_rows]
    rng = random.Random(42)
    shuf_texts = [shuffle_words(t, rng) for t in clean_texts]

    controller.mode = "on"
    controller.record = False
    shuf_layers_on, _ = run_forward_collect_layers(model, tokenizer, tap, shuf_texts, batch_size, 128)

    depth_geom, drifts, clean_layers = {}, {}, {}
    for mode in REPRESENTATION_MODES:
        t0 = time.time()
        controller.mode = mode
        layers_m, _ = run_forward_collect_layers(model, tokenizer, tap, clean_texts, batch_size, 128)
        clean_layers[mode] = layers_m
        depth_geom[mode] = compute_depth_geometry(layers_m, shuf_layers_on if mode == "on" else None)
        if mode != "on":
            drifts[mode] = compute_layer_drift(clean_layers["on"], layers_m)
        print(f"[qwen4] Depth geom  mode={mode:18s} | {time.time()-t0:.1f}s", flush=True)

    pert_gate_shift, pert_inv = {}, {}
    for mode in PROBE_MODES:
        t0 = time.time()
        controller.mode = mode
        pert_layers = {}
        for pmode in PERTURBATION_MODES:
            controller.reset_records()
            controller.record = mode == "on"
            pert_layers[pmode], _ = run_forward_collect_layers(
                model, tokenizer, tap, [row["perturbations"][pmode] for row in noisy_rows], batch_size, 160
            )
            if mode == "on":
                summary = summarize_gate_anatomy(controller, tokenizer)
                pert_gate_shift[pmode] = {
                    "gate_mean": summary["gate_mean"],
                    "gate_std": summary["gate_std"],
                    "norm_ratio": summary["ple_to_hidden_norm_ratio_mean"],
                    "pearson_gate_vs_hnet": summary["pearson_gate_vs_hnet"],
                }
            controller.record = False
        pert_inv[mode] = score_perturbation_curves(clean_layers[mode], pert_layers)
        print(f"[qwen4] Noisy HS    mode={mode:18s} | {time.time()-t0:.1f}s", flush=True)

    return depth_geom, drifts, pert_gate_shift, pert_inv


def score_perturbation_curves(
    clean_ref: list[np.ndarray],
    pert_layers: dict[str, list[np.ndarray]],
) -> list[dict]:
    """
    Compute layer-wise clean-vs-perturbed mean-centered cosine similarity across all 5 corruptions.
    """
    num_layers = len(clean_ref) - 1
    rows = []
    for idx, clean_mat in enumerate(clean_ref):
        c_unit = center_and_normalize(clean_mat)
        rec: dict[str, float | int] = {"layer": idx, "norm_depth": idx / max(num_layers, 1)}
        scores = []
        for pmode in PERTURBATION_MODES:
            p_unit = center_and_normalize(pert_layers[pmode][idx])
            sim = float(np.mean(np.sum(c_unit * p_unit, axis=1)))
            rec[f"cos_{pmode}"] = sim
            scores.append(sim)
        rec["cos_mean"] = float(np.mean(scores))
        rows.append(rec)
    return rows


def audit_paws_and_wic(
    model: Qwen4MoeForConditionalGeneration,
    tokenizer,
    controller: Qwen4EngramController,
    tap: LayerTapCollector,
    paws_rows: list[dict],
    wic_rows: list[dict],
    batch_size: int,
) -> tuple[dict, dict]:
    """
    Run PAWS and WiC layer-wise linear probing under Engram ON, OFF, and H-Net Top-25%.
    """
    paws_res, wic_res = {}, {}
    paws_labels = np.array([int(r["label"]) for r in paws_rows], dtype=np.int64)
    wic_labels = np.array([int(r["label"]) for r in wic_rows], dtype=np.int64)
    for mode in PROBE_MODES:
        t0 = time.time()
        controller.mode = mode
        p1, _ = run_forward_collect_layers(model, tokenizer, tap, [r["sentence1"] for r in paws_rows], batch_size, 128)
        p2, _ = run_forward_collect_layers(model, tokenizer, tap, [r["sentence2"] for r in paws_rows], batch_size, 128)
        paws_res[mode] = compute_pair_probes(p1, p2, paws_labels)

        w1, _ = run_forward_collect_layers(model, tokenizer, tap, [r["sentence1"] for r in wic_rows], batch_size, 128)
        w2, _ = run_forward_collect_layers(model, tokenizer, tap, [r["sentence2"] for r in wic_rows], batch_size, 128)
        wic_res[mode] = compute_pair_probes(w1, w2, wic_labels)
        print(f"[qwen4] PAWS + WiC  mode={mode:18s} | {time.time()-t0:.1f}s", flush=True)
    return paws_res, wic_res


def parse_args() -> argparse.Namespace:
    """
    Parse command-line options for the official Qwen4 Engram audit.
    """
    parser = argparse.ArgumentParser(description="Audit official Qwen4-35B-A3B-FP8 Layer-2 Engram table.")
    parser.add_argument("--model-id", default="Qwen/Qwen4-35B-A3B-FP8")
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--offload-dir", type=Path, default=Path("/content/offload"))
    parser.add_argument("--gpu-layers", type=int, default=18)
    parser.add_argument("--cpu-layers", type=int, default=22)
    parser.add_argument("--lm-docs", type=int, default=32)
    parser.add_argument("--popqa-rows", type=int, default=80)
    parser.add_argument("--diag-rows", type=int, default=64)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--smoke-only", action="store_true")
    return parser.parse_args()


def run_smoke_check(
    model: Qwen4MoeForConditionalGeneration,
    tokenizer,
    controller: Qwen4EngramController,
    tap: LayerTapCollector,
) -> None:
    """
    Execute a two-sentence live forward pass printing BPB, gate mean, and H-Net correlation.
    """
    t0 = time.time()
    controller.mode, controller.record = "on", True
    controller.reset_records()
    smoke_layers, smoke_lm = run_forward_collect_layers(
        model,
        tokenizer,
        tap,
        [
            "She accidentally spilled the beans before the surprise party started.",
            "George Rankin was an Australian politician.",
        ],
        batch_size=2,
        max_length=64,
        compute_loss=True,
    )
    smoke_gate = summarize_gate_anatomy(controller, tokenizer)
    controller.record = False
    print(
        f"[qwen4] Smoke OK in {time.time()-t0:.2f}s | layers={len(smoke_layers)} | BPB={smoke_lm['bpb']:.4f} | "
        f"gate_mean={smoke_gate['gate_mean']:.4f} | r(gate,p_hnet)={smoke_gate['pearson_gate_vs_hnet']:.3f}",
        flush=True,
    )


def main() -> None:
    """
    Execute the official Qwen4-35B-A3B-FP8 Engram gate, BPB, PopQA, and representation audit.
    """
    args = parse_args()
    t_start = time.time()

    print(f"[qwen4] Loading {args.model_id} (gpu_layers={args.gpu_layers}, cpu_layers={args.cpu_layers})...", flush=True)
    model, tokenizer = load_qwen4(args.model_id, args.offload_dir, args.gpu_layers, args.cpu_layers)
    controller = Qwen4EngramController(model)
    tap = LayerTapCollector(model)
    tap.attach()
    print(f"[qwen4] Loaded in {time.time()-t_start:.1f}s | GPU VRAM={torch.cuda.memory_allocated()/1e9:.2f} GB", flush=True)

    run_smoke_check(model, tokenizer, controller, tap)
    if args.smoke_only:
        return

    fw_texts = [row["text"][:1200] for row in read_jsonl(args.data_dir / "fineweb_edu_stream.jsonl", args.lm_docs)]
    popqa_rows = read_jsonl(args.data_dir / "popqa_test.jsonl", args.popqa_rows)
    noisy_rows = read_jsonl(args.data_dir / "noisy_hellaswag_val.jsonl", args.diag_rows)
    paws_rows = read_jsonl(args.data_dir / "paws_val.jsonl", args.diag_rows)
    wic_rows = read_jsonl(args.data_dir / "wic_val.jsonl", args.diag_rows)

    fineweb_bpb, gate_anatomy, popqa_res = audit_language_modeling_and_popqa(
        model, tokenizer, controller, tap, fw_texts, popqa_rows, args.batch_size
    )
    depth_geom, drifts, pert_gate_shift, pert_inv = audit_geometry_and_perturbations(
        model, tokenizer, controller, tap, noisy_rows, args.batch_size
    )
    paws_res, wic_res = audit_paws_and_wic(model, tokenizer, controller, tap, paws_rows, wic_rows, args.batch_size)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    tc = model.config.text_config
    engram_cfg = {k: getattr(tc, k) for k in ("ple_layer_ids", "ngram_size", "heads_per_ngram", "ngram_vocab_size_base", "ple_embed_dim", "hc_count", "num_hidden_layers")}
    payload = {
        "model_id": args.model_id,
        "engram_config": engram_cfg,
        "fineweb_gate_anatomy": gate_anatomy,
        "perturbation_gate_shift": pert_gate_shift,
        "fineweb_bpb_by_mode": fineweb_bpb,
        "popqa_by_mode": popqa_res,
        "depth_geometry_by_mode": depth_geom,
        "drift_by_mode": drifts,
        "perturbation_invariance": pert_inv,
        "paws_probes": paws_res,
        "wic_probes": wic_res,
        "elapsed_seconds": time.time() - t_start,
    }
    out_path = args.out_dir / "qwen4_engram_audit.json"
    out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"[qwen4] Wrote complete audit JSON to {out_path} (total {time.time()-t_start:.1f}s)", flush=True)

    tap.detach()
    del model
    gc.collect()
    torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
