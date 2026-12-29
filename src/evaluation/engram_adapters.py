"""
Unified multi-model Engram adapters and H-Net concept-clustering diagnostics.

Supports all four official first-party open-weight Engram / hashed n-gram LLM families
with one shared evaluation interface:
1. `Qwen/Qwen4-35B-A3B-FP8` (40L, Layer-2 20.5B bigram+trigram PLE)
2. `Qwen/Qwen3.8-Flash-Next-FP8` (48L, Layer-2 51.2B bigram+trigram PLE; multi-GPU cluster)
3. `deepseek-ai/DeepSeek-V4.1-Flash` (40L, Layers 1 & 14 196.6B 2-4-gram Engram; multi-GPU cluster)
4. `facebook/blt-1b` & `facebook/blt-7b` (6-order byte hash n-gram tables, n=3..8, 3.07B-3.84B)
"""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoConfig, AutoModelForImageTextToText, AutoTokenizer

from evaluation.audit_qwen4_engram import (
    build_qwen4_device_map,
    compute_hnet_cosine_boundary_score,
    pin_engram_lut_on_cpu,
)
from evaluation.qwen38_stream_loader import load_qwen38_streamed
from evaluation.qwen4_router_ops import (
    ModeSpec,
    forward_fill_chunk,
    hnet_ema_dechunk,
    quantize_engram_rows,
)
from memory.official_hnet import RoutingModule


# UTF-8 byte values treated as SpaceByte chunk boundaries (whitespace and ASCII punctuation).
SPACEBYTE_DELIMS = frozenset(b" \t\n\r.,;:!?()[]{}\"'/-")

# Default BLT RoPE capacity bounds covering 5-shot MMLU-Redux and RACE-High without truncation.
BLT_MIN_ENCODER_ROPE_BYTES = 32768
BLT_MIN_GLOBAL_ROPE_PATCHES = 8192


def input_device(model: nn.Module) -> torch.device:
    """
    Return the primary compute/input device for `model` (safe for multi-GPU Qwen and CPU-LUT BLT).
    """
    if hasattr(model, "get_input_embeddings") and model.get_input_embeddings() is not None:
        return next(model.get_input_embeddings().parameters()).device
    local_enc = getattr(model, "local_encoder", None)
    tok_emb = getattr(local_enc, "tok_embeddings", None)
    if tok_emb is not None and getattr(tok_emb, "weight", None) is not None:
        return tok_emb.weight.device
    for param in model.parameters():
        if param.device.type == "cuda":
            return param.device
    return next(model.parameters()).device


def build_cluster_qwen_device_map(num_layers: int, ple_layer_idx: int = 1, num_gpus: int | None = None) -> dict[str, int | str]:
    """
    Distribute all decoder blocks across available cluster GPUs while pinning the giant
    Engram n-gram table (`ple_embedding`) permanently in host CPU RAM.
    """
    n_gpu = num_gpus if num_gpus is not None else max(torch.cuda.device_count(), 1)
    dmap: dict[str, int | str] = {
        "model.visual": "disk",
        "model.language_model.embed_tokens": 0,
        "model.language_model.rotary_emb": 0,
    }
    for idx in range(num_layers):
        gpu_id = min((idx * n_gpu) // num_layers, n_gpu - 1)
        if idx == ple_layer_idx:
            prefix = f"model.language_model.layers.{idx}"
            dmap[f"{prefix}.linear_attn"] = gpu_id
            dmap[f"{prefix}.mlp"] = gpu_id
            dmap[f"{prefix}.attn_hyper_connection"] = gpu_id
            dmap[f"{prefix}.mlp_hyper_connection"] = gpu_id
            dmap[f"{prefix}.ple.ple_embedding"] = "cpu"
            for child in ("key_proj", "value_proj", "norm_key", "norm_query", "norm_conv", "conv1d"):
                dmap[f"{prefix}.ple.{child}"] = gpu_id
        else:
            dmap[f"model.language_model.layers.{idx}"] = gpu_id

    last_gpu = n_gpu - 1
    dmap["model.language_model.hyper_connection_mixer"] = last_gpu
    dmap["lm_head"] = last_gpu
    return dmap


class _CPULUTForwardHook:
    """
    Moves `input_ids` onto the CPU-pinned Engram LUT device and returns gathered rows on the caller's device.
    """

    _is_cpu_lut_wrapped = True

    def __init__(self, orig_fn) -> None:
        self.orig_fn = orig_fn

    def __call__(self, input_ids: torch.Tensor, *args, **kwargs) -> torch.Tensor:
        out_dev = input_ids.device
        return self.orig_fn(input_ids.to("cpu"), *args, **kwargs).to(out_dev)


def spacebyte_unshifted_utf8_boundary_mask(
    byte_ids: torch.Tensor,
    valid_mask: torch.Tensor,
    byte_offset: int = 4,
) -> torch.Tensor:
    """
    Compute prediction-aligned unshifted SpaceByte boundaries on deduplicated ASCII non-alnum delimiters
    and UTF-8 lead bytes (`>= 0xC0`).
    """
    raw = byte_ids.to(valid_mask.device) - int(byte_offset)
    is_ascii_delim = (raw >= 0) & (
        (raw < ord("0"))
        | ((raw > ord("9")) & (raw < ord("A")))
        | ((raw > ord("Z")) & (raw < ord("a")))
        | ((raw > ord("z")) & (raw < 0x80))
    )
    dedup_ascii = is_ascii_delim.clone()
    if dedup_ascii.shape[1] > 1:
        dedup_ascii[:, 1:] &= ~is_ascii_delim[:, :-1]
    is_utf8_lead = raw >= 0xC0
    is_special = byte_ids.to(valid_mask.device) < int(byte_offset)
    mask = (dedup_ascii | is_utf8_lead | is_special) & valid_mask
    mask[:, 0] = valid_mask[:, 0]
    return mask


def spacebyte_utf8_boundary_mask(
    byte_ids: torch.Tensor,
    valid_mask: torch.Tensor,
    byte_offset: int = 4,
) -> torch.Tensor:
    """
    Compute verbatim upstream BLT SpaceByte patch-start boundaries (`bytelatent/data/patcher.py:find_space_patch_start_ids`).

    Matches `third_party/blt`'s `find_space_patch_start_ids` bit-for-bit in pure PyTorch without
    importing `xformers`: UTF-8 lead bytes `>= 0xC0`, deduplicated ASCII non-alphanumeric delimiters,
    special tokens `< byte_offset`, and the `+1` patch-start shift (`t=0` and `t=1` start patches).
    """
    tokens = byte_ids.to(valid_mask.device)
    bsz, seq_len = tokens.shape
    if seq_len <= 1:
        return valid_mask.clone()

    tokens_no_offset = tokens - int(byte_offset)
    patch_end_mask = (
        (tokens_no_offset < ord("0"))
        | ((ord("9") < tokens_no_offset) & (tokens_no_offset < ord("A")))
        | ((ord("Z") < tokens_no_offset) & (tokens_no_offset < ord("a")))
        | ((ord("z") < tokens_no_offset) & (tokens_no_offset < 0b1000_0000))
        | (0b1100_0000 <= tokens_no_offset)
    )
    patch_end_mask[:, 1:] &= patch_end_mask[:, :-1].bitwise_not()
    patch_end_mask |= tokens < int(byte_offset)

    mask = torch.zeros((bsz, seq_len), device=valid_mask.device, dtype=torch.bool)
    mask[:, 0] = True
    mask[:, 1] = True
    if seq_len > 2:
        mask[:, 2:] = patch_end_mask[:, 1 : seq_len - 1]
    mask &= valid_mask
    mask[:, 0] = valid_mask[:, 0]
    return mask


def _precompute_blt_freqs_cis(
    head_dim: int,
    end: int,
    theta: float,
    rope_use_fp32_in_outer_product: bool = False,
) -> torch.Tensor:
    """
    Compute BLT real 2x2 rotary matrices of shape `(end, head_dim // 2, 2, 2)` matching `bytelatent.base_transformer`.
    """
    freqs = 1.0 / (float(theta) ** (torch.arange(0, head_dim, 2)[: (head_dim // 2)].float() / float(head_dim)))
    positions = torch.arange(int(end), device=freqs.device)
    if rope_use_fp32_in_outer_product:
        positions = positions.to(torch.float32)
    angles = torch.outer(positions, freqs).float()
    cos, sin = angles.cos(), angles.sin()
    return torch.stack((cos, -sin, sin, cos), dim=-1).view(*angles.size(), 2, 2)


def ensure_blt_rope_capacity(
    blt_model: nn.Module,
    min_encoder_bytes: int = BLT_MIN_ENCODER_ROPE_BYTES,
    min_global_patches: int = BLT_MIN_GLOBAL_ROPE_PATCHES,
) -> dict[str, int]:
    """
    Extend non-persistent `RotaryEmbedding.freqs_cis` buffers on BLT submodules to support long prompts without truncation.

    Args:
        blt_model: Loaded `ByteLatentTransformer` exposing `local_encoder`, `global_transformer`, and `local_decoder`.
        min_encoder_bytes: Minimum RoPE sequence length for `local_encoder` and `local_decoder`.
        min_global_patches: Minimum RoPE patch sequence length for `global_transformer`.

    Returns:
        Mapping from extended submodule path to its updated `max_seqlen`.
    """
    targets = (
        ("local_encoder", int(min_encoder_bytes)),
        ("local_decoder", int(min_encoder_bytes)),
        ("global_transformer", int(min_global_patches)),
    )
    extended: dict[str, int] = {}
    if isinstance(getattr(blt_model, "max_seqlen", None), int) and int(blt_model.max_seqlen) < int(min_encoder_bytes):
        blt_model.max_seqlen = int(min_encoder_bytes)
        extended["max_seqlen"] = int(min_encoder_bytes)

    for root_name, min_len in targets:
        root_mod = getattr(blt_model, root_name, None)
        if root_mod is None:
            continue
        for sub_name, mod in root_mod.named_modules():
            full_name = f"{root_name}.{sub_name}" if sub_name else root_name
            cur_max = getattr(mod, "max_seqlen", None)
            if isinstance(cur_max, int) and cur_max < min_len:
                mod.max_seqlen = min_len
                extended[full_name] = min_len

            freqs_buf = getattr(mod, "freqs_cis", None)
            if freqs_buf is None or not hasattr(mod, "theta") or not hasattr(mod, "head_dim"):
                continue
            if int(freqs_buf.shape[0]) >= min_len:
                continue
            new_freqs = _precompute_blt_freqs_cis(
                head_dim=int(mod.head_dim),
                end=min_len,
                theta=float(mod.theta),
                rope_use_fp32_in_outer_product=bool(getattr(mod, "rope_use_fp32_in_outer_product", False)),
            ).to(device=freqs_buf.device, dtype=freqs_buf.dtype)
            mod.max_seqlen = min_len
            mod.register_buffer("freqs_cis", new_freqs, persistent=False)
            extended[full_name] = min_len
    return extended


def load_qwen_engram_model(
    model_id: str,
    offload_dir: Path,
    gpu_layers: int = 40,
    cpu_layers: int = 0,
    cluster_auto: bool = False,
    expert_quant: str = "none",
    max_loaded_layer: int | None = None,
    lut_cache_dir: Path | str = ".cache/qwen38_lut",
    stream_load: str = "auto",
):
    """
    Load official Qwen4-35B-A3B-FP8 or Qwen3.8-Flash-Next-FP8 with CPU-pinned Engram LUT.
    """
    offload_dir.mkdir(parents=True, exist_ok=True)
    cfg = AutoConfig.from_pretrained(model_id, trust_remote_code=True)
    tc = getattr(cfg, "text_config", cfg)
    num_layers = int(tc.num_hidden_layers)
    ple_idx = int(tc.ple_layer_ids[0]) - 1 if getattr(tc, "ple_layer_ids", None) else 1

    resolved_quant = ("nf4" if (num_layers == 48 and max_loaded_layer is None) else "none") if expert_quant == "auto" else expert_quant
    eff_gpu_layers = int(gpu_layers)
    eff_cpu_layers = int(cpu_layers)
    if num_layers == 48 and resolved_quant == "nf4" and max_loaded_layer is None and (eff_gpu_layers + eff_cpu_layers) == 40:
        eff_gpu_layers = 48
        eff_cpu_layers = 0

    use_stream = num_layers == 48 and (
        stream_load == "yes"
        or resolved_quant == "nf4"
        or max_loaded_layer is not None
        or (stream_load == "auto" and not cluster_auto)
    )
    if use_stream:
        return load_qwen38_streamed(
            model_id=model_id,
            gpu_layers=eff_gpu_layers,
            cpu_layers=eff_cpu_layers,
            expert_quant=resolved_quant,
            max_loaded_layer=max_loaded_layer,
            lut_cache_dir=lut_cache_dir,
        )

    tok_kwargs = {"subfolder": "tokenizer-compat"} if "Qwen4-35B" in model_id else {"trust_remote_code": True}
    tokenizer = AutoTokenizer.from_pretrained(model_id, **tok_kwargs)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "right"

    if cluster_auto:
        dmap = build_cluster_qwen_device_map(num_layers=num_layers, ple_layer_idx=ple_idx)
    else:
        dmap = build_qwen4_device_map(gpu_layers=gpu_layers, cpu_layers=cpu_layers, num_layers=num_layers)

    model = AutoModelForImageTextToText.from_pretrained(
        model_id,
        device_map=dmap,
        offload_folder=str(offload_dir),
        offload_buffers=True,
        low_cpu_mem_usage=True,
        use_kernels=False,
        trust_remote_code=True,
    )
    pin_engram_lut_on_cpu(model)
    pe = model.model.language_model.layers[ple_idx].ple.ple_embedding
    if not getattr(pe.forward, "_is_cpu_lut_wrapped", False):
        pe.forward = _CPULUTForwardHook(pe.forward)
    model.eval()
    return model, tokenizer


class _DeepSeekLayerHook:
    """
    Callable wrapper replacing `layers[lid].engram.forward` for positional or keyword calls.
    """

    def __init__(self, controller: DeepSeekV41MultiLayerEngramController, lid: int, orig_fn) -> None:
        self.controller = controller
        self.lid = lid
        self.orig_fn = orig_fn

    def __call__(self, *args, **kwargs) -> torch.Tensor:
        return self.controller.run_layer(self.lid, self.orig_fn, *args, **kwargs)


class DeepSeekV41MultiLayerEngramController:
    """
    Non-invasive wrapper for DeepSeek-V4.1-Flash's dual Engram layers (`engram_layer_ids=[1, 14]`),
    enabling independent per-layer H-Net routing, EMA/ffill dechunking, INT4/INT2 simulation,
    and single-layer vs. joint ablation across multi-GPU clusters.
    """

    def __init__(self, model: nn.Module, layer_ids: tuple[int, ...] = (1, 14), returns_residual: bool = False) -> None:
        """
        Attach hooks to every `layers[lid].engram` module present on the model.

        Args:
            model: Loaded DeepSeek-V4.1 model exposing `.layers` or `.model.layers`.
            layer_ids: Decoder indices carrying `.engram` modules (default `(1, 14)`).
            returns_residual: False when `engram.forward` returns the delta added by the
                enclosing block (matching official DeepSeek Engram); True if it returns `h + delta`.
        """
        self.layers_root = self._find_layers(model)
        self.returns_residual = returns_residual
        self.layer_ids = tuple(lid for lid in layer_ids if lid < len(self.layers_root) and getattr(self.layers_root[lid], "engram", None) is not None)
        assert len(self.layer_ids) > 0, f"no engram modules found at {layer_ids}"

        self.specs: dict[int, ModeSpec] = {lid: ModeSpec("on") for lid in self.layer_ids}
        self.routers: dict[int, RoutingModule] = {}
        self.records: dict[int, list[dict]] = {lid: [] for lid in self.layer_ids}
        self.hits: dict[int, int] = {lid: 0 for lid in self.layer_ids}
        self.totals: dict[int, int] = {lid: 0 for lid in self.layer_ids}
        self.record = False
        self._orig_forwards: dict[int, object] = {}

        for lid in self.layer_ids:
            mod = self.layers_root[lid].engram
            self._orig_forwards[lid] = mod.forward
            mod.forward = _DeepSeekLayerHook(self, lid, mod.forward)

    @staticmethod
    def _find_layers(model: nn.Module) -> nn.ModuleList:
        """
        Locate the decoder layer ModuleList across HF and native DeepSeek inference wrappers.
        """
        if hasattr(model, "model") and hasattr(model.model, "layers"):
            return model.model.layers
        if hasattr(model, "layers"):
            return model.layers
        raise AttributeError("could not find `.layers` or `.model.layers` on DeepSeek model")

    def set_all_specs(self, spec: ModeSpec, active_layers: tuple[int, ...] | None = None) -> None:
        """
        Assign a causal ModeSpec to all Engram layers (or ablate a subset while keeping others on).
        """
        targets = self.layer_ids if active_layers is None else active_layers
        for lid in self.layer_ids:
            self.specs[lid] = spec if lid in targets else ModeSpec("on")
            self.records[lid].clear()
            self.hits[lid], self.totals[lid] = 0, 0

    def realized_lookup_rates(self) -> dict[int, float]:
        """
        Return empirical lookup fraction for each hooked DeepSeek Engram layer.
        """
        return {lid: self.hits[lid] / max(self.totals[lid], 1) for lid in self.layer_ids}

    def mean_lookup_rate(self) -> float:
        """
        Return mean empirical lookup fraction across all hooked DeepSeek Engram layers.
        """
        rates = self.realized_lookup_rates()
        return float(np.mean(list(rates.values()))) if rates else 0.0

    def _select_mask(self, lid: int, p_zero: torch.Tensor, valid: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """
        Build a strictly causal lookup mask for Engram layer `lid`.
        """
        spec = self.specs[lid]
        bsz, seq_len = valid.shape
        dev = valid.device
        if spec.router == "all":
            return valid, p_zero
        if spec.router == "off":
            return torch.zeros_like(valid), p_zero
        if spec.router == "fixed_stride":
            stride = max(1, int(round(1.0 / max(spec.target_rate, 1e-4))))
            mask = ((torch.arange(seq_len, device=dev) % stride) == 0).unsqueeze(0).expand(bsz, -1) & valid
            return mask, mask.float()
        if spec.router == "random_causal":
            gen = torch.Generator(device="cpu").manual_seed(42 + lid * 997 + self.totals[lid])
            mask = (torch.rand((bsz, seq_len), generator=gen).to(dev) < spec.target_rate) & valid
            mask[:, 0] = valid[:, 0]
            return mask, mask.float()
        if spec.router == "hnet_official":
            assert lid in self.routers, f"missing official H-Net router for DeepSeek layer {lid}"
            return (p_zero > 0.5) & valid, p_zero
        mask = (p_zero >= spec.threshold) & valid
        mask[:, 0] = valid[:, 0]
        return mask, p_zero

    def run_layer(self, lid: int, orig_fn, *args, **kwargs) -> torch.Tensor:
        """
        Execute one DeepSeek Engram layer with causal sparse routing, quantization, and dechunking.
        """
        h = args[0] if args else kwargs["hidden_states"]
        h_mean = h.mean(dim=-2) if h.ndim == 4 else h
        spec = self.specs[lid]
        if lid in self.routers and spec.router == "hnet_official":
            bpred = self.routers[lid](h_mean.float(), mask=torch.ones(h_mean.shape[:2], device=h.device, dtype=torch.bool))
            p_score = bpred.boundary_prob[..., -1]
        else:
            p_score = compute_hnet_cosine_boundary_score(h_mean)
        valid = torch.ones(h_mean.shape[:2], device=h.device, dtype=torch.bool)

        if spec.router == "off":
            self.totals[lid] += int(valid.sum().item())
            return h if self.returns_residual else torch.zeros_like(h)

        out_full = orig_fn(*args, **kwargs)
        delta = (out_full - h) if self.returns_residual else out_full
        if spec.bits < 8:
            delta = quantize_engram_rows(delta.flatten(2) if delta.ndim == 4 else delta, spec.bits, num_heads=16).view_as(delta)

        mask, p_used = self._select_mask(lid, p_score, valid)
        self.hits[lid] += int(mask.sum().item())
        self.totals[lid] += int(valid.sum().item())

        if spec.dechunk == "ffill":
            delta_mod = forward_fill_chunk(delta, mask)
        elif spec.dechunk == "ema":
            delta_mod = hnet_ema_dechunk(delta, mask, p_used)
        else:
            view_s = mask.shape + (1,) * (delta.ndim - 2)
            delta_mod = delta * mask.view(view_s).to(delta.dtype)

        if self.record:
            d_norm = delta.float().flatten(2).norm(dim=-1)
            h_norm = h.float().flatten(2).norm(dim=-1).clamp_min(1e-6)
            self.records[lid].append({
                "p_hnet": p_used.detach().float().cpu().numpy(),
                "norm_ratio": (d_norm / h_norm).detach().cpu().numpy(),
            })
        return (h + delta_mod) if self.returns_residual else delta_mod


class _BLTTableHook:
    """
    Callable wrapper replacing one BLT byte hash embedding table forward without a nested closure.
    """

    def __init__(self, controller: BLTByteHashEngramController, idx: int, orig_fn) -> None:
        self.controller = controller
        self.idx = idx
        self.orig_fn = orig_fn

    def __call__(self, hash_ids: torch.Tensor) -> torch.Tensor:
        return self.controller.run_table(self.idx, self.orig_fn, hash_ids)


class BLTByteHashEngramController:
    """
    Non-invasive controller for Meta BLT's 6-order byte hash n-gram tables
    (`encoder_hash_tok_embedding`, n=3..8, 3.07B-3.84B params), supporting BLT entropy
    patch boundaries, SpaceByte, H-Net boundary, Fixed-Stride, Random, order pruning,
    EMA/FFill dechunking, and INT4/INT2 quantization with padding-aware lookup accounting.
    """

    def __init__(
        self,
        model: nn.Module,
        byte_offset: int = 0,
        byte_group_sizes: list[int] | None = None,
    ) -> None:
        """
        Attach to `encoder_hash_tok_embedding` on a ByteLatentTransformer or local_encoder.
        """
        owner = model if getattr(model, "encoder_hash_tok_embedding", None) is not None else getattr(model, "local_encoder", None)
        assert owner is not None and getattr(owner, "encoder_hash_tok_embedding", None) is not None, "expected encoder_hash_tok_embedding on BLT model"
        self.tables: nn.ModuleList = owner.encoder_hash_tok_embedding
        self.byte_offset = int(byte_offset)
        sizes = byte_group_sizes if byte_group_sizes is not None else getattr(owner, "encoder_hash_byte_group_size", None)
        self.table_orders: list[int] | None = (
            [int(sizes[idx % len(sizes)]) for idx in range(len(self.tables))] if sizes else None
        )
        self.spec = ModeSpec("on")
        self.current_byte_ids: torch.Tensor | None = None
        self.current_patch_mask: torch.Tensor | None = None
        self.current_boundary_scores: torch.Tensor | None = None
        self.current_valid_mask: torch.Tensor | None = None
        self.hits = 0
        self.total = 0
        self._orig_forwards = [tbl.forward for tbl in self.tables]
        for idx, tbl in enumerate(self.tables):
            tbl.forward = _BLTTableHook(self, idx, tbl.forward)

    def reset_stats(self) -> None:
        """
        Reset realized byte-lookup counters.
        """
        self.hits = 0
        self.total = 0

    def detach(self) -> None:
        """
        Restore original forward methods on all wrapped BLT byte hash tables.
        """
        for tbl, orig_fn in zip(self.tables, self._orig_forwards):
            tbl.forward = orig_fn

    def realized_lookup_rate(self) -> float:
        """
        Return empirical fraction of valid byte positions that queried active hash tables.
        """
        return self.hits / max(self.total, 1)

    def _valid_mask(self, bsz: int, seq_len: int, device: torch.device) -> torch.Tensor:
        """
        Return boolean non-padding mask aligned to `(bsz, seq_len)`.
        """
        if self.current_valid_mask is None:
            return torch.ones((bsz, seq_len), device=device, dtype=torch.bool)
        vm = self.current_valid_mask.to(device=device, dtype=torch.bool)
        if vm.shape[1] == seq_len:
            return vm
        if vm.shape[1] > seq_len:
            return vm[:, :seq_len]
        pad = torch.zeros((bsz, seq_len - vm.shape[1]), device=device, dtype=torch.bool)
        return torch.cat((vm, pad), dim=1)

    def _byte_mask(self, valid: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """
        Compute strictly causal byte-level lookup mask for BLT-patch, SpaceByte, H-Net, Stride, or Random.
        """
        spec = self.spec
        bsz, seq_len = valid.shape
        device = valid.device

        if spec.router == "all":
            return valid, valid.float()
        if spec.router == "off":
            return torch.zeros_like(valid), torch.zeros_like(valid, dtype=torch.float32)
        if spec.router == "blt_patch":
            assert self.current_patch_mask is not None, "current_patch_mask required for blt_patch mode"
            pm = self.current_patch_mask[:, :seq_len].to(device=device, dtype=torch.bool) & valid
            pm[:, 0] = valid[:, 0]
            return pm, pm.float()
        if spec.router == "spacebyte":
            assert self.current_byte_ids is not None, "current_byte_ids required for spacebyte mode"
            b_ids = self.current_byte_ids[:, :seq_len].to(device) - self.byte_offset
            is_delim = torch.zeros_like(b_ids, dtype=torch.bool)
            for dval in SPACEBYTE_DELIMS:
                is_delim |= b_ids == dval
            is_delim = is_delim & valid
            is_delim[:, 0] = valid[:, 0]
            return is_delim, is_delim.float()
        if spec.router == "spacebyte_utf8":
            assert self.current_byte_ids is not None, "current_byte_ids required for spacebyte_utf8 mode"
            mask = spacebyte_utf8_boundary_mask(self.current_byte_ids[:, :seq_len], valid, byte_offset=self.byte_offset)
            return mask, mask.float()
        if spec.router == "spacebyte_pred_utf8":
            assert self.current_byte_ids is not None, "current_byte_ids required for spacebyte_pred_utf8 mode"
            mask = spacebyte_unshifted_utf8_boundary_mask(self.current_byte_ids[:, :seq_len], valid, byte_offset=self.byte_offset)
            return mask, mask.float()
        if spec.router == "fixed_stride":
            stride = max(1, int(round(1.0 / max(spec.target_rate, 1e-4))))
            mask = ((torch.arange(seq_len, device=device) % stride) == 0).unsqueeze(0).expand(bsz, -1) & valid
            return mask, mask.float()
        if spec.router == "random_causal":
            gen = torch.Generator(device="cpu").manual_seed(42 + self.total)
            mask = (torch.rand((bsz, seq_len), generator=gen).to(device) < spec.target_rate) & valid
            mask[:, 0] = valid[:, 0]
            return mask, mask.float()

        assert self.current_boundary_scores is not None, "current_boundary_scores required for H-Net BLT mode"
        p_b = self.current_boundary_scores[:, :seq_len].to(device)
        mask = (p_b >= spec.threshold) & valid
        mask[:, 0] = valid[:, 0]
        return mask, p_b

    def run_table(self, idx: int, orig_fn, hash_ids: torch.Tensor) -> torch.Tensor:
        """
        Execute one BLT byte hash table with order pruning, quantization, sparse masking, and dechunking.
        """
        bsz, seq_len = hash_ids.shape[:2]
        valid = self._valid_mask(bsz, seq_len, hash_ids.device)
        mask, p_b = self._byte_mask(valid)
        if idx == 0:
            self.hits += int(mask.sum().item())
            self.total += int(valid.sum().item())

        order_pruned = self.table_orders is not None and (
            self.table_orders[idx] > self.spec.max_ngram_order
            or (self.spec.excluded_ngram_order > 0 and self.table_orders[idx] == self.spec.excluded_ngram_order)
        )
        if self.spec.router == "off" or order_pruned:
            tbl = self.tables[idx]
            return torch.zeros((bsz, seq_len, tbl.embedding_dim), device=hash_ids.device, dtype=tbl.weight.dtype)

        if self.spec.router == "all":
            out = orig_fn(hash_ids)
            if self.spec.bits < 8:
                out = quantize_engram_rows(out, self.spec.bits, num_heads=1)
            return out

        tbl = self.tables[idx]
        active_ids = hash_ids[mask]
        if active_ids.numel() > 0:
            active_rows = orig_fn(active_ids)
            if self.spec.bits < 8:
                active_rows = quantize_engram_rows(active_rows, self.spec.bits, num_heads=1)
            out = torch.zeros((bsz, seq_len, active_rows.shape[-1]), device=active_rows.device, dtype=active_rows.dtype)
            out[mask.to(active_rows.device)] = active_rows
        else:
            out = torch.zeros((bsz, seq_len, tbl.embedding_dim), device=hash_ids.device, dtype=tbl.weight.dtype)

        if self.spec.dechunk == "ffill":
            return forward_fill_chunk(out, mask)
        if self.spec.dechunk == "ema":
            return hnet_ema_dechunk(out, mask, p_b, valid_mask=valid)
        return out


def _chunk_coherence_for_row(ids: np.ndarray, h_seq: np.ndarray, mask: np.ndarray, tokenizer) -> tuple[list[int], list[float], list[float], str]:
    """
    Extract chunk lengths, within-chunk vs. across-chunk adjacent cosines, and a decoded preview.
    """
    norms = np.linalg.norm(h_seq, axis=-1, keepdims=True)
    unit = h_seq / np.clip(norms, 1e-6, None)
    adj_cos = (unit[1:] * unit[:-1]).sum(axis=-1)

    b_idx = np.flatnonzero(mask)
    if len(b_idx) == 0 or b_idx[0] != 0:
        b_idx = np.concatenate([[0], b_idx])
    starts = b_idx.tolist()
    ends = starts[1:] + [len(ids)]
    lengths = [e - s for s, e in zip(starts, ends)]

    within, across = [], []
    for pos in range(1, len(ids)):
        if mask[pos]:
            across.append(float(adj_cos[pos - 1]))
        else:
            within.append(float(adj_cos[pos - 1]))

    preview_chunks = [tokenizer.decode(ids[s:e].tolist()).replace("\n", "\\n") for s, e in zip(starts[:12], ends[:12])]
    return lengths, within, across, " | ".join(f"[{c}]" for c in preview_chunks)


def analyze_hnet_concept_clustering(
    input_ids_list: list[np.ndarray],
    hidden_list: list[np.ndarray],
    mask_list: list[np.ndarray],
    valid_list: list[np.ndarray],
    tokenizer,
    max_examples: int = 10,
) -> dict:
    """
    Quantify how tightly H-Net chunks cluster semantically coherent linguistic spans:
    mean chunk length, compression ratio, within-chunk vs. across-chunk cosine similarity,
    and human-readable decoded chunk boundaries for paper qualitative analysis.
    """
    all_lens, all_within, all_across, examples = [], [], [], []
    for ids_b, hid_b, m_b, v_b in zip(input_ids_list, hidden_list, mask_list, valid_list):
        for row in range(ids_b.shape[0]):
            vm = v_b[row].astype(bool)
            if int(vm.sum()) < 4:
                continue
            lens, w_cos, a_cos, preview = _chunk_coherence_for_row(ids_b[row][vm], hid_b[row][vm], m_b[row][vm].astype(bool), tokenizer)
            all_lens.extend(lens)
            all_within.extend(w_cos)
            all_across.extend(a_cos)
            if len(examples) < max_examples:
                examples.append(preview)

    w_mean = float(np.mean(all_within)) if all_within else None
    a_mean = float(np.mean(all_across)) if all_across else None
    return {
        "num_chunks": len(all_lens),
        "mean_tokens_per_chunk": float(np.mean(all_lens)) if all_lens else 0.0,
        "median_tokens_per_chunk": float(np.median(all_lens)) if all_lens else 0.0,
        "within_chunk_adj_cosine": w_mean,
        "across_chunk_adj_cosine": a_mean,
        "semantic_clustering_gap": (w_mean - a_mean) if (w_mean is not None and a_mean is not None) else None,
        "decoded_chunk_examples": examples,
    }
