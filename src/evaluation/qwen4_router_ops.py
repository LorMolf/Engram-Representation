"""
Official H-Net dynamic chunking routing, Pre-/Post-Gate dechunking, sparse CPU table lookup,
and low-bit quantization operators for Qwen4 / Qwen3.8 Layer-2 Engram modules.

Uses verbatim `RoutingModule`, `ChunkLayer`, and `DeChunkLayer` from `third_party/hnet` via
`memory.official_hnet`. Supports both Pre-Gate EMA/FFill (carrying retrieved memory vectors
before the model's native context gate) and Post-Gate EMA/FFill ablations.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
import hashlib
import json
import math
from pathlib import Path
import time
from typing import TYPE_CHECKING
import unicodedata

import torch
import torch.nn as nn
import torch.nn.functional as F

from memory.official_hnet import (
    ChunkLayer,
    DeChunkLayer,
    DeChunkState,
    RoutingModule,
    RoutingModuleOutput,
    RoutingModuleState,
    dechunk_with_official_hnet,
    make_official_dechunk_layer,
    step_dechunk_layer,
)

if TYPE_CHECKING:
    from transformers.models.qwen4_moe import Qwen4MoeForConditionalGeneration


# Numerical floor avoiding zero division in norms and gate denominators.
EPS = 1e-12

# Official Qwen4 signed-sqrt clamp matching modeling_qwen4_moe.py.
QWEN4_GATE_EPS = 1e-6


def apply_mask_to_padding_states(hidden_states: torch.Tensor, attention_mask: torch.Tensor | None) -> torch.Tensor:
    """
    Zero out padded sequence positions in `hidden_states` using 2D boolean/binary `attention_mask`.
    """
    if attention_mask is not None:
        return (hidden_states * attention_mask[:, :, None]).to(hidden_states.dtype)
    return hidden_states


def compute_hnet_cosine_boundary_score(hidden_mean: torch.Tensor) -> torch.Tensor:
    """
    Compute unsupervised H-Net boundary surprisal `p_t = (1 - cos(h_t, h_{t-1})) / 2` in `[0, 1]`.
    """
    normed = F.normalize(hidden_mean.float(), dim=-1)
    cos_sim = (normed[:, 1:] * normed[:, :-1]).sum(dim=-1)
    p_tail = ((1.0 - cos_sim) / 2.0).clamp(0.0, 1.0)
    return F.pad(p_tail, (1, 0), value=1.0)


def build_qwen4_device_map(gpu_layers: int = 40, cpu_layers: int = 0, num_layers: int = 40) -> dict[str, int | str]:
    """
    Build a deterministic single-GPU device map pinning Layer-2 Engram LUT permanently in CPU RAM.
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
        dmap[f"model.language_model.layers.{idx}"] = 0 if idx < gpu_layers else ("cpu" if idx < gpu_layers + cpu_layers else "disk")
    tail_dev: int | str = 0 if gpu_layers == num_layers else ("cpu" if gpu_layers + cpu_layers == num_layers else "disk")
    dmap["model.language_model.hyper_connection_mixer"] = tail_dev
    dmap["lm_head"] = tail_dev
    return dmap


def pin_engram_lut_on_cpu(model: Qwen4MoeForConditionalGeneration) -> None:
    """
    Materialize `layers[1].ple.ple_embedding` permanently in CPU RAM so accelerate never copies it onto GPU 0.
    """
    from accelerate.hooks import remove_hook_from_module  # noqa: PLC0415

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


# Number of multi-head n-gram slices in Qwen4 / Qwen3.8 Layer-2 PLE embeddings (`2 orders * 8 heads`).
QWEN4_NGRAM_HEADS = 16

# Default group width for row-independent groupwise LUT quantization (divides both Qwen4=128 and Qwen3.8=160).
ENGRAM_QUANT_GROUP_SIZE = 32

# Compact set of common English function words shared across routing enrichment and naive lexical controls.
EN_STOPWORDS = frozenset({
    "the", "a", "an", "and", "or", "but", "of", "to", "in", "on", "at", "by", "for", "with",
    "from", "as", "is", "are", "was", "were", "be", "been", "being", "it", "its", "this", "that",
    "these", "those", "he", "she", "they", "we", "you", "i", "not", "no", "so", "if", "then",
})

# Router names handled by deterministic naive lexical/frequency controls.
LEXICAL_ROUTER_KINDS = ("lexical_no_stopword", "lexical_content_stride", "static_rarity")

# Evaluation mode names corresponding to the three naive lexical/frequency routing controls.
LEXICAL_MODE_NAMES = frozenset({
    "lexical_no_stopword_int4",
    "lexical_content_stride_n4_int4",
    "static_rarity_n4_int4",
})

# Default target lookup rate for calibrating naive lexical/frequency controls against BRM N=4 (25% target rate).
DEFAULT_LEXICAL_TARGET_RATE = 0.25


def _is_word_char(ch: str) -> bool:
    """
    Return True for alphanumeric characters and Unicode combining marks (e.g. Devanagari/Arabic vowel signs).
    """
    return ch.isalnum() or unicodedata.category(ch).startswith("M")


def _is_cjk_ideograph(ch: str) -> bool:
    """
    Return True for CJK unified ideographs that denote word starts without inter-word spaces.
    """
    cp = ord(ch)
    return (0x4E00 <= cp <= 0x9FFF) or (0x3400 <= cp <= 0x4DBF) or (0xF900 <= cp <= 0xFAFF)


def classify_subword_token(tok_str: str, pos: int = 1) -> str:
    """
    Assign a decoded subword token to a coarse linguistic category (word-start vs. continuation / stopword).
    """
    raw = tok_str or ""
    stripped = raw.strip()
    if not stripped or all(not _is_word_char(ch) for ch in stripped):
        return "punct_space"
    is_start = pos == 0 or raw.startswith((" ", "\n", "\t", "Ġ", "▁")) or _is_cjk_ideograph(stripped[0])
    if is_start and stripped.lower() in EN_STOPWORDS:
        return "stopword"
    return "word_initial_content" if is_start else "subword_continuation"


def is_lexical_non_stopword(tok_str: str) -> bool:
    """
    Return True when a decoded token is neither punctuation/whitespace nor an English stopword.
    """
    return classify_subword_token(tok_str, pos=1) not in ("punct_space", "stopword")


class LexicalHeuristicState:
    """
    Deterministic, memoized causal state for naive lexical/frequency routers (`no_stopword`, `content_stride`, `static_rarity`).
    """

    def __init__(
        self,
        tokenizer=None,
        content_stride: int = 3,
        common_token_ids: set[int] | frozenset[int] | list[int] | None = None,
        rarity_max_count: int = 0,
        calibration_sha256: str = "",
        calibration: dict[str, int | float | str] | None = None,
    ) -> None:
        self.tokenizer = tokenizer
        self.content_stride = max(1, int(content_stride))
        self.common_token_ids: frozenset[int] = frozenset(int(t) for t in (common_token_ids or ()))
        self.rarity_max_count = int(rarity_max_count)
        self.calibration_sha256 = str(calibration_sha256)
        self.calibration: dict[str, int | float | str] = dict(calibration) if calibration is not None else {}
        self._seen = torch.zeros(0, dtype=torch.bool)
        self._non_stop = torch.zeros(0, dtype=torch.bool)

        if self.common_token_ids:
            max_common = max(self.common_token_ids)
            is_comm = torch.zeros(max_common + 1, dtype=torch.bool)
            idx = torch.tensor(sorted(self.common_token_ids), dtype=torch.long)
            is_comm[idx] = True
            self._is_common = is_comm
        else:
            self._is_common = torch.zeros(0, dtype=torch.bool)

    def _ensure_capacity(self, needed_size: int) -> None:
        if needed_size <= int(self._seen.numel()):
            return
        grow = max(needed_size, int(self._seen.numel()) * 2, 1024)
        new_seen = torch.zeros(grow, dtype=torch.bool)
        new_ns = torch.zeros(grow, dtype=torch.bool)
        if self._seen.numel() > 0:
            new_seen[: self._seen.numel()] = self._seen
            new_ns[: self._non_stop.numel()] = self._non_stop
        self._seen, self._non_stop = new_seen, new_ns

    def non_stopword_mask(self, input_ids: torch.Tensor) -> torch.Tensor:
        """
        Return boolean tensor matching `input_ids.shape` marking non-stopword, non-punctuation token IDs.
        """
        ids_cpu = input_ids.detach().to(device="cpu", dtype=torch.long)
        if ids_cpu.numel() == 0:
            return torch.zeros(input_ids.shape, dtype=torch.bool, device=input_ids.device)
        max_id = int(ids_cpu.max().item())
        self._ensure_capacity(max_id + 1)

        uniq = ids_cpu.reshape(-1).unique()
        missing = uniq[~self._seen[uniq]].tolist()
        if missing:
            assert self.tokenizer is not None, "tokenizer required for lexical stopword routing"
            for tid in missing:
                self._non_stop[int(tid)] = is_lexical_non_stopword(self.tokenizer.decode([int(tid)]))
                self._seen[int(tid)] = True
        return self._non_stop[ids_cpu].to(device=input_ids.device)

    def rare_token_mask(self, input_ids: torch.Tensor) -> torch.Tensor:
        """
        Return boolean tensor marking tokens with training corpus unigram count `<= rarity_max_count` (unseen = rare).
        """
        n_comm = int(self._is_common.numel())
        if n_comm == 0:
            return torch.ones(input_ids.shape, dtype=torch.bool, device=input_ids.device)
        ids_cpu = input_ids.detach().to(device="cpu", dtype=torch.long)
        in_range = (ids_cpu >= 0) & (ids_cpu < n_comm)
        safe_ids = ids_cpu.clamp(0, n_comm - 1)
        is_comm = torch.where(in_range, self._is_common[safe_ids], torch.zeros_like(in_range))
        return (~is_comm).to(device=input_ids.device)

    def is_rare_token_id(self, tid: int) -> bool:
        """
        Return True when `tid` has corpus unigram count `<= rarity_max_count` (including unseen IDs).
        """
        return int(tid) not in self.common_token_ids


def build_lexical_routing_mask(
    router_kind: str,
    input_ids: torch.Tensor,
    valid_mask: torch.Tensor,
    lex_state: LexicalHeuristicState,
) -> torch.Tensor:
    """
    Compute strictly causal boolean lookup mask for one naive lexical/frequency heuristic router.
    """
    bsz = int(valid_mask.shape[0])
    dev = valid_mask.device
    first_v = valid_mask.long().argmax(dim=1)
    ar = torch.arange(bsz, device=dev)

    if router_kind == "lexical_no_stopword":
        mask = lex_state.non_stopword_mask(input_ids).to(dev) & valid_mask
    elif router_kind == "lexical_content_stride":
        non_stop = lex_state.non_stopword_mask(input_ids).to(dev) & valid_mask
        rank = non_stop.long().cumsum(dim=1) - 1
        mask = non_stop & ((rank % lex_state.content_stride) == 0)
    elif router_kind == "static_rarity":
        mask = lex_state.rare_token_mask(input_ids).to(dev) & valid_mask
    else:
        raise ValueError(f"unsupported lexical router kind: {router_kind}")

    mask[ar, first_v] = valid_mask[ar, first_v]
    return mask


def _tokenize_calibration_sequences(tokenizer, texts: list[str], max_length: int) -> list[list[int]]:
    """
    Encode unlabeled calibration texts into non-empty truncated token ID lists without special tokens.
    """
    seqs: list[list[int]] = []
    for txt in texts:
        ids = tokenizer.encode(txt, add_special_tokens=False)[:max_length]
        if ids:
            seqs.append([int(t) for t in ids])
    return seqs


def _select_unigram_rarity_cutoff(
    multi_seqs: list[list[int]],
    target_rate: float,
) -> tuple[int, frozenset[int], float]:
    """
    Choose integer `max_count` so `unigram_count[tid] <= max_count` (with `b_0 = 1`) best matches `target_rate`.
    """
    counts = Counter(tid for s in multi_seqs for tid in s)
    pos0_cnt = len(multi_seqs)
    tail_counts = Counter(tid for s in multi_seqs for tid in s[1:])
    tot_multi = pos0_cnt + sum(tail_counts.values())

    # Aggregate tail token mass by corpus unigram count so every candidate cutoff is scored in O(|unique counts|).
    tail_mass_by_cnt: Counter[int] = Counter()
    for tid, t_occ in tail_counts.items():
        tail_mass_by_cnt[counts[tid]] += t_occ

    best_mc, best_rate = 0, pos0_cnt / max(tot_multi, 1)
    cum_rare_tail = 0
    for cand_mc in sorted(tail_mass_by_cnt):
        cum_rare_tail += tail_mass_by_cnt[cand_mc]
        rate = (pos0_cnt + cum_rare_tail) / max(tot_multi, 1)
        if abs(rate - target_rate) < abs(best_rate - target_rate):
            best_mc, best_rate = int(cand_mc), float(rate)

    common_ids = frozenset(tid for tid, c in counts.items() if c > best_mc)
    return best_mc, common_ids, best_rate


def _select_content_stride(en_seqs: list[list[int]], tokenizer, target_rate: float) -> tuple[int, float]:
    """
    Choose integer non-stopword stride `k in 1..8` whose EN realized rate best matches `target_rate`.
    """
    probe_lex = LexicalHeuristicState(tokenizer=tokenizer)
    en_non_stop_rows = [probe_lex.non_stopword_mask(torch.tensor([s], dtype=torch.long))[0] for s in en_seqs]
    en_total = sum(len(s) for s in en_seqs)
    best_k, best_en_rate = 1, 1.0
    for k in range(1, 9):
        hits = 0
        for ns in en_non_stop_rows:
            rank = ns.long().cumsum(dim=0) - 1
            m = ns & ((rank % k) == 0)
            m[0] = True
            hits += int(m.sum().item())
        rate = hits / max(en_total, 1)
        if k == 1 or abs(rate - target_rate) < abs(best_en_rate - target_rate):
            best_k, best_en_rate = k, rate
    return best_k, best_en_rate


def calibrate_lexical_heuristics(
    tokenizer,
    en_texts: list[str],
    multi_texts: list[str],
    target_rate: float = DEFAULT_LEXICAL_TARGET_RATE,
    max_length: int = 256,
) -> tuple[LexicalHeuristicState, dict[str, int | float | str]]:
    """
    Calibrate `content_stride` (on disjoint unlabeled EN) and corpus-unigram `rarity_max_count` (on multilingual mix).
    """
    en_seqs = _tokenize_calibration_sequences(tokenizer, en_texts, max_length)
    assert en_seqs, "empty English calibration corpus for lexical_content_stride"
    best_k, best_en_rate = _select_content_stride(en_seqs, tokenizer, target_rate)

    multi_seqs = _tokenize_calibration_sequences(tokenizer, multi_texts, max_length)
    assert multi_seqs, "empty multilingual calibration corpus for static_rarity"
    max_count, common_ids, multi_rate = _select_unigram_rarity_cutoff(multi_seqs, target_rate)
    en_total = sum(len(s) for s in en_seqs)
    en_rarity_hits = len(en_seqs) + sum(1 for s in en_seqs for tid in s[1:] if tid not in common_ids)

    stamp_payload = {
        "method": "corpus_unigram_count_le",
        "target_rate": round(float(target_rate), 6),
        "content_stride": int(best_k),
        "rarity_max_count": int(max_count),
        "common_token_ids": sorted(common_ids),
    }
    cal_sha = hashlib.sha256(json.dumps(stamp_payload, sort_keys=True, separators=(",", ":")).encode("utf-8")).hexdigest()
    cal: dict[str, int | float | str] = {
        "rarity_method": "corpus_unigram_count_le",
        "target_rate": float(target_rate),
        "content_stride": int(best_k),
        "en_content_stride_rate": float(best_en_rate),
        "rarity_max_count": int(max_count),
        "n_common_vocab": len(common_ids),
        "en_rarity_rate": float(en_rarity_hits / max(en_total, 1)),
        "multi_rarity_rate": float(multi_rate),
        "n_en_docs": len(en_seqs),
        "n_multi_docs": len(multi_seqs),
        "calibration_sha256": cal_sha,
    }
    state = LexicalHeuristicState(
        tokenizer=tokenizer,
        content_stride=best_k,
        common_token_ids=common_ids,
        rarity_max_count=max_count,
        calibration_sha256=cal_sha,
        calibration=cal,
    )
    return state, cal


def build_calibrated_lexical_state(
    tokenizer,
    data_dir: Path,
    target_rate: float = DEFAULT_LEXICAL_TARGET_RATE,
    train_docs: int = 3200,
    max_length: int = 256,
) -> tuple[LexicalHeuristicState, dict[str, int | float | str]]:
    """
    Calibrate and construct a `LexicalHeuristicState` strictly from disjoint unlabeled training splits.
    """
    from data.eval_splits import build_multilingual_train_corpora  # noqa: PLC0415

    en_texts, multi_texts = build_multilingual_train_corpora(Path(data_dir), train_docs=train_docs)
    return calibrate_lexical_heuristics(
        tokenizer,
        en_texts,
        multi_texts,
        target_rate=target_rate,
        max_length=max_length,
    )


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


def quantize_dequantize_groupwise(
    embs: torch.Tensor,
    bits: int,
    group_size: int = ENGRAM_QUANT_GROUP_SIZE,
) -> torch.Tensor:
    """
    Apply row-independent groupwise INT4 or 2-bit quantization along the trailing embedding dimension.

    Because every `group_size`-wide slice is quantized independently, running this on gathered
    embeddings after CPU lookup is bit-identical to pre-quantizing the entire LUT in CPU RAM.
    """
    if bits >= 8:
        return embs
    assert embs.shape[-1] % group_size == 0, f"embedding dim {embs.shape[-1]} must be divisible by group_size={group_size}"

    orig_dtype = embs.dtype
    orig_shape = embs.shape
    x = embs.float().reshape(*orig_shape[:-1], orig_shape[-1] // group_size, group_size)
    if bits == 2:
        std = x.std(dim=-1, keepdim=True).clamp_min(1e-6)
        normed = (x / std).clamp(-1.8, 1.8)
        quant = (torch.round(normed + 0.5) - 0.5).clamp(-1.5, 1.5)
        return (quant * std).reshape(orig_shape).to(orig_dtype)

    qmax = float((1 << (bits - 1)) - 1)
    scale = x.abs().amax(dim=-1, keepdim=True).clamp_min(1e-6) / qmax
    quant = torch.round(x / scale).clamp(-qmax, qmax)
    return (quant * scale).reshape(orig_shape).to(orig_dtype)


def quantize_engram_rows(
    embs: torch.Tensor,
    bits: int,
    num_heads: int = QWEN4_NGRAM_HEADS,
    group_size: int | None = None,
) -> torch.Tensor:
    """
    Simulate per-head or groupwise symmetric quantization on gathered Engram embeddings (INT4 or 2-bit).
    """
    if bits >= 8:
        return embs
    if group_size is not None:
        return quantize_dequantize_groupwise(embs, bits=bits, group_size=group_size)
    head_dim = embs.shape[-1] // int(num_heads)
    return quantize_dequantize_groupwise(embs, bits=bits, group_size=head_dim)


def ple_head_bytes_fp8(ple_embedding: nn.Module) -> int:
    """
    Return the FP8 per-head embedding width in bytes (`128` on Qwen4, `160` on Qwen3.8).
    """
    return int(ple_embedding.ngram_embedding.weight.shape[-1])


def compute_qwen4_ngram_hash_ids(
    ple_embedding: torch.nn.Module,
    input_ids: torch.Tensor,
    cache=None,
    layer_idx: int | None = None,
) -> torch.Tensor:
    """
    Compute Qwen4 / Qwen3.8 Layer-2 multi-head bigram+trigram hash table indices without querying the LUT.

    When `cache` is provided, reads the trailing `context_len` token IDs from `state_idx=2` before
    updating `state_idx=2`, matching upstream `Qwen4{Moe,Exp}TextNGramEmbedding.forward`.

    Args:
        ple_embedding: Official `Qwen4{Moe,Exp}TextNGramEmbedding` module (`ple.ple_embedding`).
        input_ids: Token IDs of shape `(batch, seq_len)`.
        cache: Optional KV/conv cache exposing `has_previous_state`, `layers[lid].conv_states`, and `update_conv_state`.
        layer_idx: Optional decoder layer index (defaults to `ple_embedding.layer_idx` or `1`).

    Returns:
        Integer hash table offsets of shape `(batch, seq_len, total_heads)` on the LUT device.
    """
    lut_dev = ple_embedding.ngram_embedding.weight.device
    ids_dev = input_ids.long().to(lut_dev)
    lid = int(layer_idx if layer_idx is not None else getattr(ple_embedding, "layer_idx", 1))
    has_prev = cache is not None and cache.has_previous_state(lid, state_idx=2)
    cached_ctx = cache.layers[lid].conv_states[2] if has_prev else None

    if cached_ctx is not None:
        prev_ctx = cached_ctx.clone().long().to(lut_dev)
    else:
        prev_ctx = ids_dev.new_full((ids_dev.shape[0], ple_embedding.context_len), ple_embedding.eos_token_id)

    if cache is not None:
        cache_dev = cached_ctx.device if cached_ctx is not None else input_ids.device
        ids_to_cache = input_ids.long().to(cache_dev)
        if cached_ctx is None and ids_to_cache.shape[1] < ple_embedding.context_len:
            ids_to_cache = F.pad(
                ids_to_cache,
                (ple_embedding.context_len - ids_to_cache.shape[1], 0),
                value=ple_embedding.eos_token_id,
            )
        _ = cache.update_conv_state(ids_to_cache, lid, state_idx=2, conv_kernel_size=ple_embedding.context_len)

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
    cache=None,
    layer_idx: int | None = None,
    return_stats: bool = False,
) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor, int]:
    """
    Fetch Qwen4 Layer-2 Engram rows strictly at active `boundary_mask & valid_mask` positions via `ChunkLayer`.

    Uses `ChunkLayer`'s `next_mask` to index the host embedding table strictly on the 1D flat vector of
    active boundary slots (zero padded host gathers) before scattering back into `(B, max_chunks, D)`.
    """
    full_ngram_ids = compute_qwen4_ngram_hash_ids(ple_embedding, input_ids, cache=cache, layer_idx=layer_idx)
    lut_dev = full_ngram_ids.device
    chunk_ids, _, _, next_mask = chunk_layer(
        full_ngram_ids,
        boundary_mask.to(lut_dev),
        mask=valid_mask.to(lut_dev),
    )
    assert next_mask is not None, "ChunkLayer must return next_mask for padded batches"
    flat_ids = chunk_ids[next_mask]
    n_physical = int(flat_ids.shape[0])
    if n_physical > 0:
        flat_rows = ple_embedding.ngram_embedding(flat_ids).flatten(-2).to(target_device)
        out_dim = int(flat_rows.shape[-1])
        out_dtype = flat_rows.dtype
        gathered = torch.zeros(
            (chunk_ids.shape[0], chunk_ids.shape[1], out_dim),
            dtype=out_dtype,
            device=target_device,
        )
        gathered[next_mask.to(target_device)] = flat_rows
    else:
        n_heads = int(full_ngram_ids.shape[-1])
        emb_dim = int(ple_embedding.ngram_embedding.embedding_dim)
        gathered = torch.zeros(
            (chunk_ids.shape[0], chunk_ids.shape[1], n_heads * emb_dim),
            dtype=ple_embedding.ngram_embedding.weight.dtype,
            device=target_device,
        )
    if return_stats:
        return gathered, next_mask.to(target_device), n_physical
    return gathered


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
    excluded_ngram_order: int = 0
    ckpt_path: str = ""
    adapt_ple: bool = False
    resample_offset: int = 0


def build_batch_roll_donors(
    cluster_ids: list[str],
    offset: int = 1,
    strict_cluster_disjoint: bool = False,
) -> list[int]:
    """
    Assign each item in a batch a donor index from a strictly different cluster (for batch-roll resampling).
    """
    bsz = len(cluster_ids)
    assert bsz >= 2, "batch-roll resampling requires batch_size >= 2"
    donors: list[int] = []
    for i in range(bsz):
        chosen = None
        for step in range(offset, offset + bsz):
            cand = (i + step) % bsz
            if cand != i and cluster_ids[cand] != cluster_ids[i]:
                chosen = cand
                break
        if chosen is None:
            assert not strict_cluster_disjoint, (
                f"no cross-cluster donor available in batch for cluster={cluster_ids[i]!r}"
            )
            chosen = (i + offset) % bsz
            if chosen == i:
                chosen = (i + 1) % bsz
        donors.append(chosen)
    return donors


def build_uniform_matched_mask(valid_mask: torch.Tensor, target_counts: list[int]) -> torch.Tensor:
    """
    Build offline iso-count oracle masks matching exact per-sequence counts over scored prefix tokens `[0, n_val - 2]`.
    """
    bsz, seq_len = valid_mask.shape
    out = torch.zeros((bsz, seq_len), device=valid_mask.device, dtype=torch.bool)
    for i in range(bsz):
        valid_pos = torch.nonzero(valid_mask[i], as_tuple=False).squeeze(-1)
        n_val = int(valid_pos.numel())
        k = max(0, min(int(target_counts[i]), n_val))
        if k == 0 or n_val == 0:
            continue
        if k == 1:
            out[i, valid_pos[0]] = True
            continue
        hi = max(n_val - 2, 0) if (k < n_val and n_val > 1) else (n_val - 1)
        idx = torch.linspace(0, hi, steps=k, device=valid_mask.device).floor().long()
        idx = torch.unique(idx)
        out[i, valid_pos[idx]] = True
    return out


@dataclass
class _KVSessionState:
    """
    Mutable per-generation state bundle carrying router, dechunker, and lookup counters across KV decode steps.
    """

    routing_state: RoutingModuleState
    pre_dechunk_state: DeChunkState
    post_dechunk_state: DeChunkState
    ffill_pre_last: torch.Tensor
    ffill_post_last: torch.Tensor
    ffill_alpha_last: torch.Tensor
    step_positions: torch.Tensor
    active_step_mask: torch.Tensor
    per_item_prefill_hits: torch.Tensor
    per_item_decode_hits: torch.Tensor
    per_item_decode_steps: torch.Tensor
    lexical_content_count: torch.Tensor
    prefill_done: bool = False
    prefill_hits: int = 0
    prefill_total: int = 0
    decode_hits: int = 0
    decode_total: int = 0
    decode_step: int = 0
    forced_decode_schedule: torch.Tensor | None = None


def _dechunk_sparse_with_pad_guard(
    dechunk_layer: DeChunkLayer,
    chunk_vals: torch.Tensor,
    mask: torch.Tensor,
    p_score: torch.Tensor,
    valid_mask: torch.Tensor,
) -> torch.Tensor:
    """
    Run verbatim `DeChunkLayer` over sparse chunks, inserting a zero dummy boundary at `t=0` for left-padded rows.
    """
    b_prob = _to_boundary_prob_pair(p_score)
    if mask[:, 0].all():
        return dechunk_layer(chunk_vals.float(), mask, b_prob, mask=valid_mask)

    bsz, max_c, d_dim = chunk_vals.shape
    needs_pad = ~mask[:, 0]
    guarded_mask = mask.clone()
    guarded_mask[:, 0] = True
    guarded_prob = b_prob.clone()
    guarded_prob[needs_pad, 0, 0] = 0.0
    guarded_prob[needs_pad, 0, 1] = 1.0

    padded_vals = chunk_vals.new_zeros((bsz, max_c + 1, d_dim), dtype=torch.float32)
    for bi in range(bsz):
        if needs_pad[bi]:
            padded_vals[bi, 1 : max_c + 1] = chunk_vals[bi].float()
        else:
            padded_vals[bi, :max_c] = chunk_vals[bi].float()

    max_needed = int(guarded_mask.sum(dim=1).max().item())
    out = dechunk_layer(padded_vals[:, :max_needed], guarded_mask, guarded_prob, mask=valid_mask)
    return out * valid_mask.unsqueeze(-1).to(out.dtype)


def _normalize_left_pad_routing(
    p_zero: torch.Tensor,
    bpred_official: RoutingModuleOutput | None,
    valid_mask: torch.Tensor,
) -> tuple[torch.Tensor, RoutingModuleOutput | None]:
    """
    Force boundary probability `1.0` at each left-padded row's first valid token so prefill matches unpadded runs.
    """
    if valid_mask[:, 0].all():
        return p_zero, bpred_official

    bsz = valid_mask.shape[0]
    first_valid = valid_mask.long().argmax(dim=1)
    p_adj = p_zero.clone()
    b_prob = bpred_official.boundary_prob.clone() if bpred_official is not None else None
    b_mask = bpred_official.boundary_mask.clone() if bpred_official is not None else None
    sel_p = bpred_official.selected_probs.clone() if bpred_official is not None else None

    for bi in range(bsz):
        fv = int(first_valid[bi].item())
        if not valid_mask[bi, fv]:
            continue
        p_adj[bi, :fv] = 0.0
        p_adj[bi, fv] = 1.0
        if b_prob is not None and b_mask is not None and sel_p is not None:
            b_prob[bi, fv, 0] = 0.0
            b_prob[bi, fv, 1] = 1.0
            b_mask[bi, :fv] = False
            b_mask[bi, fv] = True
            sel_p[bi, fv, 0] = 1.0

    if bpred_official is None:
        return p_adj, None
    return p_adj, RoutingModuleOutput(boundary_prob=b_prob, boundary_mask=b_mask, selected_probs=sel_p)


class Qwen4ExtendedEngramController:
    """
    Non-invasive Layer-2 PLE wrapper supporting official `goombalab/hnet` `RoutingModule` +
    `DeChunkLayer`, Pre-/Post-Gate EMA and forward-fill, sparse CPU gather, INT4/INT2/GateRQ
    quantization, KV-cached stepwise decoding, and gate logging.
    """

    def __init__(
        self,
        model: Qwen4MoeForConditionalGeneration,
        ple_layer_idx: int | None = None,
        quant_group_size: int | None = None,
    ) -> None:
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
        self.quant_group_size = quant_group_size
        self.record_gate = False
        self.record_hidden = False
        self.force_dense = False
        self.seed = 42
        self.gate_records: list[dict] = []
        self.lookup_hits = 0
        self.physical_lookup_hits = 0
        self.lookup_total = 0
        self.forced_lookup_mask: torch.Tensor | None = None
        self.lexical_state: LexicalHeuristicState | None = None
        self.calibrated_mean_ple: torch.Tensor | None = None
        self.calibrated_mean_sha256: str = ""
        self.resample_donors: list[int] | None = None
        self.last_lookup_mask: torch.Tensor | None = None
        self.last_effective_alpha: torch.Tensor | None = None
        self.last_ple_rms: torch.Tensor | None = None
        self.last_resample_changed_frac: float | None = None
        self.last_gathered_row_rms: float | None = None
        self._kv_session: _KVSessionState | None = None
        self.ple.forward = self._wrapped_forward

    def begin_kv_session(
        self,
        batch_size: int,
        device: torch.device,
        dtype: torch.dtype | None = None,
        forced_decode_schedule: torch.Tensor | None = None,
    ) -> None:
        """
        Allocate per-generation KV-cached routing and dechunking state for `batch_size` sequences.
        """
        ple = self.ple
        ple_dim = int(ple.value_proj.in_features)
        hc_dim = int(ple.hc_count * ple.hidden_size)
        val_dtype = dtype if dtype is not None else next(ple.value_proj.parameters()).dtype

        self._kv_session = _KVSessionState(
            routing_state=RoutingModuleState(
                has_seen_tokens=torch.zeros(batch_size, device=device, dtype=torch.bool),
                last_hidden_state=torch.zeros((batch_size, ple.hidden_size), device=device, dtype=torch.float32),
            ),
            pre_dechunk_state=self.pre_dechunk_layer.allocate_inference_cache(batch_size, 1, device=device, dtype=torch.float32),
            post_dechunk_state=self.post_dechunk_layer.allocate_inference_cache(batch_size, 1, device=device, dtype=torch.float32),
            ffill_pre_last=torch.zeros((batch_size, ple_dim), device=device, dtype=val_dtype),
            ffill_post_last=torch.zeros((batch_size, hc_dim), device=device, dtype=val_dtype),
            ffill_alpha_last=torch.zeros((batch_size, ple.hc_count), device=device, dtype=torch.float32),
            step_positions=torch.zeros(batch_size, device=device, dtype=torch.long),
            active_step_mask=torch.ones(batch_size, device=device, dtype=torch.bool),
            per_item_prefill_hits=torch.zeros(batch_size, device=device, dtype=torch.long),
            per_item_decode_hits=torch.zeros(batch_size, device=device, dtype=torch.long),
            per_item_decode_steps=torch.zeros(batch_size, device=device, dtype=torch.long),
            lexical_content_count=torch.zeros(batch_size, device=device, dtype=torch.long),
            forced_decode_schedule=forced_decode_schedule.to(device=device, dtype=torch.bool) if forced_decode_schedule is not None else None,
        )

    def set_kv_active_mask(self, active_mask: torch.Tensor) -> None:
        """
        Mark which batch rows are still actively decoding (excludes finished post-EOS/post-newline rows from lookup stats).
        """
        if self._kv_session is not None:
            self._kv_session.active_step_mask.copy_(active_mask.to(device=self._kv_session.active_step_mask.device, dtype=torch.bool))

    def end_kv_session(self) -> dict[str, float | int | list[int]]:
        """
        Release active KV-cached routing state and return separate prefill and decode lookup statistics.
        """
        sess = self._kv_session
        self._kv_session = None
        if sess is None:
            return {
                "prefill_hits": 0,
                "prefill_total": 0,
                "decode_hits": 0,
                "decode_total": 0,
                "prefill_lookup_rate": 0.0,
                "decode_lookup_rate": 0.0,
                "per_item_prefill_hits": [],
                "per_item_decode_hits": [],
                "per_item_decode_steps": [],
            }
        return {
            "prefill_hits": int(sess.prefill_hits),
            "prefill_total": int(sess.prefill_total),
            "decode_hits": int(sess.decode_hits),
            "decode_total": int(sess.decode_total),
            "prefill_lookup_rate": float(sess.prefill_hits / max(sess.prefill_total, 1)),
            "decode_lookup_rate": float(sess.decode_hits / max(sess.decode_total, 1)),
            "per_item_prefill_hits": [int(v) for v in sess.per_item_prefill_hits.detach().cpu().tolist()],
            "per_item_decode_hits": [int(v) for v in sess.per_item_decode_hits.detach().cpu().tolist()],
            "per_item_decode_steps": [int(v) for v in sess.per_item_decode_steps.detach().cpu().tolist()],
        }

    def _quantize_gathered(self, embs: torch.Tensor, bits: int) -> torch.Tensor:
        """
        Quantize gathered multi-head embeddings on the target device without copying the full CPU LUT.
        """
        pe = self.ple.ple_embedding
        n_heads = int(getattr(pe, "ngram_size", 3) - 1) * int(getattr(pe, "heads_per_ngram", 8))
        return quantize_engram_rows(embs, bits=bits, num_heads=n_heads, group_size=self.quant_group_size)

    def reset_stats(self) -> None:
        """
        Reset accumulated lookup counters, transient batch diagnostics, and recorded gate batches.
        """
        self.gate_records.clear()
        self.lookup_hits = 0
        self.physical_lookup_hits = 0
        self.lookup_total = 0
        self.last_lookup_mask = None
        self.last_effective_alpha = None
        self.last_ple_rms = None
        self.last_resample_changed_frac = None
        self.last_gathered_row_rms = None

    def realized_lookup_rate(self) -> float:
        """
        Return empirical fraction of valid tokens that queried the 20.5B table.
        """
        return self.lookup_hits / max(self.lookup_total, 1)

    def physical_lookup_rate(self) -> float:
        """
        Return empirical fraction of physical host-LUT rows gathered per valid token.
        """
        return self.physical_lookup_hits / max(self.lookup_total, 1)

    def _signed_gate(self, embs: torch.Tensor, q_norm: torch.Tensor) -> torch.Tensor:
        """
        Compute official Qwen4 4-stream signed-sqrt sigmoid gate in FP32 matching training parity.
        """
        ple = self.ple
        k_norm = ple.norm_key(ple.key_proj(embs)).unflatten(-1, (ple.hc_count, ple.hidden_size)).float()
        gate = (k_norm * q_norm.float()).sum(dim=-1, keepdim=True) / math.sqrt(ple.hidden_size)
        gate = gate.abs().clamp_min(QWEN4_GATE_EPS).sqrt() * gate.sign()
        return torch.sigmoid(gate)

    def _finish_ple(self, gated_value: torch.Tensor, cache, conv_mask: torch.Tensor | None, kwargs: dict) -> torch.Tensor:
        """
        Apply Qwen4 PLE norm_conv, padding mask, and causal dilated ShortConv with output padding mask.
        """
        ple = self.ple
        gv_flat = gated_value.flatten(-2)
        gv_norm = ple.norm_conv(gv_flat)
        if conv_mask is not None:
            gv_flat = apply_mask_to_padding_states(gv_flat, conv_mask)
            gv_norm = apply_mask_to_padding_states(gv_norm, conv_mask)
        out = gv_flat + ple._short_conv(gv_norm, cache, **kwargs)
        return apply_mask_to_padding_states(out, conv_mask) if conv_mask is not None else out

    def _select_causal_mask(
        self,
        p_zero: torch.Tensor,
        bpred_official,
        alpha_mean: torch.Tensor | None,
        valid_mask: torch.Tensor,
        input_ids: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """
        Produce a strictly causal boolean lookup mask and boundary probability tensor without control leakage.
        """
        spec = self.spec
        bsz, seq_len = valid_mask.shape
        dev = valid_mask.device

        if spec.router in ("all", "remove_mean"):
            return valid_mask, valid_mask.float()
        if spec.router in ("off", "mean_only"):
            return torch.zeros_like(valid_mask), torch.zeros_like(valid_mask, dtype=torch.float32)
        if spec.router in LEXICAL_ROUTER_KINDS:
            assert input_ids is not None and self.lexical_state is not None, "lexical_state and input_ids required"
            mask = build_lexical_routing_mask(spec.router, input_ids, valid_mask, self.lexical_state)
            return mask, mask.float()
        if spec.router == "fixed_stride":
            stride = max(1, int(round(1.0 / max(spec.target_rate, 1e-4))))
            tok_pos = valid_mask.long().cumsum(dim=1) - 1
            mask = ((tok_pos % stride) == 0) & valid_mask
            return mask, mask.float()
        if spec.router == "causal_stride":
            rate = float(min(1.0, max(spec.target_rate, 1e-4)))
            tok_pos = valid_mask.long().cumsum(dim=1) - 1
            pos_f = tok_pos.to(torch.float64)
            mask = ((tok_pos == 0) | (torch.floor(pos_f * rate) > torch.floor((pos_f - 1.0) * rate))) & valid_mask
            return mask, mask.float()
        if spec.router in ("uniform_matched", "uniform_isocount_oracle"):
            assert self.forced_lookup_mask is not None, "forced_lookup_mask must be set for uniform_matched mode"
            mask = self.forced_lookup_mask.to(dev).bool() & valid_mask
            return mask, mask.float()
        if spec.router == "random_causal":
            gen = torch.Generator(device="cpu").manual_seed(self.seed + self.lookup_total)
            mask = (torch.rand((bsz, seq_len), generator=gen).to(dev) < spec.target_rate) & valid_mask
            first_v = valid_mask.long().argmax(dim=1)
            ar = torch.arange(bsz, device=dev)
            mask[ar, first_v] = valid_mask[ar, first_v]
            return mask, mask.float()
        if spec.router == "hnet_zero":
            mask = (p_zero >= spec.threshold) & valid_mask
            first_v = valid_mask.long().argmax(dim=1)
            ar = torch.arange(bsz, device=dev)
            mask[ar, first_v] = valid_mask[ar, first_v]
            return mask, p_zero
        if spec.router == "hnet_official":
            assert bpred_official is not None, "official_router must be attached before hnet_official mode"
            if spec.threshold > 0.0:
                probs = bpred_official.boundary_prob[..., 1]
                mask = (probs > spec.threshold) & valid_mask
                first_v = valid_mask.long().argmax(dim=1)
                ar = torch.arange(bsz, device=dev)
                mask[ar, first_v] = valid_mask[ar, first_v]
                return mask, bpred_official.boundary_prob
            return bpred_official.boundary_mask, bpred_official.boundary_prob
        if spec.router == "gate_oracle":
            assert alpha_mean is not None, "gate_oracle requires dense Layer-2 gate scores"
            mask = (alpha_mean >= spec.threshold) & valid_mask
            first_v = valid_mask.long().argmax(dim=1)
            ar = torch.arange(bsz, device=dev)
            mask[ar, first_v] = valid_mask[ar, first_v]
            return mask, alpha_mean
        raise ValueError(f"unknown router: {spec.router}")

    def _gated_value_from_sparse_chunks(
        self,
        embs_chunk: torch.Tensor,
        q_norm: torch.Tensor,
        mask: torch.Tensor,
        p_score: torch.Tensor,
        valid_mask: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """
        Apply quantization and Pre-/Post-Gate dechunking on sparse chunks, returning `(gated_value, effective_alpha)`.
        """
        spec = self.spec
        embs_q = self._quantize_gathered(embs_chunk, spec.bits).to(q_norm.dtype)
        self._last_prefill_pre: torch.Tensor | None = None
        self._last_prefill_post: torch.Tensor | None = None

        if spec.dechunk == "zero":
            embs_zero = scatter_chunked_zero(embs_q, mask)
            self._last_prefill_pre = embs_zero
            alpha_q = self._signed_gate(embs_zero, q_norm)
            gv = (alpha_q * self.ple.value_proj(embs_zero).float().unsqueeze(-2)).to(q_norm.dtype)
            m4 = mask.unsqueeze(-1).unsqueeze(-1)
            return gv * m4.to(gv.dtype), (alpha_q * m4.to(alpha_q.dtype)).squeeze(-1)

        if spec.dechunk_pos == "pre":
            if spec.dechunk == "ffill":
                embs_carried = expand_chunked_ffill(embs_q, mask)
            else:
                embs_carried = _dechunk_sparse_with_pad_guard(
                    self.pre_dechunk_layer, embs_q, mask, p_score, valid_mask,
                ).to(q_norm.dtype)
            self._last_prefill_pre = embs_carried
            alpha_q = self._signed_gate(embs_carried, q_norm)
            gv = (alpha_q * self.ple.value_proj(embs_carried).float().unsqueeze(-2)).to(q_norm.dtype)
            return gv, alpha_q.squeeze(-1)

        q_chunk, _, _, _ = self.chunk_layer(q_norm.flatten(-2), mask, mask=valid_mask)
        q_chunk_4d = q_chunk.unflatten(-1, (self.ple.hc_count, self.ple.hidden_size))
        alpha_c = self._signed_gate(embs_q, q_chunk_4d)
        gv_chunk = (alpha_c * self.ple.value_proj(embs_q).float().unsqueeze(-2)).flatten(-2)
        if spec.dechunk == "ffill":
            gv_out = expand_chunked_ffill(gv_chunk.to(q_norm.dtype), mask)
        else:
            gv_out = _dechunk_sparse_with_pad_guard(
                self.post_dechunk_layer, gv_chunk, mask, p_score, valid_mask,
            ).to(q_norm.dtype)
        self._last_prefill_post = gv_out
        eff_alpha = expand_chunked_ffill(alpha_c.squeeze(-1), mask)
        return gv_out.unflatten(-1, (self.ple.hc_count, self.ple.hidden_size)), eff_alpha

    def _compute_gated_value_dense(
        self,
        embs: torch.Tensor,
        q_norm: torch.Tensor,
        alpha_full: torch.Tensor,
        mask: torch.Tensor,
        p_score: torch.Tensor,
        valid_mask: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """
        Compute `(gated_value, effective_alpha)` from dense embeddings for full-rate, GateRQ, oracle, or logging.
        """
        spec = self.spec
        self._last_prefill_pre = None
        self._last_prefill_post = None
        if spec.router == "gaterq_mixed":
            embs_2b = self._quantize_gathered(embs, 2)
            a_2b = self._signed_gate(embs_2b, q_norm)
            hi = (a_2b.squeeze(-1).mean(dim=-1) >= spec.threshold).unsqueeze(-1)
            embs_mix = torch.where(hi, embs, embs_2b)
            a_mix = self._signed_gate(embs_mix, q_norm)
            gv_mix = (a_mix * self.ple.value_proj(embs_mix).float().unsqueeze(-2)).to(q_norm.dtype)
            return gv_mix, a_mix.squeeze(-1)

        embs_q = self._quantize_gathered(embs, spec.bits)
        if spec.router == "all" and spec.bits >= 8:
            gv_full = (alpha_full * self.ple.value_proj(embs_q).float().unsqueeze(-2)).to(q_norm.dtype)
            return gv_full, alpha_full.squeeze(-1)
        if spec.router == "all":
            alpha_q = self._signed_gate(embs_q, q_norm)
            gv_q = (alpha_q * self.ple.value_proj(embs_q).float().unsqueeze(-2)).to(q_norm.dtype)
            return gv_q, alpha_q.squeeze(-1)

        if spec.dechunk == "zero":
            alpha_q = alpha_full if spec.bits >= 8 else self._signed_gate(embs_q, q_norm)
            gv_all = (alpha_q * self.ple.value_proj(embs_q).float().unsqueeze(-2)).to(q_norm.dtype)
            m4 = mask.unsqueeze(-1).unsqueeze(-1)
            return gv_all * m4.to(gv_all.dtype), (alpha_q * m4.to(alpha_q.dtype)).squeeze(-1)

        if spec.dechunk_pos == "pre":
            if spec.dechunk == "ffill":
                embs_carried = forward_fill_chunk(embs_q, mask)
            else:
                embs_carried = dechunk_with_official_hnet(
                    embs_q, mask, p_score, valid_mask=valid_mask,
                    chunk_layer=self.chunk_layer, dechunk_layer=self.pre_dechunk_layer,
                )
            self._last_prefill_pre = embs_carried
            alpha_q = self._signed_gate(embs_carried, q_norm)
            gv_pre = (alpha_q * self.ple.value_proj(embs_carried).float().unsqueeze(-2)).to(q_norm.dtype)
            return gv_pre, alpha_q.squeeze(-1)

        alpha_q = alpha_full if spec.bits >= 8 else self._signed_gate(embs_q, q_norm)
        gv_all = alpha_q * self.ple.value_proj(embs_q).float().unsqueeze(-2)
        eff_alpha = forward_fill_chunk(alpha_q, mask).squeeze(-1)
        if spec.dechunk == "ffill":
            gv_out = forward_fill_chunk(gv_all.to(q_norm.dtype), mask)
        else:
            gv_out = dechunk_with_official_hnet(
                gv_all, mask, p_score, valid_mask=valid_mask,
                chunk_layer=self.chunk_layer, dechunk_layer=self.post_dechunk_layer,
            ).to(q_norm.dtype)
        self._last_prefill_post = gv_out.flatten(-2)
        return gv_out, eff_alpha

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

    def _record_step_diagnostics(
        self,
        lookup_mask: torch.Tensor,
        valid_mask: torch.Tensor,
        eff_alpha: torch.Tensor,
        output: torch.Tensor,
        row_rms: float | None = None,
    ) -> None:
        """
        Store per-batch lookup mask, effective carried gate, PLE RMS, and lookup counters.
        """
        self.lookup_hits += int(lookup_mask.sum().item())
        self.lookup_total += int(valid_mask.sum().item())
        self.last_lookup_mask = lookup_mask.detach()
        self.last_effective_alpha = eff_alpha.detach().float()
        self.last_ple_rms = output.detach().float().pow(2).mean(dim=-1).sqrt()
        self.last_gathered_row_rms = row_rms

    def _run_resample_forward(
        self,
        hidden_states: torch.Tensor,
        input_ids: torch.Tensor,
        cache,
        conv_mask: torch.Tensor | None,
        valid_mask: torch.Tensor,
        kwargs: dict,
    ) -> torch.Tensor:
        """
        Run batch-roll resample ablation on hashed n-gram IDs without copying the 20.48 GB LUT.
        """
        ple = self.ple
        full_ids = compute_qwen4_ngram_hash_ids(ple.ple_embedding, input_ids, cache=cache, layer_idx=self.ple_layer_idx)
        lut_dev = full_ids.device
        bsz, seq_len = input_ids.shape
        donors = self.resample_donors
        if donors is None:
            step = max(1, int(self.spec.resample_offset or 1))
            donors = [(i + step) % bsz for i in range(bsz)] if bsz >= 2 else [0]
        assert len(donors) == bsz, f"resample_donors len {len(donors)} != batch {bsz}"

        resampled_ids = torch.empty_like(full_ids)
        t_idx = torch.arange(seq_len, device=valid_mask.device)
        for i in range(bsz):
            d = int(donors[i])
            valid_pos = torch.nonzero(valid_mask[d], as_tuple=False).squeeze(-1)
            assert valid_pos.numel() > 0, f"donor {d} has no valid positions"
            shift = (valid_pos.numel() // 2 or 1) if (bsz == 1 and d == i) else 0
            pos_idx = valid_pos[(t_idx + shift) % valid_pos.numel()].to(lut_dev)
            resampled_ids[i] = full_ids[d, pos_idx]

        vm_lut = valid_mask.to(lut_dev)
        self.last_resample_changed_frac = float((resampled_ids[vm_lut] != full_ids[vm_lut]).float().mean().item())
        embs = ple.ple_embedding.ngram_embedding(resampled_ids).flatten(-2).to(hidden_states.device)
        row_rms = float(embs[valid_mask].float().pow(2).mean(dim=-1).sqrt().mean().item()) if valid_mask.any() else 0.0
        q_norm = ple.norm_query(hidden_states).unflatten(-1, (ple.hc_count, ple.hidden_size))
        embs_q = self._quantize_gathered(embs, self.spec.bits).to(q_norm.dtype)
        alpha_q = self._signed_gate(embs_q, q_norm)
        gv = (alpha_q * ple.value_proj(embs_q).float().unsqueeze(-2)).to(q_norm.dtype)
        output = self._finish_ple(gv, cache, conv_mask, kwargs)
        self.physical_lookup_hits += int(valid_mask.sum().item())
        self._record_step_diagnostics(valid_mask, valid_mask, alpha_q.squeeze(-1), output, row_rms=row_rms)
        return output

    def _seed_kv_session_from_prefill(
        self,
        h0_mean: torch.Tensor,
        valid_mask: torch.Tensor,
        lookup_mask: torch.Tensor,
        eff_alpha: torch.Tensor,
        input_ids: torch.Tensor | None = None,
    ) -> None:
        """
        Capture trailing prefill router, dechunker, and position states for subsequent KV decode steps.
        """
        sess = self._kv_session
        if sess is None or sess.prefill_done:
            return

        bsz = int(valid_mask.shape[0])
        ar = torch.arange(bsz, device=valid_mask.device)
        last_idx = valid_mask.long().cumsum(dim=1).argmax(dim=1)

        sess.routing_state.has_seen_tokens.copy_(valid_mask.any(dim=1))
        sess.routing_state.last_hidden_state.copy_(h0_mean[ar, last_idx].float())
        if getattr(self, "_last_prefill_pre", None) is not None:
            pre_last = self._last_prefill_pre[ar, last_idx]
            sess.pre_dechunk_state.last_value.copy_(pre_last.float())
            sess.ffill_pre_last.copy_(pre_last.to(sess.ffill_pre_last.dtype))
        if getattr(self, "_last_prefill_post", None) is not None:
            post_last = self._last_prefill_post[ar, last_idx]
            sess.post_dechunk_state.last_value.copy_(post_last.float())
            sess.ffill_post_last.copy_(post_last.to(sess.ffill_post_last.dtype))
        sess.ffill_alpha_last.copy_(eff_alpha[ar, last_idx].float())
        sess.step_positions.copy_(valid_mask.long().sum(dim=1))
        if self.spec.router == "lexical_content_stride" and self.lexical_state is not None and input_ids is not None:
            ns_pre = self.lexical_state.non_stopword_mask(input_ids).to(valid_mask.device) & valid_mask
            sess.lexical_content_count.copy_(ns_pre.long().sum(dim=1))
        sess.per_item_prefill_hits.copy_(lookup_mask.long().sum(dim=1))
        sess.prefill_hits += int(lookup_mask.sum().item())
        sess.prefill_total += int(valid_mask.sum().item())
        sess.prefill_done = True

    def _step_lexical_router_kv(
        self,
        input_ids: torch.Tensor,
        valid_step: torch.Tensor,
        sess: _KVSessionState,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """
        Compute one single-token KV decode routing decision for naive lexical/frequency heuristic routers.
        """
        assert self.lexical_state is not None, "lexical_state required for lexical KV decode"
        dev = valid_step.device
        is_first = sess.step_positions == 0
        if self.spec.router == "lexical_no_stopword":
            b_mask = (self.lexical_state.non_stopword_mask(input_ids)[:, 0].to(dev) | is_first) & valid_step
        elif self.spec.router == "lexical_content_stride":
            ns_step = self.lexical_state.non_stopword_mask(input_ids)[:, 0].to(dev) & valid_step
            b_mask = ((ns_step & ((sess.lexical_content_count % self.lexical_state.content_stride) == 0)) | is_first) & valid_step
            sess.lexical_content_count += ns_step.long()
        else:
            b_mask = (self.lexical_state.rare_token_mask(input_ids)[:, 0].to(dev) | is_first) & valid_step
        return b_mask, torch.stack((~b_mask, b_mask), dim=-1).float()

    def _step_periodic_or_random_kv(self, valid_step: torch.Tensor, sess: _KVSessionState) -> tuple[torch.Tensor, torch.Tensor]:
        """
        Compute one single-token KV decode mask for periodic, fractional causal stride, matched, or random routers.
        """
        spec, bsz, dev = self.spec, int(valid_step.shape[0]), valid_step.device
        if spec.router == "fixed_stride":
            stride = max(1, int(round(1.0 / max(spec.target_rate, 1e-4))))
            b_mask = ((sess.step_positions % stride) == 0) & valid_step
        elif spec.router == "causal_stride":
            rate = float(min(1.0, max(spec.target_rate, 1e-4)))
            pos_f = sess.step_positions.to(torch.float64)
            b_mask = ((sess.step_positions == 0) | (torch.floor(pos_f * rate) > torch.floor((pos_f - 1.0) * rate))) & valid_step
        elif spec.router in ("uniform_matched", "uniform_isocount_oracle"):
            if sess.forced_decode_schedule is not None and sess.decode_step < sess.forced_decode_schedule.shape[1]:
                b_mask = sess.forced_decode_schedule[:, sess.decode_step] & valid_step
            else:
                stride = max(1, int(round(1.0 / max(spec.target_rate, 1e-4))))
                b_mask = ((sess.step_positions % stride) == 0) & valid_step
        elif spec.router == "random_causal":
            gen = torch.Generator(device="cpu").manual_seed(self.seed + self.lookup_total)
            b_mask = (torch.rand(bsz, generator=gen).to(dev) < spec.target_rate) & valid_step
        else:
            raise ValueError(f"unsupported router in KV decode: {spec.router}")
        return b_mask, torch.stack((~b_mask, b_mask), dim=-1).float()

    def _step_router_kv(
        self,
        h0_mean_step: torch.Tensor,
        valid_step: torch.Tensor,
        sess: _KVSessionState,
        input_ids: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """
        Compute one single-token KV decode routing decision `(boundary_mask, boundary_prob)` for batch `B`.
        """
        spec, bsz, dev = self.spec, int(valid_step.shape[0]), valid_step.device
        if spec.router in LEXICAL_ROUTER_KINDS:
            assert input_ids is not None
            return self._step_lexical_router_kv(input_ids, valid_step, sess)
        if spec.router in ("all", "gaterq_mixed", "remove_mean"):
            sess.routing_state.last_hidden_state.copy_(h0_mean_step.float())
            sess.routing_state.has_seen_tokens.fill_(True)
            ones = valid_step.float()
            return valid_step, torch.stack((1.0 - ones, ones), dim=-1)
        if spec.router == "hnet_official":
            assert self.official_router is not None, "official_router required for hnet_official KV decode"
            r_out = self.official_router.step(h0_mean_step.float().unsqueeze(1), sess.routing_state)
            if spec.threshold > 0.0:
                b_mask = ((r_out.boundary_prob[..., 1] > spec.threshold) | (sess.step_positions == 0)) & valid_step
                return b_mask, r_out.boundary_prob
            return r_out.boundary_mask & valid_step, r_out.boundary_prob
        if spec.router == "hnet_zero":
            cos_sim = (F.normalize(sess.routing_state.last_hidden_state, dim=-1) * F.normalize(h0_mean_step.float(), dim=-1)).sum(dim=-1)
            p_t = torch.where(sess.routing_state.has_seen_tokens, ((1.0 - cos_sim) / 2.0).clamp(0.0, 1.0), torch.ones(bsz, device=dev))
            sess.routing_state.last_hidden_state.copy_(h0_mean_step.float())
            sess.routing_state.has_seen_tokens.fill_(True)
            return (p_t >= spec.threshold) & valid_step, torch.stack((1.0 - p_t, p_t), dim=-1)
        return self._step_periodic_or_random_kv(valid_step, sess)

    def _reconstruct_kv_step(
        self,
        embs_sel: torch.Tensor,
        q_norm: torch.Tensor,
        b_mask: torch.Tensor,
        b_prob: torch.Tensor,
        sess: _KVSessionState,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """
        Reconstruct `(gated_value, eff_alpha)` for a single `seq_len=1` decode step across all dechunk modes.
        """
        spec, ple = self.spec, self.ple
        bsz = int(b_mask.shape[0])
        h_dtype = q_norm.dtype
        ple_dim = int(ple.value_proj.in_features)

        if spec.router in ("all", "gaterq_mixed", "remove_mean") or spec.dechunk == "zero":
            embs_full = q_norm.new_zeros((bsz, 1, ple_dim))
            if b_mask.any():
                embs_full[b_mask, 0] = embs_sel
            if spec.router == "gaterq_mixed":
                embs_2b = self._quantize_gathered(embs_full, 2).to(h_dtype)
                a_2b = self._signed_gate(embs_2b, q_norm)
                hi = (a_2b.squeeze(-1).mean(dim=-1) >= spec.threshold).unsqueeze(-1)
                embs_full = torch.where(hi, embs_full, embs_2b)
            alpha_q = self._signed_gate(embs_full, q_norm)
            gv = (alpha_q * ple.value_proj(embs_full).float().unsqueeze(-2)).to(h_dtype)
            if spec.dechunk == "zero" and spec.router not in ("all", "gaterq_mixed", "remove_mean"):
                m4 = b_mask[:, None, None, None]
                return gv * m4.to(gv.dtype), (alpha_q * m4.to(alpha_q.dtype)).squeeze(-1)
            return gv, alpha_q.squeeze(-1)

        if spec.dechunk_pos == "pre":
            if spec.dechunk == "ffill":
                if b_mask.any():
                    sess.ffill_pre_last[b_mask] = embs_sel.to(sess.ffill_pre_last.dtype)
                embs_carried = sess.ffill_pre_last.unsqueeze(1).to(h_dtype)
            else:
                embs_carried = step_dechunk_layer(
                    self.pre_dechunk_layer, embs_sel.float().unsqueeze(1), b_mask, b_prob, sess.pre_dechunk_state,
                ).to(h_dtype)
            alpha_q = self._signed_gate(embs_carried, q_norm)
            return (alpha_q * ple.value_proj(embs_carried).float().unsqueeze(-2)).to(h_dtype), alpha_q.squeeze(-1)

        if b_mask.any():
            alpha_sel = self._signed_gate(embs_sel.unsqueeze(1), q_norm[b_mask])
            gv_sel = (alpha_sel * ple.value_proj(embs_sel.unsqueeze(1)).float().unsqueeze(-2)).flatten(-2)
            sess.ffill_alpha_last[b_mask] = alpha_sel[:, 0, :, 0].float()
        else:
            gv_sel = q_norm.new_zeros((0, 1, ple.hc_count * ple.hidden_size), dtype=torch.float32)

        if spec.dechunk == "ffill":
            if b_mask.any():
                sess.ffill_post_last[b_mask] = gv_sel[:, 0].to(sess.ffill_post_last.dtype)
            gv_out = sess.ffill_post_last.unsqueeze(1).to(h_dtype)
        else:
            gv_out = step_dechunk_layer(
                self.post_dechunk_layer, gv_sel.float(), b_mask, b_prob, sess.post_dechunk_state,
            ).to(h_dtype)
        return gv_out.unflatten(-1, (ple.hc_count, ple.hidden_size)), sess.ffill_alpha_last.unsqueeze(1)

    def _mean_only_output(self, hidden_states: torch.Tensor, valid_mask: torch.Tensor) -> torch.Tensor:
        """
        Broadcast calibrated Layer-2 PLE mean vector `mu` across valid tokens (zero on padding).
        """
        assert self.calibrated_mean_ple is not None, "calibrated_mean_ple must be set before mean_only/remove_mean"
        mu = self.calibrated_mean_ple.to(device=hidden_states.device, dtype=hidden_states.dtype).view(1, 1, -1)
        return mu.expand_as(hidden_states) * valid_mask.unsqueeze(-1).to(hidden_states.dtype)

    def _run_kv_decode_step(
        self,
        hidden_states: torch.Tensor,
        input_ids: torch.Tensor,
        cache,
        conv_mask: torch.Tensor | None,
        valid_mask: torch.Tensor,
        kwargs: dict,
    ) -> torch.Tensor:
        """
        Execute one `seq_len=1` KV-cached decode step with `state_idx=2` n-gram history and sparse gather.
        """
        ple, spec, sess = self.ple, self.spec, self._kv_session
        assert sess is not None
        valid_step = valid_mask[:, 0] & sess.active_step_mask.to(valid_mask.device)

        if spec.router in ("off", "mean_only"):
            out = (
                torch.zeros_like(hidden_states)
                if spec.router == "off"
                else self._mean_only_output(hidden_states, valid_step.unsqueeze(1))
            )
            zero_a = torch.zeros((*input_ids.shape, ple.hc_count), device=hidden_states.device, dtype=torch.float32)
            sess.per_item_decode_steps += valid_step.long()
            sess.decode_total += int(valid_step.sum().item())
            sess.step_positions += valid_step.long()
            sess.decode_step += 1
            self._record_step_diagnostics(torch.zeros_like(valid_step.unsqueeze(1)), valid_step.unsqueeze(1), zero_a, out, row_rms=0.0)
            return out

        h0_mean_step = hidden_states[:, 0].unflatten(-1, (ple.hc_count, ple.hidden_size)).mean(dim=-2)
        b_mask, b_prob = self._step_router_kv(h0_mean_step, valid_step, sess, input_ids=input_ids)

        # Always advance state_idx=2 token history even on skipped steps so future n-gram hashes stay exact.
        full_ids = compute_qwen4_ngram_hash_ids(ple.ple_embedding, input_ids, cache=cache, layer_idx=self.ple_layer_idx)
        lut_dev = full_ids.device
        ple_dim = int(ple.value_proj.in_features)
        if b_mask.any():
            sel_ids = full_ids[b_mask.to(lut_dev), 0]
            self.physical_lookup_hits += int(sel_ids.shape[0])
            raw_sel = ple.ple_embedding.ngram_embedding(sel_ids).flatten(-2).to(hidden_states.device)
            bits = 8 if spec.router == "gaterq_mixed" else spec.bits
            embs_sel = self._quantize_gathered(raw_sel, bits).to(hidden_states.dtype)
            row_rms = float(raw_sel.float().pow(2).mean(dim=-1).sqrt().mean().item())
        else:
            embs_sel = hidden_states.new_zeros((0, ple_dim))
            row_rms = 0.0

        q_norm = ple.norm_query(hidden_states).unflatten(-1, (ple.hc_count, ple.hidden_size))
        gv, eff_alpha = self._reconstruct_kv_step(embs_sel, q_norm, b_mask, b_prob, sess)
        output = self._finish_ple(gv, cache, conv_mask, kwargs)
        if spec.router == "remove_mean":
            output = output - self._mean_only_output(hidden_states, valid_step.unsqueeze(1))

        sess.per_item_decode_hits += b_mask.long()
        sess.per_item_decode_steps += valid_step.long()
        sess.decode_hits += int(b_mask.sum().item())
        sess.decode_total += int(valid_step.sum().item())
        sess.step_positions += valid_step.long()
        sess.decode_step += 1
        self._record_step_diagnostics(b_mask.unsqueeze(1), valid_step.unsqueeze(1), eff_alpha, output, row_rms=row_rms)
        return output

    def _run_sparse_forward(
        self,
        hidden_states: torch.Tensor,
        input_ids: torch.Tensor,
        cache,
        conv_mask: torch.Tensor | None,
        valid_mask: torch.Tensor,
        h0_mean: torch.Tensor,
        p_zero: torch.Tensor,
        bpred_official,
        kwargs: dict,
    ) -> torch.Tensor:
        """
        Execute true sparse CPU gather + quantization + dechunking and log effective batch diagnostics.
        """
        ple = self.ple
        lookup_mask, p_score = self._select_causal_mask(p_zero, bpred_official, None, valid_mask, input_ids=input_ids)
        embs_chunk, next_mask, n_physical = sparse_gather_qwen4_engram(
            ple.ple_embedding,
            input_ids,
            lookup_mask,
            valid_mask,
            self.chunk_layer,
            hidden_states.device,
            cache=cache,
            layer_idx=self.ple_layer_idx,
            return_stats=True,
        )
        assert n_physical == int(lookup_mask.sum().item()), (
            f"physical host gather count {n_physical} != logical boundary count {int(lookup_mask.sum().item())}"
        )
        self.physical_lookup_hits += n_physical
        row_rms = (
            float(embs_chunk[next_mask].float().pow(2).mean(dim=-1).sqrt().mean().item())
            if n_physical > 0
            else 0.0
        )
        q_norm = ple.norm_query(hidden_states).unflatten(-1, (ple.hc_count, ple.hidden_size))
        gv, eff_alpha = self._gated_value_from_sparse_chunks(embs_chunk, q_norm, lookup_mask, p_score, valid_mask)
        output = self._finish_ple(gv, cache, conv_mask, kwargs)
        self._seed_kv_session_from_prefill(h0_mean, valid_mask, lookup_mask, eff_alpha, input_ids=input_ids)
        self._record_step_diagnostics(lookup_mask, valid_mask, eff_alpha, output, row_rms=row_rms)
        return output

    def _run_dense_forward(
        self,
        hidden_states: torch.Tensor,
        input_ids: torch.Tensor,
        cache,
        conv_mask: torch.Tensor | None,
        valid_mask: torch.Tensor,
        h0_mean: torch.Tensor,
        p_zero: torch.Tensor,
        bpred_official,
        kwargs: dict,
    ) -> torch.Tensor:
        """
        Execute dense LUT lookup path for full-rate, GateRQ, oracle, or gate-logging passes.
        """
        ple = self.ple
        if self._kv_session is not None and hasattr(ple.ple_embedding, "ngram_embedding"):
            full_ids = compute_qwen4_ngram_hash_ids(ple.ple_embedding, input_ids, cache=cache, layer_idx=self.ple_layer_idx)
            embs = ple.ple_embedding.ngram_embedding(full_ids).flatten(-2).to(hidden_states.device)
        else:
            ple_dev = ple.ple_embedding.ngram_embedding.weight.device
            embs = ple.ple_embedding(input_ids.to(ple_dev), cache, **kwargs).to(hidden_states.device)
        row_rms = float(embs[valid_mask].float().pow(2).mean(dim=-1).sqrt().mean().item()) if valid_mask.any() else 0.0
        q_norm = ple.norm_query(hidden_states).unflatten(-1, (ple.hc_count, ple.hidden_size))
        alpha = self._signed_gate(embs, q_norm)
        alpha_mean = alpha.squeeze(-1).mean(dim=-1)

        if self.spec.router in ("off", "mean_only"):
            lookup_mask = torch.zeros_like(valid_mask)
            eff_alpha = torch.zeros((*input_ids.shape, ple.hc_count), device=hidden_states.device, dtype=torch.float32)
            output = (
                torch.zeros_like(hidden_states)
                if self.spec.router == "off"
                else self._mean_only_output(hidden_states, valid_mask)
            )
        elif self.spec.router == "remove_mean":
            lookup_mask = valid_mask
            gv, eff_alpha = self._compute_gated_value_dense(embs, q_norm, alpha, lookup_mask, p_zero, valid_mask)
            output = self._finish_ple(gv, cache, conv_mask, kwargs) - self._mean_only_output(hidden_states, valid_mask)
        elif self.spec.router == "gaterq_mixed":
            lookup_mask = valid_mask
            gv, eff_alpha = self._compute_gated_value_dense(embs, q_norm, alpha, lookup_mask, p_zero, valid_mask)
            output = self._finish_ple(gv, cache, conv_mask, kwargs)
        else:
            lookup_mask, p_score = self._select_causal_mask(p_zero, bpred_official, alpha_mean, valid_mask, input_ids=input_ids)
            gv, eff_alpha = self._compute_gated_value_dense(embs, q_norm, alpha, lookup_mask, p_score, valid_mask)
            output = self._finish_ple(gv, cache, conv_mask, kwargs)

        self.physical_lookup_hits += int(valid_mask.sum().item())
        self._seed_kv_session_from_prefill(h0_mean, valid_mask, lookup_mask, eff_alpha, input_ids=input_ids)
        self._record_step_diagnostics(lookup_mask, valid_mask, eff_alpha, output, row_rms=row_rms)
        if self.record_gate:
            self._record_gate_batch(input_ids, valid_mask, alpha, alpha_mean, p_zero, bpred_official, h0_mean, output, hidden_states)
        return output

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
        valid_mask = conv_mask.bool() if conv_mask is not None else torch.ones(input_ids.shape, device=hidden_states.device, dtype=torch.bool)
        self.last_resample_changed_frac = None

        if self._kv_session is not None and self._kv_session.prefill_done and input_ids.shape[1] == 1:
            return self._run_kv_decode_step(hidden_states, input_ids, cache, conv_mask, valid_mask, kwargs)
        if self.spec.router in ("off", "mean_only") and not self.record_gate:
            out = (
                torch.zeros_like(hidden_states)
                if self.spec.router == "off"
                else self._mean_only_output(hidden_states, valid_mask)
            )
            zero_a = torch.zeros((*input_ids.shape, ple.hc_count), device=hidden_states.device, dtype=torch.float32)
            if self._kv_session is not None and not self._kv_session.prefill_done:
                self._kv_session.prefill_total += int(valid_mask.sum().item())
                self._kv_session.step_positions.copy_(valid_mask.long().sum(dim=1))
                self._kv_session.prefill_done = True
            self._record_step_diagnostics(torch.zeros_like(valid_mask), valid_mask, zero_a, out, row_rms=0.0)
            return out
        if self.spec.router == "resample":
            return self._run_resample_forward(hidden_states, input_ids, cache, conv_mask, valid_mask, kwargs)

        h0_mean = hidden_states.unflatten(-1, (ple.hc_count, ple.hidden_size)).mean(dim=-2)
        p_zero = compute_hnet_cosine_boundary_score(h0_mean)
        bpred_official = self.official_router(h0_mean.float(), mask=valid_mask) if self.official_router is not None else None
        p_zero, bpred_official = _normalize_left_pad_routing(p_zero, bpred_official, valid_mask)

        sparse_routers = (
            "hnet_official", "hnet_zero", "fixed_stride", "causal_stride",
            "random_causal", "uniform_matched", "uniform_isocount_oracle",
        ) + LEXICAL_ROUTER_KINDS
        can_sparse = (
            not self.record_gate and not self.force_dense
            and self.spec.router in sparse_routers and hasattr(ple.ple_embedding, "ngram_embedding")
        )
        if can_sparse:
            return self._run_sparse_forward(hidden_states, input_ids, cache, conv_mask, valid_mask, h0_mean, p_zero, bpred_official, kwargs)
        return self._run_dense_forward(hidden_states, input_ids, cache, conv_mask, valid_mask, h0_mean, p_zero, bpred_official, kwargs)


class _StopAfterMeanCalibration(Exception):
    """
    Internal control-flow signal halting forward immediately after Layer-2 PLE during `mean_only` calibration.
    """


class _MeanCalCollector:
    """
    Accumulates valid-token Layer-2 PLE outputs in float64 and early-exits before Layer 2 MLP/later layers.
    """

    def __init__(self, controller: Qwen4ExtendedEngramController, dim: int) -> None:
        self.controller = controller
        self.acc = torch.zeros(dim, dtype=torch.float64)
        self.n_tokens = 0

    def __call__(self, hidden_states: torch.Tensor, input_ids: torch.Tensor, cache, conv_mask=None, **kwargs):
        vm = conv_mask.bool() if conv_mask is not None else torch.ones(input_ids.shape, device=hidden_states.device, dtype=torch.bool)
        out = self.controller._orig_forward(hidden_states, input_ids, cache, conv_mask=conv_mask, **kwargs)
        self.acc = self.acc + out.detach().float()[vm].to(device="cpu", dtype=torch.float64).sum(dim=0)
        self.n_tokens += int(vm.sum().item())
        raise _StopAfterMeanCalibration()


def calibrate_qwen4_mean_ple(
    model,
    tokenizer,
    controller: Qwen4ExtendedEngramController,
    cal_texts: list[str],
    *,
    batch_size: int = 16,
    max_length: int = 256,
) -> tuple[torch.Tensor, dict[str, object]]:
    """
    Calibrate Wang et al. (2026) constant Layer-2 PLE mean vector `mu` on disjoint unlabeled calibration docs.
    """
    from evaluation.engram_adapters import input_device  # noqa: PLC0415

    ple = controller.ple
    dim = int(ple.hc_count * ple.hidden_size)
    col = _MeanCalCollector(controller, dim)
    in_dev = input_device(model)

    ple.forward = col
    try:
        for start in range(0, len(cal_texts), batch_size):
            enc = tokenizer(
                cal_texts[start : start + batch_size],
                return_tensors="pt",
                padding=True,
                truncation=True,
                max_length=max_length,
            )
            with torch.no_grad():
                try:
                    model.model.language_model(
                        input_ids=enc["input_ids"].to(in_dev),
                        attention_mask=enc["attention_mask"].to(in_dev),
                        use_cache=False,
                    )
                except _StopAfterMeanCalibration:
                    pass
    finally:
        ple.forward = controller._wrapped_forward

    assert col.n_tokens > 0, "mean_only calibration saw zero valid tokens"
    mu = (col.acc / float(col.n_tokens)).to(torch.float32)
    mu_sha = hashlib.sha256(mu.numpy().tobytes()).hexdigest()
    per_stream = mu.view(int(ple.hc_count), int(ple.hidden_size)).norm(dim=-1).tolist()
    controller.calibrated_mean_ple = mu
    controller.calibrated_mean_sha256 = mu_sha
    meta: dict[str, object] = {
        "n_docs": len(cal_texts),
        "n_tokens": int(col.n_tokens),
        "max_length": int(max_length),
        "mu_l2_norm": float(mu.norm().item()),
        "per_stream_l2_norm": [float(v) for v in per_stream],
        "mu_sha256": mu_sha,
    }
    return mu, meta


def benchmark_sparse_cpu_lookup(
    model: Qwen4MoeForConditionalGeneration,
    input_ids: torch.Tensor,
    rates: tuple[float, ...] = (1.0, 0.5, 0.25, 0.125),
    repeats: int = 20,
) -> list[dict[str, float]]:
    """
    Benchmark real wall-clock CPU gather + PCIe GPU transfer on the live CPU-pinned FP8 Engram table
    (`head_bytes=128` on Qwen4, `head_bytes=160` on Qwen3.8) across sparse lookup rates.
    """
    tc = getattr(getattr(model, "config", None), "text_config", getattr(model, "config", None))
    ple_ids = getattr(tc, "ple_layer_ids", None)
    ple_layer_idx = int(ple_ids[0]) - 1 if ple_ids else 1
    pe = model.model.language_model.layers[ple_layer_idx].ple.ple_embedding
    lut = pe.ngram_embedding
    assert lut.weight.device.type == "cpu", "expected CPU-pinned Engram LUT"
    head_bytes = ple_head_bytes_fp8(pe)

    with torch.no_grad():
        full_ngram_ids = compute_qwen4_ngram_hash_ids(pe, input_ids)

    bsz, seq_len, n_heads = full_ngram_ids.shape
    flat_ids = full_ngram_ids.reshape(bsz * seq_len, n_heads)
    total_toks = bsz * seq_len
    use_cuda_sync = input_ids.device.type == "cuda"
    results = []
    for rate in rates:
        count = max(1, int(round(total_toks * rate)))
        sel_ids = flat_ids[:count].contiguous()
        for _ in range(3):
            _ = lut(sel_ids).to(input_ids.device, non_blocking=False)
        if use_cuda_sync:
            torch.cuda.synchronize()

        t0 = time.perf_counter()
        for _ in range(repeats):
            gathered = lut(sel_ids).to(input_ids.device, non_blocking=False).flatten(-2)
        if use_cuda_sync:
            torch.cuda.synchronize()
        ms = (time.perf_counter() - t0) * 1000.0 / repeats
        bytes_fp8 = count * n_heads * head_bytes
        results.append({
            "lookup_rate": float(rate),
            "queried_tokens": int(count),
            "total_tokens": int(total_toks),
            "head_bytes_fp8": int(head_bytes),
            "kb_per_token": float(n_heads * head_bytes / 1024.0),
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
