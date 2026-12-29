"""
Unit and integration tests for `facebook/blt-7b` RoPE capacity extension, Pass-B single-pass
`" A".." D"` MC & incremental-patch PopQA byte decode, and Pass-C multi-stage representation suite.
"""

from __future__ import annotations

import copy
import importlib
import json
import os
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace

import numpy as np
import pytest
from safetensors.torch import save_file
import torch
import torch.nn as nn

from data.acl_benchmark_datasets import assign_paws_sentence_clusters
from evaluation.acl_blt_scorers import (
    BLT_REPR_STAGES,
    _decode_blt_popqa_batch,
    blt_letter_byte_ids,
    extend_blt_patch_lengths,
    linear_cka,
    patch_blt_rows_isolated,
    score_blt_popqa,
    score_blt_repr_suite,
    score_blt_single_letter_mc,
)
from evaluation.analyze_hnet_routing import resolve_hnet_routing_paths
from evaluation.audit_blt_engram import (
    CPUHashEmbedding,
    _estimate_safetensors_weight_bytes,
    _load_blt_safetensors_weights,
    _resolve_blt_lut_device,
    _wrap_blt_cpu_hash_embeddings,
    blt_compute_device,
)
from evaluation.audit_semiotic_semantics import _load_or_init_semiotic_payload, resolve_semiotic_paths
from evaluation.engram_adapters import (
    BLTByteHashEngramController,
    _precompute_blt_freqs_cis,
    ensure_blt_rope_capacity,
    input_device,
    spacebyte_utf8_boundary_mask,
)
from evaluation.eval_acl_blt_suite import (
    _SimpleBLTHashHook,
    _build_blt_hook,
    _merge_blt_output,
    _score_blt_continuations_strict,
    _strip_blt_repr_per_item,
    resolve_blt_isolated_patching,
)
from evaluation.form_meaning_collectors import BLTResampleOrQuantHashHook
from evaluation.qwen4_router_ops import ModeSpec
from evaluation.train_hnet_blt import (
    OfficialHNetBLTEngram,
    _BLTComputeHashHook,
    _blt_accum_step,
    _install_global_grad_checkpoint,
    _restore_global_grad_checkpoint,
    resolve_blt_grad_checkpoint,
    train_official_hnet_blt_lm,
)


class _MockBLTTokenizer:
    """
    Minimal UTF-8 byte tokenizer matching Meta `BltTokenizer` (`OFFSET = 4`, `bos_id = 1`, `eos_id = 2`).
    """

    bos_id = 1
    eos_id = 2
    offsetting_special_char = 4

    def encode(self, text: str, add_bos: bool = True, add_eos: bool = False) -> list[int]:
        out = [self.bos_id] if add_bos else []
        out.extend(b + self.offsetting_special_char for b in text.encode("utf-8"))
        if add_eos:
            out.append(self.eos_id)
        return out

    def decode(self, ids: list[int]) -> str:
        raw = bytes(int(i) - self.offsetting_special_char for i in ids if int(i) >= self.offsetting_special_char)
        return raw.decode("utf-8", errors="ignore")


class _MockBLTPatcher:
    """
    Causal deterministic space-boundary patcher matching `Patcher.patch(..., include_next_token=True)`.
    """

    def __init__(self, offset: int = 4) -> None:
        self.offset = int(offset)
        self.call_count = 0

    def patch(self, tokens: torch.Tensor, include_next_token: bool = True) -> tuple[torch.Tensor, None]:
        self.call_count += 1
        bsz, seq_len = tokens.shape
        target_sum = seq_len + (1 if include_next_token else 0)
        space_id = ord(" ") + self.offset
        rows: list[list[int]] = []
        for bi in range(bsz):
            starts = [0, 1]
            row_ids = tokens[bi].cpu().tolist()
            for t in range(2, seq_len):
                if row_ids[t - 1] == space_id:
                    starts.append(t)
            lens = [starts[i + 1] - starts[i] for i in range(len(starts) - 1)]
            lens.append(target_sum - starts[-1])
            rows.append(lens)
        max_p = max(len(r) for r in rows)
        out = torch.zeros((bsz, max_p), dtype=torch.long, device=tokens.device)
        for bi, r in enumerate(rows):
            out[bi, : len(r)] = torch.tensor(r, dtype=torch.long, device=tokens.device)
        return out, None


class _MockRotaryEmbedding(nn.Module):
    """
    Matches `bytelatent.base_transformer.RotaryEmbedding` real `[max_seqlen, head_dim//2, 2, 2]` buffer.
    """

    def __init__(self, theta: float, head_dim: int, max_seqlen: int) -> None:
        super().__init__()
        self.theta = float(theta)
        self.head_dim = int(head_dim)
        self.max_seqlen = int(max_seqlen)
        self.register_buffer("freqs_cis", _precompute_blt_freqs_cis(head_dim, max_seqlen, theta), persistent=False)


class _CausalResidualBlock(nn.Module):
    """
    Strictly causal self-attention block so right padding cannot leak into earlier byte positions.
    """

    def __init__(self, dim: int) -> None:
        super().__init__()
        self.dim = int(dim)
        self.q = nn.Linear(dim, dim, bias=False)
        self.k = nn.Linear(dim, dim, bias=False)
        self.v = nn.Linear(dim, dim, bias=False)
        self.o = nn.Linear(dim, dim, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        t = x.shape[1]
        scores = torch.matmul(self.q(x), self.k(x).transpose(-2, -1)) * (self.dim**-0.5)
        causal = torch.tril(torch.ones((t, t), device=x.device, dtype=torch.bool))
        scores = scores.masked_fill(~causal.unsqueeze(0), -1e9)
        return x + 0.15 * self.o(torch.matmul(torch.softmax(scores, dim=-1), self.v(x)))


def _mock_byte_group_hash(tokens: torch.Tensor, group_size: int, hash_func_nb: int = 0, max_hash: int = 128) -> torch.Tensor:
    """
    Deterministic causal rolling byte n-gram hash matching upstream `byte_group_hash_function`.
    """
    bsz, seq_len = tokens.shape
    prefix = torch.zeros((bsz, group_size - 1), dtype=torch.long, device=tokens.device)
    padded = torch.cat((prefix, tokens), dim=1)
    windows = padded.unfold(1, group_size, 1)
    powers = torch.tensor([(131 + hash_func_nb) ** i for i in range(group_size)], dtype=torch.long, device=tokens.device)
    return (windows * powers).sum(dim=-1) % int(max_hash)


def _mock_compute_hash_embeddings(
    local_encoder_tokens: torch.Tensor,
    local_encoder,
    encoder_hash_tok_embedding,
    encoder_hash_byte_group_nb_functions: int,
    encoder_hash_byte_group_size: list,
    encoder_hash_byte_group_vocab: int,
) -> torch.Tensor:
    """
    Reference BLT `compute_hash_embeddings` summing all active byte hash tables into `tok_embeddings`.
    """
    base = local_encoder.tok_embeddings(local_encoder_tokens)
    acc = torch.zeros_like(base)
    idx = 0
    for f_nb in range(encoder_hash_byte_group_nb_functions):
        for g_size in encoder_hash_byte_group_size:
            h_ids = _mock_byte_group_hash(local_encoder_tokens, int(g_size), f_nb, encoder_hash_byte_group_vocab)
            acc = acc + encoder_hash_tok_embedding[idx](h_ids)
            idx += 1
    return base + acc


def _patch_ids_from_lengths(patch_lengths: torch.Tensor, seq_len: int) -> torch.Tensor:
    """
    Map byte positions `0..seq_len-1` to patch indices matching `bytelatent.model.blt.patch_ids_from_lengths`.
    """
    bsz = patch_lengths.shape[0]
    cum = torch.cat((torch.zeros((bsz, 1), dtype=torch.long, device=patch_lengths.device), patch_lengths.cumsum(dim=-1)), dim=-1)
    ar = torch.arange(seq_len, device=patch_lengths.device)
    return (cum.unsqueeze(-1) <= ar).sum(dim=-2) - 1


class _MockLocalEncoder(nn.Module):
    def __init__(self, vocab_size: int, dim: int, head_dim: int, max_seqlen: int) -> None:
        super().__init__()
        self.dim = dim
        self.tok_embeddings = nn.Embedding(vocab_size, dim)
        self.rope_embeddings = _MockRotaryEmbedding(10000.0, head_dim, max_seqlen)
        self.layers = nn.ModuleList([_CausalResidualBlock(dim), _CausalResidualBlock(dim)])

    def forward(self, x: torch.Tensor, *, patch_ids: torch.Tensor) -> torch.Tensor:
        for layer in self.layers:
            x = layer(x)
        return x


class _MockGlobalLayer(nn.Module):
    """
    Causal global block matching upstream `TransformerBlock.forward(h, freq_cis, tok_idx=..., mask=..., attn_impl=...)`.
    """

    def __init__(self, dim: int) -> None:
        super().__init__()
        self.block = _CausalResidualBlock(dim)

    def forward(
        self,
        h: torch.Tensor,
        freq_cis: torch.Tensor | None = None,
        tok_idx: torch.Tensor | None = None,
        mask=None,
        attn_impl: str = "sdpa",
    ) -> torch.Tensor:
        assert attn_impl in ("sdpa", "flex_attention")
        out = self.block(h)
        if freq_cis is not None:
            scale = 1.0 + 0.01 * freq_cis[: h.shape[1]].mean()
            out = out * scale.to(out.dtype)
        if tok_idx is not None:
            assert tok_idx.shape[0] == h.shape[1]
        if mask is not None:
            assert isinstance(mask, str)
        return out


class _MockGlobalTransformer(nn.Module):
    def __init__(self, dim_in: int, dim_global: int, head_dim: int, max_seqlen: int) -> None:
        super().__init__()
        self.proj_in = nn.Linear(dim_in, dim_global, bias=False)
        self.rope_embeddings = _MockRotaryEmbedding(10000.0, head_dim, max_seqlen)
        self.layers = nn.ModuleList([_MockGlobalLayer(dim_global), _MockGlobalLayer(dim_global)])

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.proj_in(x)
        seq_len = h.shape[1]
        freq_cis = self.rope_embeddings.freqs_cis[:seq_len]
        tok_idx = torch.arange(seq_len, device=h.device, dtype=torch.long)
        for layer in self.layers:
            h = layer(h, freq_cis, tok_idx=tok_idx, mask="causal", attn_impl="sdpa")
        return h


class _MockLocalDecoder(nn.Module):
    def __init__(self, dim: int, dim_global: int, vocab_size: int, head_dim: int, max_seqlen: int) -> None:
        super().__init__()
        self.proj_g = nn.Linear(dim_global, dim, bias=False)
        self.rope_embeddings = _MockRotaryEmbedding(10000.0, head_dim, max_seqlen)
        self.layers = nn.ModuleList([_CausalResidualBlock(dim), _CausalResidualBlock(dim)])
        self.norm = nn.LayerNorm(dim)
        self.output = nn.Linear(dim, vocab_size, bias=False)

    def forward(self, byte_h: torch.Tensor, patch_h: torch.Tensor) -> torch.Tensor:
        h = byte_h + 0.2 * self.proj_g(patch_h)
        for layer in self.layers:
            h = layer(h)
        return self.output(self.norm(h))


class _MockBLTModel(nn.Module):
    """
    Synthetic `ByteLatentTransformer` with 6 byte hash tables (`n=3..8`), causal encoder/global/decoder, and RoPE.
    """

    def __init__(self, blt_mod, vocab_size: int = 264, dim: int = 64, dim_global: int = 128, max_seqlen: int = 256) -> None:
        super().__init__()
        self._blt_mod = blt_mod
        self.patching_mode = "entropy"
        self.patch_size = 4
        self.encoder_hash_byte_group_nb_functions = 1
        self.encoder_hash_byte_group_size = [3, 4, 5, 6, 7, 8]
        self.encoder_hash_byte_group_vocab = 128
        self.encoder_hash_tok_embedding = nn.ModuleList([nn.Embedding(128, dim) for _ in range(6)])
        for emb in self.encoder_hash_tok_embedding:
            nn.init.normal_(emb.weight, std=0.1)

        self.local_encoder = _MockLocalEncoder(vocab_size, dim, head_dim=16, max_seqlen=max_seqlen)
        self.global_transformer = _MockGlobalTransformer(dim, dim_global, head_dim=32, max_seqlen=max_seqlen // 2)
        self.local_decoder = _MockLocalDecoder(dim, dim_global, vocab_size, head_dim=16, max_seqlen=max_seqlen)

    def forward(self, tokens: torch.Tensor, patch_lengths: torch.Tensor) -> torch.Tensor:
        bsz, seq_len = tokens.shape
        patch_ids = _patch_ids_from_lengths(patch_lengths, seq_len)
        embeds = self._blt_mod.compute_hash_embeddings(
            local_encoder_tokens=tokens,
            local_encoder=self.local_encoder,
            encoder_hash_tok_embedding=self.encoder_hash_tok_embedding,
            encoder_hash_byte_group_nb_functions=self.encoder_hash_byte_group_nb_functions,
            encoder_hash_byte_group_size=self.encoder_hash_byte_group_size,
            encoder_hash_byte_group_vocab=self.encoder_hash_byte_group_vocab,
        )
        h_enc = self.local_encoder(embeds, patch_ids=patch_ids)

        num_p = patch_lengths.shape[1]
        pooled = torch.zeros((bsz, num_p, h_enc.shape[-1]), dtype=h_enc.dtype, device=h_enc.device)
        counts = torch.zeros((bsz, num_p, 1), dtype=h_enc.dtype, device=h_enc.device)
        pooled.scatter_add_(1, patch_ids.unsqueeze(-1).expand_as(h_enc), h_enc)
        counts.scatter_add_(1, patch_ids.unsqueeze(-1), torch.ones((bsz, seq_len, 1), dtype=h_enc.dtype, device=h_enc.device))
        h_glob = self.global_transformer(pooled / counts.clamp_min(1.0))

        dec_pids = _patch_ids_from_lengths(patch_lengths[:, 1:], seq_len)
        gathered = torch.gather(h_glob, 1, dec_pids.unsqueeze(-1).expand(-1, -1, h_glob.shape[-1]))
        return self.local_decoder(h_enc, gathered)


def _make_blt_bundle():
    blt_mod = SimpleNamespace(
        byte_group_hash_function=_mock_byte_group_hash,
        compute_hash_embeddings=_mock_compute_hash_embeddings,
    )
    torch.manual_seed(41)
    model = _MockBLTModel(blt_mod, dim=64, dim_global=128, max_seqlen=256).eval()
    return model, _MockBLTTokenizer(), _MockBLTPatcher(), blt_mod


def test_ensure_blt_rope_capacity_extends_real_rotation_buffers() -> None:
    """
    Verify `ensure_blt_rope_capacity` extends BLT real `[L, head_dim//2, 2, 2]` RoPE buffers preserving prefix values.
    """
    model, _, _, _ = _make_blt_bundle()
    enc_prefix = model.local_encoder.rope_embeddings.freqs_cis[:256].clone()
    glob_prefix = model.global_transformer.rope_embeddings.freqs_cis[:128].clone()

    ensure_blt_rope_capacity(model, min_encoder_bytes=1024, min_global_patches=512)

    assert model.local_encoder.rope_embeddings.freqs_cis.shape == (1024, 8, 2, 2)
    assert model.local_decoder.rope_embeddings.freqs_cis.shape == (1024, 8, 2, 2)
    assert model.global_transformer.rope_embeddings.freqs_cis.shape == (512, 16, 2, 2)
    assert model.local_encoder.rope_embeddings.max_seqlen == 1024
    assert model.global_transformer.rope_embeddings.max_seqlen == 512
    assert float((model.local_encoder.rope_embeddings.freqs_cis[:256] - enc_prefix).abs().max().item()) < 1e-5
    assert float((model.global_transformer.rope_embeddings.freqs_cis[:128] - glob_prefix).abs().max().item()) < 1e-5


def test_score_blt_single_letter_mc_matches_2byte_continuation_nll() -> None:
    """
    Verify single-pass `" A".." D"` BLT byte scoring matches 4-pass 2-byte continuation NLL identically.
    """
    model, tokenizer, patcher, blt_mod = _make_blt_bundle()
    assert blt_letter_byte_ids(tokenizer).tolist() == [ord(c) + 4 for c in ("A", "B", "C", "D")]

    rows = [
        {
            "item_id": f"mmlu_{i}",
            "subject": "physics" if i % 2 == 0 else "history",
            "prompt": f"Question {i}: Which physical constant governs photon energy?\nA. Planck\nB. Avogadro\nC. Boltzmann\nD. Faraday\nAnswer:",
            "label": i % 4,
            "cluster_id": f"c_{i}",
        }
        for i in range(8)
    ]

    single = score_blt_single_letter_mc(model, tokenizer, patcher, blt_mod, None, rows, batch_size=3, max_bytes=1024)
    prompts = [r["prompt"] for r in rows for _ in range(4)]
    conts = [letter for _ in rows for letter in ("A", "B", "C", "D")]
    nlls, _ = _score_blt_continuations_strict(
        model, tokenizer, patcher, blt_mod, None, prompts, conts, batch_size=4, max_bytes=1024, normalize_by_bytes=False,
    )
    cont_preds = [int(np.argmin(nlls[4 * i : 4 * i + 4])) for i in range(len(rows))]

    assert single["per_item_pred"] == cont_preds
    assert "accuracy_subject_macro" in single
    assert single["n_items"] == 8


def test_extend_blt_patch_lengths_and_score_blt_popqa() -> None:
    """
    Verify `extend_blt_patch_lengths` invariants and incremental-patch PopQA decoding with cache reuse.
    """
    pl = torch.tensor([[1, 3, 2], [1, 4, 0], [1, 2, 3]], dtype=torch.long)
    flags = torch.tensor([False, True, True], dtype=torch.bool)
    ext = extend_blt_patch_lengths(pl, flags)
    assert ext.shape == (3, 4)
    assert torch.equal(ext.sum(dim=1), pl.sum(dim=1) + 1)
    assert torch.all(ext[:, 0] == 1)
    assert ext[0].tolist() == [1, 3, 3, 0]
    assert ext[1].tolist() == [1, 4, 1, 0]
    assert ext[2].tolist() == [1, 2, 3, 1]

    model, tokenizer, patcher, blt_mod = _make_blt_bundle()
    demos = [
        {"question": "What is the capital of France?", "possible_answers": ["Paris"]},
        {"question": "Who wrote Hamlet?", "possible_answers": ["William Shakespeare"]},
    ]
    rows = [
        {
            "item_id": f"pop_{i}",
            "question": f"What is the occupation of person {i}?",
            "possible_answers": ["physicist", "scientist"],
            "pop_quartile": i % 4,
            "is_unambiguous_question": True,
        }
        for i in range(8)
    ]
    prompt_cache: dict = {}
    res_on = score_blt_popqa(
        model, tokenizer, patcher, blt_mod, None, demos, rows,
        batch_size=4, max_new_bytes=8, prompt_patch_cache=prompt_cache,
    )
    calls_after_first = patcher.call_count
    # 8 prompt items + 8 items * 8 exact per-step decode repatches.
    assert calls_after_first == len(rows) + len(rows) * 8

    hook_stride = _SimpleBLTHashHook("fixed_stride", 4, 4, blt_mod.byte_group_hash_function)
    res_stride = score_blt_popqa(
        model, tokenizer, patcher, blt_mod, hook_stride, demos, rows,
        batch_size=4, max_new_bytes=8, prompt_patch_cache=prompt_cache,
    )
    # Prompt patches are served from prompt_cache, so only the 8 * 8 decode steps invoke patcher.patch.
    assert patcher.call_count == calls_after_first + len(rows) * 8
    assert set(res_on["by_popularity_quartile"].keys()) == {"Q1", "Q2", "Q3", "Q4"}
    assert 0.15 <= res_stride["realized_lookup_rate"] <= 0.40


def _make_blt_repr_fixtures() -> tuple[list[dict], list[dict], list[dict], dict[str, list[str]], list[dict]]:
    """
    Build realistic synthetic Few-NERD, WiC, FLORES+, and PAWS fixtures for BLT Pass-C tests.
    """
    few_nerd_rows = []
    entity_words = [("Paris", 0), ("Einstein", 1), ("UNESCO", 2)]
    for i in range(18):
        ent, cid = entity_words[i % 3]
        txt = f"Report {i}: analysts visited {ent} during the winter summit."
        c0 = txt.index(ent)
        few_nerd_rows.append(
            {
                "text": txt,
                "char_start": c0,
                "char_end": c0 + len(ent),
                "coarse_id": cid,
                "sentence_id": f"sent_{i}",
            }
        )

    wic_train = [
        {
            "sentence1": f"The {i} bank approved the mortgage loan.",
            "sentence2": f"Another {i} bank offered lower interest." if i % 2 == 1 else f"Boaters reached the river bank {i}.",
            "start1": len(f"The {i} "),
            "end1": len(f"The {i} bank"),
            "start2": len(f"Another {i} ") if i % 2 == 1 else len("Boaters reached the river "),
            "end2": len(f"Another {i} bank") if i % 2 == 1 else len("Boaters reached the river bank"),
            "label": i % 2,
            "cluster_id": f"wc_tr_{i}",
        }
        for i in range(12)
    ]
    flores = {
        "eng_Latn": [f"Modern climate instruments measure ocean temperatures across basin {i}." for i in range(8)],
        "cmn_Hans": [f"现代气候仪器测量第{i}号盆地的海洋温度。" for i in range(8)],
        "arb_Arab": [f"تقيس أجهزة المناخ الحديثة درجات حرارة المحيط في الحوض {i}." for i in range(8)],
    }
    paws_rows = [
        {
            "item_id": f"paws_{i}",
            "sentence1": f"The committee reviewed proposal {i} before noon.",
            "sentence2": f"Before noon, the committee reviewed proposal {i}." if i % 2 == 1 else f"Proposal {i} reviewed the committee before noon.",
            "label": i % 2,
        }
        for i in range(12)
    ]
    return few_nerd_rows, wic_train, wic_train[:8], flores, paws_rows


def test_score_blt_repr_suite_and_output_merge_schema(tmp_path: Path) -> None:
    """
    Verify Pass-C BLT multi-stage repr suite (`enc_out..dec_out`), `order_le6_int4`, linear CKA, and merge schema.
    """
    model, tokenizer, patcher, blt_mod = _make_blt_bundle()
    few_nerd_rows, wic_train, wic_val, flores, paws_rows = _make_blt_repr_fixtures()
    assign_paws_sentence_clusters(paws_rows)

    patch_cache: dict = {}
    res_on, ref_flores = score_blt_repr_suite(
        model, tokenizer, patcher, blt_mod, None,
        is_off=False, few_nerd_rows=few_nerd_rows, wic_train=wic_train, wic_val=wic_val,
        flores_by_lang=flores, paws_train=paws_rows[:6], paws_val=paws_rows[6:], stages=BLT_REPR_STAGES,
        batch_size=4, max_bytes=512, patch_cache=patch_cache, ref_flores=None,
    )
    hook_n6 = _build_blt_hook("order_le6_int4", model, tmp_path, blt_mod, torch.device("cpu"))
    assert isinstance(hook_n6, _SimpleBLTHashHook) and hook_n6.max_ngram_order == 6

    res_n6, _ = score_blt_repr_suite(
        model, tokenizer, patcher, blt_mod, hook_n6,
        is_off=False, few_nerd_rows=few_nerd_rows, wic_train=wic_train, wic_val=wic_val,
        flores_by_lang=flores, paws_train=paws_rows[:6], paws_val=paws_rows[6:], stages=BLT_REPR_STAGES,
        batch_size=4, max_bytes=512, patch_cache=patch_cache, ref_flores=ref_flores,
    )

    for stage in BLT_REPR_STAGES:
        assert stage in res_on["few_nerd"]["pools"]["final"]
        assert stage in res_on["wic"]["layers"]
        assert stage in res_on["flores"]["pairs"]["eng_Latn__cmn_Hans"]
        assert stage in res_on["paws"]["layers"]
        cka_val = res_n6["flores"]["cka_vs_on"]["eng_Latn"][stage]
        assert 0.0 <= cka_val <= 1.0001

    assert abs(linear_cka(ref_flores["eng_Latn"]["global_out"], ref_flores["eng_Latn"]["global_out"]) - 1.0) < 1e-6
    stripped = _strip_blt_repr_per_item(res_on)
    assert "fewnerd_final_global_out_knn1" in stripped and "wic_global_out_probe" in stripped and "paws_global_out_probe" in stripped

    merged_file = tmp_path / "blt_7b_acl_suite.json"
    _merge_blt_output(merged_file, "facebook/blt-7b", {"repr": {"modes": {"on": res_on}}})
    loaded = json.loads(merged_file.read_text(encoding="utf-8"))
    assert loaded["model_id"] == "facebook/blt-7b" and "repr" in loaded["passes"]


class _ScriptedByteDecodeModel(nn.Module):
    """
    Deterministic BLT stub emitting scripted UTF-8 byte targets while recording every `patch_lengths` passed to forward.
    """

    def __init__(self, prompt_sigs: list[tuple[int, ...]], target_seqs: list[list[int]], vocab_size: int = 264) -> None:
        super().__init__()
        self._dummy = nn.Parameter(torch.zeros(1))
        self.by_sig = dict(zip(prompt_sigs, target_seqs))
        self.vocab_size = int(vocab_size)
        self.seen_patches: list[tuple[torch.Tensor, torch.Tensor]] = []
        self.step = 0

    def forward(self, tokens: torch.Tensor, patch_lengths: torch.Tensor) -> torch.Tensor:
        self.seen_patches.append((tokens.detach().cpu().clone(), patch_lengths.detach().cpu().clone()))
        bsz, seq_len = tokens.shape
        logits = torch.full((bsz, seq_len, self.vocab_size), -10.0, device=tokens.device)
        for bi in range(bsz):
            sig = tuple(int(v) for v in tokens[bi, :16].tolist())
            seq = self.by_sig[sig]
            tok_id = seq[min(self.step, len(seq) - 1)]
            logits[bi, :, tok_id] = 10.0
        self.step += 1
        return logits


class _ParentMaxSeqlenTransformer(nn.Module):
    """
    Mirrors upstream `BaseTransformer.forward` calling `rope_embeddings(seqlen=self.max_seqlen, tok_idx=tok_idx)`.
    """

    def __init__(self, max_seqlen: int = 4096, head_dim: int = 16) -> None:
        super().__init__()
        self.max_seqlen = int(max_seqlen)
        self.rope_embeddings = _MockRotaryEmbedding(10000.0, head_dim, max_seqlen)

    def forward_rope(self, seq_len: int) -> torch.Tensor:
        tok_idx = torch.arange(seq_len, dtype=torch.long)
        return self.rope_embeddings.freqs_cis[: self.max_seqlen][tok_idx]


def test_blt_parent_max_seqlen_exact_popqa_repatch_scoped_isolation_and_spacebyte_utf8(tmp_path: Path) -> None:
    """
    Verify parent `BaseTransformer.max_seqlen` RoPE extension > 4096, exact PopQA step repatching on ASCII & UTF-8,
    scoped Pass A/B/C isolated patching defaults, and ASCII vs UTF-8 lead-byte SpaceByte masks.
    """
    # Parent max_seqlen extension above 4,096 patches prevents IndexError during long-context RoPE slice.
    parent = _ParentMaxSeqlenTransformer(max_seqlen=4096, head_dim=16)
    wrapper = nn.Module()
    wrapper.max_seqlen = 4096
    wrapper.local_encoder = _ParentMaxSeqlenTransformer(max_seqlen=4096, head_dim=16)
    wrapper.local_decoder = _ParentMaxSeqlenTransformer(max_seqlen=4096, head_dim=16)
    wrapper.global_transformer = parent
    ensure_blt_rope_capacity(wrapper, min_encoder_bytes=16384, min_global_patches=5000)
    assert wrapper.max_seqlen >= 16384 and parent.max_seqlen >= 5000
    assert parent.forward_rope(4200).shape == (4200, 8, 2, 2)

    # Exact PopQA step-by-step repatching matches patch_blt_rows_isolated on ASCII and multi-byte UTF-8.
    tok, patcher = _MockBLTTokenizer(), _MockBLTPatcher()
    targets = [tok.encode(" New York\n", add_bos=False), tok.encode(" S\u00e3o Paulo\n", add_bos=False)]
    prompts = [tok.encode("Question: City?\nAnswer:", add_bos=True), tok.encode("Question: Capital?\nAnswer:", add_bos=True)]
    scripted = _ScriptedByteDecodeModel([tuple(p[:16]) for p in prompts], targets)
    init_pl = [patcher.patch(torch.tensor([p], dtype=torch.long), include_next_token=True)[0][0] for p in prompts]
    decoded = _decode_blt_popqa_batch(scripted, tok, patcher, None, prompts, init_pl, max_new_bytes=14, dev=torch.device("cpu"))
    assert decoded[0].strip() == "New York" and decoded[1].strip() == "S\u00e3o Paulo"
    for seen_toks, seen_pl in scripted.seen_patches[1:]:
        valid = seen_toks != tok.eos_id
        expected_pl = patch_blt_rows_isolated(seen_toks, valid, patcher, torch.device("cpu"))
        assert torch.equal(seen_pl, expected_pl)

    # Isolated patching defaults to True across all passes (`shared`, `axis`, `repr`, `orders`).
    assert resolve_blt_isolated_patching("auto", "shared") is True
    assert resolve_blt_isolated_patching("auto", "axis") is True
    assert resolve_blt_isolated_patching("auto", "repr") is True
    assert resolve_blt_isolated_patching("no", "shared") is False

    # spacebyte_utf8_ffill_int4 implements verbatim BLT find_space_patch_start_ids (+1 shift); spacebyte_pred_utf8 is unshifted.
    from evaluation.engram_adapters import spacebyte_unshifted_utf8_boundary_mask

    model, _, _, blt_mod = _make_blt_bundle()
    hook_ascii = _build_blt_hook("spacebyte_ffill_int4", model, tmp_path, blt_mod, torch.device("cpu"))
    hook_utf8 = _build_blt_hook("spacebyte_utf8_ffill_int4", model, tmp_path, blt_mod, torch.device("cpu"))
    hook_pred = _build_blt_hook("spacebyte_pred_utf8_ffill_int4", model, tmp_path, blt_mod, torch.device("cpu"))
    assert hook_ascii.router == "spacebyte" and hook_utf8.router == "spacebyte_utf8" and hook_pred.router == "spacebyte_pred_utf8"

    sample_ids = torch.tensor([tok.encode("a \u4f60\u597d S\u00e3o", add_bos=True)], dtype=torch.long)
    sample_valid = torch.ones_like(sample_ids, dtype=torch.bool)
    mask_utf8 = spacebyte_utf8_boundary_mask(sample_ids, sample_valid, byte_offset=4)[0].tolist()
    assert mask_utf8[0] is True and mask_utf8[1] is True
    raw_bytes = [int(i) - 4 for i in sample_ids[0].tolist()[1:]]
    # Verbatim SpaceByte (+1 shift): a space followed by a UTF-8 lead byte opens a patch on the byte AFTER the space.
    space_idx = raw_bytes.index(ord(" ")) + 1
    assert mask_utf8[space_idx + 1] is True

    mask_pred = spacebyte_unshifted_utf8_boundary_mask(sample_ids, sample_valid, byte_offset=4)[0].tolist()
    for pos, byte_val in enumerate(raw_bytes, start=1):
        if 0x80 <= byte_val < 0xC0:
            assert mask_pred[pos] is False
        elif byte_val >= 0xC0:
            assert mask_pred[pos] is True


def test_all_evaluation_shell_launchers_parse_against_python_cli(tmp_path: Path) -> None:
    """
    Verify every `scripts/evaluation/*.sh` launcher expands cleanly under `bash` and passes its module's `parse_args()`.
    """
    repo_root = Path(__file__).resolve().parents[1]
    stub = tmp_path / "capture_argv.py"
    stub.write_text("#!/usr/bin/env python3\nimport json, sys\nprint(json.dumps(sys.argv[1:]))\n", encoding="utf-8")
    stub.chmod(0o755)

    extra_paths = [
        str(repo_root / "src"),
        str(repo_root / "third_party" / "Engram"),
        str(repo_root / "third_party" / "ConceptMoE"),
        str(repo_root / "third_party" / "hnet"),
        str(repo_root / "third_party" / "blt"),
    ]
    for p in extra_paths:
        if p not in sys.path:
            sys.path.insert(0, p)

    env = {**os.environ, "PYTHON": str(stub)}
    checked = 0
    for sh_path in sorted((repo_root / "scripts" / "evaluation").glob("*.sh")):
        raw = subprocess.check_output(["bash", str(sh_path)], env=env, cwd=repo_root, text=True).strip()
        argv = json.loads(raw)
        assert argv[0] == "-m", f"{sh_path.name} did not invoke python -m: {argv}"
        mod = importlib.import_module(argv[1])
        if hasattr(mod, "parse_args"):
            orig_argv = sys.argv
            try:
                sys.argv = [argv[1], *argv[2:]]
                mod.parse_args()
            finally:
                sys.argv = orig_argv
            checked += 1

    # Also verify space-separated PASSES quoting on both ACL suite launchers.
    for suite_sh in ("eval_acl_qwen4_suite.sh", "eval_acl_blt_suite.sh"):
        raw = subprocess.check_output(
            ["bash", str(repo_root / "scripts" / "evaluation" / suite_sh)],
            env={**env, "PASSES": "shared axis"},
            cwd=repo_root,
            text=True,
        ).strip()
        argv = json.loads(raw)
        assert "shared axis" in argv
    assert checked >= 14


def _clone_blt_with_cpu_hash_embeddings(model: _MockBLTModel) -> _MockBLTModel:
    """
    Deep-copy a BLT model and replace `encoder_hash_tok_embedding` entries with zero-copy `CPUHashEmbedding`.
    """
    cloned = copy.deepcopy(model).eval()
    orig_ptrs = [int(t.weight.data_ptr()) for t in cloned.encoder_hash_tok_embedding]
    _wrap_blt_cpu_hash_embeddings(cloned)
    for tbl, ptr in zip(cloned.encoder_hash_tok_embedding, orig_ptrs):
        assert isinstance(tbl, CPUHashEmbedding) and isinstance(tbl, nn.Embedding)
        assert tbl.weight.device.type == "cpu" and not tbl.weight.requires_grad
        assert int(tbl.weight.data_ptr()) == ptr
    return cloned


def test_cpu_hash_embedding_bit_exact_parity_across_all_blt_hooks() -> None:
    """
    Verify bit-exact `torch.equal` parity between `nn.Embedding` and `CPUHashEmbedding` across all 5 BLT call paths.
    """
    ref_model, tok, patcher, blt_mod = _make_blt_bundle()
    cpu_model = _clone_blt_with_cpu_hash_embeddings(ref_model)
    cpu_model._blt_mod = blt_mod

    seqs = [tok.encode("The quick brown fox jumps over the lazy dog.", add_bos=True), tok.encode("S\u00e3o Paulo \u4f60\u597d world!", add_bos=True)]
    max_len = max(len(s) for s in seqs)
    tokens = torch.full((2, max_len), tok.eos_id, dtype=torch.long)
    valid = torch.zeros((2, max_len), dtype=torch.bool)
    for i, s in enumerate(seqs):
        tokens[i, : len(s)] = torch.tensor(s, dtype=torch.long)
        valid[i, : len(s)] = True
    pl, _ = patcher.patch(tokens, include_next_token=True)

    # 1. Raw BLT compute_hash_embeddings + full model forward.
    with torch.no_grad():
        assert torch.equal(ref_model(tokens, pl), cpu_model(tokens, pl))

    # 2. BLTByteHashEngramController across dense, stride+ffill+int4, order-pruned, and off.
    c_ref = BLTByteHashEngramController(ref_model, byte_offset=4, byte_group_sizes=[3, 4, 5, 6, 7, 8])
    c_cpu = BLTByteHashEngramController(cpu_model, byte_offset=4, byte_group_sizes=[3, 4, 5, 6, 7, 8])
    for sp in (
        ModeSpec("on", "all", "zero", 8),
        ModeSpec("stride4_int4", "fixed_stride", "ffill", 4, 0.0, 0.25, max_ngram_order=6),
        ModeSpec("off", "off", "zero", 8),
    ):
        for c in (c_ref, c_cpu):
            c.spec, c.current_byte_ids, c.current_valid_mask = sp, tokens, valid
        with torch.no_grad():
            assert torch.equal(ref_model(tokens, pl), cpu_model(tokens, pl))
    c_ref.detach()
    c_cpu.detach()

    # 3-5. _BLTComputeHashHook, _SimpleBLTHashHook, and BLTResampleOrQuantHashHook.
    torch.manual_seed(51)
    hnet_mod = OfficialHNetBLTEngram(d_model=64, bits=4, max_ngram_order=6, byte_group_sizes=[3, 4, 5, 6, 7, 8]).eval()
    hooks = (
        _BLTComputeHashHook(hnet_mod, blt_mod.byte_group_hash_function),
        _SimpleBLTHashHook("spacebyte_utf8", 4, 4, blt_mod.byte_group_hash_function, max_ngram_order=6),
        BLTResampleOrQuantHashHook(blt_mod.byte_group_hash_function, mode="int4_all", bits=4),
        BLTResampleOrQuantHashHook(blt_mod.byte_group_hash_function, mode="resample", bits=8, resample_offset=1),
    )
    orig_fn = blt_mod.compute_hash_embeddings
    try:
        for hk in hooks:
            hk.valid_mask = valid
            blt_mod.compute_hash_embeddings = hk
            with torch.no_grad():
                assert torch.equal(ref_model(tokens, pl), cpu_model(tokens, pl))
    finally:
        blt_mod.compute_hash_embeddings = orig_fn


def test_blt_compute_device_and_resolve_lut_device_policy(tmp_path: Path) -> None:
    """
    Verify `blt_compute_device` ignores CPU hash tables and `_resolve_blt_lut_device` implements the 60% VRAM auto rule.
    """
    # Register encoder_hash_tok_embedding BEFORE local_encoder so naive next(model.parameters()) would return cpu.
    mod = nn.Module()
    mod.encoder_hash_tok_embedding = nn.ModuleList([CPUHashEmbedding(16, 8, torch.zeros(16, 8))])
    mod.local_encoder = nn.Module()
    mod.local_encoder.tok_embeddings = nn.Embedding(16, 8, device="meta")
    assert next(mod.parameters()).device.type == "cpu"
    assert blt_compute_device(mod).type == "meta"
    assert input_device(mod).type == "meta"

    # Fallback returns first CUDA param when local_encoder is absent.
    cuda0 = torch.device("cuda", 0)
    stub = SimpleNamespace(parameters=lambda: iter([SimpleNamespace(device=torch.device("cpu")), SimpleNamespace(device=cuda0)]))
    assert blt_compute_device(stub) == cuda0

    gib = 1024**3
    blt7b_bytes = int(21.51 * 1e9)
    blt1b_bytes = int(9.00 * 1e9)
    assert _resolve_blt_lut_device(blt7b_bytes, cuda0, "auto", total_vram_bytes=23 * gib) == torch.device("cpu")
    assert _resolve_blt_lut_device(blt1b_bytes, cuda0, "auto", total_vram_bytes=23 * gib) == cuda0
    assert _resolve_blt_lut_device(blt7b_bytes, cuda0, "auto", total_vram_bytes=40 * gib) == cuda0
    assert _resolve_blt_lut_device(blt7b_bytes, cuda0, "auto", total_vram_bytes=80 * gib) == cuda0
    assert _resolve_blt_lut_device(blt7b_bytes, cuda0, "auto", total_vram_bytes=102 * gib) == cuda0
    assert _resolve_blt_lut_device(blt7b_bytes, cuda0, "cpu", total_vram_bytes=102 * gib) == torch.device("cpu")
    assert _resolve_blt_lut_device(blt7b_bytes, cuda0, "cuda", total_vram_bytes=23 * gib) == cuda0
    with pytest.raises(ValueError):
        _resolve_blt_lut_device(blt7b_bytes, torch.device("cpu"), "cuda")

    # End-to-end safetensors header sizing + direct CPU LUT load into a meta-initialized model.
    ref_model, _, _, blt_mod = _make_blt_bundle()
    ckpt_file = tmp_path / "model.safetensors"
    save_file({k: v.detach().cpu() for k, v in ref_model.state_dict().items()}, str(ckpt_file))
    from safetensors import safe_open  # noqa: PLC0415

    with safe_open(str(ckpt_file), framework="pt", device="cpu") as fh:
        est_bf16 = _estimate_safetensors_weight_bytes(fh, torch.bfloat16)
    assert est_bf16 > 0

    with torch.device("meta"):
        meta_model = _MockBLTModel(blt_mod, dim=64, dim_global=128, max_seqlen=256)
    lut_dev = _load_blt_safetensors_weights(meta_model, ckpt_file, torch.device("cpu"), torch.float32, "cpu")
    assert lut_dev == torch.device("cpu")
    assert all(isinstance(t, CPUHashEmbedding) for t in meta_model.encoder_hash_tok_embedding)


def test_train_hnet_blt_grad_checkpoint_exact_router_gradient_parity() -> None:
    """
    Verify `grad_checkpoint=True` vs `False` yields exact router gradients and restores `global_transformer.layers`.
    """
    model, tok, patcher, blt_mod = _make_blt_bundle()
    _wrap_blt_cpu_hash_embeddings(model)
    model.requires_grad_(False)
    assert resolve_blt_grad_checkpoint(model, "auto") is True
    assert resolve_blt_grad_checkpoint(model, "yes") is True
    assert resolve_blt_grad_checkpoint(model, "no") is False

    torch.manual_seed(61)
    mod_no = OfficialHNetBLTEngram(d_model=64, bits=4, max_ngram_order=8, byte_group_sizes=[3, 4, 5, 6, 7, 8]).train()
    mod_ck = copy.deepcopy(mod_no).train()
    texts = [
        "Gradient checkpointing keeps BLT-7B WSD training well inside L4 VRAM limits.",
        "Exact non-reentrant activation recomputation preserves router gradients bit-for-bit.",
    ]
    orig_hash = blt_mod.compute_hash_embeddings
    orig_fwds = [layer.forward for layer in model.global_transformer.layers]

    try:
        blt_mod.compute_hash_embeddings = _BLTComputeHashHook(mod_no, blt_mod.byte_group_hash_function)
        _blt_accum_step(model, tok, patcher, blt_mod.compute_hash_embeddings, texts, 0, 2, 1, 4.0, 0.5, 128, torch.device("cpu"))
        grads_no = {k: p.grad.detach().clone() for k, p in mod_no.routing_module.named_parameters()}

        saved = _install_global_grad_checkpoint(model, enabled=True)
        blt_mod.compute_hash_embeddings = _BLTComputeHashHook(mod_ck, blt_mod.byte_group_hash_function)
        _blt_accum_step(model, tok, patcher, blt_mod.compute_hash_embeddings, texts, 0, 2, 1, 4.0, 0.5, 128, torch.device("cpu"))
        _restore_global_grad_checkpoint(saved)
        grads_ck = {k: p.grad.detach().clone() for k, p in mod_ck.routing_module.named_parameters()}
    finally:
        blt_mod.compute_hash_embeddings = orig_hash

    assert [layer.forward for layer in model.global_transformer.layers] == orig_fwds
    assert grads_no and grads_no.keys() == grads_ck.keys()
    for k in grads_no:
        assert torch.allclose(grads_no[k], grads_ck[k], atol=1e-6, rtol=1e-5)

    # Full train_official_hnet_blt_lm smoke with grad_checkpoint=True also restores all forwards cleanly.
    stats = train_official_hnet_blt_lm(
        model, tok, patcher, blt_mod, copy.deepcopy(mod_no), texts * 6,
        compression_ratio=2.0, steps=2, batch_size=2, grad_accum=1, eval_batch_size=2,
        max_bytes=128, grad_checkpoint=True,
    )
    assert stats["grad_checkpoint"] is True
    assert [layer.forward for layer in model.global_transformer.layers] == orig_fwds


def test_semiotic_and_hnet_routing_slug_paths_and_resume_guard(tmp_path: Path) -> None:
    """
    Verify model-slug path resolution for `audit_semiotic_semantics` & `analyze_hnet_routing` and cross-model resume rejection.
    """
    ck_1b, out_1b = resolve_semiotic_paths("facebook/blt-1b", "auto", "auto")
    ck_7b, out_7b = resolve_semiotic_paths("facebook/blt-7b", "auto", "auto")
    assert ck_1b == Path(".cache/runs/blt_1b_hnet_conv") and out_1b == Path("results/blt_1b_semiotic_audit.json")
    assert ck_7b == Path(".cache/runs/blt_7b_hnet_conv") and out_7b == Path("results/blt_7b_semiotic_audit.json")

    r_ck_1b, r_out_1b = resolve_hnet_routing_paths("facebook/blt-1b", "auto", "auto")
    r_ck_7b, r_out_7b = resolve_hnet_routing_paths("facebook/blt-7b", "auto", "auto")
    r_ck_q4, _ = resolve_hnet_routing_paths("Qwen/Qwen4-35B-A3B-FP8", "auto", "auto")
    assert r_ck_1b == Path(".cache/runs/blt_1b_hnet_conv") and r_out_1b != r_out_7b
    assert r_ck_7b == Path(".cache/runs/blt_7b_hnet_conv") and r_ck_q4 == Path(".cache/runs/qwen4_hnet_conv")

    # Resuming an existing semiotic JSON with a different model_id must fail fast unless overwrite=True.
    saved = tmp_path / "semiotic.json"
    saved.write_text(json.dumps({"model": "blt", "model_id": "facebook/blt-1b", "modes": {"on": {}}}), encoding="utf-8")
    with pytest.raises(ValueError, match="model_id mismatch"):
        _load_or_init_semiotic_payload(saved, "blt", "facebook/blt-7b", False, {"magpie": 10})
    same = _load_or_init_semiotic_payload(saved, "blt", "facebook/blt-1b", False, {"magpie": 10})
    assert "on" in same["modes"]
    fresh = _load_or_init_semiotic_payload(saved, "blt", "facebook/blt-7b", True, {"magpie": 10})
    assert fresh["model_id"] == "facebook/blt-7b" and fresh["modes"] == {}


def test_blt_prefix_causal_spans_and_bos_preserving_resample() -> None:
    """
    Verify prefix-causal BLT span extraction has zero post-span right-context sensitivity and
    `BLTResampleOrQuantHashHook` preserves BOS (`t=0`) and matches `on` under identity donors.
    """
    from evaluation.form_meaning_collectors import BLTFormMeaningCollector, extract_blt_stream

    model, tok, patcher, blt_mod = _make_blt_bundle()
    col = BLTFormMeaningCollector(model)
    try:
        base_txt = "She kept an eye on the door."
        alt_txt = "She kept an eye on the completely different wooden garden gate!"
        span = [(4, 18)]
        r1 = extract_blt_stream([base_txt], [span], ["c0"], model=model, tokenizer=tok, patcher=patcher, collector=col, batch_size=2, max_bytes=128, dev=torch.device("cpu"), isolated_patching=True, prefix_causal_spans=True)
        r2 = extract_blt_stream([alt_txt], [span], ["c0"], model=model, tokenizer=tok, patcher=patcher, collector=col, batch_size=2, max_bytes=128, dev=torch.device("cpu"), isolated_patching=True, prefix_causal_spans=True)
        assert np.array_equal(r1["final"]["global_out"], r2["final"]["global_out"])
        assert np.array_equal(r1["mean"]["global_out"], r2["mean"]["global_out"])
    finally:
        col.close()

    seqs = [tok.encode("Alpha beta gamma", add_bos=True), tok.encode("Delta epsilon zeta", add_bos=True)]
    mlen = max(len(s) for s in seqs)
    tokens = torch.full((2, mlen), tok.eos_id, dtype=torch.long)
    valid = torch.zeros((2, mlen), dtype=torch.bool)
    for bi, s in enumerate(seqs):
        tokens[bi, : len(s)] = torch.tensor(s, dtype=torch.long)
        valid[bi, : len(s)] = True
    pl = patch_blt_rows_isolated(tokens, valid, patcher, torch.device("cpu"))
    hk = BLTResampleOrQuantHashHook(blt_mod.byte_group_hash_function, mode="resample", bits=8, resample_offset=1)
    hk.valid_mask = valid
    orig_fn = blt_mod.compute_hash_embeddings
    try:
        with torch.no_grad():
            ref_emb = orig_fn(tokens, model.local_encoder, model.encoder_hash_tok_embedding, 1, model.encoder_hash_byte_group_size, model.encoder_hash_byte_group_vocab)
            hk.resample_donors = [0, 1]
            id_emb = hk(tokens, model.local_encoder, model.encoder_hash_tok_embedding, 1, model.encoder_hash_byte_group_size, model.encoder_hash_byte_group_vocab)
            assert torch.allclose(ref_emb[valid], id_emb[valid], atol=1e-6)
            hk.resample_donors = [1, 0]
            sw_emb = hk(tokens, model.local_encoder, model.encoder_hash_tok_embedding, 1, model.encoder_hash_byte_group_size, model.encoder_hash_byte_group_vocab)
            assert torch.allclose(ref_emb[:, 0], sw_emb[:, 0], atol=1e-6)
            assert hk.last_gathered_row_rms is not None and hk.last_gathered_row_rms > 0.0
    finally:
        blt_mod.compute_hash_embeddings = orig_fn
