"""
Unit and integration tests for KV-cached stepwise BRM decoding, 2-token cached n-gram hashing,
batched `step_dechunk_layer`, bit-exact `quantize_on_gather`, and Pass-D `RULER MQ-NIAH`.
"""

from __future__ import annotations

from types import SimpleNamespace
import sys

import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F

from data.ruler_niah import _build_mq_niah_sample, load_ruler_mq_niah, load_ruler_wordlist, score_ruler_prediction
from evaluation.acl_qwen4_scorers import (
    _build_decode_schedule,
    _greedy_decode_batch,
    _greedy_generate_kv,
    score_ruler_mq_niah,
)
from evaluation.qwen4_router_ops import (
    ModeSpec,
    Qwen4ExtendedEngramController,
    compute_qwen4_ngram_hash_ids,
    quantize_dequantize_groupwise,
    quantize_engram_rows,
)
from memory.official_hnet import DeChunkState, RoutingModule, make_official_dechunk_layer, step_dechunk_layer


class _MockDynamicCache:
    """
    Minimal `transformers` v5-compatible cache storing attention KV and `layers[lid].conv_states` (`state_idx=1, 2`)
    without exposing `get_conv_state`.
    """

    def __init__(self, num_layers: int = 8) -> None:
        self.layers = [SimpleNamespace(conv_states={}) for _ in range(num_layers)]
        self._kv: dict[int, tuple[torch.Tensor, torch.Tensor]] = {}

    def _ensure_layer(self, layer_idx: int) -> None:
        while len(self.layers) <= int(layer_idx):
            self.layers.append(SimpleNamespace(conv_states={}))

    def has_previous_state(self, layer_idx: int, state_idx: int = 0) -> bool:
        lid, sid = int(layer_idx), int(state_idx)
        return lid < len(self.layers) and sid in self.layers[lid].conv_states

    def update_conv_state(
        self,
        new_state: torch.Tensor,
        layer_idx: int,
        state_idx: int = 0,
        conv_kernel_size: int = 2,
    ) -> torch.Tensor:
        lid, sid = int(layer_idx), int(state_idx)
        self._ensure_layer(lid)
        prev = self.layers[lid].conv_states.get(sid)
        cat = new_state if prev is None else torch.cat((prev, new_state), dim=-1)
        if cat.shape[-1] >= conv_kernel_size:
            saved = cat[..., -conv_kernel_size:].clone()
        else:
            pad_n = conv_kernel_size - cat.shape[-1]
            pad = torch.zeros((*cat.shape[:-1], pad_n), dtype=cat.dtype, device=cat.device)
            saved = torch.cat((pad, cat), dim=-1)
        self.layers[lid].conv_states[sid] = saved
        return saved

    def update_kv(self, layer_idx: int, k: torch.Tensor, v: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        if layer_idx in self._kv:
            pk, pv = self._kv[layer_idx]
            k = torch.cat((pk, k), dim=1)
            v = torch.cat((pv, v), dim=1)
        self._kv[layer_idx] = (k, v)
        return k, v


class _MockNGramEmbedding(nn.Module):
    """
    Synthetic Qwen4/Qwen4Exp n-gram embedding table matching upstream rolling-hash contract.
    """

    def __init__(
        self,
        heads_per_ngram: int = 8,
        head_dim: int = 32,
        vocab_per_head: int = 64,
        ngram_size: int = 3,
        layer_idx: int = 1,
    ) -> None:
        super().__init__()
        self.layer_idx = int(layer_idx)
        self.ngram_size = int(ngram_size)
        self.context_len = self.ngram_size - 1
        self.heads_per_ngram = int(heads_per_ngram)
        self.head_dim_per_ngram = int(head_dim)
        self.eos_token_id = 0
        total_heads = (self.ngram_size - 1) * self.heads_per_ngram
        self.register_buffer("layer_multipliers", torch.tensor([1000003, 1000033, 1000037][: self.ngram_size], dtype=torch.int64))
        self.register_buffer("ngram_heads_vocab_sizes", torch.full((total_heads,), vocab_per_head, dtype=torch.int64))
        self.register_buffer("ngram_heads_offsets", torch.arange(total_heads, dtype=torch.int64) * vocab_per_head)
        self.ngram_embedding = nn.Embedding(total_heads * vocab_per_head, head_dim)
        nn.init.normal_(self.ngram_embedding.weight, std=0.2)

    def _shift_right_ignore_eos(self, x: torch.Tensor, shift: int) -> torch.Tensor:
        if shift == 0:
            return x
        pad = torch.full((x.shape[0], shift), self.eos_token_id, dtype=x.dtype, device=x.device)
        return torch.cat((pad, x[:, :-shift]), dim=-1)

    def forward(self, input_ids: torch.Tensor, cache=None) -> torch.Tensor:
        hash_ids = compute_qwen4_ngram_hash_ids(self, input_ids, cache=cache)
        return self.ngram_embedding(hash_ids).flatten(-2)


class _MockShortConv(nn.Module):
    """
    Causal depthwise Conv1d with exact `state_idx=1` cache persistence for stepwise decode.
    """

    def __init__(self, hidden_size: int, kernel_size: int = 4, dilation: int = 1) -> None:
        super().__init__()
        self.kernel_size = int(kernel_size)
        self.dilation = int(dilation)
        self.conv = nn.Conv1d(
            hidden_size,
            hidden_size,
            kernel_size=kernel_size,
            groups=hidden_size,
            dilation=dilation,
            bias=False,
        )
        nn.init.normal_(self.conv.weight, std=0.1)

    def forward(self, x: torch.Tensor, cache=None, layer_idx: int = 1) -> torch.Tensor:
        xt = x.transpose(1, 2)
        buf_len = (self.kernel_size - 1) * self.dilation
        if cache is None:
            padded = F.pad(xt, (buf_len, 0))
            return self.conv(padded).transpose(1, 2)

        has_prev = cache.has_previous_state(layer_idx, state_idx=1)
        prev = cache.layers[layer_idx].conv_states[1] if has_prev else None
        if prev is None:
            padded = F.pad(xt, (buf_len, 0))
        else:
            padded = torch.cat((prev.to(xt.dtype), xt), dim=-1)
        cache.update_conv_state(xt, layer_idx, state_idx=1, conv_kernel_size=buf_len)
        return self.conv(padded).transpose(1, 2)


class _MockPLE(nn.Module):
    """
    Synthetic Layer-2 PLE matching Qwen4/Qwen4Exp attribute names and KV cache hooks.
    """

    def __init__(self, hidden_size: int = 64, hc_count: int = 4, head_dim: int = 32) -> None:
        super().__init__()
        self.layer_idx = 1
        self.hidden_size = int(hidden_size)
        self.hc_count = int(hc_count)
        d_hc = hidden_size * hc_count
        self.ple_embedding = _MockNGramEmbedding(heads_per_ngram=8, head_dim=head_dim, layer_idx=1)
        ple_dim = 2 * 8 * head_dim
        self.value_proj = nn.Linear(ple_dim, hidden_size, bias=False)
        self.key_proj = nn.Linear(ple_dim, d_hc, bias=False)
        self.norm_key = nn.RMSNorm(d_hc)
        self.norm_query = nn.RMSNorm(d_hc)
        self.norm_conv = nn.RMSNorm(d_hc)
        self.short_conv = _MockShortConv(d_hc, kernel_size=4, dilation=1)

    def _short_conv(self, x: torch.Tensor, cache=None, **kwargs) -> torch.Tensor:
        del kwargs
        return F.silu(self.short_conv(x, cache=cache, layer_idx=self.layer_idx))

    def forward(
        self,
        hidden_states: torch.Tensor,
        input_ids: torch.Tensor,
        cache=None,
        conv_mask: torch.Tensor | None = None,
        **kwargs,
    ) -> torch.Tensor:
        engram_embs = self.ple_embedding(input_ids, cache=cache)
        q_norm = self.norm_query(hidden_states).unflatten(-1, (self.hc_count, self.hidden_size))
        k_norm = self.norm_key(self.key_proj(engram_embs)).unflatten(-1, (self.hc_count, self.hidden_size))
        gate = (k_norm * q_norm).sum(dim=-1, keepdim=True) * (self.hidden_size**-0.5)
        gate = torch.sigmoid(gate.abs().clamp_min(1e-6).sqrt() * gate.sign())
        gv_flat = (gate * self.value_proj(engram_embs).unsqueeze(-2)).flatten(-2)
        gv_norm = self.norm_conv(gv_flat)
        if conv_mask is not None:
            gv_flat = gv_flat * conv_mask[:, :, None].to(gv_flat.dtype)
            gv_norm = gv_norm * conv_mask[:, :, None].to(gv_norm.dtype)
        return gv_flat + self._short_conv(gv_norm, cache=cache, **kwargs)


class _MockDecoderLayer(nn.Module):
    """
    Minimal causal self-attention decoder layer with optional PLE and KV caching.
    """

    def __init__(self, layer_idx: int, hidden_size: int, hc_count: int, with_ple: bool) -> None:
        super().__init__()
        self.layer_idx = int(layer_idx)
        self.hidden_size = int(hidden_size)
        self.hc_count = int(hc_count)
        d_hc = hidden_size * hc_count
        self.q_proj = nn.Linear(d_hc, hidden_size, bias=False)
        self.k_proj = nn.Linear(d_hc, hidden_size, bias=False)
        self.v_proj = nn.Linear(d_hc, hidden_size, bias=False)
        self.o_proj = nn.Linear(hidden_size, d_hc, bias=False)
        self.ple = _MockPLE(hidden_size=hidden_size, hc_count=hc_count) if with_ple else None

    def forward(
        self,
        hidden_states: torch.Tensor,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        cache: _MockDynamicCache | None,
    ) -> torch.Tensor:
        if self.ple is not None:
            conv_m = attention_mask[:, -input_ids.shape[1] :]
            hidden_states = hidden_states + self.ple(
                hidden_states,
                input_ids=input_ids,
                cache=cache,
                conv_mask=conv_m,
            )

        q = self.q_proj(hidden_states)
        k = self.k_proj(hidden_states)
        v = self.v_proj(hidden_states)
        if cache is not None:
            k, v = cache.update_kv(self.layer_idx, k, v)

        q_len, k_len = q.shape[1], k.shape[1]
        scores = torch.matmul(q, k.transpose(-2, -1)) * (self.hidden_size**-0.5)
        q_pos = torch.arange(k_len - q_len, k_len, device=q.device)[:, None]
        k_pos = torch.arange(k_len, device=q.device)[None, :]
        causal = k_pos <= q_pos
        valid_k = attention_mask[:, None, :].bool()
        mask = causal.unsqueeze(0) & valid_k
        scores = scores.masked_fill(~mask, -1e9)
        attn = torch.softmax(scores, dim=-1)
        out = self.o_proj(torch.matmul(attn, v))
        return hidden_states + 0.1 * out


class _MockQwen4Model(nn.Module):
    """
    Synthetic 4-layer Qwen4/Qwen4Exp model with Layer-2 PLE and full KV cache support.
    """

    def __init__(self, vocab_size: int = 128, hidden_size: int = 64, hc_count: int = 4) -> None:
        super().__init__()
        self.config = SimpleNamespace(
            text_config=SimpleNamespace(
                hidden_size=hidden_size,
                hc_count=hc_count,
                num_hidden_layers=4,
            )
        )
        self.lm_head = nn.Linear(hidden_size, vocab_size, bias=False)
        self.model = SimpleNamespace(language_model=_MockLanguageModel(vocab_size, hidden_size, hc_count))
        self.add_module("_lm_holder", self.model.language_model)

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
        position_ids: torch.Tensor | None = None,
        past_key_values=None,
        use_cache: bool = False,
    ):
        out = self.model.language_model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            position_ids=position_ids,
            past_key_values=past_key_values,
            use_cache=use_cache,
        )
        logits = self.lm_head(out.last_hidden_state)
        return SimpleNamespace(logits=logits, past_key_values=out.past_key_values)


class _MockLanguageModel(nn.Module):
    """
    Inner language model exposing `embed_tokens` and `layers` matching Qwen4 / Qwen3.8 structure.
    """

    def __init__(self, vocab_size: int, hidden_size: int, hc_count: int) -> None:
        super().__init__()
        self.hidden_size = hidden_size
        self.hc_count = hc_count
        self.embed_tokens = nn.Embedding(vocab_size, hidden_size)
        self.layers = nn.ModuleList(
            [_MockDecoderLayer(idx, hidden_size, hc_count, with_ple=(idx == 1)) for idx in range(4)]
        )

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
        position_ids: torch.Tensor | None = None,
        past_key_values=None,
        use_cache: bool = False,
    ):
        if attention_mask is None:
            attention_mask = torch.ones_like(input_ids)
        cache = past_key_values if past_key_values is not None else (_MockDynamicCache() if use_cache else None)
        emb = self.embed_tokens(input_ids)
        h = emb.unsqueeze(-2).expand(-1, -1, self.hc_count, -1).flatten(-2).clone()
        for layer in self.layers:
            h = layer(h, input_ids=input_ids, attention_mask=attention_mask, cache=cache)
        last_h = h.unflatten(-1, (self.hc_count, self.hidden_size)).mean(dim=-2)
        return SimpleNamespace(last_hidden_state=last_h, past_key_values=cache)


class _WordHashTokenizer:
    """
    Deterministic reversible word-piece-like mock tokenizer for offline RULER tests.
    """

    pad_token_id = 0
    eos_token_id = 1

    def __init__(self) -> None:
        self._s2i: dict[str, int] = {"<pad>": 0, "<eos>": 1}
        self._i2s: dict[int, str] = {0: "<pad>", 1: "<eos>"}

    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
        ids: list[int] = []
        for tok in text.split():
            if tok not in self._s2i:
                idx = len(self._s2i)
                self._s2i[tok] = idx
                self._i2s[idx] = tok
            ids.append(self._s2i[tok])
        return ids or [2]

    def decode(self, ids: list[int], skip_special_tokens: bool = True) -> str:
        toks = [self._i2s.get(int(i), str(i)) for i in ids if not (skip_special_tokens and int(i) in (0, 1))]
        return " ".join(toks)


@pytest.mark.parametrize("batch_size", [1, 3])
def test_step_dechunk_layer_matches_forward_b1_and_b3(batch_size: int) -> None:
    """
    Verify `step_dechunk_layer` matches vectorized `DeChunkLayer.forward` for both `B=1` and `B=3`.
    """
    torch.manual_seed(11)
    seq_len, dim = 12, 32
    dechunk = make_official_dechunk_layer(d_model=dim, dtype=torch.float32)

    b_mask = torch.rand(batch_size, seq_len) > 0.6
    b_mask[:, 0] = True
    b_prob = torch.rand(batch_size, seq_len).clamp(0.15, 0.92)
    b_prob[:, 0] = 1.0
    b_prob_pair = torch.stack((1.0 - b_prob, b_prob), dim=-1)

    max_chunks = int(b_mask.sum(dim=1).max().item())
    chunk_vals = torch.randn(batch_size, max_chunks, dim)
    full_out = dechunk(chunk_vals, b_mask, b_prob_pair)

    state = DeChunkState(last_value=torch.zeros(batch_size, dim, dtype=torch.float32))
    cursors = [0] * batch_size
    step_outs = []
    for t in range(seq_len):
        sel_rows = []
        for bi in range(batch_size):
            if bool(b_mask[bi, t].item()):
                sel_rows.append(chunk_vals[bi, cursors[bi]])
                cursors[bi] += 1
        h_sel = torch.stack(sel_rows, dim=0) if sel_rows else torch.zeros((0, dim), dtype=torch.float32)
        out_t = step_dechunk_layer(dechunk, h_sel, b_mask[:, t], b_prob[:, t], state)
        step_outs.append(out_t.squeeze(1))

    stacked = torch.stack(step_outs, dim=1)
    assert float((stacked - full_out).abs().max().item()) < 1e-5


def test_compute_qwen4_ngram_hash_ids_kv_cache_parity() -> None:
    """
    Verify cached prefill + stepwise `state_idx=2` n-gram hashing matches uncached hashing identically.
    """
    torch.manual_seed(17)
    pe = _MockNGramEmbedding(heads_per_ngram=8, head_dim=32, layer_idx=1)
    ids = torch.randint(1, 50, (3, 10), dtype=torch.long)

    ref_hashes = compute_qwen4_ngram_hash_ids(pe, ids, cache=None)
    cache = _MockDynamicCache()
    prefill_h = compute_qwen4_ngram_hash_ids(pe, ids[:, :6], cache=cache)
    step_hs = [prefill_h]
    for t in range(6, 10):
        step_hs.append(compute_qwen4_ngram_hash_ids(pe, ids[:, t : t + 1], cache=cache))
    cached_hashes = torch.cat(step_hs, dim=1)

    assert torch.equal(cached_hashes, ref_hashes)


@pytest.mark.parametrize("batch_size", [1, 3])
@pytest.mark.parametrize(
    "spec",
    [
        ModeSpec("on", "all", "zero", 8),
        ModeSpec("brm_n4_int4", "hnet_official", "ema", 4, 0.5, 0.25, "pre"),
        ModeSpec("brm_n4_postgate_int4", "hnet_official", "ema", 4, 0.5, 0.25, "post"),
        ModeSpec("brm_n4_ffill_int4", "hnet_official", "ffill", 4, 0.5, 0.25, "pre"),
        ModeSpec("brm_n4_hardzero_int4", "hnet_official", "zero", 4, 0.5, 0.25, "pre"),
        ModeSpec("fixed_stride_n4_engram_int4", "fixed_stride", "ema", 4, 0.5, 0.25, "pre"),
        ModeSpec("off", "off", "zero", 8),
    ],
)
def test_kv_stepwise_brm_matches_uncached_across_all_modes(batch_size: int, spec: ModeSpec) -> None:
    """
    Verify KV-cached stepwise BRM decode matches full-sequence uncached decode (`max_abs_diff < 1e-4`).
    """
    torch.manual_seed(23)
    model = _MockQwen4Model(vocab_size=96, hidden_size=64, hc_count=4).eval()
    controller = Qwen4ExtendedEngramController(model)
    router = RoutingModule(d_model=64).eval()
    controller.official_router = router if spec.router == "hnet_official" else None
    controller.spec = spec

    seqs = [[3, 9, 14, 21, 5, 11], [7, 19, 4, 28], [12, 6, 31, 8, 17]][:batch_size]
    tok = _WordHashTokenizer()
    for i in range(2, 96):
        tok._s2i[f"w{i}"] = i
        tok._i2s[i] = f"w{i}"

    uncached_txt, _ = _greedy_decode_batch(
        model, tok, controller, seqs, max_new_tokens=6, pad=0, eos_id=1, dev=torch.device("cpu"),
    )
    kv_txt, _, kv_stats = _greedy_generate_kv(
        model, tok, controller, seqs, max_new_tokens=6, pad=0, eos_id=1, dev=torch.device("cpu"), stop_on_newline=False,
    )
    assert kv_txt == uncached_txt, f"KV decode mismatch on {spec.name} B={batch_size}: {kv_txt} != {uncached_txt}"
    assert kv_stats["prefill_total"] == sum(len(s) for s in seqs)

    # Also verify direct logit max_abs_diff on the final decode step for equal-length sequences.
    eq_ids = torch.randint(2, 80, (batch_size, 9), dtype=torch.long)
    eq_attn = torch.ones_like(eq_ids)
    with torch.no_grad():
        ref_logits = model(input_ids=eq_ids, attention_mask=eq_attn, use_cache=False).logits[:, -1]

    controller.begin_kv_session(batch_size=batch_size, device=torch.device("cpu"), dtype=torch.float32)
    try:
        with torch.no_grad():
            pre_out = model(input_ids=eq_ids[:, :6], attention_mask=eq_attn[:, :6], use_cache=True)
            cache = pre_out.past_key_values
            for t in range(6, 9):
                step_out = model(
                    input_ids=eq_ids[:, t : t + 1],
                    attention_mask=eq_attn[:, : t + 1],
                    past_key_values=cache,
                    use_cache=True,
                )
                cache = step_out.past_key_values
            kv_logits = step_out.logits[:, 0]
    finally:
        controller.end_kv_session()

    assert float((kv_logits - ref_logits).abs().max().item()) < 1e-4


@pytest.mark.parametrize("head_dim", [128, 160])
@pytest.mark.parametrize("bits", [4, 2])
def test_quantize_on_gather_bit_exact_int4_and_int2(head_dim: int, bits: int) -> None:
    """
    Verify `quantize_on_gather` (`group_size=32`) matches pre-quantized tables bit-for-bit on Qwen4 and Qwen3.8.
    """
    torch.manual_seed(31)
    num_heads = 16
    table = torch.randn(256, head_dim)
    pre_quant = quantize_dequantize_groupwise(table, bits=bits, group_size=32)

    idx = torch.randint(0, 256, (2, 7, num_heads))
    gathered_pre = pre_quant[idx].flatten(-2)
    gathered_raw = table[idx].flatten(-2)
    quant_on_gather = quantize_engram_rows(gathered_raw, bits=bits, num_heads=num_heads, group_size=32)

    assert torch.equal(quant_on_gather, gathered_pre)


def test_ruler_mq_niah_dry_run_scoring_and_end_to_end(tmp_path) -> None:
    """
    Verify verbatim RULER MQ-NIAH dry-run prompt generation, scoring edge cases, and KV runner.
    """
    tok = _WordHashTokenizer()
    by_len, manifest = load_ruler_mq_niah(
        tok,
        context_lengths=(256, 512),
        items_per_length=4,
        tokens_to_generate=16,
        seed=42,
        dry_run=True,
        cache_dir=tmp_path / "ruler",
    )
    assert manifest["num_needles"] == 4
    for ctx_len in (256, 512):
        assert len(by_len[ctx_len]) == 4
        for item in by_len[ctx_len]:
            assert len(item["outputs"]) == 4
            assert len(tok.encode(item["prompt"])) <= ctx_len - 16
            for val in item["outputs"]:
                assert val in item["prompt"]

    # Verify official recall vs word-boundary strict all-4 EM.
    vals = ["1234567", "2345678", "3456789", "4567890"]
    assert score_ruler_prediction("1234567, 2345678, 3456789, and 4567890.", vals) == (1.0, 1)
    assert score_ruler_prediction("912345678, 2345678, 3456789, and 4567890.", vals) == (1.0, 0)
    assert score_ruler_prediction("1234567 and 4567890 only.", vals) == (0.5, 0)

    # End-to-end Pass-D scorer execution on the synthetic 4-layer model.
    vocab_n = max(len(tok._s2i) + 16, 256)
    model = _MockQwen4Model(vocab_size=vocab_n, hidden_size=64, hc_count=4).eval()
    controller = Qwen4ExtendedEngramController(model)
    controller.spec = ModeSpec("fixed_stride_n4_engram_int4", "fixed_stride", "ema", 4, 0.5, 0.25, "pre")
    res = score_ruler_mq_niah(
        model,
        controller,
        tok,
        {256: by_len[256][:2]},
        batch_sizes={256: 2},
        max_new_tokens=6,
    )
    assert "256" in res and "macro_avg" in res
    assert res["256"]["n_items"] == 2
    assert 0.0 <= res["256"]["prefill_lookup_rate"] <= 1.0
    assert 0.0 <= res["256"]["decode_lookup_rate"] <= 1.0


class _ForcedEOSLMHead(nn.Module):
    """
    Deterministic LM head emitting `eos_id` for sequences whose hidden state carries positive marker, else token 5.
    """

    def __init__(self, vocab_size: int = 96, eos_id: int = 1) -> None:
        super().__init__()
        self._dummy = nn.Parameter(torch.zeros(1))
        self.vocab_size = int(vocab_size)
        self.eos_id = int(eos_id)
        self.step = 0

    def forward(self, h: torch.Tensor) -> torch.Tensor:
        logits = torch.full((*h.shape[:-1], self.vocab_size), -10.0, device=h.device, dtype=h.dtype)
        logits[..., 5] = 5.0
        # Row 0 finishes on decode step 1 (prefill call is step 0); row 1 never emits EOS.
        if self.step >= 1:
            logits[0, ..., self.eos_id] = 10.0
        self.step += 1
        return logits


class _FakeWonderwordsRandomWord:
    """
    Stub matching `wonderwords.random_word._get_words_from_text_file` for offline verbatim-loader checks.
    """

    seen_files: list[str] = []

    @classmethod
    def _get_words_from_text_file(cls, fname: str) -> list[str]:
        cls.seen_files.append(fname)
        return ["apple", "river"] if fname == "nounlist.txt" else ["bright", "calm"]


def _assert_ruler_space_join_and_wonderwords(monkeypatch: pytest.MonkeyPatch) -> None:
    """
    Verify RULER haystack joins sentences with spaces (no newlines) and loads verbatim `wonderwords` files.
    """
    import random  # noqa: PLC0415

    prompt, _, _, _ = _build_mq_niah_sample(
        ["Sentence one.", "Sentence two.", "Sentence three."] * 20, 40, ["a-b", "c-d", "e-f", "g-h"], random.Random(7),
    )
    ctx_body = prompt.split("afterwards.\n", 1)[1].split("\nWhat are all the special magic numbers", 1)[0]
    assert "\n" not in ctx_body and "One of the special magic numbers" in ctx_body

    _FakeWonderwordsRandomWord.seen_files = []
    monkeypatch.setitem(sys.modules, "wonderwords", SimpleNamespace(random_word=_FakeWonderwordsRandomWord))
    wl = load_ruler_wordlist(dry_run=False)
    assert _FakeWonderwordsRandomWord.seen_files == ["nounlist.txt", "adjectivelist.txt"]
    assert wl == ["bright-apple", "bright-river", "calm-apple", "calm-river"]


def test_dynamic_cache_v5_conv_state_and_count_matched_active_kv_decode(
    tmp_path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """
    Verify v5 `DynamicCache` conv-state reads without `get_conv_state`, early-EOS active-mask lookup invariance,
    count-matched `uniform_matched` KV decode, `" "` haystack join, and verbatim `wonderwords` wordlist loading.
    """
    torch.manual_seed(43)
    cache = _MockDynamicCache()
    assert not hasattr(cache, "get_conv_state")
    pe = _MockNGramEmbedding(heads_per_ngram=8, head_dim=32, layer_idx=1)
    ids = torch.randint(1, 50, (2, 8), dtype=torch.long)
    ref = compute_qwen4_ngram_hash_ids(pe, ids, cache=None)
    got = torch.cat(
        [compute_qwen4_ngram_hash_ids(pe, ids[:, :5], cache=cache)]
        + [compute_qwen4_ngram_hash_ids(pe, ids[:, t : t + 1], cache=cache) for t in range(5, 8)],
        dim=1,
    )
    assert torch.equal(got, ref)

    # Early-EOS row 0 must accumulate zero phantom lookups while row 1 continues decoding.
    model = _MockQwen4Model(vocab_size=96, hidden_size=64, hc_count=4).eval()
    model.lm_head = _ForcedEOSLMHead(vocab_size=96, eos_id=1)
    controller = Qwen4ExtendedEngramController(model)
    controller.spec = ModeSpec("on", "all", "zero", 8)
    tok = _WordHashTokenizer()
    seqs = [[3, 9, 14, 21, 5], [7, 19, 4, 28, 11]]
    _, _, stats_b2 = _greedy_generate_kv(
        model, tok, controller, seqs, max_new_tokens=6, pad=0, eos_id=1, dev=torch.device("cpu"), stop_on_newline=False,
    )
    assert stats_b2["per_item_decode_steps"] == [1, 5]
    assert stats_b2["per_item_decode_hits"] == [1, 5]

    # Count-matched uniform_matched KV decode spaces target decode counts and records realized counts.
    sched = _build_decode_schedule(
        [5, 5], [2, 3], max_new_tokens=6, target_rate=0.25, dev=torch.device("cpu"),
        batch_decode_targets=[3, 1], batch_decode_steps=[5, 5],
    )
    assert sched is not None and sched.shape == (2, 6) and sched.sum(dim=1).tolist() == [3, 1]
    model.lm_head = _ForcedEOSLMHead(vocab_size=96, eos_id=1)
    controller.spec = ModeSpec("uniform_matched_n4", "uniform_matched", "ema", 4, 0.0, 0.25, "pre")
    _, _, stats_um = _greedy_generate_kv(
        model, tok, controller, seqs, max_new_tokens=6, pad=0, eos_id=95, dev=torch.device("cpu"),
        stop_on_newline=False, batch_targets=[2, 3], batch_decode_targets=[3, 1], batch_decode_steps=[5, 5],
    )
    assert stats_um["per_item_prefill_hits"] == [2, 3]
    assert stats_um["per_item_decode_hits"] == [3, 1]
    _assert_ruler_space_join_and_wonderwords(monkeypatch)
    assert tmp_path is not None


def test_real_transformers_v5_dynamic_cache_conv_state_parity() -> None:
    """
    Verify `compute_qwen4_ngram_hash_ids` against real `transformers.cache_utils.DynamicCache` under `transformers >= 5`.
    """
    import transformers  # noqa: PLC0415
    from transformers.cache_utils import DynamicCache  # noqa: PLC0415

    major = int(transformers.__version__.split(".", 1)[0])
    if major < 5:
        pytest.skip(f"requires transformers >= 5 (.venvs/qwen4); found {transformers.__version__}")

    from transformers.models.qwen4_moe.configuration_qwen4_moe import Qwen4MoeTextConfig  # noqa: PLC0415

    assert hasattr(DynamicCache, "has_previous_state"), "transformers v5 DynamicCache must expose has_previous_state"
    pe = _MockNGramEmbedding(heads_per_ngram=8, head_dim=32, layer_idx=1)
    ids = torch.randint(1, 50, (2, 9), dtype=torch.long)
    ref = compute_qwen4_ngram_hash_ids(pe, ids, cache=None)

    cfg = Qwen4MoeTextConfig(
        num_hidden_layers=2,
        hidden_size=64,
        intermediate_size=128,
        moe_intermediate_size=64,
        shared_expert_intermediate_size=64,
        num_attention_heads=4,
        num_key_value_heads=2,
        linear_num_key_heads=2,
        linear_num_value_heads=2,
        linear_key_head_dim=16,
        linear_value_head_dim=16,
        ple_layer_ids=[2],
        eos_token_id=2,
        layer_types=["linear_attention", "linear_attention"],
    )
    real_cache = DynamicCache(config=cfg)
    step_out = [compute_qwen4_ngram_hash_ids(pe, ids[:, :5], cache=real_cache)]
    for t in range(5, 9):
        step_out.append(compute_qwen4_ngram_hash_ids(pe, ids[:, t : t + 1], cache=real_cache))
    assert torch.equal(torch.cat(step_out, dim=1), ref)
