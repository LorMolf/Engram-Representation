"""
Integration tests for Qwen4 frozen ACL 2027 scorers, collector hooks, and mode configuration.

Exercises `score_qwen4_bpb_stream`, `score_qwen4_continuations_strict`, `_extract_qwen4_span_states`
with real `Qwen4FormMeaningCollector` early-stop hooks, and `_configure_qwen4_mode` checkpoint
provenance (including trained Post-Gate EMA and adapted fixed-stride forward-fill).
"""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
import torch.nn as nn

from evaluation.acl_qwen4_scorers import (
    _extract_qwen4_span_states,
    score_qwen4_bpb_stream,
    score_qwen4_continuations_strict,
)
from evaluation.eval_acl_qwen4_suite import _configure_qwen4_mode
from evaluation.form_meaning_collectors import Qwen4FormMeaningCollector
from evaluation.qwen4_router_ops import (
    Qwen4ExtendedEngramController,
    save_brm_checkpoint,
    snapshot_engram_projections,
)
from memory.official_hnet import RoutingModule
from test_form_meaning_audit import _ToyQwen4PLE


class _ToyWhitespaceTokenizer:
    """
    Deterministic word tokenizer returning exact character offset mappings for integration tests.
    """

    def __init__(self) -> None:
        self.pad_token_id = 0
        self.eos_token_id = 1
        self._vocab: dict[str, int] = {"<pad>": 0, "<eos>": 1, "\n": 2}

    def _token_id(self, piece: str) -> int:
        if piece not in self._vocab:
            self._vocab[piece] = len(self._vocab)
        return self._vocab[piece]

    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
        del add_special_tokens
        if text == "\n":
            return [2]
        out: list[int] = []
        if text.startswith("\n"):
            out.append(2)
            text = text[1:]
        for word in text.split():
            out.append(self._token_id(word))
        return out

    def decode(self, ids: list[int], skip_special_tokens: bool = True) -> str:
        del skip_special_tokens
        inv = {v: k for k, v in self._vocab.items()}
        return " ".join(inv.get(int(i), "tok") for i in ids)

    def __call__(
        self,
        texts: list[str],
        return_tensors: str = "pt",
        padding: bool = True,
        truncation: bool = False,
        return_offsets_mapping: bool = False,
        add_special_tokens: bool = False,
    ) -> dict[str, torch.Tensor]:
        del return_tensors, padding, truncation, add_special_tokens
        all_ids, all_offs = [], []
        for txt in texts:
            ids, offs, cursor = [], [], 0
            for word in txt.split():
                start = txt.find(word, cursor)
                end = start + len(word)
                cursor = end
                ids.append(self._token_id(word))
                offs.append((start, end))
            all_ids.append(ids)
            all_offs.append(offs)
        mlen = max(len(x) for x in all_ids)
        id_t = torch.zeros((len(texts), mlen), dtype=torch.long)
        am_t = torch.zeros((len(texts), mlen), dtype=torch.long)
        off_t = torch.zeros((len(texts), mlen, 2), dtype=torch.long)
        for bi, (ids, offs) in enumerate(zip(all_ids, all_offs)):
            id_t[bi, : len(ids)] = torch.tensor(ids, dtype=torch.long)
            am_t[bi, : len(ids)] = 1
            off_t[bi, : len(offs)] = torch.tensor(offs, dtype=torch.long)
        out = {"input_ids": id_t, "attention_mask": am_t}
        if return_offsets_mapping:
            out["offset_mapping"] = off_t
        return out


class _ToyLayer(nn.Module):
    """
    Minimal decoder block optionally invoking Layer-2 PLE during forward.
    """

    def __init__(self, width: int, ple: nn.Module | None = None) -> None:
        super().__init__()
        self.proj = nn.Linear(width, width, bias=False)
        self.ple = ple

    def forward(self, hidden: torch.Tensor, input_ids: torch.Tensor, attn: torch.Tensor) -> torch.Tensor:
        out = self.proj(hidden)
        if self.ple is not None:
            out = out + self.ple(out, input_ids, None, conv_mask=attn.bool())
        return out


class _ToyQwen4LanguageModel(nn.Module):
    """
    Minimal 4-layer Qwen4 language model stub exposing `embed_tokens` and `layers`.
    """

    def __init__(self, vocab_size: int = 128, hidden_size: int = 16, hc_count: int = 4) -> None:
        super().__init__()
        self.hc_count = hc_count
        self.embed_tokens = nn.Embedding(vocab_size, hidden_size)
        width = hc_count * hidden_size
        self.layers = nn.ModuleList([
            _ToyLayer(width),
            _ToyLayer(width, ple=_ToyQwen4PLE(hidden_size=hidden_size, hc_count=hc_count)),
            _ToyLayer(width),
            _ToyLayer(width),
        ])

    def forward(self, input_ids: torch.Tensor, attention_mask: torch.Tensor, use_cache: bool = False):
        del use_cache
        emb = self.embed_tokens(input_ids)
        hidden = emb.unsqueeze(-2).expand(-1, -1, self.hc_count, -1).flatten(-2)
        for layer in self.layers:
            hidden = layer(hidden, input_ids, attention_mask)
        pooled = hidden.unflatten(-1, (self.hc_count, -1)).mean(dim=-2)
        return SimpleNamespace(last_hidden_state=pooled)


class _ToyQwen4Model(nn.Module):
    """
    Minimal Qwen4 causal LM wrapper supporting `model.language_model`, `lm_head`, and `config.text_config`.
    """

    def __init__(self, vocab_size: int = 128, hidden_size: int = 16, hc_count: int = 4) -> None:
        super().__init__()
        self.config = SimpleNamespace(
            text_config=SimpleNamespace(ple_layer_ids=[2], hidden_size=hidden_size, hc_count=hc_count)
        )
        self.model = SimpleNamespace(
            language_model=_ToyQwen4LanguageModel(vocab_size=vocab_size, hidden_size=hidden_size, hc_count=hc_count)
        )
        self.lm_head = nn.Linear(hidden_size, vocab_size, bias=False)

    def get_input_embeddings(self) -> nn.Embedding:
        return self.model.language_model.embed_tokens


def test_bpb_continuations_and_span_collector_integration() -> None:
    """
    Verify real `_row_ce_sum`, `_batch_ce_sums`, and `Qwen4FormMeaningCollector` early-stop paths end-to-end.
    """
    torch.manual_seed(0)
    model = _ToyQwen4Model()
    tok = _ToyWhitespaceTokenizer()
    ctrl = Qwen4ExtendedEngramController(model)

    texts = [
        "Paris is the capital city of France in Western Europe.",
        "Alan Turing formalized computability in Cambridge during 1936.",
    ]
    bpb_res = score_qwen4_bpb_stream(model, tok, ctrl, texts, batch_size=2, max_length=32, return_token_nlls=False)
    assert np.isfinite(bpb_res["bpb"]) and bpb_res["bpb"] > 0.0
    assert len(bpb_res["doc_bpb"]) == 2 and len(bpb_res["doc_lookups"]) == 2

    scores, lookups = score_qwen4_continuations_strict(
        model,
        tok,
        ctrl,
        prompts=["Paris is the capital of", "Alan Turing worked in"],
        continuations=["France in Europe", "Cambridge in 1936"],
        batch_size=2,
        max_length=32,
        normalize_by_bytes=True,
    )
    assert len(scores) == 2 and all(np.isfinite(s) and s > 0.0 for s in scores)
    assert len(lookups) == 2 and all(k > 0 for k in lookups)

    collector = Qwen4FormMeaningCollector(model, decoder_layers=(2, 3))
    try:
        spans = [[(0, 5)], [(0, 11)]]
        pools = _extract_qwen4_span_states(model, tok, ctrl, collector, texts, spans, batch_size=2, max_length=32)
        for pool_name in ("final", "mean"):
            assert set(pools[pool_name].keys()) == {"L2", "L3"}
            for mat in pools[pool_name].values():
                assert mat.shape == (2, 16) and np.isfinite(mat).all()
    finally:
        collector.close()


def test_configure_qwen4_mode_loads_trained_postgate_and_ffill_stride(tmp_path: Path) -> None:
    """
    Verify `_configure_qwen4_mode` enforces `dechunk_pos=post` on trained Post-Gate and uses `ffill` for adapted stride.
    """
    torch.manual_seed(1)
    model = _ToyQwen4Model()
    ctrl = Qwen4ExtendedEngramController(model)
    base_snap = snapshot_engram_projections(ctrl.ple)

    router_pg = RoutingModule(d_model=16).eval()
    with torch.no_grad():
        ctrl.ple.value_proj.weight.add_(0.25)
    save_brm_checkpoint(
        tmp_path / "brm_n4_postgate_int4.pt",
        router_pg,
        ctrl.ple,
        {"compression_ratio": 4.0, "dechunk_pos": "post", "train_scope": "router+engram", "bits": 4},
    )
    with torch.no_grad():
        ctrl.ple.value_proj.weight.add_(0.25)
    save_brm_checkpoint(
        tmp_path / "fixed_stride_n4_engram_int4.pt",
        None,
        ctrl.ple,
        {"compression_ratio": 4.0, "dechunk_pos": "pre", "train_scope": "engram", "bits": 4},
    )

    _configure_qwen4_mode("brm_n4_postgate_int4_trained", ctrl, base_snap, tmp_path, torch.device("cpu"))
    assert ctrl.spec.dechunk_pos == "post" and ctrl.spec.dechunk == "ema"
    assert ctrl.official_router is not None

    _configure_qwen4_mode("fixed_stride_n4_engram_int4", ctrl, base_snap, tmp_path, torch.device("cpu"))
    assert ctrl.spec.router == "fixed_stride" and ctrl.spec.dechunk == "ema"
    assert ctrl.official_router is None

    _configure_qwen4_mode("fixed_stride_n4_engram_ffill_int4", ctrl, base_snap, tmp_path, torch.device("cpu"))
    assert ctrl.spec.router == "fixed_stride" and ctrl.spec.dechunk == "ffill"
    assert ctrl.official_router is None
