"""
Local synthetic unit tests for all multi-model Engram adapters, concept-clustering diagnostics,
and frozen-backbone Engram + H-Net adapter distillation (`freeze-backbone-adapt-engram-hnet`).
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

from data.eval_splits import (
    CHINESE_MAX_EVAL_DOCS,
    CHINESE_TRAIN_START,
    FINEWEB_CAL_END,
    FINEWEB_CAL_START,
    FINEWEB_MAX_EVAL_DOCS,
    FINEWEB_TRAIN_START,
    read_jsonl_rows,
)
from evaluation.audit_blt_engram import patch_lengths_to_start_mask
from evaluation.engram_adapters import (
    BLTByteHashEngramController,
    DeepSeekV41MultiLayerEngramController,
    analyze_hnet_concept_clustering,
    build_cluster_qwen_device_map,
)
from evaluation.qwen4_router_ops import ModeSpec
from evaluation.train_hnet_engram import (
    OfficialHNetPLEHook,
    OfficialHNetQwenEngram,
    train_official_hnet_layer_recon,
)
from setup.setup_uv_env import build_uv_commands, resolve_env_targets


class _DummyDeepSeekEngram(nn.Module):
    """
    Minimal DeepSeek-V4.1 Engram layer returning a learned delta for 4-stream `[B, T, 4, D]`.
    """

    def __init__(self, d_model: int) -> None:
        super().__init__()
        self.proj = nn.Linear(d_model, d_model, bias=False)

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        return 0.1 * self.proj(hidden_states)


class _DummyDeepSeekLayer(nn.Module):
    """
    Minimal decoder block matching official DeepSeek residual addition `h = h + engram(h)`.
    """

    def __init__(self, d_model: int, has_engram: bool) -> None:
        super().__init__()
        self.engram = _DummyDeepSeekEngram(d_model) if has_engram else None

    def forward(self, h: torch.Tensor) -> torch.Tensor:
        return (h + self.engram(hidden_states=h)) if self.engram is not None else h


class _DummyDeepSeekModel(nn.Module):
    """
    Minimal 16-layer DeepSeek-V4.1 skeleton with dual Engram layers at indices 1 and 14.
    """

    def __init__(self, d_model: int = 32) -> None:
        super().__init__()
        self.layers = nn.ModuleList([_DummyDeepSeekLayer(d_model, idx in (1, 14)) for idx in range(16)])

    def forward(self, h: torch.Tensor) -> torch.Tensor:
        for layer in self.layers:
            h = layer(h)
        return h


class _DummyBLTModel(nn.Module):
    """
    Minimal Meta BLT skeleton carrying 6 byte hash n-gram tables (`encoder_hash_tok_embedding`).
    """

    def __init__(self, vocab: int = 64, d_model: int = 16) -> None:
        super().__init__()
        self.encoder_hash_tok_embedding = nn.ModuleList([nn.Embedding(vocab, d_model) for _ in range(6)])

    def forward(self, hash_ids: torch.Tensor) -> torch.Tensor:
        out = torch.zeros((*hash_ids.shape, 16), device=hash_ids.device)
        for tbl in self.encoder_hash_tok_embedding:
            out = out + tbl(hash_ids)
        return out


class _DummyRMSNorm(nn.Module):
    """
    Minimal RMSNorm matching Qwen4 PLE norm interface.
    """

    def __init__(self, dim: int) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x * torch.rsqrt(x.pow(2).mean(dim=-1, keepdim=True) + 1e-6) * self.weight


class _DummyQwen4PLE(nn.Module):
    """
    Minimal Qwen4 Layer-2 PLE module for verifying frozen-backbone adapter distillation.
    """

    def __init__(self, hidden_size: int = 32, ple_embed_dim: int = 32, hc_count: int = 4) -> None:
        super().__init__()
        self.hidden_size = hidden_size
        self.hc_count = hc_count
        total = hc_count * hidden_size
        self.key_proj = nn.Linear(ple_embed_dim, total, bias=False)
        self.value_proj = nn.Linear(ple_embed_dim, hidden_size, bias=False)
        self.norm_key = _DummyRMSNorm(total)
        self.norm_query = _DummyRMSNorm(total)
        self.norm_conv = _DummyRMSNorm(total)
        self.conv1d = nn.Conv1d(total, total, kernel_size=4, padding=3, groups=total)

    def _short_conv(self, x: torch.Tensor, cache=None, **kwargs) -> torch.Tensor:
        return self.conv1d(x.transpose(1, 2))[:, :, : x.shape[1]].transpose(1, 2)


class _DummyTokenizer:
    """
    Minimal tokenizer exposing `.decode` for concept-clustering unit test.
    """

    def decode(self, ids: list[int]) -> str:
        return " ".join(f"t{i}" for i in ids)


def test_cluster_qwen38_device_map() -> None:
    """
    Verify Qwen3.8-Flash-Next 48-layer multi-GPU device_map pins the 51.2B LUT on CPU and shards layers.
    """
    dmap = build_cluster_qwen_device_map(num_layers=48, ple_layer_idx=1, num_gpus=4)
    assert dmap["model.visual"] == "disk"
    assert dmap["model.language_model.layers.1.ple.ple_embedding"] == "cpu"
    assert dmap["model.language_model.layers.1.ple.key_proj"] == 0
    assert dmap["model.language_model.layers.47"] == 3
    assert dmap["lm_head"] == 3


def test_deepseek_dual_layer_controller() -> None:
    """
    Verify independent single-layer ablation, joint off identity, and causal EMA+INT4 on layers (1, 14).
    """
    torch.manual_seed(0)
    model = _DummyDeepSeekModel(d_model=32).eval()
    ctrl = DeepSeekV41MultiLayerEngramController(model, layer_ids=(1, 14))
    assert ctrl.layer_ids == (1, 14)

    x = torch.randn(2, 16, 4, 32)
    ctrl.set_all_specs(ModeSpec("off", "off"))
    assert torch.allclose(model(x), x)
    assert ctrl.mean_lookup_rate() == 0.0

    ctrl.set_all_specs(ModeSpec("l1_off", "off"), active_layers=(1,))
    _ = model(x)
    rates = ctrl.realized_lookup_rates()
    assert rates[1] == 0.0 and rates[14] == 1.0

    ctrl.set_all_specs(ModeSpec("stride_ema_int4", "fixed_stride", "ema", 4, 0.0, 0.25))
    y = model(x)
    assert y.shape == x.shape
    assert abs(ctrl.mean_lookup_rate() - 0.25) < 1e-6


def test_blt_byte_hash_controller() -> None:
    """
    Verify 6-order BLT byte hash controller under off, blt_patch+EMA+INT4, and spacebyte+ffill.
    """
    torch.manual_seed(0)
    model = _DummyBLTModel(vocab=64, d_model=16).eval()
    ctrl = BLTByteHashEngramController(model, byte_offset=4)
    hash_ids = torch.randint(0, 64, (2, 12))

    ctrl.spec = ModeSpec("off", "off")
    ctrl.reset_stats()
    assert torch.allclose(model(hash_ids), torch.zeros(2, 12, 16))

    pl = torch.tensor([[4, 4, 4], [3, 5, 4]])
    ctrl.current_patch_mask = patch_lengths_to_start_mask(pl, 12)
    ctrl.spec = ModeSpec("blt_patch_ema_int4", "blt_patch", "ema", 4)
    ctrl.reset_stats()
    y = model(hash_ids)
    assert y.shape == (2, 12, 16)
    assert abs(ctrl.realized_lookup_rate() - 0.25) < 1e-6

    raw = torch.tensor([list(b"hi there ok!")]) + 4
    ctrl.current_byte_ids = raw.repeat(2, 1)
    ctrl.spec = ModeSpec("spacebyte_ffill", "spacebyte", "ffill", 8)
    ctrl.reset_stats()
    _ = model(hash_ids)
    assert 0.2 < ctrl.realized_lookup_rate() < 0.45


def test_hnet_concept_clustering_metric() -> None:
    """
    Verify semantic_clustering_gap is strongly positive when boundaries align with concept shifts.
    """
    v1 = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32)
    v2 = np.array([0.0, 1.0, 0.0, 0.0], dtype=np.float32)
    hid = np.stack([v1, v1, v1, v1, v2, v2, v2, v2])[None, :, :]
    ids = np.arange(8)[None, :]
    valid = np.ones((1, 8), dtype=bool)
    aligned = np.array([[True, False, False, False, True, False, False, False]])
    res = analyze_hnet_concept_clustering([ids], [hid], [aligned], [valid], _DummyTokenizer())
    assert res["mean_tokens_per_chunk"] == 4.0
    assert res["semantic_clustering_gap"] > 0.9


def test_frozen_backbone_official_hnet_layer_recon() -> None:
    """
    Verify verbatim official H-Net RoutingModule + DeChunkLayer trains unsupervised via
    layer_recon + load_balancing_loss with zero base PLE weights modified under train_scope='router'.
    """
    torch.manual_seed(0)
    ple = _DummyQwen4PLE(hidden_size=32, ple_embed_dim=32, hc_count=4).eval()
    ple.requires_grad_(False)

    batches = []
    for _ in range(3):
        h_in = torch.randn(4, 16, 128)
        embs = torch.randn(4, 16, 32)
        vm = torch.ones(4, 16, dtype=torch.bool)
        with torch.no_grad():
            gv = (0.2 * ple.value_proj(embs).unsqueeze(-2).expand(-1, -1, 4, -1)).flatten(-2)
            teacher = gv + ple._short_conv(ple.norm_conv(gv))
        batches.append({
            "h_in": h_in,
            "embs": embs,
            "teacher": teacher,
            "mask": vm,
        })

    module = OfficialHNetQwenEngram(hidden_size=32, hc_count=4, bits=4)
    stats = train_official_hnet_layer_recon(
        ple=ple,
        module=module,
        cached_batches=batches,
        device=torch.device("cpu"),
        compression_ratio=4.0,
        train_scope="router",
        steps=35,
        lr=5e-3,
    )
    assert sum(p.numel() for p in ple.parameters() if p.requires_grad) == 0
    assert stats["trainable_params"] == 2 * 32 * 32
    assert stats["recon_loss_final"] <= stats["recon_loss_step_0"]

    stride_mod = OfficialHNetQwenEngram(hidden_size=32, hc_count=4, bits=4, fixed_stride=4)
    ple.ple_embedding = lambda ids, cache=None, **kw: torch.randn(ids.shape[0], ids.shape[1], 32)
    hook = OfficialHNetPLEHook(ple, stride_mod)
    out = hook(batches[0]["h_in"], torch.zeros(4, 16, dtype=torch.long), None)
    assert out.shape == batches[0]["h_in"].shape
    assert abs(hook.realized_lookup_rate() - 0.25) < 1e-6


def test_uv_per_model_env_builder() -> None:
    """
    Verify isolated per-model uv environment commands for base, qwen4, deepseek, and blt.
    """
    assert resolve_env_targets("all") == ["base", "qwen4", "deepseek", "blt"]
    cmds = build_uv_commands("blt", Path(".venvs"), "3.12", "https://download.pytorch.org/whl/cu130")
    assert cmds[0] == ["uv", "venv", "--python", "3.12", ".venvs/blt"]
    assert ".[dev,blt]" in cmds[1]
    assert "mslk" in cmds[2]


def test_blt_valid_mask_and_order_pruning() -> None:
    """
    Verify `BLTByteHashEngramController` excludes padding from lookup rates and skips pruned tables (`n > 6`).
    """
    torch.manual_seed(31)
    model = _DummyBLTModel(vocab=64, d_model=16).eval()
    ctrl = BLTByteHashEngramController(model, byte_offset=4, byte_group_sizes=[3, 4, 5, 6, 7, 8])
    hash_ids = torch.randint(0, 64, (2, 12))

    valid = torch.ones((2, 12), dtype=torch.bool)
    valid[1, 6:] = False
    ctrl.current_valid_mask = valid
    ctrl.spec = ModeSpec("fixed_stride_n2_ffill_int4", "fixed_stride", "ffill", 4, 0.0, 0.5, max_ngram_order=6)
    ctrl.reset_stats()
    out_clean = model(hash_ids)
    assert abs(ctrl.realized_lookup_rate() - 0.5) < 1e-6
    assert ctrl.total == 18

    with torch.no_grad():
        model.encoder_hash_tok_embedding[4].weight.fill_(1e4)
        model.encoder_hash_tok_embedding[5].weight.fill_(-1e4)
    ctrl.reset_stats()
    out_after = model(hash_ids)
    assert torch.equal(out_clean, out_after)


def test_eval_splits_disjoint_boundaries(tmp_path: Path) -> None:
    """
    Verify unified eval/calibration/train split boundaries have zero overlap and `read_jsonl_rows` caps cleanly.
    """
    assert FINEWEB_MAX_EVAL_DOCS == FINEWEB_CAL_START
    assert FINEWEB_CAL_END == FINEWEB_TRAIN_START
    assert CHINESE_MAX_EVAL_DOCS == CHINESE_TRAIN_START

    p = tmp_path / "sample.jsonl"
    p.write_text("\n".join(f'{{"id": {i}}}' for i in range(10)), encoding="utf-8")
    assert len(read_jsonl_rows(p, 0)) == 10
    assert len(read_jsonl_rows(p, 4)) == 4
