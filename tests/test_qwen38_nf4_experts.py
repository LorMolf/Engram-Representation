"""
Unit and integration tests for `Qwen/Qwen3.8-Flash-Next-FP8` shard-streamed loading,
`PackedNF4Experts`, direct-slice `FP8EmbeddingTable`, dynamic `head_bytes=160`, and `L24`/`L44` stats.
"""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from safetensors.torch import save_file
import torch
import torch.nn as nn
import torch.nn.functional as F

from evaluation.analyze_form_meaning_stats import analyze_cache_dir, resolve_primary_layer
from evaluation.qwen4_router_ops import build_qwen4_device_map
from evaluation.eval_acl_qwen4_suite import (
    build_repr_bootstrap_specs,
    mid_depth_layer_key,
    resolve_qwen_repr_layers,
)
from evaluation.form_meaning_collectors import (
    QWEN38_DECODER_TAPS,
    QWEN38_FM_LAYERS,
    qwen_decoder_taps_for_layers,
    qwen_fm_layers_for_taps,
)
from evaluation.qwen38_stream_loader import (
    EXPERT_TILE_SIZE,
    FP8EmbeddingTable,
    NativeFP8Experts,
    PackedNF4Experts,
    Qwen38ShardIngestor,
    _StreamedCPULUTHook,
    _assert_no_active_meta_and_all_bf16,
    _install_cpu_lut_hook,
    _prepare_qwen38_meta_skeleton,
    audit_weight_map_coverage,
    build_nf4_byte_pair_lut,
    dequantize_block_fp8,
    nf4_codebook,
    pack_nf4_groupwise,
    unpack_nf4_groupwise,
)
from evaluation.qwen4_router_ops import benchmark_sparse_cpu_lookup, ple_head_bytes_fp8
from evaluation.train_hnet_engram import _StopAfterLayer2, _TeacherCaptureHook


def _make_block_fp8(weight_fp32: torch.Tensor, block_size: int = 128) -> tuple[torch.Tensor, torch.Tensor]:
    """
    Quantize a 2D float32 weight matrix into `[block_size, block_size]` float8_e4m3fn + inverse scales.
    """
    rows, cols = weight_fp32.shape
    rb, cb = (rows + block_size - 1) // block_size, (cols + block_size - 1) // block_size
    scales = torch.empty((rb, cb), dtype=torch.float32)
    q_fp8 = torch.empty((rows, cols), dtype=torch.float8_e4m3fn)
    max_fp8 = 448.0
    for r in range(rb):
        r0, r1 = r * block_size, min((r + 1) * block_size, rows)
        for c in range(cb):
            c0, c1 = c * block_size, min((c + 1) * block_size, cols)
            blk = weight_fp32[r0:r1, c0:c1]
            sc = float(blk.abs().max().item()) / max_fp8
            sc = max(sc, 1e-8)
            scales[r, c] = sc
            q_fp8[r0:r1, c0:c1] = (blk / sc).clamp(-max_fp8, max_fp8).to(torch.float8_e4m3fn)
    return q_fp8, scales


def _reference_swiglu_experts(
    hidden_states: torch.Tensor,
    top_k_index: torch.Tensor,
    top_k_weights: torch.Tensor,
    gate_w: torch.Tensor,
    up_w: torch.Tensor,
    down_w: torch.Tensor,
) -> torch.Tensor:
    """
    Exact float32 reference MoE SwiGLU forward over routed experts.
    """
    out = torch.zeros_like(hidden_states, dtype=torch.float32)
    for e_idx in range(gate_w.shape[0]):
        tok_idx, slot_idx = torch.where(top_k_index == e_idx)
        if tok_idx.numel() == 0:
            continue
        x = hidden_states[tok_idx].float()
        act = F.silu(x @ gate_w[e_idx].float().T) * (x @ up_w[e_idx].float().T)
        y = act @ down_w[e_idx].float().T
        out.index_add_(0, tok_idx, y * top_k_weights[tok_idx, slot_idx].float().unsqueeze(-1))
    return out


def test_nf4_pack_unpack_and_block_fp8_dequant_accuracy() -> None:
    """
    Verify block-FP8 dequantization and group-64 NF4 packing preserve cosine > 0.992 and rel Frobenius < 0.12.
    """
    torch.manual_seed(7)
    raw = torch.randn(256, 256, dtype=torch.float32)
    q_fp8, sc_inv = _make_block_fp8(raw, block_size=128)
    deq_fp8 = dequantize_block_fp8(q_fp8, sc_inv, block_size=(128, 128))
    assert float((deq_fp8 - raw).norm() / raw.norm()) < 0.05

    packed, scales = pack_nf4_groupwise(deq_fp8, group_size=64)
    assert packed.dtype == torch.uint8 and packed.shape == (256, 128)
    assert scales.dtype == torch.bfloat16 and scales.shape == (256, 4)

    unpacked = unpack_nf4_groupwise(
        packed,
        scales,
        codebook=nf4_codebook(packed.device, torch.float32),
        group_size=64,
        out_dtype=torch.float32,
    )
    cos = float(F.cosine_similarity(unpacked.flatten(), deq_fp8.flatten(), dim=0).item())
    rel_err = float((unpacked - deq_fp8).norm() / deq_fp8.norm())
    assert cos > 0.992, f"NF4 cosine similarity too low: {cos}"
    assert rel_err < 0.12, f"NF4 relative Frobenius error too high: {rel_err}"


def test_packed_nf4_experts_decode_vs_prefill_and_native_fp8_parity() -> None:
    """
    Verify `PackedNF4Experts` decode vs prefill agreement and parity against `NativeFP8Experts` and reference.
    """
    torch.manual_seed(13)
    num_experts, hidden_dim, inter_dim = 6, 128, 128
    nf4_mod = PackedNF4Experts(num_experts, hidden_dim, inter_dim, group_size=64)
    fp8_mod = NativeFP8Experts(num_experts, hidden_dim, inter_dim, block_size=(128, 128))

    gate_ref = torch.randn(num_experts, inter_dim, hidden_dim) * 0.2
    up_ref = torch.randn(num_experts, inter_dim, hidden_dim) * 0.2
    down_ref = torch.randn(num_experts, hidden_dim, inter_dim) * 0.2

    for e_idx in range(num_experts):
        g_q, g_s = _make_block_fp8(gate_ref[e_idx])
        u_q, u_s = _make_block_fp8(up_ref[e_idx])
        d_q, d_s = _make_block_fp8(down_ref[e_idx])
        nf4_mod.set_expert_from_fp8(e_idx, g_q, g_s, u_q, u_s, d_q, d_s)
        fp8_mod.set_expert_from_fp8(e_idx, g_q, g_s, u_q, u_s, d_q, d_s)

    for n_tok in (16, 280):
        x = torch.randn(n_tok, hidden_dim, dtype=torch.float32)
        top_k_idx = torch.randint(0, num_experts, (n_tok, 2))
        top_k_w = torch.softmax(torch.randn(n_tok, 2), dim=-1)

        nf4_mod.force_path = "decode"
        y_dec = nf4_mod(x, top_k_idx, top_k_w)
        nf4_mod.force_path = "prefill"
        y_pre = nf4_mod(x, top_k_idx, top_k_w)
        nf4_mod.force_path = None

        assert torch.allclose(y_dec, y_pre, atol=1e-4, rtol=1e-5)

        y_fp8 = fp8_mod(x, top_k_idx, top_k_w)
        y_ref = _reference_swiglu_experts(x, top_k_idx, top_k_w, gate_ref, up_ref, down_ref)
        assert float(F.cosine_similarity(y_fp8.flatten(), y_ref.flatten(), dim=0).item()) > 0.995
        assert float(F.cosine_similarity(y_dec.flatten(), y_fp8.flatten(), dim=0).item()) > 0.985


def _write_mock_qwen38_shards(tmp_path: Path, n_shards: int, rows_per_shard: int, head_dim: int) -> tuple[Path, Path, dict[str, str], torch.Tensor]:
    """
    Write two realistic multi-shard safetensors files containing LUT slices, block-FP8 experts, and skipped visual/mtp keys.
    """
    total_rows = n_shards * rows_per_shard
    lut_scale = torch.tensor(0.02, dtype=torch.float32)
    lut_fp8 = ((torch.randn(total_rows, head_dim) * 0.5) / lut_scale).clamp(-448.0, 448.0).to(torch.float8_e4m3fn)

    shard0_path = tmp_path / "model-00001-of-00002.safetensors"
    shard1_path = tmp_path / "model-00002-of-00002.safetensors"
    shard0 = {
        "model.language_model.embed_tokens.weight": torch.randn(32, 64, dtype=torch.bfloat16),
        "model.language_model.layers.1.ple.ple_embedding.ngram_embedding.weight_scale": lut_scale,
        "model.visual.patch_embed.weight": torch.randn(4, 4, dtype=torch.bfloat16),
        "mtp.norm.weight": torch.ones(64, dtype=torch.bfloat16),
    }
    for k in range(2):
        shard0[f"model.language_model.layers.1.ple.ple_embedding.ngram_embedding.shard_{k}.weight"] = lut_fp8[k * rows_per_shard : (k + 1) * rows_per_shard]

    shard1: dict[str, torch.Tensor] = {}
    for k in range(2, n_shards):
        shard1[f"model.language_model.layers.1.ple.ple_embedding.ngram_embedding.shard_{k}.weight"] = lut_fp8[k * rows_per_shard : (k + 1) * rows_per_shard]

    for e_idx in range(2):
        g_q, g_s = _make_block_fp8(torch.randn(128, 128) * 0.2)
        u_q, u_s = _make_block_fp8(torch.randn(128, 128) * 0.2)
        d_q, d_s = _make_block_fp8(torch.randn(128, 128) * 0.2)
        prefix = f"model.language_model.layers.0.mlp.experts.{e_idx}"
        shard1[f"{prefix}.gate_proj.weight"] = g_q
        shard1[f"{prefix}.gate_proj.weight_scale_inv"] = g_s
        shard1[f"{prefix}.up_proj.weight"] = u_q
        shard1[f"{prefix}.up_proj.weight_scale_inv"] = u_s
        shard1[f"{prefix}.down_proj.weight"] = d_q
        shard1[f"{prefix}.down_proj.weight_scale_inv"] = d_s

    save_file(shard0, str(shard0_path))
    save_file(shard1, str(shard1_path))
    weight_map = {k: shard0_path.name for k in shard0}
    weight_map.update({k: shard1_path.name for k in shard1})
    return shard0_path, shard1_path, weight_map, lut_fp8


def test_qwen38_shard_ingestor_direct_slice_lut_and_flat_cache(tmp_path: Path) -> None:
    """
    Verify direct-slice `FP8EmbeddingTable` shard ingestion, `visual`/`mtp` skipping, and flat `.bin` round-trip.
    """
    torch.manual_seed(19)
    n_shards, rows_per_shard, head_dim = 4, 32, 160
    shard0_path, shard1_path, weight_map, lut_fp8 = _write_mock_qwen38_shards(tmp_path, n_shards, rows_per_shard, head_dim)

    lut_mod = FP8EmbeddingTable(n_shards * rows_per_shard, head_dim)
    exp_mod = PackedNF4Experts(num_experts=2, hidden_dim=128, intermediate_dim=128, group_size=64)
    lm = nn.Module()
    lm.embed_tokens = nn.Embedding(32, 64)
    layer0, layer1 = nn.Module(), nn.Module()
    layer0.mlp = nn.Module()
    layer0.mlp.experts = exp_mod
    layer1.ple = nn.Module()
    layer1.ple.ple_embedding = nn.Module()
    layer1.ple.ple_embedding.ngram_embedding = lut_mod
    lm.layers = nn.ModuleList([layer0, layer1])
    root = nn.Module()
    root.model = nn.Module()
    root.model.language_model = lm

    ingestor = Qwen38ShardIngestor(
        root,
        weight_map=weight_map,
        lut_table=lut_mod,
        split_parts=n_shards,
        gpu_layers=2,
        expert_quant="nf4",
        exec_device=torch.device("cpu"),
        max_loaded_layer=None,
    )
    ingestor.ingest_shard(shard0_path)
    ingestor.ingest_shard(shard1_path)

    assert ingestor.lut_shards_loaded == n_shards and ingestor.experts_loaded == 2
    assert torch.equal(lut_mod.weight.view(torch.uint8), lut_fp8.view(torch.uint8))

    cache_dir = tmp_path / "flat_lut"
    lut_mod.save_flat_cache(cache_dir)
    for use_mmap in (False, True):
        reloaded = FP8EmbeddingTable.load_flat_cache(cache_dir, mmap=use_mmap)
        idx = torch.tensor([[0, 31, 64, 127]], dtype=torch.long)
        assert torch.allclose(reloaded(idx), lut_mod(idx), atol=1e-6)


class _StubNGramEmbedding:
    """
    Minimal upstream-compatible n-gram embedding stub for dynamic `head_bytes` CPU gather profiling tests.
    """

    def __init__(self, head_dim: int) -> None:
        self.layer_idx = 1
        self.ngram_size = 3
        self.context_len = 2
        self.heads_per_ngram = 8
        self.head_dim_per_ngram = int(head_dim)
        self.eos_token_id = 0
        self.layer_multipliers = torch.tensor([1000003, 1000033, 1000037], dtype=torch.int64)
        self.ngram_heads_vocab_sizes = torch.full((16,), 32, dtype=torch.int64)
        self.ngram_heads_offsets = torch.arange(16, dtype=torch.int64) * 32
        self.ngram_embedding = nn.Embedding(512, head_dim)

    def _shift_right_ignore_eos(self, x: torch.Tensor, shift: int) -> torch.Tensor:
        if shift == 0:
            return x
        pad = torch.full((x.shape[0], shift), self.eos_token_id, dtype=x.dtype, device=x.device)
        return torch.cat((pad, x[:, :-shift]), dim=-1)


def test_qwen38_device_map_and_dynamic_head_bytes() -> None:
    """
    Verify 48-layer device maps and dynamic `head_bytes=160` vs `128` CPU sparse-gather profiling.
    """
    dm_48 = build_qwen4_device_map(gpu_layers=32, cpu_layers=16, num_layers=48)
    assert dm_48["model.language_model.layers.31"] == 0
    assert dm_48["model.language_model.layers.32"] == "cpu"
    assert dm_48["model.language_model.layers.47"] == "cpu"
    assert dm_48["model.language_model.layers.1.ple.ple_embedding"] == "cpu"
    assert build_qwen4_device_map(gpu_layers=48, cpu_layers=0, num_layers=48)["model.language_model.layers.47"] == 0
    assert build_qwen4_device_map(gpu_layers=20, cpu_layers=20, num_layers=48)["model.language_model.layers.47"] == "disk"

    with pytest.raises(AssertionError):
        build_qwen4_device_map(gpu_layers=30, cpu_layers=20, num_layers=48)

    for head_dim in (128, 160):
        pe = _StubNGramEmbedding(head_dim)
        assert ple_head_bytes_fp8(pe) == head_dim
        fake_model = SimpleNamespace(
            model=SimpleNamespace(
                language_model=SimpleNamespace(
                    layers=[SimpleNamespace(), SimpleNamespace(ple=SimpleNamespace(ple_embedding=pe))]
                )
            )
        )
        sample_ids = torch.randint(1, 20, (2, 16), dtype=torch.long)
        prof = benchmark_sparse_cpu_lookup(fake_model, sample_ids, rates=(1.0, 0.25), repeats=2)
        assert len(prof) == 2
        assert prof[0]["head_bytes_fp8"] == head_dim
        assert abs(prof[0]["kb_per_token"] - (16 * head_dim / 1024.0)) < 1e-6


def _make_magpie_meta(n_rows: int, split: str) -> list[dict]:
    """
    Build compact synthetic MAGPIE metadata rows for form-vs-meaning stats tests.
    """
    prefix = "m" if split == "train" else "e"
    return [
        {
            "text": f"idiom {split} sentence {i}",
            "idiom": f"{prefix}_idiom_{i % 4}",
            "surface_envelope": f"{prefix}_idiom_{i % 4}",
            "envelope_start": 0,
            "envelope_end": 5,
            "is_idiom": i % 2,
            "orig_split": split,
            "cluster_id": f"{prefix}_{i % 4}",
        }
        for i in range(n_rows)
    ]


def _build_qwen38_fm_manifest(n_rows: int) -> dict:
    """
    Build a compact synthetic 48-layer form-vs-meaning manifest for `L24`/`L44` stats verification.
    """
    return {
        "model": "qwen4",
        "model_id": "Qwen/Qwen3.8-Flash-Next-FP8",
        "layers": list(QWEN38_FM_LAYERS),
        "dataset_manifests": {"smoke": True},
        "magpie_train_meta": _make_magpie_meta(n_rows, "train"),
        "magpie_eval_meta": _make_magpie_meta(n_rows, "test"),
        "wic_meta": [
            {
                "sentence1": f"bank {i}",
                "sentence2": f"river {i}",
                "label": i % 2,
                "identical_prefix": False,
                "same_surface": True,
                "cluster_id": f"w_{i % 8}",
            }
            for i in range(n_rows)
        ],
        "flores_meta": [
            {
                "en": f"science sentence {i}",
                "zh": f"科学句子 {i}",
                "pair_id": i,
                "cluster_id": f"fl_{i}",
                "unseen_url": True,
                "has_numeral_or_latin_in_zh": False,
            }
            for i in range(n_rows)
        ],
        "modes_meta": {
            "on": {"flores_only": False, "en_bpb": 0.62, "en_bpb_rate": 1.0},
            "off": {"flores_only": False, "en_bpb": 0.69, "en_bpb_rate": 0.0},
        },
    }


def test_qwen38_dynamic_l24_stats_and_crossover(tmp_path: Path) -> None:
    """
    Verify dynamic `L24` mid-depth keys in ACL bootstrap specs and `L2`-vs-`L24`/`L44` form-meaning crossover.
    """
    assert resolve_qwen_repr_layers("auto", 40) == (2, 12, 20, 28)
    assert resolve_qwen_repr_layers("auto", 48) == (2, 14, 24, 34)
    assert mid_depth_layer_key((2, 14, 24, 34)) == "L24"
    assert qwen_decoder_taps_for_layers(48) == QWEN38_DECODER_TAPS
    assert qwen_fm_layers_for_taps(QWEN38_DECODER_TAPS) == QWEN38_FM_LAYERS

    specs = build_repr_bootstrap_specs(
        "L24",
        {
            "fn_rows": [{"sentence_id": "s0"}],
            "wic_va": [{"cluster_id": "c0"}],
            "paws_va": [{"cluster_id": "p0"}],
        },
        ["f0"],
        include_paws=True,
    )
    keys = [k for k, _ in specs]
    assert "fewnerd_final_L24_knn1" in keys and "wic_L24_probe" in keys and "paws_L24_probe" in keys

    cache_dir = tmp_path / "fm_qwen38"
    cache_dir.mkdir(parents=True)
    n_rows, d = 16, 12
    manifest = _build_qwen38_fm_manifest(n_rows)
    assert resolve_primary_layer(manifest) == "L24"
    (cache_dir / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")

    rng = np.random.default_rng(5)
    streams = ("magpie_train", "magpie_eval", "wic_s1", "wic_s2", "flores_en", "flores_zh")
    for mode_name, scale in (("on", 1.0), ("off", 0.5)):
        arrs: dict[str, np.ndarray] = {}
        for stream in streams:
            for pool in ("final", "mean"):
                for lay in QWEN38_FM_LAYERS:
                    arrs[f"{stream}__{pool}__{lay}"] = (rng.normal(size=(n_rows, d)) * scale).astype(np.float16)
            arrs[f"{stream}__span_rate"] = np.full(n_rows, 1.0 if mode_name == "on" else 0.0, dtype=np.float32)
        np.savez(cache_dir / f"{mode_name}.npz", **arrs)

    res = analyze_cache_dir(cache_dir, tmp_path / "qwen38_fm_stats.json", n_reps=40)
    assert res["primary_layer"] == "L24"
    cx = res["flores_depth_crossover"]["on_vs_off"]
    assert cx["mid_layer"] == "L24" and cx["deep_layer"] == "L44"
    assert "delta_L24" in cx and "diff_in_diff_L2_minus_L24" in cx and "delta_L44" in cx


class _MockPLEWrapper(nn.Module):
    """
    Minimal PLE module compatible with `_StreamedCPULUTHook` and Stage-A `_TeacherCaptureHook`.
    """

    def __init__(self, lut_table: FP8EmbeddingTable, hidden_dim: int = 32) -> None:
        super().__init__()
        self.ple_embedding = _MockStreamedPLEEmbedding(lut_table)
        self.out_proj = nn.Linear(lut_table.embedding_dim, hidden_dim, bias=False, dtype=torch.bfloat16)

    def forward(self, hidden_states: torch.Tensor, input_ids: torch.Tensor, cache=None, conv_mask=None, **kwargs) -> torch.Tensor:
        del conv_mask, kwargs
        embs = self.ple_embedding(input_ids, cache)
        return self.out_proj(embs.to(hidden_states.dtype)) + hidden_states * 0.1


class _MockStreamedPLEEmbedding(nn.Module):
    """
    Minimal `ple_embedding` stub wrapping an `FP8EmbeddingTable` for `_StreamedCPULUTHook` testing.
    """

    def __init__(self, lut_table: FP8EmbeddingTable) -> None:
        super().__init__()
        self.ngram_embedding = lut_table

    def forward(self, input_ids: torch.Tensor, cache=None, **kwargs) -> torch.Tensor:
        del cache, kwargs
        return self.ngram_embedding(input_ids % self.ngram_embedding.num_embeddings)


def _build_cross_shard_meta_model_and_shards(tmp_path: Path) -> tuple[nn.Module, FP8EmbeddingTable, Path, Path, dict[str, str]]:
    """
    Build a meta-initialized 2-layer model (with BF16 `A_log` & `lm_head`) and two shards splitting one expert across them.
    """
    n_shards, rows_per_shard, head_dim = 2, 16, 32
    lut_scale = torch.tensor(0.05, dtype=torch.bfloat16)
    lut_fp8 = ((torch.randn(n_shards * rows_per_shard, head_dim) * 0.4) / 0.05).clamp(-448.0, 448.0).to(torch.float8_e4m3fn)
    g_q, g_s = _make_block_fp8(torch.randn(128, 128) * 0.2)
    u_q, u_s = _make_block_fp8(torch.randn(128, 128) * 0.2)
    d_q, d_s = _make_block_fp8(torch.randn(128, 128) * 0.2)

    shard1_tensors = {
        "model.language_model.embed_tokens.weight": torch.randn(16, 32, dtype=torch.bfloat16),
        "model.language_model.layers.0.linear_attn.A_log": torch.randn(8, dtype=torch.bfloat16),
        "model.language_model.layers.0.mlp.experts.0.gate_proj.weight": g_q,
        "model.language_model.layers.0.mlp.experts.0.gate_proj.weight_scale_inv": g_s,
        "model.language_model.layers.0.mlp.experts.0.up_proj.weight": u_q,
        "model.language_model.layers.0.mlp.experts.0.up_proj.weight_scale_inv": u_s,
        "model.language_model.layers.1.ple.ple_embedding.ngram_embedding.weight_scale": lut_scale,
        "model.language_model.layers.1.ple.ple_embedding.ngram_embedding.shard_0.weight": lut_fp8[:rows_per_shard],
    }
    shard2_tensors = {
        "model.language_model.layers.0.mlp.experts.0.down_proj.weight": d_q,
        "model.language_model.layers.0.mlp.experts.0.down_proj.weight_scale_inv": d_s,
        "model.language_model.layers.1.ple.ple_embedding.ngram_embedding.shard_1.weight": lut_fp8[rows_per_shard:],
        "model.language_model.layers.1.ple.out_proj.weight": torch.randn(32, head_dim, dtype=torch.bfloat16),
        "lm_head.weight": torch.randn(16, 32, dtype=torch.bfloat16),
    }
    s1, s2 = tmp_path / "model-00001-of-00002.safetensors", tmp_path / "model-00002-of-00002.safetensors"
    save_file(shard1_tensors, str(s1))
    save_file(shard2_tensors, str(s2))
    weight_map = {k: s1.name for k in shard1_tensors}
    weight_map.update({k: s2.name for k in shard2_tensors})

    lut_mod = FP8EmbeddingTable(n_shards * rows_per_shard, head_dim, scale_dtype=torch.bfloat16)
    with torch.device("meta"):
        lm = nn.Module()
        lm.embed_tokens = nn.Embedding(16, 32, dtype=torch.bfloat16)
        layer0, layer1 = nn.Module(), nn.Module()
        layer0.linear_attn = nn.Module()
        layer0.linear_attn.A_log = nn.Parameter(torch.empty(8, dtype=torch.bfloat16))
        layer0.mlp = nn.Module()
        layer1.ple = _MockPLEWrapper(lut_mod, hidden_dim=32)
        lm.layers = nn.ModuleList([layer0, layer1])
        root = nn.Module()
        root.model = nn.Module()
        root.model.language_model = lm
        root.lm_head = nn.Linear(32, 16, bias=False, dtype=torch.bfloat16)
    layer0.mlp.experts = PackedNF4Experts(num_experts=1, hidden_dim=128, intermediate_dim=128, group_size=64)
    layer1.ple.ple_embedding.ngram_embedding = lut_mod
    return root, lut_mod, s1, s2, weight_map


def test_qwen38_cross_shard_experts_all_bf16_skeleton_prestream_audit_and_cpu_lut_hook(tmp_path: Path) -> None:
    """
    Verify cross-shard expert assembly, all-BF16 active non-expert params, pre-stream `weight_map` audit, and CPU LUT hook.
    """
    torch.manual_seed(29)
    root, lut_mod, s1, s2, weight_map = _build_cross_shard_meta_model_and_shards(tmp_path)

    # Pre-stream audit fails fast when an active learned tensor is omitted from weight_map.
    broken_map = {k: v for k, v in weight_map.items() if k != "model.language_model.layers.0.linear_attn.A_log"}
    with pytest.raises(KeyError):
        audit_weight_map_coverage(root, broken_map, max_loaded_layer=None)
    audit_weight_map_coverage(root, weight_map, max_loaded_layer=None)

    ingestor = Qwen38ShardIngestor(
        root, weight_map=weight_map, lut_table=lut_mod, split_parts=2,
        gpu_layers=2, expert_quant="nf4", exec_device=torch.device("cpu"), max_loaded_layer=None,
    )
    ingestor.ingest_shard(s1)
    assert len(ingestor.pending_experts) == 1 and ingestor.experts_loaded == 0
    ingestor.ingest_shard(s2)
    ingestor.assert_complete()
    assert ingestor.experts_loaded == 1 and ingestor.lut_shards_loaded == 2

    _assert_no_active_meta_and_all_bf16(root, max_loaded_layer=None)
    for name, p in root.named_parameters():
        if ".ple.ple_embedding.ngram_embedding." in name or ".mlp.experts." in name:
            continue
        assert p.dtype == torch.bfloat16

    # Non-BF16 active float parameter triggers assertion failure.
    root.model.language_model.layers[0].linear_attn.A_log.data = torch.randn(8, dtype=torch.float32)
    with pytest.raises(AssertionError):
        _assert_no_active_meta_and_all_bf16(root, max_loaded_layer=None)
    root.model.language_model.layers[0].linear_attn.A_log.data = torch.randn(8, dtype=torch.bfloat16)

    # _StreamedCPULUTHook wraps idempotently and interoperates cleanly with Stage-A _TeacherCaptureHook.
    _install_cpu_lut_hook(root, ple_idx=1)
    pe = root.model.language_model.layers[1].ple.ple_embedding
    assert isinstance(pe.forward, _StreamedCPULUTHook) and getattr(pe.forward, "_is_cpu_lut_wrapped", False)
    first_hook = pe.forward
    _install_cpu_lut_hook(root, ple_idx=1)
    assert pe.forward is first_hook

    ple = root.model.language_model.layers[1].ple
    cap = _TeacherCaptureHook(ple, ple.forward, cache_dir=tmp_path / "recon")
    with pytest.raises(_StopAfterLayer2):
        cap(torch.randn(2, 5, 32, dtype=torch.bfloat16), torch.randint(0, 32, (2, 5)), cache=None)
    assert len(cap.batches) == 1
    saved = torch.load(cap.batches[0], map_location="cpu", weights_only=True)
    assert "teacher" not in saved and saved["embs_packed"].dtype == torch.bfloat16 and saved["h_in_packed"].shape == (10, 32)


def _dequantized_nf4_fp32_weights(nf4_mod: PackedNF4Experts) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    Unpack `PackedNF4Experts` weights into exact FP32 `(gate, up, down)` matrices for reference matmul checks.
    """
    w_gu = unpack_nf4_groupwise(nf4_mod.gate_up_packed, nf4_mod.gate_up_scales, group_size=nf4_mod.group_size, out_dtype=torch.float32)
    w_dn = unpack_nf4_groupwise(nf4_mod.down_packed, nf4_mod.down_scales, group_size=nf4_mod.group_size, out_dtype=torch.float32)
    w_gate, w_up = w_gu.chunk(2, dim=1)
    return w_gate, w_up, w_dn


class _RecordingEmbedding:
    """
    Callable wrapper around `F.embedding` recording index dtypes and maximum allocated output tensor bytes.
    """

    def __init__(self, orig_fn) -> None:
        self.orig_fn = orig_fn
        self.dtypes: list[torch.dtype] = []
        self.max_bytes = 0

    def __call__(self, inp: torch.Tensor, weight: torch.Tensor, *args, **kwargs) -> torch.Tensor:
        self.dtypes.append(inp.dtype)
        out = self.orig_fn(inp, weight, *args, **kwargs)
        self.max_bytes = max(self.max_bytes, out.numel() * out.element_size())
        return out


def test_packed_nf4_int32_embedding_lut_fp32_ref_tolerance_and_gpu_assert(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """
    Verify int32 `F.embedding` byte-pair unpack (zero int64), BF16 decode & 64-expert tiled prefill tolerance vs FP32 ref, and GPU-only assert.
    """
    torch.manual_seed(37)
    num_experts, hidden_dim, inter_dim = EXPERT_TILE_SIZE + 6, 128, 128
    nf4_mod = PackedNF4Experts(num_experts, hidden_dim, inter_dim, group_size=64)
    for e_idx in range(num_experts):
        g_q, g_s = _make_block_fp8(torch.randn(inter_dim, hidden_dim) * 0.08)
        u_q, u_s = _make_block_fp8(torch.randn(inter_dim, hidden_dim) * 0.08)
        d_q, d_s = _make_block_fp8(torch.randn(hidden_dim, inter_dim) * 0.08)
        nf4_mod.set_expert_from_fp8(e_idx, g_q, g_s, u_q, u_s, d_q, d_s)

    w_gate_ref, w_up_ref, w_dn_ref = _dequantized_nf4_fp32_weights(nf4_mod)
    rec = _RecordingEmbedding(F.embedding)
    monkeypatch.setattr(F, "embedding", rec)

    for n_tok, mode in ((4, "decode"), (24, "prefill")):
        x_bf16 = torch.randn(n_tok, hidden_dim, dtype=torch.bfloat16)
        top_k_idx = torch.randint(0, num_experts, (n_tok, 2))
        top_k_w = torch.softmax(torch.randn(n_tok, 2), dim=-1).to(torch.bfloat16)
        nf4_mod.force_path = mode
        y_bf16 = nf4_mod(x_bf16, top_k_idx, top_k_w)
        nf4_mod.force_path = None
        y_ref = _reference_swiglu_experts(x_bf16.float(), top_k_idx, top_k_w.float(), w_gate_ref, w_up_ref, w_dn_ref)
        assert torch.allclose(y_bf16.float(), y_ref, atol=2e-2, rtol=1e-2)

    assert rec.dtypes and all(dt == torch.int32 for dt in rec.dtypes)
    single_tile_bf16_bytes = EXPERT_TILE_SIZE * (2 * inter_dim) * hidden_dim * 2
    assert rec.max_bytes <= int(single_tile_bf16_bytes * 1.15)
    assert build_nf4_byte_pair_lut().shape == (256, 2)

    # Assert cpu_layers > 0 with expert_quant='nf4' fails fast in skeleton validation.
    import transformers  # noqa: PLC0415

    fake_cfg = SimpleNamespace(dtype=None, text_config=SimpleNamespace(num_hidden_layers=48, dtype="bfloat16"))
    monkeypatch.setattr(transformers.AutoConfig, "from_pretrained", classmethod(lambda cls, *a, **k: fake_cfg))
    with pytest.raises(AssertionError, match="NF4 inference requires"):
        _prepare_qwen38_meta_skeleton("Qwen/Qwen3.8-Flash-Next-FP8", gpu_layers=32, cpu_layers=16, expert_quant="nf4", max_loaded_layer=None)

    # Verify flat LUT cache rejects mismatched revision and respects disk-space safety guard.
    lut_dir = tmp_path / "lut_rev"
    lut_tbl = FP8EmbeddingTable(32, 16)
    assert lut_tbl.save_flat_cache(lut_dir, model_id="Qwen/Qwen3.8-Flash-Next-FP8", revision="rev_a") is True
    assert FP8EmbeddingTable.load_flat_cache(lut_dir, expected_model_id="Qwen/Qwen3.8-Flash-Next-FP8", expected_revision="rev_b") is None
    assert FP8EmbeddingTable.load_flat_cache(lut_dir, expected_model_id="Qwen/Qwen3.8-Flash-Next-FP8", expected_revision="rev_a") is not None

    low_disk_dir = tmp_path / "lut_low_disk"
    assert lut_tbl.save_flat_cache(low_disk_dir, model_id="Qwen/Qwen3.8-Flash-Next-FP8", revision="rev_a", min_free_bytes=10**18) is False
    assert not (low_disk_dir / "ngram_fp8.bin").exists()


def test_qwen38_model_slug_and_path_isolation() -> None:
    """
    Verify Qwen3.8 resolves distinct `qwen38` artifact paths across every training, evaluation, and audit entry point.
    """
    from evaluation.acl_bootstrap_stats import model_slug_from_id
    from evaluation.analyze_hnet_routing import resolve_hnet_routing_paths
    from evaluation.analyze_router_vs_lexical import resolve_router_vs_lexical_paths
    from evaluation.audit_form_meaning import resolve_form_meaning_paths
    from evaluation.eval_acl_qwen4_suite import resolve_qwen_suite_paths
    from evaluation.train_hnet_engram import resolve_train_engram_out_dir

    q38 = "Qwen/Qwen3.8-Flash-Next-FP8"
    q4 = "Qwen/Qwen4-35B-A3B-FP8"
    assert model_slug_from_id(q38) == "qwen38"
    assert resolve_train_engram_out_dir(q38, "auto").name == "qwen38_hnet_conv"
    assert resolve_qwen_suite_paths(q38, "auto", "auto", "auto") != resolve_qwen_suite_paths(q4, "auto", "auto", "auto")
    assert resolve_form_meaning_paths(q38, "auto", "auto", "auto") != resolve_form_meaning_paths(q4, "auto", "auto", "auto")
    assert resolve_hnet_routing_paths(q38, "auto", "auto") != resolve_hnet_routing_paths(q4, "auto", "auto")
    assert resolve_router_vs_lexical_paths(q38, "auto", "auto") != resolve_router_vs_lexical_paths(q4, "auto", "auto")


def test_qwen38_parity_top1_and_kl_spooled_exact(tmp_path: Path) -> None:
    """
    Verify disk-spooled float32 parity log-probs match in-memory top-1 agreement and KL bit-for-bit.
    """
    from evaluation.qwen38_stream_loader import _compute_top1_and_kl

    torch.manual_seed(41)
    fp8_mem = [F.log_softmax(torch.randn(12, 32), dim=-1) for _ in range(3)]
    nf4_mem = [F.log_softmax(torch.randn(12, 32), dim=-1) for _ in range(3)]
    top1_mem, kl_mem = _compute_top1_and_kl(fp8_mem, nf4_mem)

    spooled: list[Path] = []
    for idx, t in enumerate(fp8_mem):
        p = tmp_path / f"doc_{idx:04d}.pt"
        torch.save(t, p)
        spooled.append(p)
    top1_disk, kl_disk = _compute_top1_and_kl(spooled, nf4_mem)
    assert top1_disk == top1_mem and kl_disk == kl_mem


class _DummyRotary(nn.Module):
    """
    Minimal rotary stub accepting `config` for `_replace_qwen38_experts_and_lut` unit tests.
    """

    def __init__(self, config) -> None:
        super().__init__()
        self.config = config


def test_qwen38_prefix_layers_stay_native_fp8_under_nf4() -> None:
    """
    Verify `_replace_qwen38_experts_and_lut` retains `NativeFP8Experts` on layers `<= ple_idx` even under `expert_quant='nf4'`.
    """
    from evaluation.qwen38_stream_loader import NativeFP8Experts, PackedNF4Experts, _replace_qwen38_experts_and_lut

    text_cfg = SimpleNamespace(
        num_experts=4,
        hidden_size=128,
        moe_intermediate_size=128,
        num_hidden_layers=4,
        ple_layers=[1],
        ple_ngram_size=3,
        ple_heads_per_ngram=2,
        ple_head_dim_per_ngram=8,
    )
    layers = [
        SimpleNamespace(mlp=SimpleNamespace(experts=None))
        for _ in range(4)
    ]
    layers[1].ple = SimpleNamespace(ple_embedding=SimpleNamespace(ngram_embedding=SimpleNamespace(num_embeddings=32, embedding_dim=16)))
    lm = SimpleNamespace(layers=layers, rotary_emb=_DummyRotary(text_cfg))
    model = SimpleNamespace(model=SimpleNamespace(language_model=lm))
    _replace_qwen38_experts_and_lut(
        model,
        text_cfg,
        gpu_layers=4,
        exec_device=torch.device("cpu"),
        expert_quant="nf4",
        nf4_group_size=64,
        max_loaded_layer=None,
        lut_cache_dir=None,
        mmap_lut=False,
    )
    assert isinstance(layers[0].mlp.experts, NativeFP8Experts)
    assert isinstance(layers[1].mlp.experts, NativeFP8Experts)
    assert isinstance(layers[2].mlp.experts, PackedNF4Experts)
    assert isinstance(layers[3].mlp.experts, PackedNF4Experts)
