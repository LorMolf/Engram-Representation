"""
Unit tests verifying the HNetGatedEngram bridge over verbatim upstream Engram and ConceptMoE
modules, non-learned boundary controls, analytical RAM/bandwidth scaling, and perturbations.

Usage:
    pytest -q
"""

from __future__ import annotations

import random

import numpy as np
import torch

from data.prepare_streams import perturb_text
from evaluation.profile_efficiency import compute_analytical_footprint
from memory.hnet_engram_bridge import (
    HNetGatedEngram,
    compute_rolling_byte_hashes,
    make_control_boundary_mask,
)


SAMPLE_SENTENCE = "DeepSeek Engram pairs multi-head suffix hashing with context-aware gating."


def test_hnet_gated_engram_bridge_forward_backward_and_controls() -> None:
    """
    Verify verbatim upstream Engram + ConceptMoE forward/backward and exact circular-shift rate match.
    """
    torch.manual_seed(7)
    raw_np = np.array([list(SAMPLE_SENTENCE.encode("utf-8"))], dtype=np.int64)
    raw_ids = torch.from_numpy(raw_np)
    head_vocab_sizes = [1009, 1013, 1019, 1021]
    hash_ids = compute_rolling_byte_hashes(raw_np, orders=(2, 3, 4, 5), head_vocab_sizes=head_vocab_sizes)
    hidden = torch.randn((1, raw_ids.shape[1], 1, 64), requires_grad=True)

    # learned H-Net/ConceptMoE boundary gating
    hnet_bridge = HNetGatedEngram(
        hidden_size=64,
        list_of_head_vocab_sizes=head_vocab_sizes,
        head_embed_dim=16,
        routing_mode="hnet_boundary",
        compress_ratio=4,
        hc_mult=1,
    )
    hnet_bridge.train()
    out = hnet_bridge(hidden, hash_ids, raw_input_ids=raw_ids)
    assert out["output"].shape == hidden.shape
    assert out["gates"].shape == (1, raw_ids.shape[1], 1)
    assert 0.0 < out["lookup_fraction"].item() <= 1.0
    (out["output"].pow(2).mean() + 0.03 * out["aux_loss"]).backward()
    assert hidden.grad is not None and torch.isfinite(hidden.grad).all()

    # circular shift control must preserve exact lookup count
    gen = torch.Generator().manual_seed(11)
    shifted_mask = make_control_boundary_mask(
        raw_ids,
        mode="circular_shift",
        reference_mask=out["boundary_mask"].detach(),
        generator=gen,
    )
    assert shifted_mask.sum().item() == out["boundary_mask"].detach().sum().item()

    # verify all non-learned control modes execute cleanly
    for mode in ("all", "fixed_stride", "spacebyte", "circular_shift"):
        ctrl = HNetGatedEngram(
            hidden_size=64,
            list_of_head_vocab_sizes=head_vocab_sizes,
            head_embed_dim=16,
            routing_mode=mode,
            compress_ratio=4,
            hc_mult=1,
        )
        ctrl_out = ctrl(
            hidden.detach(),
            hash_ids,
            raw_input_ids=raw_ids,
            reference_mask=out["boundary_mask"].detach(),
        )
        assert ctrl_out["output"].shape == hidden.shape


def test_analytical_ram_and_bandwidth_compounding() -> None:
    """
    Confirm 4-bit quantization and 4x lookup thinning compound multiplicatively on lookup I/O.
    """
    bf16_all = compute_analytical_footprint(
        total_table_rows=1_000_000,
        head_dim=16,
        num_heads_per_lookup=8,
        num_engram_layers=1,
        quant_bits=16,
        lookup_rate_per_step=1.0,
        bytes_per_step=1.0,
    )
    int4_chunked = compute_analytical_footprint(
        total_table_rows=1_000_000,
        head_dim=16,
        num_heads_per_lookup=8,
        num_engram_layers=1,
        quant_bits=4,
        lookup_rate_per_step=0.25,
        bytes_per_step=1.0,
    )
    assert np.isclose(bf16_all["table_ram_gb"] / int4_chunked["table_ram_gb"], 4.0)
    assert np.isclose(bf16_all["kb_per_utf8_byte"] / int4_chunked["kb_per_utf8_byte"], 16.0)


def test_noisy_hellaswag_perturbations() -> None:
    """
    Verify all five BLT/H-Net character perturbations produce non-empty outputs.
    """
    rng = random.Random(23)
    for mode in ("antspeak", "drop", "randomcase", "repeat", "uppercase"):
        perturbed = perturb_text(SAMPLE_SENTENCE, mode, rng)
        assert isinstance(perturbed, str) and len(perturbed) > 0
    assert perturb_text("Engram", "antspeak", rng) == "E N G R A M"
