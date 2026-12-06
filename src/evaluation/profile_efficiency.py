"""
Standardized RAM footprint and lookup-bandwidth profiler for upstream Engram and H-Net
boundary-gated n-gram table variants.

Computes analytical capacity (GB) and PCIe/DRAM fetch budgets normalized both per token and
per UTF-8 byte, plus live wall-clock microbenchmarks on a single GPU (e.g., Colab A100).

Usage:
    python -m evaluation.profile_efficiency --device cuda --output .cache/runs/efficiency_profile.json
"""

from __future__ import annotations

import argparse
import json
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import torch

from memory.hnet_engram_bridge import HNetGatedEngram, compute_rolling_byte_hashes


# Decimal GB matching hardware datasheets and DeepSeek / CXL-Engram papers.
BYTES_PER_GB = 1e9

# Average UTF-8 bytes per subword token on English FineWeb-Edu (H-Net calibration).
DEFAULT_BYTES_PER_TOKEN = 4.57


@dataclass
class TableEfficiencyStats:
    """
    Analytical RAM and lookup-bandwidth summary for one n-gram table configuration.
    """

    name: str
    granularity: str
    routing_mode: str
    table_ram_gb: float
    effective_bits: float
    lookup_rate_per_step: float
    kb_per_step: float
    kb_per_utf8_byte: float
    realized_step_ms: float
    throughput_utf8_kb_per_sec: float


def compute_analytical_footprint(
    total_table_rows: int,
    head_dim: int,
    num_heads_per_lookup: int,
    num_engram_layers: int,
    quant_bits: int,
    lookup_rate_per_step: float,
    bytes_per_step: float,
) -> dict[str, float]:
    """
    Compute standardized RAM (GB) and lookup I/O (KB/step and KB/UTF-8 byte).

    Args:
        total_table_rows: Total rows stored across all heads in one table layer.
        head_dim: Embedding dimension per head.
        num_heads_per_lookup: Number of rows fetched per active lookup step.
        num_engram_layers: Number of layers carrying an n-gram table.
        quant_bits: Effective bitwidth per weight (e.g., 16, 8, 4, 2).
        lookup_rate_per_step: Fraction of positions triggering a table lookup (1.0 or 1/R).
        bytes_per_step: UTF-8 bytes represented by one step (1.0 for bytes, ~4.57 for BPE).

    Returns:
        Dictionary of analytical RAM and lookup bandwidth metrics.
    """
    bytes_per_param = quant_bits / 8.0
    table_ram_gb = (num_engram_layers * total_table_rows * head_dim * bytes_per_param) / BYTES_PER_GB
    bytes_per_active_lookup = num_engram_layers * num_heads_per_lookup * head_dim * bytes_per_param
    kb_per_step = (bytes_per_active_lookup * lookup_rate_per_step) / 1024.0
    kb_per_utf8_byte = kb_per_step / bytes_per_step

    return {
        "table_ram_gb": float(table_ram_gb),
        "kb_per_step": float(kb_per_step),
        "kb_per_utf8_byte": float(kb_per_utf8_byte),
    }


def benchmark_bridge_variant(
    name: str,
    granularity: str,
    routing_mode: str,
    head_vocab_sizes: list[int],
    head_embed_dim: int,
    hidden_size: int,
    compress_ratio: int,
    quant_bits: int,
    batch_size: int,
    seq_len: int,
    device: str,
    warmup_iters: int = 5,
    timed_iters: int = 20,
) -> TableEfficiencyStats:
    """
    Measure lookup sparsity, step latency, and UTF-8 throughput using upstream Engram + ConceptMoE.
    """
    torch_device = torch.device(device)
    if torch_device.type == "cuda":
        dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    else:
        dtype = torch.float32

    module = HNetGatedEngram(
        hidden_size=hidden_size,
        list_of_head_vocab_sizes=head_vocab_sizes,
        head_embed_dim=head_embed_dim,
        routing_mode=routing_mode,
        compress_ratio=compress_ratio,
        hc_mult=1,
    ).to(device=torch_device, dtype=dtype)
    module.eval()

    rng = np.random.default_rng(42)
    raw_np = rng.integers(32, 126, size=(batch_size, seq_len), dtype=np.int64)
    raw_ids = torch.from_numpy(raw_np).to(torch_device)
    orders = tuple(range(2, 2 + len(head_vocab_sizes)))
    hash_ids = compute_rolling_byte_hashes(raw_np, orders=orders, head_vocab_sizes=head_vocab_sizes).to(torch_device)
    hidden = torch.randn((batch_size, seq_len, 1, hidden_size), device=torch_device, dtype=dtype)

    with torch.no_grad():
        for _ in range(warmup_iters):
            out = module(hidden, hash_ids, raw_input_ids=raw_ids)

        if torch_device.type == "cuda":
            torch.cuda.synchronize()
        start = time.perf_counter()
        for _ in range(timed_iters):
            out = module(hidden, hash_ids, raw_input_ids=raw_ids)
        if torch_device.type == "cuda":
            torch.cuda.synchronize()
        elapsed_sec = (time.perf_counter() - start) / timed_iters

    lookup_rate = float(out["lookup_fraction"].item())
    bytes_per_step = 1.0 if granularity == "byte" else DEFAULT_BYTES_PER_TOKEN
    analytical = compute_analytical_footprint(
        total_table_rows=sum(head_vocab_sizes),
        head_dim=head_embed_dim,
        num_heads_per_lookup=len(head_vocab_sizes),
        num_engram_layers=1,
        quant_bits=quant_bits,
        lookup_rate_per_step=lookup_rate,
        bytes_per_step=bytes_per_step,
    )
    total_utf8_kb = (batch_size * seq_len * bytes_per_step) / 1024.0

    return TableEfficiencyStats(
        name=name,
        granularity=granularity,
        routing_mode=routing_mode,
        table_ram_gb=analytical["table_ram_gb"],
        effective_bits=float(quant_bits),
        lookup_rate_per_step=lookup_rate,
        kb_per_step=analytical["kb_per_step"],
        kb_per_utf8_byte=analytical["kb_per_utf8_byte"],
        realized_step_ms=elapsed_sec * 1000.0,
        throughput_utf8_kb_per_sec=total_utf8_kb / max(elapsed_sec, 1e-9),
    )


def run_default_sweep(device: str, batch_size: int = 8) -> list[dict]:
    """
    Compare byte-matched token-level vs byte-level baseline and H-Net-gated configurations.
    """
    token_len = 256
    byte_len = 1170
    hidden_size = 1024
    full_heads = [131071, 131101, 131111, 131113]
    compact_heads = [65537, 65539, 65543, 65551]

    specs = [
        ("token_engram_all_bf16", "token", "all", full_heads, 32, 1, 16, token_len),
        ("token_engram_fixed_stride_int4", "token", "fixed_stride", compact_heads, 16, 4, 4, token_len),
        ("token_hnet_gated_int4", "token", "hnet_boundary", compact_heads, 16, 4, 4, token_len),
        ("byte_all_bf16", "byte", "all", full_heads, 32, 1, 16, byte_len),
        ("byte_spacebyte_int4", "byte", "spacebyte", compact_heads, 16, 4, 4, byte_len),
        ("byte_hnet_gated_int4", "byte", "hnet_boundary", compact_heads, 16, 4, 4, byte_len),
    ]

    return [
        asdict(
            benchmark_bridge_variant(
                name=name,
                granularity=gran,
                routing_mode=mode,
                head_vocab_sizes=heads,
                head_embed_dim=dim,
                hidden_size=hidden_size,
                compress_ratio=ratio,
                quant_bits=bits,
                batch_size=batch_size,
                seq_len=seq_len,
                device=device,
            )
        )
        for name, gran, mode, heads, dim, ratio, bits, seq_len in specs
    ]


def main() -> None:
    """
    Run the token-vs-byte efficiency sweep and save JSON results.
    """
    parser = argparse.ArgumentParser(description="Profile RAM and lookup bandwidth of upstream Engram + H-Net bridge.")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    results = run_default_sweep(device=args.device, batch_size=args.batch_size)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
