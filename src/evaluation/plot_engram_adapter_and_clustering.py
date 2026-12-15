"""
Render publication-grade plots for unsupervised official H-Net (BRM) concept clustering and
ablation recovery (`qwen4_rev_adapter_and_clustering.png`).

Reads `official_hnet_engram_training.json` produced by `evaluation.train_hnet_engram`
and compares within-chunk vs. across-chunk concept clustering, cross-domain BPB, and
40-layer Noisy HellaSwag stability across Pre-Gate, Post-Gate, Router-Only, EN-Only, and Stride controls.

Usage:
    python -m evaluation.plot_engram_adapter_and_clustering \
        --training-json .cache/runs/qwen4_hnet/official_hnet_engram_training.json \
        --out-dir .cache/runs/figures
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


# Standard crisp output resolution.
FIGURE_DPI = 160

# Ordered modes and display styling for BRM training and ablations.
VARIANT_LABELS = {
    "on": ("Engram ON (FP8 100%)", "#1f77b4"),
    "brm_n2_int4": ("BRM N=2 (Pre-Gate+PLE+INT4)", "#581c87"),
    "brm_n4_int4": ("BRM N=4 (Pre-Gate+PLE+INT4)", "#15803d"),
    "brm_n4_router_only_int4": ("BRM N=4 (Router Only+INT4)", "#22c55e"),
    "brm_n4_postgate_int4": ("BRM N=4 (Post-Gate+PLE+INT4)", "#f59e0b"),
    "brm_n4_en_only_int4": ("BRM N=4 (EN-Only+PLE+INT4)", "#ea580c"),
    "fixed_stride_n4_engram_int4": ("Stride N=4 (PLE Adapted+INT4)", "#64748b"),
    "off": ("Engram OFF (0%)", "#dc2626"),
}


def _plot_concept_clustering_panel(ax, results: dict) -> None:
    """
    Plot within-chunk minus across-chunk adjacent cosine for BRM N=4 vs. fixed stride.
    """
    d_keys = ["fineweb_en", "chinese_zh", "python_code", "math_gsm8k"]
    d_labels = ["FineWeb EN", "Chinese ZH", "Python Code", "GSM8K Math"]
    hnet_key = "brm_n4_int4" if "brm_n4_int4" in results else next(k for k in results if k.startswith("brm_"))
    stride_key = "fixed_stride_n4_engram_int4"
    hnet_cc = results[hnet_key]["concept_clustering"]
    stride_cc = results[stride_key]["concept_clustering"]
    h_gaps = [hnet_cc[k]["semantic_clustering_gap"] for k in d_keys]
    s_gaps = [stride_cc[k]["semantic_clustering_gap"] for k in d_keys]

    x = np.arange(len(d_keys))
    ax.bar(x - 0.18, h_gaps, width=0.34, color="#15803d", label="BRM N=4 Chunks")
    ax.bar(x + 0.18, s_gaps, width=0.34, color="#94a3b8", label="Fixed-Stride N=4 Control")
    ax.axhline(0.0, color="black", lw=0.8)
    ax.set_xticks(x)
    ax.set_xticklabels(d_labels, fontsize=9)
    ax.set_ylabel("Within-Chunk minus Across-Chunk Cosine")
    ax.set_title("Unsupervised BRM Concept Clustering Across 4 Domains")
    ax.legend(fontsize=8)
    ax.grid(axis="y", alpha=0.3)


def _plot_bpb_and_stability(ax_bpb, ax_stab, results: dict) -> None:
    """
    Plot cross-domain BPB and 40-layer Noisy HellaSwag stability for BRM ablations.
    """
    keys = [k for k in VARIANT_LABELS if k in results]
    y = np.arange(len(keys))
    labels = [VARIANT_LABELS[k][0] for k in keys]
    colors = [VARIANT_LABELS[k][1] for k in keys]

    en_vals = [results[k]["domain_bpb"]["fineweb_en"]["bpb"] for k in keys]
    zh_vals = [results[k]["domain_bpb"]["chinese_zh"]["bpb"] for k in keys]
    ax_bpb.barh(y - 0.18, en_vals, height=0.34, color=colors, alpha=0.92, label="FineWeb EN")
    ax_bpb.barh(y + 0.18, zh_vals, height=0.34, color=colors, alpha=0.45, hatch="//", edgecolor="black", lw=0.4, label="Chinese ZH")
    ax_bpb.set_yticks(y)
    ax_bpb.set_yticklabels(labels, fontsize=8.0)
    ax_bpb.set_xlabel("Bits-Per-Byte (Lower = Better)")
    ax_bpb.set_title("BRM Ablations (0 Backbone Weights Updated)")
    ax_bpb.legend(fontsize=8)
    ax_bpb.grid(axis="x", alpha=0.3)

    for key in keys:
        lbl, col = VARIANT_LABELS[key]
        curves = results[key]["noisy_stability"]
        if curves:
            ax_stab.plot([c["norm_depth"] for c in curves], [c["cos_mean"] for c in curves], color=col, lw=1.9, label=lbl)
    ax_stab.set_title("40-Layer Noisy HellaSwag Stability Recovery")
    ax_stab.set_xlabel("Normalized Depth (l / L)")
    ax_stab.set_ylabel("Mean Clean-vs-Noisy Cosine")
    ax_stab.legend(fontsize=7.4, loc="lower left")
    ax_stab.grid(alpha=0.3)


def main() -> None:
    """
    Render the combined BRM concept clustering and ablation recovery figure.
    """
    parser = argparse.ArgumentParser(description="Plot BRM concept clustering and ablation recovery.")
    parser.add_argument("--training-json", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    args = parser.parse_args()

    assert args.training_json.is_file(), f"missing BRM training json: {args.training_json}"
    payload = json.loads(args.training_json.read_text(encoding="utf-8"))
    results = payload["results"]
    args.out_dir.mkdir(parents=True, exist_ok=True)

    fig, axes = plt.subplots(1, 3, figsize=(16.5, 5.0))
    _plot_concept_clustering_panel(axes[0], results)
    _plot_bpb_and_stability(axes[1], axes[2], results)
    fig.tight_layout()
    out_path = args.out_dir / "qwen4_rev_adapter_and_clustering.png"
    fig.savefig(out_path, dpi=FIGURE_DPI)
    plt.close(fig)
    print("Saved", out_path)


if __name__ == "__main__":
    main()
