"""
Render publication-grade plots for H-Net concept clustering and frozen-backbone Engram+H-Net
adapter distillation (`qwen4_rev_adapter_and_clustering.png`).

Reads `qwen4_reviewer_suite.json` (concept clustering across 4 domains) and
`engram_hnet_adaptation.json` (on, unadapted EMA+INT4 25%, adapted EMA+INT4 25%,
adapted EMA+INT4 50%, parameter-matched 0%-lookup control, off).

Usage:
    python -m evaluation.plot_engram_adapter_and_clustering \
        --reviewer-json .cache/runs/qwen4_reviewer/qwen4_reviewer_suite.json \
        --adapter-json .cache/runs/qwen4_adapter/engram_hnet_adaptation.json \
        --out-dir .cache/runs/figures
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


FIGURE_DPI = 160

ADAPTER_LABELS = {
    "on": ("Engram ON (FP8 100%)", "#1f77b4"),
    "adapted_ema_50_int4": ("Adapted H-Net 50% EMA+INT4", "#581c87"),
    "adapted_ema_25_int4": ("Adapted H-Net 25% EMA+INT4", "#16a34a"),
    "unadapted_ema_25_int4": ("Unadapted H-Net 25% EMA+INT4", "#ea580c"),
    "adapted_off_control": ("0%-Lookup 2.2M Adapter Ctrl", "#64748b"),
    "off": ("Engram OFF (0%)", "#dc2626"),
}


def _plot_concept_clustering_panel(ax, rev: dict) -> None:
    """
    Plot within-chunk vs. across-chunk adjacent cosine gap for H-Net 25% vs. fixed-stride 25%.
    """
    d_keys = ["fineweb_en", "chinese_zh", "python_code", "math_gsm8k"]
    d_labels = ["FineWeb EN", "Chinese ZH", "Python Code", "GSM8K Math"]
    dom = rev["domain_anatomy"]
    h_gaps = [dom[k]["concept_clustering"]["hnet_learned_25"]["semantic_clustering_gap"] for k in d_keys]
    s_gaps = [dom[k]["concept_clustering"]["fixed_stride_25"]["semantic_clustering_gap"] for k in d_keys]

    x = np.arange(len(d_keys))
    ax.bar(x - 0.18, h_gaps, width=0.34, color="#2563eb", label="Trained H-Net 25% Chunks")
    ax.bar(x + 0.18, s_gaps, width=0.34, color="#94a3b8", label="Fixed-Stride 25% Control")
    ax.axhline(0.0, color="black", lw=0.8)
    ax.set_xticks(x)
    ax.set_xticklabels(d_labels, fontsize=9)
    ax.set_ylabel("Within-Chunk minus Across-Chunk Cosine")
    ax.set_title("H-Net Concept Clustering Coherence Across 4 Domains")
    ax.legend(fontsize=8)
    ax.grid(axis="y", alpha=0.3)


def _plot_adapter_bpb_and_stability(ax_bpb, ax_stab, adapt: dict) -> None:
    """
    Plot cross-domain BPB recovery and 40-layer Noisy HellaSwag stability for frozen-backbone adaptation.
    """
    res = adapt["results"]
    keys = [k for k in ADAPTER_LABELS if k in res]
    y = np.arange(len(keys))
    labels = [ADAPTER_LABELS[k][0] for k in keys]
    colors = [ADAPTER_LABELS[k][1] for k in keys]

    en_vals = [res[k]["domain_bpb"]["fineweb_en"]["bpb"] for k in keys]
    zh_vals = [res[k]["domain_bpb"]["chinese_zh"]["bpb"] for k in keys]
    ax_bpb.barh(y - 0.18, en_vals, height=0.34, color=colors, alpha=0.92, label="FineWeb EN")
    ax_bpb.barh(y + 0.18, zh_vals, height=0.34, color=colors, alpha=0.45, hatch="//", edgecolor="black", lw=0.4, label="Chinese ZH")
    ax_bpb.set_yticks(y)
    ax_bpb.set_yticklabels(labels, fontsize=8.2)
    ax_bpb.set_xlabel("Bits-Per-Byte (Lower = Better)")
    ax_bpb.set_title("Frozen-Backbone Adaptation (0 Backbone Weights Updated)")
    ax_bpb.legend(fontsize=8)
    ax_bpb.grid(axis="x", alpha=0.3)

    for k in keys:
        lbl, col = ADAPTER_LABELS[k]
        curves = res[k]["noisy_stability"]
        ax_stab.plot([c["norm_depth"] for c in curves], [c["cos_mean"] for c in curves], color=col, lw=1.9, label=lbl)
    ax_stab.set_title("40-Layer Noisy HellaSwag Stability Recovery")
    ax_stab.set_xlabel("Normalized Depth (l / L)")
    ax_stab.set_ylabel("Mean Clean-vs-Noisy Cosine")
    ax_stab.legend(fontsize=7.6, loc="lower left")
    ax_stab.grid(alpha=0.3)


def main() -> None:
    """
    Render the combined H-Net concept clustering and frozen-backbone adapter recovery figure.
    """
    parser = argparse.ArgumentParser(description="Plot H-Net concept clustering and frozen-backbone adapter recovery.")
    parser.add_argument("--reviewer-json", type=Path, required=True)
    parser.add_argument("--adapter-json", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    args = parser.parse_args()

    rev = json.loads(args.reviewer_json.read_text(encoding="utf-8"))
    adapt = json.loads(args.adapter_json.read_text(encoding="utf-8"))
    args.out_dir.mkdir(parents=True, exist_ok=True)

    fig, axes = plt.subplots(1, 3, figsize=(16.5, 4.9))
    _plot_concept_clustering_panel(axes[0], rev)
    _plot_adapter_bpb_and_stability(axes[1], axes[2], adapt)
    fig.tight_layout()
    out_path = args.out_dir / "qwen4_rev_adapter_and_clustering.png"
    fig.savefig(out_path, dpi=FIGURE_DPI)
    plt.close(fig)
    print("Saved", out_path)


if __name__ == "__main__":
    main()
