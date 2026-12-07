"""
Diagnostic plotting suite for the official Qwen/Qwen4-35B-A3B-FP8 Layer-2 Engram audit.

Reads `qwen4_engram_audit.json` produced by `audit_qwen4_engram.py` and renders four
publication-ready figures:
1. `qwen4_engram_gate_anatomy.png`: Gate distribution, Qwen4 gate vs unsupervised H-Net
   cosine boundary score, PopQA rare-vs-popular entity gates, and Noisy HellaSwag gate shifts.
2. `qwen4_engram_depth_ablation.png`: All-40-layer TwoNN ID, Effective Rank, and Anisotropy
   under Engram ON vs OFF vs 25% sparse boundary gating and controls.
3. `qwen4_engram_causal_quality.png`: FineWeb-Edu delta-BPB, PopQA rare-vs-popular answer
   delta-BPB, and PAWS/WiC probe V-info curves across causal modes.
4. `qwen4_engram_perturbation_and_shift.png`: Layer-by-layer residual drift from Engram ON
   plus clean-vs-noisy stability across the 5 BLT/H-Net corruptions.

Usage:
    python -m evaluation.plot_qwen4_engram \
        --audit-json .cache/runs/qwen4_engram/qwen4_engram_audit.json \
        --out-dir .cache/runs/figures
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


# Standard DPI for crisp notebook and paper inspection.
FIGURE_DPI = 150

# Consistent color palette and labels for the causal Qwen4 Engram conditions.
MODE_STYLE = {
    "on": ("Engram ON (100%)", "#1f77b4", "-"),
    "gate_oracle_top25": ("Gate Oracle Top-25%", "#2ca02c", "--"),
    "hnet_top50": ("H-Net Boundary Top-50%", "#9467bd", "-."),
    "hnet_top25": ("H-Net Boundary Top-25%", "#ff7f0e", "-"),
    "fixed_stride_25": ("Fixed Stride 25%", "#8c564b", ":"),
    "circular_shift_25": ("Circular Shift 25%", "#7f7f7f", ":"),
    "off": ("Engram OFF (0%)", "#d62728", "-"),
}


def _plot_gate_hist(ax, gate: dict) -> None:
    """
    Draw the zoomed 0–0.12 Layer-2 Engram gate histogram annotated with the four HC stream means.
    """
    edges = np.array(gate["gate_hist_edges"])
    counts = np.array(gate["gate_hist_counts"])
    centers = 0.5 * (edges[:-1] + edges[1:])
    ax.bar(centers, counts / max(counts.sum(), 1), width=(edges[1] - edges[0]) * 0.9, color="#1f77b4", alpha=0.82)
    ax.axvline(gate["gate_mean"], color="#d62728", ls="--", lw=1.5, label=f"Mean = {gate['gate_mean']:.4f}")
    s_means = gate.get("stream_gate_means", [])
    if len(s_means) == 4:
        s_txt = "\n".join(f"HC stream {i}: {v:.4f}" for i, v in enumerate(s_means))
        ax.text(
            0.97,
            0.76,
            s_txt,
            transform=ax.transAxes,
            ha="right",
            va="top",
            fontsize=8,
            bbox={"boxstyle": "round,pad=0.35", "facecolor": "white", "alpha": 0.88, "edgecolor": "#cccccc"},
        )
    ax.set_title("Qwen4-35B-A3B Layer-2 Engram Gate Distribution (0–0.12)")
    ax.set_xlabel("Mean 4-Stream Context Gate sigmoid(g)")
    ax.set_ylabel("Token Fraction")
    ax.legend(fontsize=8, loc="upper right")
    ax.grid(alpha=0.3)


def plot_gate_anatomy(audit: dict, out_path: Path) -> None:
    """
    Render Qwen4 Layer-2 Engram gate histogram, H-Net boundary correlation, PopQA rarity
    breakdown, and Noisy HellaSwag perturbation gate shift.
    """
    gate = audit["fineweb_gate_anatomy"]
    popqa_on = audit["popqa_by_mode"]["on"]
    pert = audit["perturbation_gate_shift"]

    fig, axes = plt.subplots(2, 2, figsize=(13, 8.2))
    _plot_gate_hist(axes[0, 0], gate)

    # Panel 2: Trained Qwen4 gate vs unsupervised H-Net cosine boundary deciles
    axes[0, 1].plot(gate["decile_hnet_p"], gate["decile_qwen4_gate"], marker="o", lw=2, color="#ff7f0e")
    axes[0, 1].set_title(
        f"Qwen4 Gate vs. Unsupervised H-Net Boundary Score\n"
        f"(Pearson r={gate['pearson_gate_vs_hnet']:.3f}, Spearman rho={gate['spearman_gate_vs_hnet']:.3f})"
    )
    axes[0, 1].set_xlabel("H-Net Cosine Dissimilarity Boundary Score p_t (Decile Mean)")
    axes[0, 1].set_ylabel("Trained Qwen4 Engram Gate Mean")
    axes[0, 1].grid(alpha=0.3)

    # Panel 3: PopQA Rare vs Popular entity gates
    labels = ["Rare Q", "Popular Q", "Rare Ans", "Popular Ans"]
    vals = [
        popqa_on.get("rare_question_gate", 0.0),
        popqa_on.get("popular_question_gate", 0.0),
        popqa_on.get("rare_answer_gate", 0.0),
        popqa_on.get("popular_answer_gate", 0.0),
    ]
    colors = ["#d62728", "#1f77b4", "#ff7f0e", "#2ca02c"]
    axes[1, 0].bar(labels, vals, color=colors, alpha=0.85)
    axes[1, 0].set_title(f"PopQA Engram Gate: Rare vs. Popular Entities (median s_pop={popqa_on['median_s_pop']:.0f})")
    axes[1, 0].set_ylabel("Mean Layer-2 Engram Gate")
    axes[1, 0].grid(axis="y", alpha=0.3)

    # Panel 4: Clean FineWeb vs 5 Noisy HellaSwag corruptions gate mean
    p_names = ["clean"] + list(pert.keys())
    p_vals = [gate["gate_mean"]] + [pert[k]["gate_mean"] for k in pert]
    p_cols = ["#1f77b4"] + ["#d62728"] * len(pert)
    axes[1, 1].barh(p_names, p_vals, color=p_cols, alpha=0.85)
    axes[1, 1].set_title("Layer-2 Engram Gate Activation Under Character Corruptions")
    axes[1, 1].set_xlabel("Mean Layer-2 Engram Gate")
    axes[1, 1].grid(axis="x", alpha=0.3)

    fig.tight_layout()
    fig.savefig(out_path, dpi=FIGURE_DPI)
    plt.close(fig)


def plot_depth_ablation(audit: dict, out_path: Path) -> None:
    """
    Plot all-40-layer TwoNN ID, Effective Rank, and Anisotropy comparing Engram ON, OFF,
    H-Net Top-25%, Fixed Stride 25%, and Circular Shift 25%.
    """
    geom = audit["depth_geometry_by_mode"]
    fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.4))

    for mode, rows in geom.items():
        label, color, ls = MODE_STYLE[mode]
        depth = [r["norm_depth"] for r in rows]
        axes[0].plot(depth, [r["twonn_id_real"] for r in rows], color=color, ls=ls, lw=1.7, label=label)
        if mode == "on" and "twonn_id_shuffled" in rows[0]:
            axes[0].plot(depth, [r["twonn_id_shuffled"] for r in rows], color=color, ls=":", alpha=0.6, label="Engram ON (shuffled)")
        axes[1].plot(depth, [r["effective_rank"] for r in rows], color=color, ls=ls, lw=1.7, label=label)
        axes[2].plot(depth, [r["anisotropy"] for r in rows], color=color, ls=ls, lw=1.7, label=label)

    # Mark Layer 2 Engram injection depth (index 2: embed=0, layer0=1, layer1/PLE=2)
    engram_x = 2.0 / max(len(next(iter(geom.values()))) - 1, 1)
    for ax in axes:
        ax.axvline(engram_x, color="black", ls=":", lw=1.0, alpha=0.6)
        ax.set_xlabel("Normalized Depth (l / 41)")
        ax.grid(alpha=0.3)
        ax.legend(fontsize=7.5)

    axes[0].set_title("TwoNN Intrinsic Dimension (BOS-Excluded)")
    axes[0].set_ylabel("Intrinsic Dimension")
    axes[1].set_title("Effective Rank (RankMe)")
    axes[1].set_ylabel("Effective Rank")
    axes[2].set_title("Global Anisotropy (Raw Cosine)")
    axes[2].set_ylabel("Mean Pairwise Cosine")

    fig.tight_layout()
    fig.savefig(out_path, dpi=FIGURE_DPI)
    plt.close(fig)


def plot_causal_quality(audit: dict, out_path: Path) -> None:
    """
    Plot FineWeb-Edu delta-BPB, PopQA rare-vs-popular answer delta-BPB, and PAWS/WiC probe
    V-info curves across causal Engram ablation & sparse gating modes.
    """
    fw = audit["fineweb_bpb_by_mode"]
    pop = audit["popqa_by_mode"]
    modes = [m for m in MODE_STYLE if m in fw]

    fig, axes = plt.subplots(2, 2, figsize=(13.5, 8.2))

    # Panel 1: FineWeb-Edu delta-BPB over Engram ON
    base_fw = fw["on"]["bpb"]
    fw_deltas = [fw[m]["bpb"] - base_fw for m in modes]
    labels = [MODE_STYLE[m][0] for m in modes]
    colors = [MODE_STYLE[m][1] for m in modes]
    axes[0, 0].barh(labels, fw_deltas, color=colors, alpha=0.85)
    axes[0, 0].axvline(0.0, color="black", lw=0.9)
    axes[0, 0].set_title(f"FineWeb-Edu LM Loss Penalty vs. Engram ON (base={base_fw:.4f} BPB)")
    axes[0, 0].set_xlabel("Delta Bits-Per-Byte (Lower = Better Retention)")
    axes[0, 0].grid(axis="x", alpha=0.3)

    # Panel 2: PopQA rare vs popular answer delta-BPB
    base_rare = pop["on"]["rare_answer_bpb"]
    base_pop = pop["on"]["popular_answer_bpb"]
    y = np.arange(len(modes))
    h = 0.36
    axes[0, 1].barh(y - h / 2, [pop[m]["rare_answer_bpb"] - base_rare for m in modes], height=h, color="#d62728", alpha=0.85, label="Rare (bottom 50% s_pop)")
    axes[0, 1].barh(y + h / 2, [pop[m]["popular_answer_bpb"] - base_pop for m in modes], height=h, color="#1f77b4", alpha=0.85, label="Popular (top 50% s_pop)")
    axes[0, 1].set_yticks(y)
    axes[0, 1].set_yticklabels(labels)
    axes[0, 1].axvline(0.0, color="black", lw=0.9)
    axes[0, 1].set_title("PopQA Answer Penalty: Rare Long-Tail vs. Popular Entities")
    axes[0, 1].set_xlabel("Delta Answer BPB vs. Engram ON (Lower = Better)")
    axes[0, 1].legend(fontsize=8)
    axes[0, 1].grid(axis="x", alpha=0.3)

    # Panel 3 & 4: PAWS and WiC V-info gain over Layer 0
    for ax, key, title in [
        (axes[1, 0], "paws_probes", "PAWS (Word-Order Trap) — V-Info Gain Over L0"),
        (axes[1, 1], "wic_probes", "WiC (Polysemy) — V-Info Gain Over L0"),
    ]:
        for mode, rows in audit[key].items():
            lbl, col, ls = MODE_STYLE[mode]
            ax.plot([r["norm_depth"] for r in rows], [r["v_info_gain_bits"] for r in rows], marker="o", ms=3, color=col, ls=ls, label=lbl)
        ax.axhline(0.0, color="black", ls=":", lw=0.8)
        ax.set_title(title)
        ax.set_xlabel("Normalized Depth (l / 41)")
        ax.set_ylabel("Conditional V-Info Gain (bits)")
        ax.grid(alpha=0.3)
        ax.legend(fontsize=8)

    fig.tight_layout()
    fig.savefig(out_path, dpi=FIGURE_DPI)
    plt.close(fig)


def plot_perturbation_and_shift(audit: dict, out_path: Path) -> None:
    """
    Plot layer-by-layer cosine drift from Engram ON and Noisy HellaSwag corruption stability.
    """
    drifts = audit["drift_by_mode"]
    pert = audit["perturbation_invariance"]

    fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.4))

    # Panel 1: Layer-by-layer residual drift from Engram ON
    for mode, vals in drifts.items():
        lbl, col, ls = MODE_STYLE[mode]
        depth = [i / max(len(vals) - 1, 1) for i in range(len(vals))]
        axes[0].plot(depth, vals, color=col, ls=ls, lw=1.8, label=lbl)
    axes[0].set_title("Residual Drift From Full Engram ON Across 40 Layers")
    axes[0].set_xlabel("Normalized Depth (l / 41)")
    axes[0].set_ylabel("1 - Mean-Centered Cosine(h_mode, h_on)")
    axes[0].grid(alpha=0.3)
    axes[0].legend(fontsize=8)

    # Panel 2: Mean Noisy HellaSwag stability across ON / OFF / H-Net Top-25%
    for mode, rows in pert.items():
        lbl, col, ls = MODE_STYLE[mode]
        axes[1].plot([r["norm_depth"] for r in rows], [r["cos_mean"] for r in rows], color=col, ls=ls, lw=1.8, label=lbl)
    axes[1].set_title("Mean Clean-vs-Noisy Stability (5 Corruptions)")
    axes[1].set_xlabel("Normalized Depth (l / 41)")
    axes[1].set_ylabel("Mean-Centered Cosine Similarity")
    axes[1].grid(alpha=0.3)
    axes[1].legend(fontsize=8)

    # Panel 3: Per-corruption breakdown on full Qwen4 Engram ON
    rows_on = pert["on"]
    depth = [r["norm_depth"] for r in rows_on]
    for pmode in ("antspeak", "drop", "randomcase", "repeat", "uppercase"):
        axes[2].plot(depth, [r[f"cos_{pmode}"] for r in rows_on], lw=1.6, label=pmode)
    axes[2].set_title("Qwen4-35B-A3B (Engram ON) — Per-Corruption Stability")
    axes[2].set_xlabel("Normalized Depth (l / 41)")
    axes[2].set_ylabel("Mean-Centered Cosine Similarity")
    axes[2].grid(alpha=0.3)
    axes[2].legend(fontsize=8)

    fig.tight_layout()
    fig.savefig(out_path, dpi=FIGURE_DPI)
    plt.close(fig)


def main() -> None:
    """
    Generate all four diagnostic PNG figures from a saved Qwen4 Engram audit JSON.
    """
    parser = argparse.ArgumentParser(description="Plot official Qwen4-35B-A3B-FP8 Engram diagnostics.")
    parser.add_argument("--audit-json", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    args = parser.parse_args()

    assert args.audit_json.is_file(), f"missing audit json: {args.audit_json}"
    audit = json.loads(args.audit_json.read_text(encoding="utf-8"))
    args.out_dir.mkdir(parents=True, exist_ok=True)

    plot_gate_anatomy(audit, args.out_dir / "qwen4_engram_gate_anatomy.png")
    plot_depth_ablation(audit, args.out_dir / "qwen4_engram_depth_ablation.png")
    plot_causal_quality(audit, args.out_dir / "qwen4_engram_causal_quality.png")
    plot_perturbation_and_shift(audit, args.out_dir / "qwen4_engram_perturbation_and_shift.png")
    print("Saved 4 Qwen4 Engram diagnostic figures to", args.out_dir)


if __name__ == "__main__":
    main()
