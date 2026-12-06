"""
Diagnostic plotting suite for layer-by-layer representation audits and RAM/bandwidth profiles.

Reads the JSON outputs produced by analyze_representations.py and profile_efficiency.py and
renders five clean, publication-ready diagnostic figures for human inspection in Colab or papers.

Usage:
    python -m evaluation.plot_diagnostics \
        --audit-json .cache/runs/repr_audit/representation_audit.json \
        --efficiency-json .cache/runs/efficiency_profile.json \
        --out-dir .cache/runs/figures
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


# Clean figure DPI for both Colab inline preview and manuscript inspection.
FIGURE_DPI = 150


def short_label(model_id: str) -> str:
    """
    Strip organization prefix from a HuggingFace model ID for readable plot legends.
    """
    return model_id.split("/")[-1]


def plot_depth_geometry(audit: dict, out_path: Path) -> None:
    """
    Plot TwoNN Intrinsic Dimension (real vs shuffled), Effective Rank, and Anisotropy over l/L.
    """
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.2))
    for model_id, data in audit["per_model"].items():
        rows = data["depth_geometry"]
        depth = [r["norm_depth"] for r in rows]
        label = short_label(model_id)

        line = axes[0].plot(depth, [r["twonn_id_real"] for r in rows], marker="o", ms=3, label=f"{label} (real)")[0]
        axes[0].plot(depth, [r["twonn_id_shuffled"] for r in rows], ls="--", color=line.get_color(), alpha=0.6, label=f"{label} (shuf)")
        axes[1].plot(depth, [r["effective_rank"] for r in rows], marker="o", ms=3, label=label)
        axes[2].plot(depth, [r["anisotropy"] for r in rows], marker="o", ms=3, label=label)

    axes[0].set_title("TwoNN Intrinsic Dimension (Real vs Shuffled)")
    axes[0].set_ylabel("Intrinsic Dimension")
    axes[1].set_title("Effective Rank (RankMe)")
    axes[1].set_ylabel("Effective Rank")
    axes[2].set_title("Global Anisotropy (Raw Cosine)")
    axes[2].set_ylabel("Mean Pairwise Cosine")
    for ax in axes:
        ax.set_xlabel("Normalized Depth (l / L)")
        ax.grid(alpha=0.3)
        ax.legend(fontsize=8)

    fig.tight_layout()
    fig.savefig(out_path, dpi=FIGURE_DPI)
    plt.close(fig)


def plot_semantic_probing(audit: dict, out_path: Path) -> None:
    """
    Plot layer-by-layer PAWS and WiC probe accuracy and V-information gain over Layer 0.
    """
    fig, axes = plt.subplots(2, 2, figsize=(12, 7.5))
    benchmarks = [("paws_probe", "PAWS (Word-Order Trap)"), ("wic_probe", "WiC (Polysemy)")]

    for col_idx, (key, title) in enumerate(benchmarks):
        for model_id, data in audit["per_model"].items():
            rows = data[key]
            depth = [r["norm_depth"] for r in rows]
            label = short_label(model_id)
            axes[0, col_idx].plot(depth, [r["layer_acc"] for r in rows], marker="o", ms=3, label=label)
            axes[1, col_idx].plot(depth, [r["v_info_gain_bits"] for r in rows], marker="o", ms=3, label=label)

        axes[0, col_idx].set_title(f"{title} — Linear Probe Accuracy")
        axes[0, col_idx].set_ylabel("5-Fold Accuracy")
        axes[1, col_idx].set_title(f"{title} — V-Info Gain Over Layer 0")
        axes[1, col_idx].set_ylabel("Conditional V-Info Gain (bits)")
        axes[1, col_idx].axhline(0.0, color="black", lw=0.8, ls=":")

    for ax in axes.flat:
        ax.set_xlabel("Normalized Depth (l / L)")
        ax.grid(alpha=0.3)
        ax.legend(fontsize=8)

    fig.tight_layout()
    fig.savefig(out_path, dpi=FIGURE_DPI)
    plt.close(fig)


def plot_perturbation_invariance(audit: dict, out_path: Path) -> None:
    """
    Plot clean-vs-noisy representation cosine stability across depth for Noisy HellaSwag.
    """
    models = list(audit["per_model"].keys())
    fig, axes = plt.subplots(1, len(models) + 1, figsize=(5 * (len(models) + 1), 4.2), squeeze=False)
    axes = axes[0]

    for model_id, data in audit["per_model"].items():
        rows = data["perturbation_invariance"]
        axes[0].plot([r["norm_depth"] for r in rows], [r["cos_mean"] for r in rows], marker="o", ms=3, label=short_label(model_id))
    axes[0].set_title("Mean Clean-vs-Noisy Stability (5 Corruptions)")
    axes[0].set_ylabel("Mean-Centered Cosine Similarity")
    axes[0].set_xlabel("Normalized Depth (l / L)")
    axes[0].grid(alpha=0.3)
    axes[0].legend(fontsize=8)

    modes = ("antspeak", "drop", "randomcase", "repeat", "uppercase")
    for idx, model_id in enumerate(models, start=1):
        rows = audit["per_model"][model_id]["perturbation_invariance"]
        depth = [r["norm_depth"] for r in rows]
        for mode in modes:
            axes[idx].plot(depth, [r[f"cos_{mode}"] for r in rows], marker="o", ms=2.5, label=mode)
        axes[idx].set_title(f"{short_label(model_id)} — Per-Corruption Breakdown")
        axes[idx].set_xlabel("Normalized Depth (l / L)")
        axes[idx].grid(alpha=0.3)
        axes[idx].legend(fontsize=8)

    fig.tight_layout()
    fig.savefig(out_path, dpi=FIGURE_DPI)
    plt.close(fig)


def plot_global_vs_local_alignment(audit: dict, out_path: Path) -> None:
    """
    Plot side-by-side Linear CKA, Orthogonal Procrustes, and Local Mutual-kNN heatmaps.
    """
    cross = audit.get("cross_alignment", {})
    if not cross:
        return

    fig, axes = plt.subplots(1, 3, figsize=(15, 4.3))
    specs = [("cka", "Linear CKA (Global)"), ("procrustes", "Orthogonal Procrustes"), ("mutual_knn", "Local Mutual k-NN (k=10)")]
    label_a = short_label(cross["model_a"])
    label_b = short_label(cross["model_b"])

    for ax, (key, title) in zip(axes, specs):
        mat = np.array(cross[key])
        im = ax.imshow(mat, origin="lower", aspect="auto", vmin=0.0, vmax=1.0, cmap="viridis")
        ax.set_title(title)
        ax.set_xlabel(f"{label_b} Layer")
        ax.set_ylabel(f"{label_a} Layer")
        fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

    fig.tight_layout()
    fig.savefig(out_path, dpi=FIGURE_DPI)
    plt.close(fig)


def plot_ram_bandwidth_pareto(eff_rows: list[dict], out_path: Path) -> None:
    """
    Plot Table RAM (GB) vs Lookup Bandwidth (KB / UTF-8 byte) across token and byte variants.
    """
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.5))
    colors = {"token": "#1f77b4", "byte": "#d62728"}

    label_offsets = [(-110, 6), (6, 6), (6, -12), (-95, -14), (6, 4), (6, 6)]
    for idx, row in enumerate(eff_rows):
        gran = row["granularity"]
        axes[0].scatter(row["table_ram_gb"], row["kb_per_utf8_byte"], s=90, color=colors[gran], alpha=0.85)
        dx, dy = label_offsets[idx % len(label_offsets)]
        axes[0].annotate(row["name"], (row["table_ram_gb"], row["kb_per_utf8_byte"]), fontsize=7.5, xytext=(dx, dy), textcoords="offset points")

    axes[0].set_xscale("log")
    axes[0].set_yscale("log")
    axes[0].margins(x=0.28, y=0.22)
    axes[0].set_title("RAM vs. Lookup Bandwidth Pareto (Log-Log)")
    axes[0].set_xlabel("Table RAM Footprint (GB, log)")
    axes[0].set_ylabel("Lookup I/O (KB / UTF-8 byte, log)")
    axes[0].grid(True, which="both", alpha=0.25)

    names = [r["name"] for r in eff_rows]
    bw = [r["kb_per_utf8_byte"] for r in eff_rows]
    bar_colors = [colors[r["granularity"]] for r in eff_rows]
    axes[1].barh(names, bw, color=bar_colors, alpha=0.85)
    axes[1].set_title("Lookup Bandwidth per UTF-8 Byte (Lower Is Better)")
    axes[1].set_xlabel("KB Fetched / UTF-8 Byte")
    axes[1].grid(axis="x", alpha=0.3)

    fig.tight_layout()
    fig.savefig(out_path, dpi=FIGURE_DPI)
    plt.close(fig)


def main() -> None:
    """
    Generate all diagnostic plots from saved representation-audit and efficiency JSON outputs.
    """
    parser = argparse.ArgumentParser(description="Render representation and efficiency diagnostic plots.")
    parser.add_argument("--audit-json", type=Path, required=False)
    parser.add_argument("--efficiency-json", type=Path, required=False)
    parser.add_argument("--out-dir", type=Path, required=True)
    args = parser.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    if args.audit_json and args.audit_json.is_file():
        audit = json.loads(args.audit_json.read_text(encoding="utf-8"))
        plot_depth_geometry(audit, args.out_dir / "plot_depth_geometry.png")
        plot_semantic_probing(audit, args.out_dir / "plot_semantic_probing.png")
        plot_perturbation_invariance(audit, args.out_dir / "plot_perturbation_invariance.png")
        plot_global_vs_local_alignment(audit, args.out_dir / "plot_global_vs_local_alignment.png")
        print("Saved representation audit plots to", args.out_dir)

    if args.efficiency_json and args.efficiency_json.is_file():
        eff_rows = json.loads(args.efficiency_json.read_text(encoding="utf-8"))
        plot_ram_bandwidth_pareto(eff_rows, args.out_dir / "plot_ram_bandwidth_pareto.png")
        print("Saved RAM/bandwidth Pareto plot to", args.out_dir)


if __name__ == "__main__":
    main()
