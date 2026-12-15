"""
Render publication-grade plots for end-to-end unsupervised official H-Net (BRM) training on Meta BLT-1B.

Reads `blt_official_hnet_training.json` and renders a 3-panel figure covering:
1. Rate-distortion Pareto frontier on FineWeb EN and Python Code (BRM vs. Fixed-Stride vs. Full ON).
2. Multilingual UTF-8 byte allocation rescue on Chinese ZH (Multilingual vs. EN-only BRM).
3. Six-task downstream accuracy (mean 6-task + ARC-Challenge) across all BRM & control points.

Usage:
    python -m evaluation.plot_blt_official_hnet \
        --training-json .cache/runs/blt_1b_hnet/blt_official_hnet_training.json \
        --out-dir .cache/runs/figures
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


# Standard crisp output resolution matching repository figures.
FIGURE_DPI = 160


def _plot_rate_distortion_panel(ax, res: dict) -> None:
    """
    Plot FineWeb EN and Python Code BPB vs. realized byte lookup rate for BRM vs. fixed stride.
    """
    brm_k = [k for k in ("brm_n4_multi_int4", "brm_n2_multi_int4") if k in res]
    stride_k = [k for k in ("fixed_stride_n4_ffill_int4", "fixed_stride_n2_ffill_int4") if k in res]

    for domain, ls, marker, label_sfx in (("fineweb_en", "-", "o", "EN"), ("python_code", "--", "s", "Code")):
        if brm_k:
            ax.plot(
                [res[k]["domain_bpb"][domain]["realized_lookup_rate"] for k in brm_k],
                [res[k]["domain_bpb"][domain]["bpb"] for k in brm_k],
                color="#16a34a",
                ls=ls,
                marker=marker,
                lw=2.1,
                label=f"BRM Multiling. + INT4 ({label_sfx})",
            )
        if "brm_n2_multi_n6_int4" in res:
            item = res["brm_n2_multi_n6_int4"]["domain_bpb"][domain]
            ax.scatter(
                [item["realized_lookup_rate"]],
                [item["bpb"]],
                color="#0284c7",
                marker="D",
                s=72,
                zorder=5,
                label=f"BRM N=2 + n<=6 + INT4 ({label_sfx})" if domain == "fineweb_en" else None,
            )
        if stride_k:
            ax.plot(
                [res[k]["domain_bpb"][domain]["realized_lookup_rate"] for k in stride_k],
                [res[k]["domain_bpb"][domain]["bpb"] for k in stride_k],
                color="#64748b",
                ls=ls,
                marker="^",
                lw=1.7,
                label=f"Fixed-Stride + INT4 ({label_sfx})",
            )
        if "on" in res:
            ax.scatter(
                [1.0],
                [res["on"]["domain_bpb"][domain]["bpb"]],
                color="#111827",
                marker="*",
                s=120,
                zorder=5,
                label=f"Full BF16 ON 6.14 GB ({label_sfx})" if domain == "fineweb_en" else None,
            )

    ax.set_xlabel("Realized Byte Hash Lookup Rate")
    ax.set_ylabel("UTF-8 Bits-Per-Byte (Lower = Better)")
    ax.set_title("A. BLT-1B Rate-Distortion (0 Backbone Weights Trained)")
    ax.set_xlim(0.18, 1.05)
    ax.grid(alpha=0.3)
    ax.legend(fontsize=7.3, loc="upper right")


def _plot_multilingual_zh_panel(ax, res: dict) -> None:
    """
    Compare Chinese ZH BPB and realized UTF-8 byte lookup rate across Multilingual vs. EN-only BRM.
    """
    candidates = [
        ("Full BF16\nON", "on", "#111827"),
        ("BRM N=2\nMulti+INT4", "brm_n2_multi_int4", "#16a34a"),
        ("BRM N=2\nn<=6+INT4", "brm_n2_multi_n6_int4", "#0284c7"),
        ("Stride N=2\nINT4", "fixed_stride_n2_ffill_int4", "#94a3b8"),
        ("BRM N=4\nMulti+INT4", "brm_n4_multi_int4", "#15803d"),
        ("Stride N=4\nINT4", "fixed_stride_n4_ffill_int4", "#64748b"),
        ("BRM N=4\nEN-only", "brm_n4_en_only_int4", "#dc2626"),
    ]
    items = [(lbl, res[k]["domain_bpb"]["chinese_zh"], col) for lbl, k, col in candidates if k in res]
    x = np.arange(len(items))
    bpbs = [it[1]["bpb"] for it in items]
    rates = [it[1]["realized_lookup_rate"] for it in items]
    bars = ax.bar(x, bpbs, width=0.62, color=[it[2] for it in items], alpha=0.9)
    for bar, rate in zip(bars, rates):
        ax.text(
            bar.get_x() + bar.get_width() / 2.0,
            bar.get_height() + 0.06,
            f"r={rate:.2f}",
            ha="center",
            va="bottom",
            fontsize=7.5,
            fontweight="bold",
        )

    ax.set_xticks(x)
    ax.set_xticklabels([it[0] for it in items], fontsize=7.6)
    ax.set_ylabel("Chinese FineWeb-2 BPB (Lower = Better)")
    ax.set_ylim(0.0, max(bpbs) * 1.18)
    ax.set_title("B. Byte-Level Multilingual Transfer (ZH BPB & Lookup Rate)")
    ax.grid(axis="y", alpha=0.3)


def _plot_downstream_panel(ax, res: dict) -> None:
    """
    Plot 6-task downstream accuracy and ARC-Challenge across BRM and control operating points.
    """
    candidates = [
        ("Full BF16 ON (6.14 GB)", "on", "#111827"),
        ("BRM N=2 Multi + INT4 (1.54 GB)", "brm_n2_multi_int4", "#16a34a"),
        ("BRM N=2 Multi + n<=6 + INT4 (1.02 GB)", "brm_n2_multi_n6_int4", "#0284c7"),
        ("Fixed-Stride N=2 + INT4", "fixed_stride_n2_ffill_int4", "#94a3b8"),
        ("BRM N=4 Multi + INT4 (1.54 GB)", "brm_n4_multi_int4", "#15803d"),
        ("BRM N=4 EN-only + INT4", "brm_n4_en_only_int4", "#dc2626"),
        ("Fixed-Stride N=4 + INT4", "fixed_stride_n4_ffill_int4", "#64748b"),
    ]
    rows = [(lbl, res[k]["downstream"], col) for lbl, k, col in candidates if k in res]
    y = np.arange(len(rows))
    means = [100.0 * r[1]["mean_6task_acc"] for r in rows]
    arcs = [100.0 * r[1]["arc_challenge"] for r in rows]
    ax.barh(y - 0.17, means, height=0.33, color=[r[2] for r in rows], alpha=0.92, label="6-Task Mean Acc (%)")
    ax.barh(y + 0.17, arcs, height=0.33, color=[r[2] for r in rows], alpha=0.45, hatch="//", edgecolor="black", lw=0.4, label="ARC-Challenge (%)")
    for idx, val in enumerate(means):
        ax.text(val + 0.6, idx - 0.17, f"{val:.1f}%", va="center", fontsize=7.6, fontweight="bold")

    ax.set_yticks(y)
    ax.set_yticklabels([r[0] for r in rows], fontsize=7.8)
    ax.invert_yaxis()
    ax.set_xlabel("Accuracy (%) — Higher = Better")
    ax.set_xlim(0.0, 68.0)
    ax.set_title("C. Downstream 6-Task & ARC-Challenge Accuracy")
    ax.legend(fontsize=7.6, loc="lower right", frameon=True, framealpha=0.92)
    ax.grid(axis="x", alpha=0.3)


def main() -> None:
    """
    Render the 3-panel Meta BLT-1B official H-Net (BRM) unsupervised training figure.
    """
    parser = argparse.ArgumentParser(description="Plot official H-Net (BRM) training results on Meta BLT-1B.")
    parser.add_argument("--training-json", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    args = parser.parse_args()

    assert args.training_json.is_file(), f"missing BLT BRM training JSON: {args.training_json}"
    res = json.loads(args.training_json.read_text(encoding="utf-8"))["results"]
    args.out_dir.mkdir(parents=True, exist_ok=True)

    fig, axes = plt.subplots(1, 3, figsize=(17.5, 5.1))
    _plot_rate_distortion_panel(axes[0], res)
    _plot_multilingual_zh_panel(axes[1], res)
    _plot_downstream_panel(axes[2], res)
    fig.suptitle(
        "Meta BLT-1B: Unsupervised Official goombalab/hnet BRM (2.1M Router Params, 4x–6x Memory Cut)",
        fontsize=11.2,
        fontweight="bold",
        y=0.99,
    )
    fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.94))
    out_path = args.out_dir / "blt_1b_official_hnet_training.png"
    fig.savefig(out_path, dpi=FIGURE_DPI)
    plt.close(fig)
    print("Saved", out_path)


if __name__ == "__main__":
    main()
