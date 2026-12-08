"""
Render publication-grade plots for end-to-end unsupervised official H-Net training on Meta BLT-1B.

Reads `blt_official_hnet_training.json` (English-only training + ON + Fixed-Stride controls) and
optional `blt_multilingual_hnet_training.json` (50% EN / 25% ZH / 25% Code control), rendering a
3-panel figure covering:
1. Rate-distortion Pareto frontier on FineWeb EN and Python Code (INT4 1.54 GB vs. BF16 6.14 GB).
2. Multilingual UTF-8 byte allocation rescue on Chinese ZH (English-only vs. multilingual H-Net).
3. Five-task off-the-shelf downstream accuracy across HellaSwag, Noisy Drop/Antspeak, ARC, XWinograd-zh.

Usage:
    python -m evaluation.plot_blt_official_hnet \
        --en-json .cache/runs/blt_1b_hnet/blt_official_hnet_training.json \
        --multi-json .cache/runs/blt_1b_hnet/blt_multilingual_hnet_training.json \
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


def _plot_rate_distortion_panel(ax, en_res: dict, multi_res: dict) -> None:
    """
    Plot FineWeb EN and Python Code BPB vs. realized byte lookup rate for H-Net vs. fixed stride.
    """
    hnet_en = ("hnet_n4_a20_int4", "hnet_n4_a05_int4", "hnet_n2_a05_int4")
    stride_k = ("fixed_stride_n4_int4", "fixed_stride_n2_int4")
    multi_k = ("hnet_multilingual_n4_a20_int4", "hnet_multilingual_n4_a05_int4")

    for domain, ls, marker, label_sfx in (("fineweb_en", "-", "o", "EN"), ("python_code", "--", "s", "Code")):
        ax.plot(
            [en_res[k]["domain_bpb"][domain]["realized_lookup_rate"] for k in hnet_en],
            [en_res[k]["domain_bpb"][domain]["bpb"] for k in hnet_en],
            color="#2563eb",
            ls=ls,
            marker=marker,
            lw=2.0,
            label=f"Official H-Net EN-only + INT4 ({label_sfx})",
        )
        if multi_res:
            ax.plot(
                [multi_res[k]["domain_bpb"][domain]["realized_lookup_rate"] for k in multi_k],
                [multi_res[k]["domain_bpb"][domain]["bpb"] for k in multi_k],
                color="#16a34a",
                ls=ls,
                marker="D",
                lw=2.0,
                label=f"Official H-Net Multiling. + INT4 ({label_sfx})",
            )
        ax.plot(
            [en_res[k]["domain_bpb"][domain]["realized_lookup_rate"] for k in stride_k],
            [en_res[k]["domain_bpb"][domain]["bpb"] for k in stride_k],
            color="#64748b",
            ls=ls,
            marker="^",
            lw=1.7,
            label=f"Fixed-Stride + INT4 ({label_sfx})",
        )
        ax.scatter(
            [1.0],
            [en_res["on"]["domain_bpb"][domain]["bpb"]],
            color="#111827",
            marker="*",
            s=120,
            zorder=5,
            label=f"Full BF16 ON 6.14 GB ({label_sfx})" if domain == "fineweb_en" else None,
        )

    ax.set_xlabel("Realized Byte Hash Lookup Rate")
    ax.set_ylabel("UTF-8 Bits-Per-Byte (Lower = Better)")
    ax.set_title("A. BLT-1B Rate-Distortion (0 Backbone Weights Trained)")
    ax.set_xlim(0.20, 1.05)
    ax.grid(alpha=0.3)
    ax.legend(fontsize=7.2, loc="upper right")


def _plot_multilingual_zh_panel(ax, en_res: dict, multi_res: dict) -> None:
    """
    Compare Chinese ZH BPB and realized UTF-8 byte lookup rate across EN-only vs. multilingual H-Net.
    """
    items = [
        ("Full BF16\nON\n(1.00)", en_res["on"]["domain_bpb"]["chinese_zh"], "#111827"),
        ("H-Net\nN=2\nEN-only", en_res["hnet_n2_a05_int4"]["domain_bpb"]["chinese_zh"], "#3b82f6"),
        ("Stride\nN=2\n(0.50)", en_res["fixed_stride_n2_int4"]["domain_bpb"]["chinese_zh"], "#94a3b8"),
    ]
    if multi_res:
        items.append(("H-Net N=4\nMultiling\na=0.5", multi_res["hnet_multilingual_n4_a05_int4"]["domain_bpb"]["chinese_zh"], "#16a34a"))
        items.append(("H-Net N=4\nMultiling\na=2.0", multi_res["hnet_multilingual_n4_a20_int4"]["domain_bpb"]["chinese_zh"], "#15803d"))
    items.extend([
        ("Stride\nN=4\n(0.25)", en_res["fixed_stride_n4_int4"]["domain_bpb"]["chinese_zh"], "#64748b"),
        ("H-Net N=4\nEN-only\na=2.0", en_res["hnet_n4_a20_int4"]["domain_bpb"]["chinese_zh"], "#dc2626"),
    ])

    x = np.arange(len(items))
    bpbs = [it[1]["bpb"] for it in items]
    rates = [it[1]["realized_lookup_rate"] for it in items]
    bars = ax.bar(x, bpbs, width=0.62, color=[it[2] for it in items], alpha=0.9)
    for bar, rate in zip(bars, rates):
        ax.text(
            bar.get_x() + bar.get_width() / 2.0,
            bar.get_height() + 0.08,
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


def _plot_downstream_panel(ax, en_res: dict, multi_res: dict) -> None:
    """
    Plot 5-task downstream accuracy for Full ON vs. official H-Net INT4 vs. Fixed-Stride INT4.
    """
    rows = [
        ("Full BF16 ON (6.14 GB)", en_res["on"]["downstream"], "#111827"),
        ("H-Net N=2 EN + INT4 (1.54 GB)", en_res["hnet_n2_a05_int4"]["downstream"], "#2563eb"),
    ]
    if multi_res:
        rows.append(("H-Net N=4 Multiling a=0.5 + INT4", multi_res["hnet_multilingual_n4_a05_int4"]["downstream"], "#16a34a"))
    rows.extend([
        ("Fixed-Stride N=2 + INT4", en_res["fixed_stride_n2_int4"]["downstream"], "#94a3b8"),
        ("H-Net N=4 EN a=0.5 + INT4", en_res["hnet_n4_a05_int4"]["downstream"], "#60a5fa"),
        ("H-Net N=4 EN a=2.0 + INT4", en_res["hnet_n4_a20_int4"]["downstream"], "#f59e0b"),
        ("Fixed-Stride N=4 + INT4", en_res["fixed_stride_n4_int4"]["downstream"], "#64748b"),
    ])

    y = np.arange(len(rows))
    means = [100.0 * r[1]["mean_5task_acc"] for r in rows]
    arcs = [100.0 * r[1]["arc_challenge"] for r in rows]
    ax.barh(y - 0.17, means, height=0.33, color=[r[2] for r in rows], alpha=0.92, label="5-Task Mean Acc (%)")
    ax.barh(y + 0.17, arcs, height=0.33, color=[r[2] for r in rows], alpha=0.45, hatch="//", edgecolor="black", lw=0.4, label="ARC-Challenge (%)")
    for idx, val in enumerate(means):
        ax.text(val + 0.6, idx - 0.17, f"{val:.1f}%", va="center", fontsize=7.6, fontweight="bold")

    ax.set_yticks(y)
    ax.set_yticklabels([r[0] for r in rows], fontsize=7.8)
    ax.invert_yaxis()
    ax.set_xlabel("Accuracy (%) — Higher = Better")
    ax.set_xlim(0.0, 68.0)
    ax.set_title("C. Downstream 5-Task & ARC-Challenge Accuracy")
    ax.legend(fontsize=7.6, loc="lower right", frameon=True, framealpha=0.92)
    ax.grid(axis="x", alpha=0.3)


def main() -> None:
    """
    Render the 3-panel Meta BLT-1B official H-Net unsupervised training figure.
    """
    parser = argparse.ArgumentParser(description="Plot official H-Net end-to-end training results on Meta BLT-1B.")
    parser.add_argument("--en-json", type=Path, required=True)
    parser.add_argument("--multi-json", type=Path, default=None)
    parser.add_argument("--out-dir", type=Path, required=True)
    args = parser.parse_args()

    assert args.en_json.is_file(), f"missing BLT English H-Net JSON: {args.en_json}"
    en_res = json.loads(args.en_json.read_text(encoding="utf-8"))["results"]
    multi_res = (
        json.loads(args.multi_json.read_text(encoding="utf-8"))["results"]
        if args.multi_json and args.multi_json.is_file()
        else {k: v for k, v in en_res.items() if k.startswith("hnet_multilingual_")}
    )
    args.out_dir.mkdir(parents=True, exist_ok=True)

    fig, axes = plt.subplots(1, 3, figsize=(17.5, 5.1))
    _plot_rate_distortion_panel(axes[0], en_res, multi_res)
    _plot_multilingual_zh_panel(axes[1], en_res, multi_res)
    _plot_downstream_panel(axes[2], en_res, multi_res)
    fig.suptitle(
        "Meta BLT-1B: End-to-End Unsupervised Official goombalab/hnet (L_LM + alpha * L_ratio, 2.1M Router Params, 4x INT4 RAM Cut)",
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
