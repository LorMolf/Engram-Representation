"""
Generate publication-quality mechanistic H-Net routing and Storage-x-Bandwidth Pareto figures.

Usage:
    python -m evaluation.plot_hnet_mechanistic \
        --qwen4-mech results/qwen4_hnet_mechanistic.json \
        --blt-mech results/blt_1b_hnet_mechanistic.json \
        --out-dir results/figures
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


def _plot_qwen4_enrichment_panel(ax, variants: dict, brm_key: str) -> None:
    """
    Plot Panel C of Qwen4 mechanistic figure: PopQA entity vs. subword firing enrichment.
    """
    enr_en = variants[brm_key]["fineweb_en"]["token_enrichment"]
    enr_pq = variants[brm_key]["popqa"]["token_enrichment"]
    cats = [
        ("PopQA\nEntity", enr_pq.get("popqa_entity", {}).get("enrichment", 1.0), "#164E63"),
        ("Word-Init\nContent", enr_en.get("word_initial_content", {}).get("enrichment", 1.0), "#2B7A9B"),
        ("Subword\nCont.", enr_en.get("subword_continuation", {}).get("enrichment", 1.0), "#D97706"),
        ("Stopword", enr_en.get("stopword", {}).get("enrichment", 1.0), "#9CA3AF"),
        ("PopQA\nBoiler.", enr_pq.get("popqa_boilerplate", {}).get("enrichment", 1.0), "#B91C1C"),
    ]
    cx = np.arange(len(cats))
    ax.bar(cx, [c[1] for c in cats], color=[c[2] for c in cats], width=0.62)
    ax.axhline(1.0, color="#1F2937", linestyle="--", linewidth=0.9)
    ax.set_xticks(cx, [c[0] for c in cats], fontsize=8)
    ax.set_ylabel("Firing Enrichment ($P(b_t=1|c) / \\bar{r}$)")
    ax.set_title("C. Linguistic & Entity Enrichment")
    ax.grid(axis="y", alpha=0.25)


def _plot_qwen4_mechanistic(qdata: dict, out_path: Path) -> None:
    """
    Plot 3-panel Qwen4 mechanistic H-Net proof: (A) Pre-Gate boundary vs. carried alpha suppression,
    (B) Unsupervised router->gate alignment (Zero-Shot vs. BRM), (C) PopQA/Domain enrichment.
    """
    fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.6), dpi=220)
    variants = qdata.get("variants", {})
    doms = ["fineweb_en", "chinese_zh", "python_code", "popqa"]
    dlabels = ["EN", "ZH", "Code", "PopQA"]
    xs = np.arange(len(doms))

    brm_key = "brm_n4_int4" if "brm_n4_int4" in variants else next(iter(variants))
    b_means = [variants[brm_key][d]["pregate_suppression"]["boundary_alpha_mean"] for d in doms]
    c_means = [variants[brm_key][d]["pregate_suppression"]["carried_alpha_mean"] for d in doms]
    axes[0].bar(xs - 0.18, b_means, width=0.35, color="#164E63", label="Fresh Boundary ($b_t=1$)")
    axes[0].bar(xs + 0.18, c_means, width=0.35, color="#D97706", label="Pre-Gate EMA Carried ($b_t=0$)")
    axes[0].set_xticks(xs, dlabels)
    axes[0].set_ylabel("Mean Native Context Gate $\\bar{\\alpha}_t$")
    axes[0].set_title("A. Pre-Gate EMA Gate Suppression")
    axes[0].legend(fontsize=8)
    axes[0].grid(axis="y", alpha=0.25)

    show_vars = [k for k in ("zero_shot_hnet", "brm_n2_int4", "brm_n4_int4") if k in variants]
    colors = {"zero_shot_hnet": "#6B7280", "brm_n2_int4": "#2B7A9B", "brm_n4_int4": "#164E63"}
    w = 0.25
    for idx, vkey in enumerate(show_vars):
        aurocs = [variants[vkey][d]["gate_alignment"]["auroc_top25_gate"] for d in doms]
        axes[1].bar(xs + (idx - 0.5 * (len(show_vars) - 1)) * w, aurocs, width=w, color=colors[vkey], label=vkey)
    axes[1].axhline(0.5, color="#B91C1C", linestyle="--", linewidth=0.9, label="Chance")
    axes[1].set_xticks(xs, dlabels)
    axes[1].set_ylabel("AUROC (Predicting Top-25% Native Gate)")
    axes[1].set_title("B. Unsupervised Router $\\to$ Gate Alignment")
    axes[1].set_ylim(0.45, 1.0)
    axes[1].legend(fontsize=7.5)
    axes[1].grid(axis="y", alpha=0.25)

    _plot_qwen4_enrichment_panel(axes[2], variants, brm_key)
    fig.suptitle("Qwen4-35B-A3B: Mechanistic H-Net Dynamic Routing Grounding", fontweight="bold")
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def _plot_blt_mechanistic(bdata: dict, out_path: Path) -> None:
    """
    Plot 2-panel BLT-1B byte-level H-Net grounding: UTF-8 script enrichment & cross-domain chunk lengths.
    """
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.4), dpi=220)
    variants = bdata.get("variants", {})
    show_vars = [k for k in ("brm_n2_multi_int4", "brm_n4_multi_int4", "brm_n4_en_only_int4") if k in variants]
    colors = {"brm_n2_multi_int4": "#2B7A9B", "brm_n4_multi_int4": "#164E63", "brm_n4_en_only_int4": "#B91C1C"}

    ax = axes[0]
    classes = ["utf8_lead", "utf8_continuation", "ascii_word_start", "ascii_word_mid", "ascii_space_punct"]
    clabels = ["UTF-8\nLead", "UTF-8\nCont.", "ASCII\nStart", "ASCII\nMid", "Space/\nPunct"]
    xs = np.arange(len(classes))
    w = 0.25
    for idx, vkey in enumerate(show_vars):
        vals = []
        for cls in classes:
            src = "chinese_zh" if cls.startswith("utf8_") else "fineweb_en"
            vals.append(variants[vkey][src]["utf8_enrichment"].get(cls, {}).get("enrichment", 0.0))
        ax.bar(xs + (idx - 0.5 * (len(show_vars) - 1)) * w, vals, width=w, color=colors[vkey], label=vkey)
    ax.axhline(1.0, color="#1F2937", linestyle="--", linewidth=0.9)
    ax.set_xticks(xs, clabels, fontsize=8)
    ax.set_ylabel("Firing Enrichment ($P(b_t=1|c) / \\bar{r}$)")
    ax.set_title("A. Byte-Level UTF-8 & Word-Start Enrichment")
    ax.legend(fontsize=7.5)
    ax.grid(axis="y", alpha=0.25)

    ax = axes[1]
    skeys = [k for k in ("fineweb_en", "chinese_zh", "python_code", "popqa", "hs_clean", "hs_antspeak") if k in variants[show_vars[0]]]
    slabels = ["EN", "ZH", "Code", "PopQA", "HS Clean", "AntSpeak"][: len(skeys)]
    sx = np.arange(len(skeys))
    for idx, vkey in enumerate(show_vars):
        means = [variants[vkey][s]["chunk_lengths"]["mean_len"] for s in skeys]
        ax.bar(sx + (idx - 0.5 * (len(show_vars) - 1)) * w, means, width=w, color=colors[vkey], label=vkey)
    ax.set_xticks(sx, slabels, fontsize=8)
    ax.set_ylabel("Mean Learned Chunk Length (Bytes)")
    ax.set_title("B. Adaptive Chunk Allocation Across Domains & Noise")
    ax.legend(fontsize=7.5)
    ax.grid(axis="y", alpha=0.25)

    fig.suptitle("Meta BLT-1B: Byte-Level H-Net Mechanistic Analysis (Multilingual vs. EN-Only)", fontweight="bold")
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    """
    Render Qwen4 and/or BLT-1B mechanistic H-Net routing figures from saved JSON analyses.
    """
    parser = argparse.ArgumentParser(description="Plot mechanistic H-Net routing analyses.")
    parser.add_argument("--qwen4-mech", type=Path, default=None)
    parser.add_argument("--blt-mech", type=Path, default=None)
    parser.add_argument("--out-dir", type=Path, required=True)
    args = parser.parse_args()

    if args.qwen4_mech is not None and args.qwen4_mech.is_file():
        out = args.out_dir / "qwen4_hnet_mechanistic.png"
        _plot_qwen4_mechanistic(json.loads(args.qwen4_mech.read_text(encoding="utf-8")), out)
        print(f"Saved {out}")
    if args.blt_mech is not None and args.blt_mech.is_file():
        out = args.out_dir / "blt_1b_hnet_mechanistic.png"
        _plot_blt_mechanistic(json.loads(args.blt_mech.read_text(encoding="utf-8")), out)
        print(f"Saved {out}")


if __name__ == "__main__":
    main()
