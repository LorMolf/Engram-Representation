"""
Render publication-grade diagnostic figures for the official Meta BLT-1B 6-order byte hash
n-gram Engram audit (`blt_1b_engram_overview.png`).

Reads `blt_engram_audit.json` and renders a 4-panel figure:
1. Cross-domain BPB penalty across all 16 byte-level routing/dechunking/quantization modes.
2. Cumulative byte n-gram order ablation (none, n<=3 .. n<=8) on English, Chinese, and Code.
3. RAM & Lookup Bandwidth Pareto frontier (KB / UTF-8 byte vs. FineWeb BPB & 5-Task Acc).
4. Downstream accuracy (`HellaSwag Clean`, `Noisy HS Drop`, `AntSpeak`, `ARC`, `XWinograd-ZH`).

Usage:
    python -m evaluation.plot_blt_engram \
        --audit-json .cache/runs/blt_1b_engram/blt_engram_audit.json \
        --out-dir .cache/runs/figures
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


FIGURE_DPI = 160

BLT_MODE_META = {
    "on": ("BLT Full (100% BF16)", "#1f77b4", 6.14, 16.0),
    "int4_all": ("INT4 All (100%)", "#17becf", 1.54, 4.125),
    "int2_all": ("INT2 All (100%)", "#bcbd22", 0.77, 2.125),
    "blt_patch_zero": ("BLT Patch Zero", "#9467bd", 6.14, 16.0),
    "blt_patch_ffill": ("BLT Patch FFill", "#7c3aed", 6.14, 16.0),
    "blt_patch_ema": ("BLT Patch EMA", "#6d28d9", 6.14, 16.0),
    "blt_patch_ema_int4": ("BLT Patch EMA+INT4", "#16a34a", 1.54, 4.125),
    "spacebyte_zero": ("SpaceByte Zero", "#f59e0b", 6.14, 16.0),
    "spacebyte_ffill": ("SpaceByte FFill", "#d97706", 6.14, 16.0),
    "spacebyte_ema_int4": ("SpaceByte EMA+INT4", "#b45309", 1.54, 4.125),
    "hnet_zero_25": ("H-Net Zero 25%", "#ea580c", 6.14, 16.0),
    "hnet_zero_ffill_25": ("H-Net FFill 25%", "#c2410c", 6.14, 16.0),
    "hnet_zero_ema_25_int4": ("H-Net EMA+INT4 25%", "#9a3412", 1.54, 4.125),
    "fixed_stride_ffill_25": ("Fixed Stride FFill 25%", "#64748b", 6.14, 16.0),
    "random_causal_ffill_25": ("Random FFill 25%", "#94a3b8", 6.14, 16.0),
    "off": ("All 6 Hash Tables OFF", "#dc2626", 0.0, 0.0),
}


def _plot_bpb_and_orders(ax_bpb, ax_ord, audit: dict) -> None:
    """
    Draw 16-mode FineWeb/Chinese/Code BPB comparison and cumulative byte n-gram order curves.
    """
    dom = audit["domain_bpb_by_mode"]
    modes = [m for m in BLT_MODE_META if m in dom["fineweb_en"]]
    y = np.arange(len(modes))
    base_en = dom["fineweb_en"]["on"]["bpb"]
    deltas = [dom["fineweb_en"][m]["bpb"] - base_en for m in modes]
    ax_bpb.barh(y, deltas, color=[BLT_MODE_META[m][1] for m in modes], alpha=0.88)
    ax_bpb.set_yticks(y)
    ax_bpb.set_yticklabels([BLT_MODE_META[m][0] for m in modes], fontsize=7.8)
    ax_bpb.set_xlabel("FineWeb-Edu Delta BPB vs. Full (Lower = Better)")
    ax_bpb.set_title(f"BLT-1B 6-Order Byte Hash Ablation (Full={base_en:.3f})")
    ax_bpb.grid(axis="x", alpha=0.3)

    cum = audit["cumulative_order_ablation"]
    keys = list(cum.keys())
    x = np.arange(len(keys))
    for d_key, lbl, col in (("fineweb_en", "FineWeb EN", "#1f77b4"), ("chinese_zh", "Chinese ZH (3B/char)", "#dc2626"), ("python_code", "Python Code", "#16a34a")):
        ax_ord.plot(x, [cum[k][d_key] for k in keys], marker="o", lw=2.0, color=col, label=lbl)
    ax_ord.set_xticks(x)
    ax_ord.set_xticklabels(keys, fontsize=8.5, rotation=20)
    ax_ord.set_ylabel("Bits-Per-Byte (Lower = Better)")
    ax_ord.set_title("Cumulative Byte N-Gram Order Contribution (n=3..8)")
    ax_ord.legend(fontsize=8)
    ax_ord.grid(alpha=0.3)


def _plot_pareto_and_downstream(ax_par, ax_ds, audit: dict) -> None:
    """
    Draw byte lookup bandwidth Pareto frontier and 5-task downstream accuracy comparison.
    """
    fw = audit["domain_bpb_by_mode"]["fineweb_en"]
    for m in ("on", "int4_all", "int2_all", "blt_patch_ema_int4", "spacebyte_ema_int4", "hnet_zero_ema_25_int4", "fixed_stride_ffill_25", "random_causal_ffill_25", "off"):
        if m not in fw:
            continue
        lbl, col, ram_gb, bits = BLT_MODE_META[m]
        rate = fw[m]["realized_lookup_rate"]
        kb_per_byte = (rate * 6 * 1024.0 * (bits / 8.0)) / 1024.0
        ax_par.scatter(kb_per_byte, fw[m]["bpb"], s=max(ram_gb * 22.0, 48.0), color=col, alpha=0.9, edgecolors="black", lw=0.7)
        ax_par.annotate(lbl, (kb_per_byte, fw[m]["bpb"]), fontsize=7.2, xytext=(4, 3), textcoords="offset points")
    ax_par.set_xlabel("CPU->GPU Lookup Bandwidth (KB / UTF-8 Byte)")
    ax_par.set_ylabel("FineWeb-Edu BPB (Lower = Better)")
    ax_par.set_title("BLT-1B Table RAM & Bandwidth Pareto Frontier")
    ax_par.grid(alpha=0.3)

    ds = audit["downstream_by_mode"]
    tasks = [("hellaswag_clean", "HS Clean"), ("noisy_hs_drop", "Noisy Drop"), ("noisy_hs_antspeak", "AntSpeak"), ("arc_challenge", "ARC"), ("xwinograd_zh", "XWinograd-ZH")]
    ds_modes = [m for m in ("on", "int4_all", "blt_patch_ema_int4", "spacebyte_ema_int4", "hnet_zero_ema_25_int4", "fixed_stride_ffill_25", "off") if m in ds]
    x = np.arange(len(tasks))
    w = 0.11
    for i, m in enumerate(ds_modes):
        lbl, col, _, _ = BLT_MODE_META[m]
        vals = [ds[m][t[0]] * 100.0 for t in tasks]
        ax_ds.bar(x + (i - len(ds_modes) / 2.0 + 0.5) * w, vals, width=w, color=col, alpha=0.88, label=lbl)
    ax_ds.set_xticks(x)
    ax_ds.set_xticklabels([t[1] for t in tasks], fontsize=8.5)
    ax_ds.set_ylabel("Accuracy (%)")
    ax_ds.set_title("BLT-1B Downstream Transfer (Clean & Noisy Benchmarks)")
    ax_ds.legend(fontsize=7.0, ncol=2)
    ax_ds.grid(axis="y", alpha=0.3)


def main() -> None:
    """
    Generate the 4-panel BLT-1B byte hash n-gram Engram figure.
    """
    parser = argparse.ArgumentParser(description="Plot official Meta BLT-1B byte Engram audit figures.")
    parser.add_argument("--audit-json", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    args = parser.parse_args()

    audit = json.loads(args.audit_json.read_text(encoding="utf-8"))
    args.out_dir.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(2, 2, figsize=(15.5, 9.5))
    _plot_bpb_and_orders(axes[0, 0], axes[0, 1], audit)
    _plot_pareto_and_downstream(axes[1, 0], axes[1, 1], audit)
    fig.tight_layout()
    out_path = args.out_dir / "blt_1b_engram_overview.png"
    fig.savefig(out_path, dpi=FIGURE_DPI)
    plt.close(fig)
    print("Saved", out_path)


if __name__ == "__main__":
    main()
