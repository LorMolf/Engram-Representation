"""
Publication-grade diagnostic plots for the Qwen4-35B-A3B-FP8 reviewer-grounding suite.

Reads `qwen4_reviewer_suite.json` and renders four figures:
1. `qwen4_rev_5domain_anatomy.png`: Cross-domain gate means, 4-stream HC specialization across
   EN/ZH/Code/Math/PopQA, PopQA exact entity vs. boilerplate across `s_pop` quartiles, and
   zero-shot vs. trained H-Net boundary correlation across domains.
2. `qwen4_rev_causal_dechunk_and_router.png`: Strictly causal routing & dechunking (`zero`,
   `ffill`, `ema`) on cross-domain BPB and 40-layer Noisy HellaSwag stability.
3. `qwen4_rev_pareto_ram_bandwidth.png`: Table RAM and lookup bandwidth (KB/UTF-8 byte + live
   CPU->GPU ms) Pareto curves comparing FP8, INT4, INT2, GateRQ, H-Net, and stacked H-Net x INT4.
4. `qwen4_rev_downstream_transfer.png`: Real downstream accuracy (`acc_norm` / pairwise acc)
   across HellaSwag, Noisy HellaSwag (drop & antspeak), ARC-Challenge, NevIR, and XWinograd-zh.

Usage:
    python -m evaluation.plot_qwen4_reviewer_suite \
        --audit-json .cache/runs/qwen4_reviewer/qwen4_reviewer_suite.json \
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

# Analytical table RAM (GB) and bits/lookup for Qwen4's 20.48B Layer-2 table.
MODE_RAM_BITS = {
    "on": (20.48, 8.0),
    "int4_all": (10.24, 4.125),
    "int2_all": (5.12, 2.125),
    "gaterq_mixed_25": (20.48, 3.625),
    "hnet_official_50": (20.48, 8.0),
    "hnet_official_50_int4": (10.24, 4.125),
    "hnet_official_ffill_50": (20.48, 8.0),
    "hnet_official_ema_50": (20.48, 8.0),
    "hnet_official_ema_50_int4": (10.24, 4.125),
    "gate_oracle_causal_25": (20.48, 8.0),
    "hnet_official_25": (20.48, 8.0),
    "hnet_official_25_int4": (10.24, 4.125),
    "hnet_official_ffill_25": (20.48, 8.0),
    "hnet_official_ema_25": (20.48, 8.0),
    "hnet_official_ema_25_int4": (10.24, 4.125),
    "hnet_zero_25": (20.48, 8.0),
    "hnet_zero_ffill_25": (20.48, 8.0),
    "fixed_stride_25": (20.48, 8.0),
    "fixed_stride_ffill_25": (20.48, 8.0),
    "random_causal_25": (20.48, 8.0),
    "random_causal_ffill_25": (20.48, 8.0),
    "off": (0.0, 0.0),
}

# Display labels and colors for key modes.
MODE_META = {
    "on": ("Engram ON (FP8)", "#1f77b4", "-"),
    "int4_all": ("INT4 All (100%)", "#17becf", "--"),
    "int2_all": ("INT2 All (100%)", "#bcbd22", ":"),
    "gaterq_mixed_25": ("GateRQ Mixed", "#e377c2", "--"),
    "hnet_official_50": ("Official H-Net N=2", "#9467bd", "-"),
    "hnet_official_50_int4": ("Official H-Net N=2 + INT4", "#6b21a8", "-."),
    "hnet_official_ffill_50": ("Official H-Net N=2 FFill", "#7c3aed", "--"),
    "hnet_official_ema_50": ("Official H-Net N=2 EMA", "#a855f7", ":"),
    "hnet_official_ema_50_int4": ("Official H-Net N=2 EMA+INT4", "#581c87", "-"),
    "gate_oracle_causal_25": ("Gate Oracle 25%", "#2ca02c", "--"),
    "hnet_official_25": ("Official H-Net N=4", "#ff7f0e", "-"),
    "hnet_official_25_int4": ("Official H-Net N=4 + INT4", "#c2410c", "-."),
    "hnet_official_ffill_25": ("Official H-Net N=4 FFill", "#f59e0b", "--"),
    "hnet_official_ema_25": ("Official H-Net N=4 EMA", "#ea580c", "-"),
    "hnet_official_ema_25_int4": ("Official H-Net N=4 EMA+INT4", "#9a3412", "-."),
    "hnet_zero_25": ("Zero-Shot H-Net 25%", "#8c564b", ":"),
    "hnet_zero_ffill_25": ("Zero-Shot H-Net FFill", "#a16207", "--"),
    "fixed_stride_25": ("Fixed Stride 25%", "#7f7f7f", ":"),
    "fixed_stride_ffill_25": ("Fixed Stride FFill", "#52525b", "--"),
    "random_causal_25": ("Random Causal 25%", "#9ca3af", ":"),
    "random_causal_ffill_25": ("Random Causal FFill", "#6b7280", "--"),
    "off": ("Engram OFF (0%)", "#d62728", "-"),
}


def _plot_popqa_quartiles_and_means(ax_q, ax_m, dom: dict, pq: dict, d_keys: list[str], d_labels: list[str]) -> None:
    """
    Draw PopQA entity-vs-boilerplate quartiles and cross-domain mean gate panels.
    """
    qs = pq["quartiles"]
    xq = np.arange(len(qs))
    q_lbls = [f"{q['quartile']}\n({int(q['s_pop_min'])}-{int(q['s_pop_max'])})" for q in qs]
    ax_q.bar(xq - 0.25, [q["entity_gate"] for q in qs], width=0.24, color="#dc2626", label="Subject Entity Span")
    ax_q.bar(xq, [q["boilerplate_gate"] for q in qs], width=0.24, color="#64748b", label="Question Boilerplate")
    ax_q.bar(xq + 0.25, [q["answer_gate"] for q in qs], width=0.24, color="#2563eb", label="Gold Answer Span")
    ax_q.set_xticks(xq)
    ax_q.set_xticklabels(q_lbls, fontsize=8.5)
    ax_q.set_title(f"PopQA Gate Dissection by Wikipedia Popularity (r={pq['pearson_entity_gate_vs_log_spop']:+.3f})")
    ax_q.set_ylabel("Mean Layer-2 Engram Gate")
    ax_q.legend(fontsize=8)
    ax_q.grid(axis="y", alpha=0.3)

    means = [dom[k]["gate_summary"]["gate_mean"] for k in d_keys] + [pq["overall_entity_gate"]]
    stds = [dom[k]["gate_summary"]["gate_std"] for k in d_keys] + [0.0]
    ax_m.bar(d_labels, means, yerr=stds, capsize=4, color="#1f77b4", alpha=0.85)
    ax_m.set_title("Layer-2 Engram Gate Mean (±1 SD) Across Domains")
    ax_m.set_ylabel("Mean 4-Stream Gate")
    ax_m.grid(axis="y", alpha=0.3)


def plot_5domain_anatomy(audit: dict, out_path: Path) -> None:
    """
    Plot cross-domain Layer-2 gate means, 4-stream HC breakdown, PopQA entity quartiles,
    and zero-shot vs. trained H-Net boundary correlation across domains.
    """
    dom, pq = audit["domain_anatomy"], audit["popqa_entity_anatomy"]
    d_keys = ["fineweb_en", "chinese_zh", "python_code", "math_gsm8k"]
    d_labels = ["FineWeb EN", "Chinese ZH", "Python Code", "GSM8K Math", "PopQA Entity"]

    fig, axes = plt.subplots(2, 2, figsize=(14, 8.6))
    x, w = np.arange(len(d_labels)), 0.19
    streams = [dom[k]["gate_summary"]["stream_gate_means"] for k in d_keys] + [pq["entity_stream_means"]]
    for s_idx, col in enumerate(("#94a3b8", "#2563eb", "#16a34a", "#f59e0b")):
        axes[0, 0].bar(x + (s_idx - 1.5) * w, [row[s_idx] for row in streams], width=w, color=col, label=f"HC Stream {s_idx}")
    axes[0, 0].set_xticks(x)
    axes[0, 0].set_xticklabels(d_labels, fontsize=9)
    axes[0, 0].set_title("4-Stream Hyper-Connection Gate Means Across 5 Domains")
    axes[0, 0].set_ylabel("Mean Stream Gate sigmoid(g)")
    axes[0, 0].legend(fontsize=8)
    axes[0, 0].grid(axis="y", alpha=0.3)

    x4 = np.arange(len(d_keys))
    r_z = [dom[k]["gate_summary"]["pearson_zero_hnet"] for k in d_keys]
    r_l = [dom[k]["gate_summary"].get("pearson_official_hnet", 0.0) for k in d_keys]
    axes[0, 1].bar(x4 - 0.18, r_z, width=0.34, color="#94a3b8", label="Zero-Shot H-Net (W=I)")
    axes[0, 1].bar(x4 + 0.18, r_l, width=0.34, color="#ea580c", label="Official H-Net (Unsupervised)")
    axes[0, 1].set_xticks(x4)
    axes[0, 1].set_xticklabels(d_labels[:4], fontsize=9)
    axes[0, 1].set_title("Out-of-Sample Gate Prediction: Zero-Shot vs. Trained H-Net")
    axes[0, 1].set_ylabel("Pearson r With Qwen4 Trained Gate")
    axes[0, 1].legend(fontsize=8)
    axes[0, 1].grid(axis="y", alpha=0.3)

    _plot_popqa_quartiles_and_means(axes[1, 0], axes[1, 1], dom, pq, d_keys, d_labels)
    fig.tight_layout()
    fig.savefig(out_path, dpi=FIGURE_DPI)
    plt.close(fig)


def plot_causal_dechunk_and_router(audit: dict, out_path: Path) -> None:
    """
    Plot strictly causal router gains (FineWeb EN, Chinese ZH, Python Code) and 40-layer
    Noisy HellaSwag stability comparing hard zeroing vs. forward-fill vs. H-Net EMA dechunking.
    """
    dbpb = audit["domain_bpb_by_mode"]
    stab = audit["dechunk_noisy_stability"]

    fig, axes = plt.subplots(1, 3, figsize=(16.2, 4.8))

    # Panel 1: FineWeb EN delta-BPB across causal 25% & 50% routing/dechunking modes
    modes_p1 = [
        m
        for m in (
            "on",
            "int4_all",
            "gaterq_mixed_25",
            "hnet_official_ema_50_int4",
            "hnet_official_ffill_50",
            "hnet_official_50",
            "hnet_official_ema_25_int4",
            "hnet_official_ema_25",
            "hnet_official_ffill_25",
            "hnet_zero_ffill_25",
            "fixed_stride_ffill_25",
            "random_causal_ffill_25",
            "gate_oracle_causal_25",
            "hnet_official_25",
            "fixed_stride_25",
            "off",
        )
        if m in dbpb["fineweb_en"]
    ]
    base_en = dbpb["fineweb_en"]["on"]["bpb"]
    y = np.arange(len(modes_p1))
    deltas = [dbpb["fineweb_en"][m]["bpb"] - base_en for m in modes_p1]
    axes[0].barh(y, deltas, color=[MODE_META[m][1] for m in modes_p1], alpha=0.88)
    axes[0].set_yticks(y)
    axes[0].set_yticklabels([MODE_META[m][0] for m in modes_p1], fontsize=8)
    axes[0].set_xlabel("FineWeb-Edu Delta BPB vs. ON (Lower = Better)")
    axes[0].set_title(f"Strictly Causal FineWeb-Edu Penalty (ON={base_en:.3f})")
    axes[0].grid(axis="x", alpha=0.3)

    # Panel 2: Out-of-domain generalization (Chinese ZH & Python Code delta BPB)
    modes_p2 = [
        m
        for m in (
            "hnet_official_ema_50_int4",
            "hnet_official_ema_25_int4",
            "hnet_zero_ffill_25",
            "fixed_stride_ffill_25",
            "random_causal_ffill_25",
            "hnet_official_25",
            "off",
        )
        if m in dbpb["chinese_zh"]
    ]
    y2 = np.arange(len(modes_p2))
    zh_d = [dbpb["chinese_zh"][m]["bpb"] - dbpb["chinese_zh"]["on"]["bpb"] for m in modes_p2]
    cd_d = [dbpb["python_code"][m]["bpb"] - dbpb["python_code"]["on"]["bpb"] for m in modes_p2]
    axes[1].barh(y2 - 0.18, zh_d, height=0.34, color="#dc2626", alpha=0.85, label="Chinese ZH")
    axes[1].barh(y2 + 0.18, cd_d, height=0.34, color="#2563eb", alpha=0.85, label="Python Code")
    axes[1].set_yticks(y2)
    axes[1].set_yticklabels([MODE_META[m][0] for m in modes_p2], fontsize=8.5)
    axes[1].set_xlabel("Cross-Domain Delta BPB vs. ON (Lower = Better)")
    axes[1].set_title("Zero-Shot Router Generalization to Chinese & Code")
    axes[1].legend(fontsize=8)
    axes[1].grid(axis="x", alpha=0.3)

    # Panel 3: 40-layer Noisy HellaSwag stability (Hard Zero vs FFill vs EMA vs INT4 vs GateRQ)
    for m_name, rows in stab.items():
        lbl, col, ls = MODE_META[m_name]
        axes[2].plot([r["norm_depth"] for r in rows], [r["cos_mean"] for r in rows], color=col, ls=ls, lw=1.7, label=lbl)
    axes[2].set_title("Noisy HellaSwag Stability: Zeroing vs. FFill vs. EMA")
    axes[2].set_xlabel("Normalized Depth (l / 41)")
    axes[2].set_ylabel("Mean Clean-vs-Noisy Cosine (5 Corruptions)")
    axes[2].legend(fontsize=7.2, ncol=2, loc="lower left")
    axes[2].grid(alpha=0.3)

    fig.tight_layout()
    fig.savefig(out_path, dpi=FIGURE_DPI)
    plt.close(fig)


def _kb_per_utf8_byte(mode_name: str, rate: float, toks_per_byte: float) -> float:
    """
    Compute CPU-to-GPU lookup payload in KB per UTF-8 byte from bitwidth and realized lookup rate.
    """
    _, bits = MODE_RAM_BITS[mode_name]
    return (rate * toks_per_byte * 2048.0 * (bits / 8.0)) / 1024.0


def plot_pareto_ram_bandwidth(audit: dict, out_path: Path) -> None:
    """
    Plot Lookup Bandwidth (KB / UTF-8 byte) vs. FineWeb BPB & 6-Task Downstream Accuracy,
    plus measured CPU-to-GPU sparse gather latency on Qwen4's real 20.48 GB FP8 table.
    """
    fw = audit["domain_bpb_by_mode"]["fineweb_en"]
    ds = audit["downstream_by_mode"]
    bench = audit["cpu_sparse_lookup_benchmark"]
    toks_per_byte = fw["on"]["pred_tokens"] / max(fw["on"]["utf8_bytes"], 1)

    fig, axes = plt.subplots(1, 3, figsize=(16.0, 4.7))
    p1_modes = [
        m
        for m in (
            "on",
            "int4_all",
            "int2_all",
            "gaterq_mixed_25",
            "hnet_official_ema_50_int4",
            "hnet_official_ema_25_int4",
            "hnet_official_50",
            "hnet_official_25",
            "fixed_stride_ffill_25",
            "random_causal_ffill_25",
            "off",
        )
        if m in fw
    ]
    for m in p1_modes:
        ram_gb, _ = MODE_RAM_BITS[m]
        x_io = _kb_per_utf8_byte(m, fw[m]["realized_lookup_rate"], toks_per_byte)
        y_bpb = fw[m]["bpb"]
        lbl, col, _ = MODE_META[m]
        axes[0].scatter(x_io, y_bpb, s=max(ram_gb * 10.0, 45.0), color=col, alpha=0.88, edgecolors="black", lw=0.7)
        axes[0].annotate(lbl, (x_io, y_bpb), fontsize=7.2, xytext=(4, 3), textcoords="offset points")
    axes[0].set_title("RAM & Lookup Bandwidth Pareto (FineWeb BPB)")
    axes[0].set_xlabel("CPU->GPU Lookup Bandwidth (KB / UTF-8 Byte)")
    axes[0].set_ylabel("FineWeb-Edu BPB (Lower = Better)")
    axes[0].grid(alpha=0.3)

    for m, res in ds.items():
        ram_gb, _ = MODE_RAM_BITS[m]
        x_io = _kb_per_utf8_byte(m, res["realized_lookup_rate"], toks_per_byte)
        y_acc = res["mean_6task_acc"] * 100.0
        lbl, col, _ = MODE_META[m]
        axes[1].scatter(x_io, y_acc, s=max(ram_gb * 10.0, 45.0), color=col, alpha=0.88, edgecolors="black", lw=0.7)
        axes[1].annotate(lbl, (x_io, y_acc), fontsize=7.2, xytext=(4, 3), textcoords="offset points")
    axes[1].set_title("RAM & Lookup Bandwidth Pareto (6-Task Downstream Acc)")
    axes[1].set_xlabel("CPU->GPU Lookup Bandwidth (KB / UTF-8 Byte)")
    axes[1].set_ylabel("Mean 6-Task Accuracy (%) (Higher = Better)")
    axes[1].grid(alpha=0.3)

    rates = [f"{int(r['lookup_rate'] * 100)}%" for r in bench]
    ms = [r["cpu_gather_pcie_ms"] for r in bench]
    axes[2].bar(rates, ms, color=["#1f77b4", "#9467bd", "#ff7f0e", "#16a34a"], alpha=0.88)
    for i, val in enumerate(ms):
        axes[2].text(i, val + 0.03 * max(ms), f"{val:.2f} ms", ha="center", fontsize=8.5, fontweight="bold")
    axes[2].set_title("Live Wall-Clock CPU Gather + PCIe (20.48 GB FP8 Table)")
    axes[2].set_xlabel("Lookup Rate (Batch=16 x 160 Tokens)")
    axes[2].set_ylabel("Measured Latency (ms / batch)")
    axes[2].grid(axis="y", alpha=0.3)

    fig.tight_layout()
    fig.savefig(out_path, dpi=FIGURE_DPI)
    plt.close(fig)


def plot_downstream_transfer(audit: dict, out_path: Path) -> None:
    """
    Plot real downstream accuracy (`acc_norm` / pairwise acc) across all 6 standard benchmarks.
    """
    ds = audit["downstream_by_mode"]
    tasks = [
        ("hellaswag_clean", "HellaSwag Clean"),
        ("noisy_hs_drop", "Noisy HS (Drop)"),
        ("noisy_hs_antspeak", "Noisy HS (AntSpeak)"),
        ("arc_challenge", "ARC-Challenge"),
        ("xwinograd_zh", "XWinograd-ZH"),
        ("nevir_pairwise", "NevIR Negation"),
    ]
    modes = list(ds.keys())
    fig, axes = plt.subplots(2, 3, figsize=(15.6, 8.2))
    y = np.arange(len(modes))
    labels = [MODE_META[m][0] for m in modes]
    colors = [MODE_META[m][1] for m in modes]

    for ax, (t_key, t_title) in zip(axes.flat, tasks):
        vals = [ds[m][t_key] * 100.0 for m in modes]
        ax.barh(y, vals, color=colors, alpha=0.88)
        ax.axvline(ds["on"][t_key] * 100.0, color="#1f77b4", ls="--", lw=1.1, alpha=0.7)
        ax.set_yticks(y)
        ax.set_yticklabels(labels, fontsize=7.8)
        ax.set_title(t_title)
        ax.set_xlabel("Accuracy (%)")
        ax.grid(axis="x", alpha=0.3)

    fig.tight_layout()
    fig.savefig(out_path, dpi=FIGURE_DPI)
    plt.close(fig)


def main() -> None:
    """
    Generate all four reviewer-grounding diagnostic figures from saved JSON.
    """
    parser = argparse.ArgumentParser(description="Plot Qwen4-35B-A3B-FP8 reviewer-grounding figures.")
    parser.add_argument("--audit-json", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    args = parser.parse_args()

    assert args.audit_json.is_file(), f"missing reviewer suite json: {args.audit_json}"
    audit = json.loads(args.audit_json.read_text(encoding="utf-8"))
    args.out_dir.mkdir(parents=True, exist_ok=True)

    plot_5domain_anatomy(audit, args.out_dir / "qwen4_rev_5domain_anatomy.png")
    plot_causal_dechunk_and_router(audit, args.out_dir / "qwen4_rev_causal_dechunk_and_router.png")
    plot_pareto_ram_bandwidth(audit, args.out_dir / "qwen4_rev_pareto_ram_bandwidth.png")
    plot_downstream_transfer(audit, args.out_dir / "qwen4_rev_downstream_transfer.png")
    print("Saved 4 Qwen4 reviewer-grounding figures to", args.out_dir)


if __name__ == "__main__":
    main()
