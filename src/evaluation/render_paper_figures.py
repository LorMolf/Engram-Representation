"""
PGFPlots coordinate-block renderer for all 12 main-body quantitative panels from `paper_sync_manifest.json`.

Generates pure-TeX coordinate tables (`fig_gate_alignment`, `fig_depth_geometry`, `fig_blt_mechanistic`,
`fig_pareto_scaling`) ready for direct inclusion in `paper/figures/` without `\resizebox`, plus a
watermarked (`FIXTURE-DO-NOT-SHIP`) synthetic fixture builder for offline unit testing before GPU sweeps complete.

Usage:
    python -m evaluation.render_paper_figures \
        --manifest results/paper_sync_manifest.json \
        --out-dir results/pgfplots_data
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from evaluation.acl_bootstrap_stats import save_json_atomic


FIXTURE_WATERMARK = "FIXTURE-DO-NOT-SHIP"


def _fmt_coord(val: float | None, decimals: int = 4) -> str:
    """
    Format a numeric coordinate or raise if missing so silent placeholders never enter plots.
    """
    assert val is not None, "missing required numeric coordinate in paper_sync_manifest"
    return f"{float(val):.{decimals}f}"


def _header(panel_id: str, watermarked: bool) -> list[str]:
    """
    Emit provenance header comment (and explicit fixture watermark when synthetic).
    """
    lines = [f"% Auto-generated PGFPlots data block: {panel_id}"]
    if watermarked:
        lines.append(f"% {FIXTURE_WATERMARK} — synthetic fixture for renderer verification only")
    return lines


def render_fig3_gate_alignment(manifest: dict, watermarked: bool) -> dict[str, str]:
    """
    Render coordinate blocks for Fig. 3 panels (a) repetition drop, (b) 4-model FLORES causal bars, (c) Layer-2 S_i.
    """
    sec = manifest["displays"]["fig_gate_alignment"]
    blocks: dict[str, str] = {}

    a_lines = _header("fig3a_repetition_drop", watermarked)
    a_lines.append("stream q4_delta q4_err_lo q4_err_hi q38_delta q38_err_lo q38_err_hi")
    for row in sec["panel_a_repetition"]:
        a_lines.append(
            f"{row['stream']} {_fmt_coord(row['q4_delta'])} {_fmt_coord(row['q4_err_lo'])} {_fmt_coord(row['q4_err_hi'])} "
            f"{_fmt_coord(row['q38_delta'])} {_fmt_coord(row['q38_err_lo'])} {_fmt_coord(row['q38_err_hi'])}",
        )
    blocks["fig3a_repetition_drop.dat"] = "\n".join(a_lines) + "\n"

    b_lines = _header("fig3b_four_model_causal", watermarked)
    b_lines.append("model dense swap mean_only off")
    for row in sec["panel_b_causal_flores"]:
        b_lines.append(
            f"{row['model']} {_fmt_coord(row['dense'], 2)} {_fmt_coord(row['swap'], 2)} "
            f"{_fmt_coord(row['mean_only'], 2)} {_fmt_coord(row['off'], 2)}",
        )
    blocks["fig3b_four_model_causal.dat"] = "\n".join(b_lines) + "\n"

    c_lines = _header("fig3c_shared_energy", watermarked)
    c_lines.append("stage q4_dense q4_brm q4_hz q4_hz_ref q38_dense q38_brm q38_hz q38_hz_ref")
    for row in sec["panel_c_shared_energy"]:
        c_lines.append(
            f"{row['stage']} {_fmt_coord(row['q4_dense'])} {_fmt_coord(row['q4_brm'])} {_fmt_coord(row['q4_hz'])} "
            f"{_fmt_coord(row['q4_hz_ref'])} {_fmt_coord(row['q38_dense'])} {_fmt_coord(row['q38_brm'])} "
            f"{_fmt_coord(row['q38_hz'])} {_fmt_coord(row['q38_hz_ref'])}",
        )
    blocks["fig3c_shared_energy.dat"] = "\n".join(c_lines) + "\n"
    return blocks


def render_fig4_depth_geometry(manifest: dict, watermarked: bool) -> dict[str, str]:
    """
    Render coordinate blocks for Fig. 4 panels (a) 4-script FLORES-200, (b) 3D stability surface, (c) EN-HI depth.
    """
    sec = manifest["displays"]["fig_depth_geometry"]
    blocks: dict[str, str] = {}

    a_lines = _header("fig4a_four_script_flores", watermarked)
    a_lines.append("script q4_dense q4_brm q4_stride q4_mean q4_rate q38_dense q38_brm q38_stride q38_mean q38_rate")
    for row in sec["panel_a_four_script"]:
        a_lines.append(
            f"{row['script']} {_fmt_coord(row['q4_dense'], 2)} {_fmt_coord(row['q4_brm'], 2)} "
            f"{_fmt_coord(row['q4_stride'], 2)} {_fmt_coord(row['q4_mean'], 2)} {_fmt_coord(row['q4_rate'], 3)} "
            f"{_fmt_coord(row['q38_dense'], 2)} {_fmt_coord(row['q38_brm'], 2)} "
            f"{_fmt_coord(row['q38_stride'], 2)} {_fmt_coord(row['q38_mean'], 2)} {_fmt_coord(row['q38_rate'], 3)}",
        )
    blocks["fig4a_four_script_flores.dat"] = "\n".join(a_lines) + "\n"

    b_lines = _header("fig4b_stability_surface", watermarked)
    b_lines.append("layer budget stability")
    for row in sec["panel_b_surface"]:
        b_lines.append(f"{int(row['layer'])} {_fmt_coord(row['budget'], 2)} {_fmt_coord(row['stability'], 4)}")
    blocks["fig4b_stability_surface.dat"] = "\n".join(b_lines) + "\n"

    c_lines = _header("fig4c_en_hi_depth", watermarked)
    c_lines.append("layer dense brm_n4 stride_n4 mean_only off")
    for row in sec["panel_c_en_hi_depth"]:
        c_lines.append(
            f"{int(row['layer'])} {_fmt_coord(row['dense'], 2)} {_fmt_coord(row['brm_n4'], 2)} "
            f"{_fmt_coord(row['stride_n4'], 2)} {_fmt_coord(row['mean_only'], 2)} {_fmt_coord(row['off'], 2)}",
        )
    blocks["fig4c_en_hi_depth.dat"] = "\n".join(c_lines) + "\n"
    return blocks


def render_fig5_blt_mechanistic(manifest: dict, watermarked: bool) -> dict[str, str]:
    """
    Render coordinate blocks for Fig. 5 panels (a) UTF-8 byte positions, (b) LOO byte orders, (c) forest dot-CI.
    """
    sec = manifest["displays"]["fig_blt_mechanistic"]
    blocks: dict[str, str] = {}

    a_lines = _header("fig5a_utf8_positions", watermarked)
    a_lines.append("pos b1_k0 b1_k8 b7_k0 b7_k8")
    for row in sec["panel_a_utf8_zh"]:
        a_lines.append(
            f"{row['pos']} {_fmt_coord(row['b1_k0'], 2)} {_fmt_coord(row['b1_k8'], 2)} "
            f"{_fmt_coord(row['b7_k0'], 2)} {_fmt_coord(row['b7_k8'], 2)}",
        )
    blocks["fig5a_utf8_positions.dat"] = "\n".join(a_lines) + "\n"

    b_lines = _header("fig5b_loo_byte_orders", watermarked)
    b_lines.append("order delta_bpb_en delta_bpb_zh")
    for row in sec["panel_b_loo_orders"]:
        b_lines.append(
            f"{int(row['order'])} {_fmt_coord(row['delta_bpb_en'], 4)} {_fmt_coord(row['delta_bpb_zh'], 4)}",
        )
    blocks["fig5b_loo_byte_orders.dat"] = "\n".join(b_lines) + "\n"

    c_lines = _header("fig5c_blt_forest_ci", watermarked)
    c_lines.append("metric b1_delta b1_lo b1_hi b7_delta b7_lo b7_hi")
    for row in sec["panel_c_forest_pp"]:
        c_lines.append(
            f"{row['metric']} {_fmt_coord(row['b1_delta'], 2)} {_fmt_coord(row['b1_lo'], 2)} {_fmt_coord(row['b1_hi'], 2)} "
            f"{_fmt_coord(row['b7_delta'], 2)} {_fmt_coord(row['b7_lo'], 2)} {_fmt_coord(row['b7_hi'], 2)}",
        )
    blocks["fig5c_blt_forest_ci.dat"] = "\n".join(c_lines) + "\n"
    return blocks


def render_fig6_pareto_scaling(manifest: dict, watermarked: bool) -> dict[str, str]:
    """
    Render coordinate blocks for Fig. 6 panels (a) Pass-B axis, (b) Core-BPB retention curves, (c) host gather latency.
    """
    sec = manifest["displays"]["fig_pareto_scaling"]
    blocks: dict[str, str] = {}

    a_lines = _header("fig6a_passb_axis", watermarked)
    a_lines.append("bench q4_brm q4_stride q4_mean q4_off q38_brm q38_stride q38_mean q38_off")
    for row in sec["panel_a_passb"]:
        a_lines.append(
            f"{row['bench']} {_fmt_coord(row['q4_brm'], 2)} {_fmt_coord(row['q4_stride'], 2)} "
            f"{_fmt_coord(row['q4_mean'], 2)} {_fmt_coord(row['q4_off'], 2)} {_fmt_coord(row['q38_brm'], 2)} "
            f"{_fmt_coord(row['q38_stride'], 2)} {_fmt_coord(row['q38_mean'], 2)} {_fmt_coord(row['q38_off'], 2)}",
        )
    blocks["fig6a_passb_axis.dat"] = "\n".join(a_lines) + "\n"

    b_lines = _header("fig6b_retention_curves", watermarked)
    b_lines.append("model rate retention anchor_type")
    for row in sec["panel_b_retention"]:
        b_lines.append(
            f"{row['model']} {_fmt_coord(row['rate'], 4)} {_fmt_coord(row['retention'], 4)} {row['anchor_type']}",
        )
    blocks["fig6b_retention_curves.dat"] = "\n".join(b_lines) + "\n"

    c_lines = _header("fig6c_cpu_gather_latency", watermarked)
    c_lines.append("rate blt_1b blt_7b qwen4 qwen38")
    for row in sec["panel_c_gather_ms"]:
        c_lines.append(
            f"{_fmt_coord(row['rate'], 2)} {_fmt_coord(row['blt_1b'], 3)} {_fmt_coord(row['blt_7b'], 3)} "
            f"{_fmt_coord(row['qwen4'], 3)} {_fmt_coord(row['qwen38'], 3)}",
        )
    blocks["fig6c_cpu_gather_latency.dat"] = "\n".join(c_lines) + "\n"
    return blocks


def render_all_main_panels(manifest: dict, out_dir: Path) -> list[Path]:
    """
    Render all 12 main-body PGFPlots `.dat` coordinate files from `manifest` into `out_dir`.
    """
    watermarked = bool(manifest.get("fixture_watermark") == FIXTURE_WATERMARK)
    out_dir.mkdir(parents=True, exist_ok=True)
    all_blocks: dict[str, str] = {}
    all_blocks.update(render_fig3_gate_alignment(manifest, watermarked))
    all_blocks.update(render_fig4_depth_geometry(manifest, watermarked))
    all_blocks.update(render_fig5_blt_mechanistic(manifest, watermarked))
    all_blocks.update(render_fig6_pareto_scaling(manifest, watermarked))

    written: list[Path] = []
    for fname, content in sorted(all_blocks.items()):
        path = out_dir / fname
        path.write_text(content, encoding="utf-8")
        written.append(path)
    return written


def _fixture_fig3() -> dict[str, object]:
    """
    Build synthetic watermarked payloads for Fig. 3 panels.
    """
    return {
        "panel_a_repetition": [
            {
                "stream": s,
                "q4_delta": 0.08,
                "q4_err_lo": 0.02,
                "q4_err_hi": 0.02,
                "q38_delta": 0.07,
                "q38_err_lo": 0.02,
                "q38_err_hi": 0.02,
            }
            for s in ("EN", "ZH", "Code", "Math")
        ],
        "panel_b_causal_flores": [
            {
                "model": m,
                "dense": 92.0,
                "swap": 1.0,
                "mean_only": 15.0,
                "off": 1.0,
            }
            for m in ("BLT-1B", "BLT-7B", "Qwen4", "Qwen3.8")
        ],
        "panel_c_shared_energy": [
            {
                "stage": st,
                "q4_dense": 0.4,
                "q4_brm": 0.35,
                "q4_hz": 0.1,
                "q4_hz_ref": 0.1,
                "q38_dense": 0.5,
                "q38_brm": 0.42,
                "q38_hz": 0.12,
                "q38_hz_ref": 0.125,
            }
            for st in ("lookup", "direct", "conv_in", "conv_out", "final")
        ],
    }


def _fixture_fig4() -> dict[str, object]:
    """
    Build synthetic watermarked payloads for Fig. 4 panels.
    """
    return {
        "panel_a_four_script": [
            {
                "script": sc,
                "q4_dense": 96.0,
                "q4_brm": 92.0,
                "q4_stride": 86.0,
                "q4_mean": 70.0,
                "q4_rate": 0.28,
                "q38_dense": 97.0,
                "q38_brm": 93.0,
                "q38_stride": 87.0,
                "q38_mean": 72.0,
                "q38_rate": 0.27,
            }
            for sc in ("ZH", "TR", "AR", "HI")
        ],
        "panel_b_surface": [
            {"layer": ly, "budget": b, "stability": 0.35 + 0.25 * b}
            for ly in (2, 12, 20, 28, 36)
            for b in (0.0, 0.25, 0.5, 1.0)
        ],
        "panel_c_en_hi_depth": [
            {
                "layer": ly,
                "dense": 40.0 + ly,
                "brm_n4": 36.0 + ly,
                "stride_n4": 30.0 + ly,
                "mean_only": 22.0 + 0.5 * ly,
                "off": 15.0 + 0.3 * ly,
            }
            for ly in (2, 12, 20, 28)
        ],
    }


def _fixture_fig5() -> dict[str, object]:
    """
    Build synthetic watermarked payloads for Fig. 5 panels.
    """
    return {
        "panel_a_utf8_zh": [
            {
                "pos": pos,
                "b1_k0": b10,
                "b1_k8": b18,
                "b7_k0": b70,
                "b7_k8": b78,
            }
            for pos, b10, b18, b70, b78 in (
                ("Lead", 55.5, 0.1, 48.0, 6.6),
                ("Mid", 99.9, 61.8, 98.0, 48.9),
                ("Final", 0.0, 90.7, 2.1, 94.0),
            )
        ],
        "panel_b_loo_orders": [
            {"order": n, "delta_bpb_en": 0.02 + 0.005 * (9 - n), "delta_bpb_zh": 0.12 if n in (3, 6) else 0.015}
            for n in range(3, 9)
        ],
        "panel_c_forest_pp": [
            {
                "metric": m,
                "b1_delta": 10.0,
                "b1_lo": 6.0,
                "b1_hi": 14.0,
                "b7_delta": 12.0,
                "b7_lo": 8.0,
                "b7_hi": 16.0,
            }
            for m in ("WiC", "MAGPIE", "FL_Raw", "FL_CSLS", "mKNN10")
        ],
    }


def _fixture_fig6() -> dict[str, object]:
    """
    Build synthetic watermarked payloads for Fig. 6 panels.
    """
    return {
        "panel_a_passb": [
            {
                "bench": b,
                "q4_brm": -1.5,
                "q4_stride": -4.2,
                "q4_mean": -8.0,
                "q4_off": -15.0,
                "q38_brm": -1.2,
                "q38_stride": -3.9,
                "q38_mean": -7.5,
                "q38_off": -14.0,
            }
            for b in ("PopQA", "MMLU-Redux", "RACE-High")
        ],
        "panel_b_retention": [
            {"model": m, "rate": r, "retention": ret, "anchor_type": at}
            for m in ("BLT-1B", "BLT-7B", "Qwen4", "Qwen3.8")
            for r, ret, at in ((0.0, 0.0, "off"), (0.0, 0.15, "mean_only"), (0.25, 0.72, "brm"), (0.50, 0.91, "brm"), (1.0, 1.0, "dense"))
        ],
        "panel_c_gather_ms": [
            {
                "rate": r,
                "blt_1b": 1.2 * r,
                "blt_7b": 1.8 * r,
                "qwen4": 2.4 * r,
                "qwen38": 3.5 * r,
            }
            for r in (0.25, 0.50, 1.00)
        ],
    }


def build_synthetic_fixture_manifest() -> dict[str, object]:
    """
    Build a strictly watermarked (`FIXTURE-DO-NOT-SHIP`) manifest exercising all 12 panel renderers offline.
    """
    return {
        "fixture_watermark": FIXTURE_WATERMARK,
        "displays": {
            "fig_gate_alignment": _fixture_fig3(),
            "fig_depth_geometry": _fixture_fig4(),
            "fig_blt_mechanistic": _fixture_fig5(),
            "fig_pareto_scaling": _fixture_fig6(),
        },
    }


def parse_args() -> argparse.Namespace:
    """
    Parse CLI arguments for PGFPlots main-panel coordinate generation.
    """
    p = argparse.ArgumentParser(description="Render PGFPlots .dat coordinate blocks from paper_sync_manifest.json.")
    p.add_argument("--manifest", type=Path, default=None)
    p.add_argument("--out-dir", type=Path, required=True)
    p.add_argument("--synthetic-fixture", action="store_true", help="Write watermarked fixture manifest + .dat files")
    return p.parse_args()


def main() -> None:
    """
    Emit all 12 main-body PGFPlots `.dat` coordinate files from a real or watermarked fixture manifest.
    """
    args = parse_args()
    if args.synthetic_fixture:
        manifest = build_synthetic_fixture_manifest()
        save_json_atomic(args.out_dir / "fixture_manifest.json", manifest)
    else:
        assert args.manifest is not None, "pass --manifest or --synthetic-fixture"
        manifest = json.loads(args.manifest.read_text(encoding="utf-8"))
    files = render_all_main_panels(manifest, args.out_dir)
    print(f"[render-figures] Wrote {len(files)} PGFPlots coordinate blocks to {args.out_dir}", flush=True)


if __name__ == "__main__":
    main()
