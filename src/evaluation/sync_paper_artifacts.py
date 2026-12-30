"""
Deterministic manuscript metric extractor, main-table/Hume-figure verifier, and strict artifact auditor.

Audits all 13 required BF16 `results/*.json` artifacts (existence, zero `NaN`/`Inf`, BF16 runtime
metadata, zero smoke flags, learned BRM rate-feasibility, and non-empty variant payloads), scans
active `.tex` files for forbidden tokens, and reconciles `tab_main_cross_model.tex` and the logged
Hume trace in `fig_overview.tex` within 0.5 ULP under one uniform rounding rule.

Usage:
    python -m evaluation.sync_paper_artifacts --results-dir results --paper-dir paper --verify-strict
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import re
import sys

from evaluation.acl_bootstrap_stats import save_json_atomic
from evaluation.paper_manifest_builder import build_paper_sync_manifest, format_paper_sync_report


REQUIRED_RESULT_FILES: tuple[str, ...] = (
    "qwen4_official_hnet_training.json",
    "blt_1b_official_hnet_training.json",
    "blt_7b_official_hnet_training.json",
    "qwen4_acl_suite.json",
    "blt_1b_acl_suite.json",
    "blt_7b_acl_suite.json",
    "qwen4_form_meaning_audit.json",
    "blt_1b_form_meaning_audit.json",
    "blt_7b_form_meaning_audit.json",
    "qwen4_router_vs_lexical.json",
    "qwen4_hnet_mechanistic.json",
    "blt_1b_hnet_mechanistic.json",
    "blt_7b_hnet_mechanistic.json",
)

QWEN38_RESULT_FILES: tuple[str, ...] = (
    "qwen38_nf4_parity.json",
    "qwen38_official_hnet_training.json",
    "qwen38_acl_suite.json",
    "qwen38_form_meaning_audit.json",
    "qwen38_router_vs_lexical.json",
    "qwen38_hnet_mechanistic.json",
)

FORBIDDEN_TEX_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("todocell", re.compile(r"\\todocell\b")),
    ("MOCK-TODO", re.compile(r"MOCK-TODO")),
    ("FIXTURE-DO-NOT-SHIP", re.compile(r"FIXTURE-DO-NOT-SHIP")),
    ("TODO", re.compile(r"\bTODO\b")),
    ("NaN", re.compile(r"\bNaN\b")),
    ("Holm", re.compile(r"\bHolm(?:--|-|\s)?(?:Bonferroni)?\b", re.IGNORECASE)),
)

_TEX_WRAPPER_RE = re.compile(r"\\(?:best|secondbest|textbf|textit|underline|emph)\{([^{}]*)\}")
_TEX_DELTA_RE = re.compile(r"\\(?:dg|dr|dz)\{[^{}]*\}")
_TEX_RULE_RE = re.compile(r"\\rule(?:\[[^\]]*\])?\{[^{}]*\}\{[^{}]*\}")
_TEX_SUP_RE = re.compile(r"\$\^\{?[^{}$]+\}?\$")
_HUME_ROW_RE = re.compile(
    r"^\s*(\d+)/([A-Za-z]+)/[^/]+/([01])/([0-9]+\.[0-9]+)/",
    re.MULTILINE,
)


def fmt_num(val: float, decimals: int = 3) -> str:
    """
    Format a finite scalar with uniform IEEE rounding and no negative-zero sign.
    """
    assert math.isfinite(val), f"non-finite scalar: {val!r}"
    rounded = round(float(val), decimals)
    if rounded == 0.0:
        rounded = 0.0
    return f"{rounded:.{decimals}f}"


def fmt_pct(val: float, decimals: int = 1) -> str:
    """
    Format a `[0, 1]` proportion as a percentage string with uniform rounding.
    """
    return fmt_num(100.0 * float(val), decimals=decimals)


def fmt_signed_delta(val_a: float, val_b: float, decimals: int = 2, is_pct: bool = False) -> str:
    """
    Format signed difference `val_a - val_b` computed before rounding.
    """
    diff = (100.0 if is_pct else 1.0) * (float(val_a) - float(val_b))
    rounded = round(diff, decimals)
    if rounded == 0.0:
        rounded = 0.0
    sign = "+" if rounded >= 0.0 else "-"
    return f"{sign}{abs(rounded):.{decimals}f}"


def check_ulp_match(displayed: str, raw_val: float, is_pct: bool = False) -> tuple[bool, float]:
    """
    Verify that a formatted numeric string matches `raw_val` within `<= 0.5` ULP of displayed precision.
    """
    cleaned = displayed.strip().lstrip("+").replace(",", "")
    parsed = float(cleaned)
    decimals = len(cleaned.split(".", 1)[1]) if "." in cleaned else 0
    expected = (100.0 if is_pct else 1.0) * float(raw_val)
    tol = 0.5 * (10.0 ** (-decimals)) + 1e-9
    err = abs(parsed - expected)
    return err <= tol, err


def find_nonfinite_paths(obj: object, prefix: str = "") -> list[str]:
    """
    Recursively collect JSON key paths holding `NaN` or `Inf` floating-point values.
    """
    bad: list[str] = []
    if isinstance(obj, float):
        if not math.isfinite(obj):
            bad.append(f"{prefix}={obj!r}")
    elif isinstance(obj, dict):
        for key, val in obj.items():
            path = f"{prefix}.{key}" if prefix else str(key)
            bad.extend(find_nonfinite_paths(val, path))
    elif isinstance(obj, list):
        for idx, val in enumerate(obj):
            bad.extend(find_nonfinite_paths(val, f"{prefix}[{idx}]"))
    return bad


def _collect_runtime_envs(data: dict) -> list[dict]:
    """
    Collect top-level and per-pass `runtime_env` dictionaries from one result artifact.
    """
    envs: list[dict] = []
    if isinstance(data.get("runtime_env"), dict):
        envs.append(data["runtime_env"])
    passes = data.get("passes")
    if isinstance(passes, dict):
        for pdata in passes.values():
            if isinstance(pdata, dict) and isinstance(pdata.get("runtime_env"), dict):
                envs.append(pdata["runtime_env"])
    return envs


def _has_smoke_flag(data: dict) -> bool:
    """
    Return True when any top-level or per-pass metadata block marks the artifact as a smoke run.
    """
    for key in ("resume_stamp", "manifests", "dataset_manifests"):
        block = data.get(key)
        if isinstance(block, dict) and block.get("smoke") is True:
            return True
    passes = data.get("passes")
    if isinstance(passes, dict):
        for pdata in passes.values():
            if isinstance(pdata, dict):
                rs = pdata.get("resume_stamp")
                if isinstance(rs, dict) and rs.get("smoke") is True:
                    return True
    return False


def _audit_artifact_semantics(fname: str, data: dict) -> list[str]:
    """
    Verify BF16 runtime metadata, absence of smoke flags, non-empty payloads, and BRM rate feasibility.
    """
    errs: list[str] = []
    envs = _collect_runtime_envs(data)
    if not envs:
        errs.append(f"{fname}: missing runtime_env metadata")
    elif any(env.get("bf16_supported") is not True for env in envs):
        errs.append(f"{fname}: runtime_env.bf16_supported is not True (refusing non-BF16 artifact)")
    if _has_smoke_flag(data):
        errs.append(f"{fname}: smoke artifact detected (smoke=True)")

    if fname.endswith("_official_hnet_training.json"):
        ts = data.get("training_summary")
        if not isinstance(ts, dict) or not ts:
            errs.append(f"{fname}: empty training_summary")
        else:
            for vname, stats in ts.items():
                if vname.startswith("brm_") and (not isinstance(stats, dict) or stats.get("rate_feasible") is not True):
                    errs.append(f"{fname}: learned variant '{vname}' failed rate_feasible check")
    elif fname.endswith("_hnet_mechanistic.json"):
        variants = data.get("variants")
        learned = [k for k in (variants or {}) if k.startswith("brm_")]
        if not isinstance(variants, dict) or len(learned) < 3:
            errs.append(f"{fname}: expected >=3 learned BRM variants in mechanistic output, got {len(learned)}")
        else:
            for vname in learned:
                en_pg = (variants[vname].get("fineweb_en") or {}).get("pregate_suppression")
                if isinstance(en_pg, dict):
                    ratio = en_pg.get("carried_to_boundary_ratio")
                    if not isinstance(ratio, (int, float)) or not math.isfinite(float(ratio)):
                        errs.append(f"{fname}: learned variant '{vname}' has undefined carried_to_boundary_ratio")
    elif fname.endswith("_form_meaning_audit.json") and not (data.get("modes") or {}):
        errs.append(f"{fname}: empty form-meaning modes")
    elif fname.endswith("_acl_suite.json") and not _shared_modes(data):
        errs.append(f"{fname}: empty Pass-A shared modes")
    elif fname.endswith("_nf4_parity.json") and data.get("passed") is not True:
        errs.append(f"{fname}: Q38-0 NF4 parity gate did not pass")
    return errs


def audit_results_json_tree(
    results_dir: Path,
    required_files: tuple[str, ...] = REQUIRED_RESULT_FILES,
) -> tuple[dict[str, dict], list[str]]:
    """
    Load all required result JSON files and report missing files, non-finite values, or metadata violations.
    """
    loaded: dict[str, dict] = {}
    errors: list[str] = []
    for fname in required_files:
        fpath = results_dir / fname
        if not fpath.is_file():
            errors.append(f"missing required result artifact: {fpath}")
            continue
        data = json.loads(fpath.read_text(encoding="utf-8"))
        bad_vals = find_nonfinite_paths(data)
        if bad_vals:
            sample = ", ".join(bad_vals[:5])
            errors.append(f"{fpath.name}: {len(bad_vals)} non-finite value(s) ({sample})")
        errors.extend(_audit_artifact_semantics(fname, data))
        loaded[fname] = data
    return loaded, errors


def _strip_tex_comments(text: str) -> str:
    """
    Remove unescaped LaTeX `%` line comments while preserving literal `\\%` percentages.
    """
    out_lines: list[str] = []
    for line in text.splitlines():
        cleaned = re.sub(r"(?<!\\)%.*$", "", line)
        out_lines.append(cleaned)
    return "\n".join(out_lines)


def audit_paper_tex_hygiene(paper_dir: Path) -> list[str]:
    """
    Scan all active `.tex` files under `paper_dir` for forbidden placeholders, `NaN`, and `Holm`.
    """
    errors: list[str] = []
    for tex_path in sorted(paper_dir.rglob("*.tex")):
        rel = tex_path.relative_to(paper_dir)
        if any(part.startswith(".") for part in rel.parts):
            continue
        text = _strip_tex_comments(tex_path.read_text(encoding="utf-8"))
        for line_no, line in enumerate(text.splitlines(), start=1):
            for tag, pat in FORBIDDEN_TEX_PATTERNS:
                if pat.search(line):
                    errors.append(f"{rel}:{line_no}: forbidden token '{tag}' in '{line.strip()[:80]}'")
    return errors


def _clean_tex_cell(cell: str) -> str:
    """
    Strip LaTeX formatting macros and delta annotations from a single table cell.
    """
    s = cell.replace(r"\refrow", "")
    s = _TEX_RULE_RE.sub("", s)
    s = _TEX_DELTA_RE.sub("", s)
    s = _TEX_SUP_RE.sub("", s)
    prev = None
    while prev != s:
        prev = s
        s = _TEX_WRAPPER_RE.sub(r"\1", s)
    s = s.replace(r"\brm", "BRM").replace(r"\%", "%").replace(r"\,", "").replace("$", "").replace("{", "").replace("}", "")
    return re.sub(r"\s+", " ", s).strip()


def parse_tex_table_rows(tex_path: Path) -> list[list[str]]:
    """
    Extract cleaned data rows (`&`-separated cells ending in `\\\\`) from a LaTeX table file.
    """
    text = _strip_tex_comments(tex_path.read_text(encoding="utf-8"))
    rows: list[list[str]] = []
    for raw_line in text.splitlines():
        line = raw_line.strip()
        if "&" not in line or r"\\" not in line:
            continue
        if any(line.startswith(cmd) for cmd in (r"\multicolumn", r"\cmidrule", r"\toprule", r"\midrule", r"\bottomrule")):
            continue
        body = line.split(r"\\", 1)[0]
        cells = [_clean_tex_cell(c) for c in body.split("&")]
        if cells and cells[0] and not cells[0].startswith("Mode") and "Mode" not in cells[0]:
            rows.append(cells)
    return rows


def _shared_modes(suite_json: dict) -> dict[str, dict]:
    """
    Return the shared-pass mode dictionary from either merged (`passes.shared`) or flat suite JSON.
    """
    if "passes" in suite_json and "shared" in suite_json["passes"]:
        return dict(suite_json["passes"]["shared"].get("modes", {}))
    return dict(suite_json.get("modes", {}))


def _extract_shared_row(mode_entry: dict) -> dict[str, float]:
    """
    Extract canonical standardized core-suite metrics from one Pass-A mode record.
    """
    doms = mode_entry.get("domains", {})
    hs = mode_entry.get("hellaswag", {})
    noisy_keys = [k for k in ("antspeak", "drop", "randomcase", "repeat", "uppercase") if k in hs]
    hs_noisy = float(sum(hs[k]["accuracy"] for k in noisy_keys) / len(noisy_keys)) if noisy_keys else math.nan
    blimp = mode_entry.get("blimp", {})
    eq_key = "accuracy_equal_tok_and_byte" if "accuracy_equal_tok_and_byte" in blimp else "accuracy_equal_byte"
    eq_val = blimp.get(eq_key)
    return {
        "en_rate": float(doms["fineweb_en"]["realized_lookup_rate"]),
        "en_bpb": float(doms["fineweb_en"]["bpb"]),
        "zh_bpb": float(doms["fw2_cmn_Hani"]["bpb"]),
        "tr_bpb": float(doms["fw2_tur_Latn"]["bpb"]),
        "ar_bpb": float(doms["fw2_arb_Arab"]["bpb"]),
        "hi_bpb": float(doms["fw2_hin_Deva"]["bpb"]),
        "code_bpb": float(doms["python_code"]["bpb"]),
        "math_bpb": float(doms["math_gsm8k"]["bpb"]),
        "hs_clean": float(hs["clean"]["accuracy"]),
        "hs_noisy": hs_noisy,
        "arc_c": float(mode_entry["arc_challenge"]["accuracy"]),
        "xw_zh": float(mode_entry["xwinograd_zh"]["accuracy_clean_483"]),
        "blimp": float(blimp["accuracy_all"]),
        "blimp_eq": float(eq_val) if eq_val is not None else math.nan,
    }


def _extract_hume_trace(rvl_json: dict) -> list[dict[str, object]]:
    """
    Extract the logged 7-word David Hume routing trace (`phil_hume_custom`) from `router_vs_lexical`.
    """
    for trace in rvl_json.get("candidate_traces", []):
        if trace.get("id") == "phil_hume_custom":
            return list(trace.get("tokens", []))
    return []


def extract_paper_metrics(loaded: dict[str, dict]) -> dict[str, object]:
    """
    Extract canonical normalized summary tables and traces from loaded raw `results/*.json` artifacts.
    """
    summary: dict[str, object] = {"shared": {}, "hume_trace": []}
    suite_map = (
        ("blt_1b", "blt_1b_acl_suite.json"),
        ("blt_7b", "blt_7b_acl_suite.json"),
        ("qwen4", "qwen4_acl_suite.json"),
        ("qwen38", "qwen38_acl_suite.json"),
    )
    for model_key, fname in suite_map:
        if fname not in loaded:
            continue
        modes_out: dict[str, dict[str, float]] = {}
        for mname, mdata in _shared_modes(loaded[fname]).items():
            if "domains" in mdata and "fineweb_en" in mdata["domains"]:
                modes_out[mname] = _extract_shared_row(mdata)
        summary["shared"][model_key] = modes_out

    if "qwen4_router_vs_lexical.json" in loaded:
        summary["hume_trace"] = _extract_hume_trace(loaded["qwen4_router_vs_lexical.json"])
    return summary


def verify_hume_trace_in_figures(paper_dir: Path, hume_tokens: list[dict[str, object]]) -> list[str]:
    """
    Verify that the 7-word Hume `$p_t$` track in `fig_overview.tex` matches logged `phil_hume_custom` within 0.5 ULP.
    """
    errors: list[str] = []
    if not hume_tokens:
        return ["hume_trace: missing 'phil_hume_custom' trace in qwen4_router_vs_lexical.json"]
    fig_path = paper_dir / "figures" / "fig_overview.tex"
    if not fig_path.is_file():
        return [f"missing figure file: {fig_path}"]
    matches = _HUME_ROW_RE.findall(fig_path.read_text(encoding="utf-8"))
    if len(matches) != len(hume_tokens):
        return [f"fig_overview.tex: found {len(matches)} Hume token tracks, expected {len(hume_tokens)}"]
    for (_, word, is_b_str, p_str), logged in zip(matches, hume_tokens):
        logged_word = str(logged["token"]).strip()
        if word != logged_word:
            errors.append(f"fig_overview.tex: Hume word {word!r} != logged {logged_word!r}")
        ok, err = check_ulp_match(p_str, float(logged["brm_n4_int4_p"]), is_pct=False)
        if not ok:
            errors.append(
                f"fig_overview.tex: Hume '{word}' p_t={p_str} != logged {float(logged['brm_n4_int4_p']):.4f} (err={err:.4f})",
            )
        if int(is_b_str) != int(bool(logged["brm_n4_int4_b"])):
            errors.append(
                f"fig_overview.tex: Hume '{word}' boundary={is_b_str} != logged {int(bool(logged['brm_n4_int4_b']))}",
            )
    return errors


_MAIN_TABLE_SPECS: tuple[tuple[str, str, str], ...] = (
    ("blt_1b", "Dense lookup (reference)", "on"),
    ("blt_1b", "Table off (0%, lower bound)", "off"),
    ("blt_1b", "Uniform 4-bit (storage)", "int4_all"),
    ("blt_1b", "Uniform 2-bit (storage)", "int2_all"),
    ("blt_1b", "Periodic stride 50% + 4-bit", "stride_n2_ffill_int4"),
    ("blt_1b", "BRM (N=2, multi.) + 4-bit", "brm_n2_multi_int4"),
    ("blt_1b", "BRM (N=2, multi.) + 2-bit", "brm_n2_multi_int2"),
    ("blt_1b", "Periodic stride 25% + 4-bit", "stride_n4_ffill_int4"),
    ("blt_1b", "BRM (N=4, multi.) + 4-bit", "brm_n4_multi_int4"),
    ("blt_7b", "Dense lookup (reference)", "on"),
    ("blt_7b", "Table off (0%, lower bound)", "off"),
    ("blt_7b", "Uniform 4-bit (storage)", "int4_all"),
    ("blt_7b", "Uniform 2-bit (storage)", "int2_all"),
    ("blt_7b", "Periodic stride 50% + 4-bit", "stride_n2_ffill_int4"),
    ("blt_7b", "BRM (N=2, multi.) + 4-bit", "brm_n2_multi_int4"),
    ("blt_7b", "BRM (N=4, multi.) + 4-bit", "brm_n4_multi_int4"),
    ("qwen4", "Dense lookup (reference)", "on"),
    ("qwen4", "Table off (0%, lower bound)", "off"),
    ("qwen4", "Uniform 4-bit (storage)", "int4_all"),
    ("qwen4", "Uniform 2-bit (storage)", "int2_all"),
    ("qwen4", "Periodic stride 50% + 4-bit", "fixed_stride_n2_engram_int4"),
    ("qwen4", "BRM (N=2, Pre-Gate) + 4-bit", "brm_n2_int4"),
    ("qwen4", "Periodic stride 25% (adapted) + 4-bit", "fixed_stride_n4_engram_int4"),
    ("qwen4", "BRM (N=4, Pre-Gate) + 4-bit", "brm_n4_int4"),
    ("qwen4", "BRM (N=4, Pre-Gate) + 2-bit", "brm_n4_int2"),
)

_MAIN_COL_MAP: tuple[tuple[int, str, bool], ...] = (
    (2, "en_rate", False),
    (3, "en_bpb", False),
    (4, "zh_bpb", False),
    (5, "code_bpb", False),
    (6, "hs_clean", True),
    (7, "arc_c", True),
    (8, "xw_zh", True),
    (9, "blimp", True),
)


def _split_main_table_by_model(tex_path: Path) -> dict[str, dict[str, list[str]]]:
    """
    Parse `tab_main_cross_model.tex` into `{model_key: {row_label: cells}}` by section headers.
    """
    text = _strip_tex_comments(tex_path.read_text(encoding="utf-8"))
    cur_model = ""
    by_model: dict[str, dict[str, list[str]]] = {"blt_1b": {}, "blt_7b": {}, "qwen4": {}, "qwen38": {}}
    for raw_line in text.splitlines():
        line = raw_line.strip()
        if "Meta BLT-1B" in line or "BLT-1B" in line and r"\multicolumn" in line:
            cur_model = "blt_1b"
        elif "Meta BLT-7B" in line or "BLT-7B" in line and r"\multicolumn" in line:
            cur_model = "blt_7b"
        elif "Qwen4-35B-A3B" in line:
            cur_model = "qwen4"
        elif "Qwen3.8" in line:
            cur_model = "qwen38"
        elif cur_model and "&" in line and r"\\" in line and not line.startswith(r"\multicolumn"):
            cells = [_clean_tex_cell(c) for c in line.split(r"\\", 1)[0].split("&")]
            if cells and cells[0]:
                by_model[cur_model][cells[0]] = cells
    return by_model


def verify_main_cross_model_table(paper_dir: Path, shared_metrics: dict[str, dict]) -> list[str]:
    """
    Reconcile every cell of `tab_main_cross_model.tex` against raw Pass-A JSON metrics within 0.5 ULP.
    """
    tex_path = paper_dir / "tables" / "tab_main_cross_model.tex"
    if not tex_path.is_file():
        return [f"missing table file: {tex_path}"]
    parsed = _split_main_table_by_model(tex_path)
    errors: list[str] = []
    for model_key, row_label, mode_key in _MAIN_TABLE_SPECS:
        row = parsed.get(model_key, {}).get(row_label)
        if row is None:
            errors.append(f"tab_main_cross_model.tex: missing row ({model_key}, {row_label!r})")
            continue
        raw = shared_metrics.get(model_key, {}).get(mode_key)
        if raw is None:
            errors.append(f"results JSON missing shared mode ({model_key}, {mode_key!r})")
            continue
        for col_idx, metric_key, is_pct in _MAIN_COL_MAP:
            cell = row[col_idx] if col_idx < len(row) else ""
            if not re.match(r"^[+-]?\d+(?:\.\d+)?$", cell):
                errors.append(f"tab_main_cross_model.tex [{model_key}/{row_label}/{metric_key}]: non-numeric cell {cell!r}")
                continue
            ok, err = check_ulp_match(cell, raw[metric_key], is_pct=is_pct)
            if not ok:
                exp = fmt_pct(raw[metric_key], 1) if is_pct else fmt_num(raw[metric_key], 3)
                errors.append(
                    f"tab_main_cross_model.tex [{model_key}/{row_label}/{metric_key}]: cell={cell} != raw={exp} (err={err:.4f})",
                )
    return errors


def run_strict_audit(
    results_dir: Path,
    paper_dir: Path,
    include_qwen38: bool = False,
) -> tuple[dict[str, object], list[str]]:
    """
    Execute all JSON integrity, LaTeX hygiene, Hume trace, and table ULP checks.
    """
    req = REQUIRED_RESULT_FILES + (QWEN38_RESULT_FILES if include_qwen38 else ())
    loaded, errors = audit_results_json_tree(results_dir, required_files=req)
    errors.extend(audit_paper_tex_hygiene(paper_dir))
    summary = extract_paper_metrics(loaded)
    errors.extend(verify_hume_trace_in_figures(paper_dir, list(summary["hume_trace"])))
    errors.extend(verify_main_cross_model_table(paper_dir, dict(summary["shared"])))
    return summary, errors


def parse_args() -> argparse.Namespace:
    """
    Parse CLI flags for deterministic manuscript artifact extraction and strict verification.
    """
    parser = argparse.ArgumentParser(description="Extract and strictly audit ACL 2027 manuscript metrics against results/*.json.")
    parser.add_argument("--results-dir", type=Path, default=Path("results"))
    parser.add_argument("--paper-dir", type=Path, default=Path("paper"))
    parser.add_argument("--archived-bigram-dir", type=Path, default=None)
    parser.add_argument("--export-summary", type=Path, default=None)
    parser.add_argument("--export-manifest", type=Path, default=None)
    parser.add_argument("--export-report", type=Path, default=None)
    parser.add_argument("--include-qwen38", action="store_true")
    parser.add_argument("--verify-strict", action="store_true")
    return parser.parse_args()


def _load_optional_bigram_archive(archive_dir: Path | None) -> dict[str, dict]:
    """
    Load archived `k=0` bigram BLT training JSONs when provided for Table A1 config-diff reporting.
    """
    if archive_dir is None or not archive_dir.is_dir():
        return {}
    out: dict[str, dict] = {}
    for slug in ("blt_1b", "blt_7b"):
        cand = archive_dir / f"{slug}_official_hnet_training.json"
        if cand.is_file():
            out[cand.name] = json.loads(cand.read_text(encoding="utf-8"))
    return out


def main() -> None:
    """
    Run manuscript artifact extraction, optional manifest/report export, and strict pre-submission verification.
    """
    args = parse_args()
    req = REQUIRED_RESULT_FILES + (QWEN38_RESULT_FILES if args.include_qwen38 else ())
    loaded, errors = audit_results_json_tree(args.results_dir, required_files=req)
    errors.extend(audit_paper_tex_hygiene(args.paper_dir))
    summary = extract_paper_metrics(loaded)
    errors.extend(verify_hume_trace_in_figures(args.paper_dir, list(summary["hume_trace"])))
    errors.extend(verify_main_cross_model_table(args.paper_dir, dict(summary["shared"])))

    if args.export_summary is not None:
        save_json_atomic(args.export_summary, summary)
        print(f"[sync-paper] Exported metric summary to {args.export_summary}", flush=True)
    if args.export_manifest is not None or args.export_report is not None:
        manifest = build_paper_sync_manifest(loaded, archived_bigram=_load_optional_bigram_archive(args.archived_bigram_dir))
        if args.export_manifest is not None:
            save_json_atomic(args.export_manifest, manifest)
            print(f"[sync-paper] Exported manifest to {args.export_manifest}", flush=True)
        if args.export_report is not None:
            args.export_report.parent.mkdir(parents=True, exist_ok=True)
            args.export_report.write_text(format_paper_sync_report(manifest), encoding="utf-8")
            print(f"[sync-paper] Exported report to {args.export_report}", flush=True)

    if errors:
        print(f"[sync-paper] Found {len(errors)} audit discrepancy(ies):", flush=True)
        for msg in errors:
            print(f"  - {msg}", flush=True)
        if args.verify_strict:
            sys.exit(1)
    else:
        print("[sync-paper] ALL STRICT MANUSCRIPT & JSON CHECKS PASSED (0 errors).", flush=True)


if __name__ == "__main__":
    main()
