"""
Declarative manuscript claims checker against live `paper_sync_manifest.json` contrasts.

Reads `claims.yaml`, evaluates each registered headline claim (`expected_sign`, `ci_excludes_zero`,
or numeric threshold), triggers pre-registered fallbacks (e.g. Fig. 3a contextual repetition drop vs.
token-class enrichment), and reports total contrasts tested alongside the count with `p < 0.05`.

Usage:
    python -m evaluation.check_paper_claims \
        --manifest results/paper_sync_manifest.json \
        --claims scripts/evaluation/claims.yaml \
        --out-path results/paper_claims_report.json \
        --strict
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

import yaml

from evaluation.acl_bootstrap_stats import save_json_atomic


def _lookup_contrast(manifest: dict, contrast_id: str) -> dict | None:
    """
    Resolve a contrast payload by exact ID from `manifest["contrasts"]` or dotted path lookup.
    """
    contrasts = manifest.get("contrasts") or {}
    if contrast_id in contrasts and isinstance(contrasts[contrast_id], dict):
        return contrasts[contrast_id]

    cur: object = manifest
    for part in contrast_id.split("."):
        if isinstance(cur, dict) and part in cur:
            cur = cur[part]
        else:
            return None
    return cur if isinstance(cur, dict) else None


def evaluate_single_claim(claim: dict, manifest: dict) -> dict[str, object]:
    """
    Verify one declarative claim entry against `manifest` and return pass/fail/missing diagnostics.
    """
    cid = str(claim["id"])
    target = str(claim["contrast_id"])
    expected_sign = str(claim.get("expected_sign", "any"))
    require_ci = bool(claim.get("ci_excludes_zero", False))
    min_abs = claim.get("min_abs_delta")

    rec = _lookup_contrast(manifest, target)
    if rec is None:
        return {"id": cid, "contrast_id": target, "status": "MISSING", "reason": "contrast not in manifest"}

    delta = rec.get("delta", rec.get("diff"))
    if delta is None:
        return {"id": cid, "contrast_id": target, "status": "MISSING", "reason": "missing delta/diff scalar"}

    val = float(delta)
    ci = rec.get("ci95")
    if ci is None and "ci_low" in rec and "ci_high" in rec:
        ci = [float(rec["ci_low"]), float(rec["ci_high"])]

    p_val = rec.get("p_two_sided", rec.get("p_value"))
    reasons: list[str] = []
    if expected_sign == "positive" and val <= 0.0:
        reasons.append(f"expected positive delta, got {val:+.6f}")
    elif expected_sign == "negative" and val >= 0.0:
        reasons.append(f"expected negative delta, got {val:+.6f}")

    if require_ci:
        if not isinstance(ci, list) or len(ci) != 2:
            reasons.append("missing 95% CI")
        elif expected_sign == "positive" and float(ci[0]) <= 0.0:
            reasons.append(f"CI95 {ci} does not exclude 0 positively")
        elif expected_sign == "negative" and float(ci[1]) >= 0.0:
            reasons.append(f"CI95 {ci} does not exclude 0 negatively")
        elif float(ci[0]) <= 0.0 <= float(ci[1]):
            reasons.append(f"CI95 {ci} includes 0")

    if min_abs is not None and abs(val) < float(min_abs):
        reasons.append(f"|delta|={abs(val):.6f} < min_abs_delta={float(min_abs):.6f}")

    return {
        "id": cid,
        "contrast_id": target,
        "status": "PASS" if not reasons else "FAIL",
        "delta": val,
        "ci95": ci,
        "p_two_sided": float(p_val) if p_val is not None else None,
        "reasons": reasons,
        "fallback_group": claim.get("fallback_group"),
    }


def evaluate_claims_spec(spec: dict, manifest: dict) -> dict[str, object]:
    """
    Evaluate all registered claims, compute contrast ledger summary counts, and check pre-registered fallbacks.
    """
    claims = list(spec.get("claims") or [])
    results = [evaluate_single_claim(c, manifest) for c in claims]

    contrasts = manifest.get("contrasts") or {}
    total_contrasts = len(contrasts)
    p_lt_005 = sum(
        1
        for rec in contrasts.values()
        if isinstance(rec, dict)
        and (rec.get("p_two_sided") is not None or rec.get("p_value") is not None)
        and float(rec.get("p_two_sided", rec.get("p_value"))) < 0.05
    )

    fallbacks: dict[str, dict[str, object]] = {}
    for fb in spec.get("fallbacks") or []:
        gid = str(fb["group"])
        members = [r for r in results if r.get("fallback_group") == gid]
        any_pass = any(r["status"] == "PASS" for r in members)
        fallbacks[gid] = {
            "primary_display": fb.get("primary_display"),
            "fallback_display": fb.get("fallback_display"),
            "triggered": bool(members) and (not any_pass),
            "active_display": fb.get("primary_display") if any_pass else fb.get("fallback_display"),
        }

    n_fail = sum(1 for r in results if r["status"] == "FAIL" and not r.get("fallback_group"))
    n_missing = sum(1 for r in results if r["status"] == "MISSING")
    return {
        "n_claims": len(results),
        "n_pass": sum(1 for r in results if r["status"] == "PASS"),
        "n_fail_hard": n_fail,
        "n_missing": n_missing,
        "total_contrasts_in_manifest": total_contrasts,
        "contrasts_p_lt_005": p_lt_005,
        "fallbacks": fallbacks,
        "claims": results,
    }


def parse_args() -> argparse.Namespace:
    """
    Parse CLI arguments for declarative manuscript claim verification.
    """
    p = argparse.ArgumentParser(description="Validate declarative ACL 2027 claims against paper_sync_manifest.json.")
    p.add_argument("--manifest", type=Path, required=True)
    p.add_argument("--claims", type=Path, default=Path("scripts/evaluation/claims.yaml"))
    p.add_argument("--out-path", type=Path, default=None)
    p.add_argument("--strict", action="store_true")
    return p.parse_args()


def main() -> None:
    """
    Run declarative claims validation, optionally persist a JSON report, and exit non-zero under `--strict`.
    """
    args = parse_args()
    manifest = json.loads(args.manifest.read_text(encoding="utf-8"))
    spec = yaml.safe_load(args.claims.read_text(encoding="utf-8"))
    report = evaluate_claims_spec(spec, manifest)

    if args.out_path is not None:
        save_json_atomic(args.out_path, report)

    print(
        f"[claims] pass={report['n_pass']}/{report['n_claims']} | hard_fail={report['n_fail_hard']} "
        f"| missing={report['n_missing']} | manifest_contrasts={report['total_contrasts_in_manifest']} "
        f"(p<0.05: {report['contrasts_p_lt_005']})",
        flush=True,
    )
    if args.strict and (report["n_fail_hard"] > 0 or report["n_missing"] > 0):
        sys.exit(1)


if __name__ == "__main__":
    main()
