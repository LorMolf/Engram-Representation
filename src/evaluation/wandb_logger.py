"""
Lightweight, fault-tolerant Weights & Biases tracker for training and evaluation runs.

Activates automatically when `wandb` is installed and `WANDB_MODE != "disabled"` with either
`WANDB_API_KEY` set or `WANDB_MODE=offline`; degrades cleanly to a zero-overhead no-op in offline
unit tests or when disabled.
"""

from __future__ import annotations

import math
import os
from pathlib import Path
from typing import Any

from evaluation.acl_bootstrap_stats import model_slug_from_id


def _sanitize_scalar(val: Any) -> Any:
    """
    Convert finite numeric scalars to Python primitives and drop non-finite floats before W&B logging.
    """
    if isinstance(val, bool) or val is None or isinstance(val, str):
        return val
    if isinstance(val, (int, float)):
        fval = float(val)
        return fval if math.isfinite(fval) else None
    if hasattr(val, "item"):
        return _sanitize_scalar(val.item())
    return None


def sanitize_wandb_dict(metrics: dict[str, Any]) -> dict[str, Any]:
    """
    Filter a flat metric dictionary to finite W&B-serializable scalar entries.
    """
    out: dict[str, Any] = {}
    for key, val in metrics.items():
        clean = _sanitize_scalar(val)
        if clean is not None:
            out[str(key)] = clean
    return out


def _wandb_enabled() -> bool:
    """
    Return True when environment settings request active Weights & Biases logging.
    """
    if os.environ.get("WANDB_DISABLED", "").strip().lower() in ("1", "true", "yes"):
        return False
    mode = os.environ.get("WANDB_MODE", "").strip().lower()
    if mode == "disabled":
        return False
    return bool(os.environ.get("WANDB_API_KEY", "").strip()) or mode == "offline"


class WandbTracker:
    """
    Context-managed Weights & Biases run wrapper that never aborts GPU jobs on logging errors.
    """

    def __init__(
        self,
        stage: str,
        model_id: str,
        *,
        name: str | None = None,
        config: dict[str, Any] | None = None,
        tags: list[str] | tuple[str, ...] = (),
        enabled: bool | None = None,
    ) -> None:
        self.stage = str(stage)
        self.model_id = str(model_id)
        self.slug = model_slug_from_id(model_id)
        self.run_name = name or f"{self.slug}/{self.stage}"
        self.config = dict(config or {})
        self.tags = list(tags)
        self.enabled = _wandb_enabled() if enabled is None else bool(enabled)
        self._wandb = None
        self._run = None

    def __enter__(self) -> WandbTracker:
        if not self.enabled:
            return self
        try:
            import wandb  # noqa: PLC0415

            self._wandb = wandb
            project = os.environ.get("WANDB_PROJECT", "engram-representation").strip() or "engram-representation"
            entity = os.environ.get("WANDB_ENTITY", "").strip() or None
            group = os.environ.get("WANDB_RUN_GROUP", "").strip() or self.slug
            mode = os.environ.get("WANDB_MODE", "online").strip() or "online"
            wdir = Path(os.environ.get("WANDB_DIR", ".cache/wandb"))
            wdir.mkdir(parents=True, exist_ok=True)
            extra_tags = [t.strip() for t in os.environ.get("WANDB_TAGS", "").split(",") if t.strip()]
            all_tags = sorted(set([self.slug, self.stage, *self.tags, *extra_tags]))
            cfg = {"model_id": self.model_id, "model_slug": self.slug, "stage": self.stage, **self.config}
            self._run = wandb.init(
                project=project,
                entity=entity,
                group=group,
                name=self.run_name,
                job_type=self.stage,
                tags=all_tags,
                config=cfg,
                dir=str(wdir),
                mode=mode,
                reinit="finish_previous",
            )
        except Exception as exc:  # noqa: BLE001
            print(f"[wandb] Disabled for {self.run_name}: {type(exc).__name__}: {exc}", flush=True)
            self._run = None
        return self

    @property
    def active(self) -> bool:
        """
        Return True when an underlying W&B run is open and accepting events.
        """
        return self._run is not None

    def log(self, metrics: dict[str, Any], step: int | None = None) -> None:
        """
        Log finite scalar metrics to the active W&B run.
        """
        if self._run is None:
            return
        payload = sanitize_wandb_dict(metrics)
        if not payload:
            return
        try:
            if step is not None:
                self._run.log(payload, step=int(step))
            else:
                self._run.log(payload)
        except Exception as exc:  # noqa: BLE001
            print(f"[wandb] log warning ({self.run_name}): {type(exc).__name__}: {exc}", flush=True)

    def log_summary(self, summary: dict[str, Any]) -> None:
        """
        Record final summary scalars on the active W&B run.
        """
        if self._run is None:
            return
        for key, val in sanitize_wandb_dict(summary).items():
            try:
                self._run.summary[key] = val
            except Exception as exc:  # noqa: BLE001
                print(f"[wandb] summary warning ({self.run_name}): {type(exc).__name__}: {exc}", flush=True)

    def log_table(self, key: str, rows: list[dict[str, Any]]) -> None:
        """
        Log a list of flat row dictionaries as a structured `wandb.Table`.
        """
        if self._run is None or self._wandb is None or not rows:
            return
        cols: list[str] = []
        for row in rows:
            for col in row:
                if col not in cols:
                    cols.append(col)
        data = [[_sanitize_scalar(row.get(c)) for c in cols] for row in rows]
        try:
            self._run.log({key: self._wandb.Table(columns=cols, data=data)})
        except Exception as exc:  # noqa: BLE001
            print(f"[wandb] table warning ({self.run_name}/{key}): {type(exc).__name__}: {exc}", flush=True)

    def close(self) -> None:
        """
        Finish and flush the active W&B run if open.
        """
        if self._run is not None:
            try:
                self._run.finish()
            except Exception as exc:  # noqa: BLE001
                print(f"[wandb] finish warning ({self.run_name}): {type(exc).__name__}: {exc}", flush=True)
            finally:
                self._run = None

    def __exit__(self, exc_type, exc, tb) -> None:
        del exc_type, exc, tb
        self.close()


def _shared_pass_rows(modes: dict[str, dict]) -> list[dict[str, Any]]:
    """
    Flatten Pass-A shared evaluation modes into one-row-per-mode dicts for W&B tables.
    """
    rows: list[dict[str, Any]] = []
    for mname, m in modes.items():
        doms, hs = m.get("domains", {}), m.get("hellaswag", {})
        rows.append({
            "mode": mname,
            "en_rate": (doms.get("fineweb_en") or {}).get("realized_lookup_rate"),
            "en_bpb": (doms.get("fineweb_en") or {}).get("bpb"),
            "en_matched_bpb": (doms.get("fineweb_en") or {}).get("matched_byte_bpb"),
            "zh_bpb": (doms.get("fw2_cmn_Hani") or {}).get("bpb"),
            "code_bpb": (doms.get("python_code") or {}).get("bpb"),
            "math_bpb": (doms.get("math_gsm8k") or {}).get("bpb"),
            "hs_clean": (hs.get("clean") or {}).get("accuracy"),
            "arc_c": (m.get("arc_challenge") or {}).get("accuracy"),
            "xw_zh_483": (m.get("xwinograd_zh") or {}).get("accuracy_clean_483"),
            "blimp_all": (m.get("blimp") or {}).get("accuracy_all"),
            "elapsed_s": m.get("elapsed_seconds"),
        })
    return rows


def _axis_pass_rows(modes: dict[str, dict]) -> list[dict[str, Any]]:
    """
    Flatten Pass-B axis evaluation modes into one-row-per-mode dicts for W&B tables.
    """
    rows: list[dict[str, Any]] = []
    for mname, m in modes.items():
        rows.append({
            "mode": mname,
            "popqa_em": (m.get("popqa") or {}).get("strict_alias_em"),
            "popqa_first_line": (m.get("popqa") or {}).get("gaterq_first_line"),
            "mmlu_micro": (m.get("mmlu_redux") or {}).get("accuracy_micro"),
            "race_micro": (m.get("race_high") or {}).get("accuracy_micro"),
            "elapsed_s": m.get("elapsed_seconds"),
        })
    return rows


def log_suite_passes_to_wandb(
    model_id: str,
    completed: dict[str, dict],
    runtime_env: dict[str, Any] | None = None,
    *,
    smoke: bool = False,
) -> None:
    """
    Log completed ACL suite passes (`shared`, `axis`, `repr`, `orders`) to Weights & Biases.
    """
    cfg = {"passes": sorted(completed), "smoke": bool(smoke), **(runtime_env or {})}
    with WandbTracker(stage="eval_acl_suite", model_id=model_id, config=cfg) as wb:
        if "shared" in completed:
            rows = _shared_pass_rows(completed["shared"].get("modes", {}))
            wb.log_table("pass_shared", rows)
            for row in rows:
                wb.log_summary({f"shared/{row['mode']}/en_bpb": row["en_bpb"], f"shared/{row['mode']}/hs_clean": row["hs_clean"]})
        if "axis" in completed:
            rows = _axis_pass_rows(completed["axis"].get("modes", {}))
            wb.log_table("pass_axis", rows)
            for row in rows:
                wb.log_summary({f"axis/{row['mode']}/popqa_em": row["popqa_em"], f"axis/{row['mode']}/mmlu": row["mmlu_micro"]})
        if "repr" in completed:
            mid_k = completed["repr"].get("primary_repr_layer") or completed["repr"].get("primary_repr_stage") or "L20"
            rows = []
            for mname, m in completed["repr"].get("modes", {}).items():
                fn = (((m.get("few_nerd") or {}).get("pools") or {}).get("final") or {}).get(mid_k) or {}
                wic = ((m.get("wic") or {}).get("layers") or {}).get(mid_k) or {}
                fl = (((m.get("flores") or {}).get("pairs") or {}).get("eng_Latn__cmn_Hans") or {}).get(mid_k) or {}
                rows.append({
                    "mode": mname,
                    "layer": mid_k,
                    "fewnerd_knn1": fn.get("knn1_purity"),
                    "wic_auroc": wic.get("unsupervised_cos_auroc"),
                    "flores_zh_r1": fl.get("raw_r1_sym"),
                })
            wb.log_table("pass_repr", rows)


def log_form_meaning_to_wandb(result: dict[str, Any]) -> None:
    """
    Log form-vs-meaning audit table and Spearman summary metrics to Weights & Biases.
    """
    model_id = str(result.get("model_id", "unknown"))
    primary = str(result.get("primary_layer", "L20"))
    cfg = {"primary_layer": primary, **(result.get("runtime_env") or {})}
    with WandbTracker(stage="form_meaning_audit", model_id=model_id, config=cfg) as wb:
        bpb_tbl = (result.get("bpb_transparency") or {}).get("table") or []
        if bpb_tbl:
            wb.log_table("form_meaning_modes", bpb_tbl)
        sp = (result.get("bpb_transparency") or {}).get("spearman_vs_en_bpb") or {}
        wb.log_summary({f"spearman/{k}_rho": (v or {}).get("rho") for k, v in sp.items()})


def log_mechanistic_to_wandb(payload: dict[str, Any]) -> None:
    """
    Log mechanistic H-Net routing variant summaries to Weights & Biases.
    """
    model_id = str(payload.get("model_id", "unknown"))
    cfg = {"max_domain_docs": payload.get("max_domain_docs"), "max_popqa": payload.get("max_popqa"), **(payload.get("runtime_env") or {})}
    with WandbTracker(stage="hnet_mechanistic", model_id=model_id, config=cfg) as wb:
        rows: list[dict[str, Any]] = []
        for vname, streams in (payload.get("variants") or {}).items():
            en = streams.get("fineweb_en") or {}
            zh = streams.get("chinese_zh") or {}
            rows.append({
                "variant": vname,
                "en_rate": (en.get("chunk_lengths") or {}).get("realized_rate"),
                "zh_rate": (zh.get("chunk_lengths") or {}).get("realized_rate"),
                "gate_rho": (en.get("gate_alignment") or {}).get("spearman_rho"),
                "gate_auroc": (en.get("gate_alignment") or {}).get("auroc_top25_gate"),
                "carry_to_bound_alpha": (en.get("pregate_suppression") or {}).get("carried_to_boundary_ratio"),
                "zh_utf8_lead_enr": ((zh.get("utf8_enrichment") or {}).get("utf8_lead") or {}).get("enrichment"),
            })
        wb.log_table("mechanistic_variants", rows)


def log_router_vs_lexical_to_wandb(report: dict[str, Any]) -> None:
    """
    Log contextual-vs-lexical router disagreement and repetition drop tables to Weights & Biases.
    """
    model_id = str(report.get("model_id", "unknown"))
    cfg = {**(report.get("lexical_calibration") or {}), **(report.get("runtime_env") or {})}
    with WandbTracker(stage="router_vs_lexical", model_id=model_id, config=cfg) as wb:
        rows: list[dict[str, Any]] = []
        for sname, sdata in (report.get("streams") or {}).items():
            dis = (sdata.get("disagreement") or {}).get("brm_n4_int4") or {}
            rep = (sdata.get("repetition_content") or {}).get("brm_n4_int4") or {}
            rows.append({
                "stream": sname,
                "iou_no_stopword": (dis.get("lexical_no_stopword") or {}).get("jaccard_iou"),
                "iou_static_rarity": (dis.get("static_rarity") or {}).get("jaccard_iou"),
                "kappa_static_rarity": (dis.get("static_rarity") or {}).get("cohens_kappa"),
                "rep_delta_first_minus_repeat": rep.get("doc_delta_first_minus_repeat"),
                "rep_pos_matched_delta": (rep.get("position_matched_control") or {}).get("delta"),
            })
        wb.log_table("router_vs_lexical_streams", rows)

