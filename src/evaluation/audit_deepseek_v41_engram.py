"""
Cluster-ready dual-layer Engram + H-Net evaluation suite for official `deepseek-ai/DeepSeek-V4.1-Flash`.

Evaluates DeepSeek-V4.1-Flash's dual Engram architecture (`engram_layer_ids=[1, 14]`,
196.6B total 2-4-gram Engram parameters across two depths) across:
1. Single-layer vs. joint ablation (`on`, `layer1_off`, `layer14_off`, `both_off`) to separate
   early lexical n-gram lookup (Layer 1) from mid-depth semantic lookup (Layer 14).
2. Strictly causal H-Net routing (`hnet_zero`, `hnet_learned`), dechunking (`zero`, `ffill`, `ema`),
   and quantization (`int4`, `int2`) stacked across both Engram depths.
3. Multi-domain BPB (`fineweb_en`, `chinese_zh`, `python_code`, `math_gsm8k`, `popqa`) and
   6-benchmark downstream accuracy (`HellaSwag`, `Noisy HellaSwag`, `ARC-Challenge`, `NevIR`, `XWinograd-zh`).

Usage:
    python -m evaluation.audit_deepseek_v41_engram \
        --model-id deepseek-ai/DeepSeek-V4.1-Flash \
        --data-dir .cache/data \
        --out-dir .cache/runs/deepseek_v41_engram
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import time
from pathlib import Path

import numpy as np
import torch
from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer

from data.eval_splits import load_unified_eval_data
from evaluation.audit_qwen4_engram import accumulate_batch_bpb
from evaluation.audit_qwen4_reviewer_suite import (
    _eval_mc_acc_norm,
    score_continuations_bpb,
)
from evaluation.engram_adapters import DeepSeekV41MultiLayerEngramController, input_device
from evaluation.qwen4_router_ops import ModeSpec


def eval_deepseek_bpb(
    model,
    tokenizer,
    controller: DeepSeekV41MultiLayerEngramController,
    texts: list[str],
    spec: ModeSpec,
    batch_size: int,
    active_layers: tuple[int, ...] | None = None,
    max_length: int = 160,
) -> dict:
    """
    Compute exact UTF-8 Bits-Per-Byte and per-layer realized lookup rates on DeepSeek-V4.1.
    """
    controller.set_all_specs(spec, active_layers=active_layers)
    dev = input_device(model)
    tot_nats, tot_toks, tot_bytes = 0.0, 0, 0

    for start in range(0, len(texts), batch_size):
        chunk = texts[start : start + batch_size]
        batch = tokenizer(chunk, return_tensors="pt", padding=True, truncation=True, max_length=max_length)
        ids, mask = batch["input_ids"].to(dev), batch["attention_mask"].to(dev)
        with torch.no_grad():
            logits = model(input_ids=ids, attention_mask=mask, use_cache=False).logits
            bn, bt, bb = accumulate_batch_bpb(logits, ids, mask, tokenizer)
            tot_nats += bn
            tot_toks += bt
            tot_bytes += bb

    return {
        "bpb": (tot_nats / math.log(2.0)) / max(tot_bytes, 1),
        "nll_nats_per_tok": tot_nats / max(tot_toks, 1),
        "pred_tokens": tot_toks,
        "utf8_bytes": tot_bytes,
        "layer_lookup_rates": {str(k): v for k, v in controller.realized_lookup_rates().items()},
        "realized_lookup_rate": controller.mean_lookup_rate(),
    }


def eval_deepseek_downstream(
    model,
    tokenizer,
    controller: DeepSeekV41MultiLayerEngramController,
    data: dict,
    spec: ModeSpec,
    batch_size: int,
    active_layers: tuple[int, ...] | None = None,
) -> dict[str, float]:
    """
    Evaluate 6 standard downstream benchmarks (`acc_norm` / pairwise acc) on DeepSeek-V4.1.
    """
    controller.set_all_specs(spec, active_layers=active_layers)
    hs_clean = _eval_mc_acc_norm(model, tokenizer, data["noisy_hellaswag"], "ctx_clean", batch_size)
    hs_drop = _eval_mc_acc_norm(model, tokenizer, data["noisy_hellaswag"], "ctx_clean", batch_size, pert_key="drop")
    hs_ant = _eval_mc_acc_norm(model, tokenizer, data["noisy_hellaswag"], "ctx_clean", batch_size, pert_key="antspeak")
    arc_acc = _eval_mc_acc_norm(model, tokenizer, data["arc_challenge"], "ctx", batch_size)

    xw_p = ["" for r in data["xwinograd_zh"] for _ in r["sentences"]]
    xw_c = [s for r in data["xwinograd_zh"] for s in r["sentences"]]
    xw_s = score_continuations_bpb(model, tokenizer, xw_p, xw_c, batch_size)
    xw_acc = sum(int(int(np.argmin(xw_s[2 * i : 2 * i + 2])) == r["label"]) for i, r in enumerate(data["xwinograd_zh"])) / max(len(data["xwinograd_zh"]), 1)

    nev_p, nev_c = [], []
    for r in data["nevir"]:
        nev_p.extend([f"Document: {r['doc1'][:400]}\nQuery:", f"Document: {r['doc2'][:400]}\nQuery:"])
        nev_c.extend([r["q1"], r["q1"]])
        nev_p.extend([f"Document: {r['doc2'][:400]}\nQuery:", f"Document: {r['doc1'][:400]}\nQuery:"])
        nev_c.extend([r["q2"], r["q2"]])
    nev_s = score_continuations_bpb(model, tokenizer, nev_p, nev_c, batch_size)
    nev_acc = sum(int((nev_s[4 * i] < nev_s[4 * i + 1]) and (nev_s[4 * i + 2] < nev_s[4 * i + 3])) for i in range(len(data["nevir"]))) / max(len(data["nevir"]), 1)

    return {
        "hellaswag_clean": hs_clean,
        "noisy_hs_drop": hs_drop,
        "noisy_hs_antspeak": hs_ant,
        "arc_challenge": arc_acc,
        "xwinograd_zh": xw_acc,
        "nevir_pairwise": nev_acc,
        "mean_6task_acc": float(np.mean([hs_clean, hs_drop, hs_ant, arc_acc, xw_acc, nev_acc])),
        "realized_lookup_rate": controller.mean_lookup_rate(),
    }


def calibrate_deepseek_thresholds(
    model,
    tokenizer,
    controller: DeepSeekV41MultiLayerEngramController,
    cal_texts: list[str],
    batch_size: int,
) -> tuple[dict[int, dict[str, float]], list[tuple[str, ModeSpec, tuple[int, ...] | None]]]:
    """
    Calibrate per-layer zero-shot H-Net thresholds and build the dual-layer DeepSeek mode table.
    """
    controller.set_all_specs(ModeSpec("on"))
    controller.record = True
    dev = input_device(model)
    for start in range(0, len(cal_texts), batch_size):
        chunk = cal_texts[start : start + batch_size]
        batch = tokenizer(chunk, return_tensors="pt", padding=True, truncation=True, max_length=160)
        with torch.no_grad():
            model(input_ids=batch["input_ids"].to(dev), attention_mask=batch["attention_mask"].to(dev), use_cache=False)
    controller.record = False

    cal_summary = {}
    taus_50, taus_25 = [], []
    for lid in controller.layer_ids:
        p_all = np.concatenate([r["p_hnet"][:, 1:].reshape(-1) for r in controller.records[lid]])
        nr_all = np.concatenate([r["norm_ratio"][:, 1:].reshape(-1) for r in controller.records[lid]])
        t50, t25 = float(np.quantile(p_all, 0.50)), float(np.quantile(p_all, 0.75))
        taus_50.append(t50)
        taus_25.append(t25)
        cal_summary[lid] = {
            "tau_zero_50": t50,
            "tau_zero_25": t25,
            "norm_ratio_mean": float(nr_all.mean()),
            "pearson_p_vs_norm": float(np.corrcoef(p_all, nr_all)[0, 1]),
        }

    t50_m, t25_m = float(np.mean(taus_50)), float(np.mean(taus_25))
    l0 = controller.layer_ids[0]
    modes: list[tuple[str, ModeSpec, tuple[int, ...] | None]] = [
        ("on", ModeSpec("on", "all", "zero", 8), None),
        (f"layer{l0}_only_off", ModeSpec(f"layer{l0}_only_off", "off", "zero", 8), (l0,)),
        ("both_off", ModeSpec("both_off", "off", "zero", 8), None),
        ("int4_all", ModeSpec("int4_all", "all", "zero", 4), None),
        ("int2_all", ModeSpec("int2_all", "all", "zero", 2), None),
        ("hnet_zero_50", ModeSpec("hnet_zero_50", "hnet_zero", "zero", 8, t50_m, 0.50), None),
        ("hnet_zero_ema_50_int4", ModeSpec("hnet_zero_ema_50_int4", "hnet_zero", "ema", 4, t50_m, 0.50), None),
        ("hnet_zero_25", ModeSpec("hnet_zero_25", "hnet_zero", "zero", 8, t25_m, 0.25), None),
        ("hnet_zero_ffill_25", ModeSpec("hnet_zero_ffill_25", "hnet_zero", "ffill", 8, t25_m, 0.25), None),
        ("hnet_zero_ema_25_int4", ModeSpec("hnet_zero_ema_25_int4", "hnet_zero", "ema", 4, t25_m, 0.25), None),
        ("fixed_stride_ffill_25", ModeSpec("fixed_stride_ffill_25", "fixed_stride", "ffill", 8, 0.0, 0.25), None),
        ("random_causal_ffill_25", ModeSpec("random_causal_ffill_25", "random_causal", "ffill", 8, 0.0, 0.25), None),
    ]
    if len(controller.layer_ids) > 1:
        l1 = controller.layer_ids[1]
        modes.insert(2, (f"layer{l1}_only_off", ModeSpec(f"layer{l1}_only_off", "off", "zero", 8), (l1,)))
    return cal_summary, modes


def parse_args() -> argparse.Namespace:
    """
    Parse shared CLI arguments for DeepSeek-V4.1-Flash dual-layer Engram evaluation.
    """
    parser = argparse.ArgumentParser(description="Audit official DeepSeek-V4.1-Flash dual-layer Engram tables.")
    parser.add_argument("--model-id", default="deepseek-ai/DeepSeek-V4.1-Flash")
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--device-map", default="auto")
    parser.add_argument("--max-mc", type=int, default=160)
    parser.add_argument("--max-popqa", type=int, default=240)
    parser.add_argument("--batch-size", type=int, default=8)
    return parser.parse_args()


def main() -> None:
    """
    Load official DeepSeek-V4.1-Flash across cluster GPUs and run dual-layer Engram audits.
    """
    args = parse_args()
    t0 = time.time()
    cfg = AutoConfig.from_pretrained(args.model_id, trust_remote_code=True)
    engram_ids = tuple(int(x) for x in getattr(cfg, "engram_layer_ids", [1, 14]))
    tokenizer = AutoTokenizer.from_pretrained(args.model_id, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    model = AutoModelForCausalLM.from_pretrained(
        args.model_id,
        device_map=args.device_map,
        low_cpu_mem_usage=True,
        trust_remote_code=True,
    )
    model.eval()
    controller = DeepSeekV41MultiLayerEngramController(model, layer_ids=engram_ids)
    data = load_unified_eval_data(args.data_dir, max_popqa=args.max_popqa, max_mc=args.max_mc, max_hellaswag=args.max_mc)

    cal_summary, modes = calibrate_deepseek_thresholds(model, tokenizer, controller, data["fw_cal"][:64], args.batch_size)
    domain_bpb = {d: {} for d in data["domains"]}
    for name, spec, act in modes:
        for d_name, d_texts in data["domains"].items():
            cap = 64 if d_name == "fineweb_en" else 32
            domain_bpb[d_name][name] = eval_deepseek_bpb(model, tokenizer, controller, d_texts[:cap], spec, args.batch_size, act)
        en = domain_bpb["fineweb_en"][name]
        print(f"[ds-v41] {name:24s} | rate={en['realized_lookup_rate']:.3f} | EN={en['bpb']:.4f} | ZH={domain_bpb['chinese_zh'][name]['bpb']:.4f} | CODE={domain_bpb['python_code'][name]['bpb']:.4f}", flush=True)

    ds_targets = {"on", "both_off", "int4_all", "hnet_zero_ema_50_int4", "hnet_zero_ema_25_int4", "fixed_stride_ffill_25"}
    downstream = {
        name: eval_deepseek_downstream(model, tokenizer, controller, data, spec, args.batch_size, act)
        for name, spec, act in modes
        if name in ds_targets or name.endswith("_only_off")
    }

    args.out_dir.mkdir(parents=True, exist_ok=True)
    out_path = args.out_dir / "deepseek_v41_engram_audit.json"
    out_path.write_text(json.dumps({
        "model_id": args.model_id,
        "engram_layer_ids": list(controller.layer_ids),
        "calibration": {str(k): v for k, v in cal_summary.items()},
        "domain_bpb_by_mode": domain_bpb,
        "downstream_by_mode": downstream,
        "elapsed_seconds": time.time() - t0,
    }, indent=2), encoding="utf-8")
    print(f"[ds-v41] Wrote {out_path} in {time.time()-t0:.1f}s", flush=True)

    del model
    gc.collect()
    torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
