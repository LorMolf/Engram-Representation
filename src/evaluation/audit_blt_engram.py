"""
Byte-level 6-order hashed n-gram Engram audit for official Meta `facebook/blt-1b` & `facebook/blt-7b`.

Uses verbatim upstream `third_party/blt` and hooks `model.encoder_hash_tok_embedding`
(6 byte n-gram hash tables, n=3..8, 3.07B-3.84B params) via `BLTByteHashEngramController`:
1. 16 strictly causal routing, dechunking (`zero`/`ffill`/`ema`), and quantization (`INT4`/`INT2`)
   modes across 4 domains (`fineweb_en`, `chinese_zh`, `python_code`, `math_gsm8k`) + `popqa`.
2. Cumulative n-gram order ablation (n<=3 .. n<=8) across English, Chinese (3 bytes/char), & Code.
3. Downstream `acc_norm` on HellaSwag Clean, Noisy HellaSwag (`drop` & `antspeak`), ARC-Challenge,
   and XWinograd-ZH.
4. Byte-level boundary clustering and live CPU-to-GPU sparse gather wall-clock latency.

Usage:
    python -m evaluation.audit_blt_engram \
        --model-id facebook/blt-1b \
        --data-dir .cache/data \
        --out-dir .cache/runs/blt_1b_engram
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from evaluation.audit_qwen4_engram import compute_hnet_cosine_boundary_score
from evaluation.audit_qwen4_reviewer_suite import load_multidomain_and_downstream
from evaluation.engram_adapters import BLTByteHashEngramController
from evaluation.qwen4_router_ops import ModeSpec


def patch_lengths_to_start_mask(patch_lengths: torch.Tensor, seq_len: int) -> torch.Tensor:
    """
    Convert BLT `patch_lengths` `[B, P]` into a strictly causal boolean byte-start mask `[B, T]`.
    """
    bsz = patch_lengths.shape[0]
    mask = torch.zeros((bsz, seq_len), device=patch_lengths.device, dtype=torch.bool)
    mask[:, 0] = True
    starts = patch_lengths.cumsum(dim=-1)
    for row in range(bsz):
        pos = starts[row]
        valid = pos[(pos > 0) & (pos < seq_len)]
        mask[row, valid] = True
    return mask


def load_blt_model(model_id: str, entropy_repo: str | None, device: torch.device):
    """
    Load official Meta BLT, bundled entropy patcher, and byte tokenizer via verbatim `third_party/blt`.
    """
    os.environ["BLT_ALLOW_MISSING_FLEX_ATTENTION"] = "1"
    blt_root = Path(__file__).resolve().parents[2] / "third_party" / "blt"
    if str(blt_root) not in sys.path:
        sys.path.insert(0, str(blt_root))

    import bytelatent.base_transformer as bt
    import bytelatent.distributed  # noqa: F401
    import bytelatent.model.latent_transformer as lt
    from huggingface_hub import snapshot_download
    from safetensors import safe_open
    from torch.nn.attention.flex_attention import flex_attention
    from bytelatent.args import TrainArgs
    from bytelatent.entropy_model import load_entropy_model
    from bytelatent.model.blt import ByteLatentTransformer, ByteLatentTransformerArgs
    from bytelatent.transformer import LMTransformer

    bt.flex_attention_comp = flex_attention
    lt.flex_attention_comp = flex_attention

    use_dtype = torch.bfloat16 if (device.type == "cuda" and torch.cuda.get_device_capability()[0] >= 8) else torch.float16
    if device.type != "cuda":
        use_dtype = torch.float32

    local_dir = Path(model_id) if Path(model_id).is_dir() else Path(snapshot_download(model_id))
    train_args = TrainArgs(**json.loads((local_dir / "train_args.json").read_text(encoding="utf-8")))
    tokenizer = train_args.data.tokenizer_args.build()
    patcher = train_args.data.patcher_args.build()

    bundled_ent = local_dir / "entropy_model"
    if (bundled_ent / "consolidated.pth").is_file():
        ent_model, _ = load_entropy_model(str(bundled_ent), str(bundled_ent / "consolidated.pth"), device=str(device))
        torch.set_default_dtype(torch.float32)
    else:
        assert entropy_repo is not None, "entropy_repo required when bundled entropy_model is absent"
        ent_model = LMTransformer.from_pretrained(entropy_repo)
    patcher.realtime_patching = True
    patcher.entropy_model = ent_model.to(device=device, dtype=use_dtype).eval()

    blt_args = ByteLatentTransformerArgs(**json.loads((local_dir / "config.json").read_text(encoding="utf-8"))["args"])
    with torch.device("meta"):
        model = ByteLatentTransformer(blt_args)
    sd = {}
    with safe_open(str(local_dir / "model.safetensors"), framework="pt", device="cpu") as f:
        for k in f.keys():
            t = f.get_tensor(k)
            sd[k] = t.to(device=device, dtype=use_dtype) if t.is_floating_point() else t.to(device=device)
    model.load_state_dict(sd, strict=True, assign=True)
    del sd
    for mod in model.modules():
        if any(b.device.type == "meta" for b in mod.buffers(recurse=False)):
            mod.to_empty(device=device)
            if hasattr(mod, "reset_parameters"):
                mod.reset_parameters()
    return model.eval(), tokenizer, patcher


def _encode_byte_batch(tokenizer, texts: list[str], max_bytes: int, device: torch.device) -> tuple[torch.Tensor, torch.Tensor, int]:
    """
    Encode UTF-8 texts into EOS-padded BLT byte-token tensors (valid IDs in [0, 260)) and byte count.
    """
    seqs = [tokenizer.encode(t, add_bos=True, add_eos=False)[:max_bytes] for t in texts]
    max_len = max(len(s) for s in seqs)
    fill_id = int(tokenizer.eos_id)
    tokens = torch.full((len(seqs), max_len), fill_id, dtype=torch.long, device=device)
    valid = torch.zeros((len(seqs), max_len), dtype=torch.bool, device=device)
    tot_bytes = 0
    for i, s in enumerate(seqs):
        tokens[i, : len(s)] = torch.tensor(s, dtype=torch.long, device=device)
        valid[i, : len(s)] = True
        tot_bytes += max(len(s) - 1, 0)
    return tokens, valid, tot_bytes


def _prepare_blt_context(model, patcher, controller: BLTByteHashEngramController, tokens: torch.Tensor) -> torch.Tensor:
    """
    Compute BLT entropy patch_lengths and populate controller byte IDs, patch mask, and H-Net scores.
    """
    patch_lengths, _ = patcher.patch(tokens, include_next_token=True)
    controller.current_byte_ids = tokens
    controller.current_patch_mask = patch_lengths_to_start_mask(patch_lengths, tokens.shape[1])
    with torch.no_grad():
        raw_emb = model.local_encoder.tok_embeddings(tokens)
        controller.current_boundary_scores = compute_hnet_cosine_boundary_score(raw_emb)
    return patch_lengths


def eval_blt_bpb_stream(
    model,
    tokenizer,
    patcher,
    controller: BLTByteHashEngramController,
    texts: list[str],
    spec: ModeSpec,
    batch_size: int,
    max_bytes: int = 384,
) -> dict:
    """
    Compute exact UTF-8 Bits-Per-Byte and realized byte-lookup rate on official Meta BLT.
    """
    controller.spec = spec
    controller.reset_stats()
    dev = next(model.parameters()).device
    tot_nats, tot_bytes = 0.0, 0

    for start in range(0, len(texts), batch_size):
        tokens, valid, b_cnt = _encode_byte_batch(tokenizer, texts[start : start + batch_size], max_bytes, dev)
        patch_lengths = _prepare_blt_context(model, patcher, controller, tokens)
        with torch.no_grad():
            logits = model(tokens, patch_lengths=patch_lengths)
        targets = tokens[:, 1:]
        v_pred = valid[:, 1:]
        for i in range(tokens.shape[0]):
            m = v_pred[i]
            if m.any():
                tot_nats += float(F.cross_entropy(logits[i, :-1][m].float(), targets[i][m], reduction="sum").item())
        tot_bytes += b_cnt

    return {
        "bpb": (tot_nats / math.log(2.0)) / max(tot_bytes, 1),
        "utf8_bytes": tot_bytes,
        "realized_lookup_rate": controller.realized_lookup_rate(),
    }


def eval_blt_popqa_bpb(
    model,
    tokenizer,
    patcher,
    controller: BLTByteHashEngramController,
    popqa_rows: list[dict],
    spec: ModeSpec,
    batch_size: int,
) -> dict:
    """
    Score gold-answer UTF-8 BPB on PopQA stratified into rare vs. popular halves for BLT.
    """
    controller.spec = spec
    controller.reset_stats()
    dev = next(model.parameters()).device
    texts, p_lens, spops = [], [], []
    for row in popqa_rows:
        ans = json.loads(row["possible_answers"]) if isinstance(row["possible_answers"], str) else row["possible_answers"]
        prompt = f"Question: {row['question']}\nAnswer:"
        texts.append(f"{prompt} {ans[0]}")
        p_lens.append(len(tokenizer.encode(prompt, add_bos=True, add_eos=False)))
        spops.append(int(row["s_pop"]))

    per_bpb = []
    for start in range(0, len(texts), batch_size):
        chunk, pl_c = texts[start : start + batch_size], p_lens[start : start + batch_size]
        tokens, valid, _ = _encode_byte_batch(tokenizer, chunk, 384, dev)
        patch_lengths = _prepare_blt_context(model, patcher, controller, tokens)
        with torch.no_grad():
            logits = model(tokens, patch_lengths=patch_lengths)
        for i in range(len(chunk)):
            m = valid[i, 1:].clone()
            m[: max(pl_c[i] - 1, 0)] = False
            if m.any():
                loss_sum = float(F.cross_entropy(logits[i, :-1][m].float(), tokens[i, 1:][m], reduction="sum").item())
                per_bpb.append((loss_sum / math.log(2.0)) / int(m.sum().item()))
            else:
                per_bpb.append(float("nan"))

    arr, sp = np.array(per_bpb, dtype=np.float64), np.array(spops, dtype=np.float64)
    med = float(np.median(sp))
    return {
        "all_bpb": float(np.nanmean(arr)),
        "rare_bpb": float(np.nanmean(arr[sp <= med])),
        "popular_bpb": float(np.nanmean(arr[sp > med])),
        "realized_lookup_rate": controller.realized_lookup_rate(),
    }


def eval_blt_mc_acc(
    model,
    tokenizer,
    patcher,
    controller: BLTByteHashEngramController,
    rows: list[dict],
    spec: ModeSpec,
    ctx_key: str = "ctx_clean",
    pert_key: str | None = None,
) -> float:
    """
    Evaluate batched byte-normalized multiple-choice `acc_norm` on Clean/Noisy HellaSwag or ARC.
    """
    controller.spec = spec
    controller.reset_stats()
    dev = next(model.parameters()).device
    correct = 0
    for row in rows:
        ctx = row["perturbations"][pert_key] if pert_key is not None else row[ctx_key]
        p_len = len(tokenizer.encode(ctx, add_bos=True, add_eos=False))
        fulls = [f"{ctx} {end}" for end in row["endings"]]
        tokens, valid, _ = _encode_byte_batch(tokenizer, fulls, 512, dev)
        patch_lengths = _prepare_blt_context(model, patcher, controller, tokens)
        with torch.no_grad():
            logits = model(tokens, patch_lengths=patch_lengths)
        scores = []
        for i in range(len(fulls)):
            m = valid[i, 1:].clone()
            m[: max(p_len - 1, 0)] = False
            if not m.any():
                m = valid[i, 1:]
            loss_sum = float(F.cross_entropy(logits[i, :-1][m].float(), tokens[i, 1:][m], reduction="sum").item())
            scores.append((loss_sum / math.log(2.0)) / max(int(m.sum().item()), 1))
        correct += int(int(np.argmin(scores)) == int(row["label"]))
    return correct / max(len(rows), 1)


def eval_blt_xwinograd_zh(model, tokenizer, patcher, controller: BLTByteHashEngramController, rows: list[dict], spec: ModeSpec) -> float:
    """
    Evaluate XWinograd-ZH pairwise accuracy using byte-normalized sequence BPB on BLT.
    """
    controller.spec = spec
    controller.reset_stats()
    dev = next(model.parameters()).device
    correct = 0
    for row in rows:
        tokens, valid, _ = _encode_byte_batch(tokenizer, row["sentences"], 384, dev)
        patch_lengths = _prepare_blt_context(model, patcher, controller, tokens)
        with torch.no_grad():
            logits = model(tokens, patch_lengths=patch_lengths)
        scores = []
        for i in range(2):
            m = valid[i, 1:]
            loss_sum = float(F.cross_entropy(logits[i, :-1][m].float(), tokens[i, 1:][m], reduction="sum").item())
            scores.append((loss_sum / math.log(2.0)) / max(int(m.sum().item()), 1))
        correct += int(int(np.argmin(scores)) == int(row["label"]))
    return correct / max(len(rows), 1)


class _OrderMaskHook:
    """
    Temporarily zeros byte n-gram tables beyond `max_idx` for cumulative order ablation (n=3..8).
    """

    def __init__(self, orig_fn, enabled: bool) -> None:
        self.orig_fn = orig_fn
        self.enabled = enabled

    def __call__(self, hash_ids: torch.Tensor) -> torch.Tensor:
        out = self.orig_fn(hash_ids)
        return out if self.enabled else torch.zeros_like(out)


def eval_cumulative_ngram_orders(model, tokenizer, patcher, controller: BLTByteHashEngramController, data: dict, batch_size: int) -> dict:
    """
    Measure cumulative byte n-gram order contribution (n<=3 through n<=8) across EN, ZH, and Code.
    """
    orders = list(model.encoder_hash_byte_group_size)
    saved = [tbl.forward for tbl in controller.tables]
    out = {}
    for k in range(len(orders) + 1):
        label = "none" if k == 0 else f"n_le_{orders[k - 1]}"
        for idx, tbl in enumerate(controller.tables):
            tbl.forward = _OrderMaskHook(saved[idx], idx < k)
        row = {}
        for d_name in ("fineweb_en", "chinese_zh", "python_code"):
            row[d_name] = eval_blt_bpb_stream(model, tokenizer, patcher, controller, data["domains"][d_name][:32], ModeSpec("on"), batch_size)["bpb"]
        out[label] = row
        print(f"[blt] Order {label:8s} | EN={row['fineweb_en']:.4f} | ZH={row['chinese_zh']:.4f} | CODE={row['python_code']:.4f}", flush=True)
    for idx, tbl in enumerate(controller.tables):
        tbl.forward = saved[idx]
    return out


def benchmark_blt_cpu_gather(vocab_size: int = 500002, dim: int = 1024, num_tables: int = 6, batch_bytes: int = 2048, repeats: int = 20) -> list[dict]:
    """
    Measure real wall-clock CPU gather + PCIe transfer latency for 6-order BLT byte hash tables
    (simulating CPU-offloaded 3.07B BF16 tables across 100%, 50%, 25%, and 12.5% byte rates).
    """
    cpu_tbl = torch.empty((vocab_size, dim), dtype=torch.bfloat16)
    cpu_tbl.normal_(0.0, 0.02)
    idx_full = torch.randint(0, vocab_size, (batch_bytes,))
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    results = []
    for rate in (1.0, 0.5, 0.25, 0.125):
        k = max(1, int(round(batch_bytes * rate)))
        sel = idx_full[:k].contiguous()
        for _ in range(3):
            _ = cpu_tbl[sel].to(dev)
        if dev.type == "cuda":
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        for _ in range(repeats):
            for _ in range(num_tables):
                _ = cpu_tbl[sel].to(dev)
        if dev.type == "cuda":
            torch.cuda.synchronize()
        ms = (time.perf_counter() - t0) * 1000.0 / repeats
        bytes_bf16 = k * num_tables * dim * 2
        results.append({
            "lookup_rate": float(rate),
            "queried_bytes": int(k),
            "total_bytes": int(batch_bytes),
            "cpu_gather_pcie_ms": float(ms),
            "bf16_kb_per_utf8_byte": float((bytes_bf16 / 1024.0) / batch_bytes),
        })
    return results


def build_blt_mode_specs(tau_25: float) -> list[ModeSpec]:
    """
    Construct the 16 byte-level Engram routing, dechunking, and quantization modes for BLT.
    """
    return [
        ModeSpec("on", "all", "zero", 8, 0.0, 1.0),
        ModeSpec("int4_all", "all", "zero", 4, 0.0, 1.0),
        ModeSpec("int2_all", "all", "zero", 2, 0.0, 1.0),
        ModeSpec("blt_patch_zero", "blt_patch", "zero", 8, 0.0, 0.20),
        ModeSpec("blt_patch_ffill", "blt_patch", "ffill", 8, 0.0, 0.20),
        ModeSpec("blt_patch_ema", "blt_patch", "ema", 8, 0.0, 0.20),
        ModeSpec("blt_patch_ema_int4", "blt_patch", "ema", 4, 0.0, 0.20),
        ModeSpec("spacebyte_zero", "spacebyte", "zero", 8, 0.0, 0.20),
        ModeSpec("spacebyte_ffill", "spacebyte", "ffill", 8, 0.0, 0.20),
        ModeSpec("spacebyte_ema_int4", "spacebyte", "ema", 4, 0.0, 0.20),
        ModeSpec("hnet_zero_25", "hnet_zero", "zero", 8, tau_25, 0.25),
        ModeSpec("hnet_zero_ffill_25", "hnet_zero", "ffill", 8, tau_25, 0.25),
        ModeSpec("hnet_zero_ema_25_int4", "hnet_zero", "ema", 4, tau_25, 0.25),
        ModeSpec("fixed_stride_ffill_25", "fixed_stride", "ffill", 8, 0.0, 0.25),
        ModeSpec("random_causal_ffill_25", "random_causal", "ffill", 8, 0.0, 0.25),
        ModeSpec("off", "off", "zero", 8, 0.0, 0.0),
    ]


def parse_args() -> argparse.Namespace:
    """
    Parse shared CLI arguments for Meta BLT 6-order byte hash n-gram evaluation.
    """
    parser = argparse.ArgumentParser(description="Audit official Meta BLT byte hash n-gram tables.")
    parser.add_argument("--model-id", default="facebook/blt-1b")
    parser.add_argument("--entropy-repo", default="facebook/blt-entropy")
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--max-mc", type=int, default=100)
    parser.add_argument("--max-popqa", type=int, default=128)
    parser.add_argument("--batch-size", type=int, default=4)
    return parser.parse_args()


def _run_blt_downstream(model, tokenizer, patcher, controller: BLTByteHashEngramController, data: dict, spec_map: dict[str, ModeSpec]) -> dict:
    """
    Run 5 downstream benchmarks across 8 key byte-level Engram routing/compression conditions.
    """
    ds_names = ("on", "int4_all", "blt_patch_zero", "blt_patch_ema_int4", "spacebyte_ema_int4", "hnet_zero_ema_25_int4", "fixed_stride_ffill_25", "off")
    out = {}
    for m in ds_names:
        t0 = time.time()
        hs_c = eval_blt_mc_acc(model, tokenizer, patcher, controller, data["noisy_hellaswag"], spec_map[m], "ctx_clean")
        r_hsc = controller.realized_lookup_rate()
        hs_d = eval_blt_mc_acc(model, tokenizer, patcher, controller, data["noisy_hellaswag"], spec_map[m], "ctx_clean", "drop")
        r_hsd = controller.realized_lookup_rate()
        hs_a = eval_blt_mc_acc(model, tokenizer, patcher, controller, data["noisy_hellaswag"], spec_map[m], "ctx_clean", "antspeak")
        r_hsa = controller.realized_lookup_rate()
        arc = eval_blt_mc_acc(model, tokenizer, patcher, controller, data["arc_challenge"], spec_map[m], "ctx")
        r_arc = controller.realized_lookup_rate()
        xw = eval_blt_xwinograd_zh(model, tokenizer, patcher, controller, data["xwinograd_zh"], spec_map[m])
        r_xw = controller.realized_lookup_rate()
        out[m] = {
            "hellaswag_clean": hs_c,
            "noisy_hs_drop": hs_d,
            "noisy_hs_antspeak": hs_a,
            "arc_challenge": arc,
            "xwinograd_zh": xw,
            "mean_5task_acc": float(np.mean([hs_c, hs_d, hs_a, arc, xw])),
            "mean_5task_lookup_rate": float(np.mean([r_hsc, r_hsd, r_hsa, r_arc, r_xw])),
            "lookup_rate_by_task": {
                "hellaswag_clean": r_hsc,
                "noisy_hs_drop": r_hsd,
                "noisy_hs_antspeak": r_hsa,
                "arc_challenge": r_arc,
                "xwinograd_zh": r_xw,
            },
        }
        print(f"[blt] DS {m:22s} | mean={out[m]['mean_5task_acc']:.3f} | HS={hs_c:.3f} | Drop={hs_d:.3f} | Ant={hs_a:.3f} | ARC={arc:.3f} | ZH={xw:.3f} | {time.time()-t0:.1f}s", flush=True)
    return out


def main() -> None:
    """
    Load official Meta BLT, calibrate H-Net byte threshold, and execute full 6-order Engram audit.
    """
    args = parse_args()
    t0 = time.time()
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, tokenizer, patcher = load_blt_model(args.model_id, args.entropy_repo, dev)
    controller = BLTByteHashEngramController(model, byte_offset=int(getattr(tokenizer, "offsetting_special_char", 4)))
    data = load_multidomain_and_downstream(args.data_dir, args.max_mc, args.max_popqa)

    cal_scores = []
    for start in range(0, 32, args.batch_size):
        tokens, valid, _ = _encode_byte_batch(tokenizer, data["fw_cal"][start : start + args.batch_size], 384, dev)
        _prepare_blt_context(model, patcher, controller, tokens)
        cal_scores.append(controller.current_boundary_scores[:, 1:][valid[:, 1:]].float().cpu().numpy())
    tau_25 = float(np.quantile(np.concatenate(cal_scores), 0.75))
    specs = build_blt_mode_specs(tau_25)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    out_path = args.out_dir / "blt_engram_audit.json"
    domain_bpb = {d: {} for d in data["domains"]}
    popqa_bpb = {}
    for spec in specs:
        for d_name, d_texts in data["domains"].items():
            cap = 64 if d_name == "fineweb_en" else 32
            domain_bpb[d_name][spec.name] = eval_blt_bpb_stream(model, tokenizer, patcher, controller, d_texts[:cap], spec, args.batch_size)
        popqa_bpb[spec.name] = eval_blt_popqa_bpb(model, tokenizer, patcher, controller, data["popqa"][:128], spec, args.batch_size)
        en = domain_bpb["fineweb_en"][spec.name]
        print(f"[blt] {spec.name:24s} | rate={en['realized_lookup_rate']:.3f} | EN={en['bpb']:.4f} | ZH={domain_bpb['chinese_zh'][spec.name]['bpb']:.4f} | CODE={domain_bpb['python_code'][spec.name]['bpb']:.4f} | PopQA={popqa_bpb[spec.name]['all_bpb']:.4f}", flush=True)

    payload = {
        "model_id": args.model_id,
        "tau_zero_25": tau_25,
        "byte_ngram_orders": list(model.encoder_hash_byte_group_size),
        "table_vocab_size": int(model.encoder_hash_byte_group_vocab),
        "table_dim": int(model.local_encoder.dim),
        "domain_bpb_by_mode": domain_bpb,
        "popqa_bpb_by_mode": popqa_bpb,
        "cumulative_order_ablation": eval_cumulative_ngram_orders(model, tokenizer, patcher, controller, data, args.batch_size),
        "cpu_sparse_gather_benchmark": benchmark_blt_cpu_gather(int(model.encoder_hash_byte_group_vocab), int(model.local_encoder.dim), len(controller.tables)),
    }
    out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    payload["downstream_by_mode"] = _run_blt_downstream(model, tokenizer, patcher, controller, data, {s.name: s for s in specs})
    payload["elapsed_seconds"] = time.time() - t0
    out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"[blt] Wrote complete audit to {out_path} in {time.time()-t0:.1f}s", flush=True)
    del model
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
