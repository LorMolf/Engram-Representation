"""
Byte-level 6-order hashed n-gram Engram audit for official Meta `facebook/blt-1b` & `facebook/blt-7b`.

Uses verbatim upstream `third_party/blt` and hooks `model.encoder_hash_tok_embedding`
(6 byte n-gram hash tables, n=3..8, 3.07B-3.84B params) via `BLTByteHashEngramController`:
1. 11 strictly causal routing, order-pruning, dechunking (`zero`/`ffill`), and quantization
   (`INT4`/`INT2`) modes across 4 domains (`fineweb_en`, `chinese_zh`, `python_code`, `math_gsm8k`),
   `popqa`, and all 6 downstream tasks (`HellaSwag Clean`, `Noisy HellaSwag Drop/AntSpeak`,
   `ARC-Challenge`, `XWinograd-ZH`, `NevIR`).
2. Cumulative n-gram order ablation (`none`, `n<=3` .. `n<=8`) across English, Chinese, and Code.
3. Live CPU-to-GPU sparse gather wall-clock latency across 100%, 50%, 25%, and 12.5% lookup rates.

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
import torch.nn as nn
import torch.nn.functional as F

from data.eval_splits import (
    DEFAULT_DOMAIN_DOCS,
    DEFAULT_HELLASWAG_ROWS,
    DEFAULT_MC_ROWS,
    DEFAULT_POPQA_ROWS,
    DEFAULT_XWINOGRAD_ROWS,
    load_unified_eval_data,
)
from evaluation.acl_bootstrap_stats import (
    collect_runtime_env_metadata,
    model_slug_from_id,
    save_json_atomic,
    validate_or_init_resume_state,
)
from evaluation.audit_qwen4_engram import compute_hnet_cosine_boundary_score
from evaluation.engram_adapters import (
    BLTByteHashEngramController,
    BLT_MIN_ENCODER_ROPE_BYTES,
    BLT_MIN_GLOBAL_ROPE_PATCHES,
    ensure_blt_rope_capacity,
)
from evaluation.qwen4_router_ops import ModeSpec


# Unified UTF-8 byte sequence cap applied across all BLT domain, PopQA, and downstream evaluations.
BLT_EVAL_MAX_BYTES = 512

# Explicit downstream keys aggregated into 5-task and 6-task averages.
BLT_FIVE_TASK_KEYS = (
    "hellaswag_clean",
    "noisy_hs_drop",
    "noisy_hs_antspeak",
    "arc_challenge",
    "xwinograd_zh",
)
BLT_SIX_TASK_KEYS = BLT_FIVE_TASK_KEYS + ("nevir_pairwise",)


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


# Safetensors integer/bool element byte widths for header-only size estimation.
_SAFETENSOR_NONFLOAT_BYTES = {
    "I64": 8,
    "U64": 8,
    "I32": 4,
    "U32": 4,
    "I16": 2,
    "U16": 2,
    "I8": 1,
    "U8": 1,
    "BOOL": 1,
}

# Offload BLT Layer-0 byte hash tables to CPU when total BF16 model bytes exceed 60% of GPU VRAM.
BLT_AUTO_CPU_LUT_VRAM_FRAC = 0.60


class CPUHashEmbedding(nn.Embedding):
    """
    CPU-resident `nn.Embedding` gathering byte-hash rows on CPU and transferring results to `input.device`.
    """

    def __init__(self, num_embeddings: int, embedding_dim: int, weight: torch.Tensor) -> None:
        cpu_weight = weight.detach() if weight.device.type == "cpu" else weight.detach().to(device="cpu")
        super().__init__(num_embeddings, embedding_dim, _weight=cpu_weight, _freeze=True)

    def forward(self, input: torch.Tensor) -> torch.Tensor:
        out_dev = input.device
        idx_cpu = input.to(device="cpu", non_blocking=False)
        rows = F.embedding(
            idx_cpu,
            self.weight,
            self.padding_idx,
            self.max_norm,
            self.norm_type,
            self.scale_grad_by_freq,
            self.sparse,
        )
        return rows.to(device=out_dev, non_blocking=(out_dev.type == "cuda"))


def blt_compute_device(model: nn.Module) -> torch.device:
    """
    Return the primary compute device for a BLT model, ignoring CPU-offloaded byte-hash tables.
    """
    local_enc = getattr(model, "local_encoder", None)
    tok_emb = getattr(local_enc, "tok_embeddings", None)
    if tok_emb is not None and getattr(tok_emb, "weight", None) is not None:
        return tok_emb.weight.device
    for param in model.parameters():
        if param.device.type == "cuda":
            return param.device
    return next(model.parameters()).device


def _estimate_safetensors_weight_bytes(fh, use_dtype: torch.dtype) -> int:
    """
    Estimate total resident checkpoint bytes in `use_dtype` strictly from safetensors headers.
    """
    float_bytes = int(use_dtype.itemsize)
    total = 0
    for key in fh.keys():
        sl = fh.get_slice(key)
        n_elem = math.prod(sl.get_shape())
        dt = str(sl.get_dtype()).upper()
        elem_bytes = float_bytes if dt.startswith(("F", "BF")) else _SAFETENSOR_NONFLOAT_BYTES.get(dt, 4)
        total += int(n_elem) * elem_bytes
    return total


def _resolve_blt_lut_device(
    total_weight_bytes: int,
    device: torch.device,
    lut_device: str = "auto",
    total_vram_bytes: int | None = None,
) -> torch.device:
    """
    Resolve target device for BLT `encoder_hash_tok_embedding` tables (`auto` offloads when bytes > 0.60 * VRAM).
    """
    mode = str(lut_device).strip().lower()
    assert mode in ("auto", "cpu", "cuda"), f"unsupported lut_device={lut_device!r}; expected auto|cpu|cuda"
    if mode == "cpu":
        return torch.device("cpu")
    if mode == "cuda":
        if device.type != "cuda":
            raise ValueError(f"lut_device='cuda' requires a CUDA compute device; got {device}")
        return device
    if device.type != "cuda":
        return device

    vram = int(total_vram_bytes) if total_vram_bytes is not None else int(torch.cuda.get_device_properties(device).total_memory)
    if int(total_weight_bytes) > int(BLT_AUTO_CPU_LUT_VRAM_FRAC * vram):
        return torch.device("cpu")
    return device


def _wrap_blt_cpu_hash_embeddings(model: nn.Module) -> None:
    """
    Replace BLT `encoder_hash_tok_embedding` modules with zero-copy `CPUHashEmbedding` wrappers.
    """
    tables = getattr(model, "encoder_hash_tok_embedding", None)
    if tables is None:
        return
    for idx, tbl in enumerate(tables):
        if isinstance(tbl, CPUHashEmbedding):
            continue
        tables[idx] = CPUHashEmbedding(int(tbl.num_embeddings), int(tbl.embedding_dim), tbl.weight)


def _load_blt_safetensors_weights(
    model: nn.Module,
    ckpt_path: Path,
    device: torch.device,
    use_dtype: torch.dtype,
    lut_device: str,
) -> torch.device:
    """
    Stream BLT safetensors directly onto `device` (and `lut_dev` for Layer-0 hash tables) without peak GPU spikes.
    """
    from safetensors import safe_open  # noqa: PLC0415

    with safe_open(str(ckpt_path), framework="pt", device="cpu") as fh:
        total_bytes = _estimate_safetensors_weight_bytes(fh, use_dtype)
        lut_dev = _resolve_blt_lut_device(total_bytes, device, lut_device)
        sd = {}
        for k in fh.keys():
            t = fh.get_tensor(k)
            is_lut = k.startswith("encoder_hash_tok_embedding.")
            target_dev = lut_dev if is_lut else device
            if t.is_floating_point():
                val = t.to(device=target_dev, dtype=use_dtype)
                if is_lut and target_dev.type == "cpu" and val.data_ptr() == t.data_ptr():
                    val = val.clone()
                sd[k] = val
            else:
                sd[k] = t.to(device=target_dev)
    model.load_state_dict(sd, strict=True, assign=True)
    del sd

    if lut_dev.type == "cpu" and (device.type != "cpu" or str(lut_device).strip().lower() == "cpu"):
        _wrap_blt_cpu_hash_embeddings(model)
    for mod in model.modules():
        if isinstance(mod, CPUHashEmbedding):
            continue
        if any(b.device.type == "meta" for b in mod.buffers(recurse=False)):
            assert not list(mod.children()), f"unexpected meta buffer on non-leaf module {type(mod).__name__}"
            mod.to_empty(device=device)
            if hasattr(mod, "reset_parameters"):
                mod.reset_parameters()
    if lut_dev.type == "cpu":
        assert all(t.weight.device.type == "cpu" for t in model.encoder_hash_tok_embedding)
    print(
        f"[blt-load] weights={total_bytes / 1e9:.2f}GB | compute={device} | lut={lut_dev} (requested={lut_device})",
        flush=True,
    )
    return lut_dev


def _configure_blt_flex_attention(device: torch.device, bt, lt) -> None:
    """
    Bind compiled `flex_attention` on CUDA with raised dynamo recompile limits for variable-length BLT batches.
    """
    from torch.nn.attention.flex_attention import flex_attention  # noqa: PLC0415

    if device.type == "cuda":
        torch._dynamo.config.recompile_limit = max(int(torch._dynamo.config.recompile_limit), 128)
        torch._dynamo.config.accumulated_recompile_limit = max(int(torch._dynamo.config.accumulated_recompile_limit), 1024)
        flex_fn = torch.compile(flex_attention, dynamic=True)
    else:
        flex_fn = flex_attention
    bt.flex_attention_comp = flex_fn
    lt.flex_attention_comp = flex_fn


def load_blt_model(
    model_id: str,
    entropy_repo: str | None,
    device: torch.device,
    lut_device: str = "auto",
):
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
    from bytelatent.args import TrainArgs
    from bytelatent.entropy_model import load_entropy_model
    from bytelatent.model.blt import ByteLatentTransformer, ByteLatentTransformerArgs
    from bytelatent.transformer import LMTransformer

    _configure_blt_flex_attention(device, bt, lt)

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
    _load_blt_safetensors_weights(model, local_dir / "model.safetensors", device, use_dtype, lut_device)
    ensure_blt_rope_capacity(
        model,
        min_encoder_bytes=BLT_MIN_ENCODER_ROPE_BYTES,
        min_global_patches=BLT_MIN_GLOBAL_ROPE_PATCHES,
    )
    return model.eval(), tokenizer, patcher


def _encode_byte_batch(tokenizer, texts: list[str], max_bytes: int, device: torch.device) -> tuple[torch.Tensor, torch.Tensor, int]:
    """
    Encode UTF-8 texts into EOS-padded BLT byte-token tensors (valid IDs in `[0, 260)`) and byte count.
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


def _prepare_blt_context(
    model,
    patcher,
    controller: BLTByteHashEngramController,
    tokens: torch.Tensor,
    valid: torch.Tensor,
    compute_hnet_scores: bool = False,
) -> torch.Tensor:
    """
    Compute BLT entropy `patch_lengths` and populate controller byte IDs, valid mask, patch mask, and scores.
    """
    with torch.no_grad():
        patch_lengths, _ = patcher.patch(tokens, include_next_token=True)
        controller.current_byte_ids = tokens
        controller.current_valid_mask = valid
        controller.current_patch_mask = patch_lengths_to_start_mask(patch_lengths, tokens.shape[1])
        if compute_hnet_scores or controller.spec.router == "hnet_zero":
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
    max_bytes: int = BLT_EVAL_MAX_BYTES,
) -> dict:
    """
    Compute exact UTF-8 Bits-Per-Byte and padding-aware realized byte-lookup rate on official Meta BLT.
    """
    controller.spec = spec
    controller.reset_stats()
    dev = blt_compute_device(model)
    tot_nats, tot_bytes = 0.0, 0

    for start in range(0, len(texts), batch_size):
        tokens, valid, b_cnt = _encode_byte_batch(tokenizer, texts[start : start + batch_size], max_bytes, dev)
        patch_lengths = _prepare_blt_context(model, patcher, controller, tokens, valid)
        with torch.no_grad():
            logits = model(tokens, patch_lengths=patch_lengths)
        targets, v_pred = tokens[:, 1:], valid[:, 1:]
        for i in range(tokens.shape[0]):
            m = v_pred[i]
            if m.any():
                tot_nats += float(F.cross_entropy(logits[i, :-1][m].float(), targets[i][m], reduction="sum").item())
        tot_bytes += b_cnt

    active_tables = (
        sum(int(order <= spec.max_ngram_order) for order in controller.table_orders)
        if controller.table_orders is not None
        else len(controller.tables)
    )
    if spec.router == "off":
        active_tables = 0
    return {
        "bpb": (tot_nats / math.log(2.0)) / max(tot_bytes, 1),
        "utf8_bytes": tot_bytes,
        "realized_lookup_rate": controller.realized_lookup_rate(),
        "active_tables": active_tables,
        "total_tables": len(controller.tables),
    }


def eval_blt_popqa_bpb(
    model,
    tokenizer,
    patcher,
    controller: BLTByteHashEngramController,
    popqa_rows: list[dict],
    spec: ModeSpec,
    batch_size: int,
    max_bytes: int = BLT_EVAL_MAX_BYTES,
) -> dict:
    """
    Score gold-answer UTF-8 BPB on PopQA stratified into rare vs. popular halves for BLT.
    """
    controller.spec = spec
    controller.reset_stats()
    dev = blt_compute_device(model)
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
        tokens, valid, _ = _encode_byte_batch(tokenizer, chunk, max_bytes, dev)
        patch_lengths = _prepare_blt_context(model, patcher, controller, tokens, valid)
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


def score_blt_continuations(
    model,
    tokenizer,
    patcher,
    controller: BLTByteHashEngramController,
    prompts: list[str],
    continuations: list[str],
    spec: ModeSpec,
    batch_size: int,
    max_bytes: int = BLT_EVAL_MAX_BYTES,
) -> list[float]:
    """
    Compute length-sorted batched byte-normalized continuation BPB on official Meta BLT.
    """
    controller.spec = spec
    controller.reset_stats()
    dev = blt_compute_device(model)

    fulls = [f"{p} {c}" if p else c for p, c in zip(prompts, continuations)]
    p_lens = [len(tokenizer.encode(p, add_bos=True, add_eos=False)) if p else 1 for p in prompts]
    order = sorted(range(len(fulls)), key=lambda idx: len(fulls[idx]))
    scores = [0.0] * len(fulls)

    for start in range(0, len(order), batch_size):
        b_idx = order[start : start + batch_size]
        chunk = [fulls[j] for j in b_idx]
        pl = [p_lens[j] for j in b_idx]
        tokens, valid, _ = _encode_byte_batch(tokenizer, chunk, max_bytes, dev)
        patch_lengths = _prepare_blt_context(model, patcher, controller, tokens, valid)
        with torch.no_grad():
            logits = model(tokens, patch_lengths=patch_lengths)
        for i, orig_idx in enumerate(b_idx):
            cm = valid[i, 1:].clone()
            cm[: max(pl[i] - 1, 0)] = False
            m_use = cm if cm.any() else valid[i, 1:]
            nll = float(F.cross_entropy(logits[i, :-1][m_use].float(), tokens[i, 1:][m_use], reduction="sum").item())
            scores[orig_idx] = (nll / math.log(2.0)) / max(int(m_use.sum().item()), 1)

    return scores


def eval_blt_mc_acc(
    model,
    tokenizer,
    patcher,
    controller: BLTByteHashEngramController,
    rows: list[dict],
    spec: ModeSpec,
    batch_size: int,
    ctx_key: str = "ctx_clean",
    pert_key: str | None = None,
) -> tuple[float, float]:
    """
    Evaluate length-sorted batched byte-normalized multiple-choice `acc_norm` on HellaSwag or ARC.
    """
    prompts, conts, counts, labels = [], [], [], []
    for row in rows:
        ctx = row["perturbations"][pert_key] if pert_key is not None else row[ctx_key]
        for end in row["endings"]:
            prompts.append(ctx)
            conts.append(end)
        counts.append(len(row["endings"]))
        labels.append(int(row["label"]))

    scores = score_blt_continuations(model, tokenizer, patcher, controller, prompts, conts, spec, batch_size)
    correct, pos = 0, 0
    for cnt, gold in zip(counts, labels):
        correct += int(int(np.argmin(scores[pos : pos + cnt])) == gold)
        pos += cnt
    return correct / max(len(rows), 1), controller.realized_lookup_rate()


def eval_blt_xwinograd_zh(
    model,
    tokenizer,
    patcher,
    controller: BLTByteHashEngramController,
    rows: list[dict],
    spec: ModeSpec,
    batch_size: int,
) -> tuple[float, float]:
    """
    Evaluate batched XWinograd-ZH pairwise accuracy using byte-normalized sequence BPB on BLT.
    """
    prompts = ["" for row in rows for _ in row["sentences"]]
    conts = [sent for row in rows for sent in row["sentences"]]
    scores = score_blt_continuations(model, tokenizer, patcher, controller, prompts, conts, spec, batch_size)
    correct = sum(int(int(np.argmin(scores[2 * i : 2 * i + 2])) == int(row["label"])) for i, row in enumerate(rows))
    return correct / max(len(rows), 1), controller.realized_lookup_rate()


def eval_blt_nevir(
    model,
    tokenizer,
    patcher,
    controller: BLTByteHashEngramController,
    rows: list[dict],
    spec: ModeSpec,
    batch_size: int,
) -> tuple[float, float]:
    """
    Evaluate batched NevIR paired negation retrieval accuracy on BLT.
    """
    prompts, conts = [], []
    for row in rows:
        prompts.extend([f"Document: {row['doc1'][:300]}\nQuery:", f"Document: {row['doc2'][:300]}\nQuery:"])
        conts.extend([row["q1"], row["q1"]])
        prompts.extend([f"Document: {row['doc2'][:300]}\nQuery:", f"Document: {row['doc1'][:300]}\nQuery:"])
        conts.extend([row["q2"], row["q2"]])
    scores = score_blt_continuations(model, tokenizer, patcher, controller, prompts, conts, spec, batch_size)
    correct = sum(
        int((scores[4 * i] < scores[4 * i + 1]) and (scores[4 * i + 2] < scores[4 * i + 3]))
        for i in range(len(rows))
    )
    return correct / max(len(rows), 1), controller.realized_lookup_rate()


def eval_blt_downstream_mode(
    model,
    tokenizer,
    patcher,
    controller: BLTByteHashEngramController,
    data: dict,
    spec: ModeSpec,
    batch_size: int,
) -> dict:
    """
    Evaluate all 6 downstream tasks for one BLT routing/quantization/order-pruning condition.
    """
    hs_c, r_hsc = eval_blt_mc_acc(model, tokenizer, patcher, controller, data["noisy_hellaswag"], spec, batch_size, "ctx_clean")
    hs_d, r_hsd = eval_blt_mc_acc(model, tokenizer, patcher, controller, data["noisy_hellaswag"], spec, batch_size, "ctx_clean", "drop")
    hs_a, r_hsa = eval_blt_mc_acc(model, tokenizer, patcher, controller, data["noisy_hellaswag"], spec, batch_size, "ctx_clean", "antspeak")
    arc, r_arc = eval_blt_mc_acc(model, tokenizer, patcher, controller, data["arc_challenge"], spec, batch_size, "ctx")
    xw, r_xw = eval_blt_xwinograd_zh(model, tokenizer, patcher, controller, data["xwinograd_zh"], spec, batch_size)
    nev, r_nev = eval_blt_nevir(model, tokenizer, patcher, controller, data["nevir"], spec, batch_size)

    scores = {
        "hellaswag_clean": hs_c,
        "noisy_hs_drop": hs_d,
        "noisy_hs_antspeak": hs_a,
        "arc_challenge": arc,
        "xwinograd_zh": xw,
        "nevir_pairwise": nev,
    }
    rates = {
        "hellaswag_clean": r_hsc,
        "noisy_hs_drop": r_hsd,
        "noisy_hs_antspeak": r_hsa,
        "arc_challenge": r_arc,
        "xwinograd_zh": r_xw,
        "nevir_pairwise": r_nev,
    }
    return {
        **scores,
        "mean_5task_acc": float(np.mean([scores[k] for k in BLT_FIVE_TASK_KEYS])),
        "mean_6task_acc": float(np.mean([scores[k] for k in BLT_SIX_TASK_KEYS])),
        "mean_6task_lookup_rate": float(np.mean([rates[k] for k in BLT_SIX_TASK_KEYS])),
        "lookup_rate_by_task": rates,
    }


def eval_cumulative_ngram_orders(
    model,
    tokenizer,
    patcher,
    controller: BLTByteHashEngramController,
    data: dict,
    batch_size: int,
) -> dict:
    """
    Measure cumulative byte n-gram order contribution (`none`, `n<=3` .. `n<=8`) across EN, ZH, and Code.
    """
    orders = sorted({int(order) for order in model.encoder_hash_byte_group_size})
    specs = (
        [ModeSpec("none", "off", "zero", 8, 0.0, 0.0, max_ngram_order=0)]
        + [ModeSpec(f"n_le_{order}", "all", "zero", 8, 0.0, 1.0, max_ngram_order=order) for order in orders]
        + [ModeSpec(f"loo_without_n_{order}", "all", "zero", 8, 0.0, 1.0, max_ngram_order=max(orders), excluded_ngram_order=order) for order in orders]
    )
    out = {}
    for spec in specs:
        row = {}
        for d_name in ("fineweb_en", "chinese_zh", "python_code"):
            row[d_name] = eval_blt_bpb_stream(
                model,
                tokenizer,
                patcher,
                controller,
                data["domains"][d_name],
                spec,
                batch_size,
            )["bpb"]
        out[spec.name] = row
        print(
            f"[blt] Order {spec.name:8s} | EN={row['fineweb_en']:.4f} | "
            f"ZH={row['chinese_zh']:.4f} | CODE={row['python_code']:.4f}",
            flush=True,
        )
    return out


def benchmark_blt_cpu_gather(
    vocab_size: int = 500002,
    dim: int = 1024,
    num_tables: int = 6,
    batch_bytes: int = 2048,
    repeats: int = 20,
) -> list[dict]:
    """
    Measure real wall-clock CPU gather + PCIe transfer latency for 6-order BLT byte hash tables
    across 100%, 50%, 25%, and 12.5% byte lookup rates.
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
    Construct the 11 unified byte-level Engram routing, order-pruning, and quantization modes for BLT.
    """
    return [
        ModeSpec("on", "all", "zero", 8, 0.0, 1.0, max_ngram_order=8),
        ModeSpec("int4_all", "all", "zero", 4, 0.0, 1.0, max_ngram_order=8),
        ModeSpec("int2_all", "all", "zero", 2, 0.0, 1.0, max_ngram_order=8),
        ModeSpec("orders_n6_int4", "all", "zero", 4, 0.0, 1.0, max_ngram_order=6),
        ModeSpec("fixed_stride_n2_ffill_int4", "fixed_stride", "ffill", 4, 0.0, 0.50, max_ngram_order=8),
        ModeSpec("fixed_stride_n4_ffill_int4", "fixed_stride", "ffill", 4, 0.0, 0.25, max_ngram_order=8),
        ModeSpec("spacebyte_ffill_int4", "spacebyte", "ffill", 4, 0.0, 0.20, max_ngram_order=8),
        ModeSpec("blt_patch_zero", "blt_patch", "zero", 8, 0.0, 0.20, max_ngram_order=8),
        ModeSpec("blt_patch_ffill_int4", "blt_patch", "ffill", 4, 0.0, 0.20, max_ngram_order=8),
        ModeSpec("hnet_zero_ffill_25_int4", "hnet_zero", "ffill", 4, tau_25, 0.25, max_ngram_order=8),
        ModeSpec("off", "off", "zero", 8, 0.0, 0.0, max_ngram_order=8),
    ]


def resolve_blt_audit_out_dir(model_id: str, out_dir: str | Path) -> Path:
    """
    Resolve a model-scoped BLT audit directory when `--out-dir auto` is requested.
    """
    if str(out_dir).strip().lower() == "auto":
        return Path(".cache/runs") / f"{model_slug_from_id(model_id)}_engram"
    return Path(out_dir)


def parse_args() -> argparse.Namespace:
    """
    Parse shared CLI arguments for Meta BLT 6-order byte hash n-gram evaluation.
    """
    parser = argparse.ArgumentParser(description="Audit official Meta BLT byte hash n-gram tables.")
    parser.add_argument("--model-id", default="facebook/blt-1b")
    parser.add_argument("--entropy-repo", default="facebook/blt-entropy")
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--out-dir", default="auto")
    parser.add_argument("--max-domain-docs", type=int, default=DEFAULT_DOMAIN_DOCS)
    parser.add_argument("--max-popqa", type=int, default=DEFAULT_POPQA_ROWS)
    parser.add_argument("--max-mc", type=int, default=DEFAULT_MC_ROWS)
    parser.add_argument("--max-hellaswag", type=int, default=DEFAULT_HELLASWAG_ROWS)
    parser.add_argument("--max-xwinograd", type=int, default=DEFAULT_XWINOGRAD_ROWS)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--lut-device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument("--resume", choices=("yes", "no"), default="yes")
    parser.add_argument("--output", default="")
    args = parser.parse_args()
    args.out_dir = resolve_blt_audit_out_dir(args.model_id, args.out_dir)
    return args


def _save_audit_payload(out_path: Path, payload: dict, t0: float) -> None:
    """
    Persist progressive BLT audit JSON atomically after each completed mode or diagnostic block.
    """
    payload["elapsed_seconds"] = time.time() - t0
    save_json_atomic(out_path, payload)
    from evaluation.train_hnet_engram import mirror_output_dir  # noqa: PLC0415

    mirror_output_dir(out_path.parent)


def _calibrate_blt_hnet_threshold(
    model,
    tokenizer,
    patcher,
    controller: BLTByteHashEngramController,
    fw_cal: list[str],
    batch_size: int,
    dev: torch.device,
) -> float:
    """
    Calibrate the zero-shot H-Net cosine boundary threshold (`q=0.75`) on disjoint FineWeb-Edu docs.
    """
    cal_scores = []
    for start in range(0, min(64, len(fw_cal)), batch_size):
        tokens, valid, _ = _encode_byte_batch(tokenizer, fw_cal[start : start + batch_size], BLT_EVAL_MAX_BYTES, dev)
        _prepare_blt_context(model, patcher, controller, tokens, valid, compute_hnet_scores=True)
        cal_scores.append(controller.current_boundary_scores[:, 1:][valid[:, 1:]].float().cpu().numpy())
    return float(np.quantile(np.concatenate(cal_scores), 0.75))


def _init_audit_payload(
    args: argparse.Namespace,
    model,
    data: dict,
    tau_25: float,
    out_path: Path,
) -> dict:
    """
    Initialize or resume the progressive BLT audit payload dictionary with strict model/stamp checks.
    """
    runtime_env = collect_runtime_env_metadata()
    stamp = {
        "model_id": args.model_id,
        "max_bytes": BLT_EVAL_MAX_BYTES,
        "dataset_counts": data["counts"],
        "transformers_git_sha": runtime_env["transformers_git_sha"],
    }
    prior = validate_or_init_resume_state(
        out_path,
        resume=(args.resume == "yes"),
        expected_model_id=args.model_id,
        expected_stamp=stamp,
        empty_factory=dict,
    )
    return {
        "model_id": args.model_id,
        "resume_stamp": stamp,
        "runtime_env": runtime_env,
        "max_bytes": BLT_EVAL_MAX_BYTES,
        "tau_zero_25": tau_25,
        "byte_ngram_orders": list(model.encoder_hash_byte_group_size),
        "table_vocab_size": int(model.encoder_hash_byte_group_vocab),
        "table_dim": int(model.local_encoder.dim),
        "dataset_counts": data["counts"],
        "domain_bpb_by_mode": {
            d_name: dict(prior.get("domain_bpb_by_mode", {}).get(d_name, {}))
            for d_name in data["domains"]
        },
        "popqa_bpb_by_mode": dict(prior.get("popqa_bpb_by_mode", {})),
        "downstream_by_mode": dict(prior.get("downstream_by_mode", {})),
        "cumulative_order_ablation": dict(prior.get("cumulative_order_ablation", {})),
        "cpu_sparse_gather_benchmark": list(prior.get("cpu_sparse_gather_benchmark", [])),
    }


def _run_blt_mode_loop(
    model,
    tokenizer,
    patcher,
    controller: BLTByteHashEngramController,
    data: dict,
    specs: list[ModeSpec],
    payload: dict,
    out_path: Path,
    batch_size: int,
    t0: float,
) -> None:
    """
    Evaluate all 11 BLT audit modes across 4 domains, PopQA, and 6 downstream tasks with resume.
    """
    domain_bpb = payload["domain_bpb_by_mode"]
    popqa_bpb = payload["popqa_bpb_by_mode"]
    downstream_by_mode = payload["downstream_by_mode"]

    for spec in specs:
        done_domains = all(spec.name in domain_bpb[d_name] for d_name in data["domains"])
        if done_domains and spec.name in popqa_bpb and spec.name in downstream_by_mode:
            print(f"[blt] Skipping completed mode: {spec.name}", flush=True)
            continue

        t_m = time.time()
        for d_name, d_texts in data["domains"].items():
            domain_bpb[d_name][spec.name] = eval_blt_bpb_stream(model, tokenizer, patcher, controller, d_texts, spec, batch_size)
        popqa_bpb[spec.name] = eval_blt_popqa_bpb(model, tokenizer, patcher, controller, data["popqa"], spec, batch_size)
        downstream_by_mode[spec.name] = eval_blt_downstream_mode(model, tokenizer, patcher, controller, data, spec, batch_size)

        en = domain_bpb["fineweb_en"][spec.name]
        ds = downstream_by_mode[spec.name]
        print(
            f"[blt] {spec.name:28s} | rate={en['realized_lookup_rate']:.3f} | "
            f"EN={en['bpb']:.4f} | ZH={domain_bpb['chinese_zh'][spec.name]['bpb']:.4f} | "
            f"PopQA={popqa_bpb[spec.name]['all_bpb']:.4f} | 6t={ds['mean_6task_acc']:.3f} | "
            f"{time.time() - t_m:.1f}s",
            flush=True,
        )
        _save_audit_payload(out_path, payload, t0)


def main() -> None:
    """
    Load official Meta BLT, calibrate H-Net byte threshold on disjoint `fw_cal`, and execute full audit.
    """
    args = parse_args()
    t0 = time.time()
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, tokenizer, patcher = load_blt_model(args.model_id, args.entropy_repo, dev, lut_device=args.lut_device)
    controller = BLTByteHashEngramController(
        model,
        byte_offset=int(getattr(tokenizer, "offsetting_special_char", 4)),
        byte_group_sizes=list(model.encoder_hash_byte_group_size),
    )
    data = load_unified_eval_data(
        args.data_dir,
        max_domain_docs=args.max_domain_docs,
        max_popqa=args.max_popqa,
        max_mc=args.max_mc,
        max_hellaswag=args.max_hellaswag,
        max_xwinograd=args.max_xwinograd,
        max_probe=-1,
    )
    print(f"[blt] Unified dataset counts: {data['counts']}", flush=True)

    tau_25 = _calibrate_blt_hnet_threshold(model, tokenizer, patcher, controller, data["fw_cal"], args.batch_size, dev)
    specs = build_blt_mode_specs(tau_25)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    out_path = args.out_dir / "blt_engram_audit.json"
    payload = _init_audit_payload(args, model, data, tau_25, out_path)

    _run_blt_mode_loop(model, tokenizer, patcher, controller, data, specs, payload, out_path, args.batch_size, t0)

    if not payload["cumulative_order_ablation"]:
        payload["cumulative_order_ablation"] = eval_cumulative_ngram_orders(model, tokenizer, patcher, controller, data, args.batch_size)
        _save_audit_payload(out_path, payload, t0)

    if not payload["cpu_sparse_gather_benchmark"]:
        payload["cpu_sparse_gather_benchmark"] = benchmark_blt_cpu_gather(
            int(model.encoder_hash_byte_group_vocab),
            int(model.local_encoder.dim),
            len(controller.tables),
        )
        _save_audit_payload(out_path, payload, t0)

    if args.output:
        dst = Path(args.output)
        dst.parent.mkdir(parents=True, exist_ok=True)
        _save_audit_payload(dst, payload, t0)

    print(f"[blt] Wrote complete audit to {out_path} in {time.time() - t0:.1f}s", flush=True)
    del model
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
