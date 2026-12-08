"""
End-to-end unsupervised official `goombalab/hnet` dynamic chunking training for Meta BLT-1B / BLT-7B.

Uses verbatim `RoutingModule`, `ChunkLayer`, `DeChunkLayer`, `ste_func`, and `load_balancing_loss`
from `third_party/hnet` coupled directly to `facebook/blt-1b`'s 6 byte hash n-gram tables
(`n=3..8`, 3.07B params) with 100% of BLT transformer and table weights frozen. Trains strictly
unsupervised on raw unlabeled UTF-8 text using exact H-Net paper loss:
    L = L_LM(next-byte CE) + alpha_ratio * load_balancing_loss(router_output, N)
with native `p_t > 0.5` boundaries (zero gate labels, zero custom adapter layers).

Usage:
    python -m evaluation.train_hnet_blt \
        --model-id facebook/blt-1b \
        --data-dir .cache/data \
        --out-dir .cache/runs/blt_1b_hnet
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import time
from pathlib import Path

from datasets import load_dataset
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from evaluation.analyze_representations import read_jsonl
from evaluation.audit_blt_engram import _encode_byte_batch, load_blt_model
from evaluation.audit_qwen4_reviewer_suite import load_multidomain_and_downstream
from evaluation.qwen4_router_ops import quantize_engram_rows
from evaluation.train_hnet_engram import (
    TRAIN_DOC_START_INDEX,
    _fixed_stride_routing_output,
    _summarize_train_history,
)
from memory.official_hnet import (
    ChunkLayer,
    HNET_RATIO_LOSS_ALPHA,
    RoutingModule,
    RoutingModuleOutput,
    make_official_dechunk_layer,
    official_load_balancing_loss,
    ste_func,
)


# Maximum UTF-8 bytes per unlabeled training sequence for BLT.
BLT_TRAIN_MAX_BYTES = 256


class OfficialHNetBLTEngram(nn.Module):
    """
    Wraps Meta BLT's 6-order byte hash n-gram tables with verbatim `goombalab/hnet`
    `RoutingModule`, `ChunkLayer`, `DeChunkLayer`, and `ste_func`.
    """

    def __init__(self, d_model: int, bits: int = 4, fixed_stride: int | None = None) -> None:
        """
        Instantiate official H-Net dynamic chunking layers for BLT byte embeddings.

        Args:
            d_model: BLT local encoder embedding dimension (1024 on BLT-1B).
            bits: Rowwise quantization bitwidth applied to gathered byte hash rows (`4` or `8`).
            fixed_stride: Optional deterministic stride `N` for the rate-matched control.
        """
        super().__init__()
        self.d_model = int(d_model)
        self.bits = int(bits)
        self.fixed_stride = fixed_stride

        self.routing_module = RoutingModule(d_model=self.d_model)
        self.chunk_layer = ChunkLayer()
        self.dechunk_layer = make_official_dechunk_layer(d_model=self.d_model, dtype=torch.float32)

    def route(self, base_emb: torch.Tensor, valid_mask: torch.Tensor) -> RoutingModuleOutput:
        """
        Compute strictly causal byte boundaries (`p_t > 0.5`) from raw byte embeddings.
        """
        if self.fixed_stride is not None:
            return _fixed_stride_routing_output(valid_mask, self.fixed_stride)
        return self.routing_module(base_emb.float(), mask=valid_mask)

    def combine_hash_tables(
        self,
        base_emb: torch.Tensor,
        hash_tables: nn.ModuleList,
        hash_ids_list: list[torch.Tensor],
        valid_mask: torch.Tensor,
    ) -> tuple[torch.Tensor, RoutingModuleOutput]:
        """
        Query all byte hash tables strictly at `boundary_mask` bytes and restore via official `DeChunkLayer` + STE.
        """
        bpred = self.route(base_emb, valid_mask)
        chunk_sum: torch.Tensor | None = None
        for tbl, h_ids in zip(hash_tables, hash_ids_list):
            c_ids, _, _, _ = self.chunk_layer(h_ids.unsqueeze(-1), bpred.boundary_mask, mask=valid_mask)
            rows = quantize_engram_rows(tbl(c_ids.squeeze(-1)), self.bits, num_heads=1)
            chunk_sum = rows.float() if chunk_sum is None else (chunk_sum + rows.float())

        assert chunk_sum is not None
        dechunked = self.dechunk_layer(chunk_sum, bpred.boundary_mask, bpred.boundary_prob, mask=valid_mask)
        ste_out = (dechunked.float() * ste_func(bpred.selected_probs.float())).to(base_emb.dtype)
        return base_emb + ste_out, bpred


class _BLTComputeHashHook:
    """
    Replaces `bytelatent.model.blt.compute_hash_embeddings` with `OfficialHNetBLTEngram` during a run.
    """

    def __init__(self, module: OfficialHNetBLTEngram, hash_fn) -> None:
        self.module = module
        self.hash_fn = hash_fn
        self.valid_mask: torch.Tensor | None = None
        self.last_routing_output: RoutingModuleOutput | None = None
        self.hits = 0
        self.total = 0

    def reset_stats(self) -> None:
        self.hits = 0
        self.total = 0

    def realized_lookup_rate(self) -> float:
        return self.hits / max(self.total, 1)

    def __call__(
        self,
        local_encoder_tokens: torch.Tensor,
        local_encoder,
        encoder_hash_tok_embedding: nn.ModuleList,
        encoder_hash_byte_group_nb_functions: int,
        encoder_hash_byte_group_size: list,
        encoder_hash_byte_group_vocab: int,
    ) -> torch.Tensor:
        base_emb = local_encoder.tok_embeddings(local_encoder_tokens)
        vm = (
            self.valid_mask
            if self.valid_mask is not None
            else torch.ones(local_encoder_tokens.shape, device=local_encoder_tokens.device, dtype=torch.bool)
        )
        hash_ids_list = [
            self.hash_fn(local_encoder_tokens, g_size, hash_func_nb=f_nb, max_hash=encoder_hash_byte_group_vocab)
            for f_nb in range(encoder_hash_byte_group_nb_functions)
            for g_size in encoder_hash_byte_group_size
        ]
        combined, bpred = self.module.combine_hash_tables(base_emb, encoder_hash_tok_embedding, hash_ids_list, vm)
        self.last_routing_output = bpred
        self.hits += int(bpred.boundary_mask.sum().item())
        self.total += int(vm.sum().item())
        return combined


def train_official_hnet_blt_lm(
    model: nn.Module,
    tokenizer,
    patcher,
    blt_mod,
    module: OfficialHNetBLTEngram,
    train_texts: list[str],
    compression_ratio: float,
    steps: int = 240,
    batch_size: int = 4,
    lr: float = 1e-3,
    ratio_alpha: float = HNET_RATIO_LOSS_ALPHA,
    max_bytes: int = BLT_TRAIN_MAX_BYTES,
) -> dict[str, float | int | str]:
    """
    Train verbatim official `RoutingModule` on frozen BLT-1B/7B via next-byte CE + `load_balancing_loss`.
    """
    model.requires_grad_(False)
    trainable = list(module.routing_module.parameters())
    for param in trainable:
        param.requires_grad_(True)

    opt = torch.optim.AdamW(trainable, lr=lr, weight_decay=1e-2)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(steps, 1), eta_min=lr * 0.1)
    dev, orig_fn = next(model.parameters()).device, blt_mod.compute_hash_embeddings
    hook = _BLTComputeHashHook(module, blt_mod.byte_group_hash_function)
    blt_mod.compute_hash_embeddings = hook
    module.train()

    lm_hist, ratio_hist, rate_hist = [], [], []
    n_batches = max(1, (len(train_texts) + batch_size - 1) // batch_size)
    for step in range(steps):
        start = (step % n_batches) * batch_size
        tokens, valid, _ = _encode_byte_batch(tokenizer, train_texts[start : start + batch_size], max_bytes, dev)
        with torch.no_grad():
            patch_lengths, _ = patcher.patch(tokens, include_next_token=True)

        hook.valid_mask = valid
        logits = model(tokens, patch_lengths=patch_lengths)
        targets = tokens[:, 1:].masked_fill(~valid[:, 1:], -100)
        lm_loss = F.cross_entropy(logits[:, :-1].float().reshape(-1, logits.shape[-1]), targets.reshape(-1), ignore_index=-100)
        assert hook.last_routing_output is not None
        ratio_loss = official_load_balancing_loss(hook.last_routing_output, valid, compression_ratio)
        loss = lm_loss + ratio_alpha * ratio_loss.to(lm_loss.device)

        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(trainable, 1.0)
        opt.step()
        sched.step()
        lm_hist.append(float(lm_loss.item()))
        ratio_hist.append(float(ratio_loss.item()))
        rate_hist.append(float(hook.last_routing_output.boundary_mask[valid].float().mean().item()))

    blt_mod.compute_hash_embeddings = orig_fn
    module.eval()
    return _summarize_train_history("lm", "lm_loss", "router", compression_ratio, trainable, lm_hist, ratio_hist, rate_hist)


def _eval_blt_domain_bpb(
    model,
    tokenizer,
    patcher,
    blt_mod,
    hook: _BLTComputeHashHook | None,
    texts: list[str],
    batch_size: int,
    max_bytes: int = 384,
) -> dict[str, float]:
    """
    Evaluate exact UTF-8 BPB and realized byte lookup rate on BLT with or without an official H-Net hook.
    """
    dev = next(model.parameters()).device
    orig_fn = blt_mod.compute_hash_embeddings
    if hook is not None:
        hook.reset_stats()
        blt_mod.compute_hash_embeddings = hook

    tot_nats, tot_bytes = 0.0, 0
    for start in range(0, len(texts), batch_size):
        tokens, valid, b_cnt = _encode_byte_batch(tokenizer, texts[start : start + batch_size], max_bytes, dev)
        with torch.no_grad():
            patch_lengths, _ = patcher.patch(tokens, include_next_token=True)
            if hook is not None:
                hook.valid_mask = valid
            logits = model(tokens, patch_lengths=patch_lengths)
        targets, v_pred = tokens[:, 1:], valid[:, 1:]
        for row in range(tokens.shape[0]):
            if v_pred[row].any():
                tot_nats += float(F.cross_entropy(logits[row, :-1][v_pred[row]].float(), targets[row][v_pred[row]], reduction="sum").item())
        tot_bytes += b_cnt

    if hook is not None:
        blt_mod.compute_hash_embeddings = orig_fn
    return {
        "bpb": (tot_nats / math.log(2.0)) / max(tot_bytes, 1),
        "utf8_bytes": tot_bytes,
        "realized_lookup_rate": hook.realized_lookup_rate() if hook is not None else 1.0,
    }


def _score_blt_continuations(
    model,
    tokenizer,
    patcher,
    blt_mod,
    hook: _BLTComputeHashHook | None,
    prompts: list[str],
    continuations: list[str],
    batch_size: int,
    max_bytes: int = 512,
) -> list[float]:
    """
    Compute length-sorted batched byte-normalized continuation BPB on BLT.
    """
    dev, orig_fn = next(model.parameters()).device, blt_mod.compute_hash_embeddings
    if hook is not None:
        blt_mod.compute_hash_embeddings = hook

    fulls = [f"{p} {c}" if p else c for p, c in zip(prompts, continuations)]
    p_lens = [len(tokenizer.encode(p, add_bos=True, add_eos=False)) if p else 1 for p in prompts]
    order = sorted(range(len(fulls)), key=lambda idx: len(fulls[idx]))
    scores = [0.0] * len(fulls)

    for start in range(0, len(order), batch_size):
        b_idx = order[start : start + batch_size]
        chunk = [fulls[j] for j in b_idx]
        pl = [p_lens[j] for j in b_idx]
        tokens, valid, _ = _encode_byte_batch(tokenizer, chunk, max_bytes, dev)
        with torch.no_grad():
            patch_lengths, _ = patcher.patch(tokens, include_next_token=True)
            if hook is not None:
                hook.valid_mask = valid
            logits = model(tokens, patch_lengths=patch_lengths)
        for i, orig_idx in enumerate(b_idx):
            cm = valid[i, 1:].clone()
            cm[: max(pl[i] - 1, 0)] = False
            m_use = cm if cm.any() else valid[i, 1:]
            nll = float(F.cross_entropy(logits[i, :-1][m_use].float(), tokens[i, 1:][m_use], reduction="sum").item())
            scores[orig_idx] = (nll / math.log(2.0)) / max(int(m_use.sum().item()), 1)

    if hook is not None:
        blt_mod.compute_hash_embeddings = orig_fn
    return scores


def _eval_blt_mc(model, tokenizer, patcher, blt_mod, hook: _BLTComputeHashHook | None, rows: list[dict], batch_size: int, pert_key: str | None = None) -> float:
    """
    Evaluate batched BLT byte-level multiple-choice `acc_norm` under an official H-Net hook or baseline ON.
    """
    prompts, conts, counts, labels = [], [], [], []
    for row in rows:
        ctx = row["perturbations"][pert_key] if pert_key is not None else (row["ctx_clean"] if "ctx_clean" in row else row["ctx"])
        for end in row["endings"]:
            prompts.append(ctx)
            conts.append(end)
        counts.append(len(row["endings"]))
        labels.append(int(row["label"]))
    scores = _score_blt_continuations(model, tokenizer, patcher, blt_mod, hook, prompts, conts, batch_size)
    correct, pos = 0, 0
    for cnt, gold in zip(counts, labels):
        correct += int(int(np.argmin(scores[pos : pos + cnt])) == gold)
        pos += cnt
    return correct / max(len(rows), 1)


def _eval_blt_xwinograd(model, tokenizer, patcher, blt_mod, hook: _BLTComputeHashHook | None, rows: list[dict], batch_size: int) -> float:
    """
    Evaluate batched Chinese XWinograd pairwise accuracy on BLT under an official H-Net hook or ON.
    """
    prompts = ["" for r in rows for _ in r["sentences"]]
    conts = [s for r in rows for s in r["sentences"]]
    scores = _score_blt_continuations(model, tokenizer, patcher, blt_mod, hook, prompts, conts, batch_size)
    correct = sum(int(int(np.argmin(scores[2 * i : 2 * i + 2])) == int(r["label"])) for i, r in enumerate(rows))
    return correct / max(len(rows), 1)


def _eval_blt_nevir(model, tokenizer, patcher, blt_mod, hook: _BLTComputeHashHook | None, rows: list[dict], batch_size: int) -> float:
    """
    Evaluate batched NevIR paired negation retrieval accuracy on BLT.
    """
    prompts, conts = [], []
    for r in rows:
        prompts.extend([f"Document: {r['doc1'][:300]}\nQuery:", f"Document: {r['doc2'][:300]}\nQuery:"])
        conts.extend([r["q1"], r["q1"]])
        prompts.extend([f"Document: {r['doc2'][:300]}\nQuery:", f"Document: {r['doc1'][:300]}\nQuery:"])
        conts.extend([r["q2"], r["q2"]])
    scores = _score_blt_continuations(model, tokenizer, patcher, blt_mod, hook, prompts, conts, batch_size)
    correct = sum(int((scores[4 * i] < scores[4 * i + 1]) and (scores[4 * i + 2] < scores[4 * i + 3])) for i in range(len(rows)))
    return correct / max(len(rows), 1)


def _eval_blt_suite(model, tokenizer, patcher, blt_mod, hook: _BLTComputeHashHook | None, data: dict, batch_size: int) -> dict:
    """
    Evaluate full 4-domain byte BPB and 6-task downstream accuracy for one BLT configuration.
    """
    domains = {d: _eval_blt_domain_bpb(model, tokenizer, patcher, blt_mod, hook, txt, batch_size) for d, txt in data["domains"].items()}
    ds = {
        "hellaswag_clean": _eval_blt_mc(model, tokenizer, patcher, blt_mod, hook, data["noisy_hellaswag"], batch_size),
        "noisy_hs_drop": _eval_blt_mc(model, tokenizer, patcher, blt_mod, hook, data["noisy_hellaswag"], batch_size, "drop"),
        "noisy_hs_antspeak": _eval_blt_mc(model, tokenizer, patcher, blt_mod, hook, data["noisy_hellaswag"], batch_size, "antspeak"),
        "arc_challenge": _eval_blt_mc(model, tokenizer, patcher, blt_mod, hook, data["arc_challenge"], batch_size),
        "xwinograd_zh": _eval_blt_xwinograd(model, tokenizer, patcher, blt_mod, hook, data["xwinograd_zh"], batch_size),
        "nevir_pairwise": _eval_blt_nevir(model, tokenizer, patcher, blt_mod, hook, data["nevir"], batch_size),
    }
    ds["mean_5task_acc"] = float(np.mean([ds["hellaswag_clean"], ds["noisy_hs_drop"], ds["noisy_hs_antspeak"], ds["arc_challenge"], ds["xwinograd_zh"]]))
    ds["mean_6task_acc"] = float(np.mean(list(ds.values())[:6]))
    return {"domain_bpb": domains, "downstream": ds}


def _build_blt_train_corpora(data_dir: Path, train_docs: int, eval_zh_count: int) -> tuple[list[str], list[str]]:
    """
    Build strictly disjoint English-only and 50% EN / 25% ZH / 25% Code training corpora.
    """
    fw_rows = read_jsonl(data_dir / "fineweb_edu_stream.jsonl", 0)
    t_start = 500 if len(fw_rows) >= 700 else TRAIN_DOC_START_INDEX
    en_texts = [row["text"][:1000] for row in fw_rows[t_start : t_start + train_docs]]
    assert len(en_texts) >= 64, f"expected >=64 unlabeled EN training docs after index {t_start}"

    zh_stream = load_dataset("HuggingFaceFW/fineweb-2", name="cmn_Hani", split="train", streaming=True)
    zh_train = [ex["text"][:450] for idx, ex in zip(range(eval_zh_count + 200), zh_stream) if idx >= eval_zh_count]
    mbpp_train = load_dataset("google-research-datasets/mbpp", "full", split="train")
    code_train = [f"# {r['text']}\n{r['code']}"[:900] for r in mbpp_train]

    multi_texts = []
    for idx in range(min(len(en_texts), 200)):
        multi_texts.append(en_texts[idx])
        multi_texts.append(en_texts[(idx + 200) % len(en_texts)])
        multi_texts.append(zh_train[idx % len(zh_train)])
        multi_texts.append(code_train[idx % len(code_train)])
    return en_texts, multi_texts


def parse_args() -> argparse.Namespace:
    """
    Parse CLI options for end-to-end unsupervised official H-Net training on Meta BLT-1B/7B.
    """
    parser = argparse.ArgumentParser(description="Train verbatim official H-Net unsupervised on frozen Meta BLT.")
    parser.add_argument("--model-id", default="facebook/blt-1b")
    parser.add_argument("--entropy-repo", default=None)
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--bits", type=int, default=4)
    parser.add_argument("--steps", type=int, default=240)
    parser.add_argument("--train-docs", type=int, default=400)
    parser.add_argument("--train-mix", choices=("en", "multilingual", "both"), default="both")
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--eval-batch-size", type=int, default=16)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--ratio-alpha", type=float, default=HNET_RATIO_LOSS_ALPHA)
    parser.add_argument("--max-mc", type=int, default=0)
    parser.add_argument("--max-hellaswag", type=int, default=-1)
    parser.add_argument("--max-popqa", type=int, default=0)
    parser.add_argument("--max-domain-docs", type=int, default=0)
    return parser.parse_args()


def _save_blt_progress(
    out_path: Path,
    model_id: str,
    bits: int,
    dataset_counts: dict[str, int],
    training_summary: dict,
    results: dict,
    t0: float,
) -> None:
    """
    Persist progressive BLT official H-Net training and evaluation metrics to JSON.
    """
    payload = {
        "model_id": model_id,
        "backbone_weights_trained": 0,
        "bits": bits,
        "dataset_counts": dataset_counts,
        "training_summary": training_summary,
        "results": results,
        "elapsed_seconds": time.time() - t0,
    }
    out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")


def _blt_schedule(train_mix: str) -> list[tuple[str, str, float, float, int | None, str | None]]:
    """
    Build ordered `(name, corpus_key, compression_ratio, alpha, fixed_stride, ckpt_name)` schedule.
    """
    sched: list[tuple[str, str, float, float, int | None, str | None]] = []
    if train_mix in ("en", "both"):
        sched.extend([
            ("hnet_n2_a05_int4", "en", 2.0, 0.5, None, "blt_hnet_router_n2.pt"),
            ("hnet_n4_a05_int4", "en", 4.0, 0.5, None, "blt_hnet_router_n4_a05.pt"),
            ("hnet_n4_a20_int4", "en", 4.0, 2.0, None, "blt_hnet_router_n4_a20.pt"),
        ])
    if train_mix in ("multilingual", "both"):
        sched.extend([
            ("hnet_multilingual_n4_a05_int4", "multi", 4.0, 0.5, None, "blt_hnet_router_multi_n4_a05.pt"),
            ("hnet_multilingual_n4_a20_int4", "multi", 4.0, 2.0, None, "blt_hnet_router_multi_n4_a20.pt"),
        ])
    sched.extend([
        ("fixed_stride_n2_int4", "none", 2.0, 0.0, 2, None),
        ("fixed_stride_n4_int4", "none", 4.0, 0.0, 4, None),
    ])
    return sched


def main() -> None:
    """
    Train and evaluate verbatim official `goombalab/hnet` across rate-distortion operating points
    vs. fixed-stride (`N=2`, `N=4`) and full ON on frozen Meta `facebook/blt-1b` / `blt-7b`.
    """
    args = parse_args()
    t0 = time.time()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, tokenizer, patcher = load_blt_model(args.model_id, args.entropy_repo, dev)
    model.requires_grad_(False)

    # Imported after load_blt_model ensures `third_party/blt` is on sys.path.
    import bytelatent.model.blt as blt_mod  # noqa: PLC0415

    d_model = int(model.local_encoder.tok_embeddings.embedding_dim)
    hs_cap = None if args.max_hellaswag < 0 else args.max_hellaswag
    data = load_multidomain_and_downstream(args.data_dir, args.max_mc, args.max_popqa, args.max_domain_docs, hs_cap)
    counts = {
        "fineweb_en": len(data["domains"]["fineweb_en"]),
        "chinese_zh": len(data["domains"]["chinese_zh"]),
        "python_code": len(data["domains"]["python_code"]),
        "math_gsm8k": len(data["domains"]["math_gsm8k"]),
        "arc_challenge": len(data["arc_challenge"]),
        "xwinograd_zh": len(data["xwinograd_zh"]),
        "nevir": len(data["nevir"]),
        "noisy_hellaswag": len(data["noisy_hellaswag"]),
    }
    print(f"[blt-hnet] Dataset counts: {counts}", flush=True)
    en_texts, multi_texts = _build_blt_train_corpora(args.data_dir, args.train_docs, counts["chinese_zh"])
    corpora = {"en": en_texts, "multi": multi_texts}

    results = {"on": _eval_blt_suite(model, tokenizer, patcher, blt_mod, None, data, args.eval_batch_size)}
    training_summary = {}
    out_path = args.out_dir / "blt_official_hnet_training.json"
    _save_blt_progress(out_path, args.model_id, args.bits, counts, training_summary, results, t0)

    for name, c_key, ratio, alpha, stride, ckpt in _blt_schedule(args.train_mix):
        mod = OfficialHNetBLTEngram(d_model=d_model, bits=args.bits, fixed_stride=stride).to(dev)
        if stride is None:
            training_summary[name] = train_official_hnet_blt_lm(
                model, tokenizer, patcher, blt_mod, mod, corpora[c_key], ratio, args.steps, args.batch_size, args.lr, alpha
            )
            assert ckpt is not None
            torch.save(mod.routing_module.state_dict(), args.out_dir / ckpt)
        hook = _BLTComputeHashHook(mod, blt_mod.byte_group_hash_function)
        results[name] = _eval_blt_suite(model, tokenizer, patcher, blt_mod, hook, data, args.eval_batch_size)
        en, zh = results[name]["domain_bpb"]["fineweb_en"], results[name]["domain_bpb"]["chinese_zh"]
        ds = results[name]["downstream"]
        print(
            f"[blt-hnet] {name:30s} | rate={en['realized_lookup_rate']:.3f} | EN={en['bpb']:.4f} | "
            f"ZH={zh['bpb']:.4f} | 5t={ds['mean_5task_acc']:.3f} | 6t={ds['mean_6task_acc']:.3f} | ARC={ds['arc_challenge']:.3f}",
            flush=True,
        )
        _save_blt_progress(out_path, args.model_id, args.bits, counts, training_summary, results, t0)

    print(f"[blt-hnet] Saved {out_path} ({time.time() - t0:.1f}s)", flush=True)
    del model
    gc.collect()
    torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
