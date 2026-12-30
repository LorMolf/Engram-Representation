"""
Final frozen ACL 2027 evaluation suite for official Meta `facebook/blt-1b` and `facebook/blt-7b`.

Supports three selectable passes (`--passes shared axis repr`):
- Pass A (`shared`): 7-stream Domain BPB, Balanced Noisy HellaSwag, full ARC-Challenge, audited
  XWinograd-ZH (`483/504`), and audited BOS-conditioned BLiMP (`67 x 200`).
- Pass B (`axis`): 15-shot PopQA (`4 x 400`, incremental-patch byte decode), MMLU-Redux 2.0
  (`5,330`, 5-shot single-pass `" A".." D"` byte logits), and RACE-High (`3,498`, 0-shot).
- Pass C (`repr`): Few-NERD (`4,000`), SuperGLUE WiC (`train -> val`), official multi-script
  FLORES+ (+ linear CKA vs `on`), and optional PAWS 5-fold CV across `enc_out/global_mid/global_out/dec_out`.

Usage:
    python -m evaluation.eval_acl_blt_suite --model-id facebook/blt-7b \
        --passes shared repr axis --ckpt-dir .cache/runs/blt_7b_hnet_conv \
        --data-dir .cache/data --out-dir .cache/runs/blt_7b_acl_final \
        --output results/blt_7b_acl_suite.json
"""

from __future__ import annotations

import argparse
import gc
import hashlib
import json
import math
from pathlib import Path
import time

import numpy as np
import torch
import torch.nn.functional as F

from data.acl_benchmark_datasets import (
    NOISY_PERTURBATIONS,
    load_arc_challenge_full,
    load_blimp_audited,
    load_few_nerd_unique_4000,
    load_flores_official_multilang,
    load_mmlu_redux_clean,
    load_noisy_hellaswag_balanced,
    load_paws_train_val,
    load_popqa_stratified_1600,
    load_race_high_full,
    load_seven_stream_bpb_eval,
    load_wic_train_val,
    load_xwinograd_zh_audited,
)
from data.eval_splits import FINEWEB_CAL_END, FINEWEB_CAL_START, FINEWEB_CHAR_CAP, read_jsonl_rows
from evaluation.acl_blt_scorers import (
    BLT_REPR_STAGES,
    blt_letter_byte_ids,
    patch_blt_rows_isolated,
    probe_blt_longest_prompt_vram,
    score_blt_popqa,
    score_blt_repr_suite,
    score_blt_single_letter_mc,
    verify_blt_single_pass_mc_parity,
)
from evaluation.acl_bootstrap_stats import (
    bootstrap_paired_delta,
    bootstrap_paired_ratio_delta,
    collect_runtime_env_metadata,
    conditional_gap_retention,
    conditional_gap_retention_ratio,
    file_sha256,
    holm_adjust,
    json_sha256,
    model_slug_from_id,
    normalize_passes_arg,
    save_json_atomic,
    validate_or_init_resume_state,
)
from evaluation.acl_qwen4_scorers import truncate_utf8_char_boundary
from evaluation.engram_adapters import (
    SPACEBYTE_DELIMS,
    _encode_byte_batch,
    blt_compute_device,
    load_blt_model,
    patch_lengths_to_start_mask,
    spacebyte_unshifted_utf8_boundary_mask,
    spacebyte_utf8_boundary_mask,
)
from evaluation.form_meaning_metrics import paired_cluster_test_auroc
from evaluation.qwen4_router_ops import forward_fill_chunk, quantize_engram_rows
from evaluation.train_hnet_blt import _BLTComputeHashHook, _align_valid_mask, load_blt_brm_module
from evaluation.train_hnet_engram import mirror_output_dir


BLT_ACL_MODES = (
    "on",
    "int4_all",
    "int2_all",
    "order_le6_int4",
    "stride_n2_ffill_int4",
    "stride_n3_ffill_int4",
    "stride_n4_ffill_int4",
    "stride_n6_ffill_int4",
    "brm_n2_multi_int4",
    "brm_n2_multi_int2",
    "brm_n2_multi_n6_int4",
    "brm_n4_multi_int4",
    "brm_n4_multi_int2",
    "brm_n4_en_only_int4",
    "spacebyte_utf8_ffill_int4",
    "spacebyte_pred_utf8_ffill_int4",
    "entropy_patch_ffill_int4",
    "mean_only",
    "off",
)
BLT_7B_SHARED_MODES = BLT_ACL_MODES
BLT_AXIS_MODES = (
    "on",
    "int4_all",
    "int2_all",
    "order_le6_int4",
    "fixed_stride_n2_ffill_int4",
    "brm_n2_multi_int4",
    "brm_n2_multi_n6_int4",
    "brm_n4_multi_int4",
    "brm_n4_multi_int2",
    "spacebyte_utf8_ffill_int4",
    "fixed_stride_n4_ffill_int4",
    "mean_only",
    "off",
)
BLT_REPR_MODES = BLT_AXIS_MODES
BLT_SMOKE_MODES = ("on", "int2_all", "fixed_stride_n4_ffill_int4", "brm_n4_multi_int4", "off")
BLT_CONTRASTS = (
    ("on", "off"),
    ("on", "mean_only"),
    ("int4_all", "on"),
    ("int2_all", "on"),
    ("order_le6_int4", "int4_all"),
    ("brm_n2_multi_int4", "stride_n2_ffill_int4"),
    ("brm_n2_multi_int4", "fixed_stride_n2_ffill_int4"),
    ("brm_n2_multi_int4", "mean_only"),
    ("brm_n2_multi_int2", "brm_n2_multi_int4"),
    ("brm_n2_multi_n6_int4", "brm_n2_multi_int4"),
    ("brm_n4_multi_int4", "stride_n4_ffill_int4"),
    ("brm_n4_multi_int4", "fixed_stride_n4_ffill_int4"),
    ("brm_n4_multi_int4", "mean_only"),
    ("brm_n4_multi_int2", "brm_n4_multi_int4"),
    ("brm_n4_multi_int4", "spacebyte_utf8_ffill_int4"),
    ("brm_n4_multi_int4", "spacebyte_pred_utf8_ffill_int4"),
    ("brm_n4_multi_int4", "entropy_patch_ffill_int4"),
    ("brm_n4_multi_int4", "brm_n4_en_only_int4"),
    ("brm_n4_multi_int4", "off"),
)
BLT_7B_CONTRASTS = BLT_CONTRASTS


def resolve_blt_suite_paths(
    model_id: str,
    ckpt_dir: str,
    out_dir: str,
    output: str,
) -> tuple[Path, Path, str]:
    """
    Resolve model-scoped BLT checkpoint, run, and merged-output paths when `"auto"` is requested.
    """
    slug = model_slug_from_id(model_id)
    c_path = Path(".cache/runs") / f"{slug}_hnet_conv" if str(ckpt_dir).strip().lower() == "auto" else Path(ckpt_dir)
    o_path = Path(".cache/runs") / f"{slug}_acl_final" if str(out_dir).strip().lower() == "auto" else Path(out_dir)
    out_str = f"results/{slug}_acl_suite.json" if str(output).strip().lower() == "auto" else str(output)
    return c_path, o_path, out_str


def resolve_blt_isolated_patching(setting: str, pass_name: str) -> bool:
    """
    Resolve per-row isolated patching (`True` across all passes by default so batch padding never alters entropy boundaries).
    """
    del pass_name
    if setting == "no":
        return False
    return True


def _spacebyte_boundary_mask(tokens: torch.Tensor, valid_mask: torch.Tensor, offset: int = 4) -> torch.Tensor:
    """
    Build the ASCII-delimiter SpaceByte boundary mask matching `BLTByteHashEngramController` (`SPACEBYTE_DELIMS`).
    """
    raw = tokens.to(valid_mask.device) - int(offset)
    is_delim = torch.zeros_like(raw, dtype=torch.bool)
    for dval in SPACEBYTE_DELIMS:
        is_delim |= raw == dval
    mask = is_delim & valid_mask
    mask[:, 0] = valid_mask[:, 0]
    return mask


class _SimpleBLTHashHook:
    """
    Replaces `bytelatent.model.blt.compute_hash_embeddings` for dense quant, order pruning, off, and heuristic modes.
    """

    def __init__(
        self,
        router: str,
        bits: int,
        stride: int,
        hash_fn,
        *,
        max_ngram_order: int = 8,
        excluded_ngram_order: int | None = None,
        mean_vec: torch.Tensor | None = None,
    ) -> None:
        self.router = router
        self.bits = int(bits)
        self.stride = int(stride)
        self.hash_fn = hash_fn
        self.max_ngram_order = int(max_ngram_order)
        self.excluded_ngram_order = excluded_ngram_order
        self.mean_vec = mean_vec
        self.valid_mask: torch.Tensor | None = None
        self.patch_lengths: torch.Tensor | None = None
        self.last_boundary_mask: torch.Tensor | None = None
        self.hits = 0
        self.physical_hits = 0
        self.total = 0

    def reset_stats(self) -> None:
        self.hits = 0
        self.physical_hits = 0
        self.total = 0

    def realized_lookup_rate(self) -> float:
        return self.hits / max(self.total, 1)

    def physical_lookup_rate(self) -> float:
        return self.physical_hits / max(self.total, 1)

    def _compute_mask(self, tokens: torch.Tensor, vm: torch.Tensor) -> torch.Tensor:
        bsz, seq_len = tokens.shape
        if self.router == "fixed_stride":
            return ((torch.arange(seq_len, device=vm.device) % self.stride) == 0).unsqueeze(0).expand(bsz, -1) & vm
        if self.router == "spacebyte":
            return _spacebyte_boundary_mask(tokens, vm)
        if self.router == "spacebyte_utf8":
            return spacebyte_utf8_boundary_mask(tokens, vm)
        if self.router == "spacebyte_pred_utf8":
            return spacebyte_unshifted_utf8_boundary_mask(tokens, vm)
        if self.router == "entropy_patch":
            assert self.patch_lengths is not None, "entropy_patch mode requires patch_lengths on hook"
            return patch_lengths_to_start_mask(self.patch_lengths.to(vm.device), seq_len) & vm
        return vm

    def __call__(
        self,
        local_encoder_tokens: torch.Tensor,
        local_encoder,
        encoder_hash_tok_embedding,
        encoder_hash_byte_group_nb_functions: int,
        encoder_hash_byte_group_size: list,
        encoder_hash_byte_group_vocab: int,
    ) -> torch.Tensor:
        base_emb = local_encoder.tok_embeddings(local_encoder_tokens)
        bsz, seq_len = local_encoder_tokens.shape
        vm = _align_valid_mask(self.valid_mask, bsz, seq_len, local_encoder_tokens.device)
        if self.router == "off":
            self.last_boundary_mask = torch.zeros_like(vm)
            self.total += int(vm.sum().item())
            return base_emb
        if self.router == "mean_only":
            assert self.mean_vec is not None, "mean_only BLT hook requires calibrated mean_vec"
            self.last_boundary_mask = torch.zeros_like(vm)
            self.total += int(vm.sum().item())
            vm_nb = vm.clone()
            vm_nb[:, 0] = False
            mu = self.mean_vec.to(device=base_emb.device, dtype=base_emb.dtype).view(1, 1, -1)
            return base_emb + vm_nb.unsqueeze(-1).to(base_emb.dtype) * mu

        mask = self._compute_mask(local_encoder_tokens, vm)
        self.last_boundary_mask = mask
        n_active = int(mask.sum().item())
        self.hits += n_active
        self.physical_hits += n_active
        self.total += int(vm.sum().item())

        use_ffill = self.router in ("fixed_stride", "spacebyte", "spacebyte_utf8", "spacebyte_pred_utf8", "entropy_patch")
        sizes = [int(g) for g in encoder_hash_byte_group_size]
        table_idx = 0
        total_hash = torch.zeros_like(base_emb, dtype=torch.float32)
        for f_nb in range(encoder_hash_byte_group_nb_functions):
            for g_size in sizes:
                tbl = encoder_hash_tok_embedding[table_idx]
                table_idx += 1
                if g_size > self.max_ngram_order or (
                    self.excluded_ngram_order is not None and g_size == self.excluded_ngram_order
                ):
                    continue
                if n_active == 0:
                    continue
                h_ids = self.hash_fn(local_encoder_tokens, g_size, hash_func_nb=f_nb, max_hash=encoder_hash_byte_group_vocab)
                active_ids = h_ids[mask]
                active_rows = tbl(active_ids)
                if self.bits < 8:
                    active_rows = quantize_engram_rows(active_rows.unsqueeze(0), self.bits, num_heads=1).squeeze(0)
                rows = torch.zeros(base_emb.shape, device=base_emb.device, dtype=active_rows.dtype)
                rows[mask] = active_rows.to(base_emb.device)
                if use_ffill:
                    rows = forward_fill_chunk(rows, mask)
                total_hash = total_hash + rows.float()
        return base_emb + total_hash.to(base_emb.dtype)


def _save_json_atomic(path: Path, payload: dict) -> None:
    """
    Write JSON atomically via a temporary sibling file with strict finite float sanitization.
    """
    save_json_atomic(path, payload)


def _release_gpu_memory() -> None:
    """
    Run garbage collection and clear CUDA cache between evaluated modes.
    """
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def _parse_stride_mode(mode: str) -> int | None:
    """
    Parse stride `N` from `stride_n{N}_ffill_int4` or `fixed_stride_n{N}_ffill_int4`.
    """
    if mode.startswith("fixed_stride_n") and mode.endswith("_ffill_int4"):
        return int(mode.split("_")[2].lstrip("n"))
    if mode.startswith("stride_n") and mode.endswith("_ffill_int4"):
        return int(mode.split("_")[1].lstrip("n"))
    return None


_BLT_CKPT_MAP = {
    "brm_n2_multi_int4": ("brm_n2_multi_int4.pt", 4, None),
    "brm_n2_multi_int2": ("brm_n2_multi_int4.pt", 2, None),
    "brm_n2_multi_ffill_int4": ("brm_n2_multi_int4.pt", 4, "ffill"),
    "brm_n2_multi_ema_int4": ("brm_n2_multi_int4.pt", 4, "ema"),
    "brm_n2_multi_n6_int4": ("brm_n2_multi_n6_int4.pt", 4, None),
    "brm_n4_multi_int4": ("brm_n4_multi_int4.pt", 4, None),
    "brm_n4_multi_int2": ("brm_n4_multi_int4.pt", 2, None),
    "brm_n4_multi_ffill_int4": ("brm_n4_multi_int4.pt", 4, "ffill"),
    "brm_n4_multi_ema_int4": ("brm_n4_multi_int4.pt", 4, "ema"),
    "brm_n4_en_only_int4": ("brm_n4_en_only_int4.pt", 4, None),
}


def _blt_mode_ckpt_sha256(mode: str, ckpt_dir: Path) -> str:
    """
    Return the SHA-256 digest of `mode`'s BLT router checkpoint, or `""` for checkpoint-free modes.
    """
    if mode not in _BLT_CKPT_MAP:
        return ""
    path = ckpt_dir / _BLT_CKPT_MAP[mode][0]
    return file_sha256(path) if path.is_file() else ""


def _blt_item_cache_matches(item_file: Path, expected_stamp: dict) -> bool:
    """
    Return whether an existing BLT per-mode item cache JSON carries `expected_stamp`.
    """
    if not item_file.is_file():
        return False
    saved = json.loads(item_file.read_text(encoding="utf-8"))
    return saved.get("resume_stamp") == expected_stamp


def calibrate_blt_mean_hash(
    model,
    tokenizer,
    blt_mod,
    cal_texts: list[str],
    dev: torch.device,
    *,
    batch_size: int = 16,
    max_bytes: int = 512,
    orig_compute_hash=None,
) -> tuple[torch.Tensor, dict[str, object]]:
    """
    Calibrate Wang et al. (2026) constant Layer-0 byte-hash mean vector `mu` on disjoint unlabeled calibration docs.
    """
    d_enc = int(model.local_encoder.tok_embeddings.embedding_dim)
    acc = torch.zeros(d_enc, dtype=torch.float64)
    n_bytes = 0
    compute_fn = orig_compute_hash if orig_compute_hash is not None else blt_mod.compute_hash_embeddings
    for start in range(0, len(cal_texts), batch_size):
        tokens, valid, _ = _encode_byte_batch(tokenizer, cal_texts[start : start + batch_size], max_bytes, dev)
        vm_nb = valid.clone()
        vm_nb[:, 0] = False
        if not vm_nb.any():
            continue
        with torch.no_grad():
            base_emb = model.local_encoder.tok_embeddings(tokens)
            full_emb = compute_fn(
                tokens,
                model.local_encoder,
                model.encoder_hash_tok_embedding,
                model.encoder_hash_byte_group_nb_functions,
                model.encoder_hash_byte_group_size,
                model.encoder_hash_byte_group_vocab,
            )
            delta = (full_emb.float() - base_emb.float())[vm_nb]
            acc = acc + delta.to(device="cpu", dtype=torch.float64).sum(dim=0)
            n_bytes += int(vm_nb.sum().item())

    assert n_bytes > 0, "BLT mean_only calibration saw zero valid non-BOS bytes"
    mu = (acc / float(n_bytes)).to(torch.float32)
    mu_sha = hashlib.sha256(mu.numpy().tobytes()).hexdigest()
    meta: dict[str, object] = {
        "n_docs": len(cal_texts),
        "n_bytes": int(n_bytes),
        "max_bytes": int(max_bytes),
        "mu_l2_norm": float(mu.norm().item()),
        "mu_sha256": mu_sha,
    }
    return mu, meta


def _ensure_blt_mean_only(
    modes: list[str],
    args,
    model,
    tokenizer,
    blt_mod,
    dev: torch.device,
    state: dict,
) -> tuple[torch.Tensor | None, str]:
    """
    Lazily calibrate BLT `mean_only` vector on 64 disjoint `fw_cal` docs when `"mean_only"` is requested.
    """
    if "mean_only" not in modes:
        return None, ""
    fw_all = read_jsonl_rows(Path(args.data_dir) / "fineweb_edu_stream.jsonl", FINEWEB_CAL_END)
    cal_slice = fw_all[FINEWEB_CAL_START:FINEWEB_CAL_END]
    n_cal = 16 if args.smoke else min(64, len(cal_slice))
    cal_texts = [r["text"][:FINEWEB_CHAR_CAP] for r in cal_slice[:n_cal]]
    mu, cal_meta = calibrate_blt_mean_hash(model, tokenizer, blt_mod, cal_texts, dev, batch_size=min(args.batch_size, 16))
    state["mean_only_calibration"] = cal_meta
    print(f"[acl-blt] Calibrated mean_only on fw_cal: {json.dumps(cal_meta)}", flush=True)
    return mu, str(cal_meta["mu_sha256"])


def _build_blt_hook(
    mode: str,
    model,
    ckpt_dir: Path,
    blt_mod,
    dev: torch.device,
    *,
    mean_vec: torch.Tensor | None = None,
):
    """
    Construct the hash-embedding hook for one frozen ACL BLT mode (returning `None` only for unmodified `on`).
    """
    hash_fn = blt_mod.byte_group_hash_function
    if mode == "on":
        return None
    if mode == "off":
        return _SimpleBLTHashHook("off", 8, 1, hash_fn)
    if mode == "mean_only":
        return _SimpleBLTHashHook("mean_only", 8, 1, hash_fn, mean_vec=mean_vec)
    if mode == "int4_all":
        return _SimpleBLTHashHook("all", 4, 1, hash_fn)
    if mode == "int2_all":
        return _SimpleBLTHashHook("all", 2, 1, hash_fn)
    if mode == "order_le6_int4":
        return _SimpleBLTHashHook("all", 4, 1, hash_fn, max_ngram_order=6)
    if mode == "spacebyte_ffill_int4":
        return _SimpleBLTHashHook("spacebyte", 4, 1, hash_fn)
    if mode == "spacebyte_utf8_ffill_int4":
        return _SimpleBLTHashHook("spacebyte_utf8", 4, 1, hash_fn)
    if mode == "spacebyte_pred_utf8_ffill_int4":
        return _SimpleBLTHashHook("spacebyte_pred_utf8", 4, 1, hash_fn)
    if mode == "entropy_patch_ffill_int4":
        return _SimpleBLTHashHook("entropy_patch", 4, 1, hash_fn)

    stride = _parse_stride_mode(mode)
    if stride is not None:
        return _SimpleBLTHashHook("fixed_stride", 4, stride, hash_fn)

    assert mode in _BLT_CKPT_MAP, f"unknown BLT ACL mode: {mode}"
    fname, bits, carry_override = _BLT_CKPT_MAP[mode]
    d_model = int(model.local_encoder.tok_embeddings.embedding_dim)
    mod, _ = load_blt_brm_module(
        ckpt_dir / fname, d_model=d_model, bits=bits, device=dev, carry_mode_override=carry_override,
    )
    return _BLTComputeHashHook(mod, hash_fn)


def _get_or_compute_blt_patches(
    tokens: torch.Tensor,
    valid: torch.Tensor,
    patcher,
    dev: torch.device,
    patch_cache: dict | None,
    ckey: tuple,
    isolated_patching: bool,
) -> torch.Tensor:
    """
    Fetch or compute BLT `patch_lengths` using isolated per-row patching or batched patching.
    """
    if patch_cache is not None and ckey in patch_cache:
        return patch_cache[ckey].to(dev)
    if isolated_patching:
        patch_lengths = patch_blt_rows_isolated(tokens, valid, patcher, dev)
    else:
        patch_lengths, _ = patcher.patch(tokens, include_next_token=True)
    if patch_cache is not None and ckey[0]:
        patch_cache[ckey] = patch_lengths.cpu()
    return patch_lengths


def _score_blt_bpb_batch_rows(
    logits: torch.Tensor,
    tokens: torch.Tensor,
    valid: torch.Tensor,
    chunk: list[str],
    start: int,
    qwen_first_tok_bytes: list[int] | None,
    doc_nats: list[float],
    doc_bytes: list[int],
    doc_bpb: list[float],
    doc_matched_nats: list[float] | None,
) -> tuple[float, int, int, float, int]:
    """
    Accumulate exact per-document UTF-8 NLL, byte counts, char counts, and optional matched-byte NLL for one batch.
    """
    b_nats, b_bytes, b_chars, m_nats, m_bytes = 0.0, 0, 0, 0.0, 0
    for bi in range(len(chunk)):
        m = valid[bi, 1:]
        nb = int(m.sum().item())
        if nb <= 0:
            continue
        row_nlls = F.cross_entropy(logits[bi, :-1][m].float(), tokens[bi, 1:][m], reduction="none")
        nats, idx_g = float(row_nlls.sum().item()), start + bi
        doc_nats[idx_g], doc_bytes[idx_g], doc_bpb[idx_g] = nats, nb, nats / (nb * math.log(2.0))
        b_nats, b_bytes = b_nats + nats, b_bytes + nb
        b_chars += max(len(chunk[bi].encode("utf-8")[:nb].decode("utf-8", errors="ignore")), 1)
        if qwen_first_tok_bytes is not None and doc_matched_nats is not None:
            k_i = int(qwen_first_tok_bytes[idx_g])
            q_end = min(len(truncate_utf8_char_boundary(chunk[bi], 511).encode("utf-8")), nb)
            if q_end > k_i:
                mn = float(row_nlls[k_i:q_end].sum().item())
                doc_matched_nats[idx_g], m_nats, m_bytes = mn, m_nats + mn, m_bytes + (q_end - k_i)
    return b_nats, b_bytes, b_chars, m_nats, m_bytes


def _eval_blt_bpb_stream(
    model, tokenizer, patcher, blt_mod, hook, texts: list[str], batch_size: int,
    max_bytes: int = 512, patch_cache: dict | None = None, cache_tag: str = "",
    isolated_patching: bool = False, qwen_first_tok_bytes: list[int] | None = None,
) -> dict:
    """
    Evaluate exact UTF-8 BPB, per-doc nats/bytes, optional matched-byte Qwen readout, and realized lookup rate.
    """
    dev, orig_fn = blt_compute_device(model), blt_mod.compute_hash_embeddings
    if hook is not None:
        hook.reset_stats()
        blt_mod.compute_hash_embeddings = hook

    n = len(texts)
    doc_bpb, doc_nats, doc_bytes = [0.0] * n, [0.0] * n, [0] * n
    tot_nats, tot_bytes, tot_chars, matched_nats, matched_bytes = 0.0, 0, 0, 0.0, 0
    doc_matched_nats = [0.0] * n if qwen_first_tok_bytes is not None else None
    try:
        for bi_idx, start in enumerate(range(0, n, batch_size)):
            chunk = texts[start : start + batch_size]
            tokens, valid, _ = _encode_byte_batch(tokenizer, chunk, max_bytes, dev)
            with torch.no_grad():
                pl = _get_or_compute_blt_patches(tokens, valid, patcher, dev, patch_cache, (cache_tag, bool(isolated_patching), bi_idx), isolated_patching)
                if hook is not None:
                    hook.valid_mask = valid
                    if hasattr(hook, "patch_lengths"):
                        hook.patch_lengths = pl
                logits = model(tokens, patch_lengths=pl)
            bn, bb, bc, mn, mb = _score_blt_bpb_batch_rows(
                logits, tokens, valid, chunk, start, qwen_first_tok_bytes, doc_nats, doc_bytes, doc_bpb, doc_matched_nats,
            )
            tot_nats, tot_bytes, tot_chars = tot_nats + bn, tot_bytes + bb, tot_chars + bc
            matched_nats, matched_bytes = matched_nats + mn, matched_bytes + mb
    finally:
        if hook is not None:
            blt_mod.compute_hash_embeddings = orig_fn

    out = {
        "bpb": float(tot_nats / max(tot_bytes * math.log(2.0), 1e-12)),
        "doc_bpb": doc_bpb,
        "doc_nats": doc_nats,
        "doc_bytes": doc_bytes,
        "utf8_bytes": int(tot_bytes),
        "bytes_per_char": float(tot_bytes / max(tot_chars, 1)),
        "realized_lookup_rate": float(hook.realized_lookup_rate()) if hook is not None else 1.0,
        "physical_lookup_hits": int(getattr(hook, "physical_hits", getattr(hook, "hits", tot_bytes + n))) if hook is not None else int(tot_bytes + n),
        "lookup_total": int(getattr(hook, "total", tot_bytes + n)) if hook is not None else int(tot_bytes + n),
        "gathered_bytes_positions": int(hook.hits) if hook is not None else int(tot_bytes + n),
    }
    if doc_matched_nats is not None and matched_bytes > 0:
        out["matched_byte_bpb"] = float(matched_nats / (matched_bytes * math.log(2.0)))
        out["matched_utf8_bytes"] = int(matched_bytes)
        out["doc_nats_after_qwen_first_tok"] = doc_matched_nats
    return out


def _encode_blt_strict_continuations(tokenizer, prompts: list[str], continuations: list[str], max_bytes: int) -> tuple[list[list[int]], list[int]]:
    """
    Encode `(prompt, continuation)` pairs into BLT byte IDs matching Qwen4 trailing-space normalization and zero truncation.
    """
    full_seqs, p_lens = [], []
    for p, c in zip(prompts, continuations):
        if p.endswith(" ") and not c.startswith((" ", "\n")):
            p_clean = p.rstrip(" ")
            sep = " " if p_clean else ""
        else:
            p_clean = p
            sep = " " if (p_clean and not p_clean.endswith((" ", "\n")) and not c.startswith((" ", "\n"))) else ""
        f_toks = tokenizer.encode(f"{p_clean}{sep}{c}" if p_clean else c, add_bos=True, add_eos=False)
        p_toks = tokenizer.encode(p_clean, add_bos=True, add_eos=False) if p_clean else [int(tokenizer.bos_id)]
        assert len(f_toks) <= max_bytes, f"BLT sequence length {len(f_toks)} exceeds max_bytes={max_bytes}"
        assert len(f_toks) > len(p_toks), f"BLT continuation empty (full={len(f_toks)}, prompt={len(p_toks)})"
        full_seqs.append(f_toks)
        p_lens.append(len(p_toks))
    return full_seqs, p_lens


def _score_blt_continuations_strict(
    model,
    tokenizer,
    patcher,
    blt_mod,
    hook,
    prompts: list[str],
    continuations: list[str],
    batch_size: int,
    max_bytes: int = 1024,
    normalize_by_bytes: bool = True,
    patch_cache: dict | None = None,
    cache_tag: str = "",
    isolated_patching: bool = False,
) -> tuple[list[float], float]:
    """
    Score exact byte-level continuation NLL (or BPB) on BLT asserting ZERO truncation on every sequence.
    """
    assert len(prompts) == len(continuations)
    dev, orig_fn = blt_compute_device(model), blt_mod.compute_hash_embeddings
    if hook is not None:
        hook.reset_stats()
        blt_mod.compute_hash_embeddings = hook

    full_seqs, p_lens = _encode_blt_strict_continuations(tokenizer, prompts, continuations, max_bytes)
    order = sorted(range(len(full_seqs)), key=lambda i: len(full_seqs[i]))
    scores, fill_id = [0.0] * len(full_seqs), int(tokenizer.eos_id)
    try:
        for bi_idx, start in enumerate(range(0, len(order), batch_size)):
            idxs = order[start : start + batch_size]
            mlen = max(len(full_seqs[i]) for i in idxs)
            tokens = torch.full((len(idxs), mlen), fill_id, dtype=torch.long, device=dev)
            valid = torch.zeros((len(idxs), mlen), dtype=torch.bool, device=dev)
            for bi, orig_i in enumerate(idxs):
                s = full_seqs[orig_i]
                tokens[bi, : len(s)] = torch.tensor(s, dtype=torch.long, device=dev)
                valid[bi, : len(s)] = True
            ckey = (cache_tag, bool(isolated_patching), bi_idx)
            with torch.no_grad():
                patch_lengths = _get_or_compute_blt_patches(tokens, valid, patcher, dev, patch_cache, ckey, isolated_patching)
                if hook is not None:
                    hook.valid_mask = valid
                    if hasattr(hook, "patch_lengths"):
                        hook.patch_lengths = patch_lengths
                logits = model(tokens, patch_lengths=patch_lengths)
            for bi, orig_i in enumerate(idxs):
                cm = valid[bi, 1:].clone()
                cm[: max(p_lens[orig_i] - 1, 0)] = False
                assert cm.any(), f"Empty BLT continuation mask at idx={orig_i}"
                nll = float(F.cross_entropy(logits[bi, :-1][cm].float(), tokens[bi, 1:][cm], reduction="sum").item())
                scores[orig_i] = (nll / (int(cm.sum().item()) * math.log(2.0))) if normalize_by_bytes else nll
    finally:
        if hook is not None:
            blt_mod.compute_hash_embeddings = orig_fn
    return scores, float(hook.realized_lookup_rate()) if hook is not None else 1.0


def _eval_blt_mc(
    model,
    tokenizer,
    patcher,
    blt_mod,
    hook,
    rows: list[dict],
    ctx_key: str,
    batch_size: int,
    pert_key: str | None = None,
    patch_cache: dict | None = None,
    cache_tag: str = "",
    isolated_patching: bool = False,
) -> dict:
    """
    Evaluate variable-choice byte-normalized MC accuracy on BLT with zero-truncation assertion.
    """
    prompts, conts, counts, labels = [], [], [], []
    for r in rows:
        ctx = r["perturbations"][pert_key] if pert_key else r[ctx_key]
        prompts.extend([ctx] * len(r["endings"]))
        conts.extend(r["endings"])
        counts.append(len(r["endings"]))
        labels.append(int(r["label"]))
    scores, rate = _score_blt_continuations_strict(
        model,
        tokenizer,
        patcher,
        blt_mod,
        hook,
        prompts,
        conts,
        batch_size,
        max_bytes=4096,
        normalize_by_bytes=True,
        patch_cache=patch_cache,
        cache_tag=cache_tag,
        isolated_patching=isolated_patching,
    )
    hits, pos = [], 0
    for cnt, gold in zip(counts, labels):
        hits.append(int(int(np.argmin(scores[pos : pos + cnt])) == gold))
        pos += cnt
    return {
        "accuracy": float(np.mean(hits)),
        "n_items": len(hits),
        "per_item_correct": hits,
        "realized_lookup_rate": rate,
    }


def _eval_blt_xwinograd_zh(
    model,
    tokenizer,
    patcher,
    blt_mod,
    hook,
    rows: list[dict],
    batch_size: int,
    patch_cache: dict | None = None,
    isolated_patching: bool = False,
) -> dict:
    """
    Evaluate audited XWinograd-ZH on BLT via space-delimited suffix NLL, asserting identical suffix byte IDs.
    """
    prompts, conts = [], []
    for r in rows:
        p1, p2, suf = r["prefix"] + r["options"][0], r["prefix"] + r["options"][1], r["suffix"]
        sep1 = " " if (p1 and not p1.endswith((" ", "\n")) and not suf.startswith((" ", "\n"))) else ""
        sep2 = " " if (p2 and not p2.endswith((" ", "\n")) and not suf.startswith((" ", "\n"))) else ""
        s1 = tokenizer.encode(f"{p1}{sep1}{suf}", add_bos=True, add_eos=False)[len(tokenizer.encode(p1, add_bos=True, add_eos=False)) :]
        s2 = tokenizer.encode(f"{p2}{sep2}{suf}", add_bos=True, add_eos=False)[len(tokenizer.encode(p2, add_bos=True, add_eos=False)) :]
        if r["is_clean_483"]:
            assert s1 == s2, f"BLT XWinograd suffix byte mismatch on {r['item_id']}"
        prompts.extend([p1, p2])
        conts.extend([suf, suf])

    nlls, rate = _score_blt_continuations_strict(
        model,
        tokenizer,
        patcher,
        blt_mod,
        hook,
        prompts,
        conts,
        batch_size,
        max_bytes=512,
        normalize_by_bytes=False,
        patch_cache=patch_cache,
        cache_tag="xw",
        isolated_patching=isolated_patching,
    )
    hits_all = [int(int(np.argmin(nlls[2 * i : 2 * i + 2])) == r["label"]) for i, r in enumerate(rows)]
    clean_mask = [bool(r["is_clean_483"]) for r in rows]
    hits_clean = [h for h, ok in zip(hits_all, clean_mask) if ok]
    return {
        "accuracy_clean_483": float(np.mean(hits_clean)),
        "accuracy_official_504": float(np.mean(hits_all)),
        "n_clean": len(hits_clean),
        "n_official": len(hits_all),
        "per_item_correct_all": hits_all,
        "clean_mask": clean_mask,
        "realized_lookup_rate": rate,
    }


def _eval_blt_blimp(
    model,
    tokenizer,
    patcher,
    blt_mod,
    hook,
    rows: list[dict],
    batch_size: int,
    patch_cache: dict | None = None,
    isolated_patching: bool = False,
) -> dict:
    """
    Evaluate BOS-conditioned BLiMP minimal pairs on BLT with equal-byte-length sensitivity.
    """
    prompts = ["" for _ in rows for _ in range(2)]
    conts = [s for r in rows for s in (r["sentence_good"], r["sentence_bad"])]
    nlls, rate = _score_blt_continuations_strict(
        model,
        tokenizer,
        patcher,
        blt_mod,
        hook,
        prompts,
        conts,
        batch_size,
        max_bytes=256,
        normalize_by_bytes=False,
        patch_cache=patch_cache,
        cache_tag="blimp",
        isolated_patching=isolated_patching,
    )
    hits = [int(nlls[2 * i] < nlls[2 * i + 1]) for i in range(len(rows))]
    eq_mask = [bool(r["equal_byte_len"]) for r in rows]
    eq_hits = [h for h, ok in zip(hits, eq_mask) if ok]
    by_p: dict[str, list[int]] = {}
    for r, h in zip(rows, hits):
        by_p.setdefault(r["paradigm"], []).append(h)
    return {
        "accuracy_all": float(np.mean(hits)),
        "accuracy_paradigm_macro": float(np.mean([np.mean(v) for v in by_p.values()])),
        "accuracy_equal_byte": float(np.mean(eq_hits)) if eq_hits else None,
        "n_items": len(hits),
        "n_equal_byte": len(eq_hits),
        "per_item_correct": hits,
        "equal_byte_mask": eq_mask,
        "realized_lookup_rate": rate,
    }


def _blt_contrasts_for_model(model_id: str) -> tuple[tuple[str, str], ...]:
    """
    Return the prespecified contrast roster for `facebook/blt-7b` vs `facebook/blt-1b`.
    """
    return BLT_7B_CONTRASTS if "7b" in str(model_id).lower() else BLT_CONTRASTS


def _compute_blt_contrasts(
    per_mode: dict[str, list[float]],
    n_reps: int,
    cluster_ids: list[str] | None = None,
    contrasts: tuple[tuple[str, str], ...] = BLT_CONTRASTS,
) -> dict:
    """
    Compute paired cluster-bootstrap CIs, Holm-adjusted p-values, family size, and conditional retention for BLT.
    """
    out, pvals, skipped = {}, {}, []
    for a, b in contrasts:
        key = f"{a}__minus__{b}"
        if a in per_mode and b in per_mode:
            st = bootstrap_paired_delta(per_mode[a], per_mode[b], cluster_ids=cluster_ids, n_reps=n_reps)
            out[key] = st
            pvals[key] = float(st["p_value"])
        else:
            skipped.append(key)
    for k, ap in holm_adjust(pvals).items():
        out[k]["p_holm"] = ap
    ret = {}
    if "on" in per_mode and "off" in per_mode:
        for m, vec in per_mode.items():
            if m not in ("on", "off"):
                ret[m] = conditional_gap_retention(vec, per_mode["on"], per_mode["off"], cluster_ids=cluster_ids, n_reps=n_reps)
    return {
        "holm_family_size": len(pvals),
        "skipped_contrasts": skipped,
        "contrasts": out,
        "conditional_retention": ret,
    }


def _compute_blt_ratio_contrasts(
    per_mode_nats: dict[str, list[float]],
    doc_bytes: list[int],
    n_reps: int,
    cluster_ids: list[str] | None = None,
    contrasts: tuple[tuple[str, str], ...] = BLT_CONTRASTS,
) -> dict:
    """
    Compute byte-weighted ratio-of-sums BPB bootstrap contrasts, Holm-adjusted p-values, and retention for BLT.
    """
    out, pvals, skipped = {}, {}, []
    for a, b in contrasts:
        key = f"{a}__minus__{b}"
        if a in per_mode_nats and b in per_mode_nats:
            st = bootstrap_paired_ratio_delta(
                per_mode_nats[a], per_mode_nats[b], doc_bytes, cluster_ids=cluster_ids, n_reps=n_reps,
            )
            out[key] = st
            pvals[key] = float(st["p_value"])
        else:
            skipped.append(key)
    for k, ap in holm_adjust(pvals).items():
        out[k]["p_holm"] = ap
    ret = {}
    if "on" in per_mode_nats and "off" in per_mode_nats:
        for m, vec in per_mode_nats.items():
            if m not in ("on", "off"):
                ret[m] = conditional_gap_retention_ratio(
                    vec, per_mode_nats["on"], per_mode_nats["off"], doc_bytes, cluster_ids=cluster_ids, n_reps=n_reps,
                )
    return {
        "holm_family_size": len(pvals),
        "skipped_contrasts": skipped,
        "contrasts": out,
        "conditional_retention": ret,
    }


def _compute_blt_auroc_contrasts(
    per_mode_scores: dict[str, list[float]],
    labels: list[int],
    cluster_ids: list[str],
    n_reps: int,
    contrasts: tuple[tuple[str, str], ...] = BLT_CONTRASTS,
) -> dict:
    """
    Compute paired cluster-bootstrap CIs and rank-transformed randomization p-values for BLT WiC cosine AUROC.
    """
    y_arr = np.asarray(labels, dtype=np.int64)
    out, pvals, skipped = {}, {}, []
    for a, b in contrasts:
        key = f"{a}__minus__{b}"
        if a in per_mode_scores and b in per_mode_scores:
            st = paired_cluster_test_auroc(
                np.asarray(per_mode_scores[a], dtype=np.float64),
                np.asarray(per_mode_scores[b], dtype=np.float64),
                y_arr,
                cluster_ids,
                n_reps=n_reps,
            )
            out[key] = st
            pvals[key] = float(st["p_value"])
        else:
            skipped.append(key)
    for k, ap in holm_adjust(pvals).items():
        out[k]["p_holm"] = ap
    return {
        "holm_family_size": len(pvals),
        "skipped_contrasts": skipped,
        "contrasts": out,
    }


def _eval_blt_shared_domains(
    args,
    model,
    tokenizer,
    patcher,
    blt_mod,
    hook,
    domains: dict,
    patch_cache: dict,
    isolated_patching: bool,
    qwen_first_tok_map: dict[str, list[int]] | None,
    mode_items: dict,
) -> dict:
    """
    Evaluate all 7 Pass-A BPB domains on BLT and record per-doc BPB, nats, and byte counts.
    """
    dom_summary = {}
    for dname, dtexts in domains.items():
        q_k = qwen_first_tok_map.get(dname) if qwen_first_tok_map is not None else None
        dr = _eval_blt_bpb_stream(
            model, tokenizer, patcher, blt_mod, hook, dtexts, args.batch_size,
            patch_cache=patch_cache, cache_tag=f"dom_{dname}",
            isolated_patching=isolated_patching, qwen_first_tok_bytes=q_k,
        )
        mode_items[f"bpb_{dname}"] = dr.pop("doc_bpb")
        mode_items[f"nats_{dname}"] = dr.pop("doc_nats")
        mode_items[f"bytes_{dname}"] = dr.pop("doc_bytes")
        if "doc_nats_after_qwen_first_tok" in dr:
            mode_items[f"matched_nats_{dname}"] = dr.pop("doc_nats_after_qwen_first_tok")
        dom_summary[dname] = dr
    return dom_summary


def _load_shared_partial(partial_file: Path | None, mode_stamp: dict | None, resume: bool) -> tuple[dict, dict]:
    """
    Reload matching subtask partial state for one Pass-A BLT mode when resuming across VM evictions.
    """
    if not (resume and partial_file is not None and partial_file.is_file()):
        return {}, {}
    saved = json.loads(partial_file.read_text(encoding="utf-8"))
    if mode_stamp is not None and saved.get("resume_stamp") != mode_stamp:
        return {}, {}
    return dict(saved.get("summary", {})), dict(saved.get("items", {}))


def _persist_shared_partial(partial_file: Path | None, mode_stamp: dict | None, summary: dict, items: dict) -> None:
    """
    Atomically save completed Pass-A subtasks so mid-mode preemptions resume without losing finished blocks.
    """
    if partial_file is not None:
        _save_json_atomic(partial_file, {"resume_stamp": mode_stamp, "summary": summary, "items": items})


def _eval_blt_core_downstream(
    args,
    mode: str,
    model,
    tokenizer,
    patcher,
    blt_mod,
    hook,
    data: dict,
    patch_cache: dict,
    isolated_patching: bool,
    partial_file: Path | None,
    mode_stamp: dict | None,
    summary_part: dict,
    mode_items: dict,
    t0: float,
) -> dict:
    """
    Evaluate clean HellaSwag, ARC-Challenge, XWinograd-ZH, and BLiMP with per-subtask partial checkpoints.
    """
    hs_res = dict(summary_part.get("hellaswag", {}))
    if "clean" not in hs_res:
        pr = _eval_blt_mc(
            model, tokenizer, patcher, blt_mod, hook, data["hs_rows"], "ctx_clean", args.batch_size,
            pert_key=None, patch_cache=patch_cache, cache_tag="hs_clean", isolated_patching=isolated_patching,
        )
        mode_items["hs_clean"] = pr.pop("per_item_correct")
        hs_res["clean"] = pr
        summary_part["hellaswag"] = hs_res
        _persist_shared_partial(partial_file, mode_stamp, summary_part, mode_items)
        print(f"[blt-shared:{mode}] hs_clean done ({time.time() - t0:.0f}s) HS-C={hs_res['clean']['accuracy']*100:.1f}%", flush=True)

    if "arc_challenge" not in summary_part:
        arc = _eval_blt_mc(model, tokenizer, patcher, blt_mod, hook, data["arc_rows"], "ctx", args.batch_size, patch_cache=patch_cache, cache_tag="arc", isolated_patching=isolated_patching)
        mode_items["arc"] = arc.pop("per_item_correct")
        summary_part["arc_challenge"] = arc
        _persist_shared_partial(partial_file, mode_stamp, summary_part, mode_items)

    if "xwinograd_zh" not in summary_part:
        xw = _eval_blt_xwinograd_zh(model, tokenizer, patcher, blt_mod, hook, data["xw_rows"], args.batch_size, patch_cache=patch_cache, isolated_patching=isolated_patching)
        mode_items["xw_all"] = xw.pop("per_item_correct_all")
        mode_items["xw_clean"] = [h for h, ok in zip(mode_items["xw_all"], xw.pop("clean_mask")) if ok]
        summary_part["xwinograd_zh"] = xw
        _persist_shared_partial(partial_file, mode_stamp, summary_part, mode_items)
        print(f"[blt-shared:{mode}] arc+xw done ({time.time() - t0:.0f}s) ARC={summary_part['arc_challenge']['accuracy']*100:.1f}% XW={xw['accuracy_clean_483']*100:.1f}%", flush=True)

    if "blimp" not in summary_part:
        blimp = _eval_blt_blimp(model, tokenizer, patcher, blt_mod, hook, data["blimp_rows"], args.batch_size * 2, patch_cache=patch_cache, isolated_patching=isolated_patching)
        mode_items["blimp_all"] = blimp.pop("per_item_correct")
        mode_items["blimp_eq"] = [h for h, ok in zip(mode_items["blimp_all"], blimp.pop("equal_byte_mask")) if ok]
        summary_part["blimp"] = blimp
        _persist_shared_partial(partial_file, mode_stamp, summary_part, mode_items)
        print(f"[blt-shared:{mode}] blimp done ({time.time() - t0:.0f}s) BLiMP={blimp['accuracy_all']*100:.1f}%", flush=True)
    return hs_res


def _eval_blt_one_mode(
    args,
    mode: str,
    model,
    tokenizer,
    patcher,
    blt_mod,
    dev,
    data: dict,
    perts: tuple[str, ...],
    patch_cache: dict,
    isolated_patching: bool = False,
    qwen_first_tok_map: dict[str, list[int]] | None = None,
    partial_file: Path | None = None,
    mode_stamp: dict | None = None,
    mean_vec: torch.Tensor | None = None,
) -> tuple[dict, dict]:
    """
    Evaluate one Meta BLT mode across Pass A with per-subtask partial checkpointing (`domains`, `hs`, `arc`, `xw`, `blimp`).
    """
    t0 = time.time()
    hook = _build_blt_hook(mode, model, Path(args.ckpt_dir), blt_mod, dev, mean_vec=mean_vec)
    summary_part, mode_items = _load_shared_partial(partial_file, mode_stamp, args.resume)

    if "domains" not in summary_part:
        summary_part["domains"] = _eval_blt_shared_domains(
            args, model, tokenizer, patcher, blt_mod, hook, data["domains"], patch_cache,
            isolated_patching, qwen_first_tok_map, mode_items,
        )
        _persist_shared_partial(partial_file, mode_stamp, summary_part, mode_items)
        print(f"[blt-shared:{mode}] domains done ({time.time() - t0:.0f}s) EN={summary_part['domains']['fineweb_en']['bpb']:.3f}", flush=True)

    hs_res = _eval_blt_core_downstream(
        args, mode, model, tokenizer, patcher, blt_mod, hook, data, patch_cache,
        isolated_patching, partial_file, mode_stamp, summary_part, mode_items, t0,
    )

    for pert in perts:
        if pert in hs_res:
            continue
        pr = _eval_blt_mc(
            model, tokenizer, patcher, blt_mod, hook, data["hs_rows"], "ctx_clean", args.batch_size,
            pert_key=pert, patch_cache=patch_cache, cache_tag=f"hs_{pert}", isolated_patching=isolated_patching,
        )
        mode_items[f"hs_{pert}"] = pr.pop("per_item_correct")
        hs_res[pert] = pr
        summary_part["hellaswag"] = hs_res
        _persist_shared_partial(partial_file, mode_stamp, summary_part, mode_items)
        print(f"[blt-shared:{mode}] hs_{pert} done ({time.time() - t0:.0f}s) acc={pr['accuracy']*100:.1f}%", flush=True)

    summary = {
        "domains": summary_part["domains"],
        "hellaswag": hs_res,
        "arc_challenge": summary_part["arc_challenge"],
        "xwinograd_zh": summary_part["xwinograd_zh"],
        "blimp": summary_part["blimp"],
        "elapsed_seconds": float(time.time() - t0),
    }
    return summary, mode_items


def _load_blt_suite_data(args) -> tuple[dict, dict]:
    """
    Load all five frozen Pass-A ACL BLT datasets and assemble their SHA-256 manifests.
    """
    domains, dom_man = load_seven_stream_bpb_eval(Path(args.data_dir), docs_per_stream=16 if args.smoke else args.bpb_docs, seed=args.seed)
    hs_rows, hs_man = load_noisy_hellaswag_balanced(n_items=24 if args.smoke else args.hellaswag_n, seed=args.seed)
    arc_rows, arc_man = load_arc_challenge_full()
    xw_rows, xw_man = load_xwinograd_zh_audited()
    blimp_rows, blimp_man = load_blimp_audited(per_paradigm=2 if args.smoke else args.blimp_per_paradigm, seed=args.seed)
    if args.smoke:
        arc_rows, xw_rows = arc_rows[:24], xw_rows[:32]
    data = {
        "domains": domains,
        "hs_rows": hs_rows,
        "arc_rows": arc_rows,
        "xw_rows": xw_rows,
        "blimp_rows": blimp_rows,
    }
    manifests = {
        "domains": dom_man,
        "noisy_hellaswag": hs_man,
        "arc_challenge": arc_man,
        "xwinograd_zh": xw_man,
        "blimp": blimp_man,
    }
    return data, manifests


def _load_blt_axis_data(args) -> tuple[dict, dict]:
    """
    Load Pass-B (`axis`) datasets for BLT-7B: PopQA 15-shot, MMLU-Redux 2.0, and RACE-High.
    """
    demos, popqa_rows, pop_man = load_popqa_stratified_1600(per_quartile=8 if args.smoke else 400, seed=args.seed)
    mmlu_rows, mmlu_man = load_mmlu_redux_clean()
    race_rows, race_man = load_race_high_full()
    if args.smoke:
        mmlu_rows, race_rows = mmlu_rows[:24], race_rows[:24]
    return (
        {"demos": demos, "popqa_rows": popqa_rows, "mmlu_rows": mmlu_rows, "race_rows": race_rows},
        {"popqa": pop_man, "mmlu_redux": mmlu_man, "race_high": race_man},
    )


def _load_blt_repr_data(args) -> tuple[dict, dict, list[str]]:
    """
    Load Pass-C (`repr`) datasets for BLT-7B: Few-NERD, WiC train->val, official FLORES+, optional PAWS.
    """
    fn_rows, fn_man = load_few_nerd_unique_4000(per_type=8 if args.smoke else 500, seed=args.seed)
    wic_tr, wic_va, wic_man = load_wic_train_val()
    flores_texts, flores_clusters, flores_man = load_flores_official_multilang(Path(args.data_dir) / "flores_cache")
    if args.smoke:
        wic_tr, wic_va = wic_tr[:64], wic_va[:64]
        flores_texts = {k: v[:32] for k, v in flores_texts.items()}
        flores_clusters = flores_clusters[:32]

    paws_tr, paws_va, paws_man = (
        load_paws_train_val(max_train=64 if args.smoke else 5000, seed=args.seed)
        if args.include_paws
        else ([], [], {})
    )
    if args.include_paws and args.smoke:
        paws_va = paws_va[:64]
    data = {
        "fn_rows": fn_rows,
        "wic_tr": wic_tr,
        "wic_va": wic_va,
        "flores_texts": flores_texts,
        "paws_tr": paws_tr,
        "paws_va": paws_va,
    }
    manifests = {
        "few_nerd": fn_man,
        "wic": wic_man,
        "flores": flores_man,
        "paws": paws_man,
    }
    return data, manifests, flores_clusters


def _verify_and_recover_stream_nats(
    dname: str,
    raw_texts: list[str],
    modes: list[str],
    source: dict,
    cached: dict[str, dict],
) -> tuple[list[int], dict[str, list[float]], float]:
    """
    Recover exact per-doc nats from stored `doc_bpb`, asserting exact `utf8_bytes` and `< 1e-12` BPB parity.
    """
    ln2 = math.log(2.0)
    nb_vec = [min(len(t.encode("utf-8")), 511) for t in raw_texts]
    sum_nb = int(sum(nb_vec))
    nats_by_mode: dict[str, list[float]] = {}
    stream_max_err = 0.0
    for mode in modes:
        stored = source["modes"][mode]["domains"][dname]
        assert sum_nb == int(stored["utf8_bytes"]), f"utf8_bytes mismatch on {mode}/{dname}: {sum_nb} != {stored['utf8_bytes']}"
        doc_bpb = cached[mode][f"bpb_{dname}"]
        assert len(doc_bpb) == len(nb_vec), f"doc count mismatch on {mode}/{dname}: {len(doc_bpb)} != {len(nb_vec)}"
        nats_vec = [float(b) * float(nb) * ln2 for b, nb in zip(doc_bpb, nb_vec)]
        err = abs(float(sum(nats_vec) / (sum_nb * ln2)) - float(stored["bpb"]))
        assert err < 1e-12, f"BPB parity failed on {mode}/{dname}: err={err:.3e}"
        stream_max_err = max(stream_max_err, err)
        nats_by_mode[mode] = nats_vec
    return nb_vec, nats_by_mode, stream_max_err


def recompute_blt_suite_stats_offline(
    source_json: Path,
    per_item_dir: Path,
    data_dir: Path,
    out_path: Path,
    n_reps: int = 10000,
    seed: int = 42,
    bpb_docs: int = 500,
) -> dict:
    """
    Recompute exact byte-weighted ratio-of-sums BPB bootstrap CIs offline from a frozen BLT suite JSON without GPU.
    """
    source = json.loads(source_json.read_text(encoding="utf-8"))
    is_merged = "passes" in source and "shared" in source["passes"]
    shared_block = source["passes"]["shared"] if is_merged else source
    domains, _ = load_seven_stream_bpb_eval(data_dir, docs_per_stream=bpb_docs, seed=seed)
    modes = list(shared_block["modes"])
    cached = {m: json.loads((per_item_dir / f"{m}.json").read_text(encoding="utf-8")) for m in modes if (per_item_dir / f"{m}.json").is_file()}
    assert len(cached) == len(modes), f"missing per_item files in {per_item_dir}: {len(cached)}/{len(modes)}"

    contrasts = _blt_contrasts_for_model(source.get("model_id", "facebook/blt-1b"))
    boot_stats = dict(shared_block.get("bootstrap_stats", {}))
    verification: dict[str, dict] = {}
    max_bpb_err = 0.0
    for dname, raw_texts in domains.items():
        nb_vec, nats_by_mode, s_err = _verify_and_recover_stream_nats(dname, raw_texts, modes, shared_block, cached)
        max_bpb_err = max(max_bpb_err, s_err)
        boot_stats[f"bpb_{dname}"] = _compute_blt_ratio_contrasts(nats_by_mode, nb_vec, n_reps=n_reps, cluster_ids=None, contrasts=contrasts)
        verification[dname] = {"utf8_bytes": int(sum(nb_vec)), "n_modes": len(modes), "max_bpb_abs_diff": s_err}

    recomputed_payload = {
        **source,
        "recomputed_bpb_verification": {"source_json": str(source_json), "per_item_dir": str(per_item_dir), "max_bpb_abs_diff": max_bpb_err, "by_stream": verification},
        "runtime_env": collect_runtime_env_metadata(),
    }
    if is_merged:
        recomputed_payload["passes"] = {**source["passes"], "shared": {**shared_block, "bootstrap_stats": boot_stats}}
    else:
        recomputed_payload["bootstrap_stats"] = boot_stats
    _save_json_atomic(out_path, recomputed_payload)
    return recomputed_payload


def _build_blt_shared_bootstrap(
    per_item_dir: Path,
    modes: list[str],
    domain_names: list[str],
    model_id: str,
    n_reps: int,
    blimp_rows: list[dict] | None = None,
) -> dict:
    """
    Compute equal-weight task contrasts (67-paradigm clustered on BLiMP) and ratio-of-sums BPB contrasts for BLT Pass A.
    """
    contrasts = _blt_contrasts_for_model(model_id)
    cached = {m: json.loads((per_item_dir / f"{m}.json").read_text(encoding="utf-8")) for m in modes if (per_item_dir / f"{m}.json").is_file()}
    blimp_all_cids = [r["paradigm"] for r in blimp_rows] if blimp_rows else None
    blimp_eq_cids = [r["paradigm"] for r in blimp_rows if r["equal_byte_len"]] if blimp_rows else None
    mean_keys = ("hs_clean", *(f"hs_{p}" for p in NOISY_PERTURBATIONS), "arc", "xw_clean", "xw_all", "blimp_all", "blimp_eq")
    cluster_map = {"blimp_all": blimp_all_cids, "blimp_eq": blimp_eq_cids}
    boot_stats = {
        tk: _compute_blt_contrasts(
            {m: v[tk] for m, v in cached.items() if tk in v and v[tk]},
            n_reps=n_reps,
            cluster_ids=cluster_map.get(tk),
            contrasts=contrasts,
        )
        for tk in mean_keys if any(tk in v for v in cached.values())
    }
    if any("blimp_all" in v and v["blimp_all"] for v in cached.values()):
        boot_stats["blimp_all_item_level"] = _compute_blt_contrasts(
            {m: v["blimp_all"] for m, v in cached.items() if "blimp_all" in v and v["blimp_all"]},
            n_reps=n_reps,
            cluster_ids=None,
            contrasts=contrasts,
        )
    for dname in domain_names:
        n_key, b_key = f"nats_{dname}", f"bytes_{dname}"
        nats_by_mode = {m: v[n_key] for m, v in cached.items() if n_key in v and v[n_key]}
        ref_bytes = next((v[b_key] for v in cached.values() if b_key in v and v[b_key]), None)
        if nats_by_mode and ref_bytes is not None:
            boot_stats[f"bpb_{dname}"] = _compute_blt_ratio_contrasts(nats_by_mode, ref_bytes, n_reps=n_reps, cluster_ids=None, contrasts=contrasts)
    return boot_stats


def _run_blt_shared_pass(args, model, tokenizer, patcher, blt_mod, dev, runtime_env: dict, preloaded: tuple[dict, dict] | None = None) -> dict:
    """
    Run Pass A (`shared`) on Meta BLT with atomic per-mode persistence and ratio-of-sums BPB bootstrap CIs.
    """
    out_dir = Path(args.out_dir)
    out_path = out_dir / f"{model_slug_from_id(args.model_id)}_acl_suite.json"
    per_item_dir = out_dir / "per_item"
    per_item_dir.mkdir(parents=True, exist_ok=True)

    isolated = resolve_blt_isolated_patching(args.isolated_patching, "shared")
    data, manifests = preloaded if preloaded is not None else _load_blt_suite_data(args)
    manifests["bpb_protocol"] = {
        "prefix_policy": "raw_blt_encode_bos_prefix_512_tokens_511_bytes",
        "isolated_patching": isolated,
        "bos_asymmetry_note": "BLT scores bytes 0..nb-1 conditioned on BOS; Qwen scores tokens 1..L-1 conditioned on first token 0.",
    }
    qwen_map_path = Path(args.qwen_first_tok_bytes_json) if args.qwen_first_tok_bytes_json else None
    qwen_map_sha = file_sha256(qwen_map_path) if (qwen_map_path is not None and qwen_map_path.is_file()) else ""
    pass_stamp = {
        "model_id": args.model_id, "pass": "shared", "smoke": bool(args.smoke),
        "isolated_patching": isolated, "dataset_sha256": json_sha256(manifests),
        "qwen_first_tok_bytes_sha256": qwen_map_sha,
        "transformers_git_sha": runtime_env["transformers_git_sha"],
    }
    state = validate_or_init_resume_state(out_path, args.resume, args.model_id, pass_stamp, lambda: {"modes": {}})
    state["manifests"], state["runtime_env"] = manifests, runtime_env
    qwen_k_map = json.loads(qwen_map_path.read_text(encoding="utf-8")).get("first_tok_bytes") if qwen_map_path else None

    default_modes = BLT_7B_SHARED_MODES if "7b" in args.model_id.lower() else BLT_ACL_MODES
    modes = [m.strip() for m in args.modes.split(",") if m.strip()] if args.modes else list(BLT_SMOKE_MODES if args.smoke else default_modes)
    perts = ("drop", "antspeak") if args.smoke else NOISY_PERTURBATIONS
    mean_vec, mean_sha = _ensure_blt_mean_only(modes, args, model, tokenizer, blt_mod, dev, state)
    patch_cache: dict = {}

    for mode in modes:
        item_file = per_item_dir / f"{mode}.json"
        partial_file = per_item_dir / f"partial_{mode}.json"
        mode_stamp = {**pass_stamp, "ckpt_sha256": _blt_mode_ckpt_sha256(mode, Path(args.ckpt_dir))}
        if mode == "mean_only" and mean_sha:
            mode_stamp["mean_only_mu_sha256"] = mean_sha
        if args.resume and mode in state["modes"] and _blt_item_cache_matches(item_file, mode_stamp):
            continue
        summary, mode_items = _eval_blt_one_mode(
            args, mode, model, tokenizer, patcher, blt_mod, dev, data, perts, patch_cache,
            isolated_patching=isolated, qwen_first_tok_map=qwen_k_map,
            partial_file=partial_file, mode_stamp=mode_stamp, mean_vec=mean_vec,
        )
        mode_items["resume_stamp"] = mode_stamp
        _save_json_atomic(item_file, mode_items)
        if partial_file.is_file():
            partial_file.unlink()
        state["modes"][mode] = summary
        _save_json_atomic(out_path, state)
        print(f"[blt-shared] {mode}: EN={summary['domains']['fineweb_en']['bpb']:.3f} HS={summary['hellaswag']['clean']['accuracy']:.3f} ARC={summary['arc_challenge']['accuracy']:.3f} XW483={summary['xwinograd_zh']['accuracy_clean_483']:.3f} BLiMP={summary['blimp']['accuracy_all']:.3f}", flush=True)
        _release_gpu_memory()

    state["bootstrap_stats"] = _build_blt_shared_bootstrap(
        per_item_dir,
        list(state["modes"]),
        list(data["domains"]),
        args.model_id,
        1000 if args.smoke else args.n_reps,
        blimp_rows=data["blimp_rows"],
    )
    _save_json_atomic(out_path, state)
    mirror_output_dir(out_dir)
    return state


def _eval_blt_axis_mode(
    args,
    mode: str,
    model,
    tokenizer,
    patcher,
    blt_mod,
    dev,
    data: dict,
    patch_cache: dict,
    partial_file: Path,
    mode_stamp: dict,
    isolated_patching: bool = True,
    mean_vec: torch.Tensor | None = None,
) -> tuple[dict, dict]:
    """
    Evaluate one BLT mode across PopQA 15-shot, MMLU-Redux 2.0, and RACE-High with per-subtask checkpointing.
    """
    t0 = time.time()
    part = json.loads(partial_file.read_text(encoding="utf-8")) if (args.resume and partial_file.is_file()) else {}
    if part.get("resume_stamp") != mode_stamp:
        part = {}
    summary_part, items_part = dict(part.get("summary", {})), dict(part.get("items", {}))
    hook = _build_blt_hook(mode, model, Path(args.ckpt_dir), blt_mod, dev, mean_vec=mean_vec)

    if "popqa" not in summary_part:
        popqa = score_blt_popqa(model, tokenizer, patcher, blt_mod, hook, data["demos"], data["popqa_rows"], batch_size=args.long_batch_size, prompt_patch_cache=patch_cache)
        items_part.update({"popqa_strict_em": popqa.pop("per_item_strict_em"), "popqa_first_line": popqa.pop("per_item_first_line"), "popqa_generations": popqa.pop("generations")})
        summary_part["popqa"] = popqa
        _save_json_atomic(partial_file, {"resume_stamp": mode_stamp, "summary": summary_part, "items": items_part})

    for task_key, rows_key, tag, cor_k, pred_k in (("mmlu_redux", "mmlu_rows", "mmlu", "mmlu_correct", "mmlu_pred"), ("race_high", "race_rows", "race", "race_correct", "race_pred")):
        if task_key not in summary_part:
            res = score_blt_single_letter_mc(
                model, tokenizer, patcher, blt_mod, hook, data[rows_key],
                batch_size=args.long_batch_size, max_bytes=32768, patch_cache=patch_cache, cache_tag=tag, isolated_patching=isolated_patching,
            )
            items_part[cor_k], items_part[pred_k] = res.pop("per_item_correct"), res.pop("per_item_pred")
            summary_part[task_key] = res
            _save_json_atomic(partial_file, {"resume_stamp": mode_stamp, "summary": summary_part, "items": items_part})

    summary_part["elapsed_seconds"] = float(time.time() - t0)
    return summary_part, items_part


def _run_blt_axis_pass(args, model, tokenizer, patcher, blt_mod, dev, runtime_env: dict) -> dict:
    """
    Run Pass B (`axis`) on Meta BLT-7B: PopQA 15-shot, MMLU-Redux 2.0, and RACE-High.
    """
    out_dir = Path(args.out_dir)
    out_path, per_item_dir = out_dir / "blt_acl_pass_axis.json", out_dir / "per_item" / "axis"
    per_item_dir.mkdir(parents=True, exist_ok=True)

    isolated = resolve_blt_isolated_patching(args.isolated_patching, "axis")
    data, manifests = _load_blt_axis_data(args)
    pass_stamp = {
        "model_id": args.model_id, "pass": "axis", "smoke": bool(args.smoke),
        "isolated_patching": isolated, "dataset_sha256": json_sha256(manifests),
        "transformers_git_sha": runtime_env["transformers_git_sha"],
    }
    state = validate_or_init_resume_state(out_path, args.resume, args.model_id, pass_stamp, lambda: {"modes": {}})
    state["manifests"], state["runtime_env"] = manifests, runtime_env

    if "longest_prompt_probe" not in state:
        state["longest_prompt_probe"] = probe_blt_longest_prompt_vram(model, tokenizer, patcher, data["mmlu_rows"] + data["race_rows"], dev)
    if "mc_single_pass_parity" not in state:
        state["mc_single_pass_parity"] = verify_blt_single_pass_mc_parity(model, tokenizer, patcher, blt_mod, None, data["mmlu_rows"], dev, n_items=16)
        _save_json_atomic(out_path, state)

    modes = [m.strip() for m in args.modes.split(",") if m.strip()] if args.modes else list(BLT_SMOKE_MODES if args.smoke else BLT_AXIS_MODES)
    mean_vec, mean_sha = _ensure_blt_mean_only(modes, args, model, tokenizer, blt_mod, dev, state)
    patch_cache: dict = {}
    for mode in modes:
        item_file, partial_file = per_item_dir / f"{mode}.json", per_item_dir / f"{mode}.partial.json"
        mode_stamp = {**pass_stamp, "ckpt_sha256": _blt_mode_ckpt_sha256(mode, Path(args.ckpt_dir))}
        if mode == "mean_only" and mean_sha:
            mode_stamp["mean_only_mu_sha256"] = mean_sha
        if args.resume and mode in state["modes"] and _blt_item_cache_matches(item_file, mode_stamp):
            continue
        summary, mode_items = _eval_blt_axis_mode(args, mode, model, tokenizer, patcher, blt_mod, dev, data, patch_cache, partial_file, mode_stamp, isolated_patching=isolated, mean_vec=mean_vec)
        mode_items["resume_stamp"] = mode_stamp
        _save_json_atomic(item_file, mode_items)
        partial_file.unlink(missing_ok=True)
        state["modes"][mode] = summary
        state["manifests"]["n_items_over_4096_patches"] = {k: int(summary[k].get("n_items_over_4096_patches", 0)) for k in ("popqa", "mmlu_redux", "race_high")}
        _save_json_atomic(out_path, state)
        print(f"[blt-axis] {mode}: PopQA_EM={summary['popqa']['strict_alias_em']:.3f} MMLU={summary['mmlu_redux']['accuracy_micro']:.3f} RACE={summary['race_high']['accuracy_micro']:.3f}", flush=True)
        _release_gpu_memory()

    n_reps, contrasts = (1000 if args.smoke else args.n_reps), _blt_contrasts_for_model(args.model_id)
    cached = {m: json.loads((per_item_dir / f"{m}.json").read_text(encoding="utf-8")) for m in state["modes"] if (per_item_dir / f"{m}.json").is_file()}
    boot_specs = (("popqa_strict_em", None), ("popqa_first_line", None), ("mmlu_correct", [r["cluster_id"] for r in data["mmlu_rows"]]), ("race_correct", [r["cluster_id"] for r in data["race_rows"]]))
    state["bootstrap_stats"] = {tk: _compute_blt_contrasts({m: v[tk] for m, v in cached.items() if tk in v}, n_reps=n_reps, cluster_ids=cids, contrasts=contrasts) for tk, cids in boot_specs if any(tk in v for v in cached.values())}
    _save_json_atomic(out_path, state)
    mirror_output_dir(out_dir)
    return state


def _strip_blt_repr_per_item(res: dict) -> dict[str, list]:
    """
    Pop per-item vectors from one BLT Pass-C result dict for external storage and bootstrap stats.
    """
    items: dict[str, list] = {}
    for pname in ("final", "mean"):
        for stage, sd in res["few_nerd"]["pools"][pname].items():
            items[f"fewnerd_{pname}_{stage}_knn1"] = sd.pop("per_item_knn1")
            items[f"fewnerd_{pname}_{stage}_probe"] = sd.pop("per_item_probe")
    for stage, sd in res["wic"]["layers"].items():
        items[f"wic_{stage}_cos"] = sd.pop("per_item_cos")
        items[f"wic_{stage}_probe"] = sd.pop("per_item_probe_correct")
    for pair_k, pdict in res["flores"]["pairs"].items():
        for stage, sd in pdict.items():
            items[f"flores_{pair_k}_{stage}_r1"] = sd.pop("per_item_raw_r1")
            items[f"flores_{pair_k}_{stage}_mknn"] = sd.pop("per_item_mknn")
    if res["paws"] is not None:
        for stage, sd in res["paws"]["layers"].items():
            items[f"paws_{stage}_probe"] = sd.pop("per_item_correct")
    return items


def _blt_repr_bootstrap_specs(data: dict, flores_clusters: list[str], include_paws: bool) -> list[tuple[str, list[str] | None]]:
    """
    Build Pass-C `global_out` paired cluster-bootstrap key specifications for BLT-7B.
    """
    st = "global_out"
    specs: list[tuple[str, list[str] | None]] = [
        (f"fewnerd_final_{st}_knn1", [r["sentence_id"] for r in data["fn_rows"]]),
        (f"fewnerd_final_{st}_probe", [r["sentence_id"] for r in data["fn_rows"]]),
        (f"wic_{st}_probe", [r["cluster_id"] for r in data["wic_va"]]),
        (f"flores_eng_Latn__cmn_Hans_{st}_r1", flores_clusters),
        (f"flores_eng_Latn__tur_Latn_{st}_r1", flores_clusters),
        (f"flores_eng_Latn__arb_Arab_{st}_r1", flores_clusters),
        (f"flores_eng_Latn__hin_Deva_{st}_r1", flores_clusters),
    ]
    if include_paws:
        specs.append((f"paws_{st}_probe", [r["cluster_id"] for r in data["paws_va"]]))
    return specs


def _save_flores_ref(path: Path, mats: dict[str, dict[str, np.ndarray]]) -> None:
    """
    Persist `on` mode FLORES stage matrices atomically to `.npz` so Pass C resume avoids re-evaluating `on`.
    """
    flat = {f"{lang}__{stage}": arr for lang, sdict in mats.items() for stage, arr in sdict.items()}
    tmp = path.with_name(f"{path.stem}.tmp.npz")
    np.savez(tmp, **flat)
    tmp.replace(path)


def _load_flores_ref(path: Path) -> dict[str, dict[str, np.ndarray]] | None:
    """
    Reload persisted `on` mode FLORES stage matrices from `.npz` if present.
    """
    if not path.is_file():
        return None
    out: dict[str, dict[str, np.ndarray]] = {}
    with np.load(path) as data:
        for k in data.files:
            lang, stage = k.split("__", 1)
            out.setdefault(lang, {})[stage] = data[k].copy()
    return out


def _build_blt_repr_bootstrap(
    per_item_dir: Path,
    modes: list[str],
    data: dict,
    flores_clusters: list[str],
    include_paws: bool,
    model_id: str,
    n_reps: int,
) -> dict:
    """
    Compute Pass-C `global_out` paired cluster-bootstrap contrasts including primary WiC cosine AUROC.
    """
    contrasts = _blt_contrasts_for_model(model_id)
    cached = {m: json.loads((per_item_dir / f"{m}.json").read_text(encoding="utf-8")) for m in modes if (per_item_dir / f"{m}.json").is_file()}
    specs = _blt_repr_bootstrap_specs(data, flores_clusters, include_paws)
    boot_stats = {
        tk: _compute_blt_contrasts({m: v[tk] for m, v in cached.items() if tk in v}, n_reps=n_reps, cluster_ids=cids, contrasts=contrasts)
        for tk, cids in specs if any(tk in v for v in cached.values())
    }
    wic_cos_by_mode = {m: v["wic_global_out_cos"] for m, v in cached.items() if "wic_global_out_cos" in v}
    if wic_cos_by_mode:
        boot_stats["wic_global_out_cos_auroc"] = _compute_blt_auroc_contrasts(
            wic_cos_by_mode, labels=[int(r["label"]) for r in data["wic_va"]],
            cluster_ids=[r["cluster_id"] for r in data["wic_va"]], n_reps=n_reps, contrasts=contrasts,
        )
    return boot_stats


def _run_blt_repr_pass(args, model, tokenizer, patcher, blt_mod, dev, runtime_env: dict) -> dict:
    """
    Run Pass C (`repr`) on Meta BLT-7B across `enc_out/global_mid/global_out/dec_out` with `global_out` bootstrap CIs.
    """
    out_dir = Path(args.out_dir)
    out_path, per_item_dir = out_dir / "blt_acl_pass_repr.json", out_dir / "per_item" / "repr"
    per_item_dir.mkdir(parents=True, exist_ok=True)

    isolated = resolve_blt_isolated_patching(args.isolated_patching, "repr")
    data, manifests, flores_clusters = _load_blt_repr_data(args)
    pass_stamp = {
        "model_id": args.model_id, "pass": "repr", "smoke": bool(args.smoke),
        "isolated_patching": isolated, "include_paws": bool(args.include_paws),
        "dataset_sha256": json_sha256(manifests), "transformers_git_sha": runtime_env["transformers_git_sha"],
    }
    state = validate_or_init_resume_state(out_path, args.resume, args.model_id, pass_stamp, lambda: {"modes": {}})
    state.update({"manifests": manifests, "runtime_env": runtime_env, "stages": list(BLT_REPR_STAGES), "primary_repr_stage": "global_out"})
    modes = [m.strip() for m in args.modes.split(",") if m.strip()] if args.modes else list(BLT_SMOKE_MODES if args.smoke else BLT_REPR_MODES)
    mean_vec, mean_sha = _ensure_blt_mean_only(modes, args, model, tokenizer, blt_mod, dev, state)
    patch_cache: dict = {}
    flores_ref_path = per_item_dir / "flores_on_ref.npz"
    ref_flores = _load_flores_ref(flores_ref_path) if args.resume else None

    for mode in modes:
        item_file = per_item_dir / f"{mode}.json"
        mode_stamp = {**pass_stamp, "ckpt_sha256": _blt_mode_ckpt_sha256(mode, Path(args.ckpt_dir))}
        if mode == "mean_only" and mean_sha:
            mode_stamp["mean_only_mu_sha256"] = mean_sha
        if args.resume and mode in state["modes"] and _blt_item_cache_matches(item_file, mode_stamp):
            if mode != "on" or ref_flores is not None:
                continue
        t0 = time.time()
        hook = _build_blt_hook(mode, model, Path(args.ckpt_dir), blt_mod, dev, mean_vec=mean_vec)
        res, flores_mats = score_blt_repr_suite(
            model, tokenizer, patcher, blt_mod, hook, is_off=(mode == "off"),
            few_nerd_rows=data["fn_rows"], wic_train=data["wic_tr"], wic_val=data["wic_va"], flores_by_lang=data["flores_texts"],
            paws_train=data["paws_tr"] if args.include_paws else None, paws_val=data["paws_va"] if args.include_paws else None,
            stages=BLT_REPR_STAGES, batch_size=args.batch_size, max_bytes=2048,
            dev=dev, patch_cache=patch_cache, ref_flores=ref_flores, isolated_patching=isolated,
        )
        if mode == "on":
            ref_flores = flores_mats
            _save_flores_ref(flores_ref_path, flores_mats)
        mode_items = _strip_blt_repr_per_item(res)
        mode_items["resume_stamp"] = mode_stamp
        res["elapsed_seconds"] = float(time.time() - t0)
        _save_json_atomic(item_file, mode_items)
        state["modes"][mode] = res
        _save_json_atomic(out_path, state)
        print(f"[blt-repr] {mode}: FewNERD_gout={res['few_nerd']['pools']['final']['global_out']['knn1_purity']:.3f} WiC_gout={res['wic']['layers']['global_out']['unsupervised_cos_auroc']:.3f}", flush=True)
        _release_gpu_memory()

    state["bootstrap_stats"] = _build_blt_repr_bootstrap(
        per_item_dir, list(state["modes"]), data, flores_clusters, args.include_paws, args.model_id, 1000 if args.smoke else args.n_reps,
    )
    _save_json_atomic(out_path, state)
    mirror_output_dir(out_dir)
    return state


def _dry_run_blt_axis_patches(args, model, tokenizer, patcher, dev: torch.device) -> dict[str, int]:
    """
    Verify Pass-B byte limits and real `patcher.patch` patch counts against `global_transformer.max_seqlen`.
    """
    blt_letter_byte_ids(tokenizer)
    ax, _ = _load_blt_axis_data(args)
    demo_block = "\n\n".join(f"Q: {d['question']}\nA: {d['possible_answers'][0]}" for d in ax["demos"])
    pop_seqs = [tokenizer.encode(f"{demo_block}\n\nQ: {r['question']}\nA:", add_bos=True, add_eos=False) for r in ax["popqa_rows"]]
    mmlu_seqs = [tokenizer.encode(f"{r['prompt']} ", add_bos=True, add_eos=False) for r in ax["mmlu_rows"]]
    race_seqs = [tokenizer.encode(f"{r['prompt']} ", add_bos=True, add_eos=False) for r in ax["race_rows"]]
    pop_max, mmlu_max, race_max = max(len(s) for s in pop_seqs), max(len(s) for s in mmlu_seqs), max(len(s) for s in race_seqs)
    assert pop_max + 48 <= 24576 and mmlu_max <= 32768 and race_max <= 32768

    g_cap = int(getattr(model.global_transformer, "max_seqlen", 8192))
    top_seqs = sorted(pop_seqs, key=len, reverse=True)[:4] + sorted(mmlu_seqs, key=len, reverse=True)[:16] + sorted(race_seqs, key=len, reverse=True)[:16]
    max_patches, over_4k = 0, 0
    for seq in top_seqs:
        with torch.no_grad():
            pl, _ = patcher.patch(torch.tensor([seq], dtype=torch.long, device=dev), include_next_token=True)
        n_p = int((pl[0] > 0).sum().item())
        max_patches, over_4k = max(max_patches, n_p), over_4k + int(n_p > 4096)
    assert max_patches <= g_cap, f"BLT max_patches {max_patches} exceeds global_transformer.max_seqlen={g_cap}"
    return {
        "popqa_max_bytes": pop_max, "mmlu_max_bytes": mmlu_max, "race_max_bytes": race_max,
        "max_patches_checked": max_patches, "global_max_seqlen": g_cap, "sampled_over_4096_patches": over_4k,
    }


def _dry_run_blt_lengths(args, model, tokenizer, patcher, dev: torch.device) -> None:
    """
    Verify zero-truncation byte-length, suffix, and real `patcher.patch` global-RoPE invariants across requested passes.
    """
    stats: dict[str, int] = {}
    if "shared" in args.passes:
        data, _ = _load_blt_suite_data(args)
        for key_name, pert in (("clean", None), *[(p, p) for p in NOISY_PERTURBATIONS]):
            prompts = [r["perturbations"][pert] if pert else r["ctx_clean"] for r in data["hs_rows"] for _ in r["endings"]]
            conts = [e for r in data["hs_rows"] for e in r["endings"]]
            stats[f"hs_{key_name}_max_bytes"] = max(len(s) for s in _encode_blt_strict_continuations(tokenizer, prompts, conts, max_bytes=4096)[0])
        arc_p, arc_c = [r["ctx"] for r in data["arc_rows"] for _ in r["endings"]], [e for r in data["arc_rows"] for e in r["endings"]]
        stats["arc_max_bytes"] = max(len(s) for s in _encode_blt_strict_continuations(tokenizer, arc_p, arc_c, max_bytes=4096)[0])
        xw_p, xw_c = [r["prefix"] + opt for r in data["xw_rows"] for opt in r["options"]], [r["suffix"] for r in data["xw_rows"] for _ in range(2)]
        stats["xw_max_bytes"] = max(len(s) for s in _encode_blt_strict_continuations(tokenizer, xw_p, xw_c, max_bytes=512)[0])
        bl_p, bl_c = ["" for _ in data["blimp_rows"] for _ in range(2)], [s for r in data["blimp_rows"] for s in (r["sentence_good"], r["sentence_bad"])]
        stats["blimp_max_bytes"] = max(len(s) for s in _encode_blt_strict_continuations(tokenizer, bl_p, bl_c, max_bytes=256)[0])

    if "axis" in args.passes:
        stats.update(_dry_run_blt_axis_patches(args, model, tokenizer, patcher, dev))

    if "repr" in args.passes:
        rp, _, _ = _load_blt_repr_data(args)
        fn_max = max(len(tokenizer.encode(r["text"], add_bos=True, add_eos=False)) for r in rp["fn_rows"])
        wic_max = max(len(tokenizer.encode(s, add_bos=True, add_eos=False)) for r in (*rp["wic_tr"], *rp["wic_va"]) for s in (r["sentence1"], r["sentence2"]))
        fl_max = max(len(tokenizer.encode(t, add_bos=True, add_eos=False)) for texts in rp["flores_texts"].values() for t in texts)
        assert fn_max <= 2048 and wic_max <= 2048 and fl_max <= 2048
        stats.update({"fewnerd_max_bytes": fn_max, "wic_max_bytes": wic_max, "flores_max_bytes": fl_max})
        if args.include_paws and (rp["paws_tr"] or rp["paws_va"]):
            paws_max = max(len(tokenizer.encode(s, add_bos=True, add_eos=False)) for r in (*rp["paws_tr"], *rp["paws_va"]) for s in (r["sentence1"], r["sentence2"]))
            assert paws_max <= 2048
            stats["paws_max_bytes"] = paws_max

    print(f"[dry-run-blt] ALL LENGTH CHECKS PASSED: {json.dumps(stats, indent=2)}", flush=True)


def _benchmark_blt_sparse_cpu_gather(
    vocab_size: int,
    dim: int,
    num_tables: int,
    *,
    batch_bytes: int = 2048,
    repeats: int = 20,
) -> list[dict[str, float | int]]:
    """
    Measure valid-only 1D CPU gather + PCIe transfer latency per 1K UTF-8 bytes across BLT byte hash tables.
    """
    cpu_tbl = torch.empty((vocab_size, dim), dtype=torch.bfloat16)
    cpu_tbl.normal_(0.0, 0.02)
    idx_full = torch.randint(0, vocab_size, (batch_bytes,))
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    results: list[dict[str, float | int]] = []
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
        ms_batch = (time.perf_counter() - t0) * 1000.0 / repeats
        bytes_bf16 = k * num_tables * dim * 2
        results.append({
            "lookup_rate": float(rate),
            "queried_bytes": int(k),
            "total_bytes": int(batch_bytes),
            "cpu_gather_pcie_ms": float(ms_batch),
            "ms_per_1k_utf8_bytes": float(ms_batch * 1000.0 / batch_bytes),
            "bf16_kb_per_utf8_byte": float((bytes_bf16 / 1024.0) / batch_bytes),
        })
    return results


def _run_blt_orders_pass(args, model, tokenizer, patcher, blt_mod, dev, runtime_env: dict) -> dict:
    """
    Run Pass D (`orders`): cumulative & leave-one-out byte n-gram order ablation (`n=3..8`) + CPU gather profile.
    """
    out_dir = Path(args.out_dir)
    out_path = out_dir / "blt_acl_pass_orders.json"
    isolated = resolve_blt_isolated_patching(args.isolated_patching, "orders")
    domains, dom_man = load_seven_stream_bpb_eval(Path(args.data_dir), docs_per_stream=16 if args.smoke else args.bpb_docs, seed=args.seed)
    order_domains = ("fineweb_en", "fw2_cmn_Hani", "python_code", "math_gsm8k")
    pass_stamp = {
        "model_id": args.model_id,
        "pass": "orders",
        "smoke": bool(args.smoke),
        "isolated_patching": isolated,
        "dataset_sha256": json_sha256(dom_man),
        "transformers_git_sha": runtime_env["transformers_git_sha"],
    }
    state = validate_or_init_resume_state(out_path, args.resume, args.model_id, pass_stamp, lambda: {"cumulative_orders": {}, "cpu_sparse_gather_profile": []})
    state["manifests"], state["runtime_env"] = {"domains": dom_man}, runtime_env
    orders = sorted({int(g) for g in model.encoder_hash_byte_group_size})
    specs = (
        [("none", _SimpleBLTHashHook("off", 8, 1, blt_mod.byte_group_hash_function, max_ngram_order=0))]
        + [(f"n_le_{o}", _SimpleBLTHashHook("all", 8, 1, blt_mod.byte_group_hash_function, max_ngram_order=o)) for o in orders]
        + [
            (f"loo_without_n_{o}", _SimpleBLTHashHook("all", 8, 1, blt_mod.byte_group_hash_function, max_ngram_order=max(orders), excluded_ngram_order=o))
            for o in orders
        ]
    )
    patch_cache: dict = {}
    for name, hook in specs:
        if args.resume and name in state["cumulative_orders"]:
            continue
        row: dict[str, float] = {}
        for dname in order_domains:
            dr = _eval_blt_bpb_stream(
                model, tokenizer, patcher, blt_mod, hook, domains[dname], args.batch_size,
                patch_cache=patch_cache, cache_tag=f"ord_{dname}", isolated_patching=isolated,
            )
            row[dname] = float(dr["bpb"])
        state["cumulative_orders"][name] = row
        _save_json_atomic(out_path, state)
        print(f"[blt-orders] {name:16s}: EN={row['fineweb_en']:.4f} ZH={row['fw2_cmn_Hani']:.4f} CODE={row['python_code']:.4f}", flush=True)

    if not state.get("cpu_sparse_gather_profile"):
        first_tbl = model.encoder_hash_tok_embedding[0]
        state["cpu_sparse_gather_profile"] = _benchmark_blt_sparse_cpu_gather(
            int(first_tbl.num_embeddings),
            int(first_tbl.embedding_dim),
            len(model.encoder_hash_tok_embedding),
            repeats=10 if args.smoke else 20,
        )
        _save_json_atomic(out_path, state)
    mirror_output_dir(out_dir)
    return state


def parse_args() -> argparse.Namespace:
    """
    Parse CLI arguments for the frozen ACL 2027 BLT-1B / BLT-7B evaluation suite.
    """
    p = argparse.ArgumentParser(description="Frozen ACL 2027 suite for Meta BLT-1B and BLT-7B.")
    p.add_argument("--model-id", default="facebook/blt-1b")
    p.add_argument("--entropy-repo", default=None)
    p.add_argument("--ckpt-dir", default="auto")
    p.add_argument("--data-dir", default=".cache/data")
    p.add_argument("--out-dir", default="auto")
    p.add_argument("--output", default="auto")
    p.add_argument("--passes", nargs="+", default=["shared"])
    p.add_argument("--modes", default="")
    p.add_argument("--batch-size", type=int, default=16)
    p.add_argument("--long-batch-size", type=int, default=4)
    p.add_argument("--bpb-docs", type=int, default=500)
    p.add_argument("--hellaswag-n", type=int, default=1000)
    p.add_argument("--blimp-per-paradigm", type=int, default=200)
    p.add_argument("--n-reps", type=int, default=10000)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--isolated-patching", choices=("auto", "yes", "no"), default="yes")
    p.add_argument("--lut-device", choices=("auto", "cpu", "cuda"), default="auto")
    p.add_argument("--qwen-first-tok-bytes-json", default="")
    p.add_argument("--recompute-stats-only", choices=("yes", "no"), default="no")
    p.add_argument("--source-suite-json", default="")
    p.add_argument("--include-paws", choices=("yes", "no"), default="no")
    p.add_argument("--resume", choices=("yes", "no"), default="yes")
    p.add_argument("--smoke", choices=("yes", "no"), default="no")
    p.add_argument("--dry-run-lengths", choices=("yes", "no"), default="no")
    args = p.parse_args()
    args.passes = normalize_passes_arg(args.passes, ("shared", "axis", "repr", "orders"))
    ckpt_p, out_p, out_str = resolve_blt_suite_paths(args.model_id, args.ckpt_dir, args.out_dir, args.output)
    args.ckpt_dir, args.out_dir, args.output = str(ckpt_p), str(out_p), out_str
    args.include_paws = args.include_paws == "yes"
    args.resume = args.resume == "yes"
    args.smoke = args.smoke == "yes"
    args.dry_run_lengths = args.dry_run_lengths == "yes"
    args.recompute_stats_only = args.recompute_stats_only == "yes"
    return args


def _merge_blt_output(out_file: Path, model_id: str, completed: dict[str, dict], runtime_env: dict | None = None) -> None:
    """
    Merge completed BLT pass states into one model-verified consolidated JSON output file.
    """
    if out_file.is_file():
        merged = json.loads(out_file.read_text(encoding="utf-8"))
        existing_model = merged.get("model_id")
        if existing_model != model_id:
            raise ValueError(
                f"Cross-model merge collision at {out_file}: existing model_id={existing_model!r} != {model_id!r}",
            )
    else:
        merged = {"model_id": model_id, "passes": {}}

    smoke_vals = {
        bool(pdata["resume_stamp"]["smoke"])
        for pdata in (*merged.get("passes", {}).values(), *completed.values())
        if isinstance(pdata, dict) and isinstance(pdata.get("resume_stamp"), dict) and "smoke" in pdata["resume_stamp"]
    }
    if len(smoke_vals) > 1:
        raise ValueError(f"Refusing to merge smoke and non-smoke passes at {out_file}")

    merged["model_id"] = model_id
    if runtime_env is not None:
        merged["runtime_env"] = runtime_env
    merged.setdefault("passes", {}).update(completed)
    _save_json_atomic(out_file, merged)


def main() -> None:
    """
    Run the requested frozen ACL 2027 passes (or offline exact stats recomputation) on Meta BLT.
    """
    args = parse_args()
    if args.recompute_stats_only:
        slug = model_slug_from_id(args.model_id)
        src = Path(args.source_suite_json or f"results/{slug}_acl_suite.json")
        pi_dir = Path(args.out_dir) / "per_item"
        default_out = Path(f"results/{slug}_acl_suite_recomputed.json")
        out_p = default_out if (not args.output or Path(args.output) == src) else Path(args.output)
        res = recompute_blt_suite_stats_offline(
            src, pi_dir, Path(args.data_dir), out_p, n_reps=args.n_reps, seed=args.seed, bpb_docs=args.bpb_docs,
        )
        print(
            f"[blt-recompute] Verified exact BPB parity (max_err={res['recomputed_bpb_verification']['max_bpb_abs_diff']:.2e}) -> {out_p}",
            flush=True,
        )
        return

    Path(args.out_dir).mkdir(parents=True, exist_ok=True)
    runtime_env = collect_runtime_env_metadata()
    preloaded_shared = None
    if not args.dry_run_lengths and "shared" in args.passes:
        preloaded_shared = _load_blt_suite_data(args)
        gc.collect()
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, tokenizer, patcher = load_blt_model(args.model_id, args.entropy_repo, dev, lut_device=args.lut_device)

    # Imported after load_blt_model places `third_party/blt` on sys.path.
    import bytelatent.model.blt as blt_mod  # noqa: PLC0415

    if args.dry_run_lengths:
        _dry_run_blt_lengths(args, model, tokenizer, patcher, dev)
        return

    completed: dict[str, dict] = {}
    for p_name in args.passes:
        if p_name == "shared":
            completed["shared"] = _run_blt_shared_pass(args, model, tokenizer, patcher, blt_mod, dev, runtime_env, preloaded=preloaded_shared)
        elif p_name == "axis":
            completed["axis"] = _run_blt_axis_pass(args, model, tokenizer, patcher, blt_mod, dev, runtime_env)
        elif p_name == "repr":
            completed["repr"] = _run_blt_repr_pass(args, model, tokenizer, patcher, blt_mod, dev, runtime_env)
        elif p_name == "orders":
            completed["orders"] = _run_blt_orders_pass(args, model, tokenizer, patcher, blt_mod, dev, runtime_env)

    if args.output:
        _merge_blt_output(Path(args.output), args.model_id, completed, runtime_env=runtime_env)
    from evaluation.wandb_logger import log_suite_passes_to_wandb  # noqa: PLC0415

    log_suite_passes_to_wandb(args.model_id, completed, runtime_env, smoke=args.smoke)


if __name__ == "__main__":
    main()
