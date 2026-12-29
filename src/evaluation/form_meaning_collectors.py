"""
Model collectors, batch-roll resample hooks, stream extractors, and live FP8 parity checks
for the ACL form-vs-meaning audit on Qwen4-35B-A3B-FP8 and Meta BLT-1B.
"""

from __future__ import annotations

import functools
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

from data.form_meaning_datasets import (
    char_spans_to_bpe_mask,
    char_spans_to_utf8_byte_mask,
    content_mask_blt,
    content_mask_qwen4,
    final_true_index_mask,
)
from evaluation.engram_adapters import input_device
from evaluation.qwen4_router_ops import (
    ModeSpec,
    Qwen4ExtendedEngramController,
    build_batch_roll_donors,
    build_uniform_matched_mask,
    compute_qwen4_ngram_hash_ids,
    load_brm_checkpoint,
    quantize_engram_rows,
    restore_engram_projections,
)


QWEN4_FM_LAYERS = ("L0", "L2", "L12", "L20", "L28", "L36")
QWEN4_DECODER_TAPS = (2, 12, 20, 28, 36)
QWEN38_FM_LAYERS = ("L0", "L2", "L14", "L24", "L34", "L44")
QWEN38_DECODER_TAPS = (2, 14, 24, 34, 44)
BLT_FM_STAGES = ("enc_out", "global_mid", "global_out", "dec_mid", "dec_out")


def qwen_decoder_taps_for_layers(num_hidden_layers: int) -> tuple[int, ...]:
    """
    Return form-vs-meaning decoder layer taps (`(2,12,20,28,36)` for 40L Qwen4; `(2,14,24,34,44)` for 48L Qwen3.8).
    """
    return QWEN38_DECODER_TAPS if int(num_hidden_layers) >= 48 else QWEN4_DECODER_TAPS


def qwen_fm_layers_for_taps(decoder_taps: tuple[int, ...]) -> tuple[str, ...]:
    """
    Return the ordered layer label tuple `("L0", "L{d1}", ...)` for `decoder_taps`.
    """
    return ("L0",) + tuple(f"L{int(i)}" for i in decoder_taps)


def qwen_primary_layer_from_layers(layers: list[str] | tuple[str, ...]) -> str:
    """
    Return the mid-depth decoder tap label (`L20` on 40L Qwen4, `L24` on 48L Qwen3.8).
    """
    dec = [lay for lay in layers if lay != "L0"]
    assert dec, f"expected at least one decoder tap in layers={layers}"
    return dec[len(dec) // 2]


class _EarlyStopForward(Exception):
    """
    Short-circuit raised after L36 during extraction to skip unused top layers and lm_head.
    """


def make_sorted_batches(
    texts: list[str],
    batch_size: int,
    cluster_ids: list[str] | None = None,
) -> list[list[int]]:
    """
    Sort item indices by text length and chunk into batches of size >= 2 whenever `len(texts) >= 2`,
    ensuring every batch contains >= 2 distinct clusters when `cluster_ids` spans multiple clusters.
    """
    order = sorted(range(len(texts)), key=lambda i: len(texts[i]))
    batches = [order[s : s + batch_size] for s in range(0, len(order), batch_size)]
    if len(batches) >= 2 and len(batches[-1]) == 1:
        batches[-1].insert(0, batches[-2].pop())

    if cluster_ids is not None and len(batches) >= 2 and len(set(cluster_ids)) >= 2:
        for bi in range(len(batches)):
            if len({cluster_ids[idx] for idx in batches[bi]}) >= 2:
                continue
            target_c = cluster_ids[batches[bi][0]]
            swapped = False
            for bj in range(len(batches)):
                if bj == bi:
                    continue
                if len({cluster_ids[idx] for idx in batches[bj]}) <= 1 and cluster_ids[batches[bj][0]] == target_c:
                    continue
                for pos, cand in enumerate(batches[bj]):
                    if cluster_ids[cand] != target_c:
                        other_rem = {cluster_ids[idx] for k, idx in enumerate(batches[bj]) if k != pos}
                        if other_rem | {target_c}:
                            batches[bi][-1], batches[bj][pos] = batches[bj][pos], batches[bi][-1]
                            swapped = True
                            break
                if swapped:
                    break
    return batches


class Qwen4FormMeaningCollector:
    """
    Captures `target_final` and `target_mean` pooled hidden states across `L0` and decoder layers.
    """

    def __init__(self, model, decoder_layers: tuple[int, ...] = QWEN4_DECODER_TAPS) -> None:
        self.lm = model.model.language_model
        self.hc_count = int(model.config.text_config.hc_count)
        self.hidden_size = int(model.config.text_config.hidden_size)
        self.decoder_layers = tuple(int(i) for i in decoder_layers)
        assert self.decoder_layers and all(idx >= 1 for idx in self.decoder_layers), (
            f"decoder_layers must be non-empty 1-indexed integers >= 1, got {self.decoder_layers}"
        )
        self.max_layer = max(self.decoder_layers)
        self.enabled = True
        self.early_stop = True
        self.final_mask: torch.Tensor | None = None
        self.mean_mask: torch.Tensor | None = None
        self.captured_final: dict[str, np.ndarray] = {}
        self.captured_mean: dict[str, np.ndarray] = {}
        self._handles = [self.lm.embed_tokens.register_forward_hook(self._make_hook("L0", stop=False))]
        for idx in self.decoder_layers:
            self._handles.append(
                self.lm.layers[idx - 1].register_forward_hook(self._make_hook(f"L{idx}", stop=(idx == self.max_layer)))
            )

    def _make_hook(self, name: str, stop: bool):
        def _hook(_mod, _inp, out):
            if not self.enabled:
                return
            tensor = out[0] if isinstance(out, tuple) else out
            self._pool_into(name, tensor)
            if stop and self.early_stop:
                raise _EarlyStopForward()

        return _hook

    def _pool_into(self, name: str, tensor: torch.Tensor) -> None:
        assert self.final_mask is not None and self.mean_mask is not None
        x = tensor.detach().float()
        if x.shape[-1] == self.hc_count * self.hidden_size:
            x = x.unflatten(-1, (self.hc_count, self.hidden_size)).mean(dim=-2)
        mf = self.final_mask.to(x.device).float()
        mm = self.mean_mask.to(x.device).float()
        f_vec = (x * mf.unsqueeze(-1)).sum(dim=1) / mf.sum(dim=1, keepdim=True).clamp_min(1.0)
        m_vec = (x * mm.unsqueeze(-1)).sum(dim=1) / mm.sum(dim=1, keepdim=True).clamp_min(1.0)
        self.captured_final[name] = f_vec.cpu().numpy().astype(np.float16)
        self.captured_mean[name] = m_vec.cpu().numpy().astype(np.float16)

    def close(self) -> None:
        for h in self._handles:
            h.remove()
        self._handles.clear()


def _build_qwen4_batch_masks(
    offsets: list,
    valid_np: np.ndarray,
    spans_batch: list[list[tuple[int, int]] | None],
) -> tuple[np.ndarray, np.ndarray]:
    """
    Build strict `(final_mask, mean_mask)` boolean arrays for one Qwen4 batch without dropping pos 0.
    """
    mean_m = np.zeros(valid_np.shape, dtype=bool)
    final_m = np.zeros(valid_np.shape, dtype=bool)
    for i, (off, sp) in enumerate(zip(offsets, spans_batch)):
        valid = valid_np[i].astype(bool)
        if sp is None:
            m = content_mask_qwen4(valid)
        else:
            m = char_spans_to_bpe_mask([(int(a), int(b)) for a, b in off], sp, valid)
        mean_m[i] = m
        final_m[i] = final_true_index_mask(m)
    return final_m, mean_m


def _record_qwen4_batch_diag(
    controller: Qwen4ExtendedEngramController,
    mean_m: np.ndarray,
    valid_np: np.ndarray,
    span_rates: list[float],
    seq_counts: list[int],
    span_gates: list[float],
    span_rms: list[float],
) -> None:
    """
    Append per-item lookup rate, sequence lookup count, effective gate, and PLE RMS from one batch.
    """
    lm = controller.last_lookup_mask.cpu().numpy()
    ea = controller.last_effective_alpha.cpu().numpy().mean(axis=-1)
    pr = controller.last_ple_rms.cpu().numpy()
    for i in range(mean_m.shape[0]):
        m = mean_m[i]
        v = valid_np[i].astype(bool)
        span_rates.append(float(lm[i, m].mean()))
        seq_counts.append(int(lm[i, v].sum()))
        span_gates.append(float(ea[i, m].mean()))
        span_rms.append(float(pr[i, m].mean()))


def _run_qwen4_batch(
    idxs: list[int],
    texts: list[str],
    spans_list: list[list[tuple[int, int]] | None],
    cluster_ids: list[str],
    *,
    model,
    tokenizer,
    controller: Qwen4ExtendedEngramController,
    collector: Qwen4FormMeaningCollector,
    dev: torch.device,
    max_length: int,
    target_counts: np.ndarray | None,
    is_resample: bool,
    resample_offset: int,
    strict_no_trunc: bool = False,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Tokenize and run one Qwen4 batch through the deepest tapped layer, returning `(mean_mask, valid_mask)`.
    """
    enc = tokenizer(
        [texts[i] for i in idxs], return_tensors="pt", padding=True,
        truncation=(not strict_no_trunc),
        max_length=(None if strict_no_trunc else max_length),
        return_offsets_mapping=True,
    )
    if strict_no_trunc:
        assert int(enc["input_ids"].shape[1]) <= max_length, (
            f"Stream batch length {int(enc['input_ids'].shape[1])} exceeds strict max_length={max_length}"
        )
    offsets = enc.pop("offset_mapping").tolist()
    attn = enc["attention_mask"]
    valid_np = attn.numpy()
    final_m, mean_m = _build_qwen4_batch_masks(offsets, valid_np, [spans_list[i] for i in idxs])
    collector.final_mask, collector.mean_mask = torch.from_numpy(final_m), torch.from_numpy(mean_m)
    collector.captured_final.clear()
    collector.captured_mean.clear()
    if is_resample:
        b_cids = [cluster_ids[i] for i in idxs]
        controller.resample_donors = build_batch_roll_donors(
            b_cids,
            offset=resample_offset,
            strict_cluster_disjoint=(len(set(b_cids)) >= 2),
        )
    else:
        controller.resample_donors = None
    controller.forced_lookup_mask = build_uniform_matched_mask(attn.bool(), [int(target_counts[i]) for i in idxs]) if target_counts is not None else None
    with torch.no_grad():
        try:
            model(input_ids=enc["input_ids"].to(dev), attention_mask=attn.to(dev), use_cache=False)
        except _EarlyStopForward:
            pass
    return mean_m, valid_np


def extract_qwen4_stream(
    texts: list[str],
    spans_list: list[list[tuple[int, int]] | None],
    cluster_ids: list[str],
    *,
    model,
    tokenizer,
    controller: Qwen4ExtendedEngramController,
    collector: Qwen4FormMeaningCollector,
    batch_size: int,
    max_length: int = 192,
    target_counts: np.ndarray | None = None,
    is_resample: bool = False,
    resample_offset: int = 1,
    strict_no_trunc: bool = False,
) -> dict:
    """
    Extract `L0..L_max` final/mean span embeddings and exact per-item routing/gate diagnostics on Qwen4/Qwen3.8.
    """
    dev = input_device(model)
    batches = make_sorted_batches(texts, batch_size, cluster_ids=cluster_ids if is_resample else None)
    inv = np.argsort([i for b in batches for i in b])
    layers = ("L0",) + tuple(f"L{i}" for i in collector.decoder_layers)
    f_lists, m_lists = {k: [] for k in layers}, {k: [] for k in layers}
    span_rates, seq_counts, span_gates, span_rms, resample_fracs, row_rms_vals = [], [], [], [], [], []
    collector.enabled, collector.early_stop, controller.record_gate = True, True, False
    controller.reset_stats()

    for idxs in batches:
        mean_m, valid_np = _run_qwen4_batch(
            idxs, texts, spans_list, cluster_ids, model=model, tokenizer=tokenizer, controller=controller,
            collector=collector, dev=dev, max_length=max_length, target_counts=target_counts,
            is_resample=is_resample, resample_offset=resample_offset, strict_no_trunc=strict_no_trunc,
        )
        for k in layers:
            f_lists[k].append(collector.captured_final[k])
            m_lists[k].append(collector.captured_mean[k])
        _record_qwen4_batch_diag(controller, mean_m, valid_np, span_rates, seq_counts, span_gates, span_rms)
        if controller.last_resample_changed_frac is not None:
            resample_fracs.append(float(controller.last_resample_changed_frac))
        if controller.last_gathered_row_rms is not None:
            row_rms_vals.append(float(controller.last_gathered_row_rms))

    controller.resample_donors, controller.forced_lookup_mask = None, None
    return {
        "final": {k: np.concatenate(v, axis=0)[inv] for k, v in f_lists.items()},
        "mean": {k: np.concatenate(v, axis=0)[inv] for k, v in m_lists.items()},
        "span_rate": np.asarray(span_rates, dtype=np.float32)[inv],
        "seq_counts": np.asarray(seq_counts, dtype=np.int32)[inv],
        "span_eff_gate": np.asarray(span_gates, dtype=np.float32)[inv],
        "span_ple_rms": np.asarray(span_rms, dtype=np.float32)[inv],
        "mean_resample_changed_frac": float(np.mean(resample_fracs)) if resample_fracs else None,
        "mean_gathered_row_rms": float(np.mean(row_rms_vals)) if row_rms_vals else None,
    }


def _run_parity_pair(
    model,
    controller: Qwen4ExtendedEngramController,
    collector: Qwen4FormMeaningCollector,
    ids: torch.Tensor,
    attn: torch.Tensor,
) -> dict:
    """
    Compare `force_dense=True` vs `force_dense=False` on one batch for Layer-2 PLE and mid-depth parity.
    """
    mid_key = f"L{collector.decoder_layers[len(collector.decoder_layers) // 2]}"
    ple_outs, mid_outs, masks = [], [], []
    for fd in (True, False):
        controller.force_dense = fd
        collector.captured_mean.clear()
        with torch.no_grad():
            try:
                model(input_ids=ids, attention_mask=attn, use_cache=False)
            except _EarlyStopForward:
                pass
        ple_outs.append(controller.last_ple_rms.cpu().numpy())
        mid_outs.append(collector.captured_mean[mid_key].astype(np.float32))
        masks.append(controller.last_lookup_mask.cpu().numpy())
    controller.force_dense = False
    mid_diff = float(np.max(np.abs(mid_outs[0] - mid_outs[1])))
    return {
        "mid_layer": mid_key,
        "mask_mismatches": int((masks[0] != masks[1]).sum()),
        "ple_rms_max_diff": float(np.max(np.abs(ple_outs[0] - ple_outs[1]))),
        "mid_max_abs_diff": mid_diff,
        f"{mid_key.lower()}_max_abs_diff": mid_diff,
        "realized_rate": float(masks[1][attn.cpu().numpy().astype(bool)].mean()),
    }


def _check_resample_and_stride_parity(
    model,
    controller: Qwen4ExtendedEngramController,
    collector: Qwen4FormMeaningCollector,
    ple_snap: dict[str, torch.Tensor],
    p_st: dict[str, torch.Tensor],
    ids: torch.Tensor,
    attn: torch.Tensor,
) -> dict:
    """
    Verify batch-roll resampling changes >=99% valid hash IDs at matched RMS and stride PLE differs from base.
    """
    mid_key = f"L{collector.decoder_layers[len(collector.decoder_layers) // 2]}"
    restore_engram_projections(controller.ple, ple_snap)
    controller.official_router = None
    controller.spec = ModeSpec("on", "all", "zero", 8)
    with torch.no_grad():
        try:
            model(input_ids=ids, attention_mask=attn, use_cache=False)
        except _EarlyStopForward:
            pass
    on_rms = float(controller.last_gathered_row_rms or 0.0)
    on_mid = collector.captured_mean[mid_key].astype(np.float32).copy()

    controller.spec = ModeSpec("on_resample_1", "resample", "zero", 8, resample_offset=1)
    controller.resample_donors = build_batch_roll_donors([f"item_{i}" for i in range(ids.shape[0])], offset=1)
    with torch.no_grad():
        try:
            model(input_ids=ids, attention_mask=attn, use_cache=False)
        except _EarlyStopForward:
            pass
    controller.resample_donors = None
    res_rms = float(controller.last_gathered_row_rms or 0.0)
    changed_frac = float(controller.last_resample_changed_frac or 0.0)
    res_mid_diff = float(np.mean(np.abs(collector.captured_mean[mid_key].astype(np.float32) - on_mid)))
    rms_rel_diff = abs(res_rms - on_rms) / max(on_rms, 1e-8)
    assert changed_frac >= 0.99, f"Resample changed_frac too low: {changed_frac}"
    assert rms_rel_diff < 0.05, f"Resample row RMS drift too high: {rms_rel_diff}"

    stride_ple_diff = float(max((p_st[k].float() - ple_snap[k].float()).abs().max().item() for k in ple_snap if k in p_st))
    assert stride_ple_diff > 1e-4, "Adapted stride PLE weights are identical to frozen base weights"
    return {
        "mid_layer": mid_key,
        "stride_ple_max_weight_diff": stride_ple_diff,
        "resample_changed_frac": changed_frac,
        "on_row_rms": on_rms,
        "resample_row_rms": res_rms,
        "resample_row_rms_rel_diff": rms_rel_diff,
        "resample_mid_mean_abs_diff": res_mid_diff,
        f"resample_{mid_key.lower()}_mean_abs_diff": res_mid_diff,
    }


def run_qwen4_live_parity_check(
    model,
    tokenizer,
    controller: Qwen4ExtendedEngramController,
    collector: Qwen4FormMeaningCollector,
    ple_snap: dict[str, torch.Tensor],
    ckpt_dir: Path,
    dev: torch.device,
    sample_texts: list[str],
) -> dict:
    """
    Verify live FP8 hash-ID equality, dense==sparse parity across 4 operators, and resample/checkpoint checks.
    """
    enc = tokenizer(sample_texts[:32], return_tensors="pt", padding=True, truncation=True, max_length=128)
    ids, attn = enc["input_ids"].to(dev), enc["attention_mask"].to(dev)
    valid_np = attn.cpu().numpy().astype(bool)
    collector.enabled, collector.early_stop = True, True
    collector.mean_mask = torch.from_numpy(valid_np)
    collector.final_mask = torch.from_numpy(np.stack([final_true_index_mask(v) for v in valid_np]))

    pe = controller.ple.ple_embedding
    lut_dev = pe.ngram_embedding.weight.device
    with torch.no_grad():
        direct = pe(ids.to(lut_dev), None).float()
        manual = pe.ngram_embedding(compute_qwen4_ngram_hash_ids(pe, ids)).flatten(-2).float()
    hash_max_diff = float((direct - manual).abs().max().item())
    assert hash_max_diff < 1e-4, f"Hash lookup mismatch: {hash_max_diff}"

    d_hid, ple_dev = int(controller.ple.hidden_size), controller.ple.value_proj.weight.device
    r_n4, p_n4, _ = load_brm_checkpoint(ckpt_dir / "brm_n4_int4.pt", d_hid, ple_dev)
    r_pg, p_pg, m_pg = load_brm_checkpoint(ckpt_dir / "brm_n4_postgate_int4.pt", d_hid, ple_dev)
    _, p_st, _ = load_brm_checkpoint(ckpt_dir / "fixed_stride_n4_engram_int4.pt", d_hid, ple_dev)
    assert m_pg.get("dechunk_pos") == "post", f"postgate meta mismatch: {m_pg}"

    parity: dict[str, dict] = {}
    configs = [
        ("brm_n4_pre_ema", r_n4, p_n4, ModeSpec("brm_n4_int4", "hnet_official", "ema", 4, 0.5, 0.25, "pre")),
        ("brm_n4_post_ema_trained", r_pg, p_pg, ModeSpec("brm_n4_postgate_int4_trained", "hnet_official", "ema", 4, 0.5, 0.25, "post")),
        ("brm_n4_hardzero", r_n4, p_n4, ModeSpec("brm_n4_hardzero_int4", "hnet_official", "zero", 4, 0.5, 0.25, "pre")),
        ("brm_n4_ffill", r_n4, p_n4, ModeSpec("brm_n4_ffill_int4", "hnet_official", "ffill", 4, 0.5, 0.25, "pre")),
    ]
    for cname, router, ple_w, spec in configs:
        restore_engram_projections(controller.ple, ple_w)
        controller.official_router = router
        controller.spec = spec
        res = _run_parity_pair(model, controller, collector, ids, attn)
        assert res["mask_mismatches"] == 0, f"Sparse/dense mask mismatch on {cname}: {res}"
        assert res["ple_rms_max_diff"] < 1e-2, f"Sparse/dense PLE mismatch on {cname}: {res}"
        parity[cname] = res

    extra = _check_resample_and_stride_parity(model, controller, collector, ple_snap, p_st, ids, attn)
    return {
        "passed": True,
        "hash_lookup_max_abs_diff": hash_max_diff,
        "dense_vs_sparse": parity,
        "postgate_vs_pregate_rate_diff": abs(parity["brm_n4_post_ema_trained"]["realized_rate"] - parity["brm_n4_pre_ema"]["realized_rate"]),
        **extra,
    }


class BLTFormMeaningCollector:
    """
    Captures byte-span and patch-aligned global_transformer states (`enc_out..dec_out`) on Meta BLT-1B.
    """

    def __init__(self, model) -> None:
        self.nb_boe = int(0 if model.patching_mode != "" else model.patch_size - 1)
        self.enabled = True
        self.final_mask: torch.Tensor | None = None
        self.mean_mask: torch.Tensor | None = None
        self.valid_mask: torch.Tensor | None = None
        self.seq_len: int = 0
        self.enc_patch_ids: torch.Tensor | None = None
        self.ends_at_patch_boundary: np.ndarray | None = None
        self.captured_final: dict[str, np.ndarray] = {}
        self.captured_mean: dict[str, np.ndarray] = {}

        g_mid = len(model.global_transformer.layers) // 2
        d_mid = len(model.local_decoder.layers) // 2
        self._handles = [
            model.local_encoder.register_forward_pre_hook(self._capture_patch_ids, with_kwargs=True),
            model.local_encoder.layers[-1].register_forward_hook(self._make_byte_hook("enc_out", tail=True)),
            model.global_transformer.layers[g_mid].register_forward_hook(functools.partial(self._global_hook, "global_mid")),
            model.global_transformer.register_forward_hook(functools.partial(self._global_hook, "global_out")),
            model.local_decoder.layers[d_mid].register_forward_hook(self._make_byte_hook("dec_mid", tail=False)),
            model.local_decoder.norm.register_forward_hook(self._make_byte_hook("dec_out", tail=False)),
        ]

    def _capture_patch_ids(self, _mod, _args, kwargs) -> None:
        if not self.enabled:
            return
        pids = kwargs["patch_ids"]
        self.enc_patch_ids = pids[:, self.nb_boe : self.nb_boe + self.seq_len].detach()

    def _make_byte_hook(self, name: str, tail: bool):
        def _hook(_mod, _inp, out):
            if not self.enabled:
                return
            x = (out[0] if isinstance(out, tuple) else out).detach().float()
            if tail and x.shape[1] > self.seq_len:
                x = x[:, self.nb_boe : self.nb_boe + self.seq_len, :]
            mf = self.final_mask.to(x.device).float()
            mm = self.mean_mask.to(x.device).float()
            f_v = (x * mf.unsqueeze(-1)).sum(dim=1) / mf.sum(dim=1, keepdim=True).clamp_min(1.0)
            m_v = (x * mm.unsqueeze(-1)).sum(dim=1) / mm.sum(dim=1, keepdim=True).clamp_min(1.0)
            self.captured_final[name] = f_v.cpu().numpy().astype(np.float16)
            self.captured_mean[name] = m_v.cpu().numpy().astype(np.float16)

        return _hook

    def _global_hook(self, name: str, _mod, _inp, out) -> None:
        if not self.enabled:
            return
        assert self.enc_patch_ids is not None and self.final_mask is not None and self.mean_mask is not None
        h = (out[0] if isinstance(out, tuple) else out).detach().float()
        pids = self.enc_patch_ids.to(h.device)
        bsz = h.shape[0]
        f_rows, m_rows, b_flags = [], [], []
        fm_np = self.final_mask.cpu().numpy()
        mm_np = self.mean_mask.cpu().numpy()
        vm_np = self.valid_mask.cpu().numpy() if self.valid_mask is not None else np.ones_like(fm_np)
        for i in range(bsz):
            f_idx = int(np.flatnonzero(fm_np[i])[-1])
            p_end = int(pids[i, f_idx].item())
            f_rows.append(h[i, p_end])
            m_pids = pids[i, torch.from_numpy(mm_np[i]).to(h.device)]
            m_rows.append(h[i, m_pids].mean(dim=0))
            last_v = int(np.flatnonzero(vm_np[i])[-1])
            at_end = (f_idx >= last_v) or (int(pids[i, f_idx + 1].item()) != p_end)
            b_flags.append(bool(at_end))
        self.captured_final[name] = torch.stack(f_rows, dim=0).cpu().numpy().astype(np.float16)
        self.captured_mean[name] = torch.stack(m_rows, dim=0).cpu().numpy().astype(np.float16)
        self.ends_at_patch_boundary = np.asarray(b_flags, dtype=bool)

    def close(self) -> None:
        for h in self._handles:
            h.remove()
        self._handles.clear()


class BLTResampleOrQuantHashHook:
    """
    Replaces `bytelatent.model.blt.compute_hash_embeddings` for dense `int4_all` or batch-roll `on_resample`.
    """

    def __init__(self, hash_fn, *, mode: str, bits: int = 8, resample_offset: int = 1) -> None:
        assert mode in ("int4_all", "resample"), f"unsupported BLT hook mode: {mode}"
        self.hash_fn = hash_fn
        self.mode = mode
        self.bits = int(bits)
        self.resample_offset = max(1, int(resample_offset))
        self.valid_mask: torch.Tensor | None = None
        self.resample_donors: list[int] | None = None
        self.last_routing_output = None
        self.last_resample_changed_frac: float | None = None
        self.last_gathered_row_rms: float | None = None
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
        bsz, seq_len = local_encoder_tokens.shape
        dev = local_encoder_tokens.device
        vm = self.valid_mask.to(dev) if (self.valid_mask is not None and self.valid_mask.shape[1] == seq_len) else torch.ones((bsz, seq_len), device=dev, dtype=torch.bool)
        donors = self.resample_donors or ([(i + self.resample_offset) % bsz for i in range(bsz)] if bsz >= 2 else [0])
        t_idx = torch.arange(seq_len, device=dev)

        out_emb = base_emb.clone()
        changed_sum, valid_cnt = 0.0, 0
        tbl_idx = 0
        for f_nb in range(encoder_hash_byte_group_nb_functions):
            for g_size in encoder_hash_byte_group_size:
                h_ids = self.hash_fn(local_encoder_tokens, int(g_size), hash_func_nb=f_nb, max_hash=encoder_hash_byte_group_vocab)
                if self.mode == "resample":
                    rolled = h_ids.clone()
                    for i in range(bsz):
                        d = int(donors[i])
                        vpos = torch.nonzero(vm[d], as_tuple=False).squeeze(-1)
                        non_bos = vpos[vpos > 0]
                        src_pos = non_bos if non_bos.numel() > 0 else vpos
                        shift = (src_pos.numel() // 2 or 1) if (bsz == 1 and d == i) else 0
                        if seq_len > 1:
                            rolled[i, 1:] = h_ids[d, src_pos[(t_idx[1:] - 1 + shift) % src_pos.numel()]]
                        rolled[i, 0] = h_ids[i, 0]
                    vm_non_bos = vm.clone()
                    vm_non_bos[:, 0] = False
                    cmp_mask = vm_non_bos if vm_non_bos.any() else vm
                    changed_sum += float((rolled[cmp_mask] != h_ids[cmp_mask]).float().sum().item())
                    valid_cnt += int(cmp_mask.sum().item())
                    h_ids = rolled
                rows = encoder_hash_tok_embedding[tbl_idx](h_ids)
                if self.bits < 8:
                    rows = quantize_engram_rows(rows, self.bits, num_heads=1)
                out_emb = out_emb + rows.to(base_emb.dtype)
                tbl_idx += 1

        delta_hash = (out_emb - base_emb).float()
        self.last_resample_changed_frac = (changed_sum / max(valid_cnt, 1)) if self.mode == "resample" else None
        self.last_gathered_row_rms = float(delta_hash[vm].pow(2).mean(dim=-1).sqrt().mean().item()) if vm.any() else 0.0
        self.hits += int(vm.sum().item())
        self.total += int(vm.sum().item())
        return out_emb


def _build_blt_batch_masks(
    b_texts: list[str],
    spans_batch: list[list[tuple[int, int]] | None],
    valid_np: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Build strict `(final_mask, mean_mask)` UTF-8 byte masks for one BLT batch (zero silent fallback).
    """
    seq_len = int(valid_np.shape[1])
    final_m = np.zeros((len(b_texts), seq_len), dtype=bool)
    mean_m = np.zeros((len(b_texts), seq_len), dtype=bool)
    for i, (txt, sp) in enumerate(zip(b_texts, spans_batch)):
        v = valid_np[i].astype(bool)
        if sp is None:
            m = content_mask_blt(v)
        else:
            m = char_spans_to_utf8_byte_mask(txt, sp, seq_len, v, has_bos=True)
        mean_m[i] = m
        final_m[i] = final_true_index_mask(m)
    return final_m, mean_m


def _append_blt_batch_rates(span_rates: list[float], mean_m: np.ndarray, seq_len: int, hook, is_off: bool) -> None:
    """
    Append exact byte-span lookup rates for one BLT batch from the active routing hook.
    """
    if hook is not None and getattr(hook, "last_routing_output", None) is not None:
        bmask = hook.last_routing_output.boundary_mask.cpu().numpy()
    elif hook is not None and getattr(hook, "last_boundary_mask", None) is not None:
        bmask = hook.last_boundary_mask.cpu().numpy()
    else:
        bmask = None
    for i in range(mean_m.shape[0]):
        if is_off:
            span_rates.append(0.0)
        elif bmask is not None:
            bm_i = bmask[i, -seq_len:]
            span_rates.append(float(bm_i[mean_m[i]].mean()))
        else:
            span_rates.append(1.0)


def _get_blt_batch_tensors(
    b_texts: list[str],
    tokenizer,
    patcher,
    max_bytes: int,
    dev: torch.device,
    patch_cache: dict | None,
    isolated_patching: bool = False,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    Encode one BLT batch and compute or retrieve cloned `patch_lengths` from `patch_cache`.
    """
    from evaluation.audit_blt_engram import _encode_byte_batch  # noqa: PLC0415

    key = (bool(isolated_patching), tuple(b_texts))
    if patch_cache is not None and key in patch_cache:
        tc, vc, plc = patch_cache[key]
        return tc.to(dev), vc.to(dev), plc.to(dev).clone()
    toks, valid, _ = _encode_byte_batch(tokenizer, b_texts, max_bytes, dev)
    with torch.no_grad():
        if isolated_patching:
            from evaluation.acl_blt_scorers import patch_blt_rows_isolated  # noqa: PLC0415

            pl = patch_blt_rows_isolated(toks, valid, patcher, dev)
        else:
            pl, _ = patcher.patch(toks, include_next_token=True)
    if patch_cache is not None:
        patch_cache[key] = (toks.cpu(), valid.cpu(), pl.cpu().clone())
    return toks, valid, pl


def _truncate_text_to_span_end(text: str, spans: list[tuple[int, int]] | None) -> str:
    """
    Truncate `text` right after the final target span character so BLT patches contain zero post-span bytes.
    """
    if not spans:
        return text
    env_end = max(int(end) for _, end in spans)
    assert 0 < env_end <= len(text), f"invalid span end {env_end} for text length {len(text)}"
    return text[:env_end]


def _run_blt_collect_batch(
    idxs: list[int],
    texts: list[str],
    spans_list: list[list[tuple[int, int]] | None],
    cluster_ids: list[str],
    *,
    model,
    tokenizer,
    patcher,
    collector: BLTFormMeaningCollector,
    max_bytes: int,
    dev: torch.device,
    hook,
    is_resample: bool,
    resample_offset: int,
    patch_cache: dict | None,
    isolated_patching: bool,
    prefix_causal_spans: bool = True,
) -> tuple[np.ndarray, int]:
    """
    Run one BLT batch forward through `collector`, returning `(mean_mask, seq_len)`.
    """
    b_spans = [spans_list[i] for i in idxs]
    b_texts = [
        _truncate_text_to_span_end(texts[i], sp) if prefix_causal_spans else texts[i]
        for i, sp in zip(idxs, b_spans)
    ]
    toks, valid, pl = _get_blt_batch_tensors(
        b_texts, tokenizer, patcher, max_bytes, dev, patch_cache, isolated_patching=isolated_patching,
    )
    final_m, mean_m = _build_blt_batch_masks(b_texts, b_spans, valid.cpu().numpy())
    collector.final_mask, collector.mean_mask, collector.valid_mask = torch.from_numpy(final_m), torch.from_numpy(mean_m), valid
    collector.seq_len = int(toks.shape[1])
    collector.captured_final.clear()
    collector.captured_mean.clear()
    if hook is not None:
        hook.valid_mask = valid
        if hasattr(hook, "patch_lengths"):
            hook.patch_lengths = pl
        if is_resample:
            b_cids = [cluster_ids[i] for i in idxs]
            hook.resample_donors = build_batch_roll_donors(
                b_cids,
                offset=resample_offset,
                strict_cluster_disjoint=(len(set(b_cids)) >= 2),
            )
    with torch.no_grad():
        model(toks, patch_lengths=pl)
    return mean_m, int(toks.shape[1])


def extract_blt_stream(
    texts: list[str],
    spans_list: list[list[tuple[int, int]] | None],
    cluster_ids: list[str],
    *,
    model,
    tokenizer,
    patcher,
    collector: BLTFormMeaningCollector,
    batch_size: int,
    max_bytes: int,
    dev: torch.device,
    hook=None,
    is_off: bool = False,
    is_resample: bool = False,
    resample_offset: int = 1,
    patch_cache: dict | None = None,
    isolated_patching: bool = True,
    prefix_causal_spans: bool = True,
) -> dict:
    """
    Extract 5-stage (`enc_out..dec_out`) BLT embeddings, exact span rates, and patch-boundary flags
    with per-row isolated patching and prefix-causal span truncation (zero post-span lookahead).
    """
    eff_texts = [
        _truncate_text_to_span_end(t, sp) if prefix_causal_spans else t
        for t, sp in zip(texts, spans_list)
    ]
    batches = make_sorted_batches(eff_texts, batch_size, cluster_ids=cluster_ids if is_resample else None)
    inv = np.argsort([i for b in batches for i in b])
    f_lists, m_lists = {s: [] for s in BLT_FM_STAGES}, {s: [] for s in BLT_FM_STAGES}
    span_rates, b_flags, resample_fracs, row_rms = [], [], [], []
    collector.enabled = True

    for idxs in batches:
        mean_m, seq_len = _run_blt_collect_batch(
            idxs, texts, spans_list, cluster_ids, model=model, tokenizer=tokenizer, patcher=patcher,
            collector=collector, max_bytes=max_bytes, dev=dev, hook=hook, is_resample=is_resample,
            resample_offset=resample_offset, patch_cache=patch_cache,
            isolated_patching=isolated_patching, prefix_causal_spans=prefix_causal_spans,
        )
        for s in BLT_FM_STAGES:
            f_lists[s].append(collector.captured_final[s])
            m_lists[s].append(collector.captured_mean[s])
        b_flags.append(collector.ends_at_patch_boundary)
        _append_blt_batch_rates(span_rates, mean_m, seq_len, hook, is_off)
        if hook is not None and getattr(hook, "last_resample_changed_frac", None) is not None:
            resample_fracs.append(float(hook.last_resample_changed_frac))
        if hook is not None and getattr(hook, "last_gathered_row_rms", None) is not None:
            row_rms.append(float(hook.last_gathered_row_rms))

    return {
        "final": {s: np.concatenate(v, axis=0)[inv] for s, v in f_lists.items()},
        "mean": {s: np.concatenate(v, axis=0)[inv] for s, v in m_lists.items()},
        "span_rate": np.asarray(span_rates, dtype=np.float32)[inv],
        "ends_at_patch_boundary": np.concatenate(b_flags, axis=0)[inv],
        "mean_resample_changed_frac": float(np.mean(resample_fracs)) if resample_fracs else None,
        "mean_gathered_row_rms": float(np.mean(row_rms)) if row_rms else None,
    }
