"""
ACL semiotic & embedding-space cloud audit for Qwen4-35B-A3B-FP8 and Meta BLT-1B.

Evaluates three zero-retraining semantic/semiotic benchmarks directly on saved BRM checkpoints:
- Experiment A (Non-Compositional Semiotics): MAGPIE paired figurative vs. literal MWEs (native gate &
  BRM boundary delta, within-MWE literal/idiom cloud Silhouette, same-layer compositionality shift).
- Experiment B (Polysemy & Conceptual-Space Clouds): WiC full validation (Ethayarajh self-similarity,
  intra/inter sense margin, cosine AUROC, linear probe + V-info) and PopQA 8-category entity clouds
  (cosine Silhouette, Davies-Bouldin, 1/5-NN purity, Rudman ACL-2022 IsoScore, Hubness, 3D PCA).
- Experiment C (Cross-Lingual Signifier Invariance): FLORES EN-ZH parallel clouds (raw & CSLS Recall@1/5,
  parallel cosine margin, Mutual k-NN, language-island Silhouette, 3D PCA).

Usage:
    python -m evaluation.audit_semiotic_semantics --model blt \
        --ckpt-dir .cache/runs/blt_1b_hnet_conv --out-path results/blt_1b_semiotic_audit.json
    python -m evaluation.audit_semiotic_semantics --model qwen4 \
        --ckpt-dir .cache/runs/qwen4_hnet_conv --out-path results/qwen4_semiotic_audit.json
"""

from __future__ import annotations

import argparse
import functools
import gc
import json
import time
from pathlib import Path

import numpy as np
import torch

from data.semiotic_datasets import (
    char_span_to_bpe_mask,
    char_span_to_utf8_byte_mask,
    load_flores_en_zh_pairs,
    load_magpie_idiom_pairs,
    load_popqa_category_clouds,
    load_wic_full_validation,
)
from evaluation.acl_bootstrap_stats import model_slug_from_id
from evaluation.engram_adapters import input_device, load_qwen_engram_model
from evaluation.qwen4_router_ops import (
    ModeSpec,
    Qwen4ExtendedEngramController,
    load_brm_checkpoint,
    restore_engram_projections,
    snapshot_engram_projections,
)
from evaluation.semiotic_metrics import (
    compute_cloud_geometry,
    compute_crosslingual_alignment,
    compute_mwe_noncompositionality,
    compute_sense_separation,
)
from memory.official_hnet import RoutingModule


QWEN4_TAP_LAYERS = (2, 12, 20, 28, 36)
BLT_TAP_STAGES = ("enc_out", "dec_mid", "dec_out")


class _EarlyStopForward(Exception):
    """
    Internal short-circuit raised after the deepest tapped layer to skip unused top layers and lm_head.
    """


class Qwen4SpanCollector:
    """
    Captures span-pooled 2048-dim hidden states across selected Qwen4 decoder layers without keeping sequences.
    """

    def __init__(self, model, tap_layers: tuple[int, ...] = QWEN4_TAP_LAYERS) -> None:
        self.lm = model.model.language_model
        self.hc_count = int(model.config.text_config.hc_count)
        self.hidden_size = int(model.config.text_config.hidden_size)
        self.tap_layers = tuple(int(i) for i in tap_layers)
        self.max_layer = max(self.tap_layers)
        self.span_mask: torch.Tensor | None = None
        self.captured: dict[str, np.ndarray] = {}
        self._handles = []
        for idx in self.tap_layers:
            self._handles.append(self.lm.layers[idx - 1].register_forward_hook(self._make_hook(idx)))

    def _make_hook(self, layer_idx: int):
        def _hook(_mod, _inp, out):
            tensor = out[0] if isinstance(out, tuple) else out
            self.captured[f"L{layer_idx}"] = self._pool_span(tensor)
            if layer_idx == self.max_layer:
                raise _EarlyStopForward()

        return _hook

    def _pool_span(self, tensor: torch.Tensor) -> np.ndarray:
        assert self.span_mask is not None
        x = tensor.detach().float()
        if x.shape[-1] == self.hc_count * self.hidden_size:
            x = x.unflatten(-1, (self.hc_count, self.hidden_size)).mean(dim=-2)
        m = self.span_mask.to(x.device).float()
        denom = m.sum(dim=1, keepdim=True).clamp_min(1.0)
        return ((x * m.unsqueeze(-1)).sum(dim=1) / denom).cpu().numpy()

    def close(self) -> None:
        for h in self._handles:
            h.remove()
        self._handles.clear()


class BLTSpanCollector:
    """
    Captures byte-span-pooled 1024-dim hidden states from BLT local encoder and local decoder stages.
    """

    def __init__(self, model) -> None:
        self.span_mask: torch.Tensor | None = None
        self.seq_len: int = 0
        self.captured: dict[str, np.ndarray] = {}
        mid_idx = len(model.local_decoder.layers) // 2
        self._handles = [
            model.local_encoder.layers[-1].register_forward_hook(self._make_hook("enc_out", tail=True)),
            model.local_decoder.layers[mid_idx].register_forward_hook(self._make_hook("dec_mid", tail=False)),
            model.local_decoder.norm.register_forward_hook(self._make_hook("dec_out", tail=False)),
        ]

    def _make_hook(self, name: str, tail: bool):
        def _hook(_mod, _inp, out):
            tensor = out[0] if isinstance(out, tuple) else out
            x = tensor.detach().float()
            if tail and x.shape[1] > self.seq_len:
                x = x[:, -self.seq_len :, :]
            m = self.span_mask.to(x.device).float()
            denom = m.sum(dim=1, keepdim=True).clamp_min(1.0)
            self.captured[name] = ((x * m.unsqueeze(-1)).sum(dim=1) / denom).cpu().numpy()

        return _hook

    def close(self) -> None:
        for h in self._handles:
            h.remove()
        self._handles.clear()


def _build_bpe_span_mask(offsets: list, attn: np.ndarray, char_spans: list[tuple[int, int] | None]) -> np.ndarray:
    """
    Build per-example boolean BPE span masks matching `[char_start, char_end)` or BOS-excluded text.
    """
    smask = np.zeros(attn.shape, dtype=bool)
    for i, (off, sp) in enumerate(zip(offsets, char_spans)):
        valid = attn[i].astype(bool)
        if sp is None:
            row = valid.copy()
            if row.sum() > 1:
                row[0] = False
            smask[i] = row
        else:
            row = char_span_to_bpe_mask([(int(a), int(b)) for a, b in off], sp[0], sp[1]) & valid
            smask[i] = row if row.any() else valid
    return smask


def _extract_qwen4_spans(
    texts: list[str],
    char_spans: list[tuple[int, int] | None],
    collect_span_gate: bool,
    *,
    model,
    tokenizer,
    controller: Qwen4ExtendedEngramController,
    collector: Qwen4SpanCollector,
    batch_size: int,
    max_length: int = 192,
) -> tuple[dict[str, np.ndarray], np.ndarray | None, np.ndarray | None]:
    """
    Run Qwen4 forward passes extracting span-pooled layer states and optional per-span gate/route stats.
    """
    dev = input_device(model)
    order = sorted(range(len(texts)), key=lambda i: len(texts[i]))
    inv = np.argsort(order)
    per_layer: dict[str, list[np.ndarray]] = {f"L{i}": [] for i in collector.tap_layers}
    span_gates, span_rates = [], []
    controller.record_gate = collect_span_gate
    controller.reset_stats()

    for start in range(0, len(order), batch_size):
        idxs = order[start : start + batch_size]
        b_texts = [texts[i] for i in idxs]
        b_spans = [char_spans[i] for i in idxs]
        enc = tokenizer(
            b_texts, return_tensors="pt", padding=True, truncation=True,
            max_length=max_length, return_offsets_mapping=True,
        )
        offsets = enc.pop("offset_mapping").tolist()
        attn = enc["attention_mask"]
        smask = _build_bpe_span_mask(offsets, attn.numpy(), b_spans)
        collector.span_mask = torch.from_numpy(smask)
        collector.captured.clear()
        controller.gate_records.clear()
        with torch.no_grad():
            try:
                model(input_ids=enc["input_ids"].to(dev), attention_mask=attn.to(dev), use_cache=False)
            except _EarlyStopForward:
                pass

        for k in per_layer:
            per_layer[k].append(collector.captured[k])
        if collect_span_gate and controller.gate_records:
            rec = controller.gate_records[-1]
            am, pm = rec["alpha_mean"], rec.get("mask_official")
            for i in range(len(b_texts)):
                m = smask[i]
                span_gates.append(float(am[i, m].mean()) if m.any() else float("nan"))
                span_rates.append(float(pm[i, m].mean()) if (pm is not None and m.any()) else float(controller.realized_lookup_rate()))

    stacked = {k: np.concatenate(v, axis=0)[inv] for k, v in per_layer.items()}
    g_arr = np.asarray(span_gates, dtype=np.float64)[inv] if collect_span_gate and span_gates else None
    r_arr = np.asarray(span_rates, dtype=np.float64)[inv] if collect_span_gate and span_rates else None
    return stacked, r_arr, g_arr


def _build_blt_span_mask(texts: list[str], char_spans: list[tuple[int, int] | None], valid_np: np.ndarray) -> np.ndarray:
    """
    Build per-example boolean UTF-8 byte span masks aligned to BLT sequences.
    """
    seq_len = int(valid_np.shape[1])
    smask = np.zeros((len(texts), seq_len), dtype=bool)
    for i, (txt, sp) in enumerate(zip(texts, char_spans)):
        if sp is None:
            row = valid_np[i].copy()
            if row.sum() > 1:
                row[0] = False
            smask[i] = row
        else:
            row = char_span_to_utf8_byte_mask(txt, sp[0], sp[1], seq_len, has_bos=True) & valid_np[i]
            smask[i] = row if row.any() else valid_np[i]
    return smask


def _record_blt_span_rates(
    span_rates: list[float],
    smask: np.ndarray,
    seq_len: int,
    hook,
    is_off: bool,
) -> None:
    """
    Append realized byte-span lookup rates for one BLT batch from the active routing hook.
    """
    bmask = (
        hook.last_routing_output.boundary_mask.cpu().numpy()
        if (hook is not None and hook.last_routing_output is not None)
        else None
    )
    for i in range(smask.shape[0]):
        m = smask[i]
        if is_off:
            span_rates.append(0.0)
        elif bmask is not None:
            bm_i = bmask[i, -seq_len:] if bmask.shape[1] >= seq_len else bmask[i]
            span_rates.append(float(bm_i[m[: len(bm_i)]].mean()) if m.any() else float("nan"))
        else:
            span_rates.append(1.0)


def _extract_blt_spans(
    texts: list[str],
    char_spans: list[tuple[int, int] | None],
    collect_span_rate: bool,
    *,
    model,
    tokenizer,
    patcher,
    collector: BLTSpanCollector,
    batch_size: int,
    max_bytes: int,
    dev: torch.device,
    hook=None,
    is_off: bool = False,
    patch_cache: dict | None = None,
) -> tuple[dict[str, np.ndarray], np.ndarray | None, None]:
    """
    Run BLT-1B forward passes extracting UTF-8 byte-span-pooled hidden states and optional span route rates.
    """
    from evaluation.audit_blt_engram import _encode_byte_batch  # noqa: PLC0415

    per_stage: dict[str, list[np.ndarray]] = {s: [] for s in BLT_TAP_STAGES}
    span_rates: list[float] = []
    for start in range(0, len(texts), batch_size):
        b_texts = texts[start : start + batch_size]
        cache_key = tuple(b_texts)
        if patch_cache is not None and cache_key in patch_cache:
            toks_c, valid_c, pl_c = patch_cache[cache_key]
            toks, valid, patch_lengths = toks_c.to(dev), valid_c.to(dev), pl_c.to(dev)
        else:
            toks, valid, _ = _encode_byte_batch(tokenizer, b_texts, max_bytes, dev)
            with torch.no_grad():
                patch_lengths, _ = patcher.patch(toks, include_next_token=True)
            if patch_cache is not None:
                patch_cache[cache_key] = (toks.cpu(), valid.cpu(), patch_lengths.cpu())

        seq_len = int(toks.shape[1])
        smask = _build_blt_span_mask(b_texts, char_spans[start : start + batch_size], valid.cpu().numpy())
        collector.span_mask = torch.from_numpy(smask)
        collector.seq_len = seq_len
        collector.captured.clear()
        with torch.no_grad():
            if hook is not None:
                hook.valid_mask = valid
            model(toks, patch_lengths=patch_lengths)

        for s in BLT_TAP_STAGES:
            per_stage[s].append(collector.captured[s])
        if collect_span_rate:
            _record_blt_span_rates(span_rates, smask, seq_len, hook, is_off)

    stacked = {s: np.concatenate(v, axis=0) for s, v in per_stage.items()}
    r_arr = np.asarray(span_rates, dtype=np.float64) if collect_span_rate and span_rates else None
    return stacked, r_arr, None


def _build_magpie_word_inventory(magpie_rows: list[dict]) -> tuple[list[str], list[list[int]]]:
    """
    Collect unique constituent words of every MAGPIE MWE span for same-layer compositionality shift.
    """
    word_to_idx: dict[str, int] = {}
    words: list[str] = []
    item_word_indices: list[list[int]] = []
    for row in magpie_rows:
        span_txt = row["text"][row["char_start"] : row["char_end"]].strip()
        parts = [w for w in span_txt.split() if w] or [row["idiom"]]
        idxs = []
        for w in parts:
            key = w.lower()
            if key not in word_to_idx:
                word_to_idx[key] = len(words)
                words.append(w)
            idxs.append(word_to_idx[key])
        item_word_indices.append(idxs)
    return words, item_word_indices


def _score_all_benchmarks(
    extract_fn,
    layers: tuple[str, ...],
    magpie_rows: list[dict],
    magpie_words: list[str],
    magpie_word_idxs: list[list[int]],
    wic_rows: list[dict],
    popqa_rows: list[dict],
    flores_rows: list[dict],
) -> dict:
    """
    Run Experiments A (MAGPIE), B1 (WiC), B2 (PopQA clouds), and C (FLORES EN-ZH) for one active mode.
    """
    # Experiment A: MAGPIE idioms + isolated constituent words in the exact same layer basis.
    m_texts = [r["text"] for r in magpie_rows]
    m_spans = [(r["char_start"], r["char_end"]) for r in magpie_rows]
    m_embs, m_rates, m_gates = extract_fn(m_texts, m_spans, True)
    w_embs, _, _ = extract_fn(magpie_words, [None] * len(magpie_words), False)
    m_is_idiom = np.asarray([r["is_idiom"] for r in magpie_rows], dtype=np.int64)
    m_ids = [r["idiom"] for r in magpie_rows]

    # Experiment B1: WiC full validation target-word spans.
    w1_embs, _, _ = extract_fn([r["sentence1"] for r in wic_rows], [(r["start1"], r["end1"]) for r in wic_rows], False)
    w2_embs, _, _ = extract_fn([r["sentence2"] for r in wic_rows], [(r["start2"], r["end2"]) for r in wic_rows], False)
    w_labels = np.asarray([r["label"] for r in wic_rows], dtype=np.int64)

    # Experiment B2: PopQA 8-category entity clouds.
    p_embs, _, _ = extract_fn([r["text"] for r in popqa_rows], [(r["char_start"], r["char_end"]) for r in popqa_rows], False)
    p_cats = [r["category"] for r in popqa_rows]

    # Experiment C: FLORES EN-ZH parallel meaning clouds.
    en_embs, en_rates, _ = extract_fn([r["en"] for r in flores_rows], [None] * len(flores_rows), True)
    zh_embs, zh_rates, _ = extract_fn([r["zh"] for r in flores_rows], [None] * len(flores_rows), True)

    per_layer = {}
    for lay in layers:
        part_means = np.stack([w_embs[lay][idxs].mean(axis=0) for idxs in magpie_word_idxs], axis=0)
        per_layer[lay] = {
            "magpie_idioms": compute_mwe_noncompositionality(
                m_embs[lay], part_means, m_is_idiom, m_ids, route_rates=m_rates, native_gates=m_gates,
            ),
            "wic_polysemy": compute_sense_separation(w1_embs[lay], w2_embs[lay], w_labels),
            "popqa_entity_clouds": compute_cloud_geometry(p_embs[lay], p_cats),
            "flores_en_zh": compute_crosslingual_alignment(en_embs[lay], zh_embs[lay], k=10),
        }

    return {
        "layers": per_layer,
        "flores_en_rate": float(np.nanmean(en_rates)) if en_rates is not None else float("nan"),
        "flores_zh_rate": float(np.nanmean(zh_rates)) if zh_rates is not None else float("nan"),
    }


def _configure_qwen4_mode(
    mode_name: str,
    controller: Qwen4ExtendedEngramController,
    ple_snap: dict[str, torch.Tensor],
    ckpt_dir: Path,
    dev: torch.device,
) -> None:
    """
    Configure Qwen4 controller spec, official router, and adapted PLE projections for one mode.
    """
    restore_engram_projections(controller.ple, ple_snap)
    controller.official_router = None
    if mode_name == "on":
        controller.spec = ModeSpec(name="on", router="all", dechunk="zero", bits=8)
    elif mode_name == "off":
        controller.spec = ModeSpec(name="off", router="off", dechunk="zero", bits=8)
    elif mode_name == "fixed_stride_n4_ffill_int4":
        controller.spec = ModeSpec(name=mode_name, router="fixed_stride", dechunk="ffill", bits=4, target_rate=0.25)
    else:
        ckpt_map = {
            "brm_n2_int4": ("brm_n2_int4.pt", "ema", 0.50),
            "brm_n4_int4": ("brm_n4_int4.pt", "ema", 0.25),
            "brm_n4_en_only_int4": ("brm_n4_en_only_int4.pt", "ema", 0.25),
            "brm_n4_hardzero_int4": ("brm_n4_int4.pt", "zero", 0.25),
        }
        fname, dechunk, trate = ckpt_map[mode_name]
        rm, ple_proj, meta = load_brm_checkpoint(ckpt_dir / fname, int(controller.ple.hidden_size), dev)
        if ple_proj is not None:
            restore_engram_projections(controller.ple, ple_proj)
        controller.official_router = rm.eval() if rm is not None else None
        controller.spec = ModeSpec(
            name=mode_name,
            router="hnet_official",
            dechunk=dechunk,
            bits=4,
            target_rate=trate,
            dechunk_pos=str(meta.get("dechunk_pos", "pre")),
        )


def run_qwen4_semiotic_audit(args: argparse.Namespace, datasets: dict, payload: dict) -> None:
    """
    Execute Experiments A, B, and C across all converged Qwen4 regimes with incremental JSON saving.
    """
    model, tokenizer = load_qwen_engram_model(
        args.model_id,
        offload_dir=args.offload_dir,
        gpu_layers=args.gpu_layers,
        cpu_layers=args.cpu_layers,
        cluster_auto=(args.cluster_auto == "yes"),
    )
    controller = Qwen4ExtendedEngramController(model)
    ple_snap = snapshot_engram_projections(controller.ple)
    ple_dev = controller.ple.value_proj.weight.device
    tap_layers = (
        tuple(int(x.strip()) for x in args.tap_layers.split(",") if x.strip())
        if args.tap_layers
        else QWEN4_TAP_LAYERS
    )
    collector = Qwen4SpanCollector(model, tap_layers=tap_layers)
    layers = tuple(f"L{i}" for i in tap_layers)
    modes = ["on", "brm_n2_int4", "brm_n4_int4", "brm_n4_en_only_int4", "fixed_stride_n4_ffill_int4", "brm_n4_hardzero_int4", "off"]
    if args.modes:
        modes = [m.strip() for m in args.modes.split(",") if m.strip()]

    for mode in modes:
        if mode in payload["modes"] and not args.overwrite:
            print(f"[semiotic-qwen4] Skipping cached mode: {mode}", flush=True)
            continue
        t_m = time.time()
        _configure_qwen4_mode(mode, controller, ple_snap, args.ckpt_dir, ple_dev)
        ext_fn = functools.partial(
            _extract_qwen4_spans, model=model, tokenizer=tokenizer, controller=controller,
            collector=collector, batch_size=args.batch_size, max_length=192,
        )
        res = _score_all_benchmarks(
            ext_fn, layers, datasets["magpie"], datasets["magpie_words"], datasets["magpie_word_idxs"],
            datasets["wic"], datasets["popqa"], datasets["flores"],
        )
        res["elapsed_seconds"] = time.time() - t_m
        payload["modes"][mode] = res
        _save_json(args.out_path, payload)
        rep_key = "L20" if "L20" in res["layers"] else layers[-1]
        l20 = res["layers"][rep_key]
        print(
            f"[semiotic-qwen4] {mode:26s} | {rep_key} WiC={l20['wic_polysemy']['probe_acc']*100:.1f}% "
            f"(cosAUC={l20['wic_polysemy']['unsupervised_cos_auroc']:.3f}) "
            f"| PopQA Sil={l20['popqa_entity_clouds']['silhouette_cosine']:.3f} "
            f"Iso={l20['popqa_entity_clouds']['isoscore']:.3f} "
            f"| MAGPIE probe={l20['magpie_idioms']['idiom_vs_literal_probe_acc']*100:.1f}% "
            f"| FLORES R@1={l20['flores_en_zh']['csls_recall_at_1']*100:.1f}% ({res['elapsed_seconds']:.1f}s)",
            flush=True,
        )

    collector.close()
    del model
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def _configure_blt_mode(
    mode: str,
    blt_mod,
    orig_compute_hash,
    d_model: int,
    byte_group_sizes: list[int],
    ckpt_dir: Path,
    dev: torch.device,
):
    """
    Patch `blt_mod.compute_hash_embeddings` for one BLT-1B mode and return the active hook (or None).
    """
    from evaluation.train_hnet_blt import OfficialHNetBLTEngram, _BLTComputeHashHook  # noqa: PLC0415

    if mode == "on":
        blt_mod.compute_hash_embeddings = orig_compute_hash
        return None
    if mode == "off":
        blt_mod.compute_hash_embeddings = lambda local_encoder_tokens, local_encoder, *_a, **_kw: local_encoder.tok_embeddings(local_encoder_tokens)
        return None
    if mode == "fixed_stride_n4_ffill_int4":
        mod = OfficialHNetBLTEngram(
            d_model=d_model, bits=4, fixed_stride=4, byte_group_sizes=byte_group_sizes,
        ).to(dev).eval()
    else:
        mod = OfficialHNetBLTEngram(
            d_model=d_model, bits=4, byte_group_sizes=byte_group_sizes,
        ).to(dev).eval()
        sd = torch.load(ckpt_dir / f"{mode}.pt", map_location=dev, weights_only=True)
        mod.routing_module.load_state_dict(sd["routing_module"])
    hook = _BLTComputeHashHook(mod, blt_mod.byte_group_hash_function)
    blt_mod.compute_hash_embeddings = hook
    return hook


def run_blt_semiotic_audit(args: argparse.Namespace, datasets: dict, payload: dict) -> None:
    """
    Execute Experiments A, B, and C across all converged Meta BLT-1B regimes with incremental JSON saving.
    """
    from evaluation.audit_blt_engram import BLT_EVAL_MAX_BYTES, load_blt_model  # noqa: PLC0415

    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, tokenizer, patcher = load_blt_model(args.model_id, None, dev, lut_device=args.lut_device)
    import bytelatent.model.blt as blt_mod  # noqa: PLC0415
    orig_compute_hash = blt_mod.compute_hash_embeddings
    d_model = int(model.local_encoder.tok_embeddings.embedding_dim)
    byte_group_sizes = [int(g) for g in model.encoder_hash_byte_group_size]
    collector = BLTSpanCollector(model)
    patch_cache: dict = {}
    modes = ["on", "brm_n2_multi_int4", "brm_n4_multi_int4", "brm_n4_en_only_int4", "fixed_stride_n4_ffill_int4", "off"]
    if args.modes:
        modes = [m.strip() for m in args.modes.split(",") if m.strip()]

    for mode in modes:
        if mode in payload["modes"] and not args.overwrite:
            print(f"[semiotic-blt] Skipping cached mode: {mode}", flush=True)
            continue
        t_m = time.time()
        active_hook = _configure_blt_mode(
            mode, blt_mod, orig_compute_hash, d_model, byte_group_sizes, args.ckpt_dir, dev,
        )
        ext_fn = functools.partial(
            _extract_blt_spans, model=model, tokenizer=tokenizer, patcher=patcher, collector=collector,
            batch_size=args.batch_size, max_bytes=BLT_EVAL_MAX_BYTES, dev=dev,
            hook=active_hook, is_off=(mode == "off"), patch_cache=patch_cache,
        )
        res = _score_all_benchmarks(
            ext_fn, BLT_TAP_STAGES, datasets["magpie"], datasets["magpie_words"], datasets["magpie_word_idxs"],
            datasets["wic"], datasets["popqa"], datasets["flores"],
        )
        res["elapsed_seconds"] = time.time() - t_m
        payload["modes"][mode] = res
        _save_json(args.out_path, payload)
        dec = res["layers"]["dec_out"]
        print(
            f"[semiotic-blt] {mode:26s} | dec_out WiC={dec['wic_polysemy']['probe_acc']*100:.1f}% "
            f"(cosAUC={dec['wic_polysemy']['unsupervised_cos_auroc']:.3f}) "
            f"| PopQA Sil={dec['popqa_entity_clouds']['silhouette_cosine']:.3f} "
            f"Iso={dec['popqa_entity_clouds']['isoscore']:.3f} "
            f"| MAGPIE probe={dec['magpie_idioms']['idiom_vs_literal_probe_acc']*100:.1f}% "
            f"| FLORES R@1={dec['flores_en_zh']['csls_recall_at_1']*100:.1f}% ({res['elapsed_seconds']:.1f}s)",
            flush=True,
        )

    blt_mod.compute_hash_embeddings = orig_compute_hash
    collector.close()
    del model
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def _save_json(path: Path, payload: dict) -> None:
    """
    Write JSON output atomically so incremental per-mode progress survives preemption.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp.json")
    tmp.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    tmp.replace(path)


def resolve_semiotic_paths(
    model_id: str,
    ckpt_dir: str | Path,
    out_path: str | Path,
) -> tuple[Path, Path]:
    """
    Resolve model-scoped checkpoint and output JSON paths when `"auto"` is specified.
    """
    slug = model_slug_from_id(model_id)
    ck = Path(".cache/runs") / f"{slug}_hnet_conv" if str(ckpt_dir).strip().lower() == "auto" else Path(ckpt_dir)
    op = Path("results") / f"{slug}_semiotic_audit.json" if str(out_path).strip().lower() == "auto" else Path(out_path)
    return ck, op


def _load_or_init_semiotic_payload(
    out_path: Path,
    model_kind: str,
    model_id: str,
    overwrite: bool,
    dataset_counts: dict[str, int],
) -> dict:
    """
    Load an existing semiotic audit JSON verifying exact `model_id` parity, or initialize a fresh payload.
    """
    if out_path.is_file() and not overwrite:
        existing = json.loads(out_path.read_text(encoding="utf-8"))
        saved_id = existing.get("model_id")
        if saved_id != model_id:
            raise ValueError(f"Semiotic resume model_id mismatch at {out_path}: existing={saved_id!r} != {model_id!r}")
        return existing
    return {
        "model": model_kind,
        "model_id": model_id,
        "dataset_counts": dataset_counts,
        "modes": {},
    }


def parse_args() -> argparse.Namespace:
    """
    Parse CLI flags for the dual-model ACL semiotic & semantic-cloud audit.
    """
    p = argparse.ArgumentParser(description="Run ACL semiotic & embedding-cloud audits on Qwen4, Qwen3.8, or BLT.")
    p.add_argument("--model", choices=("qwen4", "blt"), required=True)
    p.add_argument("--model-id", default="")
    p.add_argument("--ckpt-dir", default="auto")
    p.add_argument("--out-path", default="auto")
    p.add_argument("--offload-dir", type=Path, default=Path("/content/offload"))
    p.add_argument("--gpu-layers", type=int, default=20)
    p.add_argument("--cpu-layers", type=int, default=20)
    p.add_argument("--cluster-auto", choices=("yes", "no"), default="no")
    p.add_argument("--lut-device", choices=("auto", "cpu", "cuda"), default="auto")
    p.add_argument("--max-magpie", type=int, default=400)
    p.add_argument("--max-wic", type=int, default=500)
    p.add_argument("--max-popqa", type=int, default=480)
    p.add_argument("--max-flores", type=int, default=250)
    p.add_argument("--batch-size", type=int, default=16)
    p.add_argument("--modes", default="")
    p.add_argument("--tap-layers", default="")
    p.add_argument("--overwrite", choices=("yes", "no"), default="no")
    p.add_argument("--smoke", action="store_true")
    args = p.parse_args()
    if not args.model_id:
        args.model_id = "Qwen/Qwen4-35B-A3B-FP8" if args.model == "qwen4" else "facebook/blt-1b"
    args.ckpt_dir, args.out_path = resolve_semiotic_paths(args.model_id, args.ckpt_dir, args.out_path)
    args.overwrite = args.overwrite == "yes"
    return args


def main() -> None:
    """
    Load off-the-shelf ACL semiotic benchmarks and run Qwen4, Qwen3.8, or BLT embedding-cloud audits.
    """
    args = parse_args()
    if args.smoke:
        args.max_magpie, args.max_wic, args.max_popqa, args.max_flores = 32, 32, 40, 24
        if not args.modes:
            args.modes = "on,brm_n4_int4" if args.model == "qwen4" else "on,brm_n4_multi_int4"

    t0 = time.time()
    magpie = load_magpie_idiom_pairs(max_items=args.max_magpie)
    m_words, m_widxs = _build_magpie_word_inventory(magpie)
    wic = load_wic_full_validation(max_pairs=args.max_wic)
    popqa = load_popqa_category_clouds(max_items=args.max_popqa)
    flores = load_flores_en_zh_pairs(max_pairs=args.max_flores)
    print(
        f"[semiotic] Loaded datasets: MAGPIE={len(magpie)} ({len(m_words)} words), "
        f"WiC={len(wic)}, PopQA={len(popqa)}, FLORES={len(flores)}",
        flush=True,
    )

    counts = {
        "magpie": len(magpie),
        "magpie_unique_words": len(m_words),
        "wic": len(wic),
        "popqa": len(popqa),
        "flores_en_zh": len(flores),
    }
    payload = _load_or_init_semiotic_payload(args.out_path, args.model, args.model_id, args.overwrite, counts)
    datasets = {
        "magpie": magpie,
        "magpie_words": m_words,
        "magpie_word_idxs": m_widxs,
        "wic": wic,
        "popqa": popqa,
        "flores": flores,
    }
    if args.model == "qwen4":
        run_qwen4_semiotic_audit(args, datasets, payload)
    else:
        run_blt_semiotic_audit(args, datasets, payload)
    payload["elapsed_seconds"] = time.time() - t0
    _save_json(args.out_path, payload)
    print(f"[semiotic] Saved {args.out_path} ({payload['elapsed_seconds']:.1f}s)", flush=True)


if __name__ == "__main__":
    main()
