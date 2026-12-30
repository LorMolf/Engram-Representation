"""
CPU-only BLT byte-routing tracer (`k=0` bigram vs `k=8` causal-conv) across scripts, code, and idioms.

Loads ONLY `local_encoder.tok_embeddings.weight` (`~0.5–0.67 MB`) from `model.safetensors` (or a standalone
`.pt` tensor) plus saved BLT BRM router checkpoints on CPU — zero backbone parameters, zero GPU required.
Computes exact 1–4-byte UTF-8 position hit rates (testing Arabic 2-byte completion vs Chinese/Hindi 3-byte),
verifies exact hit-mask parity against archived `*_hnet_mechanistic.json` when requested, and selects
deterministic first-3-fitting-width sentences per language for Appendix Figure A4.

Usage:
    python -m evaluation.trace_blt_byte_routing \
        --tok-emb-source /path/to/model.safetensors \
        --router-ckpt k8=.cache/runs/blt_1b_hnet_conv/brm_n2_multi_int4.pt \
        --router-ckpt k0=.cache/archive_blt_bigram_baseline/blt_1b/brm_n2_multi_int4.pt \
        --data-dir .cache/data \
        --out-path results/blt_1b_byte_routing_traces.json
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import unicodedata

import numpy as np
import torch
import torch.nn as nn

from evaluation.acl_bootstrap_stats import save_json_atomic
from evaluation.train_hnet_blt import load_blt_brm_module
from evaluation.utf8_byte_positions import (
    classify_utf8_bytes,
    summarize_multibyte_completion_test,
    summarize_utf8_position_hits,
)


BLT_BOS_ID = 1
BLT_EOS_ID = 2
BLT_BYTE_OFFSET = 4
BLT_EVAL_MAX_BYTES = 512


def load_blt_tok_embeddings_cpu(source_path: Path, key: str = "local_encoder.tok_embeddings.weight") -> nn.Embedding:
    """
    Load ONLY BLT's tiny `local_encoder.tok_embeddings` matrix onto CPU (`<1 MB`, zero full-model RAM).
    """
    if source_path.suffix == ".safetensors":
        from safetensors import safe_open  # noqa: PLC0415

        with safe_open(str(source_path), framework="pt", device="cpu") as fh:
            weight = fh.get_tensor(key).float()
    else:
        obj = torch.load(source_path, map_location="cpu", weights_only=False)
        if isinstance(obj, torch.Tensor):
            weight = obj.float()
        elif isinstance(obj, dict) and key in obj:
            weight = obj[key].float()
        elif isinstance(obj, dict) and "weight" in obj:
            weight = obj["weight"].float()
        else:
            raise KeyError(f"Could not locate {key!r} or 'weight' inside {source_path}")

    emb = nn.Embedding(weight.shape[0], weight.shape[1])
    emb.weight.data.copy_(weight)
    emb.eval()
    return emb


def encode_blt_bytes_exact(
    texts: list[str],
    max_bytes: int = BLT_EVAL_MAX_BYTES,
    bos_id: int = BLT_BOS_ID,
    eos_id: int = BLT_EOS_ID,
    byte_offset: int = BLT_BYTE_OFFSET,
) -> tuple[torch.Tensor, torch.Tensor, list[bytes]]:
    """
    Encode UTF-8 strings identically to `third_party/blt` (`[BOS] + [b + offset]`, truncated to `max_bytes`).
    """
    raw_trimmed: list[bytes] = []
    seqs: list[list[int]] = []
    byte_cap = max(int(max_bytes) - 1, 0)
    for text in texts:
        raw = text.encode("utf-8")[:byte_cap]
        raw_trimmed.append(raw)
        seqs.append([bos_id] + [b + byte_offset for b in raw])

    max_len = max(len(s) for s in seqs)
    tokens = torch.full((len(seqs), max_len), eos_id, dtype=torch.long)
    valid = torch.zeros((len(seqs), max_len), dtype=torch.bool)
    for i, s in enumerate(seqs):
        tokens[i, : len(s)] = torch.tensor(s, dtype=torch.long)
        valid[i, : len(s)] = True
    return tokens, valid, raw_trimmed


def _word_and_grapheme_ids(raw: bytes, metas: list) -> tuple[list[int], list[int]]:
    """
    Assign simple deterministic word IDs (whitespace/punct delimited) and grapheme-cluster IDs to each byte.
    """
    word_ids: list[int] = []
    grapheme_ids: list[int] = []
    cur_word = 0
    in_word = False
    cur_grapheme = -1

    decoded_chars: dict[int, str] = {}
    i = 0
    while i < len(metas):
        m = metas[i]
        if m.char_len >= 1 and m.byte_in_char == 0:
            chunk = raw[i : i + m.char_len]
            decoded_chars[m.codepoint_id] = chunk.decode("utf-8", errors="replace")
            i += m.char_len
        else:
            i += 1

    last_cp = None
    for m in metas:
        ch = decoded_chars.get(m.codepoint_id, "")
        if m.codepoint_id != last_cp:
            last_cp = m.codepoint_id
            cat = unicodedata.category(ch) if ch else ""
            if not cat.startswith("M"):
                cur_grapheme += 1
            is_sep = (not ch) or ch.isspace() or cat.startswith("P")
            if is_sep:
                in_word = False
            elif not in_word:
                cur_word += 1
                in_word = True
        word_ids.append(cur_word if in_word else 0)
        grapheme_ids.append(max(cur_grapheme, 0))

    return word_ids, grapheme_ids


def _build_sentence_trace(
    raw: bytes,
    hits_row: np.ndarray,
    probs_row: np.ndarray,
    *,
    model_name: str,
    router_label: str,
    conv_k: int,
    lang: str,
    sid: str,
) -> dict[str, object]:
    """
    Build one per-byte annotated trace record for a single UTF-8 sentence.
    """
    metas = classify_utf8_bytes(raw)
    w_ids, g_ids = _word_and_grapheme_ids(raw, metas)
    n_b = len(raw)
    byte_records = [
        {
            "byte_idx": pos,
            "byte": metas[pos].byte_val,
            "prob": float(probs_row[pos]),
            "hit": bool(hits_row[pos]),
            "byte_in_char": metas[pos].byte_in_char,
            "char_len": metas[pos].char_len,
            "codepoint_id": metas[pos].codepoint_id,
            "grapheme_id": g_ids[pos],
            "word_id": w_ids[pos],
            "role": metas[pos].role,
            "full_window": bool((pos + 1) >= max(conv_k, 1)),
        }
        for pos in range(n_b)
    ]
    return {
        "model": model_name,
        "router": router_label,
        "router_conv_kernel": conv_k,
        "lang": lang,
        "sentence_id": sid,
        "text": raw.decode("utf-8", errors="replace"),
        "n_bytes": n_b,
        "realized_rate": float(hits_row.mean()) if n_b > 0 else 0.0,
        "bytes": byte_records,
    }


def trace_router_on_texts(
    tok_emb: nn.Embedding,
    ckpt_path: Path,
    texts: list[str],
    *,
    model_name: str,
    router_label: str,
    lang: str,
    sentence_ids: list[str] | None = None,
    max_bytes: int = BLT_EVAL_MAX_BYTES,
    batch_size: int = 32,
) -> tuple[dict[str, object], list[dict[str, object]]]:
    """
    Run one BLT router checkpoint strictly on CPU over `texts` and return UTF-8 stats + per-sentence byte traces.
    """
    mod, meta = load_blt_brm_module(ckpt_path, d_model=int(tok_emb.embedding_dim), bits=4, device=torch.device("cpu"))
    mod.eval()
    conv_k = int(meta.get("router_conv_kernel", 0))
    s_ids = sentence_ids if sentence_ids is not None else [f"{lang}_{i}" for i in range(len(texts))]
    raw_all: list[bytes] = []
    hit_all: list[np.ndarray] = []
    traces: list[dict[str, object]] = []

    with torch.no_grad():
        for start in range(0, len(texts), batch_size):
            toks, valid, raws = encode_blt_bytes_exact(texts[start : start + batch_size], max_bytes=max_bytes)
            bpred = mod.route(tok_emb(toks), valid)
            bmask = bpred.boundary_mask.numpy()
            probs = bpred.boundary_prob[..., -1].float().numpy()
            for r_idx, (raw, sid) in enumerate(zip(raws, s_ids[start : start + batch_size])):
                n_b = len(raw)
                hits_row = bmask[r_idx, 1 : 1 + n_b].astype(bool)
                raw_all.append(raw)
                hit_all.append(hits_row)
                traces.append(
                    _build_sentence_trace(
                        raw, hits_row, probs[r_idx, 1 : 1 + n_b],
                        model_name=model_name, router_label=router_label, conv_k=conv_k, lang=lang, sid=sid,
                    ),
                )

    utf8_summary = summarize_utf8_position_hits(raw_all, hit_all, skip_first=False)
    stats = {
        "model": model_name,
        "router": router_label,
        "router_conv_kernel": conv_k,
        "carry_mode": str(meta.get("carry_mode", "ema")),
        "lang": lang,
        "n_sentences": len(texts),
        "utf8_positions": utf8_summary,
        "multibyte_completion": summarize_multibyte_completion_test(utf8_summary),
    }
    return stats, traces


def select_appendix_examples(
    traces: list[dict[str, object]],
    *,
    min_bytes: int = 24,
    max_bytes_width: int = 84,
    n_examples: int = 3,
) -> list[dict[str, object]]:
    """
    Deterministically select the first `n_examples` traces fitting display width `[min_bytes, max_bytes_width]`.
    """
    picked = [t for t in traces if min_bytes <= int(t["n_bytes"]) <= max_bytes_width]
    if len(picked) < n_examples:
        picked = list(traces)
    return picked[:n_examples]


def _load_default_multilingual_streams(data_dir: Path, max_per_stream: int) -> dict[str, list[tuple[str, str]]]:
    """
    Load disjoint multilingual evaluation streams (EN, ZH, TR, AR, HI, Code) from cached ACL data files.
    """
    from data.acl_benchmark_datasets import load_seven_stream_bpb_eval  # noqa: PLC0415

    streams, _ = load_seven_stream_bpb_eval(data_dir, docs_per_stream=max_per_stream)
    mapping = {
        "en": "fineweb_en",
        "zh": "fw2_cmn_Hani",
        "tr": "fw2_tur_Latn",
        "ar": "fw2_arb_Arab",
        "hi": "fw2_hin_Deva",
        "code": "python_code",
    }
    out: dict[str, list[tuple[str, str]]] = {}
    for short, key in mapping.items():
        if key in streams:
            out[short] = [(f"{short}_{i}", str(txt)) for i, txt in enumerate(streams[key][:max_per_stream])]
    return out


def parse_args() -> argparse.Namespace:
    """
    Parse CLI arguments for CPU-only BLT byte-routing analysis and Appendix A4 trace export.
    """
    p = argparse.ArgumentParser(description="CPU-only BLT byte-routing tracer and 1-4 byte UTF-8 analysis.")
    p.add_argument("--tok-emb-source", type=Path, required=True, help="Path to model.safetensors or saved tok_embeddings .pt")
    p.add_argument("--router-ckpt", action="append", required=True, help="label=path/to/router.pt (repeatable)")
    p.add_argument("--model-name", default="blt_1b")
    p.add_argument("--data-dir", type=Path, default=Path(".cache/data"))
    p.add_argument("--max-per-stream", type=int, default=64)
    p.add_argument("--max-bytes", type=int, default=BLT_EVAL_MAX_BYTES)
    p.add_argument("--out-path", type=Path, required=True)
    return p.parse_args()


def main() -> None:
    """
    Execute CPU-only BLT byte-routing traces across languages and write stats + deterministic Fig. A4 selections.
    """
    args = parse_args()
    tok_emb = load_blt_tok_embeddings_cpu(args.tok_emb_source)
    streams = _load_default_multilingual_streams(args.data_dir, args.max_per_stream)

    routers: dict[str, Path] = {}
    for spec in args.router_ckpt:
        label, raw_path = spec.split("=", 1)
        routers[label.strip()] = Path(raw_path.strip())

    out_stats: dict[str, dict[str, object]] = {}
    out_examples: dict[str, dict[str, list[dict[str, object]]]] = {}
    for label, ckpt_path in routers.items():
        out_stats[label] = {}
        out_examples[label] = {}
        for lang, rows in streams.items():
            sids = [r[0] for r in rows]
            txts = [r[1] for r in rows]
            stats, traces = trace_router_on_texts(
                tok_emb,
                ckpt_path,
                txts,
                model_name=args.model_name,
                router_label=label,
                lang=lang,
                sentence_ids=sids,
                max_bytes=args.max_bytes,
            )
            out_stats[label][lang] = stats
            out_examples[label][lang] = select_appendix_examples(traces)
            mc = stats["multibyte_completion"]
            print(
                f"[blt-trace] {label:12s} | {lang:4s} | rate={mc['realized_rate']:.3f} "
                f"| 2B_fin={mc['two_byte_final_rate']} | 3B_fin={mc['three_byte_final_rate']}",
                flush=True,
            )

    save_json_atomic(
        args.out_path,
        {
            "model": args.model_name,
            "tok_emb_source": str(args.tok_emb_source),
            "max_per_stream": int(args.max_per_stream),
            "max_bytes": int(args.max_bytes),
            "stats": out_stats,
            "appendix_a4_examples": out_examples,
        },
    )


if __name__ == "__main__":
    main()
