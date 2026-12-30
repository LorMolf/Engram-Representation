"""
Exact 1-to-4-byte UTF-8 byte-position classification, chance/ceiling baselines, and lift diagnostics.

Separates 2-byte (Arabic, Turkish diacritics), 3-byte (Chinese, Hindi), and 4-byte UTF-8 characters into
explicit `(char_len, byte_in_char)` classes so character-completion routing can be distinguished from
a naive continuation-continuation bigram rule, with realized-rate chance `r`, theoretical ceiling
`min(1, r / f_c)`, and lift `P(hit | c) / r`.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import numpy as np


POSITION_CLASSES: tuple[str, ...] = (
    "ascii_1b",
    "utf8_2b_lead",
    "utf8_2b_final",
    "utf8_3b_lead",
    "utf8_3b_mid",
    "utf8_3b_final",
    "utf8_4b_lead",
    "utf8_4b_mid1",
    "utf8_4b_mid2",
    "utf8_4b_final",
    "utf8_orphan",
)


@dataclass(frozen=True)
class BytePositionMeta:
    """
    Per-byte UTF-8 position annotation aligned to one raw UTF-8 byte stream.
    """

    byte_val: int
    char_len: int
    byte_in_char: int
    codepoint_id: int
    role: str


def _lead_char_len(b: int) -> int:
    """
    Return the UTF-8 sequence length (`1..4`) for a lead byte, or `0` for continuation/invalid bytes.
    """
    if b < 0x80:
        return 1
    if 0xC2 <= b <= 0xDF:
        return 2
    if 0xE0 <= b <= 0xEF:
        return 3
    if 0xF0 <= b <= 0xF4:
        return 4
    return 0


def _role_for_position(char_len: int, byte_in_char: int) -> str:
    """
    Map valid `(char_len, byte_in_char)` indices (`0`-based) to canonical position-class names.
    """
    if char_len == 1:
        return "ascii_1b"
    if char_len == 2:
        return "utf8_2b_lead" if byte_in_char == 0 else "utf8_2b_final"
    if char_len == 3:
        return ("utf8_3b_lead", "utf8_3b_mid", "utf8_3b_final")[byte_in_char]
    if char_len == 4:
        return ("utf8_4b_lead", "utf8_4b_mid1", "utf8_4b_mid2", "utf8_4b_final")[byte_in_char]
    return "utf8_orphan"


def classify_utf8_bytes(raw_bytes: bytes | bytearray | Sequence[int]) -> list[BytePositionMeta]:
    """
    Annotate every byte in `raw_bytes` with exact `(char_len, byte_in_char, codepoint_id, role)`.
    """
    data = [int(b) for b in raw_bytes]
    out: list[BytePositionMeta] = []
    n = len(data)
    idx = 0
    cp_id = 0

    while idx < n:
        b = data[idx]
        clen = _lead_char_len(b)
        if clen == 1:
            out.append(BytePositionMeta(b, 1, 0, cp_id, "ascii_1b"))
            idx += 1
            cp_id += 1
            continue

        valid_seq = clen >= 2 and (idx + clen <= n) and all(0x80 <= data[idx + k] <= 0xBF for k in range(1, clen))
        if valid_seq:
            for k in range(clen):
                out.append(BytePositionMeta(data[idx + k], clen, k, cp_id, _role_for_position(clen, k)))
            idx += clen
            cp_id += 1
        else:
            out.append(BytePositionMeta(b, 0, 0, -1, "utf8_orphan"))
            idx += 1

    return out


def summarize_utf8_position_hits(
    raw_seqs: Sequence[bytes | Sequence[int]],
    hit_masks: Sequence[Sequence[bool] | np.ndarray],
    *,
    skip_first: bool = False,
) -> dict[str, object]:
    """
    Compute per-class hit rates, byte shares `f_c`, chance `r`, theoretical ceiling `min(1, r / f_c)`, and lift.
    """
    assert len(raw_seqs) == len(hit_masks), "raw_seqs and hit_masks length mismatch"
    hits = {c: 0 for c in POSITION_CLASSES}
    totals = {c: 0 for c in POSITION_CLASSES}
    total_bytes = 0
    total_hits = 0

    for raw, mask in zip(raw_seqs, hit_masks):
        metas = classify_utf8_bytes(raw)
        m_arr = np.asarray(mask, dtype=bool)
        assert m_arr.shape == (len(metas),), f"mask shape {m_arr.shape} != byte len {len(metas)}"
        start = 1 if skip_first else 0
        for pos in range(start, len(metas)):
            role = metas[pos].role
            h = int(bool(m_arr[pos]))
            totals[role] += 1
            hits[role] += h
            total_bytes += 1
            total_hits += h

    rate = float(total_hits / total_bytes) if total_bytes > 0 else 0.0
    classes_out: dict[str, dict[str, float | int | None]] = {}
    for cls in POSITION_CLASSES:
        tot = totals[cls]
        h = hits[cls]
        share = float(tot / total_bytes) if total_bytes > 0 else 0.0
        hit_rate = float(h / tot) if tot > 0 else None
        ceiling = float(min(1.0, rate / share)) if share > 0.0 else None
        lift = float(hit_rate / rate) if (hit_rate is not None and rate > 0.0) else None
        sat = float(hit_rate / ceiling) if (hit_rate is not None and ceiling is not None and ceiling > 0.0) else None
        classes_out[cls] = {
            "hits": h,
            "total": tot,
            "share_f_c": share,
            "hit_rate": hit_rate,
            "chance_r": rate,
            "ceiling_min_1_r_over_fc": ceiling,
            "lift_over_chance": lift,
            "ceiling_saturation": sat,
        }

    return {
        "total_bytes": total_bytes,
        "total_hits": total_hits,
        "realized_rate": rate,
        "skip_first": bool(skip_first),
        "classes": classes_out,
    }


def summarize_multibyte_completion_test(summary: dict[str, object]) -> dict[str, float | None]:
    """
    Extract concise 2-byte (Arabic/Latin-ext) vs 3-byte (Chinese/Hindi) character-completion diagnostics.
    """
    cls = summary["classes"]
    assert isinstance(cls, dict)
    r2_lead = cls["utf8_2b_lead"]["hit_rate"]
    r2_fin = cls["utf8_2b_final"]["hit_rate"]
    r3_lead = cls["utf8_3b_lead"]["hit_rate"]
    r3_mid = cls["utf8_3b_mid"]["hit_rate"]
    r3_fin = cls["utf8_3b_final"]["hit_rate"]
    return {
        "realized_rate": float(summary["realized_rate"]),
        "two_byte_lead_rate": r2_lead,
        "two_byte_final_rate": r2_fin,
        "two_byte_final_minus_lead": (float(r2_fin) - float(r2_lead)) if (r2_fin is not None and r2_lead is not None) else None,
        "two_byte_final_lift": cls["utf8_2b_final"]["lift_over_chance"],
        "three_byte_lead_rate": r3_lead,
        "three_byte_mid_rate": r3_mid,
        "three_byte_final_rate": r3_fin,
        "three_byte_final_minus_lead": (float(r3_fin) - float(r3_lead)) if (r3_fin is not None and r3_lead is not None) else None,
        "three_byte_final_lift": cls["utf8_3b_final"]["lift_over_chance"],
        "three_byte_final_ceiling": cls["utf8_3b_final"]["ceiling_min_1_r_over_fc"],
    }
