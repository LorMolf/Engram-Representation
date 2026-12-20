"""
Unit tests for peer-reviewed ACL semiotic metrics and UTF-8/BPE character-span masking.
"""

from __future__ import annotations

import numpy as np

from data.semiotic_datasets import (
    _span_from_word_flags,
    char_span_to_bpe_mask,
    char_span_to_utf8_byte_mask,
)
from evaluation.semiotic_metrics import (
    compute_cloud_geometry,
    compute_crosslingual_alignment,
    compute_hubness_skewness,
    compute_isoscore,
    compute_mwe_noncompositionality,
    compute_sense_separation,
)


def test_isoscore_distinguishes_isotropic_from_collapsed() -> None:
    """
    Verify Rudman et al. (ACL 2022) IsoScore approaches 1 for isotropic Gaussian and 0 for rank-1 clouds.
    """
    rng = np.random.default_rng(42)
    iso = rng.standard_normal((1000, 32))
    collapsed = rng.standard_normal((1000, 1)) @ rng.standard_normal((1, 32))
    assert compute_isoscore(iso) > 0.85
    assert compute_isoscore(collapsed) < 0.05


def test_cloud_geometry_and_hubness_separate_clusters() -> None:
    """
    Verify cosine Silhouette, 1-NN/5-NN purity, PCA cloud, and hubness on separated Gaussian clusters.
    """
    rng = np.random.default_rng(7)
    centers = np.eye(4, 16) * 4.0
    xs, ys = [], []
    for ci in range(4):
        xs.append(centers[ci] + 0.15 * rng.standard_normal((30, 16)))
        ys.extend([f"cat_{ci}"] * 30)
    x = np.concatenate(xs, axis=0)
    res = compute_cloud_geometry(x, ys)
    assert res["silhouette_cosine"] > 0.80
    assert res["knn1_purity"] == 1.0
    assert res["knn5_purity"] == 1.0
    assert res["intra_minus_inter_cos"] > 0.70
    assert len(res["pca_cloud"]["coords_3d"]) == 120
    hub = compute_hubness_skewness(x, k=5)
    assert hub["max_occ"] >= 5


def test_sense_separation_and_mwe_noncompositionality() -> None:
    """
    Verify WiC sense separation (Ethayarajh self-similarity + cosine AUROC) and MAGPIE paired MWE metrics.
    """
    rng = np.random.default_rng(11)
    base = rng.standard_normal((60, 16))
    y = np.array([1] * 30 + [0] * 30)
    emb2 = np.where(y[:, None] == 1, base + 0.1 * rng.standard_normal((60, 16)), -base + 0.1 * rng.standard_normal((60, 16)))
    sres = compute_sense_separation(base, emb2, y)
    assert sres["sense_separation_margin"] > 1.2
    assert sres["unsupervised_cos_auroc"] > 0.99
    assert sres["probe_acc"] > 0.90

    # Construct 3 paired MWEs where idiomatic vectors shift away from literal part means.
    part_means = np.repeat(np.eye(3, 16), 8, axis=0)
    is_idiom = np.tile(np.array([1, 1, 1, 1, 0, 0, 0, 0]), 3)
    mwe_ids = ["mwe_a"] * 8 + ["mwe_b"] * 8 + ["mwe_c"] * 8
    ortho = np.roll(part_means, shift=5, axis=1)
    phrase_embs = np.where(is_idiom[:, None] == 1, ortho, part_means) + 0.05 * rng.standard_normal((24, 16))
    gates = np.where(is_idiom == 1, 0.09, 0.03)
    mres = compute_mwe_noncompositionality(phrase_embs, part_means, is_idiom, mwe_ids, native_gates=gates)
    assert mres["n_paired_mwes"] == 3
    assert mres["within_mwe_silhouette_mean"] > 0.85
    assert mres["within_mwe_comp_shift_delta"] > 0.80
    assert mres["within_mwe_native_gate_delta"] > 0.05


def test_crosslingual_alignment_and_utf8_span_mapping() -> None:
    """
    Verify FLORES EN-ZH CSLS retrieval and exact UTF-8 byte + BPE span alignment on mixed ASCII/Hanzi.
    """
    rng = np.random.default_rng(19)
    en = rng.standard_normal((40, 24))
    zh = en + 0.5 * np.ones((1, 24)) + 0.05 * rng.standard_normal((40, 24))
    cl = compute_crosslingual_alignment(en, zh, k=5)
    assert cl["csls_recall_at_1"] == 1.0
    assert cl["mutual_knn_10"] > 0.90
    assert cl["parallel_cos_margin"] > 0.40

    # Check exact 3-byte UTF-8 Hanzi offset mapping with BOS=1.
    txt = "你好世界 hello"
    bmask = char_span_to_utf8_byte_mask(txt, 2, 4, seq_len=20, has_bos=True)
    # "你好" = 6 bytes -> BOS(1) + 6 = index 7; "世界" = 6 bytes -> indices 7..12 inclusive.
    assert np.where(bmask)[0].tolist() == [7, 8, 9, 10, 11, 12]

    span = _span_from_word_flags("She spilled the beans yesterday", [0, 1, 1, 1, 0])
    assert span == (4, 21)
    bpe_m = char_span_to_bpe_mask([(0, 3), (4, 11), (12, 15), (16, 21), (22, 31)], span[0], span[1])
    assert bpe_m.tolist() == [False, True, True, True, False]
