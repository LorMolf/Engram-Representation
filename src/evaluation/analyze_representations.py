"""
Layer-by-layer representation metrics grounded in established NLP/ML evaluation templates.

Computes standard, peer-reviewed representation diagnostics across normalized depth (l/L)
without bespoke composite scores:
- Mean-centered cosine similarity, anisotropy, and effective rank (Ethayarajh 2019; Skean 2025).
- TwoNN intrinsic dimension on real vs word-shuffled text (Valeriani 2023; Cheng 2025).
- Global-vs-local cross-model alignment: Linear CKA, Orthogonal Procrustes, and local
  mutual k-NN (Ding 2021; Williams 2021; Huh 2024; Ben-Artzy & Schwartz 2026).
- Baseline-controlled linear probing measuring accuracy and conditional V-information gain
  over Layer 0 on PAWS and WiC (Hewitt et al. 2021; Belinkov 2022).
- Clean-vs-perturbed invariance across the five BLT/H-Net character corruptions.

Usage:
    python -m evaluation.analyze_representations \
        --models allenai/OLMo-2-0425-1B Qwen/Qwen3-0.6B \
        --data-dir .cache/data \
        --out-dir .cache/runs/repr_audit \
        --max-rows 200
"""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

import numpy as np
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, log_loss
from sklearn.model_selection import StratifiedKFold
from transformers import AutoModel, AutoTokenizer


# Numerical floor avoiding zero division in norms, entropy, and TwoNN ratios.
EPS = 1e-12

# Standard neighborhood size for Platonic Representation local mutual-kNN alignment.
DEFAULT_MUTUAL_KNN_K = 10

# Five BLT / H-Net character perturbations tracked in perturbation invariance curves.
PERTURBATION_MODES = ("antspeak", "drop", "randomcase", "repeat", "uppercase")


def center_and_normalize(embeddings: np.ndarray) -> np.ndarray:
    """
    Mean-center and L2-normalize representation rows to remove anisotropy cone shifts.

    Args:
        embeddings: Matrix of shape (num_samples, hidden_dim).

    Returns:
        Unit-norm mean-centered matrix of identical shape.
    """
    assert embeddings.ndim == 2, "embeddings must have shape (num_samples, hidden_dim)"
    centered = embeddings - embeddings.mean(axis=0, keepdims=True)
    norms = np.linalg.norm(centered, axis=1, keepdims=True).clip(min=EPS)
    return centered / norms


def anisotropy_score(embeddings: np.ndarray) -> float:
    """
    Compute average off-diagonal raw cosine similarity (Ethayarajh 2019).
    """
    norms = np.linalg.norm(embeddings, axis=1, keepdims=True).clip(min=EPS)
    unit = embeddings / norms
    sim = unit @ unit.T
    n = sim.shape[0]
    return float((sim.sum() - np.trace(sim)) / max(n * (n - 1), 1))


def effective_rank(embeddings: np.ndarray) -> float:
    """
    Compute RankMe / matrix effective rank via exponential Shannon entropy of singular values.
    """
    centered = embeddings - embeddings.mean(axis=0, keepdims=True)
    singular_values = np.linalg.svd(centered, compute_uv=False)
    probs = singular_values / max(float(singular_values.sum()), EPS)
    probs = probs[probs > EPS]
    return float(np.exp(-np.sum(probs * np.log(probs))))


def twonn_intrinsic_dimension(embeddings: np.ndarray) -> float:
    """
    Estimate intrinsic dimension via the TwoNN MLE (Facco et al. 2017; Valeriani et al. 2023).
    """
    assert embeddings.shape[0] >= 6, "need at least 6 samples for TwoNN"
    sq_norms = np.sum(embeddings ** 2, axis=1, keepdims=True)
    dists = np.sqrt(np.maximum(sq_norms + sq_norms.T - 2.0 * (embeddings @ embeddings.T), 0.0))
    np.fill_diagonal(dists, np.inf)
    nearest_two = np.partition(dists, kth=1, axis=1)[:, :2]
    r1 = np.minimum(nearest_two[:, 0], nearest_two[:, 1]).clip(min=EPS)
    r2 = np.maximum(nearest_two[:, 0], nearest_two[:, 1]).clip(min=EPS)

    # trim top 10% extreme distance ratios for numerical stability
    ratios = np.sort(r2 / r1)
    keep = max(2, int(0.9 * len(ratios)))
    log_mu = np.log(ratios[:keep]).clip(min=EPS)
    return float(keep / np.sum(log_mu))


def linear_cka(reps_a: np.ndarray, reps_b: np.ndarray) -> float:
    """
    Compute centered linear CKA between two sample-aligned representation matrices.
    """
    assert reps_a.shape[0] == reps_b.shape[0], "sample counts must match for CKA"
    a_c = reps_a - reps_a.mean(axis=0, keepdims=True)
    b_c = reps_b - reps_b.mean(axis=0, keepdims=True)
    cross_norm = np.linalg.norm(a_c.T @ b_c, ord="fro") ** 2
    denom = np.linalg.norm(a_c.T @ a_c, ord="fro") * np.linalg.norm(b_c.T @ b_c, ord="fro")
    return float(cross_norm / max(denom, EPS))


def orthogonal_procrustes_similarity(reps_a: np.ndarray, reps_b: np.ndarray) -> float:
    """
    Compute normalized orthogonal Procrustes alignment in [0, 1] (Ding 2021; Williams 2021).
    """
    assert reps_a.shape[0] == reps_b.shape[0], "sample counts must match for Procrustes"
    a_c = reps_a - reps_a.mean(axis=0, keepdims=True)
    b_c = reps_b - reps_b.mean(axis=0, keepdims=True)
    a_norm = a_c / max(float(np.linalg.norm(a_c, ord="fro")), EPS)
    b_norm = b_c / max(float(np.linalg.norm(b_c, ord="fro")), EPS)
    singular_values = np.linalg.svd(a_norm.T @ b_norm, compute_uv=False)
    return float(np.clip(singular_values.sum(), 0.0, 1.0))


def mutual_knn_alignment(
    reps_a: np.ndarray,
    reps_b: np.ndarray,
    k: int = DEFAULT_MUTUAL_KNN_K,
) -> float:
    """
    Compute local mutual k-NN neighborhood overlap (Huh et al. 2024; Ben-Artzy & Schwartz 2026).
    """
    num_samples = reps_a.shape[0]
    assert num_samples == reps_b.shape[0], "sample counts must match for mutual k-NN"
    assert 1 <= k < num_samples, f"k={k} must be in [1, {num_samples - 1}]"

    unit_a = center_and_normalize(reps_a)
    unit_b = center_and_normalize(reps_b)
    sim_a = unit_a @ unit_a.T
    sim_b = unit_b @ unit_b.T
    np.fill_diagonal(sim_a, -np.inf)
    np.fill_diagonal(sim_b, -np.inf)

    nbrs_a = np.argpartition(-sim_a, kth=k - 1, axis=1)[:, :k]
    nbrs_b = np.argpartition(-sim_b, kth=k - 1, axis=1)[:, :k]
    return float(np.mean([len(set(nbrs_a[idx]).intersection(nbrs_b[idx])) / k for idx in range(num_samples)]))


def cross_val_logistic_metrics(
    features: np.ndarray,
    labels: np.ndarray,
    splits: list[tuple[np.ndarray, np.ndarray]],
) -> tuple[float, list[float]]:
    """
    Evaluate 5-fold L2-normalized linear probe accuracy and per-fold binary cross-entropy (bits).
    """
    unit_features = center_and_normalize(features)
    accs, ces = [], []
    for train_idx, val_idx in splits:
        clf = LogisticRegression(max_iter=200, C=1.0, solver="liblinear").fit(
            unit_features[train_idx], labels[train_idx]
        )
        probs = clf.predict_proba(unit_features[val_idx])
        accs.append(float(accuracy_score(labels[val_idx], probs.argmax(axis=1))))
        ces.append(float(log_loss(labels[val_idx], probs) / np.log(2.0)))
    return float(np.mean(accs)), ces


def linear_probe_with_baseline_gain(
    layer_features: np.ndarray,
    baseline_features: np.ndarray,
    labels: np.ndarray,
    num_folds: int = 5,
    seed: int = 42,
    baseline_cache: tuple[float, list[float]] | None = None,
) -> dict[str, float]:
    """
    Evaluate linear probe accuracy and conditional V-info gain (bits) strictly over Layer 0.
    """
    splitter = StratifiedKFold(n_splits=num_folds, shuffle=True, random_state=seed)
    splits = list(splitter.split(layer_features, labels))
    base_acc, base_ces = (
        baseline_cache if baseline_cache is not None else cross_val_logistic_metrics(baseline_features, labels, splits)
    )
    layer_acc, layer_ces = cross_val_logistic_metrics(layer_features, labels, splits)
    v_gains = [b - l for b, l in zip(base_ces, layer_ces)]

    return {
        "layer_acc": layer_acc,
        "baseline_acc": base_acc,
        "acc_gain": float(layer_acc - base_acc),
        "v_info_gain_bits": float(np.mean(v_gains)),
    }


def read_jsonl(path: Path, max_rows: int) -> list[dict]:
    """
    Read up to max_rows JSONL records from path (`<= 0` reads the entire file).
    """
    assert path.is_file(), f"missing dataset file {path}; run bash scripts/data/prepare_streams.sh first"
    raw_lines = path.read_text(encoding="utf-8").splitlines()
    lines = raw_lines if max_rows <= 0 else raw_lines[:max_rows]
    return [json.loads(line) for line in lines]


def shuffle_words(text: str, rng: random.Random) -> str:
    """
    Shuffle whitespace-delimited words to build the Cheng et al. (ICLR 2025) unstructured control.
    """
    words = text.split()
    rng.shuffle(words)
    return " ".join(words)


class LayerwiseModelAuditor:
    """
    Extracts mean-pooled per-layer hidden states for one HuggingFace backbone and runs the
    depth-geometry, semantic-probing, and perturbation-invariance audits.
    """

    def __init__(self, model_id: str, batch_size: int = 8, max_length: int = 512) -> None:
        """
        Load tokenizer and backbone onto GPU in bfloat16 (using encoder for seq2seq byte models).
        """
        self.model_id = model_id
        self.batch_size = batch_size
        self.max_length = max_length
        self.tokenizer = AutoTokenizer.from_pretrained(model_id, trust_remote_code=True)
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
        load_dtype = torch.bfloat16 if torch.cuda.is_available() and torch.cuda.is_bf16_supported() else torch.float16
        loaded = AutoModel.from_pretrained(
            model_id,
            dtype=load_dtype,
            device_map="auto",
            trust_remote_code=True,
        )
        self.model = loaded.get_encoder() if getattr(loaded.config, "is_encoder_decoder", False) else loaded
        self.model.eval()

    def encode_layers(self, texts: list[str]) -> list[np.ndarray]:
        """
        Return mean-pooled float32 representations for every layer (0..L) across texts.
        """
        per_layer_chunks: list[list[np.ndarray]] = []
        for start in range(0, len(texts), self.batch_size):
            batch = self.tokenizer(
                texts[start : start + self.batch_size],
                return_tensors="pt",
                padding=True,
                truncation=True,
                max_length=self.max_length,
            ).to(self.model.device)
            with torch.no_grad():
                outputs = self.model(**batch, output_hidden_states=True)
            mask = batch["attention_mask"].unsqueeze(-1).to(torch.float32)
            denom = mask.sum(dim=1).clamp(min=1.0)
            if not per_layer_chunks:
                per_layer_chunks = [[] for _ in outputs.hidden_states]
            for layer_idx, hidden in enumerate(outputs.hidden_states):
                pooled = ((hidden.to(torch.float32) * mask).sum(dim=1) / denom).cpu().numpy()
                per_layer_chunks[layer_idx].append(pooled)
        return [np.concatenate(chunks, axis=0) for chunks in per_layer_chunks]

    def audit_depth_geometry(self, texts: list[str], seed: int = 42) -> tuple[list[dict], list[np.ndarray]]:
        """
        Measure TwoNN ID (real vs shuffled), effective rank, and anisotropy across depth l/L.
        """
        rng = random.Random(seed)
        shuffled_texts = [shuffle_words(text, rng) for text in texts]
        real_layers = self.encode_layers(texts)
        shuf_layers = self.encode_layers(shuffled_texts)
        num_layers = len(real_layers) - 1

        records = []
        for idx, (real_mat, shuf_mat) in enumerate(zip(real_layers, shuf_layers)):
            records.append({
                "layer": idx,
                "norm_depth": idx / max(num_layers, 1),
                "twonn_id_real": twonn_intrinsic_dimension(real_mat),
                "twonn_id_shuffled": twonn_intrinsic_dimension(shuf_mat),
                "effective_rank": effective_rank(real_mat),
                "anisotropy": anisotropy_score(real_mat),
            })
        return records, real_layers

    def audit_pair_probe(self, rows: list[dict]) -> list[dict]:
        """
        Compute layer-by-layer linear probe accuracy and V-info gain over Layer 0 on PAWS/WiC.
        """
        s1_layers = self.encode_layers([row["sentence1"] for row in rows])
        s2_layers = self.encode_layers([row["sentence2"] for row in rows])
        labels = np.array([int(row["label"]) for row in rows], dtype=np.int64)
        pair_mats = [np.concatenate([np.abs(u - v), u * v], axis=1) for u, v in zip(s1_layers, s2_layers)]

        baseline = pair_mats[0]
        splits = list(StratifiedKFold(n_splits=5, shuffle=True, random_state=42).split(baseline, labels))
        baseline_cache = cross_val_logistic_metrics(baseline, labels, splits)
        num_layers = len(pair_mats) - 1
        records = []
        for idx, mat in enumerate(pair_mats):
            scores = linear_probe_with_baseline_gain(mat, baseline, labels, baseline_cache=baseline_cache)
            scores["layer"] = idx
            scores["norm_depth"] = idx / max(num_layers, 1)
            records.append(scores)
        return records

    def audit_perturbation_invariance(self, noisy_rows: list[dict]) -> list[dict]:
        """
        Compute layer-by-layer mean-centered cosine similarity between clean and perturbed texts.
        """
        clean_layers = self.encode_layers([row["ctx_clean"] for row in noisy_rows])
        pert_layers = {
            mode: self.encode_layers([row["perturbations"][mode] for row in noisy_rows])
            for mode in PERTURBATION_MODES
        }
        num_layers = len(clean_layers) - 1

        records = []
        for idx, clean_mat in enumerate(clean_layers):
            clean_unit = center_and_normalize(clean_mat)
            row_rec: dict[str, float | int] = {
                "layer": idx,
                "norm_depth": idx / max(num_layers, 1),
            }
            mode_scores = []
            for mode in PERTURBATION_MODES:
                pert_unit = center_and_normalize(pert_layers[mode][idx])
                sim = float(np.mean(np.sum(clean_unit * pert_unit, axis=1)))
                row_rec[f"cos_{mode}"] = sim
                mode_scores.append(sim)
            row_rec["cos_mean"] = float(np.mean(mode_scores))
            records.append(row_rec)
        return records

    def unload(self) -> None:
        """
        Release GPU memory before loading the next model on a single A100.
        """
        del self.model
        torch.cuda.empty_cache()


def compute_cross_model_heatmaps(
    layers_a: list[np.ndarray],
    layers_b: list[np.ndarray],
) -> dict[str, list[list[float]]]:
    """
    Compute CKA, Orthogonal Procrustes, and local mutual-kNN layer-by-layer matrices.
    """
    cka_mat = [[linear_cka(a, b) for b in layers_b] for a in layers_a]
    proc_mat = [[orthogonal_procrustes_similarity(a, b) for b in layers_b] for a in layers_a]
    mknn_mat = [[mutual_knn_alignment(a, b) for b in layers_b] for a in layers_a]
    return {
        "cka": cka_mat,
        "procrustes": proc_mat,
        "mutual_knn": mknn_mat,
    }


def main() -> None:
    """
    Run layer-wise representation audits across one or more models and save JSON metrics.
    """
    parser = argparse.ArgumentParser(description="Run established layer-wise representation diagnostics.")
    parser.add_argument("--models", nargs="+", required=True)
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--max-rows", type=int, default=200)
    parser.add_argument("--batch-size", type=int, default=8)
    args = parser.parse_args()

    # load standardized off-the-shelf diagnostic splits
    paws_rows = read_jsonl(args.data_dir / "paws_val.jsonl", args.max_rows)
    wic_rows = read_jsonl(args.data_dir / "wic_val.jsonl", args.max_rows)
    noisy_rows = read_jsonl(args.data_dir / "noisy_hellaswag_val.jsonl", min(args.max_rows, 150))
    geom_texts = [row["ctx_clean"] for row in noisy_rows]

    all_reports: dict[str, dict] = {}
    saved_geom_layers: dict[str, list[np.ndarray]] = {}

    for model_id in args.models:
        print(f"[audit] Loading {model_id}...", flush=True)
        auditor = LayerwiseModelAuditor(model_id, batch_size=args.batch_size)
        depth_geom, real_layers = auditor.audit_depth_geometry(geom_texts)
        print(f"[audit] {model_id}: depth_geometry done ({len(depth_geom)} layers)", flush=True)
        paws_probe = auditor.audit_pair_probe(paws_rows)
        wic_probe = auditor.audit_pair_probe(wic_rows)
        print(f"[audit] {model_id}: PAWS + WiC probes done", flush=True)
        pert_inv = auditor.audit_perturbation_invariance(noisy_rows)
        print(f"[audit] {model_id}: perturbation invariance done", flush=True)
        auditor.unload()

        saved_geom_layers[model_id] = real_layers
        all_reports[model_id] = {
            "depth_geometry": depth_geom,
            "paws_probe": paws_probe,
            "wic_probe": wic_probe,
            "perturbation_invariance": pert_inv,
        }

    # compute global-vs-local alignment heatmaps for the first pair of compared models
    cross_alignment = {}
    if len(args.models) >= 2:
        m_a, m_b = args.models[0], args.models[1]
        cross_alignment = {
            "model_a": m_a,
            "model_b": m_b,
            **compute_cross_model_heatmaps(saved_geom_layers[m_a], saved_geom_layers[m_b]),
        }

    args.out_dir.mkdir(parents=True, exist_ok=True)
    payload = {
        "models": args.models,
        "max_rows": args.max_rows,
        "per_model": all_reports,
        "cross_alignment": cross_alignment,
    }
    out_json = args.out_dir / "representation_audit.json"
    out_json.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"Wrote representation audit metrics to {out_json}")


if __name__ == "__main__":
    main()
