"""Measure how motif-vector metrics scale with the number of samples.

For each of the 149 datapoint-supported motifs we draw k positives and k
negatives from the training split (balanced sample budget, capped at the
available class size), build mean-difference, whitened-difference and logistic
directions, and evaluate on the held-out validation split:

* classification AUROC / AP (all 149 motifs and the subset with >= k per class)
* top-20 search steering (+1.0 on the unit sphere)
* decoder steering target-rate delta on selected motifs (+1.0, fixed base norm)

Multiple seeds are averaged. Example:

    PYTHONPATH=.:scripts/analysis uv run python \
        scripts/analysis/motif_vector_sample_scaling.py \
        --output-dir data/eval/motif_vectors
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score

from motif_vectors import (
    board_motif_presence,
    build_motif_targets,
    motif_channels,
    normalize_rows,
    normalize_vector,
)
from src.app.embedding_interpolation.backend import CheckpointInterpolationBackend
from src.dataset.motifs import MotifSchema

DEFAULT_CACHE = Path("data/eval/concept_vectors/cache.npz")
DEFAULT_FEATURES = Path("data/eval/concept_vectors/motif_features_f32.npy")
DEFAULT_OUTPUT_DIR = Path("data/eval/motif_vectors")
DEFAULT_CHECKPOINT = Path("data/models/foundation_64d_allmotifs/best_step16000.pt")

METHODS = ("mean_difference", "whitened_difference", "logistic")
KS = (5, 10, 20, 50, 100, 250, 500, 1000, 2000)
DECODE_MOTIFS = (
    "TAC-14",
    "ACT-14",
    "LIN-18",
    "MAT-06",
    "PAW-02",
    "KIN-15",
    "ACT-09",
    "END-05",
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", default=str(DEFAULT_CACHE))
    parser.add_argument("--features", default=str(DEFAULT_FEATURES))
    parser.add_argument("--output-dir", default=str(DEFAULT_OUTPUT_DIR))
    parser.add_argument("--checkpoint", default=str(DEFAULT_CHECKPOINT))
    parser.add_argument("--device", default=None)
    parser.add_argument("--seeds", type=int, default=3)
    parser.add_argument("--search-bases", type=int, default=8)
    parser.add_argument("--search-pool", type=int, default=1500)
    parser.add_argument("--decode-bases", type=int, default=12)
    parser.add_argument("--seed", type=int, default=17)
    return parser.parse_args()


def build_direction(
    method: str,
    pos: np.ndarray,
    neg: np.ndarray,
    *,
    alpha_cov: float = 1e-2,
) -> np.ndarray:
    pos_mean = pos.mean(axis=0)
    neg_mean = neg.mean(axis=0)
    mean_diff = pos_mean - neg_mean
    if method == "mean_difference":
        return normalize_vector(mean_diff)
    if method == "whitened_difference":
        combined = np.vstack([pos, neg])
        centered = combined - combined.mean(axis=0)
        covariance = centered.T @ centered / max(1, combined.shape[0] - 1)
        alpha = alpha_cov * float(np.trace(covariance)) / covariance.shape[0]
        whitened = np.linalg.solve(
            covariance + alpha * np.eye(covariance.shape[0]), mean_diff
        )
        return normalize_vector(whitened)
    if method == "logistic":
        labels = np.concatenate(
            [
                np.ones(pos.shape[0], dtype=np.int8),
                np.zeros(neg.shape[0], dtype=np.int8),
            ]
        )
        samples = np.vstack([pos, neg])
        model = LogisticRegression(C=1.0, max_iter=1000)
        model.fit(samples, labels)
        direction = normalize_vector(model.coef_[0])
        if float(np.dot(direction, model.coef_[0])) < 0:
            direction = -direction
        return direction
    raise ValueError(f"unknown method {method!r}")


def sample_balanced(
    pos_indices: np.ndarray,
    neg_indices: np.ndarray,
    k: int,
    rng: np.random.Generator,
) -> tuple[np.ndarray, np.ndarray]:
    pos_k = min(k, pos_indices.size)
    neg_k = min(k, neg_indices.size)
    pos = rng.choice(pos_indices, size=pos_k, replace=False)
    neg = rng.choice(neg_indices, size=neg_k, replace=False)
    return pos, neg


def main() -> int:
    args = parse_args()
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    cache = np.load(args.cache, allow_pickle=True)
    raw = np.asarray(cache["raw_embeddings"], dtype=np.float32)
    splits = np.asarray(cache["split"], dtype=np.int8)
    features = np.load(args.features).astype(np.float32)
    schema = MotifSchema.default()
    mapping = motif_channels(schema)
    motif_ids, _, labels, _ = build_motif_targets(features, schema, splits, 100)
    presence_channels = [mapping[motif_id] for motif_id in motif_ids]
    units = normalize_rows(raw)
    train_indices = np.flatnonzero(splits == 0)
    val_indices = np.flatnonzero(splits == 1)
    unit_val = units[val_indices]
    labels_train = labels[train_indices]
    labels_val = labels[val_indices]
    n_motifs = len(motif_ids)

    pos_indices = [
        train_indices[np.flatnonzero(labels_train[:, index] == 1)]
        for index in range(n_motifs)
    ]
    neg_indices = [
        train_indices[np.flatnonzero(labels_train[:, index] == 0)]
        for index in range(n_motifs)
    ]
    fixed_mask = np.asarray(
        [
            pos_indices[index].size >= max(KS) and neg_indices[index].size >= max(KS)
            for index in range(n_motifs)
        ],
        dtype=bool,
    )

    rng_fixed = np.random.default_rng(args.seed)
    pool_size = min(args.search_pool, train_indices.size)
    pool_indices = rng_fixed.choice(train_indices, size=pool_size, replace=False)
    pool_units = units[pool_indices]
    pool_labels = labels[pool_indices]
    search_base_indices: list[np.ndarray] = []
    for motif_index in range(n_motifs):
        negative = np.flatnonzero(labels_val[:, motif_index] == 0)
        search_base_indices.append(
            rng_fixed.choice(
                negative,
                size=min(args.search_bases, negative.size),
                replace=False,
            )
        )
    baseline_search = np.zeros(n_motifs, dtype=np.float64)
    for motif_index in range(n_motifs):
        bases = unit_val[search_base_indices[motif_index]]
        similarities = bases @ pool_units.T
        top = np.argpartition(-similarities, 20, axis=1)[:, :20]
        baseline_search[motif_index] = float(pool_labels[top, motif_index].mean())

    id_to_index = {motif_id: index for index, motif_id in enumerate(motif_ids)}
    decode_ids = [mid for mid in DECODE_MOTIFS if mid in id_to_index]
    decode_indices = [id_to_index[mid] for mid in decode_ids]
    backend = CheckpointInterpolationBackend(args.checkpoint, device=args.device)
    decode_base_indices: dict[int, np.ndarray] = {}
    decode_base_units: dict[int, np.ndarray] = {}
    decode_base_raw: dict[int, np.ndarray] = {}
    decode_baseline_presence: dict[int, np.ndarray] = {}
    decode_baseline_valid: dict[int, float] = {}
    for motif_index in decode_indices:
        negative = np.flatnonzero(labels_val[:, motif_index] == 0)
        selected = rng_fixed.choice(
            negative,
            size=min(args.decode_bases, negative.size),
            replace=False,
        )
        decode_base_indices[motif_index] = selected
        decode_base_units[motif_index] = unit_val[selected]
        decode_base_raw[motif_index] = raw[val_indices[selected]]
        boards = backend.decode_latents(decode_base_raw[motif_index])
        presence, valid = board_motif_presence(boards, schema, presence_channels)
        decode_baseline_presence[motif_index] = presence
        decode_baseline_valid[motif_index] = valid
    print("prepared fixed search/decode bases", flush=True)

    report: dict[str, object] = {
        "config": {
            "ks": list(KS),
            "methods": list(METHODS),
            "seeds": args.seeds,
            "n_motifs": n_motifs,
            "search_pool": int(pool_size),
            "search_bases": args.search_bases,
            "decode_motifs": decode_ids,
            "decode_bases": args.decode_bases,
        },
        "curves": {},
    }
    curves: dict[str, dict[str, dict[str, list[float]]]] = {}
    started = time.perf_counter()
    for k_index, k in enumerate(KS):
        # Eligible motifs have at least k positives and k negatives in train.
        eligible = np.asarray(
            [
                pos_indices[index].size >= k and neg_indices[index].size >= k
                for index in range(n_motifs)
            ],
            dtype=bool,
        )
        per_seed: dict[str, list[dict[str, object]]] = {
            method: [] for method in METHODS
        }
        for seed_offset in range(args.seeds):
            seed_rng = np.random.default_rng(args.seed + 1000 * k_index + seed_offset)
            # Sample once per motif and reuse across methods.
            sampled: list[tuple[np.ndarray, np.ndarray]] = []
            for motif_index in range(n_motifs):
                pos, neg = sample_balanced(
                    pos_indices[motif_index],
                    neg_indices[motif_index],
                    k,
                    seed_rng,
                )
                sampled.append((pos, neg))

            for method in METHODS:
                auroc_all = np.zeros(n_motifs, dtype=np.float64)
                ap_all = np.zeros(n_motifs, dtype=np.float64)
                search_delta_all = np.zeros(n_motifs, dtype=np.float64)
                decode_target_delta: dict[int, list[float]] = {
                    motif_index: [] for motif_index in decode_indices
                }
                decode_valid: dict[int, list[float]] = {
                    motif_index: [] for motif_index in decode_indices
                }
                for motif_index in range(n_motifs):
                    pos_idx, neg_idx = sampled[motif_index]
                    pos = units[pos_idx]
                    neg = units[neg_idx]
                    direction = build_direction(method, pos, neg)
                    target = labels_val[:, motif_index].astype(np.int8)
                    scores = unit_val @ direction
                    auroc_all[motif_index] = roc_auc_score(target, scores)
                    ap_all[motif_index] = average_precision_score(target, scores)
                    bases = unit_val[search_base_indices[motif_index]]
                    steered = normalize_rows(bases + direction[None, :])
                    similarities = steered @ pool_units.T
                    top = np.argpartition(-similarities, 20, axis=1)[:, :20]
                    search_delta_all[motif_index] = float(
                        pool_labels[top, motif_index].mean()
                        - baseline_search[motif_index]
                    )
                    if motif_index in decode_target_delta:
                        raw_base = decode_base_raw[motif_index]
                        norms = np.linalg.norm(raw_base, axis=1, keepdims=True)
                        steered_unit = normalize_rows(
                            decode_base_units[motif_index] + direction[None, :]
                        )
                        steered_raw = (steered_unit * norms).astype(np.float32)
                        boards = backend.decode_latents(steered_raw)
                        presence, valid = board_motif_presence(
                            boards, schema, presence_channels
                        )
                        decode_target_delta[motif_index].append(
                            float(
                                presence[motif_index]
                                - decode_baseline_presence[motif_index][motif_index]
                            )
                        )
                        decode_valid[motif_index].append(float(valid))
                decode_delta = float(
                    np.mean(
                        [np.mean(values) for values in decode_target_delta.values()]
                    )
                )
                decode_valid_mean = float(
                    np.mean([np.mean(values) for values in decode_valid.values()])
                )
                per_seed[method].append(
                    {
                        "auroc_all": float(auroc_all.mean()),
                        "ap_all": float(ap_all.mean()),
                        "auroc_eligible": float(auroc_all[eligible].mean())
                        if eligible.any()
                        else float("nan"),
                        "ap_eligible": float(ap_all[eligible].mean())
                        if eligible.any()
                        else float("nan"),
                        "auroc_fixed": float(auroc_all[fixed_mask].mean()),
                        "ap_fixed": float(ap_all[fixed_mask].mean()),
                        "search_delta_all": float(search_delta_all.mean()),
                        "search_delta_eligible": float(
                            search_delta_all[eligible].mean()
                        )
                        if eligible.any()
                        else float("nan"),
                        "search_delta_fixed": float(
                            search_delta_all[fixed_mask].mean()
                        ),
                        "decode_delta": decode_delta,
                        "decode_valid": decode_valid_mean,
                    }
                )
        print(
            f"k={k}: {args.seeds} seeds done ({time.perf_counter() - started:.1f}s)",
            flush=True,
        )
        curve_k: dict[str, dict[str, list[float]]] = {}
        for method in METHODS:
            keys = per_seed[method][0].keys()
            curve_k[method] = {
                key: [
                    float(np.nanmean([run[key] for run in per_seed[method]])),
                    float(np.nanstd([run[key] for run in per_seed[method]])),
                ]
                for key in keys
            }
        curve_k["eligible_motifs"] = [int(eligible.sum())]  # type: ignore[assignment]
        curve_k["fixed_motifs"] = [int(fixed_mask.sum())]  # type: ignore[assignment]
        curves[str(k)] = curve_k
    report["curves"] = curves
    report["elapsed_seconds"] = round(time.perf_counter() - started, 1)
    path = output_dir / "sample_scaling_report.json"
    path.write_text(json.dumps(report, indent=2) + "\n")
    print(f"wrote {path}")

    for metric in (
        "auroc_all",
        "ap_all",
        "auroc_fixed",
        "ap_fixed",
        "search_delta_all",
        "search_delta_fixed",
        "decode_delta",
    ):
        print(f"\n=== {metric} (mean across seeds) ===")
        header = "k      eligible/fixed  " + "  ".join(
            f"{method[:10]:>10s}" for method in METHODS
        )
        print(header)
        for k in KS:
            row = curves[str(k)]
            eligible_count = row["eligible_motifs"][0]
            fixed_count = row["fixed_motifs"][0]
            values = "  ".join(f"{row[method][metric][0]:10.4f}" for method in METHODS)
            print(f"{k:<6d} {eligible_count:>4d}/{fixed_count:<7d} {values}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
