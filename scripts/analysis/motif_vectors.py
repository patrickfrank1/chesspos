"""Extract and compare motif concept vectors across the motif catalogue.

Uses the cached 15k critical-position embeddings plus the reference motif
feature matrix. For every motif with enough active/inactive boards, builds a
vector with several methods:

* positive_mean: normalized mean of positive embeddings
* mean_difference: mean(pos) - mean(neg)
* global_difference: mean(pos) - mean(all)
* paired_nearest_negative: mean of pos - nearest opposite-label board
* cross_motif_difference: positive centroid minus its nearest other-motif
  centroid
* whitened_difference: covariance-whitened mean difference (LDA-style)
* logistic: logistic-regression direction

It evaluates held-out classification (AUROC/AP), top-20 search steering
(diagonal vs off-diagonal motif enrichment) and decoder steering on a
representative set of tactical/strategic motifs.

Example:

    PYTHONPATH=. uv run python scripts/analysis/motif_vectors.py \
        --output-dir data/eval/motif_vectors
"""

from __future__ import annotations

import argparse
import json
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score

from src.app.embedding_interpolation.backend import CheckpointInterpolationBackend
from src.dataset.motifs import (
    MotifKind,
    MotifSchema,
    extract_features,
)

DEFAULT_CACHE = Path("data/eval/concept_vectors/cache.npz")
DEFAULT_FEATURES = Path("data/eval/concept_vectors/motif_features_f32.npy")
DEFAULT_OUTPUT_DIR = Path("data/eval/motif_vectors")
DEFAULT_CHECKPOINT = Path("data/models/foundation_64d_allmotifs/best_step16000.pt")

METHODS = (
    "positive_mean",
    "mean_difference",
    "global_difference",
    "paired_nearest_negative",
    "cross_motif_difference",
    "whitened_difference",
    "logistic",
)

SELECTED_DECODE_MOTIFS = (
    "TAC-14",  # forks
    "ACT-14",  # knight_fork
    "LIN-18",  # pins
    "KIN-01",  # king_attacked
    "LIN-24",  # discovered_check_potential
    "MAT-06",  # bishop_pair
    "PAW-02",  # has_isolated_pawn
    "KIN-15",  # king_castled
    "ACT-09",  # knight_outpost
    "END-05",  # rook_endgame
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", default=str(DEFAULT_CACHE))
    parser.add_argument("--features", default=str(DEFAULT_FEATURES))
    parser.add_argument("--output-dir", default=str(DEFAULT_OUTPUT_DIR))
    parser.add_argument("--checkpoint", default=str(DEFAULT_CHECKPOINT))
    parser.add_argument("--device", default=None)
    parser.add_argument("--min-class", type=int, default=100)
    parser.add_argument("--paired-positives", type=int, default=256)
    parser.add_argument("--paired-negatives", type=int, default=2048)
    parser.add_argument("--search-pool", type=int, default=2500)
    parser.add_argument("--search-bases", type=int, default=12)
    parser.add_argument("--search-k", type=int, default=20)
    parser.add_argument("--decode-bases", type=int, default=12)
    parser.add_argument("--seed", type=int, default=17)
    return parser.parse_args()


def normalize_rows(vectors: np.ndarray) -> np.ndarray:
    values = np.asarray(vectors, dtype=np.float64)
    norms = np.linalg.norm(values, axis=-1, keepdims=True)
    return values / np.clip(norms, 1e-12, None)


def normalize_vector(vector: np.ndarray) -> np.ndarray:
    value = np.asarray(vector, dtype=np.float64)
    norm = float(np.linalg.norm(value))
    if norm <= 1e-12:
        raise ValueError("cannot normalize a zero vector")
    return value / norm


def motif_channels(schema: MotifSchema) -> dict[str, list[int]]:
    mapping: dict[str, list[int]] = defaultdict(list)
    for index, channel in enumerate(schema.channels):
        mapping[channel.motif_id].append(index)
    return dict(mapping)


def build_motif_targets(
    features: np.ndarray,
    schema: MotifSchema,
    splits: np.ndarray,
    min_class: int,
) -> tuple[list[str], list[str], np.ndarray, list[dict[str, Any]]]:
    mapping = motif_channels(schema)
    train = splits == 0
    motif_ids: list[str] = []
    motif_names: list[str] = []
    labels_rows: list[np.ndarray] = []
    descriptions: list[dict[str, Any]] = []
    for motif in schema.motifs:
        if motif.kind not in (
            MotifKind.BINARY,
            MotifKind.COUNT,
            MotifKind.ORDINAL,
        ):
            continue
        indices = mapping[motif.id]
        values = features[:, indices]
        active = (values.sum(axis=1) > 0).astype(np.int8)
        positives = int(active[train].sum())
        negatives = int(train.sum() - positives)
        if positives < min_class or negatives < min_class:
            continue
        motif_ids.append(motif.id)
        motif_names.append(f"{motif.id}:{motif.name}:{motif.kind.value}")
        labels_rows.append(active)
        descriptions.append(
            {
                "id": motif.id,
                "name": motif.name,
                "kind": motif.kind.value,
                "tier": motif.tier,
                "prevalence": float(active.mean()),
            }
        )
    labels = np.stack(labels_rows, axis=1)
    return motif_ids, motif_names, labels, descriptions


def build_vectors(
    train_units: np.ndarray,
    train_labels: np.ndarray,
    train_indices: np.ndarray,
    rng: np.random.Generator,
    *,
    paired_positives: int,
    paired_negatives: int,
) -> tuple[np.ndarray, np.ndarray]:
    n_motifs = train_labels.shape[1]
    n_methods = len(METHODS)
    vectors = np.zeros((n_motifs, n_methods, train_units.shape[1]), dtype=np.float64)
    intercepts = np.zeros((n_motifs, n_methods), dtype=np.float64)
    global_mean = train_units[train_indices].mean(axis=0)
    centered = train_units[train_indices] - global_mean
    covariance = centered.T @ centered / max(1, len(train_indices) - 1)
    alpha = 1e-2 * float(np.trace(covariance)) / covariance.shape[0]
    whitening = np.linalg.inv(covariance + alpha * np.eye(covariance.shape[0]))

    centroids = np.zeros((n_motifs, train_units.shape[1]), dtype=np.float64)
    pos_means = np.zeros_like(centroids)
    neg_means = np.zeros_like(centroids)
    for motif_index in range(n_motifs):
        mask = train_labels[:, motif_index] == 1
        pos = train_units[train_indices[mask]]
        neg = train_units[train_indices[~mask]]
        pos_means[motif_index] = pos.mean(axis=0)
        neg_means[motif_index] = neg.mean(axis=0)
        centroids[motif_index] = normalize_vector(pos_means[motif_index])
    centroid_cosines = centroids @ centroids.T
    np.fill_diagonal(centroid_cosines, -np.inf)

    for motif_index in range(n_motifs):
        mask = train_labels[:, motif_index] == 1
        pos = train_units[train_indices[mask]]
        neg = train_units[train_indices[~mask]]
        pos_mean = pos_means[motif_index]
        neg_mean = neg_means[motif_index]

        positive_mean = normalize_vector(pos_mean)
        mean_difference = normalize_vector(pos_mean - neg_mean)
        global_difference = normalize_vector(pos_mean - global_mean)
        cross_candidate = None
        for other in np.argsort(-centroid_cosines[motif_index]):
            if int(other) == motif_index:
                continue
            difference = centroids[motif_index] - centroids[int(other)]
            if float(np.linalg.norm(difference)) > 1e-9:
                cross_candidate = difference
                break
        cross_motif = normalize_vector(
            cross_candidate if cross_candidate is not None else pos_mean - neg_mean
        )
        whitened = normalize_vector(whitening @ (pos_mean - neg_mean))

        # Paired nearest-negative: deterministic subsample when large.
        pos_count = pos.shape[0]
        neg_count = neg.shape[0]
        if pos_count > paired_positives:
            pos_idx = rng.choice(pos_count, size=paired_positives, replace=False)
            pos_sample = pos[pos_idx]
        else:
            pos_sample = pos
        if neg_count > paired_negatives:
            neg_idx = rng.choice(neg_count, size=paired_negatives, replace=False)
            neg_sample = neg[neg_idx]
        else:
            neg_sample = neg
        diffs = []
        for start in range(0, pos_sample.shape[0], 128):
            block = pos_sample[start : start + 128]
            similarities = block @ neg_sample.T
            nearest = neg_sample[np.argmax(similarities, axis=1)]
            diffs.append(block - nearest)
        paired = normalize_vector(np.concatenate(diffs, axis=0).mean(axis=0))

        model = LogisticRegression(C=1.0, max_iter=1000)
        model.fit(train_units[train_indices], train_labels[:, motif_index])
        logistic = normalize_vector(model.coef_[0])
        intercept = -float(model.intercept_[0])
        if float(np.dot(logistic, model.coef_[0])) < 0:
            logistic = -logistic
            intercept = -intercept

        vectors[motif_index, :] = np.stack(
            [
                positive_mean,
                mean_difference,
                global_difference,
                paired,
                cross_motif,
                whitened,
                logistic,
            ]
        )
        intercepts[motif_index, 0] = 0.0
        intercepts[motif_index, 1] = 0.0
        intercepts[motif_index, 2] = 0.0
        intercepts[motif_index, 3] = 0.0
        intercepts[motif_index, 4] = 0.0
        intercepts[motif_index, 5] = 0.0
        intercepts[motif_index, 6] = intercept
    return vectors, intercepts


def classification_report(
    units_val: np.ndarray,
    labels_val: np.ndarray,
    vectors: np.ndarray,
    intercepts: np.ndarray,
) -> tuple[dict[str, Any], list[list[float]], list[list[float]]]:
    n_motifs, n_methods, _ = vectors.shape
    auroc = np.zeros((n_motifs, n_methods), dtype=np.float64)
    ap = np.zeros((n_motifs, n_methods), dtype=np.float64)
    for motif_index in range(n_motifs):
        target = labels_val[:, motif_index].astype(np.int8)
        for method_index in range(n_methods):
            scores = units_val @ vectors[motif_index, method_index]
            scores = scores + intercepts[motif_index, method_index]
            auroc[motif_index, method_index] = roc_auc_score(target, scores)
            ap[motif_index, method_index] = average_precision_score(target, scores)
    summary = {}
    for method_index, method in enumerate(METHODS):
        summary[method] = {
            "auroc_mean": float(auroc[:, method_index].mean()),
            "auroc_median": float(np.median(auroc[:, method_index])),
            "ap_mean": float(ap[:, method_index].mean()),
            "ap_median": float(np.median(ap[:, method_index])),
            "n_auroc_gt_0_8": int((auroc[:, method_index] > 0.8).sum()),
            "n_auroc_gt_0_9": int((auroc[:, method_index] > 0.9).sum()),
        }
    return summary, auroc.tolist(), ap.tolist()


def search_steering(
    pool_units: np.ndarray,
    pool_labels: np.ndarray,
    val_units: np.ndarray,
    val_labels: np.ndarray,
    vectors: np.ndarray,
    rng: np.random.Generator,
    *,
    n_bases: int,
    k: int,
    magnitudes: tuple[float, ...] = (-1.0, 0.0, 1.0),
) -> tuple[np.ndarray, np.ndarray]:
    n_motifs = vectors.shape[0]
    n_methods = vectors.shape[1]
    n_mags = len(magnitudes)
    enrichment = np.zeros((n_motifs, n_methods, n_mags, n_motifs), dtype=np.float32)
    base_indices_by_motif: list[np.ndarray] = []
    for motif_index in range(n_motifs):
        negative = np.flatnonzero(val_labels[:, motif_index] == 0)
        size = min(n_bases, negative.size)
        base_indices_by_motif.append(rng.choice(negative, size=size, replace=False))
    for motif_index in range(n_motifs):
        bases = val_units[base_indices_by_motif[motif_index]]
        for method_index in range(n_methods):
            direction = vectors[motif_index, method_index]
            for mag_index, magnitude in enumerate(magnitudes):
                steered = normalize_rows(bases + magnitude * direction[None, :])
                similarities = steered @ pool_units.T
                top = np.argpartition(-similarities, k, axis=1)[:, :k]
                presence = pool_labels[top].mean(axis=(0, 1))
                enrichment[motif_index, method_index, mag_index] = presence
        if (motif_index + 1) % 25 == 0:
            print(f"search steering {motif_index + 1}/{n_motifs}", flush=True)
    return enrichment, np.stack(base_indices_by_motif)


def decode_steering(
    backend: CheckpointInterpolationBackend,
    schema: MotifSchema,
    presence_channels: list[list[int]],
    raw_val: np.ndarray,
    val_units: np.ndarray,
    val_labels: np.ndarray,
    vectors: np.ndarray,
    motif_indices: list[int],
    rng: np.random.Generator,
    *,
    n_bases: int,
    magnitudes: tuple[float, ...] = (-1.0, -0.5, 0.5, 1.0),
) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    label_matrix_all = val_labels
    n_selected = len(motif_indices)
    n_motifs = vectors.shape[0]
    n_methods = vectors.shape[1]
    n_mags = len(magnitudes)
    enrichment = np.zeros((n_selected, n_methods, n_mags, n_motifs), dtype=np.float32)
    validity = np.zeros((n_selected, n_methods, n_mags), dtype=np.float32)
    baseline_presence = np.zeros((n_selected, n_motifs), dtype=np.float32)
    baseline_valid = np.zeros(n_selected, dtype=np.float32)
    base_indices: dict[int, np.ndarray] = {}
    for selected_index, motif_index in enumerate(motif_indices):
        negative = np.flatnonzero(label_matrix_all[:, motif_index] == 0)
        size = min(n_bases, negative.size)
        selected = rng.choice(negative, size=size, replace=False)
        base_indices[motif_index] = selected
        raw_base = raw_val[selected]
        norms = np.linalg.norm(raw_base, axis=1, keepdims=True)
        boards = backend.decode_latents(raw_base)
        presence, valid = board_motif_presence(boards, schema, presence_channels)
        baseline_presence[selected_index] = presence
        baseline_valid[selected_index] = valid
        for method_index in range(n_methods):
            direction = vectors[motif_index, method_index]
            for mag_index, magnitude in enumerate(magnitudes):
                steered_unit = normalize_rows(
                    val_units[selected] + magnitude * direction[None, :]
                )
                steered_raw = (steered_unit * norms).astype(np.float32)
                boards = backend.decode_latents(steered_raw)
                presence, valid = board_motif_presence(
                    boards, schema, presence_channels
                )
                enrichment[selected_index, method_index, mag_index] = presence
                validity[selected_index, method_index, mag_index] = valid
        print(
            f"decode steering {selected_index + 1}/{n_selected} ({motif_index})",
            flush=True,
        )
    return (
        enrichment,
        validity,
        {
            "baseline_presence": baseline_presence,
            "baseline_valid": baseline_valid,
            "base_indices": base_indices,
        },
    )


def board_motif_presence(
    boards: list,
    schema: MotifSchema,
    presence_channels: list[list[int]],
) -> tuple[np.ndarray, float]:
    n_motifs = len(presence_channels)
    presence_sum = np.zeros(n_motifs, dtype=np.float64)
    valid_count = 0
    for board in boards:
        valid_count += int(board.is_valid())
        try:
            features = extract_features(board, schema)
        except ValueError:
            continue
        for index in range(n_motifs):
            presence_sum[index] += float(features[presence_channels[index]].sum() > 0.0)
    return (presence_sum / max(1, len(boards))).astype(np.float32), float(
        valid_count / max(1, len(boards))
    )


def main() -> int:
    args = parse_args()
    rng = np.random.default_rng(args.seed)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    cache = np.load(args.cache, allow_pickle=True)
    raw = np.asarray(cache["raw_embeddings"], dtype=np.float32)
    splits = np.asarray(cache["split"], dtype=np.int8)
    features = np.load(args.features).astype(np.float32)
    schema = MotifSchema.default()
    motif_ids, motif_names, labels, descriptions = build_motif_targets(
        features, schema, splits, args.min_class
    )
    print(f"usable motifs: {len(motif_ids)}", flush=True)
    units = normalize_rows(raw)
    train_indices = np.flatnonzero(splits == 0)
    val_indices = np.flatnonzero(splits == 1)
    train_units = units
    started = time.perf_counter()
    vectors, intercepts = build_vectors(
        train_units,
        labels[train_indices],
        train_indices,
        rng,
        paired_positives=args.paired_positives,
        paired_negatives=args.paired_negatives,
    )
    print(f"built vectors in {time.perf_counter() - started:.1f}s", flush=True)
    np.savez_compressed(
        output_dir / "vectors.npz",
        vectors=vectors.astype(np.float32),
        intercepts=intercepts.astype(np.float32),
        motif_ids=np.asarray(motif_ids),
        motif_names=np.asarray(motif_names),
        methods=np.asarray(METHODS),
    )
    classification, auroc, ap = classification_report(
        units[val_indices],
        labels[val_indices],
        vectors,
        intercepts,
    )

    # Search steering on a fixed validation/training pool.
    pool_size = min(args.search_pool, train_indices.size)
    pool_indices = rng.choice(train_indices, size=pool_size, replace=False)
    pool_units = units[pool_indices]
    pool_labels = labels[pool_indices]

    started = time.perf_counter()
    search_enrichment, search_bases = search_steering(
        pool_units,
        pool_labels,
        units[val_indices],
        labels[val_indices],
        vectors,
        rng,
        n_bases=args.search_bases,
        k=args.search_k,
    )
    print(f"search steering in {time.perf_counter() - started:.1f}s", flush=True)
    np.savez_compressed(
        output_dir / "search_enrichment.npz",
        enrichment=search_enrichment,
        base_indices=search_bases,
        motif_ids=np.asarray(motif_ids),
    )
    baseline_search = search_enrichment[:, :, 1, :].mean(axis=1)
    search_summary: dict[str, Any] = {}
    for method_index, method in enumerate(METHODS):
        positive = search_enrichment[:, method_index, 2, :]
        negative = search_enrichment[:, method_index, 0, :]
        zero = search_enrichment[:, method_index, 1, :]
        diag_pos = np.diagonal(positive)
        diag_zero = np.diagonal(zero)
        diag_neg = np.diagonal(negative)
        offdiag_pos = (positive.sum(axis=1) - diag_pos) / max(1, positive.shape[1] - 1)
        offdiag_zero = (zero.sum(axis=1) - diag_zero) / max(1, zero.shape[1] - 1)
        search_summary[method] = {
            "diag_pos_mean": float(diag_pos.mean()),
            "diag_zero_mean": float(diag_zero.mean()),
            "diag_neg_mean": float(diag_neg.mean()),
            "diag_delta_pos": float((diag_pos - diag_zero).mean()),
            "diag_delta_neg": float((diag_neg - diag_zero).mean()),
            "offdiag_pos_mean": float(offdiag_pos.mean()),
            "offdiag_zero_mean": float(offdiag_zero.mean()),
            "offdiag_delta_pos": float((offdiag_pos - offdiag_zero).mean()),
            "specificity_pos_delta": float(
                ((diag_pos - diag_zero) - (offdiag_pos - offdiag_zero)).mean()
            ),
            "n_motifs_positive_diag_delta": int(((diag_pos - diag_zero) > 0).sum()),
        }

    # Decoder steering on selected representative motifs.
    id_to_index = {motif_id: index for index, motif_id in enumerate(motif_ids)}
    selected_ids = [mid for mid in SELECTED_DECODE_MOTIFS if mid in id_to_index]
    selected_indices = [id_to_index[mid] for mid in selected_ids]
    mapping = motif_channels(schema)
    presence_channels = [mapping[mid] for mid in motif_ids]
    backend = CheckpointInterpolationBackend(args.checkpoint, device=args.device)
    started = time.perf_counter()
    decode_enrichment, decode_validity, baseline = decode_steering(
        backend,
        schema,
        presence_channels,
        raw[val_indices],
        units[val_indices],
        labels[val_indices],
        vectors,
        selected_indices,
        rng,
        n_bases=args.decode_bases,
    )
    print(f"decode steering in {time.perf_counter() - started:.1f}s", flush=True)
    np.savez_compressed(
        output_dir / "decode_enrichment.npz",
        enrichment=decode_enrichment,
        validity=decode_validity,
        baseline_presence=baseline["baseline_presence"],
        baseline_valid=baseline["baseline_valid"],
        motif_ids=np.asarray([motif_ids[index] for index in selected_indices]),
        all_motif_ids=np.asarray(motif_ids),
    )
    magnitudes = (-1.0, -0.5, 0.5, 1.0)
    decode_summary: dict[str, Any] = {}
    baseline_presence = baseline["baseline_presence"]
    baseline_valid = baseline["baseline_valid"]
    for method_index, method in enumerate(METHODS):
        method_report: dict[str, Any] = {}
        for mag_index, magnitude in enumerate(magnitudes):
            presence = decode_enrichment[:, method_index, mag_index, :]
            valid = decode_validity[:, method_index, mag_index]
            diag = np.diagonal(presence[:, selected_indices])
            base_diag = np.diagonal(baseline_presence[:, selected_indices])
            offdiag = (presence[:, selected_indices].sum(axis=1) - diag) / max(
                1, len(selected_indices) - 1
            )
            base_offdiag = (
                baseline_presence[:, selected_indices].sum(axis=1) - base_diag
            ) / max(1, len(selected_indices) - 1)
            method_report[f"{magnitude:+.1f}"] = {
                "target_rate_mean": float(diag.mean()),
                "target_delta_mean": float((diag - base_diag).mean()),
                "offdiag_delta_mean": float((offdiag - base_offdiag).mean()),
                "valid_rate_mean": float(valid.mean()),
                "valid_delta_mean": float((valid - baseline_valid).mean()),
            }
        decode_summary[method] = method_report

    report = {
        "config": {
            "n_motifs": len(motif_ids),
            "n_methods": len(METHODS),
            "methods": list(METHODS),
            "search_pool": pool_size,
            "search_bases": args.search_bases,
            "search_k": args.search_k,
            "decode_motifs": selected_ids,
            "decode_bases": args.decode_bases,
            "seed": args.seed,
        },
        "motifs": descriptions,
        "classification": classification,
        "classification_by_motif": {
            "motif_ids": motif_ids,
            "auroc": auroc,
            "ap": ap,
        },
        "search_steering": {
            "summary": search_summary,
            "baseline_search_mean": float(np.mean(baseline_search)),
        },
        "decode_steering": {
            "summary": decode_summary,
            "baseline_target_rates": {
                motif_ids[index]: float(np.diagonal(baseline_presence)[i])
                for i, index in enumerate(selected_indices)
            },
            "baseline_valid_mean": float(baseline_valid.mean()),
        },
        "elapsed_seconds": round(time.perf_counter() - started, 1),
    }
    (output_dir / "report.json").write_text(json.dumps(report, indent=2) + "\n")
    print(f"wrote {output_dir / 'report.json'}", flush=True)

    print("\n=== classification summary ===")
    for method in METHODS:
        row = classification[method]
        print(
            f"{method:24s} AUROC mean={row['auroc_mean']:.3f} median={row['auroc_median']:.3f} "
            f"AP mean={row['ap_mean']:.3f} >0.8={row['n_auroc_gt_0_8']}"
        )
    print("\n=== search steering summary ===")
    for method in METHODS:
        row = search_summary[method]
        print(
            f"{method:24s} diag +1={row['diag_pos_mean']:.3f} (delta {row['diag_delta_pos']:+.3f}) "
            f"-1={row['diag_neg_mean']:.3f} offdiag delta +1={row['offdiag_delta_pos']:+.3f}"
        )
    print("\n=== decode steering summary (selected motifs) ===")
    for method in METHODS:
        row = decode_summary[method]["+1.0"]
        print(
            f"{method:24s} target delta +1={row['target_delta_mean']:+.3f} "
            f"valid={row['valid_rate_mean']:.3f} (delta {row['valid_delta_mean']:+.3f})"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
