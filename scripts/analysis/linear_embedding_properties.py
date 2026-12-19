"""Explore linear properties of the chosen 64-d position embedding.

Uses the cached concept-vector embeddings (15k critical puzzle positions) and
rebuilds the full reference motif feature matrix for those same positions. It
reports:

* global geometry (norms, anisotropy, PCA spectrum, effective rank)
* linear decodability of 426 motif features and simple board properties
  (raw latent vs L2-normalized embedding)
* dominant PCA axes and the board/motif features they correlate with
* norm correlations with board properties
* geometry of binary motif directions (shared tactical subspace)

Example:

    PYTHONPATH=. uv run python scripts/analysis/linear_embedding_properties.py \
        --shards 15 --per-shard 1000
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow.parquet as pq
from sklearn.metrics import average_precision_score, roc_auc_score

from src.dataset.motifs import MotifKind, MotifSchema, extract_features
from src.dataset.puzzle_variants import split_stream
from src.dataset.token_stream import TokenStreamEncoder, ep_token

DEFAULT_DATA_DIR = Path("data/processed/puzzles")
DEFAULT_CACHE = Path("data/eval/concept_vectors/cache.npz")
DEFAULT_OUTPUT_DIR = Path("data/eval/concept_vectors")

PIECE_VALUES = {1: 1, 2: 3, 3: 3, 4: 5, 5: 9, 6: 0}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", default=str(DEFAULT_DATA_DIR))
    parser.add_argument("--cache", default=str(DEFAULT_CACHE))
    parser.add_argument("--output-dir", default=str(DEFAULT_OUTPUT_DIR))
    parser.add_argument("--shards", type=int, default=15)
    parser.add_argument("--per-shard", type=int, default=1000)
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


def build_features(
    args: argparse.Namespace,
    schema: MotifSchema,
    expected_ids: np.ndarray,
) -> tuple[np.ndarray, dict[str, np.ndarray], np.ndarray]:
    paths = sorted(Path(args.data_dir).glob("*.parquet"))[: args.shards]
    encoder = TokenStreamEncoder()
    features_list: list[np.ndarray] = []
    piece_codes: list[np.ndarray] = []
    puzzle_ids: list[str] = []
    targets: dict[str, list[float]] = {
        "total_pieces": [],
        "white_pieces": [],
        "black_pieces": [],
        "material_balance": [],
        "white_to_move": [],
        "castling_rights_count": [],
        "in_check": [],
        "has_en_passant": [],
    }
    seen: set[bytes] = set()
    started = time.perf_counter()
    for path in paths:
        table = pq.read_table(path, columns=["puzzle_id", "packed"]).slice(
            0, args.per_shard
        )
        packed = table.column("packed")
        ids = table.column("puzzle_id").to_pylist()
        for row in range(table.num_rows):
            parts = split_stream(np.asarray(packed[row].as_py(), dtype=np.int16))
            if not parts:
                continue
            segment = parts[0]
            key = segment.tobytes()
            if key in seen:
                continue
            seen.add(key)
            board = encoder.decode(segment)
            features = extract_features(board, schema)
            features_list.append(features)
            puzzle_ids.append(str(ids[row]))
            pieces = board.piece_map()
            square_codes = np.zeros(64, dtype=np.int8)
            for square, piece in pieces.items():
                square_codes[square] = piece.piece_type + (0 if piece.color else 6)
            piece_codes.append(square_codes)
            white = [p for p in pieces.values() if p.color]
            black = [p for p in pieces.values() if not p.color]
            targets["total_pieces"].append(float(len(pieces)))
            targets["white_pieces"].append(float(len(white)))
            targets["black_pieces"].append(float(len(black)))
            targets["material_balance"].append(
                float(
                    sum(PIECE_VALUES[p.piece_type] for p in white)
                    - sum(PIECE_VALUES[p.piece_type] for p in black)
                )
            )
            targets["white_to_move"].append(1.0 if board.turn else 0.0)
            targets["castling_rights_count"].append(
                float(bin(board.castling_rights).count("1"))
            )
            targets["in_check"].append(1.0 if board.is_check() else 0.0)
            targets["has_en_passant"].append(1.0 if ep_token(board) != 35 else 0.0)
    ids_array = np.asarray(puzzle_ids)
    if ids_array.shape != expected_ids.shape or not np.array_equal(
        ids_array, expected_ids
    ):
        raise SystemExit("reconstructed positions do not match cached puzzle ids")
    print(
        f"built {len(features_list)} x {schema.n_features} motif features in "
        f"{time.perf_counter() - started:.1f}s",
        flush=True,
    )
    matrix = np.stack(features_list).astype(np.float32)
    board_targets = {
        name: np.asarray(values, dtype=np.float32) for name, values in targets.items()
    }
    return matrix, board_targets, np.stack(piece_codes)


def ridge_predictions(
    train_x: np.ndarray,
    train_y: np.ndarray,
    val_x: np.ndarray,
    *,
    alpha_scale: float = 1e-2,
) -> np.ndarray:
    mean_x = train_x.mean(axis=0, keepdims=True)
    mean_y = train_y.mean(axis=0, keepdims=True)
    x_centered = train_x - mean_x
    y_centered = train_y - mean_y
    gram = x_centered.T @ x_centered
    alpha = alpha_scale * float(np.trace(gram)) / max(1, gram.shape[0])
    weights = np.linalg.solve(
        gram + alpha * np.eye(gram.shape[0]), x_centered.T @ y_centered
    )
    return (val_x - mean_x) @ weights + mean_y


def evaluate_targets(
    train_x: np.ndarray,
    train_y: np.ndarray,
    val_x: np.ndarray,
    val_y: np.ndarray,
) -> list[dict[str, Any]]:
    predictions = ridge_predictions(train_x, train_y, val_x)
    rows: list[dict[str, Any]] = []
    for index in range(val_y.shape[1]):
        actual = val_y[:, index]
        predicted = predictions[:, index]
        variance = float(np.var(actual))
        if variance <= 1e-12:
            rows.append({})
            continue
        r2 = 1.0 - float(np.sum((actual - predicted) ** 2)) / float(
            np.sum((actual - actual.mean()) ** 2)
        )
        unique = np.unique(actual)
        is_binary = unique.size == 2 and set(unique.tolist()) <= {0.0, 1.0}
        row: dict[str, Any] = {"r2": r2, "binary": is_binary}
        if is_binary:
            row["auroc"] = float(roc_auc_score(actual, predicted))
            row["ap"] = float(average_precision_score(actual, predicted))
            row["prevalence"] = float(actual.mean())
        rows.append(row)
    return rows


def geometry_report(raw: np.ndarray, unit: np.ndarray) -> dict[str, Any]:
    norms = np.linalg.norm(raw, axis=1)
    mean_unit = unit.mean(axis=0)
    mean_pair_cosine = (
        float(np.dot(unit.sum(axis=0), unit.sum(axis=0)) - len(unit))
    ) / (len(unit) * (len(unit) - 1))
    centered = unit - mean_unit
    singular = np.linalg.svd(centered, compute_uv=False)
    eigenvalues = singular**2 / max(1, len(unit) - 1)
    explained = eigenvalues / eigenvalues.sum()
    effective_rank = float((eigenvalues.sum() ** 2) / np.sum(eigenvalues**2))
    raw_centered = raw - raw.mean(axis=0)
    raw_singular = np.linalg.svd(raw_centered, compute_uv=False)
    raw_eigenvalues = raw_singular**2 / max(1, len(raw) - 1)
    raw_effective_rank = float(
        (raw_eigenvalues.sum() ** 2) / np.sum(raw_eigenvalues**2)
    )
    return {
        "norm_mean": float(norms.mean()),
        "norm_std": float(norms.std()),
        "norm_p05_p50_p95": [
            float(np.quantile(norms, 0.05)),
            float(np.quantile(norms, 0.50)),
            float(np.quantile(norms, 0.95)),
        ],
        "mean_resultant_length": float(np.linalg.norm(mean_unit)),
        "mean_pair_cosine": mean_pair_cosine,
        "effective_rank_unit_centered": effective_rank,
        "effective_rank_raw_centered": raw_effective_rank,
        "unit_variance_explained_top10": [float(v) for v in explained[:10]],
        "unit_variance_explained_cumulative_top10": [
            float(v) for v in np.cumsum(explained[:10])
        ],
        "raw_variance_explained_top10": [
            float(v) for v in (raw_eigenvalues / raw_eigenvalues.sum())[:10]
        ],
    }


def top_correlations(
    scores: np.ndarray,
    targets: dict[str, np.ndarray],
    names: list[str],
) -> list[dict[str, Any]]:
    rows = []
    for column, name in enumerate(names):
        values = targets[:, column] if targets.ndim == 2 else targets[column]
        if float(np.std(values)) <= 1e-12 or float(np.std(scores)) <= 1e-12:
            continue
        correlation = float(np.corrcoef(scores, values)[0, 1])
        if not np.isfinite(correlation):
            continue
        rows.append({"name": name, "correlation": correlation})
    rows.sort(key=lambda row: -abs(row["correlation"]))
    return rows[:8]


def pca_axis_report(
    unit_train: np.ndarray,
    unit_val: np.ndarray,
    target_matrix: np.ndarray,
    target_names: list[str],
) -> dict[str, Any]:
    mean = unit_train.mean(axis=0, keepdims=True)
    _, singular, vt = np.linalg.svd(unit_train - mean, full_matrices=False)
    components = vt[:5]
    scores = (unit_val - mean) @ components.T
    axis_rows = []
    for axis in range(components.shape[0]):
        correlations = []
        for column, name in enumerate(target_names):
            values = target_matrix[:, column]
            if float(np.std(values)) <= 1e-12:
                continue
            correlation = float(np.corrcoef(scores[:, axis], values)[0, 1])
            if np.isfinite(correlation):
                correlations.append({"name": name, "correlation": correlation})
        correlations.sort(key=lambda row: -abs(row["correlation"]))
        axis_rows.append(
            {
                "axis": axis,
                "correlations": correlations[:6],
            }
        )
    return {
        "explained_variance": [
            float(v) for v in (singular**2)[:5] / np.sum(singular**2)
        ],
        "axes": axis_rows,
    }


def binary_directions(
    unit_train: np.ndarray,
    features: np.ndarray,
    schema: MotifSchema,
) -> tuple[np.ndarray, list[str]]:
    direction_rows = []
    names = []
    for motif in schema.motifs:
        if motif.kind is not MotifKind.BINARY:
            continue
        indices = [
            index
            for index, channel in enumerate(schema.channels)
            if channel.motif_id == motif.id
        ]
        if not indices:
            continue
        labels = (features[:, indices].sum(axis=1) > 0).astype(np.int8)
        pos_count = int(labels.sum())
        if pos_count < 100 or (labels.size - pos_count) < 100:
            continue
        pos_mean = unit_train[labels == 1].mean(axis=0)
        neg_mean = unit_train[labels == 0].mean(axis=0)
        direction_rows.append(normalize_vector(pos_mean - neg_mean))
        names.append(f"{motif.id}:{motif.name}")
    return np.stack(direction_rows), names


def linear_board_readout(
    raw: np.ndarray,
    splits: np.ndarray,
    piece_codes: np.ndarray,
) -> dict[str, Any]:
    train = splits == 0
    val = splits == 1
    values = raw.astype(np.float64)
    count = piece_codes.shape[0]
    one_hot = np.zeros((count, 64, 13), dtype=np.float64)
    squares = np.arange(64)[None, :]
    one_hot[np.arange(count)[:, None], squares, piece_codes] = 1.0
    one_hot = one_hot.reshape(count, 64 * 13)
    mean_x = values[train].mean(axis=0)
    x_centered = values[train] - mean_x
    mean_y = one_hot[train].mean(axis=0)
    y_centered = one_hot[train] - mean_y
    gram = x_centered.T @ x_centered
    alpha = 1e-2 * float(np.trace(gram)) / gram.shape[0]
    weights = np.linalg.solve(
        gram + alpha * np.eye(gram.shape[0]), x_centered.T @ y_centered
    )
    predictions = ((values[val] - mean_x) @ weights + mean_y).reshape(-1, 64, 13)
    predicted_codes = predictions.argmax(axis=-1)
    actual_codes = piece_codes[val]
    accuracy = (predicted_codes == actual_codes).mean(axis=0)
    majority = float((actual_codes == 0).mean())
    return {
        "per_square_accuracy_mean": float(accuracy.mean()),
        "per_square_accuracy_median": float(np.median(accuracy)),
        "per_square_accuracy_min": float(accuracy.min()),
        "per_square_accuracy_max": float(accuracy.max()),
        "majority_empty_baseline": majority,
        "occupancy_accuracy": float(
            ((predicted_codes > 0) == (actual_codes > 0)).mean()
        ),
        "exact_board_fraction": float(
            (predicted_codes == actual_codes).all(axis=1).mean()
        ),
    }


def main() -> int:
    args = parse_args()
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    cache = np.load(args.cache, allow_pickle=True)
    raw = np.asarray(cache["raw_embeddings"], dtype=np.float32)
    splits = np.asarray(cache["split"], dtype=np.int8)
    puzzle_ids = np.asarray(cache["puzzle_id"])
    schema = MotifSchema.default()
    features, board_targets, piece_codes = build_features(args, schema, puzzle_ids)
    np.save(output_dir / "motif_features_f32.npy", features)
    np.savez_compressed(output_dir / "board_targets.npz", **board_targets)
    np.save(output_dir / "piece_codes.npy", piece_codes)

    unit = normalize_rows(raw)
    train_mask = splits == 0
    val_mask = splits == 1
    report: dict[str, Any] = {
        "geometry": geometry_report(raw, unit),
    }

    # Norm correlations with board targets + motif features.
    norms = np.linalg.norm(raw, axis=1)
    channel_names = list(schema.feature_names)
    norm_target_matrix = np.column_stack(
        [
            features,
            *[board_targets[name] for name in board_targets],
        ]
    )
    norm_names = channel_names + list(board_targets)
    report["norm_correlations"] = top_correlations(
        norms, norm_target_matrix, norm_names
    )

    # Linear decode of all motif features + board targets, raw vs normalized.
    target_matrix = np.column_stack(
        [
            features,
            *[board_targets[name] for name in board_targets],
        ]
    )
    target_names = channel_names + list(board_targets)
    raw_results = evaluate_targets(
        raw[train_mask],
        target_matrix[train_mask],
        raw[val_mask],
        target_matrix[val_mask],
    )
    unit_results = evaluate_targets(
        unit[train_mask],
        target_matrix[train_mask],
        unit[val_mask],
        target_matrix[val_mask],
    )

    # Aggregate duplicate motif channels by motif id/name, keeping max metric.
    def top_rows(
        results: list[dict[str, Any]], names: list[str], binary: bool
    ) -> list[dict[str, Any]]:
        best: dict[str, dict[str, Any]] = {}
        for result, name in zip(results, names):
            if not result or result["binary"] != binary:
                continue
            motif_key = name.split(":", 2)[:2]
            key = ":".join(motif_key) if len(motif_key) == 2 else name
            score = result.get("auroc", 0.0) if binary else result.get("r2", 0.0)
            current = best.get(key)
            current_score = (
                (current.get("auroc", 0.0) if binary else current.get("r2", 0.0))
                if current is not None
                else float("-inf")
            )
            if binary and score < 0.5:
                continue
            if current is None or score > current_score:
                best[key] = {"name": name, **result}
        rows = list(best.values())
        if binary:
            rows.sort(key=lambda row: -row["auroc"])
        else:
            rows.sort(key=lambda row: -row["r2"])
        return rows[:20]

    report["linear_decode"] = {
        "raw": {
            "binary_top": top_rows(raw_results, target_names, True),
            "continuous_top": top_rows(raw_results, target_names, False),
            "continuous_r2_median": float(
                np.median([r["r2"] for r in raw_results if r and not r["binary"]])
            ),
            "binary_auroc_median": float(
                np.median([r["auroc"] for r in raw_results if r and r["binary"]])
            ),
            "board_targets": {
                name: raw_results[len(channel_names) + index]
                for index, name in enumerate(board_targets)
            },
        },
        "unit": {
            "binary_top": top_rows(unit_results, target_names, True),
            "continuous_top": top_rows(unit_results, target_names, False),
            "continuous_r2_median": float(
                np.median([r["r2"] for r in unit_results if r and not r["binary"]])
            ),
            "binary_auroc_median": float(
                np.median([r["auroc"] for r in unit_results if r and r["binary"]])
            ),
            "board_targets": {
                name: unit_results[len(channel_names) + index]
                for index, name in enumerate(board_targets)
            },
        },
    }

    report["linear_board_readout"] = linear_board_readout(raw, splits, piece_codes)

    # PCA axes.
    report["pca_axes"] = pca_axis_report(
        unit[train_mask],
        unit[val_mask],
        target_matrix[val_mask],
        target_names,
    )

    # Binary motif direction geometry.
    directions, direction_names = binary_directions(
        unit[train_mask], features[train_mask], schema
    )
    cosines = directions @ directions.T
    off_diagonal = cosines[np.triu_indices_from(cosines, k=1)]
    pairs = []
    for i in range(len(direction_names)):
        for j in range(i + 1, len(direction_names)):
            pairs.append(
                {
                    "a": direction_names[i],
                    "b": direction_names[j],
                    "cosine": float(cosines[i, j]),
                }
            )
    pairs_by_abs = sorted(pairs, key=lambda row: -abs(row["cosine"]))
    _, direction_singular, direction_vt = np.linalg.svd(directions, full_matrices=False)
    direction_eigenvalues = direction_singular**2
    direction_explained = direction_eigenvalues / direction_eigenvalues.sum()
    direction_effective_rank = float(
        (direction_eigenvalues.sum() ** 2) / np.sum(direction_eigenvalues**2)
    )
    top_loading = []
    for concept_index in np.argsort(-np.abs(direction_vt[0]))[:8]:
        top_loading.append(
            {
                "name": direction_names[int(concept_index)],
                "loading": float(direction_vt[0, int(concept_index)]),
            }
        )
    report["motif_direction_geometry"] = {
        "n_directions": len(direction_names),
        "mean_abs_offdiag_cosine": float(np.mean(np.abs(off_diagonal))),
        "median_abs_offdiag_cosine": float(np.median(np.abs(off_diagonal))),
        "top_aligned_pairs": pairs_by_abs[:10],
        "top_orthogonal_pairs": pairs_by_abs[-10:],
        "svd_variance_explained_top10": [float(v) for v in direction_explained[:10]],
        "effective_rank": direction_effective_rank,
        "pc1_top_loadings": top_loading,
    }

    report_path = output_dir / "linear_properties_report.json"
    report_path.write_text(json.dumps(report, indent=2) + "\n")
    print(f"wrote {report_path}")

    geometry = report["geometry"]
    print("\n=== geometry ===")
    for key in (
        "norm_mean",
        "norm_std",
        "norm_p05_p50_p95",
        "mean_resultant_length",
        "mean_pair_cosine",
        "effective_rank_unit_centered",
        "effective_rank_raw_centered",
    ):
        print(key, geometry[key])
    print(
        "unit variance top10",
        [round(v, 4) for v in geometry["unit_variance_explained_top10"]],
    )
    print("\n=== top norm correlations ===")
    for row in report["norm_correlations"][:8]:
        print(f"{row['correlation']:+.3f}  {row['name']}")
    print("\n=== raw vs unit linear decode medians ===")
    for mode in ("raw", "unit"):
        print(
            mode,
            "median R2",
            round(report["linear_decode"][mode]["continuous_r2_median"], 3),
            "median binary AUROC",
            round(report["linear_decode"][mode]["binary_auroc_median"], 3),
        )
    print("\n=== board targets raw / unit ===")
    for name in board_targets:
        raw_metrics = report["linear_decode"]["raw"]["board_targets"][name]
        unit_metrics = report["linear_decode"]["unit"]["board_targets"][name]
        if raw_metrics["binary"]:
            print(
                name,
                "AUROC raw/unit",
                round(raw_metrics["auroc"], 3),
                round(unit_metrics["auroc"], 3),
                "AP",
                round(raw_metrics["ap"], 3),
                round(unit_metrics["ap"], 3),
            )
        else:
            print(
                name,
                "R2 raw/unit",
                round(raw_metrics["r2"], 3),
                round(unit_metrics["r2"], 3),
            )
    print("\n=== top binary motif AUROC (unit) ===")
    for row in report["linear_decode"]["unit"]["binary_top"][:15]:
        print(f"{row['auroc']:.3f} {row['ap']:.3f} {row['name']}")
    print("\n=== top continuous motif R2 (unit) ===")
    for row in report["linear_decode"]["unit"]["continuous_top"][:15]:
        print(f"{row['r2']:.3f} {row['name']}")
    print("\n=== linear per-square board readout ===")
    print(report["linear_board_readout"])
    print("\n=== PCA axes ===")
    for axis in report["pca_axes"]["axes"]:
        print(
            "PC",
            axis["axis"] + 1,
            [
                (
                    row["name"].split(":")[1] if ":" in row["name"] else row["name"],
                    round(row["correlation"], 2),
                )
                for row in axis["correlations"][:5]
            ],
        )
    print("\n=== motif direction geometry ===")
    dg = report["motif_direction_geometry"]
    print(
        "n",
        dg["n_directions"],
        "mean abs cos",
        round(dg["mean_abs_offdiag_cosine"], 3),
        "median",
        round(dg["median_abs_offdiag_cosine"], 3),
        "eff rank",
        round(dg["effective_rank"], 2),
    )
    print("top10 var", [round(v, 3) for v in dg["svd_variance_explained_top10"]])
    for row in dg["top_aligned_pairs"][:5]:
        print("aligned", round(row["cosine"], 3), row["a"], "<->", row["b"])
    for row in dg["top_orthogonal_pairs"][-5:]:
        print("orth", round(row["cosine"], 3), row["a"], "<->", row["b"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
