"""Probe whether the 64-d embedding space contains a linear "fork" vector.

The script samples critical positions from the puzzle corpus, labels every
board with the reference motif extractor (board-level forks/pins), extracts
raw bottleneck latents with the selected checkpoint, and compares several
ways of constructing a concept vector:

* average of positive embeddings (prototype / point, not a direction)
* difference of class means (mean_pos - mean_neg)
* mean paired difference from each positive to its nearest opposite-label
  neighbour (local contrastive subtraction)
* logistic-regression linear probe direction

It evaluates held-out classification (AUROC / AP), cross-motif specificity,
decoder steering on the normalized sphere (does adding the vector produce
decoded boards with more forks?), and nearest-neighbour motif enrichment.

Example:

    PYTHONPATH=. uv run python scripts/analysis/fork_concept_vector.py \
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
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score

from src.app.embedding_interpolation.backend import CheckpointInterpolationBackend
from src.dataset.motifs import (
    MotifSchema,
    extract_features,
    extract_features_from_segment,
)
from src.dataset.puzzle_variants import split_for_puzzle, split_stream

DEFAULT_DATA_DIR = Path("data/processed/puzzles")
DEFAULT_CHECKPOINT = Path("data/models/foundation_64d_allmotifs/best_step16000.pt")
DEFAULT_OUTPUT_DIR = Path("data/eval/concept_vectors")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", default=str(DEFAULT_DATA_DIR))
    parser.add_argument("--checkpoint", default=str(DEFAULT_CHECKPOINT))
    parser.add_argument("--output-dir", default=str(DEFAULT_OUTPUT_DIR))
    parser.add_argument("--shards", type=int, default=15)
    parser.add_argument("--per-shard", type=int, default=1000)
    parser.add_argument("--val-ratio", type=float, default=0.2)
    parser.add_argument("--steer-bases", type=int, default=100)
    parser.add_argument("--nn-bases", type=int, default=100)
    parser.add_argument("--seed", type=int, default=17)
    parser.add_argument("--device", default=None)
    parser.add_argument("--reuse-cache", action="store_true")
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


def collect_dataset(
    args: argparse.Namespace,
    schema: MotifSchema,
) -> tuple[list[np.ndarray], dict[str, np.ndarray]]:
    paths = sorted(Path(args.data_dir).glob("*.parquet"))[: args.shards]
    if not paths:
        raise SystemExit(f"no parquet shards found under {args.data_dir}")
    channel_index = {
        channel.name: index for index, channel in enumerate(schema.channels)
    }
    fork_columns = [
        channel_index["TAC-14:forks:white:0"],
        channel_index["TAC-14:forks:black:0"],
    ]
    pin_columns = [
        channel_index["LIN-18:pins:white:0"],
        channel_index["LIN-18:pins:black:0"],
    ]
    knight_fork_columns = [
        channel_index["ACT-14:knight_fork:white:0"],
        channel_index["ACT-14:knight_fork:black:0"],
    ]

    segments: list[np.ndarray] = []
    puzzle_ids: list[str] = []
    board_fork: list[int] = []
    board_pin: list[int] = []
    board_knight_fork: list[int] = []
    theme_fork: list[int] = []
    theme_pin: list[int] = []
    seen: set[bytes] = set()
    duplicates = 0
    skipped = 0
    started = time.perf_counter()
    for path in paths:
        table = pq.read_table(
            path,
            columns=["puzzle_id", "packed", "fork", "pin"],
        ).slice(0, args.per_shard)
        packed = table.column("packed")
        ids = table.column("puzzle_id").to_pylist()
        theme_forks = table.column("fork").to_pylist()
        theme_pins = table.column("pin").to_pylist()
        for row in range(table.num_rows):
            parts = split_stream(np.asarray(packed[row].as_py(), dtype=np.int16))
            if not parts:
                skipped += 1
                continue
            segment = parts[0]
            key = segment.tobytes()
            if key in seen:
                duplicates += 1
                continue
            seen.add(key)
            features = extract_features_from_segment(segment, schema)
            segments.append(segment)
            puzzle_ids.append(str(ids[row]))
            board_fork.append(int(np.sum(features[fork_columns]) > 0.0))
            board_pin.append(int(np.sum(features[pin_columns]) > 0.0))
            board_knight_fork.append(int(np.sum(features[knight_fork_columns]) > 0.0))
            theme_fork.append(int(theme_forks[row]))
            theme_pin.append(int(theme_pins[row]))
    splits = np.fromiter(
        (
            1 if split_for_puzzle(puzzle_id, args.val_ratio) == "val" else 0
            for puzzle_id in puzzle_ids
        ),
        dtype=np.int8,
        count=len(puzzle_ids),
    )
    metadata = {
        "puzzle_id": np.asarray(puzzle_ids),
        "split": splits,
        "board_fork": np.asarray(board_fork, dtype=np.int8),
        "board_pin": np.asarray(board_pin, dtype=np.int8),
        "board_knight_fork": np.asarray(board_knight_fork, dtype=np.int8),
        "theme_fork": np.asarray(theme_fork, dtype=np.int8),
        "theme_pin": np.asarray(theme_pin, dtype=np.int8),
    }
    print(
        f"collected {len(segments)} unique critical positions "
        f"({duplicates} duplicates, {skipped} skipped) in "
        f"{time.perf_counter() - started:.1f}s",
        flush=True,
    )
    return segments, metadata


def metrics(labels: np.ndarray, scores: np.ndarray) -> dict[str, float]:
    labels = np.asarray(labels, dtype=np.int8)
    scores = np.asarray(scores, dtype=np.float64)
    return {
        "n": int(labels.size),
        "prevalence": float(labels.mean()),
        "auroc": float(roc_auc_score(labels, scores)),
        "ap": float(average_precision_score(labels, scores)),
    }


def mean_difference_direction(embeddings: np.ndarray, labels: np.ndarray) -> np.ndarray:
    positives = embeddings[labels == 1]
    negatives = embeddings[labels == 0]
    return normalize_vector(positives.mean(axis=0) - negatives.mean(axis=0))


def positive_mean_prototype(embeddings: np.ndarray, labels: np.ndarray) -> np.ndarray:
    return normalize_vector(embeddings[labels == 1].mean(axis=0))


def paired_difference_direction(
    embeddings: np.ndarray,
    labels: np.ndarray,
    *,
    unit_differences: bool = False,
) -> np.ndarray:
    positives = embeddings[labels == 1]
    negatives = embeddings[labels == 0]
    if positives.size == 0 or negatives.size == 0:
        raise ValueError("paired difference needs both classes")
    differences: list[np.ndarray] = []
    chunk = 256
    for start in range(0, positives.shape[0], chunk):
        block = positives[start : start + chunk]
        similarities = block @ negatives.T
        nearest = negatives[np.argmax(similarities, axis=1)]
        diff = block - nearest
        if unit_differences:
            diff = normalize_rows(diff)
        differences.append(diff)
    return normalize_vector(np.concatenate(differences, axis=0).mean(axis=0))


def logistic_direction(
    embeddings: np.ndarray, labels: np.ndarray
) -> tuple[np.ndarray, float]:
    model = LogisticRegression(C=1.0, max_iter=2000)
    model.fit(embeddings, labels)
    direction = normalize_vector(model.coef_[0])
    if float(np.dot(direction, model.coef_[0])) < 0:
        direction = -direction
    return direction, float(model.intercept_[0])


def score_direction(embeddings: np.ndarray, direction: np.ndarray) -> np.ndarray:
    return embeddings @ direction


def build_methods(
    train_embeddings: np.ndarray,
    train_labels: np.ndarray,
) -> dict[str, tuple[np.ndarray, float]]:
    """Return method name -> (vector, intercept) where vector is a direction."""
    prototype = positive_mean_prototype(train_embeddings, train_labels)
    log_direction, intercept = logistic_direction(train_embeddings, train_labels)
    return {
        "positive_mean": (prototype, 0.0),
        "mean_difference": (
            mean_difference_direction(train_embeddings, train_labels),
            0.0,
        ),
        "paired_difference": (
            paired_difference_direction(train_embeddings, train_labels),
            0.0,
        ),
        "paired_difference_unit": (
            paired_difference_direction(
                train_embeddings, train_labels, unit_differences=True
            ),
            0.0,
        ),
        "logistic": (log_direction, intercept),
    }


def steer_on_sphere(
    base_embeddings: np.ndarray,
    direction: np.ndarray,
    magnitude: float,
) -> np.ndarray:
    steered = base_embeddings + magnitude * direction[None, :]
    return normalize_rows(steered)


def evaluate_steering(
    backend: CheckpointInterpolationBackend,
    schema: MotifSchema,
    raw_base: np.ndarray,
    base_unit: np.ndarray,
    fork_columns: list[int],
    pin_columns: list[int],
    directions: dict[str, np.ndarray],
    magnitudes: list[float],
) -> dict[str, dict[str, dict[str, float]]]:
    base_norms = np.linalg.norm(raw_base, axis=1, keepdims=True)
    results: dict[str, dict[str, dict[str, float]]] = {}
    for name, direction in directions.items():
        per_magnitude: dict[str, dict[str, float]] = {}
        for magnitude in magnitudes:
            unit = steer_on_sphere(base_unit, direction, magnitude)
            raw = (unit * base_norms).astype(np.float32)
            boards = backend.decode_latents(raw)
            fork_flags = []
            pin_flags = []
            fork_counts = []
            valid = []
            for board in boards:
                try:
                    features = extract_features(board, schema)
                    fork_count = float(np.sum(features[fork_columns]))
                    pin_flag = int(np.sum(features[pin_columns]) > 0.0)
                except ValueError:
                    fork_count = 0.0
                    pin_flag = 0
                fork_counts.append(fork_count)
                fork_flags.append(int(fork_count > 0.0))
                pin_flags.append(pin_flag)
                valid.append(int(board.is_valid()))
            per_magnitude[f"{magnitude:+.2f}"] = {
                "fork_rate": float(np.mean(fork_flags)),
                "mean_fork_count": float(np.mean(fork_counts)),
                "pin_rate": float(np.mean(pin_flags)),
                "valid_rate": float(np.mean(valid)),
            }
        results[name] = per_magnitude
        print(f"steered {name}", flush=True)
    return results


def nn_enrichment(
    query_units: np.ndarray,
    search_units: np.ndarray,
    search_labels: np.ndarray,
    directions: dict[str, np.ndarray],
    magnitudes: list[float],
    k: int = 20,
) -> dict[str, dict[str, float]]:
    prevalence = float(np.mean(search_labels))
    results: dict[str, dict[str, float]] = {}
    for name, direction in directions.items():
        per_magnitude: dict[str, float] = {}
        for magnitude in magnitudes:
            unit = steer_on_sphere(query_units, direction, magnitude)
            similarities = unit @ search_units.T
            top = np.argpartition(-similarities, k, axis=1)[:, :k]
            fork_fraction = float(np.mean(search_labels[top]))
            per_magnitude[f"{magnitude:+.2f}"] = fork_fraction
        results[name] = per_magnitude
        print(f"nn enrichment {name}", flush=True)
    results["baseline_prevalence"] = {"+0.00": prevalence}
    return results


def main() -> int:
    args = parse_args()
    rng = np.random.default_rng(args.seed)
    schema = MotifSchema.default()
    channel_index = {
        channel.name: index for index, channel in enumerate(schema.channels)
    }
    fork_columns = [
        channel_index["TAC-14:forks:white:0"],
        channel_index["TAC-14:forks:black:0"],
    ]
    pin_columns = [
        channel_index["LIN-18:pins:white:0"],
        channel_index["LIN-18:pins:black:0"],
    ]
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    cache_path = output_dir / "cache.npz"
    started = time.perf_counter()
    if args.reuse_cache and cache_path.exists():
        cache = np.load(cache_path, allow_pickle=True)
        raw_embeddings = cache["raw_embeddings"]
        metadata = {key: cache[key] for key in cache.files if key != "raw_embeddings"}
        segments = None
        print(f"reused {cache_path}", flush=True)
    else:
        segments, metadata = collect_dataset(args, schema)
        backend = CheckpointInterpolationBackend(args.checkpoint, device=args.device)
        print(f"embedding {len(segments)} positions", flush=True)
        raw_embeddings = backend.encode_raw(segments)
        np.savez_compressed(
            cache_path,
            raw_embeddings=raw_embeddings,
            **metadata,
        )
        print(
            f"embedded {raw_embeddings.shape} in {time.perf_counter() - started:.1f}s",
            flush=True,
        )
    backend = CheckpointInterpolationBackend(args.checkpoint, device=args.device)
    raw_embeddings = np.asarray(raw_embeddings, dtype=np.float32)
    units = normalize_rows(raw_embeddings)
    splits = np.asarray(metadata["split"], dtype=np.int8)
    board_fork = np.asarray(metadata["board_fork"], dtype=np.int8)
    board_pin = np.asarray(metadata["board_pin"], dtype=np.int8)
    board_knight_fork = np.asarray(metadata["board_knight_fork"], dtype=np.int8)
    train = splits == 0
    val = splits == 1

    directions_report: dict[str, Any] = {}
    methods = {}
    for concept, labels in (("fork", board_fork), ("pin", board_pin)):
        concept_methods = build_methods(units[train], labels[train])
        methods[concept] = concept_methods
        report: dict[str, Any] = {}
        for name, (direction, intercept) in concept_methods.items():
            val_scores = score_direction(units[val], direction) + intercept
            report[name] = {
                **metrics(labels[val], val_scores),
                "mean_direction": [float(value) for value in direction],
            }
        directions_report[concept] = report
        print(f"evaluated {concept}", flush=True)

    fork_methods = methods["fork"]
    pin_methods = methods["pin"]
    fork_direction = fork_methods["mean_difference"][0]
    pin_direction = pin_methods["mean_difference"][0]
    fork_only = train & (board_fork == 1) & (board_pin == 0)
    pin_only = train & (board_fork == 0) & (board_pin == 1)
    fork_vs_pin = normalize_vector(
        units[fork_only].mean(axis=0) - units[pin_only].mean(axis=0)
    )
    fork_residual = normalize_vector(
        fork_direction - float(np.dot(fork_direction, pin_direction)) * pin_direction
    )
    cross_report = {
        "cosine_fork_pin_mean_difference": float(np.dot(fork_direction, pin_direction)),
        "fork_mean_difference_on_pin": metrics(
            board_pin[val], score_direction(units[val], fork_direction)
        ),
        "pin_mean_difference_on_fork": metrics(
            board_fork[val], score_direction(units[val], pin_direction)
        ),
        "fork_knight_fork": metrics(
            board_knight_fork[val],
            score_direction(units[val], fork_direction),
        ),
        "fork_on_theme_fork": metrics(
            np.asarray(metadata["theme_fork"])[val],
            score_direction(units[val], fork_direction),
        ),
        "pin_on_theme_pin": metrics(
            np.asarray(metadata["theme_pin"])[val],
            score_direction(units[val], pin_direction),
        ),
        "fork_only_vs_pin_only": {
            **metrics(
                board_fork[val],
                score_direction(units[val], fork_vs_pin),
            ),
            "cosine_to_fork_direction": float(np.dot(fork_vs_pin, fork_direction)),
            "cosine_to_pin_direction": float(np.dot(fork_vs_pin, pin_direction)),
        },
        "fork_residual_orthogonal_to_pin": {
            **metrics(
                board_fork[val],
                score_direction(units[val], fork_residual),
            ),
            "on_pin": metrics(
                board_pin[val],
                score_direction(units[val], fork_residual),
            ),
        },
    }

    # Steering + neighbourhood evaluations use non-fork validation bases.
    candidate_bases = np.flatnonzero(val & (board_fork == 0))
    steer_bases = rng.choice(
        candidate_bases,
        size=min(args.steer_bases, candidate_bases.size),
        replace=False,
    )
    nn_bases = rng.choice(
        candidate_bases,
        size=min(args.nn_bases, candidate_bases.size),
        replace=False,
    )
    steering_directions = {
        "fork_mean_difference": fork_methods["mean_difference"][0],
        "fork_paired_difference": fork_methods["paired_difference"][0],
        "fork_logistic": fork_methods["logistic"][0],
        "pin_mean_difference": pin_methods["mean_difference"][0],
    }
    magnitudes = [-1.0, -0.5, -0.25, 0.0, 0.25, 0.5, 1.0]
    print("steering decoder", flush=True)
    steering = evaluate_steering(
        backend,
        schema,
        raw_embeddings[steer_bases],
        units[steer_bases],
        fork_columns,
        pin_columns,
        steering_directions,
        magnitudes,
    )
    print("nearest-neighbour enrichment", flush=True)
    enrichment = nn_enrichment(
        units[nn_bases],
        units[train],
        board_fork[train],
        steering_directions,
        magnitudes,
    )

    report = {
        "config": {
            "shards": args.shards,
            "per_shard": args.per_shard,
            "positions": int(raw_embeddings.shape[0]),
            "train": int(train.sum()),
            "val": int(val.sum()),
            "fork_prevalence": float(board_fork.mean()),
            "pin_prevalence": float(board_pin.mean()),
            "knight_fork_prevalence": float(board_knight_fork.mean()),
            "seed": args.seed,
        },
        "directions": directions_report,
        "cross": cross_report,
        "steering": steering,
        "nn_enrichment": enrichment,
        "elapsed_seconds": round(time.perf_counter() - started, 1),
    }
    report_path = output_dir / "report.json"
    report_path.write_text(json.dumps(report, indent=2) + "\n")
    print(f"wrote {report_path}", flush=True)

    print("\n=== held-out fork metrics ===")
    for name, values in directions_report["fork"].items():
        print(
            f"{name:24s} AUROC={values['auroc']:.4f} "
            f"AP={values['ap']:.4f} (prevalence={values['prevalence']:.3f})"
        )
    print("\n=== held-out pin metrics ===")
    for name, values in directions_report["pin"].items():
        print(
            f"{name:24s} AUROC={values['auroc']:.4f} "
            f"AP={values['ap']:.4f} (prevalence={values['prevalence']:.3f})"
        )
    print("\n=== cross ===")
    for name in (
        "cosine_fork_pin_mean_difference",
        "fork_mean_difference_on_pin",
        "pin_mean_difference_on_fork",
        "fork_knight_fork",
        "fork_on_theme_fork",
    ):
        print(name, cross_report[name])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
