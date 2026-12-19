"""Sample-size scaling on the supervised Lichess puzzle-theme labels.

Reads the 73 puzzle-theme columns for the same 15k cached critical positions,
keeps themes with >=100 positives and >=100 negatives in train, and repeats
the sample-size scaling experiment (mean-difference / whitened / logistic
directions, held-out classification and search steering).

    PYTHONPATH=.:scripts/analysis uv run python \
        scripts/analysis/supervised_theme_sample_scaling.py \
        --output-dir data/eval/motif_vectors
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score

from motif_vectors import normalize_rows, normalize_vector
from src.dataset.puzzle_variants import split_stream

DEFAULT_DATA_DIR = Path("data/processed/puzzles")
DEFAULT_CACHE = Path("data/eval/concept_vectors/cache.npz")
DEFAULT_OUTPUT_DIR = Path("data/eval/motif_vectors")

METHODS = ("mean_difference", "whitened_difference", "logistic")
KS = (5, 10, 20, 50, 100, 250, 500, 1000, 2000)
META_COLUMNS = {"puzzle_id", "previous_position", "packed", "n_positions", "rating"}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", default=str(DEFAULT_DATA_DIR))
    parser.add_argument("--cache", default=str(DEFAULT_CACHE))
    parser.add_argument("--output-dir", default=str(DEFAULT_OUTPUT_DIR))
    parser.add_argument("--shards", type=int, default=15)
    parser.add_argument("--per-shard", type=int, default=1000)
    parser.add_argument("--min-class", type=int, default=100)
    parser.add_argument("--seeds", type=int, default=3)
    parser.add_argument("--search-bases", type=int, default=8)
    parser.add_argument("--search-pool", type=int, default=1500)
    parser.add_argument("--seed", type=int, default=17)
    return parser.parse_args()


def load_theme_labels(
    args: argparse.Namespace, expected_ids: np.ndarray
) -> tuple[list[str], np.ndarray]:
    paths = sorted(Path(args.data_dir).glob("*.parquet"))[: args.shards]
    themes = [
        name for name in pq.read_schema(paths[0]).names if name not in META_COLUMNS
    ]
    seen: set[bytes] = set()
    ids: list[str] = []
    rows: list[list[int]] = []
    for path in paths:
        table = pq.read_table(path, columns=["puzzle_id", "packed", *themes]).slice(
            0, args.per_shard
        )
        packed = table.column("packed")
        puzzle_ids = table.column("puzzle_id").to_pylist()
        theme_values = [
            table.column(theme).to_numpy(zero_copy_only=False) for theme in themes
        ]
        for row in range(table.num_rows):
            parts = split_stream(np.asarray(packed[row].as_py(), dtype=np.int16))
            if not parts:
                continue
            key = parts[0].tobytes()
            if key in seen:
                continue
            seen.add(key)
            ids.append(str(puzzle_ids[row]))
            rows.append([int(values[row]) for values in theme_values])
    if not np.array_equal(np.asarray(ids), expected_ids):
        raise SystemExit("theme labels do not match cached puzzle id order")
    return themes, np.asarray(rows, dtype=np.int8)


def build_direction(method: str, pos: np.ndarray, neg: np.ndarray) -> np.ndarray:
    mean_diff = pos.mean(axis=0) - neg.mean(axis=0)
    if method == "mean_difference":
        return normalize_vector(mean_diff)
    if method == "whitened_difference":
        combined = np.vstack([pos, neg])
        centered = combined - combined.mean(axis=0)
        covariance = centered.T @ centered / max(1, combined.shape[0] - 1)
        alpha = 1e-2 * float(np.trace(covariance)) / covariance.shape[0]
        direction = np.linalg.solve(
            covariance + alpha * np.eye(covariance.shape[0]), mean_diff
        )
        return normalize_vector(direction)
    labels = np.concatenate(
        [np.ones(pos.shape[0], dtype=np.int8), np.zeros(neg.shape[0], dtype=np.int8)]
    )
    model = LogisticRegression(C=1.0, max_iter=1000)
    model.fit(np.vstack([pos, neg]), labels)
    return normalize_vector(model.coef_[0])


def main() -> int:
    args = parse_args()
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    cache = np.load(args.cache, allow_pickle=True)
    raw = np.asarray(cache["raw_embeddings"], dtype=np.float32)
    splits = np.asarray(cache["split"], dtype=np.int8)
    puzzle_ids = np.asarray(cache["puzzle_id"])
    started = time.perf_counter()
    themes, all_labels = load_theme_labels(args, puzzle_ids)
    train = splits == 0
    usable_indices = []
    for index, theme in enumerate(themes):
        active = all_labels[:, index]
        positives = int(active[train].sum())
        negatives = int(train.sum() - positives)
        if positives >= args.min_class and negatives >= args.min_class:
            usable_indices.append(index)
    theme_names = [themes[index] for index in usable_indices]
    labels = all_labels[:, usable_indices]
    n_themes = len(usable_indices)
    units = normalize_rows(raw)
    train_indices = np.flatnonzero(train)
    val_indices = np.flatnonzero(~train)
    unit_val = units[val_indices]
    labels_val = labels[val_indices]
    pos_indices = [
        train_indices[np.flatnonzero(labels[train_indices, index] == 1)]
        for index in range(n_themes)
    ]
    neg_indices = [
        train_indices[np.flatnonzero(labels[train_indices, index] == 0)]
        for index in range(n_themes)
    ]
    fixed_mask = np.asarray(
        [
            pos_indices[index].size >= max(KS) and neg_indices[index].size >= max(KS)
            for index in range(n_themes)
        ],
        dtype=bool,
    )
    print(
        f"loaded {len(themes)} theme columns, {n_themes} usable, "
        f"{int(fixed_mask.sum())} fixed >= {max(KS)} ({time.perf_counter() - started:.1f}s)",
        flush=True,
    )

    rng = np.random.default_rng(args.seed)
    pool_indices = rng.choice(
        train_indices,
        size=min(args.search_pool, train_indices.size),
        replace=False,
    )
    pool_units = units[pool_indices]
    pool_labels = labels[pool_indices]
    search_bases = []
    baseline_search = np.zeros(n_themes)
    for index in range(n_themes):
        negative = np.flatnonzero(labels_val[:, index] == 0)
        selected = rng.choice(
            negative,
            size=min(args.search_bases, negative.size),
            replace=False,
        )
        search_bases.append(selected)
        similarities = unit_val[selected] @ pool_units.T
        top = np.argpartition(-similarities, 20, axis=1)[:, :20]
        baseline_search[index] = float(pool_labels[top, index].mean())

    curves: dict[str, dict[str, object]] = {}
    for k_index, k in enumerate(KS):
        eligible = np.asarray(
            [
                pos_indices[index].size >= k and neg_indices[index].size >= k
                for index in range(n_themes)
            ],
            dtype=bool,
        )
        per_method = {method: [] for method in METHODS}
        for seed_offset in range(args.seeds):
            seed_rng = np.random.default_rng(args.seed + 1000 * k_index + seed_offset)
            sampled = []
            for index in range(n_themes):
                pos = seed_rng.choice(
                    pos_indices[index],
                    size=min(k, pos_indices[index].size),
                    replace=False,
                )
                neg = seed_rng.choice(
                    neg_indices[index],
                    size=min(k, neg_indices[index].size),
                    replace=False,
                )
                sampled.append((pos, neg))
            for method in METHODS:
                auroc = np.zeros(n_themes)
                ap = np.zeros(n_themes)
                search_delta = np.zeros(n_themes)
                for index in range(n_themes):
                    pos_idx, neg_idx = sampled[index]
                    direction = build_direction(method, units[pos_idx], units[neg_idx])
                    target = labels_val[:, index].astype(np.int8)
                    scores = unit_val @ direction
                    auroc[index] = roc_auc_score(target, scores)
                    ap[index] = average_precision_score(target, scores)
                    bases = unit_val[search_bases[index]]
                    steered = normalize_rows(bases + direction[None, :])
                    similarities = steered @ pool_units.T
                    top = np.argpartition(-similarities, 20, axis=1)[:, :20]
                    search_delta[index] = float(
                        pool_labels[top, index].mean() - baseline_search[index]
                    )
                per_method[method].append(
                    {
                        "auroc_all": float(auroc.mean()),
                        "ap_all": float(ap.mean()),
                        "auroc_eligible": float(auroc[eligible].mean())
                        if eligible.any()
                        else float("nan"),
                        "ap_eligible": float(ap[eligible].mean())
                        if eligible.any()
                        else float("nan"),
                        "auroc_fixed": float(auroc[fixed_mask].mean()),
                        "ap_fixed": float(ap[fixed_mask].mean()),
                        "search_delta_all": float(search_delta.mean()),
                        "search_delta_fixed": float(search_delta[fixed_mask].mean()),
                    }
                )
        curves[str(k)] = {
            "eligible_themes": int(eligible.sum()),
            **{
                method: {
                    key: [float(np.mean([r[key] for r in per_method[method]]))]
                    for key in per_method[method][0]
                }
                for method in METHODS
            },
        }
        print(f"k={k} done ({time.perf_counter() - started:.1f}s)", flush=True)

    report = {
        "config": {
            "themes_all": themes,
            "themes_usable": theme_names,
            "n_usable": n_themes,
            "n_fixed": int(fixed_mask.sum()),
            "ks": list(KS),
            "methods": list(METHODS),
            "seeds": args.seeds,
        },
        "curves": curves,
        "elapsed_seconds": round(time.perf_counter() - started, 1),
    }
    path = output_dir / "supervised_theme_scaling_report.json"
    path.write_text(json.dumps(report, indent=2) + "\n")
    print(f"wrote {path}")
    for metric in (
        "auroc_all",
        "ap_all",
        "auroc_eligible",
        "auroc_fixed",
        "search_delta_all",
    ):
        print(f"\n=== {metric} ===")
        print("k     eligible  " + "  ".join(f"{m[:10]:>10s}" for m in METHODS))
        for k in KS:
            row = curves[str(k)]
            values = "  ".join(
                f"{row[m][metric][0]:10.4f}"
                for m in METHODS  # type: ignore[index]
            )
            print(f"{k:<5d} {row['eligible_themes']:>8d}  {values}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
