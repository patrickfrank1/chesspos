"""Ablation: whole-sequence vs second-position embeddings for Lichess themes.

Verifies puzzle ordering from the processed stream and compares linear theme
concept vectors from four representations of the same puzzles:

* ``whole_sequence``: one bottleneck vector for all packed positions
* ``second_position``: ``packed[1]`` — after the solver's first move (the
  puzzle's second packed position; first packed position ``packed[0]`` is the
  critical position that only sets up the opportunity)
* ``critical_position``: ``packed[0]`` — the critical position (first packed
  position, solver to move; existing cached baseline)
* ``setup_position``: ``previous_position`` — the setup FEN board before the
  opponent's setup move

For each representation we build mean-difference, whitened and logistic theme
vectors and evaluate held-out classification and top-20 search steering on the
supervised Lichess puzzle-theme labels.

    PYTHONPATH=.:scripts/analysis uv run python \
        scripts/analysis/theme_sequence_ablation.py \
        --output-dir data/eval/theme_sequence_ablation
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score

from motif_vectors import normalize_rows, normalize_vector
from src.app.embedding_interpolation.backend import CheckpointInterpolationBackend
from src.dataset.motifs import MotifSchema, extract_features_from_segment
from src.dataset.puzzle_variants import split_stream
from src.search.embed_batch import collate_windows

DEFAULT_DATA_DIR = Path("data/processed/puzzles")
DEFAULT_CACHE = Path("data/eval/concept_vectors/cache.npz")
DEFAULT_MOTIF_FEATURES = Path("data/eval/concept_vectors/motif_features_f32.npy")
DEFAULT_OUTPUT_DIR = Path("data/eval/theme_sequence_ablation")
DEFAULT_CHECKPOINT = Path("data/models/foundation_64d_allmotifs/best_step16000.pt")

META_COLUMNS = {"puzzle_id", "previous_position", "packed", "n_positions", "rating"}
METHODS = ("mean_difference", "whitened_difference", "logistic")
REPRESENTATIONS = (
    "whole_sequence",
    "second_position",
    "critical_position",
    "setup_position",
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", default=str(DEFAULT_DATA_DIR))
    parser.add_argument("--cache", default=str(DEFAULT_CACHE))
    parser.add_argument("--motif-features", default=str(DEFAULT_MOTIF_FEATURES))
    parser.add_argument("--output-dir", default=str(DEFAULT_OUTPUT_DIR))
    parser.add_argument("--checkpoint", default=str(DEFAULT_CHECKPOINT))
    parser.add_argument("--device", default=None)
    parser.add_argument("--shards", type=int, default=15)
    parser.add_argument("--source-per-shard", type=int, default=1000)
    parser.add_argument("--per-shard", type=int, default=240)
    parser.add_argument("--min-train", type=int, default=20)
    parser.add_argument("--min-val-pos", type=int, default=10)
    parser.add_argument("--search-bases", type=int, default=8)
    parser.add_argument("--search-pool", type=int, default=1200)
    parser.add_argument("--seed", type=int, default=17)
    parser.add_argument("--reuse-embeddings", action="store_true")
    return parser.parse_args()


def load_puzzle_data(
    args: argparse.Namespace,
    expected_ids: np.ndarray,
) -> tuple[
    list[str],
    list[np.ndarray],
    list[list[np.ndarray]],
    np.ndarray,
    np.ndarray,
]:
    """Reconstruct cached order and select roughly per-shard puzzles."""
    paths = sorted(Path(args.data_dir).glob("*.parquet"))[: args.shards]
    themes = [
        name for name in pq.read_schema(paths[0]).names if name not in META_COLUMNS
    ]
    seen: set[bytes] = set()
    ids: list[str] = []
    previous: list[np.ndarray] = []
    sequences: list[list[np.ndarray]] = []
    shard_ids: list[int] = []
    labels_rows: list[list[int]] = []
    for shard_index, path in enumerate(paths):
        table = pq.read_table(
            path, columns=["puzzle_id", "previous_position", "packed", *themes]
        ).slice(0, args.source_per_shard)
        packed = table.column("packed")
        puzzle_ids = table.column("puzzle_id").to_pylist()
        previous_rows = table.column("previous_position").to_pylist()
        theme_arrays = [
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
            previous.append(np.asarray(previous_rows[row], dtype=np.int16))
            sequences.append(parts)
            shard_ids.append(shard_index)
            labels_rows.append([int(arr[row]) for arr in theme_arrays])
    if not np.array_equal(np.asarray(ids), expected_ids):
        raise SystemExit("puzzle data does not match cached puzzle id order")
    counts_by_shard: dict[int, int] = {}
    selected: list[int] = []
    for index, shard_index in enumerate(shard_ids):
        if len(sequences[index]) < 2:
            continue
        count = counts_by_shard.get(shard_index, 0)
        if count >= args.per_shard:
            continue
        counts_by_shard[shard_index] = count + 1
        selected.append(index)
    selected_labels = np.asarray(
        [labels_rows[index] for index in selected], dtype=np.int8
    )
    return (
        themes,
        [ids[index] for index in selected],
        [previous[index] for index in selected],
        [sequences[index] for index in selected],
        selected_labels,
    )


def embed_sequences(
    backend: CheckpointInterpolationBackend,
    sequences: list[list[np.ndarray]],
    *,
    batch_size: int = 128,
) -> np.ndarray:
    prepared = [sequence[:30] for sequence in sequences]
    order = sorted(range(len(prepared)), key=lambda index: len(prepared[index]))
    sorted_sequences = [prepared[index] for index in order]
    output = np.zeros((len(prepared), backend.dim), dtype=np.float32)
    sorted_output = np.zeros((len(prepared), backend.dim), dtype=np.float32)
    started = time.perf_counter()
    backend.model.eval()
    with torch.inference_mode():
        for start in range(0, len(sorted_sequences), batch_size):
            batch_sequences = sorted_sequences[start : start + batch_size]
            batch = collate_windows(batch_sequences)
            tokens = batch["tokens"].to(backend.device)
            segment_ids = batch["segment_ids"].to(backend.device)
            padding_mask = batch["padding_mask"].to(backend.device)
            latent = backend.model.encode_latent(tokens, segment_ids, padding_mask)
            sorted_output[start : start + len(batch_sequences)] = (
                latent.float().cpu().numpy()
            )
            if (start // batch_size + 1) % 10 == 0:
                print(
                    f"embedded sequences {start + len(batch_sequences)}/"
                    f"{len(sorted_sequences)} ({time.perf_counter() - started:.1f}s)",
                    flush=True,
                )
    output[np.asarray(order)] = sorted_output
    return output


def build_direction(
    method: str,
    pos: np.ndarray,
    neg: np.ndarray,
) -> np.ndarray:
    mean_diff = pos.mean(axis=0) - neg.mean(axis=0)
    if method == "mean_difference":
        return normalize_vector(mean_diff)
    if method == "whitened_difference":
        combined = np.vstack([pos, neg])
        centered = combined - combined.mean(axis=0)
        covariance = centered.T @ centered / max(1, combined.shape[0] - 1)
        alpha = 1e-2 * float(np.trace(covariance)) / covariance.shape[0]
        return normalize_vector(
            np.linalg.solve(covariance + alpha * np.eye(covariance.shape[0]), mean_diff)
        )
    labels = np.concatenate(
        [
            np.ones(pos.shape[0], dtype=np.int8),
            np.zeros(neg.shape[0], dtype=np.int8),
        ]
    )
    model = LogisticRegression(C=1.0, max_iter=1000)
    model.fit(np.vstack([pos, neg]), labels)
    return normalize_vector(model.coef_[0])


def main() -> int:
    args = parse_args()
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    cache = np.load(args.cache, allow_pickle=True)
    expected_ids = np.asarray(cache["puzzle_id"])
    splits_all = np.asarray(cache["split"], dtype=np.int8)
    raw_all = np.asarray(cache["raw_embeddings"], dtype=np.float32)
    all_ids = list(expected_ids)
    id_to_cache = {str(puzzle_id): index for index, puzzle_id in enumerate(all_ids)}
    started = time.perf_counter()
    themes, ids, previous, sequences, labels = load_puzzle_data(args, expected_ids)
    selected_indices = np.asarray(
        [id_to_cache[puzzle_id] for puzzle_id in ids], dtype=np.int64
    )
    splits = splits_all[selected_indices]
    print(
        f"selected {len(ids)} puzzles across {len(themes)} themes "
        f"({time.perf_counter() - started:.1f}s)",
        flush=True,
    )
    embedding_cache = output_dir / "embeddings.npz"
    if args.reuse_embeddings and embedding_cache.exists():
        data = np.load(embedding_cache, allow_pickle=True)
        raw_whole = data["raw_whole"]
        raw_second = data["raw_second"]
        raw_setup = data["raw_setup"]
        print(f"reused {embedding_cache}", flush=True)
    else:
        backend = CheckpointInterpolationBackend(args.checkpoint, device=args.device)
        print("embedding whole sequences", flush=True)
        raw_whole = embed_sequences(backend, sequences)
        print(
            f"whole sequences done ({time.perf_counter() - started:.1f}s)",
            flush=True,
        )
        raw_second = backend.encode_raw([sequence[1] for sequence in sequences])
        print(
            f"second positions done ({time.perf_counter() - started:.1f}s)",
            flush=True,
        )
        raw_setup = backend.encode_raw(previous)
        print(
            f"setup positions done ({time.perf_counter() - started:.1f}s)",
            flush=True,
        )
        np.savez_compressed(
            embedding_cache,
            raw_whole=raw_whole,
            raw_second=raw_second,
            raw_setup=raw_setup,
            raw_critical=raw_all[selected_indices],
            splits=splits,
            labels=labels,
            puzzle_ids=np.asarray(ids),
            themes=np.asarray(themes),
        )
    backend = CheckpointInterpolationBackend(args.checkpoint, device=args.device)
    raw_critical = raw_all[selected_indices]
    representation_raw = {
        "whole_sequence": raw_whole,
        "second_position": raw_second,
        "critical_position": raw_critical,
        "setup_position": raw_setup,
    }
    representation_units = {
        name: normalize_rows(values) for name, values in representation_raw.items()
    }

    # Verify ordering / motif incidence at packed[0] vs packed[1].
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
    critical_motifs = np.load(args.motif_features).astype(np.float32)[selected_indices]
    second_motifs = np.stack(
        [extract_features_from_segment(sequence[1], schema) for sequence in sequences]
    ).astype(np.float32)
    fork_theme_index = themes.index("fork")
    pin_theme_index = themes.index("pin")
    verification = {
        "n_puzzles": len(ids),
        "n_puzzles_truncated_gt30": int(
            sum(1 for sequence in sequences if len(sequence) > 30)
        ),
        "mean_segments": float(np.mean([len(sequence) for sequence in sequences])),
        "fork_theme": {},
        "pin_theme": {},
    }
    for name, columns, theme_index in (
        ("fork_theme", fork_columns, fork_theme_index),
        ("pin_theme", pin_columns, pin_theme_index),
    ):
        positive = labels[:, theme_index] == 1
        negative = labels[:, theme_index] == 0
        verification[name] = {
            "positive_critical_rate": float(
                (critical_motifs[positive][:, columns].sum(axis=1) > 0).mean()
            ),
            "positive_second_rate": float(
                (second_motifs[positive][:, columns].sum(axis=1) > 0).mean()
            ),
            "negative_critical_rate": float(
                (critical_motifs[negative][:, columns].sum(axis=1) > 0).mean()
            ),
            "negative_second_rate": float(
                (second_motifs[negative][:, columns].sum(axis=1) > 0).mean()
            ),
        }

    # Filter usable themes on this sample.
    train_mask = splits == 0
    val_mask = ~train_mask
    usable: list[int] = []
    for index in range(len(themes)):
        active = labels[:, index]
        train_pos = int(active[train_mask].sum())
        train_neg = int(train_mask.sum() - train_pos)
        val_pos = int(active[val_mask].sum())
        val_neg = int(val_mask.sum() - val_pos)
        if (
            train_pos >= args.min_train
            and train_neg >= args.min_train
            and val_pos >= args.min_val_pos
            and val_neg >= args.min_val_pos
        ):
            usable.append(index)
    usable_themes = [themes[index] for index in usable]
    print(
        f"usable themes on {len(ids)} puzzles: {len(usable_themes)}",
        flush=True,
    )

    rng = np.random.default_rng(args.seed)
    train_indices = np.flatnonzero(train_mask)
    val_indices = np.flatnonzero(val_mask)
    pool_indices = rng.choice(
        train_indices,
        size=min(args.search_pool, train_indices.size),
        replace=False,
    )
    pool_units_reference = representation_units["critical_position"][pool_indices]
    pool_labels = labels[pool_indices]
    search_bases: list[np.ndarray] = []
    baseline_search = np.zeros(len(usable))
    for position, theme_index in enumerate(usable):
        negative = np.flatnonzero(labels[val_indices, theme_index] == 0)
        selected = rng.choice(
            negative,
            size=min(args.search_bases, negative.size),
            replace=False,
        )
        search_bases.append(selected)
        # Baseline uses the critical-position search pool/geometry only for
        # reporting target prevalence in the pool; steering deltas are compared
        # within each representation using its own pool below.
        similarities = (
            representation_units["critical_position"][val_indices[selected]]
            @ pool_units_reference.T
        )
        top = np.argpartition(-similarities, 20, axis=1)[:, :20]
        baseline_search[position] = float(pool_labels[top, theme_index].mean())

    results: dict[str, dict[str, object]] = {}
    for representation in REPRESENTATIONS:
        units = representation_units[representation]
        pool_units = units[pool_indices]
        method_summary: dict[str, object] = {}
        per_method_auroc: dict[str, list[float]] = {m: [] for m in METHODS}
        per_method_ap: dict[str, list[float]] = {m: [] for m in METHODS}
        per_method_search: dict[str, list[float]] = {m: [] for m in METHODS}
        for method in METHODS:
            aurocs = []
            aps = []
            search_deltas = []
            for position, theme_index in enumerate(usable):
                active = labels[:, theme_index]
                train_values = units[train_indices]
                pos = train_values[active[train_indices] == 1]
                neg = train_values[active[train_indices] == 0]
                direction = build_direction(method, pos, neg)
                target = labels[val_indices, theme_index].astype(np.int8)
                scores = units[val_indices] @ direction
                aurocs.append(float(roc_auc_score(target, scores)))
                aps.append(float(average_precision_score(target, scores)))
                bases = units[val_indices[search_bases[position]]]
                steered = normalize_rows(bases + direction[None, :])
                similarities = steered @ pool_units.T
                top = np.argpartition(-similarities, 20, axis=1)[:, :20]
                # Pool baseline in this representation's own search pool.
                base_sim = bases @ pool_units.T
                base_top = np.argpartition(-base_sim, 20, axis=1)[:, :20]
                search_deltas.append(
                    float(
                        pool_labels[top, theme_index].mean()
                        - pool_labels[base_top, theme_index].mean()
                    )
                )
            per_method_auroc[method] = aurocs
            per_method_ap[method] = aps
            per_method_search[method] = search_deltas
            method_summary[method] = {
                "auroc_mean": float(np.mean(aurocs)),
                "auroc_median": float(np.median(aurocs)),
                "ap_mean": float(np.mean(aps)),
                "ap_median": float(np.median(aps)),
                "search_delta_mean": float(np.mean(search_deltas)),
                "search_delta_median": float(np.median(search_deltas)),
            }
        results[representation] = {
            "methods": method_summary,
            "per_theme": {
                "auroc": per_method_auroc,
                "ap": per_method_ap,
                "search_delta": per_method_search,
            },
        }
        print(f"evaluated {representation}", flush=True)

    # Paired comparison per method between representations.
    comparisons: dict[str, object] = {}
    for method in METHODS:
        base_values = results["critical_position"]["per_theme"]["auroc"][method]  # type: ignore[index]
        base_array = np.asarray(base_values)
        second_array = np.asarray(
            results["second_position"]["per_theme"]["auroc"][method]  # type: ignore[index]
        )
        whole_array = np.asarray(
            results["whole_sequence"]["per_theme"]["auroc"][method]  # type: ignore[index]
        )
        comparisons[method] = {
            "whole_minus_critical_mean": float((whole_array - base_array).mean()),
            "second_minus_critical_mean": float((second_array - base_array).mean()),
            "whole_minus_second_mean": float((whole_array - second_array).mean()),
            "whole_beats_second_count": int((whole_array > second_array).sum()),
            "second_beats_whole_count": int((second_array > whole_array).sum()),
            "n_themes": len(usable),
        }

    report = {
        "config": {
            "n_puzzles": len(ids),
            "themes": usable_themes,
            "representations": list(REPRESENTATIONS),
            "methods": list(METHODS),
            "min_train": args.min_train,
            "min_val_pos": args.min_val_pos,
            "seed": args.seed,
        },
        "verification": verification,
        "results": results,
        "comparisons": comparisons,
        "elapsed_seconds": round(time.perf_counter() - started, 1),
    }
    path = output_dir / "report.json"
    path.write_text(json.dumps(report, indent=2) + "\n")
    print(f"wrote {path}")

    print("\n=== representation summary (mean AUROC / AP / search delta) ===")
    for representation in REPRESENTATIONS:
        print(f"\n{representation}")
        for method in METHODS:
            row = results[representation]["methods"][method]  # type: ignore[index]
            print(
                f"  {method:24s} AUROC={row['auroc_mean']:.4f} "
                f"AP={row['ap_mean']:.4f} search={row['search_delta_mean']:+.4f}"
            )
    print("\n=== paired comparisons ===")
    for method, row in comparisons.items():
        print(method, row)
    print("\n=== ordering/motif verification ===")
    print(json.dumps(verification, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
