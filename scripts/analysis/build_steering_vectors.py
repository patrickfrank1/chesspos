"""Build and evaluate logistic steering vectors for motifs and themes.

Stages (all cache to ``--work-dir``):

* board: sample database positions + cached puzzle positions + textbook
  synthetic pairs, fit logistic directions and evaluate held-out splits.
* themes: fit sequence and single-position logistic directions from a cached
  theme embedding pool (``--theme-cache``) and evaluate held-out splits.
* write: merge rows into the standalone steering vector DB, write the
  manifest/Parquet snapshot, and import the table into the target position DB.

The theme embedding pool is prepared separately by
``scripts/analysis/prepare_theme_steering_pool.py`` (or the existing ablation
cache can be used for a smoke build).
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import pickle
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score

from src.dataset.motifs import MotifKind, MotifSchema, extract_features
from src.dataset.token_stream import TokenStreamEncoder
from src.search.codec import decode_board
from src.search.factory import open_position_store
from src.search.steering_descriptions import all_descriptions
from src.search.steering_sampling import (
    sample_balanced_matched,
    sample_stratified,
)
from src.search.steering_textbook import TEXTBOOK_MOTIFS, generate_textbook_pairs
from src.search.steering_vectors import (
    DEFAULT_SAMPLE_CAP,
    SteeringVectorRow,
    fit_logistic_steering_vector,
    import_steering_vectors,
    read_steering_rows,
    steer_vectors,
    write_steering_store,
)

DEFAULT_CHECKPOINT = "data/models/foundation_64d_allmotifs/best_step16000.pt"
DEFAULT_CACHE = Path("data/eval/concept_vectors/cache.npz")
DEFAULT_FEATURES = Path("data/eval/concept_vectors/motif_features_f32.npy")
DEFAULT_DB_INDEX = Path("../chessdata/position-db-2025-100k/db")
DEFAULT_WORK_DIR = Path("data/eval/steering_vectors")
DEFAULT_STEERING_DIR = Path("data/vector/steering-vectors")
DEFAULT_THEME_CACHE = Path("data/eval/steering_vectors/theme_pool.npz")
DEFAULT_IMPORT_ROOT = Path("../chessdata/position-db-2025-100k/db")

STRATA_CHANNELS = (
    "MAT-22:total_pieces:global:0",
    "MAT-02:material_balance:global:0",
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", choices=("board", "themes", "all"), default="all")
    parser.add_argument("--work-dir", default=str(DEFAULT_WORK_DIR))
    parser.add_argument("--steering-dir", default=str(DEFAULT_STEERING_DIR))
    parser.add_argument("--import-root", default=str(DEFAULT_IMPORT_ROOT))
    parser.add_argument("--checkpoint", default=DEFAULT_CHECKPOINT)
    parser.add_argument("--puzzle-cache", default=str(DEFAULT_CACHE))
    parser.add_argument("--puzzle-features", default=str(DEFAULT_FEATURES))
    parser.add_argument("--db-index", default=str(DEFAULT_DB_INDEX))
    parser.add_argument("--db-sample", type=int, default=30000)
    parser.add_argument("--theme-cache", default=str(DEFAULT_THEME_CACHE))
    parser.add_argument("--cap", type=int, default=DEFAULT_SAMPLE_CAP)
    parser.add_argument("--textbook-max", type=int, default=250)
    parser.add_argument("--logistic-c", type=float, default=1.0)
    parser.add_argument("--min-class", type=int, default=10)
    parser.add_argument("--seed", type=int, default=17)
    parser.add_argument("--reuse-pools", action="store_true")
    parser.add_argument("--reuse-board-rows", action="store_true")
    parser.add_argument("--reuse-theme-rows", action="store_true")
    parser.add_argument("--skip-import", action="store_true")
    return parser.parse_args()


def _descriptions_by_code() -> dict[str, dict[str, str]]:
    return {row["code"]: row for row in all_descriptions()}


def _file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _normalize_rows(vectors: np.ndarray) -> np.ndarray:
    values = np.asarray(vectors, dtype=np.float32)
    norms = np.linalg.norm(values, axis=1, keepdims=True)
    return values / np.maximum(norms, 1e-12)


def _motif_channel_map(schema: MotifSchema) -> dict[str, list[int]]:
    mapping: dict[str, list[int]] = {}
    for index, channel in enumerate(schema.channels):
        mapping.setdefault(channel.motif_id, []).append(index)
    return mapping


def _feature_index(schema: MotifSchema) -> dict[str, int]:
    return {channel.name: index for index, channel in enumerate(schema.channels)}


def _derive_strata(
    features: np.ndarray,
    source_label: str,
    feature_index: dict[str, int],
) -> list[tuple[str, int, int]]:
    pieces = features[:, feature_index[STRATA_CHANNELS[0]]]
    balance = features[:, feature_index[STRATA_CHANNELS[1]]]
    piece_bin = np.digitize(pieces, [10.0, 20.0])
    balance_bin = np.where(balance < -3.0, 0, np.where(balance > 3.0, 2, 1))
    return [
        (source_label, int(pb), int(bb))
        for pb, bb in zip(piece_bin.tolist(), balance_bin.tolist())
    ]


def _load_puzzle_pool(args: argparse.Namespace) -> tuple[np.ndarray, np.ndarray]:
    cache = np.load(args.puzzle_cache, allow_pickle=True)
    vectors = _normalize_rows(cache["raw_embeddings"])
    features = np.load(args.puzzle_features).astype(np.float32)
    if vectors.shape[0] != features.shape[0]:
        raise ValueError("puzzle cache and feature matrix row counts differ")
    return vectors, features


def _load_db_pool(
    args: argparse.Namespace,
    schema: MotifSchema,
) -> tuple[np.ndarray, np.ndarray]:
    cache_path = Path(args.work_dir) / "board_db_pool.npz"
    if args.reuse_pools and cache_path.exists():
        data = np.load(cache_path)
        print(f"reused {cache_path} ({data['vectors'].shape[0]} rows)", flush=True)
        return data["vectors"], data["features"]

    store = open_position_store(Path(args.db_index), dim=64, dtype="float16")
    table = getattr(store, "table", None)
    if table is None:
        raise RuntimeError("DB store does not expose a Lance table")
    total = int(store.count())
    sample_size = min(int(args.db_sample), total)
    rng = np.random.default_rng(args.seed + 101)
    offsets = rng.choice(total, size=sample_size, replace=False)
    offsets.sort()
    vectors: list[np.ndarray] = []
    features: list[np.ndarray] = []
    started = time.perf_counter()
    chunk_size = 1024
    for start in range(0, offsets.size, chunk_size):
        chunk = offsets[start : start + chunk_size].tolist()
        rows = table.take_offsets(chunk).select(["vector", "packed_position"]).to_list()
        for row in rows:
            board = decode_board(bytes(row["packed_position"]))
            vectors.append(np.asarray(row["vector"], dtype=np.float32))
            features.append(extract_features(board, schema))
        if (start // chunk_size + 1) % 5 == 0:
            print(
                f"labelled DB positions {len(vectors)}/{sample_size} "
                f"({time.perf_counter() - started:.1f}s)",
                flush=True,
            )
    store.close()
    vector_array = _normalize_rows(np.stack(vectors))
    feature_array = np.stack(features).astype(np.float32)
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(cache_path, vectors=vector_array, features=feature_array)
    print(
        f"sampled and labelled {len(vector_array)} DB positions in "
        f"{time.perf_counter() - started:.1f}s",
        flush=True,
    )
    return vector_array, feature_array


def _load_textbook_pool(
    args: argparse.Namespace,
    schema: MotifSchema,
) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    cache_path = Path(args.work_dir) / "board_textbook_pool.npz"
    if args.reuse_pools and cache_path.exists():
        data = np.load(cache_path, allow_pickle=True)
        print(f"reused {cache_path}", flush=True)
        return {
            motif_id: (data[f"pos_{motif_id}"], data[f"neg_{motif_id}"])
            for motif_id in TEXTBOOK_MOTIFS
            if f"pos_{motif_id}" in data.files
        }
    from src.app.embedding_interpolation.backend import (
        CheckpointInterpolationBackend,
    )

    mapping = _motif_channel_map(schema)
    rng = np.random.default_rng(args.seed + 202)
    backend = CheckpointInterpolationBackend(args.checkpoint, device=None)
    encoder = TokenStreamEncoder()
    pools: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    arrays: dict[str, np.ndarray] = {}
    started = time.perf_counter()
    for motif_id in TEXTBOOK_MOTIFS:
        positives, negatives = generate_textbook_pairs(
            motif_id, rng, schema, mapping, args.textbook_max
        )
        pos = _normalize_rows(
            backend.encode_raw([encoder.encode(board) for board in positives])
        )
        neg = _normalize_rows(
            backend.encode_raw([encoder.encode(board) for board in negatives])
        )
        pools[motif_id] = (pos, neg)
        arrays[f"pos_{motif_id}"] = pos
        arrays[f"neg_{motif_id}"] = neg
        print(
            f"textbook {motif_id}: {len(pos)} pairs "
            f"({time.perf_counter() - started:.1f}s)",
            flush=True,
        )
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(cache_path, **arrays)
    return pools


def _evaluate_motif_vector(
    units: np.ndarray,
    labels: np.ndarray,
    *,
    c: float,
    rng: np.random.Generator,
) -> dict[str, float]:
    pos_indices = np.flatnonzero(labels == 1)
    neg_indices = np.flatnonzero(labels == 0)
    val_parts = []
    for class_indices in (pos_indices, neg_indices):
        take = max(1, int(round(0.2 * class_indices.size)))
        if class_indices.size - take < 1:
            take = max(0, class_indices.size - 1)
        if take > 0:
            val_parts.append(rng.choice(class_indices, size=take, replace=False))
    val_indices = (
        np.concatenate(val_parts) if val_parts else np.zeros(0, dtype=np.int64)
    )
    val_mask = np.zeros(units.shape[0], dtype=bool)
    val_mask[val_indices] = True
    train_mask = ~val_mask
    train_x = units[train_mask]
    train_y = labels[train_mask]
    val_x = units[val_mask]
    val_y = labels[val_mask]
    if len(np.unique(train_y)) < 2 or len(np.unique(val_y)) < 2:
        return {"val_auroc": float("nan"), "val_ap": float("nan"), "search_delta": 0.0}
    # Fit a temporary train-only vector for held-out metrics.
    fold_direction, fold_intercept = fit_logistic_steering_vector(train_x, train_y, c=c)
    scores = val_x @ fold_direction + fold_intercept
    auroc = float(roc_auc_score(val_y, scores))
    ap = float(average_precision_score(val_y, scores))
    # Search steering metric on the held-out sample pool.
    negatives = val_x[val_y == 0]
    if negatives.shape[0] < 2:
        search_delta = 0.0
    else:
        bases = negatives[
            rng.choice(
                negatives.shape[0], size=min(16, negatives.shape[0]), replace=False
            )
        ]
        k = min(20, val_x.shape[0])
        kth = max(0, k - 1)
        baseline_sim = bases @ val_x.T
        baseline_top = np.argpartition(-baseline_sim, kth, axis=1)[:, :k]
        steered = steer_vectors(bases, fold_direction, 1.0)
        steered_sim = steered @ val_x.T
        steered_top = np.argpartition(-steered_sim, kth, axis=1)[:, :k]
        target = val_y.astype(np.float32)[None, :]
        search_delta = float(
            (target[0, steered_top].mean() - target[0, baseline_top].mean())
        )
    return {
        "val_auroc": auroc,
        "val_ap": ap,
        "search_delta": search_delta,
    }


def build_board_rows(args: argparse.Namespace) -> list[SteeringVectorRow]:
    cache_path = Path(args.work_dir) / "board_rows.pkl"
    if args.reuse_board_rows and cache_path.exists():
        with cache_path.open("rb") as handle:
            rows = pickle.load(handle)
        print(f"reused {len(rows)} board rows from {cache_path}", flush=True)
        return rows
    schema = MotifSchema.default()
    descriptions = _descriptions_by_code()
    feature_index = _feature_index(schema)
    channel_map = _motif_channel_map(schema)
    puzzle_units, puzzle_features = _load_puzzle_pool(args)
    db_units, db_features = _load_db_pool(args, schema)
    textbook_pools = _load_textbook_pool(args, schema)
    real_units = np.vstack([puzzle_units, db_units])
    real_features = np.vstack([puzzle_features, db_features])
    real_strata = _derive_strata(
        puzzle_features, "puzzle", feature_index
    ) + _derive_strata(db_features, "db", feature_index)
    source_labels = np.asarray(
        ["puzzle"] * puzzle_units.shape[0] + ["db"] * db_units.shape[0]
    )
    rng = np.random.default_rng(args.seed + 303)
    rows: list[SteeringVectorRow] = []
    excluded: list[dict[str, Any]] = []
    started = time.perf_counter()
    for motif in schema.motifs:
        if motif.kind not in (
            MotifKind.BINARY,
            MotifKind.COUNT,
            MotifKind.ORDINAL,
        ):
            continue
        columns = channel_map[motif.id]
        active = (real_features[:, columns].sum(axis=1) > 0).astype(np.int8)
        real_pos = np.flatnonzero(active == 1)
        real_neg = np.flatnonzero(active == 0)
        pos_parts: list[np.ndarray] = []
        neg_parts: list[np.ndarray] = []
        source_parts: list[str] = []
        textbook_used = 0
        if motif.id in textbook_pools:
            tb_pos, tb_neg = textbook_pools[motif.id]
            take = min(args.textbook_max, tb_pos.shape[0], tb_neg.shape[0], args.cap)
            if take > 0:
                chosen_pos = rng.choice(tb_pos.shape[0], size=take, replace=False)
                chosen_neg = rng.choice(tb_neg.shape[0], size=take, replace=False)
                pos_parts.append(tb_pos[chosen_pos])
                neg_parts.append(tb_neg[chosen_neg])
                source_parts.extend(["textbook"] * take * 2)
                textbook_used = take
        remaining = max(0, args.cap - textbook_used)
        if remaining > 0:
            real_pos_idx, real_neg_idx = sample_balanced_matched(
                real_pos,
                real_neg,
                [real_strata[int(index)] for index in real_pos],
                [real_strata[int(index)] for index in real_neg],
                remaining,
                rng,
            )
            if real_pos_idx.size:
                pos_parts.append(real_units[real_pos_idx])
                source_parts.extend(source_labels[real_pos_idx].tolist())
            if real_neg_idx.size:
                neg_parts.append(real_units[real_neg_idx])
                source_parts.extend(source_labels[real_neg_idx].tolist())

        if not pos_parts or not neg_parts:
            excluded.append({"code": f"board:{motif.id}", "reason": "no samples"})
            continue
        pos_units = np.vstack(pos_parts)
        neg_units = np.vstack(neg_parts)
        if pos_units.shape[0] < args.min_class or neg_units.shape[0] < args.min_class:
            excluded.append(
                {
                    "code": f"board:{motif.id}",
                    "reason": "below min_class",
                    "n_pos": int(pos_units.shape[0]),
                    "n_neg": int(neg_units.shape[0]),
                }
            )
            continue
        units = np.vstack([pos_units, neg_units])
        labels = np.concatenate(
            [
                np.ones(pos_units.shape[0], dtype=np.int8),
                np.zeros(neg_units.shape[0], dtype=np.int8),
            ]
        )
        perm = rng.permutation(units.shape[0])
        units = units[perm]
        labels = labels[perm]
        metrics = _evaluate_motif_vector(units, labels, c=args.logistic_c, rng=rng)
        direction, intercept = fit_logistic_steering_vector(
            units, labels, c=args.logistic_c
        )
        code = f"board:{motif.id}"
        desc = descriptions.get(
            code,
            {
                "name": motif.name,
                "description": f"Motif {motif.id}.",
                "family": motif.id.split("-")[0],
            },
        )
        source_counts = Counter(source_parts)
        source_text = ",".join(
            f"{key}={value}" for key, value in sorted(source_counts.items())
        )
        rows.append(
            SteeringVectorRow(
                vector_id=code,
                code=code,
                kind="board_motif",
                name=desc["name"],
                description=desc["description"],
                family=desc["family"],
                representation="position",
                method="logistic",
                vector=direction.astype(np.float32),
                intercept=float(intercept),
                n_pos=int(pos_units.shape[0]),
                n_neg=int(neg_units.shape[0]),
                source=source_text,
                sample_cap=int(args.cap),
                val_auroc=float(metrics["val_auroc"]),
                val_ap=float(metrics["val_ap"]),
                search_delta=float(metrics["search_delta"]),
                decode_delta=None,
                checkpoint=args.checkpoint,
                dim=64,
            )
        )
        if len(rows) % 25 == 0:
            print(
                f"built {len(rows)} board vectors ({time.perf_counter() - started:.1f}s)",
                flush=True,
            )
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    with cache_path.open("wb") as handle:
        pickle.dump(rows, handle)
    (Path(args.work_dir) / "board_excluded.json").write_text(
        json.dumps(excluded, indent=2) + "\n", encoding="utf-8"
    )
    print(
        f"built {len(rows)} board vectors, {len(excluded)} excluded "
        f"({time.perf_counter() - started:.1f}s)",
        flush=True,
    )
    return rows


def build_theme_rows(args: argparse.Namespace) -> list[SteeringVectorRow]:
    cache_path = Path(args.work_dir) / "theme_rows.pkl"
    if args.reuse_theme_rows and cache_path.exists():
        with cache_path.open("rb") as handle:
            rows = pickle.load(handle)
        print(f"reused {len(rows)} theme rows from {cache_path}", flush=True)
        return rows
    data = np.load(args.theme_cache, allow_pickle=True)
    raw_whole = _normalize_rows(data["raw_whole"])
    raw_second = _normalize_rows(data["raw_second"])
    labels = np.asarray(data["labels"], dtype=np.int8)
    themes = [str(theme) for theme in data["themes"]]
    descriptions = _descriptions_by_code()
    rng = np.random.default_rng(args.seed + 404)
    rows: list[SteeringVectorRow] = []
    excluded: list[dict[str, Any]] = []
    n_pool = raw_whole.shape[0]
    started = time.perf_counter()
    for theme_index, theme in enumerate(themes):
        active = labels[:, theme_index]
        pos_idx = np.flatnonzero(active == 1)
        neg_idx = np.flatnonzero(active == 0)
        if pos_idx.size < args.min_class or neg_idx.size < args.min_class:
            excluded.append(
                {
                    "code": f"theme:{theme}",
                    "reason": "below min_class",
                    "n_pos": int(pos_idx.size),
                    "n_neg": int(neg_idx.size),
                }
            )
            continue
        pos = sample_stratified(pos_idx, [0] * pos_idx.size, args.cap, rng)
        neg = sample_stratified(neg_idx, [0] * neg_idx.size, args.cap, rng)
        indices = np.concatenate([pos, neg])
        y = np.concatenate(
            [
                np.ones(pos.size, dtype=np.int8),
                np.zeros(neg.size, dtype=np.int8),
            ]
        )
        perm = rng.permutation(indices.size)
        indices = indices[perm]
        y = y[perm]
        for representation, source_units in (
            ("whole_sequence", raw_whole),
            ("single_position", raw_second),
        ):
            units = source_units[indices]
            metrics = _evaluate_motif_vector(units, y, c=args.logistic_c, rng=rng)
            direction, intercept = fit_logistic_steering_vector(
                units, y, c=args.logistic_c
            )
            code = f"theme:{theme}"
            desc = descriptions.get(
                code,
                {
                    "name": theme,
                    "description": f"Yes/no: Puzzle theme {theme}.",
                    "family": "lichess_theme",
                },
            )
            vector_id = f"{code}:{representation}"
            rows.append(
                SteeringVectorRow(
                    vector_id=vector_id,
                    code=code,
                    kind="lichess_theme",
                    name=desc["name"],
                    description=desc["description"],
                    family=desc["family"],
                    representation=representation,
                    method="logistic",
                    vector=direction.astype(np.float32),
                    intercept=float(intercept),
                    n_pos=int(pos.size),
                    n_neg=int(neg.size),
                    source="supervised_sequences",
                    sample_cap=int(args.cap),
                    val_auroc=float(metrics["val_auroc"]),
                    val_ap=float(metrics["val_ap"]),
                    search_delta=float(metrics["search_delta"]),
                    decode_delta=None,
                    checkpoint=args.checkpoint,
                    dim=64,
                )
            )
        if len(rows) % 20 == 0:
            print(
                f"built {len(rows)} theme vectors ({time.perf_counter() - started:.1f}s)",
                flush=True,
            )
    with cache_path.open("wb") as handle:
        pickle.dump(rows, handle)
    (Path(args.work_dir) / "theme_excluded.json").write_text(
        json.dumps(excluded, indent=2) + "\n", encoding="utf-8"
    )
    print(
        f"built {len(rows)} theme vectors from {n_pool} pool puzzles, "
        f"{len(excluded)} themes excluded ({time.perf_counter() - started:.1f}s)",
        flush=True,
    )
    return rows


def _write_evaluation_csv(
    rows: list[SteeringVectorRow],
    path: Path,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(
            [
                "vector_id",
                "code",
                "kind",
                "representation",
                "n_pos",
                "n_neg",
                "val_auroc",
                "val_ap",
                "search_delta",
            ]
        )
        for row in rows:
            writer.writerow(
                [
                    row.vector_id,
                    row.code,
                    row.kind,
                    row.representation,
                    row.n_pos,
                    row.n_neg,
                    f"{row.val_auroc:.5f}",
                    f"{row.val_ap:.5f}",
                    f"{row.search_delta:.5f}",
                ]
            )
    return


def main() -> int:
    args = parse_args()
    work_dir = Path(args.work_dir)
    work_dir.mkdir(parents=True, exist_ok=True)
    rows: list[SteeringVectorRow] = []
    if args.stage in ("board", "all"):
        rows.extend(build_board_rows(args))
    if args.stage in ("themes", "all"):
        rows.extend(build_theme_rows(args))
    if not rows:
        print("no rows built")
        return 1
    steering_dir = Path(args.steering_dir)
    if args.stage != "all" and (steering_dir / "steering_vectors.lance").exists():
        existing = read_steering_rows(steering_dir)
        replaced = {row.vector_id for row in rows}
        rows = [row for row in existing if row.vector_id not in replaced] + rows
        rows.sort(key=lambda row: row.vector_id)
        print(
            f"merged {len(rows)} rows with existing {steering_dir}",
            flush=True,
        )
    theme_manifest_path = Path(args.theme_cache).with_suffix(".manifest.json")
    theme_manifest = (
        json.loads(theme_manifest_path.read_text(encoding="utf-8"))
        if theme_manifest_path.exists()
        else None
    )
    manifest_extra = {
        "checkpoint": args.checkpoint,
        "checkpoint_sha256": _file_sha256(Path(args.checkpoint)),
        "sample_cap": int(args.cap),
        "method": "logistic",
        "logistic_c": float(args.logistic_c),
        "description_review": "approved 2026-12-19",
        "build_command": " ".join([Path(sys.argv[0]).name, *sys.argv[1:]]),
        "theme_pool_manifest": theme_manifest,
        "inputs": {
            "puzzle_cache": args.puzzle_cache,
            "puzzle_features": args.puzzle_features,
            "db_index": args.db_index,
            "db_sample": int(args.db_sample),
            "theme_cache": args.theme_cache,
            "textbook_max": int(args.textbook_max),
        },
        "kind_counts": dict(sorted(Counter(row.kind for row in rows).items())),
    }
    write_steering_store(
        steering_dir,
        rows,
        dim=64,
        manifest_extra=manifest_extra,
    )
    _write_evaluation_csv(rows, work_dir / "evaluation.csv")
    imported = False
    if not args.skip_import:
        import_steering_vectors(steering_dir, Path(args.import_root))
        imported = True
    suffix = f"; imported to {args.import_root}" if imported else "; import skipped"
    print(
        f"wrote {len(rows)} steering vectors to {args.steering_dir}{suffix}",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
