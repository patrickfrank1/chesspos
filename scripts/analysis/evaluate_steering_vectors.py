"""Run the follow-up evaluations proposed for the steering-vector baseline.

The baseline build accepted on 2026-12-19 uses random 80/20 splits inside the
sampled board pools, no explicit board-hash deduplication and only diagonal
search-enrichment metrics. This script adds the proposed evaluation suite
without changing the stored vectors:

* hardened board evaluation: deduplicate puzzle+DB boards by packed-position
  hash, use an 80/20 hash split, refit evaluation folds on the train split and
  report held-out AUROC/AP plus full diagonal/off-diagonal search steering;
* source ablation for the 8 textbook-supported board motifs:
  ``real_only``, ``real+textbook`` and ``real+textbook+hard_negative``;
* hardened supervised-theme evaluation on the saved puzzle-id split with the
  full 73 x 73 search-steering specificity matrix for both representations;
* decoder-steering evaluation for the 10 representative motifs used in the
  prior motif-vector experiment.

Outputs are written under ``--output-dir`` (default
``data/eval/steering_vectors``). The stored vector table is not modified.

    PYTHONPATH=. uv run python scripts/analysis/evaluate_steering_vectors.py \
        --output-dir data/eval/steering_vectors
"""

from __future__ import annotations

import argparse
import hashlib
import json
import time
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow.parquet as pq
from sklearn.metrics import average_precision_score, roc_auc_score

from src.app.embedding_interpolation.backend import CheckpointInterpolationBackend
from src.dataset.motifs import MotifSchema, extract_features
from src.dataset.puzzle_variants import split_stream
from src.search.codec import encode_position
from src.search.factory import open_position_store
from src.search.steering_sampling import (
    sample_balanced_matched,
    sample_stratified,
)
from src.search.steering_vectors import (
    SteeringVectorRow,
    fit_logistic_steering_vector,
    read_steering_rows,
)

DEFAULT_STEERING_DIR = Path("data/vector/steering-vectors")
DEFAULT_OUTPUT_DIR = Path("data/eval/steering_vectors")
DEFAULT_PUZZLE_CACHE = Path("data/eval/concept_vectors/cache.npz")
DEFAULT_PUZZLE_FEATURES = Path("data/eval/concept_vectors/motif_features_f32.npy")
DEFAULT_DB_INDEX = Path("../chessdata/position-db-2025-100k/db")
DEFAULT_BOARD_DB_POOL = Path("data/eval/steering_vectors/board_db_pool.npz")
DEFAULT_THEME_POOL = Path("data/eval/steering_vectors/theme_pool.npz")
DEFAULT_CHECKPOINT = "data/models/foundation_64d_allmotifs/best_step16000.pt"
DEFAULT_PUZZLE_DATA = Path("data/processed/puzzles")
BOARD_POOL_CACHE = "board_eval_pool.npz"
BOARD_POOL_MANIFEST = "board_eval_pool_manifest.json"

STRATA_CHANNELS = (
    "MAT-22:total_pieces:global:0",
    "MAT-02:material_balance:global:0",
)
REPRESENTATIONS = ("whole_sequence", "single_position")
DECODE_MOTIFS = (
    "TAC-14",
    "ACT-14",
    "LIN-18",
    "KIN-01",
    "LIN-24",
    "MAT-06",
    "PAW-02",
    "KIN-15",
    "ACT-09",
    "END-05",
)
TEXTBOOK_MOTIFS = (
    "MAT-06",
    "KIN-15",
    "KIN-18",
    "PAW-02",
    "PAW-04",
    "ACT-14",
    "LIN-18",
    "TAC-14",
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--steering-dir", default=str(DEFAULT_STEERING_DIR))
    parser.add_argument("--output-dir", default=str(DEFAULT_OUTPUT_DIR))
    parser.add_argument("--puzzle-cache", default=str(DEFAULT_PUZZLE_CACHE))
    parser.add_argument("--puzzle-features", default=str(DEFAULT_PUZZLE_FEATURES))
    parser.add_argument("--db-index", default=str(DEFAULT_DB_INDEX))
    parser.add_argument("--board-db-pool", default=str(DEFAULT_BOARD_DB_POOL))
    parser.add_argument("--theme-pool", default=str(DEFAULT_THEME_POOL))
    parser.add_argument("--puzzle-data", default=str(DEFAULT_PUZZLE_DATA))
    parser.add_argument("--checkpoint", default=DEFAULT_CHECKPOINT)
    parser.add_argument("--device", default=None)
    parser.add_argument("--cap", type=int, default=2500)
    parser.add_argument("--search-k", type=int, default=20)
    parser.add_argument("--search-bases", type=int, default=16)
    parser.add_argument("--decode-bases", type=int, default=12)
    parser.add_argument("--textbook-max", type=int, default=250)
    parser.add_argument("--hard-negatives", type=int, default=250)
    parser.add_argument("--seed", type=int, default=17)
    parser.add_argument(
        "--stages",
        nargs="+",
        choices=("board", "themes", "decode"),
        default=["board", "themes", "decode"],
    )
    parser.add_argument("--reuse-board-pool", action="store_true")
    return parser.parse_args()


def _normalize_rows(vectors: np.ndarray) -> np.ndarray:
    values = np.asarray(vectors, dtype=np.float32)
    norms = np.linalg.norm(values, axis=1, keepdims=True)
    return values / np.maximum(norms, 1e-12)


def _normalize_vector(vector: np.ndarray) -> np.ndarray:
    values = np.asarray(vector, dtype=np.float32).ravel()
    norm = float(np.linalg.norm(values))
    if norm <= 1e-12:
        raise ValueError("cannot normalize a zero vector")
    return values / norm


def _motif_channel_map(schema: MotifSchema) -> dict[str, list[int]]:
    mapping: dict[str, list[int]] = {}
    for index, channel in enumerate(schema.channels):
        mapping.setdefault(channel.motif_id, []).append(index)
    return mapping


def _feature_index(schema: MotifSchema) -> dict[str, int]:
    return {channel.name: index for index, channel in enumerate(schema.channels)}


def _derive_strata(
    features: np.ndarray,
    source: np.ndarray,
    feature_index: dict[str, int],
) -> list[tuple[int, int, int]]:
    pieces = features[:, feature_index[STRATA_CHANNELS[0]]]
    balance = features[:, feature_index[STRATA_CHANNELS[1]]]
    piece_bin = np.digitize(pieces, [10.0, 20.0])
    balance_bin = np.where(balance < -3.0, 0, np.where(balance > 3.0, 2, 1))
    return [
        (int(src), int(pb), int(bb))
        for src, pb, bb in zip(
            source.tolist(), piece_bin.tolist(), balance_bin.tolist()
        )
    ]


def _hash_split(keys: np.ndarray, *, val_fraction: float = 0.2) -> np.ndarray:
    threshold = float(val_fraction) * float(1 << 64)
    mask = np.zeros(keys.shape[0], dtype=bool)
    for index in range(keys.shape[0]):
        digest = hashlib.sha1(keys[index].tobytes()).digest()
        value = int.from_bytes(digest[:8], "big")
        mask[index] = value < threshold
    return mask


def _load_puzzle_segments(
    args: argparse.Namespace,
) -> tuple[list[np.ndarray], list[str]]:
    paths = sorted(Path(args.puzzle_data).glob("*.parquet"))[:15]
    segments: list[np.ndarray] = []
    ids: list[str] = []
    seen: set[bytes] = set()
    for path in paths:
        table = pq.read_table(path, columns=["puzzle_id", "packed"]).slice(0, 1000)
        packed = table.column("packed")
        puzzle_ids = table.column("puzzle_id").to_pylist()
        for row in range(table.num_rows):
            parts = split_stream(np.asarray(packed[row].as_py(), dtype=np.int16))
            if not parts:
                continue
            segment = parts[0]
            key = segment.tobytes()
            if key in seen:
                continue
            seen.add(key)
            segments.append(segment)
            ids.append(str(puzzle_ids[row]))
    return segments, ids


def _load_db_keys(args: argparse.Namespace, expected: int) -> np.ndarray:
    store = open_position_store(Path(args.db_index), dim=64, dtype="float16")
    table = getattr(store, "table", None)
    if table is None:
        raise RuntimeError("DB store does not expose a Lance table")
    total = int(store.count())
    sample_size = min(30000, total)
    rng = np.random.default_rng(args.seed + 101)
    offsets = rng.choice(total, size=sample_size, replace=False)
    offsets.sort()
    keys: list[bytes] = []
    for start in range(0, offsets.size, 1024):
        chunk = offsets[start : start + 1024].tolist()
        rows = table.take_offsets(chunk).select(["packed_position"]).to_list()
        keys.extend(bytes(row["packed_position"]) for row in rows)
    store.close()
    if len(keys) != expected:
        raise ValueError(
            f"DB key count {len(keys)} does not match cached rows {expected}"
        )
    return np.stack([np.frombuffer(key, dtype=np.uint8) for key in keys])


def build_board_eval_pool(args: argparse.Namespace) -> dict[str, Any]:
    cache_path = Path(args.output_dir) / BOARD_POOL_CACHE
    manifest_path = Path(args.output_dir) / BOARD_POOL_MANIFEST
    if args.reuse_board_pool and cache_path.exists() and manifest_path.exists():
        data = np.load(cache_path)
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        print(
            f"reused {cache_path} ({data['keys'].shape[0]} deduplicated boards)",
            flush=True,
        )
        return {
            "keys": data["keys"],
            "vectors": data["vectors"],
            "features": data["features"],
            "source": data["source"],
            "manifest": manifest,
        }

    cache = np.load(args.puzzle_cache, allow_pickle=True)
    puzzle_vectors = _normalize_rows(cache["raw_embeddings"])
    puzzle_features = np.load(args.puzzle_features).astype(np.float32)
    segments, ids = _load_puzzle_segments(args)
    expected_ids = [str(item) for item in cache["puzzle_id"].tolist()]
    if ids != expected_ids:
        raise ValueError("loaded puzzle segments do not match cached puzzle ids")
    puzzle_keys = np.stack(
        [
            np.frombuffer(encode_position(segment), dtype=np.uint8)
            for segment in segments
        ]
    )

    db_cache = np.load(args.board_db_pool)
    db_vectors = np.asarray(db_cache["vectors"], dtype=np.float32)
    db_features = np.asarray(db_cache["features"], dtype=np.float32)
    db_keys = _load_db_keys(args, db_vectors.shape[0])

    all_keys = np.concatenate([puzzle_keys, db_keys], axis=0)
    all_vectors = np.concatenate([puzzle_vectors, db_vectors], axis=0)
    all_features = np.concatenate([puzzle_features, db_features], axis=0)
    all_source = np.concatenate(
        [
            np.zeros(puzzle_keys.shape[0], dtype=np.int8),
            np.ones(db_keys.shape[0], dtype=np.int8),
        ]
    )
    seen: set[bytes] = set()
    keep: list[int] = []
    duplicate_sources: Counter[int] = Counter()
    for index in range(all_keys.shape[0]):
        key = all_keys[index].tobytes()
        if key in seen:
            duplicate_sources[int(all_source[index])] += 1
            continue
        seen.add(key)
        keep.append(index)
    keep_indices = np.asarray(keep, dtype=np.int64)
    keys = all_keys[keep_indices]
    vectors = all_vectors[keep_indices]
    features = all_features[keep_indices]
    source = all_source[keep_indices]
    manifest = {
        "puzzle_rows_raw": int(puzzle_keys.shape[0]),
        "db_rows_raw": int(db_keys.shape[0]),
        "unique_rows": int(keys.shape[0]),
        "duplicates_removed_puzzle": int(duplicate_sources.get(0, 0)),
        "duplicates_removed_db": int(duplicate_sources.get(1, 0)),
        "source_puzzle": int((source == 0).sum()),
        "source_db": int((source == 1).sum()),
    }
    puzzle_key_set = {key.tobytes() for key in puzzle_keys}
    manifest["db_boards_also_in_puzzle_pool"] = int(
        sum(1 for key in db_keys if key.tobytes() in puzzle_key_set)
    )
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        cache_path,
        keys=keys,
        vectors=vectors,
        features=features,
        source=source,
    )
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(
        f"built board eval pool: {keys.shape[0]} unique boards from "
        f"{puzzle_keys.shape[0]} puzzle + {db_keys.shape[0]} DB rows "
        f"({manifest['db_boards_also_in_puzzle_pool']} cross-source overlaps)",
        flush=True,
    )
    return {
        "keys": keys,
        "vectors": vectors,
        "features": features,
        "source": source,
        "manifest": manifest,
    }


def _search_delta_for_bases(
    bases: np.ndarray,
    direction: np.ndarray,
    pool_units: np.ndarray,
    pool_labels: np.ndarray,
    *,
    k: int,
) -> tuple[float, float, float]:
    rates = []
    for magnitude in (-1.0, 0.0, 1.0):
        steered = _normalize_rows(bases + magnitude * direction[None, :])
        similarities = steered @ pool_units.T
        top = np.argpartition(-similarities, k - 1, axis=1)[:, :k]
        hits = pool_labels[top]
        if pool_labels.ndim == 1:
            rates.append(float(hits.mean()))
        else:
            rates.append(float(hits.mean(axis=0)))
    neg, zero, pos = rates
    return pos, zero, pos - zero


def evaluate_board(
    args: argparse.Namespace, rows: list[SteeringVectorRow]
) -> dict[str, Any]:
    started = time.perf_counter()
    schema = MotifSchema.default()
    mapping = _motif_channel_map(schema)
    feature_index = _feature_index(schema)
    pool = build_board_eval_pool(args)
    units = _normalize_rows(pool["vectors"])
    features = pool["features"]
    source = pool["source"]
    val_mask = _hash_split(pool["keys"], val_fraction=0.2)
    train_indices = np.flatnonzero(~val_mask)
    val_indices = np.flatnonzero(val_mask)
    strata = _derive_strata(features, source, feature_index)

    board_rows = sorted(
        [
            row
            for row in rows
            if row.kind == "board_motif" and row.code.startswith("board:")
        ],
        key=lambda row: row.code,
    )
    codes = [row.code for row in board_rows]
    motif_ids = [code.split(":", 1)[1] for code in codes]
    active_labels = np.stack(
        [
            (features[:, mapping[motif_id]].sum(axis=1) > 0).astype(np.int8)
            for motif_id in motif_ids
        ],
        axis=1,
    )
    print(
        f"hardened board pool: {units.shape[0]} unique, "
        f"{train_indices.size} train / {val_indices.size} val, "
        f"{len(codes)} target motifs",
        flush=True,
    )
    enrichment = np.zeros((len(codes), 3, len(codes)), dtype=np.float32)
    metrics: list[dict[str, Any]] = []
    rng = np.random.default_rng(args.seed + 501)
    val_units = units[val_indices]
    val_labels = active_labels[val_indices]
    for index, (row, motif_id) in enumerate(zip(board_rows, motif_ids)):
        labels = active_labels[:, index]
        pos_train = train_indices[labels[train_indices] == 1]
        neg_train = train_indices[labels[train_indices] == 0]
        if pos_train.size == 0 or neg_train.size == 0:
            continue
        pos_sel, neg_sel = sample_balanced_matched(
            pos_train,
            neg_train,
            [strata[int(i)] for i in pos_train],
            [strata[int(i)] for i in neg_train],
            args.cap,
            rng,
        )
        train_x = np.vstack([units[pos_sel], units[neg_sel]])
        train_y = np.concatenate(
            [
                np.ones(pos_sel.size, dtype=np.int8),
                np.zeros(neg_sel.size, dtype=np.int8),
            ]
        )
        direction, intercept = fit_logistic_steering_vector(train_x, train_y, c=1.0)
        val_y = active_labels[val_indices, index].astype(np.int8)
        scores = val_units @ direction + intercept
        neg_val = np.flatnonzero(val_y == 0)
        bases_count = min(args.search_bases, neg_val.size)
        base_indices = rng.choice(neg_val, size=bases_count, replace=False)
        bases = val_units[base_indices]
        for mag_index, magnitude in enumerate((-1.0, 0.0, 1.0)):
            steered = _normalize_rows(bases + magnitude * direction[None, :])
            similarities = steered @ val_units.T
            top = np.argpartition(-similarities, args.search_k - 1, axis=1)[
                :, : args.search_k
            ]
            enrichment[index, mag_index] = val_labels[top].mean(axis=(0, 1))
        diag_pos = float(enrichment[index, 2, index])
        diag_zero = float(enrichment[index, 1, index])
        diag_neg = float(enrichment[index, 0, index])
        offdiag_pos = float(
            (enrichment[index, 2].sum() - diag_pos) / max(1, len(codes) - 1)
        )
        offdiag_zero = float(
            (enrichment[index, 1].sum() - diag_zero) / max(1, len(codes) - 1)
        )
        offdiag_neg = float(
            (enrichment[index, 0].sum() - diag_neg) / max(1, len(codes) - 1)
        )
        metrics.append(
            {
                "code": row.code,
                "motif_id": motif_id,
                "val_auroc": float(roc_auc_score(val_y, scores)),
                "val_ap": float(average_precision_score(val_y, scores)),
                "n_train_pos": int(pos_sel.size),
                "n_train_neg": int(neg_sel.size),
                "val_pos": int(val_y.sum()),
                "val_neg": int(val_y.size - val_y.sum()),
                "diag_pos": diag_pos,
                "diag_zero": diag_zero,
                "diag_neg": diag_neg,
                "diag_delta_pos": diag_pos - diag_zero,
                "diag_delta_neg": diag_neg - diag_zero,
                "offdiag_pos": offdiag_pos,
                "offdiag_zero": offdiag_zero,
                "offdiag_neg": offdiag_neg,
                "offdiag_delta_pos": offdiag_pos - offdiag_zero,
                "offdiag_delta_neg": offdiag_neg - offdiag_zero,
                "specificity_delta_pos": (diag_pos - diag_zero)
                - (offdiag_pos - offdiag_zero),
                "baseline_val_prevalence": float(val_y.mean()),
            }
        )
        if (index + 1) % 25 == 0:
            print(
                f"hardened board eval {index + 1}/{len(codes)} "
                f"({time.perf_counter() - started:.1f}s)",
                flush=True,
            )

    summary_rows = [row for row in metrics if "val_auroc" in row]
    summary = {
        "pool": pool["manifest"],
        "split": "sha1(packed_position) 80/20 holdout (deduplicated)",
        "n_motifs": len(summary_rows),
        "val_auroc_mean": float(np.mean([row["val_auroc"] for row in summary_rows])),
        "val_auroc_median": float(
            np.median([row["val_auroc"] for row in summary_rows])
        ),
        "val_ap_mean": float(np.mean([row["val_ap"] for row in summary_rows])),
        "val_ap_median": float(np.median([row["val_ap"] for row in summary_rows])),
        "diag_pos_mean": float(np.mean([row["diag_pos"] for row in summary_rows])),
        "diag_zero_mean": float(np.mean([row["diag_zero"] for row in summary_rows])),
        "diag_neg_mean": float(np.mean([row["diag_neg"] for row in summary_rows])),
        "diag_delta_pos_mean": float(
            np.mean([row["diag_delta_pos"] for row in summary_rows])
        ),
        "diag_delta_neg_mean": float(
            np.mean([row["diag_delta_neg"] for row in summary_rows])
        ),
        "offdiag_pos_mean": float(
            np.mean([row["offdiag_pos"] for row in summary_rows])
        ),
        "offdiag_zero_mean": float(
            np.mean([row["offdiag_zero"] for row in summary_rows])
        ),
        "offdiag_delta_pos_mean": float(
            np.mean([row["offdiag_delta_pos"] for row in summary_rows])
        ),
        "specificity_delta_pos_mean": float(
            np.mean([row["specificity_delta_pos"] for row in summary_rows])
        ),
        "n_motifs_positive_diag_delta": int(
            sum(row["diag_delta_pos"] > 0 for row in summary_rows)
        ),
    }
    np.savez_compressed(
        Path(args.output_dir) / "board_search_matrix.npz",
        enrichment=enrichment,
        codes=np.asarray(codes),
        metrics_codes=np.asarray([row["code"] for row in summary_rows]),
        magnitudes=np.asarray([-1.0, 0.0, 1.0]),
    )
    print(
        f"hardened board eval done: AUROC {summary['val_auroc_mean']:.3f}, "
        f"diag delta {summary['diag_delta_pos_mean']:+.3f}, "
        f"offdiag delta {summary['offdiag_delta_pos_mean']:+.3f}",
        flush=True,
    )
    return {
        "manifest": pool["manifest"],
        "pool": pool,
        "units": units,
        "active_labels": active_labels,
        "codes": codes,
        "motif_ids": motif_ids,
        "train_indices": train_indices,
        "val_indices": val_indices,
        "strata": strata,
        "summary": summary,
        "metrics": summary_rows,
    }


def _ablation_metrics(
    direction: np.ndarray,
    intercept: float,
    units: np.ndarray,
    labels: np.ndarray,
    val_indices: np.ndarray,
    val_bases: np.ndarray,
    *,
    k: int,
) -> dict[str, float]:
    val_y = labels[val_indices].astype(np.int8)
    val_units = units[val_indices]
    scores = val_units @ direction + intercept
    pos_rate, zero_rate, delta = _search_delta_for_bases(
        val_bases, direction, val_units, labels[val_indices], k=k
    )
    return {
        "val_auroc": float(roc_auc_score(val_y, scores)),
        "val_ap": float(average_precision_score(val_y, scores)),
        "search_pos": pos_rate,
        "search_zero": zero_rate,
        "search_delta": delta,
    }


def evaluate_textbook_ablation(
    args: argparse.Namespace,
    board_eval: dict[str, Any],
) -> dict[str, Any]:
    units = board_eval["units"]
    active_labels = board_eval["active_labels"]
    motif_ids = board_eval["motif_ids"]
    train_indices = board_eval["train_indices"]
    val_indices = board_eval["val_indices"]
    strata = board_eval["strata"]
    textbook = np.load(Path(args.output_dir) / "board_textbook_pool.npz")
    metrics: dict[str, Any] = {}
    rng = np.random.default_rng(args.seed + 601)
    for motif_id in TEXTBOOK_MOTIFS:
        if motif_id not in motif_ids:
            continue
        index = motif_ids.index(motif_id)
        labels = active_labels[:, index]
        pos_train = train_indices[labels[train_indices] == 1]
        neg_train = train_indices[labels[train_indices] == 0]
        if pos_train.size == 0 or neg_train.size == 0:
            continue
        val_neg = val_indices[labels[val_indices] == 0]
        base_indices = rng.choice(
            val_neg, size=min(args.search_bases, val_neg.size), replace=False
        )
        val_bases = units[base_indices]
        variants: dict[str, Any] = {}

        # real_only
        pos_sel, neg_sel = sample_balanced_matched(
            pos_train,
            neg_train,
            [strata[int(i)] for i in pos_train],
            [strata[int(i)] for i in neg_train],
            args.cap,
            rng,
        )
        x = np.vstack([units[pos_sel], units[neg_sel]])
        y = np.concatenate(
            [
                np.ones(pos_sel.size, dtype=np.int8),
                np.zeros(neg_sel.size, dtype=np.int8),
            ]
        )
        direction, intercept = fit_logistic_steering_vector(x, y, c=1.0)
        variants["real_only"] = {
            **_ablation_metrics(
                direction,
                intercept,
                units,
                labels,
                val_indices,
                val_bases,
                k=args.search_k,
            ),
            "n_pos": int(pos_sel.size),
            "n_neg": int(neg_sel.size),
        }

        tb_pos = textbook[f"pos_{motif_id}"]
        tb_neg = textbook[f"neg_{motif_id}"]
        take = min(args.textbook_max, tb_pos.shape[0], tb_neg.shape[0], args.cap)
        tb_pos_sel = tb_pos[:take]
        tb_neg_sel = tb_neg[:take]
        remaining = max(0, args.cap - take)
        real_pos, real_neg = sample_balanced_matched(
            pos_train,
            neg_train,
            [strata[int(i)] for i in pos_train],
            [strata[int(i)] for i in neg_train],
            remaining,
            rng,
        )
        x_tb = np.vstack([tb_pos_sel, units[real_pos], tb_neg_sel, units[real_neg]])
        y_tb = np.concatenate(
            [
                np.ones(take + real_pos.size, dtype=np.int8),
                np.zeros(take + real_neg.size, dtype=np.int8),
            ]
        )
        direction_tb, intercept_tb = fit_logistic_steering_vector(x_tb, y_tb, c=1.0)
        variants["real_plus_textbook"] = {
            **_ablation_metrics(
                direction_tb,
                intercept_tb,
                units,
                labels,
                val_indices,
                val_bases,
                k=args.search_k,
            ),
            "n_pos": int(take + real_pos.size),
            "n_neg": int(take + real_neg.size),
            "textbook_pos": int(take),
            "textbook_neg": int(take),
        }

        # Hard negatives: nearest opposite-label boards to the positive centroid.
        all_pos = np.vstack([tb_pos_sel, units[real_pos]])
        centroid = _normalize_vector(all_pos.mean(axis=0))
        hard_count = min(args.hard_negatives, real_neg.size)
        # Keep the class cap: replace the last hard_count regular real negatives.
        keep_real_neg = real_neg[: max(0, real_neg.size - hard_count)]
        available_mask = ~np.isin(neg_train, keep_real_neg)
        hard_pool_indices = neg_train[available_mask]
        hard_count = min(hard_count, hard_pool_indices.size)
        if hard_count > 0:
            hard_units = units[hard_pool_indices]
            order = np.argpartition(-(hard_units @ centroid), hard_count - 1)[
                :hard_count
            ]
            hard_units = hard_units[order]
        else:
            hard_units = np.zeros((0, units.shape[1]), dtype=np.float32)
        x_hard = np.vstack(
            [
                tb_pos_sel,
                units[real_pos],
                tb_neg_sel,
                units[keep_real_neg],
                hard_units,
            ]
        )
        y_hard = np.concatenate(
            [
                np.ones(take + real_pos.size, dtype=np.int8),
                np.zeros(
                    take + keep_real_neg.size + hard_units.shape[0], dtype=np.int8
                ),
            ]
        )
        direction_h, intercept_h = fit_logistic_steering_vector(x_hard, y_hard, c=1.0)
        variants["real_plus_textbook_plus_hard_negative"] = {
            **_ablation_metrics(
                direction_h,
                intercept_h,
                units,
                labels,
                val_indices,
                val_bases,
                k=args.search_k,
            ),
            "n_pos": int(take + real_pos.size),
            "n_neg": int(take + keep_real_neg.size + hard_units.shape[0]),
            "textbook_pos": int(take),
            "textbook_neg": int(take),
            "hard_negatives": int(hard_units.shape[0]),
        }
        metrics[motif_id] = variants
        print(f"ablation {motif_id}: {list(variants)}", flush=True)

    variant_means = {}
    for variant in (
        "real_only",
        "real_plus_textbook",
        "real_plus_textbook_plus_hard_negative",
    ):
        variant_means[variant] = {
            name: float(np.mean([result[variant][name] for result in metrics.values()]))
            for name in ("val_auroc", "val_ap", "search_delta")
        }
    return {"per_motif": metrics, "means": variant_means}


def evaluate_themes(
    args: argparse.Namespace, rows: list[SteeringVectorRow]
) -> dict[str, Any]:
    started = time.perf_counter()
    data = np.load(args.theme_pool, allow_pickle=True)
    raw_whole = _normalize_rows(data["raw_whole"])
    raw_second = _normalize_rows(data["raw_second"])
    labels = np.asarray(data["labels"], dtype=np.uint8)
    splits = np.asarray(data["splits"], dtype=np.int8)
    themes = [str(theme) for theme in data["themes"]]
    train_indices = np.flatnonzero(splits == 0)
    val_indices = np.flatnonzero(splits == 1)
    print(
        f"hardened theme pool: {labels.shape[0]} puzzles, "
        f"{train_indices.size} train / {val_indices.size} val, {len(themes)} themes",
        flush=True,
    )
    enrichment = {
        representation: np.zeros((len(themes), 3, len(themes)), dtype=np.float32)
        for representation in REPRESENTATIONS
    }
    per_theme: list[dict[str, Any]] = []
    val_labels = labels[val_indices]
    rng = np.random.default_rng(args.seed + 701)
    for theme_index, theme in enumerate(themes):
        target = labels[:, theme_index]
        pos_train = train_indices[target[train_indices] == 1]
        neg_train = train_indices[target[train_indices] == 0]
        if pos_train.size < 10 or neg_train.size < 10:
            continue
        pos_sel = sample_stratified(pos_train, [0] * pos_train.size, args.cap, rng)
        neg_sel = sample_stratified(neg_train, [0] * neg_train.size, args.cap, rng)
        val_y = labels[val_indices, theme_index].astype(np.int8)
        val_neg = np.flatnonzero(val_y == 0)
        bases_count = min(args.search_bases, val_neg.size)
        base_indices = rng.choice(val_neg, size=bases_count, replace=False)
        entry: dict[str, Any] = {
            "theme": theme,
            "n_train_pos": int(pos_sel.size),
            "n_train_neg": int(neg_sel.size),
            "val_pos": int(val_y.sum()),
            "val_neg": int(val_y.size - val_y.sum()),
        }
        for representation, source_units in (
            ("whole_sequence", raw_whole),
            ("single_position", raw_second),
        ):
            train_x = np.vstack([source_units[pos_sel], source_units[neg_sel]])
            train_y = np.concatenate(
                [
                    np.ones(pos_sel.size, dtype=np.int8),
                    np.zeros(neg_sel.size, dtype=np.int8),
                ]
            )
            direction, intercept = fit_logistic_steering_vector(train_x, train_y, c=1.0)
            val_units = source_units[val_indices]
            scores = val_units @ direction + intercept
            bases = val_units[base_indices]
            for mag_index, magnitude in enumerate((-1.0, 0.0, 1.0)):
                steered = _normalize_rows(bases + magnitude * direction[None, :])
                similarities = steered @ val_units.T
                top = np.argpartition(-similarities, args.search_k - 1, axis=1)[
                    :, : args.search_k
                ]
                enrichment[representation][theme_index, mag_index] = val_labels[
                    top
                ].mean(axis=(0, 1))
            diag_pos = float(enrichment[representation][theme_index, 2, theme_index])
            diag_zero = float(enrichment[representation][theme_index, 1, theme_index])
            diag_neg = float(enrichment[representation][theme_index, 0, theme_index])
            offdiag_pos = float(
                (enrichment[representation][theme_index, 2].sum() - diag_pos)
                / max(1, len(themes) - 1)
            )
            offdiag_zero = float(
                (enrichment[representation][theme_index, 1].sum() - diag_zero)
                / max(1, len(themes) - 1)
            )
            offdiag_neg = float(
                (enrichment[representation][theme_index, 0].sum() - diag_neg)
                / max(1, len(themes) - 1)
            )
            entry[representation] = {
                "val_auroc": float(roc_auc_score(val_y, scores)),
                "val_ap": float(average_precision_score(val_y, scores)),
                "diag_pos": diag_pos,
                "diag_zero": diag_zero,
                "diag_neg": diag_neg,
                "diag_delta_pos": diag_pos - diag_zero,
                "diag_delta_neg": diag_neg - diag_zero,
                "offdiag_pos": offdiag_pos,
                "offdiag_zero": offdiag_zero,
                "offdiag_neg": offdiag_neg,
                "offdiag_delta_pos": offdiag_pos - offdiag_zero,
                "offdiag_delta_neg": offdiag_neg - offdiag_zero,
                "specificity_delta_pos": (diag_pos - diag_zero)
                - (offdiag_pos - offdiag_zero),
            }
        per_theme.append(entry)
        if (theme_index + 1) % 20 == 0:
            print(
                f"hardened theme eval {theme_index + 1}/{len(themes)} "
                f"({time.perf_counter() - started:.1f}s)",
                flush=True,
            )

    summary: dict[str, Any] = {"n_themes": len(per_theme)}
    for representation in REPRESENTATIONS:
        subset = [entry[representation] for entry in per_theme]
        summary[representation] = {
            "val_auroc_mean": float(np.mean([row["val_auroc"] for row in subset])),
            "val_auroc_median": float(np.median([row["val_auroc"] for row in subset])),
            "val_ap_mean": float(np.mean([row["val_ap"] for row in subset])),
            "val_ap_median": float(np.median([row["val_ap"] for row in subset])),
            "diag_pos_mean": float(np.mean([row["diag_pos"] for row in subset])),
            "diag_zero_mean": float(np.mean([row["diag_zero"] for row in subset])),
            "diag_neg_mean": float(np.mean([row["diag_neg"] for row in subset])),
            "diag_delta_pos_mean": float(
                np.mean([row["diag_delta_pos"] for row in subset])
            ),
            "diag_delta_neg_mean": float(
                np.mean([row["diag_delta_neg"] for row in subset])
            ),
            "offdiag_pos_mean": float(np.mean([row["offdiag_pos"] for row in subset])),
            "offdiag_zero_mean": float(
                np.mean([row["offdiag_zero"] for row in subset])
            ),
            "offdiag_delta_pos_mean": float(
                np.mean([row["offdiag_delta_pos"] for row in subset])
            ),
            "specificity_delta_pos_mean": float(
                np.mean([row["specificity_delta_pos"] for row in subset])
            ),
            "n_themes_positive_diag_delta": int(
                sum(row["diag_delta_pos"] > 0 for row in subset)
            ),
        }
    paired = {}
    for metric in ("val_auroc", "val_ap", "diag_delta_pos"):
        whole = np.asarray(
            [entry["whole_sequence"][metric] for entry in per_theme], dtype=np.float64
        )
        single = np.asarray(
            [entry["single_position"][metric] for entry in per_theme], dtype=np.float64
        )
        diff = whole - single
        paired[metric] = {
            "whole_minus_single_mean": float(diff.mean()),
            "whole_minus_single_median": float(np.median(diff)),
            "whole_wins": int((diff > 0).sum()),
            "n": int(diff.size),
        }
    summary["paired_whole_minus_single"] = paired
    np.savez_compressed(
        Path(args.output_dir) / "theme_search_matrix.npz",
        enrichment_whole=enrichment["whole_sequence"],
        enrichment_single=enrichment["single_position"],
        themes=np.asarray(themes),
        magnitudes=np.asarray([-1.0, 0.0, 1.0]),
    )
    print(
        f"hardened theme eval done: whole AUROC "
        f"{summary['whole_sequence']['val_auroc_mean']:.3f}, "
        f"diag delta {summary['whole_sequence']['diag_delta_pos_mean']:+.3f}, "
        f"offdiag delta {summary['whole_sequence']['offdiag_delta_pos_mean']:+.3f}",
        flush=True,
    )
    return {"summary": summary, "per_theme": per_theme}


def _board_presence(
    boards: list,
    schema: MotifSchema,
    columns: list[int],
) -> tuple[float, float]:
    presence = 0.0
    valid = 0.0
    for board in boards:
        valid += float(board.is_valid())
        try:
            features = extract_features(board, schema)
        except ValueError:
            continue
        presence += float(features[columns].sum() > 0.0)
    count = max(1, len(boards))
    return presence / count, valid / count


def evaluate_decode(args: argparse.Namespace) -> dict[str, Any]:
    started = time.perf_counter()
    schema = MotifSchema.default()
    mapping = _motif_channel_map(schema)
    cache = np.load(args.puzzle_cache, allow_pickle=True)
    raw = np.asarray(cache["raw_embeddings"], dtype=np.float32)
    splits = np.asarray(cache["split"], dtype=np.int8)
    features = np.load(args.puzzle_features).astype(np.float32)
    units = _normalize_rows(raw)
    train_indices = np.flatnonzero(splits == 0)
    val_indices = np.flatnonzero(splits == 1)
    backend = CheckpointInterpolationBackend(args.checkpoint, device=args.device)
    rng = np.random.default_rng(args.seed + 801)
    magnitudes = (-1.0, -0.5, 0.5, 1.0)
    results: list[dict[str, Any]] = []
    for motif_id in DECODE_MOTIFS:
        if motif_id not in mapping:
            continue
        columns = mapping[motif_id]
        labels = (features[:, columns].sum(axis=1) > 0).astype(np.int8)
        pos_train = train_indices[labels[train_indices] == 1]
        neg_train = train_indices[labels[train_indices] == 0]
        if pos_train.size < 10 or neg_train.size < 10:
            continue
        pos = sample_stratified(pos_train, [0] * pos_train.size, args.cap, rng)
        neg = sample_stratified(neg_train, [0] * neg_train.size, args.cap, rng)
        direction, _ = fit_logistic_steering_vector(
            np.vstack([units[pos], units[neg]]),
            np.concatenate(
                [np.ones(pos.size, dtype=np.int8), np.zeros(neg.size, dtype=np.int8)]
            ),
            c=1.0,
        )
        val_neg = val_indices[labels[val_indices] == 0]
        base_indices = rng.choice(
            val_neg, size=min(args.decode_bases, val_neg.size), replace=False
        )
        raw_base = raw[base_indices]
        norms = np.linalg.norm(raw_base, axis=1, keepdims=True)
        base_boards = backend.decode_latents(raw_base)
        baseline_target, baseline_valid = _board_presence(base_boards, schema, columns)
        row: dict[str, Any] = {
            "motif_id": motif_id,
            "n_train_pos": int(pos.size),
            "n_train_neg": int(neg.size),
            "baseline_target": baseline_target,
            "baseline_valid": baseline_valid,
            "magnitudes": {},
        }
        for magnitude in magnitudes:
            steered_unit = _normalize_rows(units[base_indices] + magnitude * direction)
            steered_raw = (steered_unit * norms).astype(np.float32)
            boards = backend.decode_latents(steered_raw)
            target, valid = _board_presence(boards, schema, columns)
            row["magnitudes"][f"{magnitude:+.1f}"] = {
                "target_rate": target,
                "target_delta": target - baseline_target,
                "valid_rate": valid,
                "valid_delta": valid - baseline_valid,
            }
        results.append(row)
        print(
            f"decode steering {motif_id}: baseline {baseline_target:.3f}, "
            f"+1 {row['magnitudes']['+1.0']['target_delta']:+.3f}",
            flush=True,
        )
    summary = {}
    for label in ("-1.0", "-0.5", "+0.5", "+1.0"):
        summary[label] = {
            "target_delta_mean": float(
                np.mean([row["magnitudes"][label]["target_delta"] for row in results])
            ),
            "valid_rate_mean": float(
                np.mean([row["magnitudes"][label]["valid_rate"] for row in results])
            ),
            "valid_delta_mean": float(
                np.mean([row["magnitudes"][label]["valid_delta"] for row in results])
            ),
        }
    print(
        f"decode steering done in {time.perf_counter() - started:.1f}s; "
        f"mean +1 target delta {summary['+1.0']['target_delta_mean']:+.3f}, "
        f"valid {summary['+1.0']['valid_rate_mean']:.3f}",
        flush=True,
    )
    return {
        "protocol": {
            "motifs": [row["motif_id"] for row in results],
            "decode_bases": args.decode_bases,
            "magnitudes": list(magnitudes),
        },
        "summary": summary,
        "per_motif": results,
    }


def main() -> int:
    args = parse_args()
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    rows = read_steering_rows(Path(args.steering_dir))
    report: dict[str, Any] = {}
    report_path = output_dir / "proposed_eval.json"
    if report_path.exists():
        report = json.loads(report_path.read_text(encoding="utf-8"))
    if "board" in args.stages:
        board_eval = evaluate_board(args, rows)
        report["board"] = board_eval["summary"]
        report["board_per_motif"] = board_eval["metrics"]
        report["textbook_and_hard_negative_ablation"] = evaluate_textbook_ablation(
            args, board_eval
        )
    if "themes" in args.stages:
        themes = evaluate_themes(args, rows)
        report["themes"] = themes["summary"]
        report["themes_per_theme"] = themes["per_theme"]
    if "decode" in args.stages:
        report["decode_steering"] = evaluate_decode(args)
    report["generated_at"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    report["steering_dir"] = str(args.steering_dir)
    report_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"wrote {report_path}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
