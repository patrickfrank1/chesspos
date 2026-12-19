"""Compare data-derived, synthetic-textbook and corrupted-pair motif vectors.

Builds concept vectors for a small representative set of motifs using:

* textbook positions: generated positive/negative chess boards verified with
  the reference motif extractor (fork, knight fork, pin, bishop pair, isolated
  pawn), then mean-difference and paired-difference vectors
* corrupted positions: each real positive board is minimally mutated until the
  motif disappears while keeping the board valid; vector = mean(pos - corrupt)
* existing data-derived vectors loaded from motif_vectors.py output
  (mean-difference, paired nearest negative, whitened, logistic)

Then evaluates held-out classification, search steering and decoder steering
on the same validation split and comparable base boards.

    PYTHONPATH=. uv run python scripts/analysis/motif_vector_synthetics.py \
        --output-dir data/eval/motif_vectors
"""

from __future__ import annotations

import argparse
import json
import time
from functools import partial
from pathlib import Path
from typing import Callable

import chess
import numpy as np
import pyarrow.parquet as pq

from motif_vectors import (
    board_motif_presence,
    build_motif_targets,
    motif_channels,
    normalize_rows,
    normalize_vector,
)
from src.app.embedding_interpolation.backend import CheckpointInterpolationBackend
from src.dataset.motifs import MotifSchema, extract_features
from src.dataset.puzzle_variants import split_stream
from src.dataset.token_stream import TokenStreamEncoder

DEFAULT_DATA_DIR = Path("data/processed/puzzles")
DEFAULT_CACHE = Path("data/eval/concept_vectors/cache.npz")
DEFAULT_FEATURES = Path("data/eval/concept_vectors/motif_features_f32.npy")
DEFAULT_OUTPUT_DIR = Path("data/eval/motif_vectors")
DEFAULT_CHECKPOINT = Path("data/models/foundation_64d_allmotifs/best_step16000.pt")

SYNTH_MOTIFS = ("TAC-14", "ACT-14", "LIN-18", "MAT-06", "PAW-02")
MAIN_METHODS = (
    "mean_difference",
    "paired_nearest_negative",
    "whitened_difference",
    "logistic",
)
KNIGHT_DELTAS = (
    (1, 2),
    (2, 1),
    (2, -1),
    (1, -2),
    (-1, -2),
    (-2, -1),
    (-2, 1),
    (-1, 2),
)
DIRECTIONS = ((1, 0), (-1, 0), (0, 1), (0, -1), (1, 1), (1, -1), (-1, 1), (-1, -1))


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", default=str(DEFAULT_DATA_DIR))
    parser.add_argument("--cache", default=str(DEFAULT_CACHE))
    parser.add_argument("--features", default=str(DEFAULT_FEATURES))
    parser.add_argument("--output-dir", default=str(DEFAULT_OUTPUT_DIR))
    parser.add_argument("--checkpoint", default=str(DEFAULT_CHECKPOINT))
    parser.add_argument("--device", default=None)
    parser.add_argument("--shards", type=int, default=15)
    parser.add_argument("--per-shard", type=int, default=1000)
    parser.add_argument("--n-synth", type=int, default=160)
    parser.add_argument("--corrupt-samples", type=int, default=120)
    parser.add_argument("--search-bases", type=int, default=16)
    parser.add_argument("--decode-bases", type=int, default=12)
    parser.add_argument("--seed", type=int, default=17)
    return parser.parse_args()


def empty_board(pieces: list[tuple[int, chess.Piece]]) -> chess.Board:
    board = chess.Board(None)
    board.clear()
    board.turn = chess.WHITE
    board.castling_rights = 0
    board.ep_square = None
    for square, piece in pieces:
        board.set_piece_at(square, piece)
    board.clear_stack()
    return board


def occupied(pieces: list[tuple[int, chess.Piece]]) -> set[int]:
    return {square for square, _ in pieces}


def pick_free_square(
    rng: np.random.Generator,
    used: set[int],
    *,
    max_rank: int = 7,
    min_rank: int = 0,
) -> int | None:
    candidates = [
        square
        for square in range(64)
        if square not in used and min_rank <= chess.square_rank(square) <= max_rank
    ]
    if not candidates:
        return None
    return int(candidates[int(rng.integers(0, len(candidates)))])


def knight_squares(square: int) -> list[int]:
    file = chess.square_file(square)
    rank = chess.square_rank(square)
    result = []
    for df, dr in KNIGHT_DELTAS:
        f, r = file + df, rank + dr
        if 0 <= f < 8 and 0 <= r < 8:
            result.append(chess.square(f, r))
    return result


def board_has_target(
    board: chess.Board,
    schema: MotifSchema,
    columns: list[int],
) -> bool:
    if not board.is_valid():
        return False
    return bool(extract_features(board, schema)[columns].sum() > 0.0)


def generate_pair(
    rng: np.random.Generator,
    schema: MotifSchema,
    columns: list[int],
    positive_builder: Callable[
        [np.random.Generator], list[tuple[int, chess.Piece]] | None
    ],
    negative_builder: Callable[
        [np.random.Generator, list[tuple[int, chess.Piece]]],
        list[tuple[int, chess.Piece]] | None,
    ],
    attempts: int = 200,
) -> tuple[chess.Board, chess.Board] | None:
    for _ in range(attempts):
        pieces = positive_builder(rng)
        if pieces is None:
            continue
        positive = empty_board(pieces)
        if not board_has_target(positive, schema, columns):
            continue
        negative_pieces = negative_builder(rng, pieces)
        if negative_pieces is None:
            continue
        negative = empty_board(negative_pieces)
        if not negative.is_valid() or board_has_target(negative, schema, columns):
            continue
        return positive, negative
    return None


def generate_fork_pair(
    rng: np.random.Generator,
    schema: MotifSchema,
    columns: list[int],
    *,
    knight_only: bool,
) -> tuple[chess.Board, chess.Board] | None:
    def positive_builder(gen: np.random.Generator):
        knight_sq = int(gen.integers(0, 64))
        targets = knight_squares(knight_sq)
        if len(targets) < 2:
            return None
        chosen = gen.choice(targets, size=2, replace=False).tolist()
        piece_types = [chess.ROOK, chess.QUEEN, chess.BISHOP, chess.KNIGHT]
        first_type = int(piece_types[int(gen.integers(0, len(piece_types)))])
        second_type = int(piece_types[int(gen.integers(0, len(piece_types)))])
        pieces = [
            (knight_sq, chess.Piece(chess.KNIGHT, chess.WHITE)),
            (int(chosen[0]), chess.Piece(first_type, chess.BLACK)),
            (int(chosen[1]), chess.Piece(second_type, chess.BLACK)),
        ]
        used = occupied(pieces)
        white_king = pick_free_square(gen, used)
        if white_king is None:
            return None
        used.add(white_king)
        pieces.append((white_king, chess.Piece(chess.KING, chess.WHITE)))
        black_king = pick_free_square(gen, used)
        if black_king is None:
            return None
        pieces.append((black_king, chess.Piece(chess.KING, chess.BLACK)))
        return pieces

    def negative_builder(
        gen: np.random.Generator, pieces: list[tuple[int, chess.Piece]]
    ):
        inventory = [piece for _, piece in pieces]
        used: set[int] = set()
        negative_pieces = []
        for piece in inventory:
            square = pick_free_square(
                gen,
                used,
                min_rank=0,
                max_rank=7,
            )
            if square is None:
                return None
            used.add(square)
            negative_pieces.append((square, piece))
        return negative_pieces

    # Use distinct target columns for knight fork vs any fork.
    del knight_only
    return generate_pair(rng, schema, columns, positive_builder, negative_builder)


def generate_pin_pair(
    rng: np.random.Generator,
    schema: MotifSchema,
    columns: list[int],
) -> tuple[chess.Board, chess.Board] | None:
    def positive_builder(gen: np.random.Generator):
        king_sq = int(gen.integers(0, 64))
        df, dr = DIRECTIONS[int(gen.integers(0, len(DIRECTIONS)))]
        file = chess.square_file(king_sq) + df
        rank = chess.square_rank(king_sq) + dr
        if not (0 <= file < 8 and 0 <= rank < 8):
            return None
        pinned_sq = chess.square(file, rank)
        slider_file, slider_rank = file + df, rank + dr
        if not (0 <= slider_file < 8 and 0 <= slider_rank < 8):
            return None
        slider_sq = chess.square(slider_file, slider_rank)
        slider_type = chess.ROOK if df == 0 or dr == 0 else chess.BISHOP
        if gen.random() < 0.25:
            slider_type = chess.QUEEN
        pinned_type = int(
            [chess.KNIGHT, chess.BISHOP, chess.ROOK][int(gen.integers(0, 3))]
        )
        pieces = [
            (king_sq, chess.Piece(chess.KING, chess.BLACK)),
            (pinned_sq, chess.Piece(pinned_type, chess.BLACK)),
            (slider_sq, chess.Piece(slider_type, chess.WHITE)),
        ]
        used = occupied(pieces)
        white_king = pick_free_square(gen, used)
        if white_king is None:
            return None
        pieces.append((white_king, chess.Piece(chess.KING, chess.WHITE)))
        return pieces

    def negative_builder(
        gen: np.random.Generator, pieces: list[tuple[int, chess.Piece]]
    ):
        inventory = [piece for _, piece in pieces]
        used: set[int] = set()
        result = []
        for piece in inventory:
            square = pick_free_square(gen, used)
            if square is None:
                return None
            used.add(square)
            result.append((square, piece))
        return result

    return generate_pair(rng, schema, columns, positive_builder, negative_builder)


def generate_bishop_pair(
    rng: np.random.Generator,
    schema: MotifSchema,
    columns: list[int],
) -> tuple[chess.Board, chess.Board] | None:
    def build(gen: np.random.Generator, two_bishops: bool):
        pieces = [
            (int(gen.integers(0, 64)), chess.Piece(chess.KING, chess.WHITE)),
            (int(gen.integers(0, 64)), chess.Piece(chess.KING, chess.BLACK)),
        ]
        used = occupied(pieces)
        if len(used) < 2:
            return None
        first = pick_free_square(gen, used)
        if first is None:
            return None
        used.add(first)
        pieces.append((first, chess.Piece(chess.BISHOP, chess.WHITE)))
        if two_bishops:
            parity = (chess.square_file(first) + chess.square_rank(first)) % 2
            candidates = [
                square
                for square in range(64)
                if square not in used
                and (
                    (chess.square_file(square) + chess.square_rank(square)) % 2
                    == 1 - parity
                )
            ]
            if not candidates:
                return None
            second = int(candidates[int(gen.integers(0, len(candidates)))])
            pieces.append((second, chess.Piece(chess.BISHOP, chess.WHITE)))
        else:
            second = pick_free_square(gen, used)
            if second is None:
                return None
            pieces.append((second, chess.Piece(chess.KNIGHT, chess.WHITE)))
        return pieces

    def positive_builder(gen: np.random.Generator):
        return build(gen, two_bishops=True)

    def negative_builder(
        gen: np.random.Generator, pieces: list[tuple[int, chess.Piece]]
    ):
        del pieces
        return build(gen, two_bishops=False)

    return generate_pair(rng, schema, columns, positive_builder, negative_builder)


def generate_isolated_pawn_pair(
    rng: np.random.Generator,
    schema: MotifSchema,
    columns: list[int],
) -> tuple[chess.Board, chess.Board] | None:
    def build(gen: np.random.Generator, adjacent: bool):
        pieces = [
            (int(gen.integers(0, 64)), chess.Piece(chess.KING, chess.WHITE)),
            (int(gen.integers(0, 64)), chess.Piece(chess.KING, chess.BLACK)),
        ]
        used = occupied(pieces)
        if len(used) < 2:
            return None
        pawn_a = pick_free_square(gen, used, min_rank=1, max_rank=6)
        if pawn_a is None:
            return None
        used.add(pawn_a)
        file_a = chess.square_file(pawn_a)
        candidate_files = [
            file
            for file in range(8)
            if abs(file - file_a) == (1 if adjacent else 2)
            or (not adjacent and abs(file - file_a) >= 2)
        ]
        candidates = [
            chess.square(file, rank)
            for file in candidate_files
            for rank in range(1, 7)
            if chess.square(file, rank) not in used
        ]
        if not candidates:
            return None
        pawn_b = int(candidates[int(gen.integers(0, len(candidates)))])
        pieces.append((pawn_a, chess.Piece(chess.PAWN, chess.WHITE)))
        pieces.append((pawn_b, chess.Piece(chess.PAWN, chess.WHITE)))
        return pieces

    def positive_builder(gen: np.random.Generator):
        return build(gen, adjacent=False)

    def negative_builder(
        gen: np.random.Generator, pieces: list[tuple[int, chess.Piece]]
    ):
        del pieces
        return build(gen, adjacent=True)

    return generate_pair(rng, schema, columns, positive_builder, negative_builder)


def generate_textbook(
    motif_id: str,
    rng: np.random.Generator,
    schema: MotifSchema,
    mapping: dict[str, list[int]],
    n_pairs: int,
) -> tuple[list[chess.Board], list[chess.Board]]:
    columns = mapping[motif_id]
    if motif_id in ("TAC-14", "ACT-14"):
        builder: Callable[[], tuple[chess.Board, chess.Board] | None] = partial(
            generate_fork_pair,
            rng,
            schema,
            columns,
            knight_only=motif_id == "ACT-14",
        )
    elif motif_id == "LIN-18":
        builder = partial(generate_pin_pair, rng, schema, columns)
    elif motif_id == "MAT-06":
        builder = partial(generate_bishop_pair, rng, schema, columns)
    elif motif_id == "PAW-02":
        builder = partial(generate_isolated_pawn_pair, rng, schema, columns)
    else:
        raise ValueError(f"no textbook generator for {motif_id}")
    positives: list[chess.Board] = []
    negatives: list[chess.Board] = []
    while len(positives) < n_pairs:
        pair = builder()
        if pair is None:
            continue
        positives.append(pair[0])
        negatives.append(pair[1])
    return positives, negatives


def corrupted_board(
    board: chess.Board,
    schema: MotifSchema,
    columns: list[int],
    rng: np.random.Generator,
    attempts: int = 200,
) -> chess.Board | None:
    non_kings = [
        square
        for square, piece in board.piece_map().items()
        if piece.piece_type != chess.KING
    ]
    if not non_kings:
        return None
    for _ in range(attempts):
        candidate = board.copy(stack=False)
        candidate.ep_square = None
        kind = rng.random()
        if kind < 0.55:
            empty = [
                square for square in range(64) if candidate.piece_at(square) is None
            ]
            if not empty:
                continue
            source = int(non_kings[int(rng.integers(0, len(non_kings)))])
            piece = candidate.remove_piece_at(source)
            target = int(empty[int(rng.integers(0, len(empty)))])
            candidate.set_piece_at(target, piece)
        elif kind < 0.8:
            source = int(non_kings[int(rng.integers(0, len(non_kings)))])
            candidate.remove_piece_at(source)
        else:
            source = int(non_kings[int(rng.integers(0, len(non_kings)))])
            piece = candidate.remove_piece_at(source)
            choices = [
                value
                for value in (
                    chess.PAWN,
                    chess.KNIGHT,
                    chess.BISHOP,
                    chess.ROOK,
                    chess.QUEEN,
                )
                if value != piece.piece_type
            ]
            new_type = int(choices[int(rng.integers(0, len(choices)))])
            candidate.set_piece_at(source, chess.Piece(new_type, piece.color))
        if not candidate.is_valid():
            continue
        try:
            if extract_features(candidate, schema)[columns].sum() == 0.0:
                return candidate
        except ValueError:
            continue
    return None


def load_segments(
    args: argparse.Namespace, expected_ids: np.ndarray
) -> list[np.ndarray]:
    paths = sorted(Path(args.data_dir).glob("*.parquet"))[: args.shards]
    segments: list[np.ndarray] = []
    ids: list[str] = []
    seen: set[bytes] = set()
    for path in paths:
        table = pq.read_table(path, columns=["puzzle_id", "packed"]).slice(
            0, args.per_shard
        )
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
    if not np.array_equal(np.asarray(ids), expected_ids):
        raise SystemExit("segments do not match cached puzzle id order")
    return segments


def evaluate_methods(
    backend: CheckpointInterpolationBackend,
    schema: MotifSchema,
    presence_channels: list[list[int]],
    unit_val: np.ndarray,
    raw_val: np.ndarray,
    labels_val: np.ndarray,
    vectors_by_motif: dict[str, dict[str, np.ndarray]],
    motif_index_by_id: dict[str, int],
    rng: np.random.Generator,
    *,
    search_pool: np.ndarray,
    pool_labels: np.ndarray,
    search_bases: int,
    decode_bases: int,
    search_k: int = 20,
) -> dict[str, dict[str, dict[str, float]]]:
    from sklearn.metrics import average_precision_score, roc_auc_score

    results: dict[str, dict[str, dict[str, float]]] = {}
    for motif_id in vectors_by_motif:
        motif_index = motif_index_by_id[motif_id]
        target = labels_val[:, motif_index].astype(np.int8)
        negative_val = np.flatnonzero(target == 0)
        search_base_indices = rng.choice(
            negative_val, size=min(search_bases, negative_val.size), replace=False
        )
        decode_base_indices = rng.choice(
            negative_val, size=min(decode_bases, negative_val.size), replace=False
        )
        base_units = unit_val[search_base_indices]
        decode_units = unit_val[decode_base_indices]
        raw_decode = raw_val[decode_base_indices]
        norms = np.linalg.norm(raw_decode, axis=1, keepdims=True)
        baseline_boards = backend.decode_latents(raw_decode)
        baseline_presence, baseline_valid = board_motif_presence(
            baseline_boards, schema, presence_channels
        )
        method_results: dict[str, dict[str, float]] = {}
        for method, direction in vectors_by_motif[motif_id].items():
            scores = unit_val @ direction
            auroc = float(roc_auc_score(target, scores))
            ap = float(average_precision_score(target, scores))
            search_rates = {}
            for magnitude in (-1.0, 0.0, 1.0):
                steered = normalize_rows(base_units + magnitude * direction[None, :])
                similarities = steered @ search_pool.T
                top = np.argpartition(-similarities, search_k, axis=1)[:, :search_k]
                search_rates[f"{magnitude:+.1f}"] = float(
                    pool_labels[top, motif_index].mean()
                )
            decode_rates = {}
            for magnitude in (-1.0, 1.0):
                steered_unit = normalize_rows(
                    decode_units + magnitude * direction[None, :]
                )
                steered_raw = (steered_unit * norms).astype(np.float32)
                boards = backend.decode_latents(steered_raw)
                presence, valid = board_motif_presence(
                    boards, schema, presence_channels
                )
                decode_rates[f"{magnitude:+.1f}"] = float(
                    presence[motif_index] - baseline_presence[motif_index]
                )
                decode_rates[f"valid{magnitude:+.1f}"] = float(valid)
            method_results[method] = {
                "auroc": auroc,
                "ap": ap,
                "search_pos": search_rates["+1.0"],
                "search_zero": search_rates["+0.0"],
                "search_neg": search_rates["-1.0"],
                "decode_delta_pos": decode_rates["+1.0"],
                "decode_delta_neg": decode_rates["-1.0"],
                "decode_valid_pos": decode_rates["valid+1.0"],
                "baseline_decode_target": float(baseline_presence[motif_index]),
                "baseline_decode_valid": float(baseline_valid),
            }
        results[motif_id] = method_results
    return results


def main() -> int:
    args = parse_args()
    rng = np.random.default_rng(args.seed)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    cache = np.load(args.cache, allow_pickle=True)
    raw = np.asarray(cache["raw_embeddings"], dtype=np.float32)
    splits = np.asarray(cache["split"], dtype=np.int8)
    puzzle_ids = np.asarray(cache["puzzle_id"])
    features = np.load(args.features).astype(np.float32)
    schema = MotifSchema.default()
    mapping = motif_channels(schema)
    motif_ids, _, labels, _ = build_motif_targets(features, schema, splits, 100)
    motif_index_by_id = {motif_id: index for index, motif_id in enumerate(motif_ids)}
    selected_ids = [
        motif_id for motif_id in SYNTH_MOTIFS if motif_id in motif_index_by_id
    ]
    presence_channels = [mapping[motif_id] for motif_id in motif_ids]
    units = normalize_rows(raw)
    train_indices = np.flatnonzero(splits == 0)
    val_indices = np.flatnonzero(splits == 1)
    unit_val = units[val_indices]
    raw_val = raw[val_indices]
    labels_val = labels[val_indices]

    backend = CheckpointInterpolationBackend(args.checkpoint, device=args.device)
    encoder = TokenStreamEncoder()
    segments = load_segments(args, puzzle_ids)

    # Load main data-derived vectors if available.
    main_path = output_dir / "vectors.npz"
    main_vectors = None
    if main_path.exists():
        data = np.load(main_path, allow_pickle=True)
        main_methods = data["methods"].tolist()
        main_vectors = {
            method: data["vectors"][:, main_methods.index(method), :]
            for method in MAIN_METHODS
            if method in main_methods
        }

    vectors_by_motif: dict[str, dict[str, np.ndarray]] = {
        motif_id: {} for motif_id in selected_ids
    }
    if main_vectors is not None:
        for motif_id in selected_ids:
            motif_index = motif_index_by_id[motif_id]
            for method, array in main_vectors.items():
                vectors_by_motif[motif_id][method] = normalize_vector(
                    array[motif_index]
                )

    # Textbook synthetic positions.
    started = time.perf_counter()
    textbook_stats: dict[str, dict[str, float]] = {}
    for motif_id in selected_ids:
        positives, negatives = generate_textbook(
            motif_id, rng, schema, mapping, args.n_synth
        )
        positive_segments = [encoder.encode(board) for board in positives]
        negative_segments = [encoder.encode(board) for board in negatives]
        pos_units = normalize_rows(backend.encode_raw(positive_segments))
        neg_units = normalize_rows(backend.encode_raw(negative_segments))
        vectors_by_motif[motif_id]["textbook_mean_difference"] = normalize_vector(
            pos_units.mean(axis=0) - neg_units.mean(axis=0)
        )
        vectors_by_motif[motif_id]["textbook_paired_difference"] = normalize_vector(
            (pos_units - neg_units).mean(axis=0)
        )
        # Textbook prototype (positive average only) as control.
        vectors_by_motif[motif_id]["textbook_positive_mean"] = normalize_vector(
            pos_units.mean(axis=0)
        )
        textbook_stats[motif_id] = {
            "positives": int(len(positives)),
            "negatives": int(len(negatives)),
        }
        print(
            f"textbook {motif_id}: {len(positives)} pairs "
            f"({time.perf_counter() - started:.1f}s)",
            flush=True,
        )

    # Corrupted positive pairs.
    corrupt_stats: dict[str, dict[str, float]] = {}
    for motif_id in selected_ids:
        motif_index = motif_index_by_id[motif_id]
        positive_train = np.flatnonzero((splits == 0) & (labels[:, motif_index] == 1))
        sample_size = min(args.corrupt_samples, positive_train.size)
        sampled = rng.choice(positive_train, size=sample_size, replace=False)
        corrupted_segments: list[np.ndarray] = []
        original_units: list[np.ndarray] = []
        for index in sampled:
            original_segment = segments[int(index)]
            original_board = encoder.decode(original_segment)
            corrupted = corrupted_board(
                original_board,
                schema,
                mapping[motif_id],
                rng,
            )
            if corrupted is None:
                continue
            corrupted_segments.append(encoder.encode(corrupted))
            original_units.append(units[int(index)])
        corrupted_units_all = (
            normalize_rows(backend.encode_raw(corrupted_segments))
            if corrupted_segments
            else np.zeros((0, 64))
        )
        if len(corrupted_segments) >= 2:
            corrupted_direction = normalize_vector(
                (np.stack(original_units) - corrupted_units_all).mean(axis=0)
            )
            vectors_by_motif[motif_id]["corrupted_difference"] = corrupted_direction
        corrupt_stats[motif_id] = {
            "samples": int(len(corrupted_segments)),
            "attempted": int(sample_size),
        }
        print(
            f"corrupted {motif_id}: {len(corrupted_segments)}/{sample_size} "
            f"({time.perf_counter() - started:.1f}s)",
            flush=True,
        )

    # Evaluate this selected-motif comparison.
    pool_size = min(2500, train_indices.size)
    pool_indices = rng.choice(train_indices, size=pool_size, replace=False)
    search_pool = units[pool_indices]
    pool_labels = labels[pool_indices]
    results = evaluate_methods(
        backend,
        schema,
        presence_channels,
        unit_val,
        raw_val,
        labels_val,
        vectors_by_motif,
        motif_index_by_id,
        rng,
        search_pool=search_pool,
        pool_labels=pool_labels,
        search_bases=args.search_bases,
        decode_bases=args.decode_bases,
    )

    report = {
        "config": {
            "motifs": selected_ids,
            "textbook_pairs": args.n_synth,
            "corrupt_samples": args.corrupt_samples,
            "search_bases": args.search_bases,
            "decode_bases": args.decode_bases,
            "seed": args.seed,
        },
        "textbook_stats": textbook_stats,
        "corrupt_stats": corrupt_stats,
        "results": results,
    }
    path = output_dir / "synthetics_report.json"
    path.write_text(json.dumps(report, indent=2) + "\n")
    print(f"wrote {path}")

    for motif_id in selected_ids:
        print(f"\n=== {motif_id} ===")
        for method, values in results[motif_id].items():
            print(
                f"{method:30s} AUROC={values['auroc']:.3f} "
                f"AP={values['ap']:.3f} "
                f"search +1={values['search_pos']:.3f} "
                f"(zero {values['search_zero']:.3f}) "
                f"decode +1={values['decode_delta_pos']:+.3f} "
                f"valid={values['decode_valid_pos']:.2f}"
            )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
