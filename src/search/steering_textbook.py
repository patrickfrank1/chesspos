"""Verified textbook synthetic board generators for steering vectors."""

from __future__ import annotations

from collections.abc import Callable

import chess
import numpy as np

from src.dataset.motifs import MotifSchema, extract_features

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
DIRECTIONS = (
    (1, 0),
    (-1, 0),
    (0, 1),
    (0, -1),
    (1, 1),
    (1, -1),
    (-1, 1),
    (-1, -1),
)

TEXTBOOK_MOTIFS: tuple[str, ...] = (
    "TAC-14",
    "ACT-14",
    "LIN-18",
    "MAT-06",
    "PAW-02",
    "PAW-04",
    "KIN-15",
    "KIN-18",
)


def _empty_board(pieces: list[tuple[int, chess.Piece]]) -> chess.Board:
    board = chess.Board(None)
    board.clear()
    board.turn = chess.WHITE
    board.castling_rights = 0
    board.ep_square = None
    for square, piece in pieces:
        board.set_piece_at(square, piece)
    board.clear_stack()
    return board


def _occupied(pieces: list[tuple[int, chess.Piece]]) -> set[int]:
    return {square for square, _ in pieces}


def _pick_free_square(
    rng: np.random.Generator,
    used: set[int],
    *,
    min_rank: int = 0,
    max_rank: int = 7,
) -> int | None:
    candidates = [
        square
        for square in range(64)
        if square not in used and min_rank <= chess.square_rank(square) <= max_rank
    ]
    if not candidates:
        return None
    return int(candidates[int(rng.integers(0, len(candidates)))])


def _knight_squares(square: int) -> list[int]:
    file = chess.square_file(square)
    rank = chess.square_rank(square)
    result = []
    for df, dr in KNIGHT_DELTAS:
        f, r = file + df, rank + dr
        if 0 <= f < 8 and 0 <= r < 8:
            result.append(chess.square(f, r))
    return result


def _has_target(
    board: chess.Board,
    schema: MotifSchema,
    columns: list[int],
) -> bool:
    if not board.is_valid():
        return False
    try:
        return bool(extract_features(board, schema)[columns].sum() > 0.0)
    except ValueError:
        return False


def _generate_pair(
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
    *,
    max_attempts: int = 2000,
) -> tuple[chess.Board, chess.Board] | None:
    for _ in range(max_attempts):
        pieces = positive_builder(rng)
        if pieces is None:
            continue
        positive = _empty_board(pieces)
        if not _has_target(positive, schema, columns):
            continue
        negative_pieces = negative_builder(rng, pieces)
        if negative_pieces is None:
            continue
        negative = _empty_board(negative_pieces)
        if not negative.is_valid() or _has_target(negative, schema, columns):
            continue
        return positive, negative
    return None


def _fork_pair(
    rng: np.random.Generator,
    schema: MotifSchema,
    columns: list[int],
) -> tuple[chess.Board, chess.Board] | None:
    def positive_builder(gen: np.random.Generator):
        knight_sq = int(gen.integers(0, 64))
        targets = _knight_squares(knight_sq)
        if len(targets) < 2:
            return None
        chosen = gen.choice(targets, size=2, replace=False).tolist()
        types = [chess.ROOK, chess.QUEEN, chess.BISHOP, chess.KNIGHT]
        pieces = [
            (knight_sq, chess.Piece(chess.KNIGHT, chess.WHITE)),
            (
                int(chosen[0]),
                chess.Piece(int(types[int(gen.integers(0, len(types)))]), chess.BLACK),
            ),
            (
                int(chosen[1]),
                chess.Piece(int(types[int(gen.integers(0, len(types)))]), chess.BLACK),
            ),
        ]
        used = _occupied(pieces)
        for colour, _ in ((chess.WHITE, True), (chess.BLACK, False)):
            square = _pick_free_square(gen, used)
            if square is None:
                return None
            used.add(square)
            pieces.append((square, chess.Piece(chess.KING, colour)))
        return pieces

    def negative_builder(
        gen: np.random.Generator, pieces: list[tuple[int, chess.Piece]]
    ):
        used: set[int] = set()
        result = []
        for _, piece in pieces:
            square = _pick_free_square(gen, used)
            if square is None:
                return None
            used.add(square)
            result.append((square, piece))
        return result

    return _generate_pair(rng, schema, columns, positive_builder, negative_builder)


def _pin_pair(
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
        used = _occupied(pieces)
        white_king = _pick_free_square(gen, used)
        if white_king is None:
            return None
        pieces.append((white_king, chess.Piece(chess.KING, chess.WHITE)))
        return pieces

    def negative_builder(
        gen: np.random.Generator, pieces: list[tuple[int, chess.Piece]]
    ):
        used: set[int] = set()
        result = []
        for _, piece in pieces:
            square = _pick_free_square(gen, used)
            if square is None:
                return None
            used.add(square)
            result.append((square, piece))
        return result

    return _generate_pair(rng, schema, columns, positive_builder, negative_builder)


def _bishop_pair(
    rng: np.random.Generator,
    schema: MotifSchema,
    columns: list[int],
) -> tuple[chess.Board, chess.Board] | None:
    def build(gen: np.random.Generator, two_bishops: bool):
        pieces = [
            (int(gen.integers(0, 64)), chess.Piece(chess.KING, chess.WHITE)),
            (int(gen.integers(0, 64)), chess.Piece(chess.KING, chess.BLACK)),
        ]
        used = _occupied(pieces)
        if len(used) < 2:
            return None
        first = _pick_free_square(gen, used)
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
                and (chess.square_file(square) + chess.square_rank(square)) % 2
                == 1 - parity
            ]
            if not candidates:
                return None
            second = int(candidates[int(gen.integers(0, len(candidates)))])
            pieces.append((second, chess.Piece(chess.BISHOP, chess.WHITE)))
        else:
            second = _pick_free_square(gen, used)
            if second is None:
                return None
            pieces.append((second, chess.Piece(chess.KNIGHT, chess.WHITE)))
        return pieces

    return _generate_pair(
        rng,
        schema,
        columns,
        lambda gen: build(gen, True),
        lambda gen, pieces: build(gen, False),
    )


def _isolated_pawn_pair(
    rng: np.random.Generator,
    schema: MotifSchema,
    columns: list[int],
) -> tuple[chess.Board, chess.Board] | None:
    def build(gen: np.random.Generator, adjacent: bool):
        pieces = [
            (int(gen.integers(0, 64)), chess.Piece(chess.KING, chess.WHITE)),
            (int(gen.integers(0, 64)), chess.Piece(chess.KING, chess.BLACK)),
        ]
        used = _occupied(pieces)
        if len(used) < 2:
            return None
        pawn_a = _pick_free_square(gen, used, min_rank=1, max_rank=6)
        if pawn_a is None:
            return None
        used.add(pawn_a)
        file_a = chess.square_file(pawn_a)
        candidate_files = [
            file
            for file in range(8)
            if (abs(file - file_a) == 1 if adjacent else abs(file - file_a) >= 2)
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

    return _generate_pair(
        rng,
        schema,
        columns,
        lambda gen: build(gen, False),
        lambda gen, pieces: build(gen, True),
    )


def _doubled_pawn_pair(
    rng: np.random.Generator,
    schema: MotifSchema,
    columns: list[int],
) -> tuple[chess.Board, chess.Board] | None:
    def build(gen: np.random.Generator, doubled: bool):
        pieces = [
            (int(gen.integers(0, 64)), chess.Piece(chess.KING, chess.WHITE)),
            (int(gen.integers(0, 64)), chess.Piece(chess.KING, chess.BLACK)),
        ]
        used = _occupied(pieces)
        if len(used) < 2:
            return None
        pawn_a = _pick_free_square(gen, used, min_rank=1, max_rank=6)
        if pawn_a is None:
            return None
        used.add(pawn_a)
        file_a = chess.square_file(pawn_a)
        files = [file_a] if doubled else [file for file in range(8) if file != file_a]
        candidates = [
            chess.square(file, rank)
            for file in files
            for rank in range(1, 7)
            if chess.square(file, rank) not in used
        ]
        if not candidates:
            return None
        pawn_b = int(candidates[int(gen.integers(0, len(candidates)))])
        pieces.append((pawn_a, chess.Piece(chess.PAWN, chess.WHITE)))
        pieces.append((pawn_b, chess.Piece(chess.PAWN, chess.WHITE)))
        return pieces

    return _generate_pair(
        rng,
        schema,
        columns,
        lambda gen: build(gen, True),
        lambda gen, pieces: build(gen, False),
    )


def _castled_pair(
    rng: np.random.Generator,
    schema: MotifSchema,
    columns: list[int],
) -> tuple[chess.Board, chess.Board] | None:
    def positive_builder(gen: np.random.Generator):
        king_sq = [chess.G1, chess.C1][int(gen.integers(0, 2))]
        used = {king_sq}
        black_king = _pick_free_square(gen, used)
        if black_king is None:
            return None
        if (
            abs(chess.square_file(black_king) - chess.square_file(king_sq)) <= 1
            and abs(chess.square_rank(black_king) - chess.square_rank(king_sq)) <= 1
        ):
            return None
        return [
            (king_sq, chess.Piece(chess.KING, chess.WHITE)),
            (black_king, chess.Piece(chess.KING, chess.BLACK)),
        ]

    def negative_builder(
        gen: np.random.Generator, pieces: list[tuple[int, chess.Piece]]
    ):
        del pieces
        white_king = int(gen.integers(0, 64))
        if white_king in (chess.G1, chess.C1):
            return None
        used = {white_king}
        black_king = _pick_free_square(gen, used)
        if black_king is None or black_king in (chess.G8, chess.C8):
            return None
        return [
            (white_king, chess.Piece(chess.KING, chess.WHITE)),
            (black_king, chess.Piece(chess.KING, chess.BLACK)),
        ]

    return _generate_pair(rng, schema, columns, positive_builder, negative_builder)


def _king_edge_pair(
    rng: np.random.Generator,
    schema: MotifSchema,
    columns: list[int],
) -> tuple[chess.Board, chess.Board] | None:
    def build(gen: np.random.Generator, edge: bool):
        if edge:
            candidates = [
                square
                for square in range(64)
                if chess.square_file(square) in (0, 7)
                or chess.square_rank(square) in (0, 7)
            ]
        else:
            candidates = [
                square
                for square in range(64)
                if chess.square_file(square) not in (0, 7)
                and chess.square_rank(square) not in (0, 7)
            ]
        white_king = int(candidates[int(gen.integers(0, len(candidates)))])
        used = {white_king}
        black_king = _pick_free_square(gen, used)
        if black_king is None:
            return None
        if edge and (
            chess.square_file(black_king) in (0, 7)
            or chess.square_rank(black_king) in (0, 7)
        ):
            return None
        if not edge and (
            chess.square_file(black_king) in (0, 7)
            or chess.square_rank(black_king) in (0, 7)
        ):
            return None
        return [
            (white_king, chess.Piece(chess.KING, chess.WHITE)),
            (black_king, chess.Piece(chess.KING, chess.BLACK)),
        ]

    return _generate_pair(
        rng,
        schema,
        columns,
        lambda gen: build(gen, True),
        lambda gen, pieces: build(gen, False),
    )


_BUILDERS: dict[
    str,
    Callable[
        [np.random.Generator, MotifSchema, list[int]],
        tuple[chess.Board, chess.Board] | None,
    ],
] = {
    "TAC-14": _fork_pair,
    "ACT-14": _fork_pair,
    "LIN-18": _pin_pair,
    "MAT-06": _bishop_pair,
    "PAW-02": _isolated_pawn_pair,
    "PAW-04": _doubled_pawn_pair,
    "KIN-15": _castled_pair,
    "KIN-18": _king_edge_pair,
}


def generate_textbook_pairs(
    motif_id: str,
    rng: np.random.Generator,
    schema: MotifSchema,
    mapping: dict[str, list[int]],
    n_pairs: int,
) -> tuple[list[chess.Board], list[chess.Board]]:
    """Generate ``n_pairs`` verified positive/negative textbook pairs."""
    if motif_id not in _BUILDERS:
        raise ValueError(f"no textbook generator for {motif_id!r}")
    if n_pairs <= 0:
        raise ValueError("n_pairs must be positive")
    columns = mapping[motif_id]
    builder = _BUILDERS[motif_id]
    positives: list[chess.Board] = []
    negatives: list[chess.Board] = []
    attempts = 0
    while len(positives) < n_pairs:
        attempts += 1
        if attempts > n_pairs * 5000 + 5000:
            raise RuntimeError(f"could not generate textbook pairs for {motif_id}")
        pair = builder(rng, schema, columns)
        if pair is None:
            continue
        positives.append(pair[0])
        negatives.append(pair[1])
    return positives, negatives
