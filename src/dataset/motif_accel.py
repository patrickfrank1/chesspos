"""Bitboard tables and a Numba-accelerated attack-map kernel.

The reference motif extractor used python-chess objects for every primitive
lookup. This module precomputes the static movement tables and folds the
per-position attack, attacker and pawn-attack maps into one Numba kernel, so
the hot path performs integer bit operations instead of repeated Python
attribute lookups.

The kernel consumes the board state that ``_MotifComputer`` already has:
``piece_types[64]`` (0 empty, 1 pawn ... 6 king) and
``piece_colours[64]`` (0 white, 1 black, -1 empty).
"""

from __future__ import annotations

import numpy as np
from numba import njit

PAWN = 1
KNIGHT = 2
BISHOP = 3
ROOK = 4
QUEEN = 5
KING = 6

DIRECTIONS = (
    (1, 0),
    (1, 1),
    (0, 1),
    (-1, 1),
    (-1, 0),
    (-1, -1),
    (0, -1),
    (1, -1),
)
DIRECTION_INDEX = {direction: index for index, direction in enumerate(DIRECTIONS)}

_KNIGHT_DELTAS = (
    (1, 2),
    (2, 1),
    (2, -1),
    (1, -2),
    (-1, -2),
    (-2, -1),
    (-2, 1),
    (-1, 2),
)
_KING_DELTAS = DIRECTIONS


def _square(file: int, rank: int) -> int:
    return rank * 8 + file


def _in_bounds(file: int, rank: int) -> bool:
    return 0 <= file < 8 and 0 <= rank < 8


def _build_static_tables():
    ray_squares = np.full((64, 8, 7), -1, dtype=np.int16)
    ray_length = np.zeros((64, 8), dtype=np.int8)
    knight_attacks = np.zeros(64, dtype=np.uint64)
    king_attacks = np.zeros(64, dtype=np.uint64)
    pawn_attacks = np.zeros((2, 64), dtype=np.uint64)

    for square in range(64):
        file = square % 8
        rank = square // 8
        for direction_index, (df, dr) in enumerate(DIRECTIONS):
            length = 0
            target_file = file + df
            target_rank = rank + dr
            while _in_bounds(target_file, target_rank):
                ray_squares[square, direction_index, length] = _square(
                    target_file, target_rank
                )
                length += 1
                target_file += df
                target_rank += dr
            ray_length[square, direction_index] = length

        mask = np.uint64(0)
        for df, dr in _KNIGHT_DELTAS:
            target_file = file + df
            target_rank = rank + dr
            if _in_bounds(target_file, target_rank):
                mask |= np.uint64(1) << np.uint64(_square(target_file, target_rank))
        knight_attacks[square] = mask

        mask = np.uint64(0)
        for df, dr in _KING_DELTAS:
            target_file = file + df
            target_rank = rank + dr
            if _in_bounds(target_file, target_rank):
                mask |= np.uint64(1) << np.uint64(_square(target_file, target_rank))
        king_attacks[square] = mask

        for colour, direction in ((0, 1), (1, -1)):
            mask = np.uint64(0)
            target_rank = rank + direction
            if 0 <= target_rank < 8:
                for target_file in (file - 1, file + 1):
                    if 0 <= target_file < 8:
                        mask |= np.uint64(1) << np.uint64(
                            _square(target_file, target_rank)
                        )
            pawn_attacks[colour, square] = mask

    return (
        ray_squares,
        ray_length,
        knight_attacks,
        king_attacks,
        pawn_attacks,
    )


(
    RAY_SQUARES,
    RAY_LENGTH,
    KNIGHT_ATTACKS,
    KING_ATTACKS,
    PAWN_ATTACKS,
) = _build_static_tables()

_SLIDER_DIRECTIONS = {
    BISHOP: np.asarray([1, 3, 5, 7], dtype=np.int64),
    ROOK: np.asarray([0, 2, 4, 6], dtype=np.int64),
    QUEEN: np.asarray([0, 1, 2, 3, 4, 5, 6, 7], dtype=np.int64),
}
_BISHOP_DIRECTIONS = _SLIDER_DIRECTIONS[BISHOP]
_ROOK_DIRECTIONS = _SLIDER_DIRECTIONS[ROOK]
_QUEEN_DIRECTIONS = _SLIDER_DIRECTIONS[QUEEN]


@njit(cache=True, nogil=True)
def compute_tables(piece_types, piece_colours):
    """Return attack, attacker, pawn-attack and occupancy bitboards.

    ``attacks[square]`` is the attack mask of the piece on ``square`` (0 for
    empty squares). ``attackers[colour, target]`` has a bit set for every
    piece of that colour attacking ``target``. ``attacked_union[colour]`` is
    the union of every attack mask of that colour, and
    ``pawn_attacks[colour]`` is the union of its pawn attack masks.
    """
    attacks = np.zeros(64, dtype=np.uint64)
    attackers = np.zeros((2, 64), dtype=np.uint64)
    attacked_union = np.zeros(2, dtype=np.uint64)
    pawn_attacks = np.zeros(2, dtype=np.uint64)
    first_blocker = np.full((64, 8), -1, dtype=np.int8)
    second_blocker = np.full((64, 8), -1, dtype=np.int8)
    occupancy = np.uint64(0)

    for square in range(64):
        if piece_types[square] != 0:
            occupancy |= np.uint64(1) << np.uint64(square)

    for square in range(64):
        piece_type = piece_types[square]
        if piece_type == 0:
            continue
        colour = piece_colours[square]

        if piece_type == PAWN:
            mask = PAWN_ATTACKS[colour, square]
        elif piece_type == KNIGHT:
            mask = KNIGHT_ATTACKS[square]
        elif piece_type == KING:
            mask = KING_ATTACKS[square]
        else:
            mask = np.uint64(0)
            if piece_type == BISHOP:
                directions = _BISHOP_DIRECTIONS
            elif piece_type == ROOK:
                directions = _ROOK_DIRECTIONS
            else:
                directions = _QUEEN_DIRECTIONS
            for direction_index in directions:
                length = RAY_LENGTH[square, direction_index]
                for offset in range(length):
                    target = RAY_SQUARES[square, direction_index, offset]
                    target_bit = np.uint64(1) << np.uint64(target)
                    mask |= target_bit
                    if occupancy & target_bit:
                        break

        attacks[square] = mask
        attacked_union[colour] |= mask
        if piece_type == PAWN:
            pawn_attacks[colour] |= mask

        for target in range(64):
            if mask & (np.uint64(1) << np.uint64(target)):
                attackers[colour, target] |= np.uint64(1) << np.uint64(square)

    for square in range(64):
        for direction in range(8):
            found = 0
            length = RAY_LENGTH[square, direction]
            for offset in range(length):
                target = RAY_SQUARES[square, direction, offset]
                if occupancy & (np.uint64(1) << np.uint64(target)):
                    if found == 0:
                        first_blocker[square, direction] = target
                    elif found == 1:
                        second_blocker[square, direction] = target
                        break
                    found += 1

    return (
        attacks,
        attackers,
        attacked_union,
        pawn_attacks,
        first_blocker,
        second_blocker,
        occupancy,
    )


def bits_to_squares(mask: int) -> tuple[int, ...]:
    """Convert a bitboard mask into an ascending tuple of squares."""
    squares: list[int] = []
    while mask:
        least = mask & -mask
        squares.append(least.bit_length() - 1)
        mask ^= least
    return tuple(squares)


def bits_to_set(mask: int) -> set[int]:
    """Convert a bitboard mask into a set of squares."""
    return set(bits_to_squares(mask))
