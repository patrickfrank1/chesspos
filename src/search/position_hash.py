"""Polyglot/Zobrist position hashing for packed boards and move sequences."""

from __future__ import annotations

from typing import Iterable

import chess
import chess.polyglot

from src.search.codec import decode_board


def position_hash(board: chess.Board) -> int:
    """Return the 64-bit Polyglot hash of a board."""
    return int(chess.polyglot.zobrist_hash(board))


def hash_packed(packed: bytes | bytearray | memoryview) -> int:
    """Hash a 34-byte packed position."""
    return position_hash(decode_board(packed))


def hash_sequence(
    moves: Iterable[str],
    start_fen: str | None = None,
    *,
    include_start: bool = False,
) -> list[int]:
    """Hash each position after each move from ``start_fen``.

    The returned list has one entry per move unless ``include_start`` is set,
    in which case the start position hash comes first.
    """
    board = chess.Board(start_fen) if start_fen else chess.Board()
    hashes: list[int] = []
    if include_start:
        hashes.append(position_hash(board))
    for uci in moves:
        board.push(chess.Move.from_uci(str(uci)))
        hashes.append(position_hash(board))
    return hashes
