"""Packing of mainline UCI moves into a ``uint16``.

Layout (little-endian bit order):

* bits 0–5: from square (0–63)
* bits 6–11: to square (0–63)
* bits 12–14: promotion piece (0 none, 1 knight, 2 bishop, 3 rook, 4 queen)
* bit 15: unused

Castling and en-passant captures are ordinary king/pawn moves and need no
special code. The format stores 2 bytes per mainline move in ``games.moves``.
"""

from __future__ import annotations

from typing import Iterable

import chess

_PROMOTION_TO_CODE = {
    None: 0,
    chess.KNIGHT: 1,
    chess.BISHOP: 2,
    chess.ROOK: 3,
    chess.QUEEN: 4,
}
_CODE_TO_PROMOTION = {code: piece for piece, code in _PROMOTION_TO_CODE.items()}
_FROM_MASK = 0x3F
_TO_MASK = 0x3F
_PROMOTION_MASK = 0x07


def pack_move(uci: str) -> int:
    """Pack one UCI move into a ``uint16``."""
    try:
        move = chess.Move.from_uci(str(uci).strip())
    except ValueError as error:
        raise ValueError(f"Invalid UCI move {uci!r}") from error
    if move.promotion not in _PROMOTION_TO_CODE:
        raise ValueError(f"Unsupported promotion in {uci!r}")
    return (
        int(move.from_square)
        | (int(move.to_square) << 6)
        | (_PROMOTION_TO_CODE[move.promotion] << 12)
    )


def unpack_move(code: int) -> str:
    """Unpack one ``uint16`` back into a UCI move."""
    value = int(code)
    if value < 0 or value >= 2**16:
        raise ValueError("move code must fit in uint16")
    promotion_code = (value >> 12) & _PROMOTION_MASK
    if promotion_code not in _CODE_TO_PROMOTION:
        raise ValueError(f"Unknown promotion code {promotion_code}")
    move = chess.Move(
        value & _FROM_MASK,
        (value >> 6) & _TO_MASK,
        promotion=_CODE_TO_PROMOTION[promotion_code],
    )
    return move.uci()


def unpack_move_object(code: int) -> chess.Move:
    """Unpack one ``uint16`` code directly into a ``chess.Move``."""
    value = int(code)
    if value < 0 or value >= 2**16:
        raise ValueError("move code must fit in uint16")
    promotion_code = (value >> 12) & _PROMOTION_MASK
    if promotion_code not in _CODE_TO_PROMOTION:
        raise ValueError(f"Unknown promotion code {promotion_code}")
    return chess.Move(
        value & _FROM_MASK,
        (value >> 6) & _TO_MASK,
        promotion=_CODE_TO_PROMOTION[promotion_code],
    )


def pack_moves(moves: Iterable[str]) -> list[int]:
    """Pack a move sequence into ``uint16`` codes."""
    return [pack_move(move) for move in moves]


def unpack_moves(codes: Iterable[int]) -> list[str]:
    """Unpack ``uint16`` codes into a UCI move sequence."""
    return [unpack_move(code) for code in codes]
