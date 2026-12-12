"""Canonical content hashing and content-aware ``game_id`` assignment."""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from typing import Iterable, Mapping

import chess
import chess.pgn

HEADER_FIELDS = (
    "Event",
    "Site",
    "Date",
    "Round",
    "White",
    "Black",
    "WhiteElo",
    "BlackElo",
)


def header_identity(headers: Mapping[str, str]) -> str:
    """Return the legacy identity string used by the ETL header hash."""
    return "|".join(headers.get(key, "?") for key in HEADER_FIELDS)


def header_id(headers: Mapping[str, str]) -> int:
    """Recompute the legacy 16-hex header id as ``uint64``."""
    digest = hashlib.sha1(header_identity(headers).encode("utf-8")).hexdigest()
    return int(digest[:16], 16)


def canonical_start_fen(start_fen: str | None = None) -> str:
    """Canonicalise a start position by resetting the move clocks."""
    board = chess.Board(start_fen) if start_fen else chess.Board()
    board.halfmove_clock = 0
    board.fullmove_number = 1
    return board.fen()


def content_hash(
    *,
    variant: str = "Standard",
    start_fen: str | None = None,
    uci_moves: Iterable[str],
) -> bytes:
    """BLAKE2b-128 of variant + canonical start position + mainline UCI moves."""
    normalised_variant = (variant or "Standard").strip().casefold()
    start = canonical_start_fen(start_fen)
    moves = " ".join(str(move) for move in uci_moves)
    payload = f"{normalised_variant}\x00{start}\x00{moves}".encode("utf-8")
    return hashlib.blake2b(payload, digest_size=16).digest()


def game_id(headers: Mapping[str, str], content: bytes, *, salt: int = 0) -> int:
    """Return the content-aware ``uint64`` game id (D17).

    The result is part of the id because the dedup policy keeps short games
    that share moves but disagree on the result; without it those games would
    collide on a single id key and the games merge would reject the batch.
    """
    payload = header_identity(headers).encode("utf-8") + bytes(content)
    payload += b"\x00" + (headers.get("Result") or "").encode("utf-8")
    if salt:
        payload += b"\x00" + str(int(salt)).encode("ascii")
    return int.from_bytes(hashlib.sha1(payload).digest()[:8], "big")


@dataclass(frozen=True)
class GameIdentity:
    """Stable identity fields derived from one PGN game."""

    header_id: int
    content_hash: bytes
    game_id: int
    n_plies: int
    start_fen: str | None
    moves: tuple[str, ...]


def compute_identity(game: chess.pgn.Game, *, salt: int = 0) -> GameIdentity:
    """Compute the legacy and content-aware identity of a parsed game."""
    headers = game.headers
    start_fen = headers.get("FEN") or None
    variant = headers.get("Variant") or "Standard"
    moves = tuple(move.uci() for move in game.mainline_moves())
    content = content_hash(
        variant=variant,
        start_fen=start_fen,
        uci_moves=moves,
    )
    return GameIdentity(
        header_id=header_id(headers),
        content_hash=content,
        game_id=game_id(headers, content, salt=salt),
        n_plies=len(moves),
        start_fen=start_fen,
        moves=moves,
    )
