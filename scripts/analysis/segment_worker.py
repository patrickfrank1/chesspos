"""Lightweight worker: tokenise one PGN record for the benchmark pool."""

from __future__ import annotations

import chess

from src.dataset.token_stream import TokenStreamEncoder
from src.search.position_hash import position_hash


def tokenize_record(record):
    """Replay one game and return its position segments and Polyglot hashes."""
    board = chess.Board(record.start_fen) if record.start_fen else chess.Board()
    encoder = TokenStreamEncoder()
    segments = []
    hashes = []
    for uci in record.moves:
        board.push_uci(uci)
        segments.append(encoder.encode(board))
        hashes.append(position_hash(board))
    return segments, hashes
