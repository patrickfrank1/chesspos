"""BDD tests for the vectorised packed-position batch encoder."""

from __future__ import annotations

import chess
import numpy as np
import pytest

from bdd import given, then, when
from src.dataset.token_stream import TokenStreamEncoder
from src.search.codec import POSITION_BYTES, encode_position, encode_positions_batch
from src.search.index import piece_count


def _segments() -> list[np.ndarray]:
    encoder = TokenStreamEncoder()
    boards = [chess.Board()]
    board = chess.Board()
    for uci in ("e2e4", "a7a6", "e4e5", "d7d5"):
        board.push_uci(uci)
    boards.append(board.copy())
    board = chess.Board("8/P7/8/8/8/8/8/K6k w - - 0 1")
    board.push_uci("a7a8q")
    boards.append(board.copy())
    board = chess.Board()
    for uci in (
        "e2e4",
        "e7e5",
        "g1f3",
        "b8c6",
        "f1b5",
        "a7a6",
        "e1g1",
    ):
        board.push_uci(uci)
    boards.append(board.copy())
    return [encoder.encode(item) for item in boards]


def test_batch_packing_matches_the_single_position_encoder():
    with given("positions covering normal play, en passant, promotion and castling"):
        segments = _segments()

    with when("the batch encoder and the single-row encoder are run"):
        packed, counts = encode_positions_batch(segments)
        expected = [encode_position(segment) for segment in segments]

    with then("the 34-byte boards and piece counts are identical"):
        assert packed.shape == (len(segments), POSITION_BYTES)
        assert counts.tolist() == [piece_count(segment) for segment in segments]
        for index, value in enumerate(expected):
            assert packed[index].tobytes() == value
    return


def test_batch_packing_matches_over_random_games():
    with given("a random legal game"):
        rng = np.random.default_rng(7)
        board = chess.Board()
        encoder = TokenStreamEncoder()
        segments = [encoder.encode(board)]
        while len(segments) < 200 and not board.is_game_over():
            moves = list(board.legal_moves)
            board.push(moves[int(rng.integers(len(moves)))])
            segments.append(encoder.encode(board))

    with when("the batch encoder is run"):
        packed, counts = encode_positions_batch(segments)

    with then("every position agrees with the standard encoder"):
        for index, segment in enumerate(segments):
            assert packed[index].tobytes() == encode_position(segment)
            assert counts[index] == piece_count(segment)
    return


def test_batch_encoder_rejects_a_malformed_segment():
    with given("a segment with the wrong token length"):
        segments = [np.zeros(66, dtype=np.int16)]

    with when("the batch encoder is run"):
        with pytest.raises(ValueError):
            encode_positions_batch(segments)

    with then("the malformed batch is rejected"):
        pass
    return
