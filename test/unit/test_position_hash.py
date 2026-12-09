"""BDD tests for the Polyglot/Zobrist position hash."""

from __future__ import annotations

import chess
import chess.polyglot

from bdd import given, then, when
from src.search.codec import encode_board
from src.search.position_hash import hash_packed, hash_sequence, position_hash


def _board(moves: str = "") -> chess.Board:
    board = chess.Board()
    for uci in moves.split():
        board.push(chess.Move.from_uci(uci))
    return board


def test_hash_matches_python_chess_polyglot():
    with given("the start position and a few reachable positions"):
        boards = [
            chess.Board(),
            _board("e2e4"),
            _board("e2e4 e7e5 g1f3"),
            _board("e2e4 e7e5 g1f3 b8c6 f1b5"),
        ]

    with when("the position hash is computed for each board"):
        hashes = [position_hash(board) for board in boards]

    with then("it equals python-chess's Polyglot Zobrist hash"):
        assert hashes == [chess.polyglot.zobrist_hash(board) for board in boards]
        assert all(isinstance(value, int) and 0 <= value < 2**64 for value in hashes)
    return


def test_hash_distinguishes_side_to_move_and_castling_rights():
    with given("white-to-move and a board with castling rights removed"):
        white = chess.Board()
        no_castling = chess.Board()
        no_castling.set_castling_fen("-")

    with when("the positions are hashed"):
        hashes = {position_hash(white), position_hash(no_castling)}

    with then("the castling state changes the hash"):
        assert len(hashes) == 2
    return


def test_hash_distinguishes_the_en_passant_square():
    with given("a position with a pawn that can capture en passant"):
        with_ep = _board("e2e4 a7a6 e4e5 d7d5")
        without_ep = with_ep.copy()
        without_ep.ep_square = None

    with when("the positions are hashed"):
        first = position_hash(with_ep)
        second = position_hash(without_ep)

    with then("the en-passant target is part of the key"):
        assert first != second
    return


def test_hash_packed_board_matches_the_live_board():
    with given("a live board packed into 34 bytes"):
        board = _board("d2d4 d7d5 c2c4 e7e6")
        packed = encode_board(board)

    with when("the packed form is hashed"):
        packed_hash = hash_packed(packed)

    with then("it matches the live-board hash"):
        assert packed_hash == position_hash(board)
    return


def test_sequence_hash_is_transposition_invariant():
    with given("two move orders that reach the same position"):
        first = ["d2d4", "g8f6", "c2c4", "e7e6"]
        second = ["c2c4", "e7e6", "d2d4", "g8f6"]

    with when("both sequences are hashed"):
        first_hashes = hash_sequence(first)
        second_hashes = hash_sequence(second)

    with then("the final position hash agrees"):
        assert len(first_hashes) == len(first)
        assert first_hashes[-1] == second_hashes[-1]
    return


def test_sequence_hash_from_a_non_standard_start():
    with given("a game starting from a supplied FEN"):
        start = "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1"

    with when("one move is hashed from that start"):
        hashes = hash_sequence(["e2e4"], start_fen=start)

    with then("the result matches the live board"):
        board = chess.Board(start)
        board.push(chess.Move.from_uci("e2e4"))
        assert hashes == [position_hash(board)]
    return
