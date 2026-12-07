"""Differential tests for the bitboard/Numba primitive layer."""

from __future__ import annotations

import random

import chess
import numpy as np
import pytest

from bdd import given, then, when
from src.dataset.motif_accel import (
    RAY_LENGTH,
    RAY_SQUARES,
    bits_to_squares,
    compute_tables,
)
from src.dataset.motifs import _MotifComputer

FENS = [
    chess.STARTING_FEN,
    "r1bqk1nr/pppp1ppp/2n5/2b1p3/2B1P3/5N2/PPPP1PPP/RNBQ1RK1 b kq - 5 4",
    "4k3/8/8/8/8/8/8/3QK3 w - - 0 1",
    "2b1k3/8/8/8/8/8/8/2B1K3 w - - 0 1",
    "4k3/1p1p1p1P/6p1/8/2P1PP2/P7/P7/4K3 w - - 0 1",
    "rnb1kbnr/pppp1ppp/8/4p3/6Pq/5P2/PPPPP2P/RNBQKBNR w KQkq - 1 3",
    "4k3/8/8/r7/8/n7/8/R3K3 w - - 0 1",
    "3r2k1/8/8/8/8/3Bb3/3NQ3/7K w - - 0 1",
]


def _random_board(seed: int, plies: int = 24) -> chess.Board:
    generator = random.Random(seed)
    board = chess.Board()
    for _ in range(plies):
        board.push(generator.choice(list(board.legal_moves)))
    return board


def _boards() -> list[chess.Board]:
    boards = [chess.Board(fen) for fen in FENS]
    boards.extend(_random_board(seed) for seed in range(1, 7))
    return boards


def _piece_arrays(board: chess.Board):
    piece_types = np.zeros(64, dtype=np.int8)
    piece_colours = np.full(64, -1, dtype=np.int8)
    for square, piece in board.piece_map().items():
        piece_types[square] = piece.piece_type
        piece_colours[square] = 0 if piece.color else 1
    return piece_types, piece_colours


class TestAttackTables:
    def test_attacks_match_python_chess(self):
        with given("fixed and random legal boards"):
            boards = _boards()

        with when("the Numba attack masks are compared"):
            mismatches = []
            for board in boards:
                piece_types, piece_colours = _piece_arrays(board)
                attacks = compute_tables(piece_types, piece_colours)[0]
                for square in board.piece_map():
                    if int(attacks[square]) != int(board.attacks(square)):
                        mismatches.append((board.fen(), square))

        with then("every occupied square has the exact attack mask"):
            assert mismatches == []
        return

    def test_attackers_match_python_chess(self):
        with given("fixed and random legal boards"):
            boards = _boards()

        with when("the attacker bitboards are compared"):
            mismatches = []
            for board in boards:
                piece_types, piece_colours = _piece_arrays(board)
                attackers = compute_tables(piece_types, piece_colours)[1]
                for colour, index in ((chess.WHITE, 0), (chess.BLACK, 1)):
                    for square in chess.SQUARES:
                        expected = tuple(sorted(board.attackers(colour, square)))
                        actual = bits_to_squares(int(attackers[index, square]))
                        if expected != actual:
                            mismatches.append((board.fen(), colour, square))

        with then("every attacker set matches"):
            assert mismatches == []
        return

    def test_pawn_attack_union_matches(self):
        with given("fixed and random legal boards"):
            boards = _boards()

        with when("the pawn attack unions are compared"):
            mismatches = []
            for board in boards:
                piece_types, piece_colours = _piece_arrays(board)
                pawn_attacks = compute_tables(piece_types, piece_colours)[3]
                for colour, index in ((chess.WHITE, 0), (chess.BLACK, 1)):
                    expected = {
                        target
                        for square in board.pieces(chess.PAWN, colour)
                        for target in board.attacks(square)
                    }
                    if set(bits_to_squares(int(pawn_attacks[index]))) != expected:
                        mismatches.append((board.fen(), colour))

        with then("both pawn attack unions match"):
            assert mismatches == []
        return

    def test_blockers_match_manual_rays(self):
        with given("fixed and random legal boards"):
            boards = _boards()

        with when("first and second blockers are compared to ray scans"):
            mismatches = []
            for board in boards:
                piece_types, piece_colours = _piece_arrays(board)
                tables = compute_tables(piece_types, piece_colours)
                first_blocker, second_blocker = tables[4], tables[5]
                for square in range(64):
                    for direction in range(8):
                        occupied = [
                            int(RAY_SQUARES[square, direction, offset])
                            for offset in range(int(RAY_LENGTH[square, direction]))
                            if board.piece_at(
                                int(RAY_SQUARES[square, direction, offset])
                            )
                            is not None
                        ]
                        expected_first = occupied[0] if occupied else -1
                        expected_second = occupied[1] if len(occupied) > 1 else -1
                        if int(first_blocker[square, direction]) != expected_first:
                            mismatches.append((board.fen(), square, direction, 1))
                        if int(second_blocker[square, direction]) != expected_second:
                            mismatches.append((board.fen(), square, direction, 2))

        with then("blocker tables match ray scans exactly"):
            assert mismatches == []
        return


class TestMotifComputerPrimitives:
    @pytest.mark.parametrize("index", range(len(FENS)))
    def test_pieces_attacks_and_rays(self, index):
        with given("a fixed board"):
            board = chess.Board(FENS[index])
            computer = _MotifComputer(board)

        with when("the cached primitives are compared"):
            pass

        with then("pieces, attacks, rays and attacker sets match python-chess"):
            for square in chess.SQUARES:
                assert computer.piece_at(square) == board.piece_at(square)
                if board.piece_at(square) is not None:
                    assert computer.attacks(square) == int(board.attacks(square))
            for colour in (chess.WHITE, chess.BLACK):
                for piece_type in range(1, 7):
                    assert computer.pieces(colour, piece_type) == tuple(
                        board.pieces(piece_type, colour)
                    )
                expected_attackers = {
                    square: tuple(sorted(board.attackers(colour, square)))
                    for square in chess.SQUARES
                }
                assert computer.attackers_by_square(colour) == expected_attackers
                assert computer.pawn_attacks(colour) == frozenset(
                    target
                    for square in board.pieces(chess.PAWN, colour)
                    for target in board.attacks(square)
                )
            for square in board.piece_map():
                for df, dr in (
                    (1, 0),
                    (0, 1),
                    (1, 1),
                    (1, -1),
                    (-1, 0),
                    (0, -1),
                    (-1, -1),
                    (-1, 1),
                ):
                    expected = []
                    file = square % 8 + df
                    rank = square // 8 + dr
                    while 0 <= file < 8 and 0 <= rank < 8:
                        target = rank * 8 + file
                        if board.piece_at(target) is not None:
                            expected.append((target, board.piece_at(target)))
                        file += df
                        rank += dr
                    assert computer.ray(square, df, dr) == expected
                    assert computer.first_blocker(square, df, dr) == (
                        expected[0][0] if expected else -1
                    )
                    assert computer.second_blocker(square, df, dr) == (
                        expected[1][0] if len(expected) > 1 else -1
                    )
        return
