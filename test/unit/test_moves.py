"""BDD tests for packing mainline UCI moves into ``uint16``."""

from __future__ import annotations

import pytest

from bdd import given, then, when
from src.search.moves import pack_move, pack_moves, unpack_move, unpack_moves


@pytest.mark.parametrize(
    "uci",
    [
        "e2e4",
        "g1f3",
        "e7e8q",
        "a7a8n",
        "b2b1r",
        "e1g1",
        "e1c1",
        "e5d6",
        "h7h8b",
    ],
)
def test_uci_moves_roundtrip_through_uint16(uci: str):
    with given("a legal mainline UCI move"):
        move = uci

    with when("the move is packed and unpacked"):
        code = pack_move(move)
        decoded = unpack_move(code)

    with then("the UCI string survives and the code fits uint16"):
        assert decoded == move
        assert 0 <= code < 2**16
    return


def test_castling_is_encoded_as_a_king_move():
    with given("the two castling moves"):
        moves = ("e1g1", "e1c1")

    with when("each move is packed"):
        codes = [pack_move(move) for move in moves]

    with then("they are ordinary distinct king moves"):
        assert codes[0] != codes[1]
        assert unpack_move(codes[0]) == "e1g1"
    return


def test_promotion_is_distinct_from_the_quiet_move():
    with given("a quiet pawn push and its promotion on another file"):
        quiet = pack_move("e7e8")
        promoted = pack_move("e7e8q")

    with when("the codes are compared"):
        differently = quiet != promoted

    with then("the promotion carries extra information"):
        assert differently
        assert unpack_move(promoted) == "e7e8q"
    return


def test_en_passant_capture_is_an_ordinary_move():
    with given("an en-passant capture"):
        uci = "e5d6"

    with when("the move is packed and unpacked"):
        decoded = unpack_move(pack_move(uci))

    with then("it is preserved exactly"):
        assert decoded == uci
    return


def test_invalid_uci_is_rejected():
    with given("a malformed UCI string"):
        uci = "not-a-move"

    with when("the move is packed"):
        with pytest.raises(ValueError):
            pack_move(uci)

    with then("no code is produced"):
        pass
    return


def test_invalid_promotion_bits_are_rejected():
    with given("a uint16 with an undefined promotion code"):
        code = 0xFFFF

    with when("the code is unpacked"):
        with pytest.raises(ValueError):
            unpack_move(code)

    with then("the decoder fails loudly"):
        pass
    return


def test_move_lists_roundtrip():
    with given("a short mainline"):
        moves = ["e2e4", "e7e5", "g1f3", "b8c6", "f1b5"]

    with when("the list is packed and unpacked"):
        codes = pack_moves(moves)
        decoded = unpack_moves(codes)

    with then("the order and content are preserved"):
        assert decoded == moves
        assert all(isinstance(code, int) for code in codes)
    return
