"""BDD tests for the U5/U6 opening queries."""

from __future__ import annotations

import chess
import pytest

from bdd import given, then, when
from src.search.opening_book_store import OpeningBookStore
from src.search.openings_store import OpeningsStore
from src.search.position_hash import position_hash
from src.search.query import (
    opening_codes,
    opening_codes_for_moves,
    opening_stats,
)
from src.search.schema import (
    OpeningMoveRow,
    OpeningPositionCodeRow,
    OpeningPositionRow,
    OpeningRow,
    OpeningStatsRow,
    OpeningStatsYearlyRow,
)


def _book(tmp_path) -> tuple[OpeningBookStore, OpeningsStore]:
    openings = OpeningsStore(tmp_path / "db", create=True, overwrite=True)
    openings.add(
        [
            OpeningRow(
                eco_id=1,
                eco="B90",
                name="Sicilian Defense",
                variation="Najdorf",
                family_id=9,
                parent_id=None,
                pgn="1. e4 c5",
            ),
            OpeningRow(
                eco_id=2,
                eco="C20",
                name="King's Pawn Game",
                variation=None,
                family_id=2,
                parent_id=None,
                pgn="1. e4 e5",
            ),
        ]
    )
    store = OpeningBookStore(tmp_path / "db", create=True, overwrite=True)
    return store, openings


def _seed_node(store: OpeningBookStore, value: int) -> None:
    store.add_positions(
        [
            OpeningPositionRow(
                position_hash=value,
                packed_position=b"\x00" * 34,
                book_depth=8,
                in_book=1,
            )
        ]
    )
    store.add_codes(
        [
            OpeningPositionCodeRow(position_hash=value, eco_id=1, source=2),
            OpeningPositionCodeRow(position_hash=value, eco_id=2, source=2),
        ]
    )
    store.add_stats(
        [
            OpeningStatsRow(
                position_hash=value,
                games=10,
                white_wins=4,
                black_wins=3,
                draws=3,
                score_white=0.55,
                avg_white_elo=2500.0,
                avg_black_elo=2480.0,
                first_year=2018,
                last_year=2026,
            )
        ]
    )
    store.add_yearly(
        [
            OpeningStatsYearlyRow(
                position_hash=value,
                year=2026,
                games=10,
                white_wins=4,
                black_wins=3,
                draws=3,
                score_white=0.55,
                avg_white_elo=2500.0,
                avg_black_elo=2480.0,
            )
        ]
    )
    store.add_moves(
        [
            OpeningMoveRow(
                position_hash=value,
                move_uci=0x1234,
                child_hash=value + 1,
                games=6,
                white_wins=3,
                black_wins=2,
                draws=1,
                score_white=0.5833,
                is_book=1,
            )
        ]
    )
    return


def test_opening_stats_returns_the_book_node_payload(tmp_path):
    with given("a seeded book node"):
        store, _ = _book(tmp_path)
        _seed_node(store, 100)

    with when("the U5 payload is built"):
        payload = opening_stats(store, 100)

    with then("in-book, totals, yearly and moves are present"):
        assert payload["in_book"] is True
        assert payload["games"] == 10
        assert payload["score_white"] == pytest.approx(0.55, abs=1e-6)
        assert payload["yearly"][0]["year"] == 2026
        assert payload["moves"][0]["move_uci"] == 0x1234
    return


def test_opening_stats_for_an_unknown_position_is_explicit(tmp_path):
    with given("an empty book"):
        store, _ = _book(tmp_path)

    with when("an unknown position is queried"):
        payload = opening_stats(store, 999)

    with then("the response is explicitly out of book"):
        assert payload["in_book"] is False
        assert payload["games"] == 0
        assert payload["yearly"] == []
        assert payload["moves"] == []
    return


def test_opening_codes_join_the_dimension_names(tmp_path):
    with given("a node with two codes"):
        store, openings = _book(tmp_path)
        _seed_node(store, 100)

    with when("the U6 payload is built"):
        payload = opening_codes(store, openings, 100)

    with then("both codes resolve to names"):
        assert payload["in_book"] is True
        assert {item["eco"] for item in payload["codes"]} == {"B90", "C20"}
        assert {item["name"] for item in payload["codes"]} == {
            "Sicilian Defense",
            "King's Pawn Game",
        }
    return


def test_opening_codes_for_moves_returns_the_deepest_match(tmp_path):
    with given("a book node after 1.e4"):
        store, openings = _book(tmp_path)
        board = chess.Board()
        board.push_uci("e2e4")
        value = position_hash(board)
        _seed_node(store, value)

    with when("the move sequence is walked"):
        payload = opening_codes_for_moves(store, openings, ["e2e4"])

    with then("the deepest ply and its codes are returned"):
        assert payload["in_book"] is True
        assert payload["deepest_ply"] == 1
        assert {item["eco"] for item in payload["codes"]} == {"B90", "C20"}
        assert len(payload["matches"]) == 1
    return


def test_opening_codes_for_moves_out_of_book(tmp_path):
    with given("an empty book"):
        store, openings = _book(tmp_path)

    with when("a move sequence is walked"):
        payload = opening_codes_for_moves(store, openings, ["e2e4"])

    with then("the result is explicitly out of book"):
        assert payload["in_book"] is False
        assert payload["deepest_ply"] == 0
        assert payload["codes"] == []
    return
