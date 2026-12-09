"""BDD tests for opening-stat aggregation."""

from __future__ import annotations

import pytest

from bdd import given, then, when
from src.search.opening_stats import (
    MoveStatEntry,
    PositionStatEntry,
    aggregate_move_stats,
    aggregate_position_stats,
    aggregate_yearly_stats,
)


def _positions() -> list[PositionStatEntry]:
    return [
        PositionStatEntry(100, 1, 2020, "1-0", 2500, 2400),
        PositionStatEntry(100, 2, 2021, "0-1", 2600, 2500),
        PositionStatEntry(100, 3, 2021, "1/2-1/2", 2400, 2400),
        # The same game repeats the node; it must count once.
        PositionStatEntry(100, 1, 2020, "1-0", 2500, 2400),
        PositionStatEntry(200, 4, 2019, "1-0", 2200, 2100),
    ]


def test_position_stats_count_distinct_games():
    with given("five observations over two nodes, with one repeated game"):
        entries = _positions()

    with when("the aggregate rows are built"):
        rows = aggregate_position_stats(entries)

    with then("the repeated game is counted once"):
        first = next(row for row in rows if row.position_hash == 100)
        assert first.games == 3
        assert first.white_wins == 1
        assert first.black_wins == 1
        assert first.draws == 1
        assert first.score_white == pytest.approx(0.5)
        assert first.avg_white_elo == pytest.approx((2500 + 2600 + 2400) / 3)
        assert first.first_year == 2020
        assert first.last_year == 2021
    return


def test_position_stats_handle_an_empty_corpus():
    with given("no observations"):
        entries: list[PositionStatEntry] = []

    with when("the aggregate rows are built"):
        rows = aggregate_position_stats(entries)

    with then("no rows are produced"):
        assert rows == []
    return


def test_yearly_stats_split_by_year():
    with given("observations in 2020 and 2021"):
        entries = _positions()

    with when("the yearly rows are built"):
        rows = aggregate_yearly_stats(entries)

    with then("each year has its own distinct-game count"):
        by_year = {row.year: row for row in rows if row.position_hash == 100}
        assert by_year[2020].games == 1
        assert by_year[2021].games == 2
        assert by_year[2021].white_wins == 0
        assert by_year[2021].black_wins == 1
        assert by_year[2021].draws == 1
    return


def test_move_stats_count_each_game_once_per_edge():
    with given("continuations with one repeated game and an unplayed edge"):
        entries = [
            MoveStatEntry(100, 0x1111, 101, 1, "1-0", 1),
            MoveStatEntry(100, 0x1111, 101, 2, "0-1", 1),
            MoveStatEntry(100, 0x1111, 101, 1, "1-0", 1),
            MoveStatEntry(100, 0x2222, 102, 3, "1/2-1/2", 0),
        ]

    with when("the move rows are built"):
        rows = aggregate_move_stats(entries)

    with then("the repeated game is collapsed and W/D/L are counted"):
        first = next(row for row in rows if row.move_uci == 0x1111)
        assert first.games == 2
        assert first.white_wins == 1
        assert first.black_wins == 1
        assert first.score_white == pytest.approx(0.5)
        assert first.is_book == 1
        second = next(row for row in rows if row.move_uci == 0x2222)
        assert second.games == 1
        assert second.draws == 1
        assert second.is_book == 0
    return


def test_unknown_results_stay_in_the_game_count_but_are_not_scored():
    with given("a node observed only with unknown results"):
        entries = [
            PositionStatEntry(100, 1, 2020, "*", 2500, 2500),
            PositionStatEntry(100, 2, 2020, "", 2500, 2500),
        ]

    with when("the aggregate row is built"):
        row = aggregate_position_stats(entries)[0]

    with then("games are counted and no result is invented"):
        assert row.games == 2
        assert row.white_wins == 0
        assert row.black_wins == 0
        assert row.draws == 0
        assert row.score_white == 0.0
    return
