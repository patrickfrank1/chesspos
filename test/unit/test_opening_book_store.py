"""BDD tests for the opening book/code/statistics stores."""

from __future__ import annotations

from bdd import given, then, when
from src.search.opening_book_store import OpeningBookStore
from src.search.schema import (
    OpeningMoveRow,
    OpeningOccurrenceRow,
    OpeningPositionCodeRow,
    OpeningPositionRow,
    OpeningStatsRow,
    OpeningStatsYearlyRow,
)


def _node(position_hash: int = 100, depth: int = 8) -> OpeningPositionRow:
    return OpeningPositionRow(
        position_hash=position_hash,
        packed_position=b"\x00" * 34,
        book_depth=depth,
        in_book=1,
    )


def test_node_and_code_lookup(tmp_path):
    with given("a book store with one node carrying two codes"):
        store = OpeningBookStore(tmp_path / "db", create=True, overwrite=True)
        store.add_positions([_node()])
        store.add_codes(
            [
                OpeningPositionCodeRow(position_hash=100, eco_id=1, source=2),
                OpeningPositionCodeRow(position_hash=100, eco_id=2, source=2),
            ]
        )

    with when("the node and its codes are fetched"):
        node = store.node(100)
        codes = store.codes_for(100)

    with then("the node and both many-to-many code rows are returned"):
        assert node == _node()
        assert {code.eco_id for code in codes} == {1, 2}
        assert store.count_positions() == 1
        assert store.count_codes() == 2
    return


def test_missing_node_returns_none(tmp_path):
    with given("an empty book store"):
        store = OpeningBookStore(tmp_path / "db", create=True, overwrite=True)

    with when("an unknown hash is looked up"):
        node = store.node(999)

    with then("no node is returned"):
        assert node is None
    return


def test_stats_yearly_and_moves_roundtrip(tmp_path):
    with given("a populated stats store"):
        store = OpeningBookStore(tmp_path / "db", create=True, overwrite=True)
        store.add_stats(
            [
                OpeningStatsRow(
                    position_hash=100,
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
                    position_hash=100,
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
                    position_hash=100,
                    move_uci=0x1234,
                    child_hash=101,
                    games=6,
                    white_wins=3,
                    black_wins=2,
                    draws=1,
                    score_white=0.5833,
                    is_book=1,
                ),
                OpeningMoveRow(
                    position_hash=100,
                    move_uci=0x5678,
                    child_hash=102,
                    games=4,
                    white_wins=1,
                    black_wins=1,
                    draws=2,
                    score_white=0.5,
                    is_book=0,
                ),
            ]
        )

    with when("the aggregates are fetched"):
        stats = store.stats_for(100)
        yearly = store.yearly_for(100)
        moves = store.moves_for(100)

    with then("the rows and their values survive"):
        assert stats is not None and stats.games == 10
        assert yearly[0].year == 2026
        assert {move.move_uci for move in moves} == {0x1234, 0x5678}
        assert store.count_stats() == 1
    return


def test_occurrences_match_stats_game_counts(tmp_path):
    with given("two occurrences and a stats row for the same node"):
        store = OpeningBookStore(tmp_path / "db", create=True, overwrite=True)
        store.add_positions([_node()])
        store.add_occurrences(
            [
                OpeningOccurrenceRow(position_hash=100, game_id=1, ply=8),
                OpeningOccurrenceRow(position_hash=100, game_id=2, ply=8),
            ]
        )
        store.add_stats(
            [
                OpeningStatsRow(
                    position_hash=100,
                    games=2,
                    white_wins=1,
                    black_wins=1,
                    draws=0,
                    score_white=0.5,
                    avg_white_elo=2500.0,
                    avg_black_elo=2500.0,
                    first_year=2020,
                    last_year=2020,
                )
            ]
        )

    with when("the occurrences and stats are read"):
        occurrences = store.occurrences_for(100)
        stats = store.stats_for(100)

    with then("the distinct game count agrees"):
        assert len({row.game_id for row in occurrences}) == 2
        assert stats is not None and stats.games == 2
        assert store.count_occurrences() == 2
    return


def test_scalar_indexes_and_optimize_keep_the_store_queryable(tmp_path):
    with given("a small populated book store"):
        store = OpeningBookStore(tmp_path / "db", create=True, overwrite=True)
        store.add_positions([_node()])

    with when("indexes are created and the tables optimized"):
        store.create_scalar_indexes()
        store.optimize()

    with then("lookups still work"):
        assert store.node(100) is not None
        assert store.node(999) is None
    return


def test_all_stats_yearly_and_moves_return_the_tables(tmp_path):
    with given("a book store with one stats, yearly and move row"):
        store = OpeningBookStore(tmp_path / "db", create=True, overwrite=True)
        store.add_stats(
            [
                OpeningStatsRow(
                    position_hash=100,
                    games=2,
                    white_wins=1,
                    black_wins=1,
                    draws=0,
                    score_white=0.5,
                    avg_white_elo=2500.0,
                    avg_black_elo=2400.0,
                    first_year=2020,
                    last_year=2021,
                )
            ]
        )
        store.add_yearly(
            [
                OpeningStatsYearlyRow(
                    position_hash=100,
                    year=2021,
                    games=1,
                    white_wins=1,
                    black_wins=0,
                    draws=0,
                    score_white=1.0,
                    avg_white_elo=2500.0,
                    avg_black_elo=2400.0,
                )
            ]
        )
        store.add_moves(
            [
                OpeningMoveRow(
                    position_hash=100,
                    move_uci=0x1234,
                    child_hash=101,
                    games=1,
                    white_wins=1,
                    black_wins=0,
                    draws=0,
                    score_white=1.0,
                    is_book=1,
                )
            ]
        )

    with when("the tables are loaded in bulk"):
        stats = store.all_stats()
        yearly = store.all_yearly()
        moves = store.all_moves()

    with then("every row is returned with the same values"):
        assert [row.position_hash for row in stats] == [100]
        assert stats[0].games == 2
        assert [row.year for row in yearly] == [2021]
        assert [row.move_uci for row in moves] == [0x1234]
    return
