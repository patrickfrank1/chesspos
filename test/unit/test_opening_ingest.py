"""BDD tests for deriving opening observations from ingested games."""

from __future__ import annotations

from pathlib import Path

import pytest

from bdd import given, then, when
from src.search.ingest import record_segments
from src.search.moves import pack_move
from src.search.opening_book_store import OpeningBookStore
from src.search.opening_ingest import (
    opening_observations,
    write_opening_batch,
)
from src.search.pgn import scan_pgn
from src.search.schema import OpeningPositionRow


def _pgn(moves: str, **headers: str) -> str:
    values = {
        "Event": "Test",
        "Site": "Test",
        "Date": "2026.12.09",
        "Round": "1",
        "White": "Alice",
        "Black": "Bob",
        "Result": "1-0",
        "WhiteElo": "2500",
        "BlackElo": "2400",
    }
    values.update(headers)
    block = "\n".join(f'[{key} "{value}"]' for key, value in values.items())
    return f"{block}\n\n{moves}\n"


def _write(path: Path, games: list[str]) -> Path:
    path.write_text("\n\n".join(games) + "\n", encoding="utf-8")
    return path


def _book(tmp_path: Path, hashes: list[int]) -> OpeningBookStore:
    store = OpeningBookStore(tmp_path / "book", create=True, overwrite=True)
    store.add_positions(
        [
            OpeningPositionRow(
                position_hash=value,
                packed_position=b"\x00" * 34,
                book_depth=index + 1,
                in_book=1,
            )
            for index, value in enumerate(hashes)
        ]
    )
    return store


def test_opening_observations_cover_the_book_prefix(tmp_path):
    with given("a three-ply game whose first two positions are book nodes"):
        path = _write(tmp_path / "sample.pgn", [_pgn("1. e4 e5 2. Nf3")])
        record = scan_pgn(path).records[0]
        _, hashes = record_segments(record)
        book_hashes = {hashes[0], hashes[1]}

    with when("the opening observations are derived"):
        batch = opening_observations(record, hashes, book_hashes)

    with then("the occurrences cover plies one and two"):
        assert [row.ply for row in batch.occurrences] == [1, 2]
        assert [row.position_hash for row in batch.occurrences] == [
            hashes[0],
            hashes[1],
        ]
        assert [row.game_id for row in batch.occurrences] == [
            record.game_id,
            record.game_id,
        ]

    with then("the position entries carry the game metadata"):
        assert [entry.position_hash for entry in batch.positions] == [
            hashes[0],
            hashes[1],
        ]
        assert {entry.result for entry in batch.positions} == {"1-0"}
        assert {entry.year for entry in batch.positions} == {2026}
        assert {entry.white_elo for entry in batch.positions} == {2500}
        assert {entry.black_elo for entry in batch.positions} == {2400}

    with then("the continuation edges point at the next position"):
        assert [entry.move_uci for entry in batch.moves] == [
            pack_move("e7e5"),
            pack_move("g1f3"),
        ]
        assert [entry.child_hash for entry in batch.moves] == [hashes[1], hashes[2]]
        assert [entry.is_book for entry in batch.moves] == [1, 0]
    return


def test_opening_observations_skip_games_outside_the_book(tmp_path):
    with given("a game and an empty book"):
        path = _write(tmp_path / "sample.pgn", [_pgn("1. e4 e5 2. Nf3")])
        record = scan_pgn(path).records[0]
        _, hashes = record_segments(record)

    with when("the opening observations are derived"):
        batch = opening_observations(record, hashes, set())

    with then("nothing is observed"):
        assert batch.occurrences == ()
        assert batch.positions == ()
        assert batch.moves == ()
    return


def test_opening_observations_omit_the_final_continuation(tmp_path):
    with given("a game whose every position is a book node"):
        path = _write(tmp_path / "sample.pgn", [_pgn("1. e4 e5 2. Nf3")])
        record = scan_pgn(path).records[0]
        _, hashes = record_segments(record)

    with when("the opening observations are derived"):
        batch = opening_observations(record, hashes, set(hashes))

    with then("all three positions occur but the last has no continuation"):
        assert [row.ply for row in batch.occurrences] == [1, 2, 3]
        assert [entry.move_uci for entry in batch.moves] == [
            pack_move("e7e5"),
            pack_move("g1f3"),
        ]
    return


def test_write_opening_batch_populates_occurrences_stats_and_moves(tmp_path):
    with given("a game whose first two positions are book nodes"):
        path = _write(tmp_path / "sample.pgn", [_pgn("1. e4 e5 2. Nf3")])
        record = scan_pgn(path).records[0]
        _, hashes = record_segments(record)
        store = _book(tmp_path, hashes[:2])
        batch = opening_observations(record, hashes, {hashes[0], hashes[1]})

    with when("the batch is written to the opening store"):
        written = write_opening_batch(store, [batch])

    with then("the occurrences and aggregate counts are stored"):
        assert written.occurrences == 2
        assert written.stats == 2
        assert written.yearly == 2
        assert written.moves == 2
        assert len(store.occurrences_for(hashes[0])) == 1
        assert store.count_occurrences() == 2

    with then("the overall stats count the game once per node"):
        stats = store.stats_for(hashes[0])
        assert stats is not None
        assert stats.games == 1
        assert stats.white_wins == 1
        assert stats.black_wins == 0
        assert stats.draws == 0
        assert stats.score_white == pytest.approx(1.0)
        assert stats.avg_white_elo == pytest.approx(2500.0)
        assert stats.avg_black_elo == pytest.approx(2400.0)
        assert stats.first_year == 2026
        assert stats.last_year == 2026

    with then("the yearly row records the year"):
        yearly = store.yearly_for(hashes[0])
        assert len(yearly) == 1
        assert yearly[0].year == 2026
        assert yearly[0].games == 1

    with then("the continuation edge carries the move and child hash"):
        moves = store.moves_for(hashes[0])
        assert len(moves) == 1
        assert moves[0].move_uci == pack_move("e7e5")
        assert moves[0].child_hash == hashes[1]
        assert moves[0].is_book == 1
        assert moves[0].games == 1
    return


def test_write_opening_batch_merges_with_existing_stats(tmp_path):
    with given("two games meeting at the same first book node"):
        path = _write(
            tmp_path / "sample.pgn",
            [
                _pgn("1. e4 e5 2. Nf3"),
                _pgn(
                    "1. e4 c5 2. Nf3",
                    White="Carol",
                    Black="Dave",
                    Result="0-1",
                    WhiteElo="2200",
                    BlackElo="2300",
                ),
            ],
        )
        first, second = scan_pgn(path).records
        _, first_hashes = record_segments(first)
        _, second_hashes = record_segments(second)
        assert first_hashes[0] == second_hashes[0]
        store = _book(tmp_path, [first_hashes[0]])
        first_batch = opening_observations(first, first_hashes, {first_hashes[0]})
        second_batch = opening_observations(second, second_hashes, {second_hashes[0]})

    with when("both batches are written separately"):
        write_opening_batch(store, [first_batch])
        write_opening_batch(store, [second_batch])

    with then("the node counts both games without duplicate stat rows"):
        stats = store.stats_for(first_hashes[0])
        assert stats is not None
        assert stats.games == 2
        assert stats.white_wins == 1
        assert stats.black_wins == 1
        assert stats.score_white == pytest.approx(0.5)
        assert stats.avg_white_elo == pytest.approx((2500 + 2200) / 2)
        assert stats.avg_black_elo == pytest.approx((2400 + 2300) / 2)
        assert stats.first_year == 2026
        assert stats.last_year == 2026

    with then("both continuations are kept as separate edges"):
        moves = store.moves_for(first_hashes[0])
        assert {row.move_uci for row in moves} == {
            pack_move("e7e5"),
            pack_move("c7c5"),
        }
        assert all(row.games == 1 for row in moves)

    with then("the yearly row still counts the year once"):
        yearly = store.yearly_for(first_hashes[0])
        assert len(yearly) == 1
        assert yearly[0].games == 2
    return
