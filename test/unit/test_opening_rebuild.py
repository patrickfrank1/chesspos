"""BDD tests for rebuilding opening tables from the final games table."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import pytest

from bdd import given, then, when
from src.search.ingest import record_segments, record_to_game_row
from src.search.moves import pack_moves, unpack_move_object
from src.search.opening_book_store import OpeningBookStore
from src.search.opening_rebuild import rebuild_opening_tables
from src.search.pgn import scan_pgn
from src.search.schema import OpeningPositionCodeRow, OpeningPositionRow


def _pgn(moves: str, **headers: str) -> str:
    values = {
        "Event": "Test",
        "Site": "Test",
        "Date": "2024.01.01",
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


def _setup(tmp_path):
    from src.search.games_store import GamesStore

    path = _write(
        tmp_path / "sample.pgn",
        [
            _pgn("1. e4 e5 2. Nf3 Nc6", Result="1-0"),
            _pgn(
                "1. e4 e5 2. Nc3 Nc6",
                White="Carol",
                Black="Dave",
                Result="0-1",
                WhiteElo="2300",
                BlackElo="2200",
            ),
        ],
    )
    records = scan_pgn(path).records
    first_hashes = record_segments(records[0])[1]
    second_hashes = record_segments(records[1])[1]
    assert first_hashes[:2] == second_hashes[:2]
    db = tmp_path / "db"
    games = GamesStore(db, create=True, overwrite=True)
    rows = [replace(record_to_game_row(record), book_end_ply=2) for record in records]
    games.add(rows)
    book = OpeningBookStore(tmp_path / "book", create=True, overwrite=True)
    book.add_positions(
        [
            OpeningPositionRow(
                position_hash=first_hashes[index],
                packed_position=b"\x00" * 34,
                book_depth=index + 1,
                in_book=1,
            )
            for index in range(2)
        ]
    )
    book.add_codes(
        [OpeningPositionCodeRow(position_hash=first_hashes[0], eco_id=5, source=2)]
    )
    day = replace(rows[0]).utc_date
    from src.search.schema import OpeningOccurrenceRow, OpeningStatsRow

    book.add_occurrences([OpeningOccurrenceRow(position_hash=999, game_id=999, ply=1)])
    book.add_stats(
        [
            OpeningStatsRow(
                position_hash=999,
                games=5,
                white_wins=5,
                black_wins=0,
                draws=0,
                score_white=1.0,
                avg_white_elo=1000.0,
                avg_black_elo=1000.0,
                first_year=2000,
                last_year=2000,
            )
        ]
    )
    del day
    return db, tmp_path / "book", first_hashes, second_hashes, book


def test_rebuild_opening_tables_recomputes_from_final_games(tmp_path):
    with given("a games table and a book with stale opening rows"):
        db, book_path, first_hashes, second_hashes, book = _setup(tmp_path)

    with when("the opening tables are rebuilt"):
        result = rebuild_opening_tables(db, book_path, workers=0)

    with then("stale rows are replaced by the final games' observations"):
        assert result.games == 2
        assert result.occurrences == 4
        assert result.stats == 2
        assert result.yearly == 2
        assert result.moves == 3
        rebuilt = OpeningBookStore(book_path)
        assert rebuilt.count_positions() == 2
        assert rebuilt.count_codes() == 1
        assert rebuilt.count_occurrences() == 4
        assert rebuilt.stats_for(999) is None
        stats = rebuilt.stats_for(first_hashes[0])
        assert stats is not None
        assert stats.games == 2
        assert stats.white_wins == 1
        assert stats.black_wins == 1
        assert stats.draws == 0
        assert stats.score_white == pytest.approx(0.5)
        assert stats.avg_white_elo == pytest.approx((2500 + 2300) / 2)
        assert stats.avg_black_elo == pytest.approx((2400 + 2200) / 2)
        assert stats.first_year == 2024
        assert stats.last_year == 2024

    with then("yearly and continuation rows are rebuilt with book flags"):
        yearly = rebuilt.yearly_for(first_hashes[0])
        assert len(yearly) == 1
        assert yearly[0].games == 2
        first_moves = rebuilt.moves_for(first_hashes[0])
        assert len(first_moves) == 1
        assert first_moves[0].move_uci == pack_moves(["e7e5"])[0]
        assert first_moves[0].child_hash == first_hashes[1]
        assert first_moves[0].is_book == 1
        assert first_moves[0].games == 2
        second_moves = rebuilt.moves_for(first_hashes[1])
        assert len(second_moves) == 2
        assert {row.games for row in second_moves} == {1}
        assert {row.is_book for row in second_moves} == {0}
        assert {row.child_hash for row in second_moves} == {
            first_hashes[2],
            second_hashes[2],
        }
    return


def test_rebuild_opening_tables_parallel_matches_sequential(tmp_path):
    with given("the same small database rebuilt with two workers"):
        db, book_path, _, _, _ = _setup(tmp_path)

    with when("the opening tables are rebuilt in parallel"):
        result = rebuild_opening_tables(db, book_path, workers=2)

    with then("the counts match the sequential result"):
        assert result.games == 2
        assert result.occurrences == 4
        assert result.stats == 2
        assert result.yearly == 2
        assert result.moves == 3
    return


def test_unpack_move_object_roundtrips_promotion_and_castling():
    with given("packed promotion and castling move codes"):
        codes = pack_moves(["e7e8q", "e1g1"])

    with when("the codes are unpacked as chess Move objects"):
        moves = [unpack_move_object(code) for code in codes]

    with then("the move coordinates and promotions match"):
        assert [move.uci() for move in moves] == ["e7e8q", "e1g1"]
    return
