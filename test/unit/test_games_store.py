"""BDD tests for the LanceDB ``games`` store."""

from __future__ import annotations

from typing import Any

import datetime as dt

from bdd import given, then, when
from src.search.games_store import GamesStore
from src.search.schema import OP_ECO_SOURCE_HEADER, GameRow


def _row(**overrides) -> GameRow:
    values: dict[str, Any] = dict(
        game_id=0x0123456789ABCDEF,
        header_id=0x0FEDCBA987654321,
        content_hash=b"\x01" * 16,
        n_plies=40,
        dedup_group_size=1,
        white="Carlsen, Magnus",
        black="Nakamura, Hikaru",
        white_elo=2850,
        black_elo=2800,
        result="1-0",
        utc_date=dt.date(2020, 7, 12),
        year=2020,
        event="Test",
        site="Test",
        round="1",
        eco="B90",
        eco_id=4,
        eco_source=OP_ECO_SOURCE_HEADER,
        book_end_ply=12,
        start_fen=None,
        moves=(0x1100, 0x2200, 0x3300),
        split="train",
        source_id=1,
    )
    values.update(overrides)
    return GameRow(**values)


def test_add_and_count_games(tmp_path):
    with given("an empty games store"):
        store = GamesStore(tmp_path / "db", create=True, overwrite=True)
        rows = [_row(game_id=index) for index in range(3)]

    with when("three games are added"):
        added = store.add(rows)

    with then("the store reports three rows"):
        assert added == 3
        assert store.count() == 3
    return


def test_get_returns_the_full_row(tmp_path):
    with given("a store with a single game"):
        store = GamesStore(tmp_path / "db", create=True, overwrite=True)
        row = _row()
        store.add([row])

    with when("the game is fetched by id"):
        fetched = store.get(row.game_id)

    with then("the ids, hash, moves and metadata survive"):
        assert fetched is not None
        assert fetched.game_id == row.game_id
        assert fetched.header_id == row.header_id
        assert fetched.content_hash == row.content_hash
        assert tuple(fetched.moves) == tuple(row.moves)
        assert fetched.eco == row.eco
        assert fetched.book_end_ply == row.book_end_ply
    return


def test_missing_game_returns_none(tmp_path):
    with given("a store without the requested game"):
        store = GamesStore(tmp_path / "db", create=True, overwrite=True)
        store.add([_row(game_id=1)])

    with when("an absent id is fetched"):
        fetched = store.get(999)

    with then("no row is returned"):
        assert fetched is None
    return


def test_batch_get_is_one_lookup_and_preserves_ids(tmp_path):
    with given("a store with four games"):
        store = GamesStore(tmp_path / "db", create=True, overwrite=True)
        rows = [_row(game_id=index, n_plies=20 + index) for index in range(4)]
        store.add(rows)

    with when("two ids are fetched together"):
        fetched = store.get_many([3, 1])

    with then("the batch returns exactly those games"):
        assert set(fetched) == {1, 3}
        assert fetched[3].n_plies == 23
        assert fetched[1].n_plies == 21
    return


def test_metadata_upsert_does_not_touch_the_moves(tmp_path):
    with given("a game with a known move list"):
        store = GamesStore(tmp_path / "db", create=True, overwrite=True)
        row = _row(moves=(0x1100, 0x2200, 0x3300))
        store.add([row])

    with when("only the player names and elo are corrected"):
        patch = _row(
            white="Carlsen, M.",
            black="Nakamura, H.",
            white_elo=2860,
            black_elo=2810,
        )
        store.update_metadata([patch])
        fetched = store.get(row.game_id)

    with then("the metadata changes and the content columns are untouched"):
        assert fetched is not None
        assert fetched.white == "Carlsen, M."
        assert fetched.black_elo == 2810
        assert tuple(fetched.moves) == (0x1100, 0x2200, 0x3300)
        assert fetched.content_hash == row.content_hash
        assert fetched.header_id == row.header_id
    return


def test_content_hash_and_header_id_are_indexable_columns(tmp_path):
    with given("a game store"):
        store = GamesStore(tmp_path / "db", create=True, overwrite=True)
        store.add([_row()])

    with when("the scalar indexes are created"):
        store.create_scalar_indexes()

    with then("the store remains queryable"):
        assert store.count() == 1
        assert store.get(0x0123456789ABCDEF) is not None
    return


def test_rows_roundtrip_through_the_store(tmp_path):
    with given("rows with nullable start FEN and different skill levels"):
        store = GamesStore(tmp_path / "db", create=True, overwrite=True)
        rows = [
            _row(
                game_id=1,
                start_fen="rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1",
            ),
            _row(game_id=2, start_fen=None, result="0-1", split="test"),
        ]

    with when("the rows are stored and fetched"):
        store.add(rows)
        first = store.get(1)
        second = store.get(2)

    with then("the nullable and code columns are preserved"):
        assert first is not None and second is not None
        assert first.start_fen is not None
        assert second.start_fen is None
        assert second.result == "0-1"
        assert second.split == "test"
    return


def test_get_range_returns_append_order_rows(tmp_path):
    with given("four games appended in order"):
        store = GamesStore(tmp_path / "db", create=True, overwrite=True)
        store.add([_row(game_id=index, white=f"W{index}") for index in range(4)])

    with when("a two-row window is fetched by offset"):
        rows = store.get_range(1, 2)

    with then("the append-order rows are returned"):
        assert [row.game_id for row in rows] == [1, 2]
        assert [row.white for row in rows] == ["W1", "W2"]

    with then("an out-of-range window is empty"):
        assert store.get_range(10, 2) == []
    return
