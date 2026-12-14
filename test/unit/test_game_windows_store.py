"""BDD tests for the LanceDB ``game_windows`` store."""

from __future__ import annotations

import datetime as dt

import numpy as np

from bdd import given, then, when
from src.search.game_windows_store import GameWindowsStore
from src.search.schema import GameWindowRow
from src.search.store import PositionFilter


def _vector(index: int, dim: int = 8) -> np.ndarray:
    value = np.zeros(dim, dtype=np.uint8)
    value[index % dim] = 255
    return value


def _row(
    *,
    game_id: int = 1,
    window_index: int = 0,
    start_ply: int | None = None,
    end_ply: int | None = None,
    n_positions: int = 30,
    vector: np.ndarray | None = None,
    white_elo: int = 2500,
    result: str = "1-0",
) -> GameWindowRow:
    starts = (1, 31, 61, 91)
    ends = (30, 60, 90, 120)
    return GameWindowRow(
        game_id=game_id,
        window_index=window_index,
        start_ply=starts[window_index] if start_ply is None else start_ply,
        end_ply=ends[window_index] if end_ply is None else end_ply,
        n_positions=n_positions,
        vector=_vector(window_index) if vector is None else vector,
        year=2020,
        utc_date=dt.date(2020, 7, 12),
        white_elo=white_elo,
        black_elo=white_elo,
        result=result,
        split="train",
    )


def test_add_and_count_windows(tmp_path):
    with given("an empty game-windows store"):
        store = GameWindowsStore(
            tmp_path / "db", dim=8, dtype="int8", create=True, overwrite=True
        )
        rows = [_row(game_id=index // 2, window_index=index % 2) for index in range(4)]

    with when("four windows are added"):
        added = store.add(rows)

    with then("the store reports four rows"):
        assert added == 4
        assert store.count() == 4
    return


def test_search_returns_the_nearest_window(tmp_path):
    with given("windows with orthogonal code vectors"):
        store = GameWindowsStore(
            tmp_path / "db", dim=8, dtype="int8", create=True, overwrite=True
        )
        rows = [
            _row(game_id=index, window_index=0, vector=_vector(index))
            for index in range(4)
        ]
        store.add(rows)

    with when("the first vector is used as the query"):
        hits = store.search(_vector(0), limit=2)

    with then("the matching window is first and the distance is zero"):
        assert hits[0].game_id == 0
        assert hits[0].window_index == 0
        assert hits[0].distance == 0.0
        assert hits[0].score == 1.0
    return


def test_window_index_filter_restricts_the_search(tmp_path):
    with given("two windows per game"):
        store = GameWindowsStore(
            tmp_path / "db", dim=8, dtype="int8", create=True, overwrite=True
        )
        store.add([_row(game_id=1, window_index=0), _row(game_id=1, window_index=1)])

    with when("window 1 is searched"):
        hits = store.search(_vector(1), limit=10, window_index=1)

    with then("only rows from window 1 are returned"):
        assert hits
        assert {hit.window_index for hit in hits} == {1}
    return


def test_metadata_filters_are_applied(tmp_path):
    with given("windows from weak and strong games"):
        store = GameWindowsStore(
            tmp_path / "db", dim=8, dtype="int8", create=True, overwrite=True
        )
        store.add(
            [
                _row(game_id=1, window_index=0, white_elo=2000),
                _row(game_id=2, window_index=0, white_elo=2700),
            ]
        )

    with when("searching with a minimum Elo filter"):
        hits = store.search(_vector(0), limit=10, filter=PositionFilter(min_elo=2500))

    with then("only the strong game is returned"):
        assert {hit.game_id for hit in hits} == {2}
    return


def test_unknown_window_index_returns_nothing(tmp_path):
    with given("a populated game-windows store"):
        store = GameWindowsStore(
            tmp_path / "db", dim=8, dtype="int8", create=True, overwrite=True
        )
        store.add([_row()])

    with when("an out-of-range window index is searched"):
        hits = store.search(_vector(0), limit=10, window_index=7)

    with then("no rows match"):
        assert hits == []
    return


def test_signature_index_supports_search(tmp_path):
    with given("a game-windows store with several rows"):
        store = GameWindowsStore(
            tmp_path / "db", dim=8, dtype="int8", create=True, overwrite=True
        )
        store.add(
            [
                _row(game_id=index, window_index=0, vector=_vector(index))
                for index in range(4)
            ]
        )

    with when("the Hamming signature index is created and searched"):
        store.create_signature_index(num_partitions=2)
        hits = store.search(_vector(0), limit=2)

    with then("the exact match is still first"):
        assert hits[0].game_id == 0
        assert hits[0].distance == 0.0
    return


def test_hit_keeps_window_boundaries_and_metadata(tmp_path):
    with given("a partial second window"):
        store = GameWindowsStore(
            tmp_path / "db", dim=8, dtype="int8", create=True, overwrite=True
        )
        store.add([_row(window_index=1, n_positions=15)])

    with when("the window is searched"):
        hit = store.search(_vector(1), limit=1)[0]

    with then("the partial range is preserved"):
        assert hit.start_ply == 31
        assert hit.end_ply == 60
        assert hit.n_positions == 15
        assert hit.utc_date == dt.date(2020, 7, 12)
        assert hit.result == "1-0"
        assert hit.split == "train"
    return
