"""BDD tests for the DuckDB analytics path."""

from __future__ import annotations

import pyarrow as pa
import pytest

from bdd import given, then, when
from position_support import make_position_row
from src.search.analytics import AnalyticsDB
from src.search.lancedb_store import LancePositionStore


def _table() -> pa.Table:
    return pa.table(
        {
            "year": pa.array([2020, 2020, 2021, 2021], pa.uint16()),
            "result": pa.array([1, 3, 1, 2], pa.uint8()),
            "white_elo": pa.array([2500, 2400, 2600, 2300], pa.uint16()),
        }
    )


def test_query_returns_an_arrow_table():
    with given("a registered positions table"):
        db = AnalyticsDB()
        db.register("positions", _table())

    with when("a simple count is queried"):
        result = db.query("SELECT count(*) AS rows FROM positions")

    with then("the result is an Arrow table"):
        assert result.column("rows").to_pylist() == [4]
        db.close()
    return


def test_group_by_and_filter():
    with given("rows from two years with mixed results"):
        db = AnalyticsDB()
        db.register("positions", _table())

    with when("white wins are grouped by year"):
        result = db.group_by(
            "positions",
            group_by=["year"],
            aggregates={"games": "count(*)", "avg_elo": "avg(white_elo)"},
            filters="result = 1",
            order_by=["year"],
        )

    with then("only winning rows contribute to each year"):
        assert result.column("year").to_pylist() == [2020, 2021]
        assert result.column("games").to_pylist() == [1, 1]
        assert result.column("avg_elo").to_pylist() == pytest.approx([2500.0, 2600.0])
        db.close()
    return


def test_group_by_requires_keys_and_aggregates():
    with given("an analytics session"):
        db = AnalyticsDB()

    with when("an empty group-by or aggregate list is supplied"):
        with pytest.raises(ValueError):
            db.group_by("positions", group_by=[], aggregates={"n": "count(*)"})
        with pytest.raises(ValueError):
            db.group_by("positions", group_by=["year"], aggregates={})

    with then("the request is rejected"):
        db.close()
    return


def test_a_lance_table_can_be_registered(tmp_path):
    with given("a tiny LanceDB position table"):
        store = LancePositionStore(tmp_path / "db", dim=8, create=True, overwrite=True)
        store.add([make_position_row(game_id=index, ply=1) for index in range(3)])
        db = AnalyticsDB()

    with when("the Lance table is registered and queried"):
        db.register(
            "positions",
            store.table,
            columns=[
                "game_id",
                "ply",
                "year",
                "white_elo",
                "black_elo",
                "result",
                "split",
                "n_pieces",
            ],
        )
        result = db.query("SELECT count(*) AS rows FROM positions")

    with then("the table rows are visible to DuckDB"):
        assert result.column("rows").to_pylist() == [3]
        db.close()
    return


def test_context_manager_closes_the_session():
    with given("an analytics session used as a context manager"):
        with AnalyticsDB() as db:
            db.register("positions", _table())
            rows = db.query("SELECT count(*) FROM positions").column(0).to_pylist()

    with then("the query ran and the session was closed"):
        assert rows == [4]
    return
