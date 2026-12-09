"""BDD tests for the LanceDB ``openings`` dimension store."""

from __future__ import annotations

from bdd import given, then, when
from src.search.openings_store import OpeningsStore
from src.search.schema import OpeningRow


def _row(
    eco_id: int,
    eco: str,
    name: str,
    *,
    variation: str | None = None,
    family_id: int = 0,
    parent_id: int | None = None,
) -> OpeningRow:
    return OpeningRow(
        eco_id=eco_id,
        eco=eco,
        name=name,
        variation=variation,
        family_id=family_id,
        parent_id=parent_id,
        pgn=f"1. {name.lower()}",
    )


def test_add_and_count_openings(tmp_path):
    with given("an empty openings store"):
        store = OpeningsStore(tmp_path / "db", create=True, overwrite=True)
        rows = [
            _row(1, "B90", "Sicilian Defense", family_id=9),
            _row(2, "B90", "Sicilian Defense", variation="Najdorf", family_id=9),
            _row(3, "C20", "King's Pawn Game", family_id=2),
        ]

    with when("three opening rows are added"):
        added = store.add(rows)

    with then("the store reports three rows"):
        assert added == 3
        assert store.count() == 3
    return


def test_get_returns_the_dimension_row(tmp_path):
    with given("a store with a named variation"):
        store = OpeningsStore(tmp_path / "db", create=True, overwrite=True)
        row = _row(17, "B90", "Sicilian Defense", variation="Najdorf", parent_id=1)
        store.add([row])

    with when("the row is fetched by eco_id"):
        fetched = store.get(17)

    with then("all dimension fields survive"):
        assert fetched == row
    return


def test_missing_eco_id_returns_none(tmp_path):
    with given("a store without the requested eco_id"):
        store = OpeningsStore(tmp_path / "db", create=True, overwrite=True)
        store.add([_row(1, "B90", "Sicilian Defense")])

    with when("an absent id is fetched"):
        fetched = store.get(999)

    with then("no row is returned"):
        assert fetched is None
    return


def test_lookup_code_returns_every_name_for_that_code(tmp_path):
    with given("two names under the same ECO code"):
        store = OpeningsStore(tmp_path / "db", create=True, overwrite=True)
        store.add(
            [
                _row(1, "B90", "Sicilian Defense"),
                _row(2, "B90", "Sicilian Defense", variation="Najdorf"),
                _row(3, "C20", "King's Pawn Game"),
            ]
        )

    with when("the code is looked up"):
        rows = store.lookup_code("B90")

    with then("both rows are returned and the other code is excluded"):
        assert {row.eco_id for row in rows} == {1, 2}
        assert all(row.eco == "B90" for row in rows)
    return


def test_lookup_family_returns_the_family_rows(tmp_path):
    with given("a family with two members and an unrelated row"):
        store = OpeningsStore(tmp_path / "db", create=True, overwrite=True)
        store.add(
            [
                _row(1, "B90", "Sicilian Defense", family_id=9),
                _row(2, "B99", "Sicilian Defense", variation="Najdorf", family_id=9),
                _row(3, "C20", "King's Pawn Game", family_id=2),
            ]
        )

    with when("the family is looked up"):
        rows = store.lookup_family(9)

    with then("only the family members are returned"):
        assert {row.eco_id for row in rows} == {1, 2}
    return


def test_unknown_code_returns_no_rows(tmp_path):
    with given("a populated openings store"):
        store = OpeningsStore(tmp_path / "db", create=True, overwrite=True)
        store.add([_row(1, "B90", "Sicilian Defense")])

    with when("an unknown code is looked up"):
        rows = store.lookup_code("Z99")

    with then("the result is empty"):
        assert rows == []
    return
