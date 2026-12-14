"""LanceDB store for the authoritative ``openings`` dimension."""

from __future__ import annotations

from pathlib import Path
from typing import Sequence

import lancedb

from src.search.schema import OpeningRow, opening_rows_to_table, opening_schema

DEFAULT_TABLE = "openings"


def _row_from_arrow(row: dict) -> OpeningRow:
    return OpeningRow(
        eco_id=int(row["eco_id"]),
        eco=str(row["eco"]),
        name=str(row["name"]),
        variation=row["variation"],
        family_id=int(row["family_id"]),
        parent_id=row["parent_id"],
        pgn=str(row["pgn"]),
    )


class OpeningsStore:
    """The ECO/opening dimension table (§5.3)."""

    def __init__(
        self,
        path: str | Path,
        *,
        create: bool = False,
        overwrite: bool = False,
        table_name: str = DEFAULT_TABLE,
    ) -> None:
        self.path = Path(path)
        self.table_name = table_name
        self._db = lancedb.connect(str(self.path))
        if create:
            mode = "overwrite" if overwrite else "create"
            self._table = self._db.create_table(
                table_name,
                data=opening_rows_to_table([]),
                schema=opening_schema(),
                mode=mode,
            )
        else:
            self._table = self._db.open_table(table_name)
        return

    @property
    def table(self):
        """The underlying LanceDB table."""
        return self._table

    def add(self, rows: Sequence[OpeningRow]) -> int:
        """Append opening dimension rows."""
        if not rows:
            return 0
        self._table.add(opening_rows_to_table(rows))
        return len(rows)

    def count(self) -> int:
        """Number of opening rows."""
        return int(self._table.count_rows())

    def get(self, eco_id: int) -> OpeningRow | None:
        """Fetch one opening by stable id."""
        rows = self._table.search().where(f"eco_id = {int(eco_id)}").limit(1).to_list()
        if not rows:
            return None
        return _row_from_arrow(rows[0])

    def lookup_code(self, eco: str) -> list[OpeningRow]:
        """Return every opening row carrying an ECO code."""
        escaped = str(eco).replace("'", "''")
        rows = self._table.search().where(f"eco = '{escaped}'").to_list()
        return [_row_from_arrow(row) for row in rows]

    def lookup_family(self, family_id: int) -> list[OpeningRow]:
        """Return every opening row in a family."""
        rows = self._table.search().where(f"family_id = {int(family_id)}").to_list()
        return [_row_from_arrow(row) for row in rows]

    def all_rows(self) -> list[OpeningRow]:
        """Return the whole opening dimension."""
        return [_row_from_arrow(row) for row in self._table.to_arrow().to_pylist()]

    def create_scalar_indexes(self) -> None:
        """Index the stable keys and the filtering columns."""
        from lancedb.index import BTree

        self._table.create_index("eco_id", config=BTree(), replace=True)
        self._table.create_index("eco", config=BTree(), replace=True)
        self._table.create_index("family_id", config=BTree(), replace=True)
        return

    def optimize(self) -> None:
        """Compact fragments and update indexes."""
        self._table.optimize()
        return

    def close(self) -> None:
        return
