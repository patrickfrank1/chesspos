"""DuckDB analytics over the columnar Arrow/Lance tables (U3)."""

from __future__ import annotations

from pathlib import Path
from typing import Mapping, Sequence

import duckdb
import pyarrow as pa


class AnalyticsDB:
    """A small DuckDB session with registered LanceDB/Arrow tables.

    Serving queries stay on LanceDB; this is the ad-hoc group-by/aggregation
    path from plan D13. Callers register the tables they need; the registered
    Arrow representation is the same columns the serving tables expose.
    """

    def __init__(self, path: str | Path | None = None) -> None:
        self.path = None if path is None else Path(path)
        self._conn = duckdb.connect(":memory:" if self.path is None else str(self.path))

    def register(
        self, name: str, table, *, columns: Sequence[str] | None = None
    ) -> None:
        """Register an Arrow table or a LanceDB table under ``name``.

        Pass ``columns`` to project away vector columns; DuckDB does not accept
        the fixed-size list vector type for ad-hoc relational queries.
        """
        arrow = table.to_arrow() if hasattr(table, "to_arrow") else table
        if not isinstance(arrow, pa.Table):
            raise TypeError("table must be a pyarrow Table or a LanceDB table")
        if columns is not None:
            arrow = arrow.select(list(columns))
        self._conn.register(name, arrow)
        return

    def query(self, sql: str) -> pa.Table:
        """Run SQL and return an Arrow table."""
        return self._conn.sql(sql).to_arrow_table()

    def group_by(
        self,
        table_name: str,
        *,
        group_by: Sequence[str],
        aggregates: Mapping[str, str],
        filters: str | None = None,
        order_by: Sequence[str] | None = None,
    ) -> pa.Table:
        """Build a grouped aggregate over a registered table.

        ``filters`` and the aggregate expressions are SQL fragments supplied
        by the caller (the local analytics path), not untrusted input.
        """
        if not group_by:
            raise ValueError("at least one group-by column is required")
        if not aggregates:
            raise ValueError("at least one aggregate is required")
        selected = list(group_by) + [
            f"{expression} AS {alias}" for alias, expression in aggregates.items()
        ]
        sql = f"SELECT {', '.join(selected)} FROM {table_name}"
        if filters:
            sql += f" WHERE {filters}"
        sql += f" GROUP BY {', '.join(group_by)}"
        ordering = list(order_by or group_by)
        sql += f" ORDER BY {', '.join(ordering)}"
        return self.query(sql)

    def close(self) -> None:
        self._conn.close()
        return

    def __enter__(self) -> "AnalyticsDB":
        return self

    def __exit__(self, exc_type, exc_value, traceback) -> bool:
        self.close()
        return False
