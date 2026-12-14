"""LanceDB store for the ``games`` display/metadata table."""

from __future__ import annotations

import datetime as dt
from pathlib import Path
from typing import Sequence

import lancedb

from src.search.schema import (
    GameRow,
    code_to_result,
    code_to_split,
    game_rows_to_table,
    game_schema,
)

DEFAULT_TABLE = "games"


def _as_date(value) -> dt.date:
    if isinstance(value, dt.datetime):
        return value.date()
    if isinstance(value, dt.date):
        return value
    if isinstance(value, int):
        return dt.date(1970, 1, 1) + dt.timedelta(days=value)
    if isinstance(value, str) and value:
        return dt.date.fromisoformat(value)
    return dt.date(1970, 1, 1)


def _row_from_arrow(row: dict) -> GameRow:
    return GameRow(
        game_id=int(row["game_id"]),
        header_id=int(row["header_id"]),
        content_hash=bytes(row["content_hash"]),
        n_plies=int(row["n_plies"]),
        dedup_group_size=int(row["dedup_group_size"]),
        white=str(row["white"]),
        black=str(row["black"]),
        white_elo=int(row["white_elo"]),
        black_elo=int(row["black_elo"]),
        result=code_to_result(int(row["result"])),
        utc_date=_as_date(row["utc_date"]),
        year=int(row["year"]),
        event=str(row["event"]),
        site=str(row["site"]),
        round=str(row["round"]),
        eco=str(row["eco"]),
        eco_id=int(row["eco_id"]),
        eco_source=int(row["eco_source"]),
        book_end_ply=int(row["book_end_ply"]),
        start_fen=row["start_fen"],
        moves=tuple(int(move) for move in row["moves"]),
        split=code_to_split(int(row["split"])),
        source_id=int(row["source_id"]),
    )


class GamesStore:
    """One row per game, used for display, metadata and dedup lookups."""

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
                data=game_rows_to_table([]),
                schema=game_schema(),
                mode=mode,
            )
        else:
            self._table = self._db.open_table(table_name)
        return

    @property
    def table(self):
        """The underlying LanceDB table."""
        return self._table

    def add(self, rows: Sequence[GameRow]) -> int:
        """Append game rows."""
        if not rows:
            return 0
        self._table.add(game_rows_to_table(rows))
        return len(rows)

    def count(self) -> int:
        """Number of stored games."""
        return int(self._table.count_rows())

    def get(self, game_id: int) -> GameRow | None:
        """Fetch one game by its content-aware id."""
        rows = (
            self._table.search().where(f"game_id = {int(game_id)}").limit(1).to_list()
        )
        if not rows:
            return None
        return _row_from_arrow(rows[0])

    def get_many(self, game_ids: Sequence[int]) -> dict[int, GameRow]:
        """Fetch a batch of games in one lookup."""
        ids = sorted({int(value) for value in game_ids})
        if not ids:
            return {}
        predicate = "game_id IN (" + ", ".join(str(value) for value in ids) + ")"
        rows = self._table.search().where(predicate).limit(len(ids)).to_list()
        return {int(row["game_id"]): _row_from_arrow(row) for row in rows}

    def get_range(self, offset: int, length: int) -> list[GameRow]:
        """Fetch ``length`` rows starting at the append-order offset.

        Bulk ingest appends the accepted games in order, so a chunk's rows can
        be fetched without building a huge ``game_id IN (...)`` predicate.
        """
        offset = max(0, int(offset))
        length = max(0, int(length))
        if length == 0:
            return []
        stop = min(offset + length, self.count())
        if offset >= stop:
            return []
        arrow = self._table.take_offsets(list(range(offset, stop))).to_arrow()
        return [_row_from_arrow(row) for row in arrow.to_pylist()]

    def update_metadata(self, rows: Sequence[GameRow]) -> int:
        """Upsert game rows on ``game_id`` without touching vector tables."""
        if not rows:
            return 0
        result = (
            self._table.merge_insert("game_id")
            .when_matched_update_all()
            .when_not_matched_insert_all()
            .execute(game_rows_to_table(rows))
        )
        return int(getattr(result, "num_updated_rows", 0) or 0)

    def create_scalar_indexes(self) -> None:
        """Create the id/hash/date lookup indexes."""
        from lancedb.index import BTree, Bitmap

        self._table.create_index("game_id", config=BTree(), replace=True)
        self._table.create_index("header_id", config=BTree(), replace=True)
        self._table.create_index("content_hash", config=BTree(), replace=True)
        self._table.create_index("year", config=BTree(), replace=True)
        self._table.create_index("result", config=Bitmap(), replace=True)
        return

    def optimize(self) -> None:
        """Compact fragments and update indexes."""
        self._table.optimize()
        return

    def close(self) -> None:
        return

    def byte_size(self) -> int:
        """On-disk size in bytes."""
        return sum(
            path.stat().st_size for path in self.path.rglob("*") if path.is_file()
        )
