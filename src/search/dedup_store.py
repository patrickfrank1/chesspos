"""LanceDB stores for ``game_content`` and ``game_aliases`` (§5.7)."""

from __future__ import annotations

import datetime as dt
from pathlib import Path
from typing import Iterable, Sequence

import lancedb
import pyarrow as pa

from src.search.dedup import SortedHashSet
from src.search.schema import (
    GameAliasRow,
    GameContentRow,
    game_alias_schema,
    game_content_schema,
)

CONTENT_TABLE = "game_content"
ALIAS_TABLE = "game_aliases"
INGEST_TABLE = "ingest_batches"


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


def _content_from_arrow(row: dict) -> GameContentRow:
    return GameContentRow(
        content_hash=bytes(row["content_hash"]),
        canonical_game_id=int(row["canonical_game_id"]),
        n_variants=int(row["n_variants"]),
        n_plies=int(row["n_plies"]),
        first_seen=_as_date(row["first_seen"]),
        last_seen=_as_date(row["last_seen"]),
    )


def _alias_from_arrow(row: dict) -> GameAliasRow:
    return GameAliasRow(
        alias_game_id=int(row["alias_game_id"]),
        canonical_game_id=int(row["canonical_game_id"]),
        content_hash=bytes(row["content_hash"]),
        source=str(row["source"]),
        reason=int(row["reason"]),
        ingested_at=_as_date(row["ingested_at"]),
    )


def _content_table(rows: Sequence[GameContentRow]) -> pa.Table:
    return pa.table(
        {
            "content_hash": pa.array(
                [bytes(row.content_hash) for row in rows], pa.binary(16)
            ),
            "canonical_game_id": pa.array(
                [row.canonical_game_id for row in rows], pa.uint64()
            ),
            "n_variants": pa.array([row.n_variants for row in rows], pa.uint32()),
            "n_plies": pa.array([row.n_plies for row in rows], pa.uint16()),
            "first_seen": pa.array([row.first_seen for row in rows], pa.date32()),
            "last_seen": pa.array([row.last_seen for row in rows], pa.date32()),
        },
        schema=game_content_schema(),
    )


def _alias_table(rows: Sequence[GameAliasRow]) -> pa.Table:
    return pa.table(
        {
            "alias_game_id": pa.array([row.alias_game_id for row in rows], pa.uint64()),
            "canonical_game_id": pa.array(
                [row.canonical_game_id for row in rows], pa.uint64()
            ),
            "content_hash": pa.array(
                [bytes(row.content_hash) for row in rows], pa.binary(16)
            ),
            "source": pa.array([row.source for row in rows], pa.string()),
            "reason": pa.array([row.reason for row in rows], pa.uint8()),
            "ingested_at": pa.array([row.ingested_at for row in rows], pa.date32()),
        },
        schema=game_alias_schema(),
    )


class DedupStore:
    """The dedup projection (``game_content``) and alias resolver."""

    def __init__(
        self,
        path: str | Path,
        *,
        create: bool = False,
        overwrite: bool = False,
    ) -> None:
        self.path = Path(path)
        self._db = lancedb.connect(str(self.path))
        if create:
            mode = "overwrite" if overwrite else "create"
            self._content = self._db.create_table(
                CONTENT_TABLE,
                data=_content_table([]),
                schema=game_content_schema(),
                mode=mode,
            )
            self._aliases = self._db.create_table(
                ALIAS_TABLE,
                data=_alias_table([]),
                schema=game_alias_schema(),
                mode=mode,
            )
        else:
            self._content = self._db.open_table(CONTENT_TABLE)
            self._aliases = self._db.open_table(ALIAS_TABLE)
        return

    @property
    def content_table(self):
        """The underlying ``game_content`` table."""
        return self._content

    @property
    def alias_table(self):
        """The underlying ``game_aliases`` table."""
        return self._aliases

    def add_content(self, rows: Sequence[GameContentRow]) -> int:
        """Upsert canonical content rows keyed by ``canonical_game_id``."""
        if not rows:
            return 0
        self._content.merge_insert(
            "canonical_game_id"
        ).when_matched_update_all().when_not_matched_insert_all().execute(
            _content_table(rows)
        )
        return len(rows)

    def add_alias(self, rows: Sequence[GameAliasRow]) -> int:
        """Upsert duplicate/legacy aliases keyed by ``alias_game_id``."""
        if not rows:
            return 0
        self._aliases.merge_insert(
            "alias_game_id"
        ).when_matched_update_all().when_not_matched_insert_all().execute(
            _alias_table(rows)
        )
        return len(rows)

    def count_content(self) -> int:
        """Number of canonical content rows."""
        return int(self._content.count_rows())

    def count_aliases(self) -> int:
        """Number of alias rows."""
        return int(self._aliases.count_rows())

    def content_set(self) -> SortedHashSet:
        """Load every content hash into a sorted membership set."""
        values = self._content.to_arrow().column("content_hash").to_pylist()
        return SortedHashSet.from_hashes(values)

    def content_rows_for_hashes(
        self,
        hashes: Iterable[bytes],
        *,
        batch_size: int = 2048,
    ) -> list[GameContentRow]:
        """Return only the canonical rows whose hash is in ``hashes``.

        This keeps cross-batch dedup bounded: a new batch queries just the
        hashes it contains instead of loading the whole ``game_content`` table.
        """
        unique = sorted({bytes(value) for value in hashes})
        if not unique:
            return []
        rows: list[GameContentRow] = []
        for start in range(0, len(unique), batch_size):
            batch = unique[start : start + batch_size]
            predicate = (
                "content_hash IN ("
                + ", ".join(f"X'{value.hex()}'" for value in batch)
                + ")"
            )
            rows.extend(
                _content_from_arrow(row)
                for row in self._content.search().where(predicate).to_list()
            )
        return rows

    def canonical_games(self, content_hash: bytes) -> list[GameContentRow]:
        """Return every canonical game that uses a content hash."""
        digest = bytes(content_hash)
        if len(digest) != 16:
            raise ValueError("content_hash must be 16 bytes")
        rows = (
            self._content.search().where(f"content_hash = X'{digest.hex()}'").to_list()
        )
        return [_content_from_arrow(row) for row in rows]

    def all_content(self) -> list[GameContentRow]:
        """Return the whole compact dedup projection."""
        return [
            _content_from_arrow(row) for row in self._content.to_arrow().to_pylist()
        ]

    def resolve_alias(self, game_id: int) -> int:
        """Resolve one id through the alias table."""
        return self.resolve_ids([int(game_id)])[int(game_id)]

    def resolve_ids(self, game_ids: Sequence[int]) -> dict[int, int]:
        """Resolve a batch of ids to canonical game ids."""
        requested = [int(value) for value in game_ids]
        if not requested:
            return {}
        alias_map = {
            int(row["alias_game_id"]): int(row["canonical_game_id"])
            for row in self._aliases.to_arrow().to_pylist()
        }
        return {value: alias_map.get(value, value) for value in requested}

    def create_scalar_indexes(self) -> None:
        """Index the content and alias lookup keys."""
        from lancedb.index import BTree

        self._content.create_index("content_hash", config=BTree(), replace=True)
        self._content.create_index("canonical_game_id", config=BTree(), replace=True)
        self._aliases.create_index("alias_game_id", config=BTree(), replace=True)
        self._aliases.create_index("canonical_game_id", config=BTree(), replace=True)
        self._aliases.create_index("content_hash", config=BTree(), replace=True)
        return

    def optimize(self) -> None:
        """Compact both dedup tables."""
        self._content.optimize()
        self._aliases.optimize()
        return

    def close(self) -> None:
        return
