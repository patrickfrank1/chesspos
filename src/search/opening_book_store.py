"""LanceDB stores for the opening book, codes and statistics tables (§5.6)."""

from __future__ import annotations

from pathlib import Path
from typing import Sequence

import lancedb
import pyarrow as pa

from src.search.schema import (
    OpeningMoveRow,
    OpeningOccurrenceRow,
    OpeningPositionCodeRow,
    OpeningPositionRow,
    OpeningStatsRow,
    OpeningStatsYearlyRow,
    opening_move_schema,
    opening_occurrence_schema,
    opening_position_code_schema,
    opening_position_schema,
    opening_stats_schema,
    opening_stats_yearly_schema,
)

POSITIONS = "opening_positions"
OCCURRENCES = "opening_occurrences"
CODES = "opening_position_codes"
STATS = "opening_stats"
YEARLY = "opening_stats_yearly"
MOVES = "opening_moves"


def _positions_table(rows: Sequence[OpeningPositionRow]) -> pa.Table:
    return pa.table(
        {
            "position_hash": pa.array([row.position_hash for row in rows], pa.uint64()),
            "packed_position": pa.array(
                [bytes(row.packed_position) for row in rows], pa.binary(34)
            ),
            "book_depth": pa.array([row.book_depth for row in rows], pa.uint16()),
            "in_book": pa.array([row.in_book for row in rows], pa.uint8()),
        },
        schema=opening_position_schema(),
    )


def _occurrences_table(rows: Sequence[OpeningOccurrenceRow]) -> pa.Table:
    return pa.table(
        {
            "position_hash": pa.array([row.position_hash for row in rows], pa.uint64()),
            "game_id": pa.array([row.game_id for row in rows], pa.uint64()),
            "ply": pa.array([row.ply for row in rows], pa.uint16()),
        },
        schema=opening_occurrence_schema(),
    )


def _codes_table(rows: Sequence[OpeningPositionCodeRow]) -> pa.Table:
    return pa.table(
        {
            "position_hash": pa.array([row.position_hash for row in rows], pa.uint64()),
            "eco_id": pa.array([row.eco_id for row in rows], pa.uint16()),
            "source": pa.array([row.source for row in rows], pa.uint8()),
        },
        schema=opening_position_code_schema(),
    )


def _stats_table(rows: Sequence[OpeningStatsRow]) -> pa.Table:
    return pa.table(
        {
            "position_hash": pa.array([row.position_hash for row in rows], pa.uint64()),
            "games": pa.array([row.games for row in rows], pa.uint64()),
            "white_wins": pa.array([row.white_wins for row in rows], pa.uint64()),
            "black_wins": pa.array([row.black_wins for row in rows], pa.uint64()),
            "draws": pa.array([row.draws for row in rows], pa.uint64()),
            "score_white": pa.array([row.score_white for row in rows], pa.float32()),
            "avg_white_elo": pa.array(
                [row.avg_white_elo for row in rows], pa.float32()
            ),
            "avg_black_elo": pa.array(
                [row.avg_black_elo for row in rows], pa.float32()
            ),
            "first_year": pa.array([row.first_year for row in rows], pa.uint16()),
            "last_year": pa.array([row.last_year for row in rows], pa.uint16()),
        },
        schema=opening_stats_schema(),
    )


def _yearly_table(rows: Sequence[OpeningStatsYearlyRow]) -> pa.Table:
    return pa.table(
        {
            "position_hash": pa.array([row.position_hash for row in rows], pa.uint64()),
            "year": pa.array([row.year for row in rows], pa.uint16()),
            "games": pa.array([row.games for row in rows], pa.uint32()),
            "white_wins": pa.array([row.white_wins for row in rows], pa.uint32()),
            "black_wins": pa.array([row.black_wins for row in rows], pa.uint32()),
            "draws": pa.array([row.draws for row in rows], pa.uint32()),
            "score_white": pa.array([row.score_white for row in rows], pa.float32()),
            "avg_white_elo": pa.array(
                [row.avg_white_elo for row in rows], pa.float32()
            ),
            "avg_black_elo": pa.array(
                [row.avg_black_elo for row in rows], pa.float32()
            ),
        },
        schema=opening_stats_yearly_schema(),
    )


def _moves_table(rows: Sequence[OpeningMoveRow]) -> pa.Table:
    return pa.table(
        {
            "position_hash": pa.array([row.position_hash for row in rows], pa.uint64()),
            "move_uci": pa.array([row.move_uci for row in rows], pa.uint16()),
            "child_hash": pa.array([row.child_hash for row in rows], pa.uint64()),
            "games": pa.array([row.games for row in rows], pa.uint32()),
            "white_wins": pa.array([row.white_wins for row in rows], pa.uint32()),
            "black_wins": pa.array([row.black_wins for row in rows], pa.uint32()),
            "draws": pa.array([row.draws for row in rows], pa.uint32()),
            "score_white": pa.array([row.score_white for row in rows], pa.float32()),
            "is_book": pa.array([row.is_book for row in rows], pa.uint8()),
        },
        schema=opening_move_schema(),
    )


_TABLES = (
    (POSITIONS, opening_position_schema),
    (OCCURRENCES, opening_occurrence_schema),
    (CODES, opening_position_code_schema),
    (STATS, opening_stats_schema),
    (YEARLY, opening_stats_yearly_schema),
    (MOVES, opening_move_schema),
)


class OpeningBookStore:
    """The node, occurrence, code, stats and continuation tables."""

    def __init__(
        self,
        path: str | Path,
        *,
        create: bool = False,
        overwrite: bool = False,
    ) -> None:
        self.path = Path(path)
        self._db = lancedb.connect(str(self.path))
        self._tables: dict[str, object] = {}
        mode = "overwrite" if overwrite else "create"
        for name, schema_fn in _TABLES:
            if create:
                schema = schema_fn()
                self._tables[name] = self._db.create_table(
                    name,
                    data=schema.empty_table(),
                    schema=schema,
                    mode=mode,
                )
            else:
                self._tables[name] = self._db.open_table(name)
        return

    def _table(self, name: str):
        return self._tables[name]

    def reset_tables(self, names: Sequence[str]) -> None:
        """Replace the named tables with empty tables of the same schema."""
        schemas = dict(_TABLES)
        for name in names:
            schema = schemas[name]()
            self._tables[name] = self._db.create_table(
                name,
                data=schema.empty_table(),
                schema=schema,
                mode="overwrite",
            )
        return

    def add_positions(self, rows: Sequence[OpeningPositionRow]) -> int:
        if not rows:
            return 0
        self._table(POSITIONS).add(_positions_table(rows))
        return len(rows)

    def add_occurrences(self, rows: Sequence[OpeningOccurrenceRow]) -> int:
        if not rows:
            return 0
        self._table(OCCURRENCES).add(_occurrences_table(rows))
        return len(rows)

    def add_occurrences_raw(self, rows: Sequence[tuple[int, int, int]]) -> int:
        """Append ``(position_hash, game_id, ply)`` tuples without row objects."""
        if not rows:
            return 0
        position_hashes, game_ids, plies = zip(*rows)
        table = pa.table(
            {
                "position_hash": pa.array(position_hashes, pa.uint64()),
                "game_id": pa.array(game_ids, pa.uint64()),
                "ply": pa.array(plies, pa.uint16()),
            },
            schema=opening_occurrence_schema(),
        )
        self._table(OCCURRENCES).add(table)
        return len(rows)

    def add_codes(self, rows: Sequence[OpeningPositionCodeRow]) -> int:
        if not rows:
            return 0
        self._table(CODES).add(_codes_table(rows))
        return len(rows)

    def add_stats(self, rows: Sequence[OpeningStatsRow]) -> int:
        if not rows:
            return 0
        self._table(STATS).add(_stats_table(rows))
        return len(rows)

    def add_yearly(self, rows: Sequence[OpeningStatsYearlyRow]) -> int:
        if not rows:
            return 0
        self._table(YEARLY).add(_yearly_table(rows))
        return len(rows)

    def add_moves(self, rows: Sequence[OpeningMoveRow]) -> int:
        if not rows:
            return 0
        self._table(MOVES).add(_moves_table(rows))
        return len(rows)

    def merge_stats(self, rows: Sequence[OpeningStatsRow]) -> int:
        """Upsert aggregate rows keyed by ``position_hash``."""
        if not rows:
            return 0
        (
            self._table(STATS)
            .merge_insert("position_hash")
            .when_matched_update_all()
            .when_not_matched_insert_all()
            .execute(_stats_table(rows))
        )
        return len(rows)

    def merge_yearly(self, rows: Sequence[OpeningStatsYearlyRow]) -> int:
        """Upsert per-year rows keyed by ``(position_hash, year)``."""
        if not rows:
            return 0
        (
            self._table(YEARLY)
            .merge_insert(["position_hash", "year"])
            .when_matched_update_all()
            .when_not_matched_insert_all()
            .execute(_yearly_table(rows))
        )
        return len(rows)

    def merge_moves(self, rows: Sequence[OpeningMoveRow]) -> int:
        """Upsert continuation rows keyed by ``(position_hash, move_uci)``."""
        if not rows:
            return 0
        (
            self._table(MOVES)
            .merge_insert(["position_hash", "move_uci"])
            .when_matched_update_all()
            .when_not_matched_insert_all()
            .execute(_moves_table(rows))
        )
        return len(rows)

    def node(self, position_hash: int) -> OpeningPositionRow | None:
        rows = (
            self._table(POSITIONS)
            .search()
            .where(f"position_hash = {int(position_hash)}")
            .limit(1)
            .to_list()
        )
        if not rows:
            return None
        row = rows[0]
        return OpeningPositionRow(
            position_hash=int(row["position_hash"]),
            packed_position=bytes(row["packed_position"]),
            book_depth=int(row["book_depth"]),
            in_book=int(row["in_book"]),
        )

    def occurrences_for(self, position_hash: int) -> list[OpeningOccurrenceRow]:
        rows = (
            self._table(OCCURRENCES)
            .search()
            .where(f"position_hash = {int(position_hash)}")
            .to_list()
        )
        return [
            OpeningOccurrenceRow(
                position_hash=int(row["position_hash"]),
                game_id=int(row["game_id"]),
                ply=int(row["ply"]),
            )
            for row in rows
        ]

    def codes_for(self, position_hash: int) -> list[OpeningPositionCodeRow]:
        rows = (
            self._table(CODES)
            .search()
            .where(f"position_hash = {int(position_hash)}")
            .to_list()
        )
        return [
            OpeningPositionCodeRow(
                position_hash=int(row["position_hash"]),
                eco_id=int(row["eco_id"]),
                source=int(row["source"]),
            )
            for row in rows
        ]

    def stats_for(self, position_hash: int) -> OpeningStatsRow | None:
        rows = (
            self._table(STATS)
            .search()
            .where(f"position_hash = {int(position_hash)}")
            .limit(1)
            .to_list()
        )
        if not rows:
            return None
        row = rows[0]
        return OpeningStatsRow(
            position_hash=int(row["position_hash"]),
            games=int(row["games"]),
            white_wins=int(row["white_wins"]),
            black_wins=int(row["black_wins"]),
            draws=int(row["draws"]),
            score_white=float(row["score_white"]),
            avg_white_elo=float(row["avg_white_elo"]),
            avg_black_elo=float(row["avg_black_elo"]),
            first_year=int(row["first_year"]),
            last_year=int(row["last_year"]),
        )

    def yearly_for(self, position_hash: int) -> list[OpeningStatsYearlyRow]:
        rows = (
            self._table(YEARLY)
            .search()
            .where(f"position_hash = {int(position_hash)}")
            .to_list()
        )
        return [
            OpeningStatsYearlyRow(
                position_hash=int(row["position_hash"]),
                year=int(row["year"]),
                games=int(row["games"]),
                white_wins=int(row["white_wins"]),
                black_wins=int(row["black_wins"]),
                draws=int(row["draws"]),
                score_white=float(row["score_white"]),
                avg_white_elo=float(row["avg_white_elo"]),
                avg_black_elo=float(row["avg_black_elo"]),
            )
            for row in rows
        ]

    def moves_for(self, position_hash: int) -> list[OpeningMoveRow]:
        rows = (
            self._table(MOVES)
            .search()
            .where(f"position_hash = {int(position_hash)}")
            .to_list()
        )
        return [
            OpeningMoveRow(
                position_hash=int(row["position_hash"]),
                move_uci=int(row["move_uci"]),
                child_hash=int(row["child_hash"]),
                games=int(row["games"]),
                white_wins=int(row["white_wins"]),
                black_wins=int(row["black_wins"]),
                draws=int(row["draws"]),
                score_white=float(row["score_white"]),
                is_book=int(row["is_book"]),
            )
            for row in rows
        ]

    def all_stats(self) -> list[OpeningStatsRow]:
        """Return the whole overall-stats table for in-memory merging."""
        return [
            OpeningStatsRow(
                position_hash=int(row["position_hash"]),
                games=int(row["games"]),
                white_wins=int(row["white_wins"]),
                black_wins=int(row["black_wins"]),
                draws=int(row["draws"]),
                score_white=float(row["score_white"]),
                avg_white_elo=float(row["avg_white_elo"]),
                avg_black_elo=float(row["avg_black_elo"]),
                first_year=int(row["first_year"]),
                last_year=int(row["last_year"]),
            )
            for row in self._table(STATS).to_arrow().to_pylist()
        ]

    def all_yearly(self) -> list[OpeningStatsYearlyRow]:
        """Return the whole yearly-stats table for in-memory merging."""
        return [
            OpeningStatsYearlyRow(
                position_hash=int(row["position_hash"]),
                year=int(row["year"]),
                games=int(row["games"]),
                white_wins=int(row["white_wins"]),
                black_wins=int(row["black_wins"]),
                draws=int(row["draws"]),
                score_white=float(row["score_white"]),
                avg_white_elo=float(row["avg_white_elo"]),
                avg_black_elo=float(row["avg_black_elo"]),
            )
            for row in self._table(YEARLY).to_arrow().to_pylist()
        ]

    def all_moves(self) -> list[OpeningMoveRow]:
        """Return the whole continuation table for in-memory merging."""
        return [
            OpeningMoveRow(
                position_hash=int(row["position_hash"]),
                move_uci=int(row["move_uci"]),
                child_hash=int(row["child_hash"]),
                games=int(row["games"]),
                white_wins=int(row["white_wins"]),
                black_wins=int(row["black_wins"]),
                draws=int(row["draws"]),
                score_white=float(row["score_white"]),
                is_book=int(row["is_book"]),
            )
            for row in self._table(MOVES).to_arrow().to_pylist()
        ]

    def count_positions(self) -> int:
        return int(self._table(POSITIONS).count_rows())

    def position_hashes(self) -> set[int]:
        """Return the node hashes stored in ``opening_positions``."""
        values = self._table(POSITIONS).to_arrow().column("position_hash").to_pylist()
        return {int(value) for value in values}

    def count_occurrences(self) -> int:
        return int(self._table(OCCURRENCES).count_rows())

    def count_codes(self) -> int:
        return int(self._table(CODES).count_rows())

    def count_stats(self) -> int:
        return int(self._table(STATS).count_rows())

    def create_scalar_indexes(self) -> None:
        from lancedb.index import BTree, Bitmap

        for name in (POSITIONS, OCCURRENCES, CODES, STATS, YEARLY, MOVES):
            self._table(name).create_index(
                "position_hash", config=BTree(), replace=True
            )
        self._table(OCCURRENCES).create_index("game_id", config=BTree(), replace=True)
        self._table(CODES).create_index("eco_id", config=Bitmap(), replace=True)
        self._table(YEARLY).create_index("year", config=Bitmap(), replace=True)
        return

    def optimize(self) -> None:
        for name, _ in _TABLES:
            self._table(name).optimize()
        return

    def close(self) -> None:
        return
