"""BDD tests for splitting a position DB into elite and non-elite databases."""

from __future__ import annotations

import datetime as dt

import numpy as np

from bdd import given, then, when
from src.search.codec import POSITION_BYTES
from src.search.db_split import split_position_database
from src.search.dedup_store import DedupStore
from src.search.game_windows_store import GameWindowsStore
from src.search.games_store import GamesStore
from src.search.lancedb_store import LancePositionStore
from src.search.schema import (
    OP_ECO_SOURCE_HEADER,
    GameAliasRow,
    GameContentRow,
    GameRow,
    GameWindowRow,
    PositionRow,
)
from src.run.split_position_db import parse_args


def _game(game_id: int, white_elo: int, black_elo: int) -> GameRow:
    return GameRow(
        game_id=game_id,
        header_id=game_id,
        content_hash=bytes([game_id % 256]) * 16,
        n_plies=4,
        dedup_group_size=1,
        white="Alice",
        black="Bob",
        white_elo=white_elo,
        black_elo=black_elo,
        result="1-0",
        utc_date=dt.date(2024, 1, 1),
        year=2024,
        event="Test",
        site="Test",
        round="1",
        eco="C20",
        eco_id=1,
        eco_source=OP_ECO_SOURCE_HEADER,
        book_end_ply=0,
        start_fen=None,
        moves=(1,),
        split="train",
        source_id=0,
    )


def _position(game_id: int, white_elo: int, black_elo: int) -> PositionRow:
    return PositionRow(
        vector=np.ones(8, dtype=np.float32),
        packed_position=b"\x00" * POSITION_BYTES,
        position_hash=game_id,
        game_id=game_id,
        ply=1,
        white_elo=white_elo,
        black_elo=black_elo,
        utc_date=dt.date(2024, 1, 1),
        year=2024,
        result="1-0",
        split="train",
        n_pieces=32,
    )


def _window(game_id: int, white_elo: int, black_elo: int) -> GameWindowRow:
    return GameWindowRow(
        game_id=game_id,
        window_index=0,
        start_ply=1,
        end_ply=1,
        n_positions=1,
        vector=np.ones(8, dtype=np.float32),
        year=2024,
        utc_date=dt.date(2024, 1, 1),
        white_elo=white_elo,
        black_elo=black_elo,
        result="1-0",
        split="train",
    )


def _build_source(root):
    db = root / "combined"
    games = GamesStore(db, create=True, overwrite=True)
    dedup = DedupStore(db, create=True, overwrite=True)
    positions = LancePositionStore(db, dim=8, create=True, overwrite=True)
    windows = GameWindowsStore(db, dim=8, create=True, overwrite=True)
    rows = [
        _game(1, 2400, 2400),
        _game(2, 2700, 2450),
        _game(3, 2400, 2399),
        _game(4, 2399, 2400),
        _game(5, 2500, 2000),
    ]
    games.add(rows)
    positions.add(
        [_position(row.game_id, row.white_elo, row.black_elo) for row in rows]
    )
    windows.add([_window(row.game_id, row.white_elo, row.black_elo) for row in rows])
    day = dt.date(2024, 1, 1)
    dedup.add_content(
        [
            GameContentRow(
                content_hash=row.content_hash,
                canonical_game_id=row.game_id,
                n_variants=1,
                n_plies=row.n_plies,
                first_seen=day,
                last_seen=day,
            )
            for row in rows
        ]
    )
    dedup.add_alias(
        [
            GameAliasRow(
                alias_game_id=100 + row.game_id,
                canonical_game_id=row.game_id,
                content_hash=row.content_hash,
                source="test",
                reason=0,
                ingested_at=day,
            )
            for row in rows
        ]
    )
    return db, rows


def _ids(store) -> list[int]:
    table = store.table.to_arrow()
    return sorted(int(value) for value in table.column("game_id").to_pylist())


def test_split_database_partitions_inclusively_and_without_overlap(tmp_path):
    with given("a combined DB with games around the 2400 rating boundary"):
        source_db, rows = _build_source(tmp_path)
        elite_db = tmp_path / "elite"
        nonelite_db = tmp_path / "nonelite"

    with when("the database is split at inclusive 2400"):
        result = split_position_database(
            source_db,
            elite_db,
            nonelite_db,
            min_elo=2400,
            batch_size=2,
        )

    with then("the boundaries are inclusive and the partitions are disjoint"):
        elite_games = GamesStore(elite_db)
        nonelite_games = GamesStore(nonelite_db)
        assert _ids(elite_games) == [1, 2]
        assert _ids(nonelite_games) == [3, 4, 5]
        elite_positions = LancePositionStore(elite_db, dim=8)
        nonelite_positions = LancePositionStore(nonelite_db, dim=8)
        elite_windows = GameWindowsStore(elite_db, dim=8)
        nonelite_windows = GameWindowsStore(nonelite_db, dim=8)
        assert elite_positions.count() == 2
        assert nonelite_positions.count() == 3
        assert elite_windows.count() == 2
        assert nonelite_windows.count() == 3
        assert result.tables["games"].source == 5
        assert result.tables["games"].elite == 2
        assert result.tables["games"].nonelite == 3
        assert result.tables["positions"].source == 5
        assert result.tables["positions"].elite == 2
        assert result.tables["positions"].nonelite == 3
    return


def test_split_database_preserves_schema_and_dedup_membership(tmp_path):
    with given("a combined DB with content, aliases, and a fixed-size float16 vector"):
        source_db, rows = _build_source(tmp_path)

    with when("the database is split at 2400"):
        split_position_database(
            source_db,
            tmp_path / "elite",
            tmp_path / "nonelite",
            min_elo=2400,
        )
        source_pos = LancePositionStore(source_db, dim=8)
        ref_schema = source_pos.table.schema
        elite_db = tmp_path / "elite"
        nonelite_db = tmp_path / "nonelite"
        elite_pos_schema = LancePositionStore(elite_db, dim=8).table.schema
        elite_dedup = DedupStore(elite_db)
        nonelite_dedup = DedupStore(nonelite_db)
        elite_content = elite_dedup.content_table.to_arrow()
        nonelite_content = nonelite_dedup.content_table.to_arrow()
        elite_aliases = elite_dedup.alias_table.to_arrow()
        nonelite_aliases = nonelite_dedup.alias_table.to_arrow()

    with then("schemas are preserved and content/aliases follow canonical games"):
        assert elite_pos_schema == ref_schema
        assert sorted(
            int(v) for v in elite_content.column("canonical_game_id").to_pylist()
        ) == [1, 2]
        assert sorted(
            int(v) for v in nonelite_content.column("canonical_game_id").to_pylist()
        ) == [3, 4, 5]
        assert sorted(
            int(v) for v in elite_aliases.column("alias_game_id").to_pylist()
        ) == [101, 102]
        assert sorted(
            int(v) for v in nonelite_aliases.column("alias_game_id").to_pylist()
        ) == [103, 104, 105]
        assert len(rows) == 5
    return


def test_split_cli_parses_the_rating_threshold():
    with given("the split CLI arguments"):
        args = parse_args(
            [
                "--source-db",
                "combined",
                "--elite-db",
                "elite",
                "--nonelite-db",
                "nonelite",
                "--min-elo",
                "2400",
                "--batch-size",
                "1000",
                "--json",
            ]
        )

    with then("the arguments are exposed"):
        assert args.source_db == "combined"
        assert args.elite_db == "elite"
        assert args.nonelite_db == "nonelite"
        assert args.min_elo == 2400
        assert args.batch_size == 1000
        assert args.json is True
    return


def test_split_rejects_same_source_and_destination(tmp_path):
    with given("a combined DB path used as both source and elite destination"):
        source_db, _ = _build_source(tmp_path)

    with when("the split is called with overlapping paths"):
        try:
            split_position_database(source_db, source_db, tmp_path / "nonelite")
        except ValueError as error:
            raised = str(error)
        else:
            raised = ""

    with then("it raises a clear error"):
        assert "differ from source_db" in raised
    return
