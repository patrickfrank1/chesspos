"""BDD tests for deleting low-rated games from an existing database."""

from __future__ import annotations

import datetime as dt

import numpy as np

from bdd import given, then, when
from src.search.codec import POSITION_BYTES
from src.search.dedup_store import DedupStore
from src.search.game_windows_store import GameWindowsStore
from src.search.games_store import GamesStore
from src.search.lancedb_store import LancePositionStore
from src.search.prune_ratings import prune_low_rated_games
from src.search.schema import (
    OP_ECO_SOURCE_HEADER,
    GameAliasRow,
    GameContentRow,
    GameRow,
    GameWindowRow,
    PositionRow,
)
from src.run.prune_low_rated import parse_args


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


def _populated_db(tmp_path):
    db = tmp_path / "db"
    games = GamesStore(db, create=True, overwrite=True)
    dedup = DedupStore(db, create=True, overwrite=True)
    positions = LancePositionStore(db, dim=8, create=True, overwrite=True)
    windows = GameWindowsStore(db, dim=8, create=True, overwrite=True)
    rows = [
        _game(1, 2000, 1800),
        _game(2, 1999, 1999),
        _game(3, 2500, 1799),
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
    return db, dedup, positions, windows


def test_prune_low_rated_games_removes_only_ineligible_games_and_children(tmp_path):
    with given("a database containing eligible and ineligible games"):
        db, dedup, positions, windows = _populated_db(tmp_path)

    with when("the inclusive rating policy is applied"):
        result = prune_low_rated_games(db)

    with then("only the eligible game remains in every table"):
        assert result.games_before == 3
        assert result.games_after == 1
        assert result.positions_after == 1
        assert result.windows_after == 1
        assert result.content_after == 1
        assert result.aliases_after == 1
        reopened_positions = LancePositionStore(db, dim=8)
        reopened_windows = GameWindowsStore(db, dim=8)
        reopened_dedup = DedupStore(db)
        assert GamesStore(db).count() == 1
        assert reopened_positions.count() == 1
        assert reopened_windows.count() == 1
        assert reopened_dedup.count_content() == 1
        assert reopened_dedup.count_aliases() == 1
        assert reopened_dedup.content_rows_for_hashes([bytes([1]) * 16])
        assert not reopened_dedup.content_rows_for_hashes([bytes([2]) * 16])
    return


def test_prune_cli_parses_the_rating_thresholds():
    with given("the prune CLI arguments"):
        args = parse_args(
            [
                "--db",
                "/tmp/db",
                "--book-db",
                "/tmp/book",
                "--min-player-elo",
                "1850",
                "--min-top-elo",
                "2050",
                "--json",
            ]
        )

    with then("the configured thresholds are exposed"):
        assert args.db == "/tmp/db"
        assert args.book_db == "/tmp/book"
        assert args.min_player_elo == 1850
        assert args.min_top_elo == 2050
        assert args.json is True
    return
