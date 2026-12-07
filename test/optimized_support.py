"""Shared fixtures for the optimized motif-feature dataset tests.

The helpers fabricate real source shards (packed int16 streams in the token
repo layout) and ready-made ETL configs so the write side, driver and reader
tests can share the same tiny corpus.
"""

from __future__ import annotations

import random
from pathlib import Path
from typing import Any

import chess
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from src.dataset.optimized_dataset import MotifEtlConfig
from src.dataset.token_stream import TokenStreamEncoder, pack_stream

SOURCE_SCHEMA = pa.schema(
    [
        pa.field("packed", pa.list_(pa.int16())),
        pa.field("n_positions", pa.int32()),
        pa.field("game_id", pa.string()),
        pa.field("white_elo", pa.int32()),
        pa.field("black_elo", pa.int32()),
        pa.field("result", pa.string()),
    ]
)


def make_segments(seed: int, n_positions: int = 3) -> list[np.ndarray]:
    """Play a seeded random line and return one token segment per position."""
    board = chess.Board()
    generator = random.Random(seed)
    encoder = TokenStreamEncoder()
    segments: list[np.ndarray] = []
    for _ in range(n_positions):
        board.push(generator.choice(list(board.legal_moves)))
        segments.append(encoder.encode(board))
    return segments


def make_game_row(
    seed: int,
    n_positions: int = 3,
    *,
    game_id: str | None = None,
    result: str = "1-0",
    white_elo: int = 2000,
    black_elo: int = 1900,
) -> dict[str, Any]:
    """One source-repo row: packed CLS/segment/SEP stream plus metadata."""
    segments = make_segments(seed, n_positions)
    packed = pack_stream(segments, add_cls=True)
    return {
        "packed": packed,
        "segments": segments,
        "n_positions": len(segments),
        "game_id": game_id if game_id is not None else f"{seed:016x}",
        "white_elo": white_elo,
        "black_elo": black_elo,
        "result": result,
    }


def write_source_shard(
    root: Path,
    relative_path: str,
    games: list[dict[str, Any]],
) -> Path:
    """Write games to ``root/relative_path`` in the source-repo schema."""
    target = root / relative_path
    target.parent.mkdir(parents=True, exist_ok=True)
    table = pa.table(
        {
            "packed": pa.array(
                [game["packed"].tolist() for game in games],
                type=pa.list_(pa.int16()),
            ),
            "n_positions": pa.array(
                [game["n_positions"] for game in games], type=pa.int32()
            ),
            "game_id": pa.array([game["game_id"] for game in games], pa.string()),
            "white_elo": pa.array([game["white_elo"] for game in games], pa.int32()),
            "black_elo": pa.array([game["black_elo"] for game in games], pa.int32()),
            "result": pa.array([game["result"] for game in games], pa.string()),
        },
        schema=SOURCE_SCHEMA,
    )
    pq.write_table(table, target)
    return target


def make_source_corpus(root: Path) -> list[dict[str, Any]]:
    """Write one test shard with three games and return the game rows."""
    games = [
        make_game_row(1, 3, result="1-0"),
        make_game_row(2, 2, result="*", white_elo=0, black_elo=0),
        make_game_row(3, 1, result=""),
    ]
    write_source_shard(root, "test/source_a/batch_0000.parquet", games)
    return games


def make_etl_config(tmp_path: Path, **overrides: Any) -> MotifEtlConfig:
    """An ETL config that writes locally (no hub upload) under ``tmp_path``."""
    defaults: dict[str, Any] = {
        "source_repo": "user/chess-positions",
        "source_revision": "abc123",
        "optimized_repo": "user/chess-positions-with-features",
        "splits": ("test",),
        "games_per_batch": 2,
        "concurrency": 2,
        "max_retries": 1,
        "upload": False,
        "cache_dir": str(tmp_path / "cache"),
        "work_dir": str(tmp_path / "work"),
        "output_dir": str(tmp_path / "output"),
        "manifest_path": str(tmp_path / "manifest.json"),
    }
    defaults.update(overrides)
    return MotifEtlConfig(**defaults)


def read_parquet_rows(path: Path) -> list[dict[str, Any]]:
    """Return the rows of a small parquet file as plain dictionaries."""
    return pq.read_table(path).to_pylist()
