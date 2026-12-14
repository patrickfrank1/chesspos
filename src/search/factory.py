"""Open either a single-table or partitioned position index."""

from __future__ import annotations

from pathlib import Path

from src.search.lancedb_store import LancePositionStore
from src.search.partitioned_store import ROSTER_NAME, PartitionedPositionStore
from src.search.vector_codec import AffineCodec


def open_position_store(
    path: str | Path,
    *,
    dim: int,
    dtype: str = "float16",
    codec: AffineCodec | None = None,
    table_name: str = "positions",
) -> LancePositionStore | PartitionedPositionStore:
    """Open the store layout recorded under ``path``."""
    root = Path(path)
    if (root / ROSTER_NAME).exists():
        return PartitionedPositionStore(
            root,
            dim=dim,
            dtype=dtype,
            codec=codec,
            create=False,
            table_name=table_name,
        )
    return LancePositionStore(
        root,
        dim=dim,
        dtype=dtype,
        codec=codec,
        create=False,
        table_name=table_name,
    )
