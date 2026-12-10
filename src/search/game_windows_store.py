"""LanceDB store for the game-level window vectors (§5.5)."""

from __future__ import annotations

import datetime as dt
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence, cast

import lancedb
import numpy as np
import pyarrow as pa

from src.search.index_config import vector_index_config
from src.search.schema import (
    GameWindowRow,
    code_to_result,
    code_to_split,
    game_window_rows_to_table,
    game_window_schema,
)
from src.search.signature import query_signature
from src.search.store import PositionFilter
from src.search.vector_codec import AffineCodec

DEFAULT_TABLE = "game_windows"


@dataclass(frozen=True)
class GameWindowHit:
    """One nearest-window result."""

    game_id: int
    window_index: int
    start_ply: int
    end_ply: int
    n_positions: int
    distance: float
    year: int
    utc_date: dt.date
    white_elo: int
    black_elo: int
    result: str
    split: str

    @property
    def score(self) -> float:
        """Cosine similarity derived from the cosine distance."""
        return 1.0 - self.distance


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


def _hit_from_row(row: dict, *, distance: float) -> GameWindowHit:
    return GameWindowHit(
        game_id=int(row["game_id"]),
        window_index=int(row["window_index"]),
        start_ply=int(row["start_ply"]),
        end_ply=int(row["end_ply"]),
        n_positions=int(row["n_positions"]),
        distance=distance,
        year=int(row["year"]),
        utc_date=_as_date(row["utc_date"]),
        white_elo=int(row["white_elo"]),
        black_elo=int(row["black_elo"]),
        result=code_to_result(int(row["result"])),
        split=code_to_split(int(row["split"])),
    )


def _vectors_from_arrow(table, dim: int) -> np.ndarray:
    column = table.column("vector").combine_chunks()
    values = np.asarray(column.flatten(), dtype=np.float32)
    vectors = values.reshape(-1, dim)
    vectors /= np.maximum(np.linalg.norm(vectors, axis=1, keepdims=True), 1e-12)
    return vectors


def _codes_from_arrow(table, dim: int) -> np.ndarray:
    column = table.column("vector").combine_chunks()
    values = np.asarray(column.flatten(), dtype=np.uint8)
    return values.reshape(-1, dim)


def _rerank_scores(
    query: np.ndarray,
    candidate_codes: np.ndarray,
    codec: AffineCodec | None,
) -> np.ndarray:
    if codec is not None:
        decoded = codec.dequantize(candidate_codes)
        query_vector = codec.dequantize(query.reshape(1, -1))[0]
    else:
        decoded = candidate_codes.astype(np.float32)
        query_vector = query.astype(np.float32)
    decoded /= np.maximum(np.linalg.norm(decoded, axis=1, keepdims=True), 1e-12)
    query_vector /= max(float(np.linalg.norm(query_vector)), 1e-12)
    return decoded @ query_vector


def _ivf_flat_hamming(num_partitions: int):
    from lancedb.index import IvfFlat

    return IvfFlat(distance_type="hamming", num_partitions=num_partitions)


class GameWindowsStore:
    """One searchable row per non-empty 30-ply game window."""

    def __init__(
        self,
        path: str | Path,
        *,
        dim: int,
        dtype: str | None = None,
        codec: AffineCodec | None = None,
        create: bool = False,
        overwrite: bool = False,
        table_name: str = DEFAULT_TABLE,
    ) -> None:
        if dim <= 0:
            raise ValueError("dim must be positive")
        if dtype is None:
            dtype = "int8" if codec is not None else "float16"
        self.path = Path(path)
        self.dim = dim
        self.dtype = dtype
        self.codec = codec
        self.table_name = table_name
        self._db = lancedb.connect(str(self.path))
        if create:
            mode = "overwrite" if overwrite else "create"
            self._table = self._db.create_table(
                table_name,
                data=game_window_rows_to_table([], dim, dtype=dtype),
                schema=game_window_schema(dim, dtype=dtype),
                mode=mode,
            )
        else:
            self._table = self._db.open_table(table_name)
            vector_type = self._table.schema.field("vector").type
            if pa.types.is_fixed_size_list(vector_type):
                self.dtype = (
                    "float16" if pa.types.is_float16(vector_type.value_type) else "int8"
                )
        self.has_signature = "vector_binary" in self._table.schema.names
        return

    @property
    def table(self):
        """The underlying LanceDB table."""
        return self._table

    def add(self, rows: Sequence[GameWindowRow]) -> int:
        """Append game-window rows."""
        if not rows:
            return 0
        self._table.add(
            game_window_rows_to_table(
                rows,
                self.dim,
                dtype=self.dtype,
                signature=self.has_signature,
            )
        )
        return len(rows)

    def count(self) -> int:
        """Number of stored windows."""
        return int(self._table.count_rows())

    def search(
        self,
        codes: np.ndarray,
        *,
        limit: int,
        candidate_limit: int = 500,
        nprobes: int = 20,
        window_index: int | None = None,
        filter: PositionFilter | None = None,
        where: str | None = None,
    ) -> list[GameWindowHit]:
        """Search float16 vectors (or int8 codes) and rerank exactly."""
        if limit <= 0:
            return []
        if window_index is not None and not 0 <= int(window_index) <= 3:
            return []
        clauses: list[str] = []
        if where:
            clauses.append(f"({where})")
        if filter is not None:
            predicate = filter.to_sql()
            if predicate:
                clauses.append(f"({predicate})")
        if window_index is not None:
            clauses.append(f"window_index = {int(window_index)}")
        pool = max(int(candidate_limit), int(limit))
        columns = [
            "game_id",
            "window_index",
            "start_ply",
            "end_ply",
            "n_positions",
            "vector",
            "year",
            "utc_date",
            "white_elo",
            "black_elo",
            "result",
            "split",
        ]

        if self.dtype == "int8":
            if self.dtype != "int8":
                raise ValueError("signature search requires an int8 store")
            query_codes = np.asarray(codes, dtype=np.uint8).ravel()
            if query_codes.size != self.dim:
                raise ValueError(
                    f"query has {query_codes.size} dimensions, expected {self.dim}"
                )
            builder = cast(
                Any,
                self._table.search(
                    query_signature(query_codes),
                    vector_column_name="vector_binary",
                ),
            )
            builder = builder.distance_type("hamming").nprobes(nprobes).limit(pool)
            if clauses:
                builder = builder.where(" AND ".join(clauses), prefilter=True)
            result = builder.select(columns).to_arrow()
            if result.num_rows == 0:
                return []
            scores = _rerank_scores(
                query_codes, _codes_from_arrow(result, self.dim), self.codec
            )
        else:
            query = np.asarray(codes, dtype=np.float32).ravel()
            if query.size != self.dim:
                raise ValueError(
                    f"query has {query.size} dimensions, expected {self.dim}"
                )
            norm = float(np.linalg.norm(query))
            if norm <= 0:
                raise ValueError("query vector must be non-zero")
            query = query / norm
            builder = cast(Any, self._table.search(query.astype(np.float16)))
            builder = builder.nprobes(nprobes).limit(pool)
            if clauses:
                builder = builder.where(" AND ".join(clauses), prefilter=True)
            result = builder.select(columns).to_arrow()
            if result.num_rows == 0:
                return []
            scores = _vectors_from_arrow(result, self.dim) @ query

        metadata = result.drop_columns(["vector"]).to_pylist()
        order = np.argsort(-scores, kind="stable")[: int(limit)]
        return [
            _hit_from_row(
                metadata[int(index)], distance=1.0 - float(scores[int(index)])
            )
            for index in order
        ]

    def create_signature_index(self, *, num_partitions: int | None = None) -> None:
        """Build the IVF_FLAT/Hamming index on the 64-bit signature column."""
        if self.dtype != "int8":
            raise ValueError(
                "signature index requires an int8 store; "
                "the float16 store uses create_index()"
            )
        rows = self.count()
        if rows < 2:
            return
        if num_partitions is None:
            num_partitions = max(1, round(rows**0.5))
        num_partitions = max(1, min(int(num_partitions), rows // 2))
        self._table.create_index(
            "vector_binary",
            config=_ivf_flat_hamming(num_partitions),
            replace=True,
        )
        return

    def create_index(
        self,
        *,
        index_type: str = "ivf_pq",
        num_partitions: int | None = None,
        num_sub_vectors: int | None = None,
    ) -> None:
        """Build the production IVF_PQ index on the float16 vector column."""
        rows = self.count()
        if rows < 2:
            return
        if self.dtype == "int8":
            raise ValueError(
                "int8 game-window stores use create_signature_index(); "
                "IVF_PQ requires float16"
            )
        config = vector_index_config(
            index_type,
            dim=self.dim,
            rows=rows,
            num_partitions=num_partitions,
            num_sub_vectors=num_sub_vectors,
        )
        self._table.create_index("vector", config=config, replace=True)
        return

    def create_scalar_indexes(self) -> None:
        """Index the game key and the filter columns."""
        from lancedb.index import BTree, Bitmap

        self._table.create_index("game_id", config=BTree(), replace=True)
        self._table.create_index("year", config=BTree(), replace=True)
        self._table.create_index("white_elo", config=BTree(), replace=True)
        self._table.create_index("black_elo", config=BTree(), replace=True)
        self._table.create_index("result", config=Bitmap(), replace=True)
        self._table.create_index("split", config=Bitmap(), replace=True)
        self._table.create_index("window_index", config=Bitmap(), replace=True)
        return

    def optimize(self) -> None:
        """Compact fragments and update indexes."""
        self._table.optimize()
        return

    def close(self) -> None:
        return
