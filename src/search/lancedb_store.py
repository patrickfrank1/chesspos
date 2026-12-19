"""LanceDB-backed position store."""

from __future__ import annotations

import datetime as dt
import json
from pathlib import Path
from typing import Any, Sequence, cast

import lancedb
import numpy as np
import pyarrow as pa

from src.search.index_config import vector_index_config

from src.search.schema import (
    IndexManifest,
    PositionRow,
    code_to_result,
    code_to_split,
    position_schema,
    rows_to_table,
)
from src.search.signature import query_signature
from src.search.store import PositionFilter, PositionHit
from src.search.vector_codec import AffineCodec

DEFAULT_TABLE = "positions"


class LancePositionStore:
    """A single LanceDB table holding one row per game-position."""

    def __init__(
        self,
        path: str | Path,
        *,
        dim: int,
        dtype: str = "float16",
        codec: AffineCodec | None = None,
        create: bool = False,
        overwrite: bool = False,
        table_name: str = DEFAULT_TABLE,
    ) -> None:
        if dim <= 0:
            raise ValueError("dim must be positive")
        self.path = Path(path)
        self.dim = dim
        self.dtype = dtype
        self.codec = codec
        self.table_name = table_name
        self._db = lancedb.connect(str(self.path))
        if create:
            schema = position_schema(dim, dtype=dtype)
            empty = rows_to_table([], dim, dtype=dtype)
            mode = "overwrite" if overwrite else "create"
            self._table = self._db.create_table(
                table_name,
                data=empty,
                schema=schema,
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
        return self._table

    def add(
        self,
        rows: Sequence[PositionRow],
        *,
        partition: str | None = None,
        games: int = 0,
    ) -> int:
        del games
        if partition is not None:
            raise ValueError("LancePositionStore does not support partitions")
        if not rows:
            return 0
        self._table.add(
            rows_to_table(
                rows,
                self.dim,
                dtype=self.dtype,
                signature=self.has_signature,
            )
        )
        return len(rows)

    def count(self) -> int:
        return int(self._table.count_rows())

    def random_position(
        self, *, rng: np.random.Generator | None = None
    ) -> PositionHit | None:
        """Return a uniformly sampled stored position, or ``None`` if empty."""
        rows = self.count()
        if rows <= 0:
            return None
        generator = rng if rng is not None else np.random.default_rng()
        offset = int(generator.integers(0, rows))
        metadata = (
            self._table.take_offsets([offset])
            .select(
                [
                    "packed_position",
                    "game_id",
                    "ply",
                    "white_elo",
                    "black_elo",
                    "utc_date",
                    "year",
                    "result",
                    "split",
                    "n_pieces",
                ]
            )
            .to_list()
        )
        if not metadata:
            return None
        row = metadata[0]
        return PositionHit(
            game_id=int(row["game_id"]),
            ply=int(row["ply"]),
            packed_position=bytes(row["packed_position"]),
            distance=0.0,
            white_elo=int(row["white_elo"]),
            black_elo=int(row["black_elo"]),
            utc_date=_as_date(row["utc_date"]),
            year=int(row["year"]),
            result=code_to_result(int(row["result"])),
            split=code_to_split(int(row["split"])),
            n_pieces=int(row["n_pieces"]),
        )

    def search(
        self,
        vector: np.ndarray,
        *,
        limit: int,
        filter: PositionFilter | None = None,
        where: str | None = None,
        nprobes: int | None = None,
        refine_factor: int | None = None,
        exact: bool = False,
        partitions: Sequence[str] | None = None,
        candidate_limit: int = 500,
    ) -> list[PositionHit]:
        """ANN-search the float16 vector column, then rerank exactly.

        The production path probes ``nprobes`` partitions, fetches
        ``candidate_limit`` candidates, and ranks them by exact float16 cosine.
        The int8 compatibility path quantises the query and delegates to
        :meth:`search_codes`.
        """
        del partitions
        if limit <= 0:
            return []
        query = np.asarray(vector, dtype=np.float32).ravel()
        if query.size != self.dim:
            raise ValueError(f"query has {query.size} dimensions, expected {self.dim}")
        norm = float(np.linalg.norm(query))
        if norm <= 0:
            raise ValueError("query vector must be non-zero")
        query = query / norm
        if where is None and filter is not None:
            where = filter.to_sql()

        pool = max(int(candidate_limit), int(limit))
        if exact:
            pool = max(pool, self.count())
        if refine_factor is not None:
            pool = max(pool, int(limit) * int(refine_factor))
        if self.dtype == "int8":
            if self.codec is None:
                raise ValueError(
                    "int8 search requires the affine codec; use search_codes()"
                )
            codes = self.codec.quantize(query.reshape(1, -1))[0]
            return self.search_codes(
                codes,
                limit=limit,
                candidate_limit=pool,
                nprobes=nprobes or 20,
                filter=filter,
                where=where,
            )

        builder = cast(Any, self._table.search(query.astype(np.float16)))
        builder = builder.nprobes(nprobes or 20).limit(pool)
        if where:
            builder = builder.where(where, prefilter=True)
        if exact:
            builder = builder.bypass_vector_index()
        result = builder.select(
            [
                "game_id",
                "ply",
                "packed_position",
                "vector",
                "white_elo",
                "black_elo",
                "utc_date",
                "year",
                "result",
                "split",
                "n_pieces",
            ]
        ).to_arrow()
        if result.num_rows == 0:
            return []
        vectors = _vectors_from_arrow(result, self.dim)
        scores = vectors @ query
        metadata = result.drop_columns(["vector"]).to_pylist()
        order = np.argsort(-scores, kind="stable")[: int(limit)]
        return [
            PositionHit(
                game_id=int(metadata[int(index)]["game_id"]),
                ply=int(metadata[int(index)]["ply"]),
                packed_position=bytes(metadata[int(index)]["packed_position"]),
                distance=1.0 - float(scores[int(index)]),
                white_elo=int(metadata[int(index)]["white_elo"]),
                black_elo=int(metadata[int(index)]["black_elo"]),
                utc_date=_as_date(metadata[int(index)]["utc_date"]),
                year=int(metadata[int(index)]["year"]),
                result=code_to_result(int(metadata[int(index)]["result"])),
                split=code_to_split(int(metadata[int(index)]["split"])),
                n_pieces=int(metadata[int(index)]["n_pieces"]),
            )
            for index in order
        ]

    def find_by_position_hash(
        self, position_hash: int, *, limit: int = 1000
    ) -> list[PositionHit]:
        """Return exact-position occurrences using the ``position_hash`` index."""
        if limit <= 0:
            return []
        rows = (
            self._table.search()
            .where(f"position_hash = {int(position_hash)}")
            .select(
                [
                    "game_id",
                    "ply",
                    "packed_position",
                    "white_elo",
                    "black_elo",
                    "utc_date",
                    "year",
                    "result",
                    "split",
                    "n_pieces",
                ]
            )
            .limit(limit)
            .to_list()
        )
        return [
            PositionHit(
                game_id=int(row["game_id"]),
                ply=int(row["ply"]),
                packed_position=bytes(row["packed_position"]),
                distance=0.0,
                white_elo=int(row["white_elo"]),
                black_elo=int(row["black_elo"]),
                utc_date=_as_date(row["utc_date"]),
                year=int(row["year"]),
                result=code_to_result(int(row["result"])),
                split=code_to_split(int(row["split"])),
                n_pieces=int(row["n_pieces"]),
            )
            for row in rows
        ]

    def search_codes(
        self,
        codes: np.ndarray,
        *,
        limit: int,
        candidate_limit: int = 4000,
        nprobes: int = 20,
        filter: PositionFilter | None = None,
        where: str | None = None,
    ) -> list[PositionHit]:
        """Hamming-search signatures, then rerank int8 codes by exact cosine."""
        if self.dtype != "int8":
            raise ValueError(
                "signature search requires an int8 store; "
                "the float16 store uses search()"
            )
        if limit <= 0:
            return []
        query = np.asarray(codes, dtype=np.uint8).ravel()
        if query.size != self.dim:
            raise ValueError(f"query has {query.size} dimensions, expected {self.dim}")
        if where is None and filter is not None:
            where = filter.to_sql()
        pool = max(int(candidate_limit), int(limit))
        builder = cast(
            Any,
            self._table.search(
                query_signature(query),
                vector_column_name="vector_binary",
            ),
        )
        builder = builder.distance_type("hamming").nprobes(nprobes).limit(pool)
        if where:
            builder = builder.where(where, prefilter=True)
        result = builder.select(
            [
                "game_id",
                "ply",
                "packed_position",
                "vector",
                "white_elo",
                "black_elo",
                "utc_date",
                "year",
                "result",
                "split",
                "n_pieces",
            ]
        ).to_arrow()
        if result.num_rows == 0:
            return []
        candidate_codes = _codes_from_arrow(result, self.dim)
        scores = _rerank_scores(query, candidate_codes, self.codec)
        metadata = result.drop_columns(["vector"]).to_pylist()
        order = np.argsort(-scores)[: int(limit)]
        return [
            PositionHit(
                game_id=int(metadata[int(index)]["game_id"]),
                ply=int(metadata[int(index)]["ply"]),
                packed_position=bytes(metadata[int(index)]["packed_position"]),
                distance=1.0 - float(scores[int(index)]),
                white_elo=int(metadata[int(index)]["white_elo"]),
                black_elo=int(metadata[int(index)]["black_elo"]),
                utc_date=_as_date(metadata[int(index)]["utc_date"]),
                year=int(metadata[int(index)]["year"]),
                result=code_to_result(int(metadata[int(index)]["result"])),
                split=code_to_split(int(metadata[int(index)]["split"])),
                n_pieces=int(metadata[int(index)]["n_pieces"]),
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
        from lancedb.index import IvfFlat

        self._table.create_index(
            "vector_binary",
            config=IvfFlat(distance_type="hamming", num_partitions=num_partitions),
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
                "int8 stores use create_signature_index(); IVF_PQ requires float16"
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
        from lancedb.index import BTree, Bitmap

        self._table.create_index("utc_date", config=BTree(), replace=True)
        self._table.create_index("game_id", config=BTree(), replace=True)
        self._table.create_index("position_hash", config=BTree(), replace=True)
        self._table.create_index("white_elo", config=BTree(), replace=True)
        self._table.create_index("black_elo", config=BTree(), replace=True)
        self._table.create_index("ply", config=BTree(), replace=True)
        self._table.create_index("year", config=Bitmap(), replace=True)
        self._table.create_index("result", config=Bitmap(), replace=True)
        self._table.create_index("split", config=Bitmap(), replace=True)
        self._table.create_index("n_pieces", config=Bitmap(), replace=True)
        return

    def optimize(self) -> None:
        self._table.optimize()
        return

    def close(self) -> None:
        return

    def byte_size(self) -> int:
        return sum(
            path.stat().st_size for path in self.path.rglob("*") if path.is_file()
        )

    @property
    def manifest_path(self) -> Path:
        return self.path / f"{self.table_name}.manifest.json"

    def write_manifest(self, manifest: IndexManifest) -> Path:
        path = self.manifest_path
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(manifest.to_dict(), indent=2, sort_keys=True))
        return path

    def read_manifest(self) -> IndexManifest | None:
        path = self.manifest_path
        if not path.exists():
            return None
        return IndexManifest.from_dict(json.loads(path.read_text()))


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
