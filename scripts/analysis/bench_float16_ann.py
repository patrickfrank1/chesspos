"""Benchmark float16 ANN candidate search + exact float32 rerank.

Builds a synthetic 64-d float16 table with the plan's metadata columns and
measures IVF_PQ / IVF_RQ / IVF_FLAT query latency, index size, and reranked
recall at a 1 M-row scale. Extrapolates the scan cost to 1 B.

Run with::

    uv run python scripts/analysis/bench_float16_ann.py --rows 1000000
"""

from __future__ import annotations

import argparse
import math
import shutil
import time
from pathlib import Path

import lancedb
import numpy as np
import pyarrow as pa
from lancedb.index import IvfFlat, IvfPq, IvfRq

_TARGET_ROWS = 1_000_000_000


def _vectors(rows: int, dim: int, clusters: int, rng: np.random.Generator):
    centers = rng.normal(size=(clusters, dim)).astype(np.float32)
    labels = rng.integers(0, clusters, size=rows)
    base = centers[labels] + rng.normal(scale=0.4, size=(rows, dim)).astype(np.float32)
    base /= np.linalg.norm(base, axis=1, keepdims=True)
    return base


def _table(rows: int, vectors: np.ndarray, dim: int, start: int):
    packed = np.zeros((rows, 34), dtype=np.uint8).tobytes()
    ids = np.arange(start, start + rows, dtype=np.uint64)
    return pa.table(
        {
            "vector": pa.array(
                [row for row in vectors.astype(np.float16)],
                type=pa.list_(pa.float16(), dim),
            ),
            "id": pa.array(ids, pa.uint64()),
            "game_id": pa.array(ids // 80, pa.uint64()),
            "ply": pa.array((np.arange(rows) % 80 + 1).astype(np.uint16), pa.uint16()),
            "packed_position": pa.array(
                [packed[index * 34 : (index + 1) * 34] for index in range(rows)],
                pa.binary(34),
            ),
            "position_hash": pa.array(ids, pa.uint64()),
            "year": pa.array(
                (1990 + np.arange(rows) % 37).astype(np.uint16), pa.uint16()
            ),
            "white_elo": pa.array(
                (1500 + np.arange(rows) % 1400).astype(np.uint16), pa.uint16()
            ),
            "black_elo": pa.array(
                (1500 + np.arange(rows) % 1400).astype(np.uint16), pa.uint16()
            ),
            "result": pa.array((np.arange(rows) % 4).astype(np.uint8), pa.uint8()),
            "split": pa.array((np.arange(rows) % 2).astype(np.uint8), pa.uint8()),
            "n_pieces": pa.array(
                (2 + np.arange(rows) % 31).astype(np.uint8), pa.uint8()
            ),
        }
    )


def _write(db, name: str, vectors: np.ndarray, dim: int):
    table = None
    batch = 1_000_000
    for start in range(0, len(vectors), batch):
        stop = min(start + batch, len(vectors))
        data = _table(stop - start, vectors[start:stop], dim, start)
        if table is None:
            table = db.create_table(name, data=data)
        else:
            table.add(data)
    return table


def _exact_top(vectors: np.ndarray, query: np.ndarray, k: int = 10) -> np.ndarray:
    return np.argsort(-(vectors @ query))[:k]


def _fetch_vectors(result, dim: int) -> np.ndarray:
    column = result.column("vector").combine_chunks()
    return np.asarray(column.flatten(), dtype=np.float32).reshape(-1, dim)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rows", type=int, default=1_000_000)
    parser.add_argument("--dim", type=int, default=64)
    parser.add_argument("--clusters", type=int, default=256)
    parser.add_argument("--parts", type=int, default=1000)
    parser.add_argument("--queries", type=int, default=10)
    parser.add_argument("--path", type=Path, default=Path("data/tmp-f16-bench"))
    args = parser.parse_args(argv)

    if args.path.exists():
        shutil.rmtree(args.path)
    args.path.mkdir(parents=True)
    rng = np.random.default_rng(31)
    vectors = _vectors(args.rows, args.dim, args.clusters, rng)
    queries = vectors[: args.queries]
    exact = [_exact_top(vectors, query) for query in queries]
    rows_per_part = args.rows / args.parts
    sqrt_parts = round(math.sqrt(_TARGET_ROWS))
    rows_per_part_1b = _TARGET_ROWS / sqrt_parts

    db = lancedb.connect(str(args.path))
    print(
        f"rows={args.rows} dim={args.dim} parts={args.parts} "
        f"rows/part={rows_per_part:.0f}; 1B sqrt parts={sqrt_parts}, "
        f"rows/part={rows_per_part_1b:.0f}"
    )

    configs = [
        (
            "ivf_pq_8",
            IvfPq(distance_type="cosine", num_partitions=args.parts, num_sub_vectors=8),
        ),
        (
            "ivf_pq_16",
            IvfPq(
                distance_type="cosine", num_partitions=args.parts, num_sub_vectors=16
            ),
        ),
        (
            "ivf_rq_5",
            IvfRq(distance_type="cosine", num_partitions=args.parts, num_bits=5),
        ),
        ("ivf_flat", IvfFlat(distance_type="cosine", num_partitions=args.parts)),
    ]
    for name, config in configs:
        table = _write(db, f"positions_{name}", vectors, args.dim)
        started = time.perf_counter()
        table.create_index("vector", config=config, replace=True)
        build = time.perf_counter() - started
        index = table.list_indices()[0]
        index_bytes = int(index.size_bytes)
        index_per_row = index_bytes / args.rows
        for pool in (500, 2000):
            for nprobes in (10, 20, 40):
                times, recalls = [], []
                for index_no in range(args.queries):
                    builder = (
                        table.search(queries[index_no].astype(np.float16))
                        .nprobes(nprobes)
                        .limit(pool)
                        .select(["id", "vector"])
                    )
                    started = time.perf_counter()
                    result = builder.to_arrow()
                    elapsed = time.perf_counter() - started
                    ids = np.asarray(result.column("id").combine_chunks())
                    candidate = _fetch_vectors(result, args.dim)
                    scores = candidate @ queries[index_no]
                    top = ids[np.argsort(-scores)[:10]]
                    times.append(elapsed)
                    recalls.append(len(set(top.tolist()) & set(exact[index_no])) / 10)
                median = float(np.median(times))
                print(
                    f"{name} pool={pool} nprobes={nprobes}: "
                    f"search={median * 1000:.1f} ms, "
                    f"recall@10={np.mean(recalls):.3f}, "
                    f"index={index_per_row:.1f} B/row, build={build:.1f}s"
                )
        db.drop_table(f"positions_{name}")
    shutil.rmtree(args.path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
