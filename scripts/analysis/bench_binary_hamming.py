"""Benchmark binary-signature Hamming candidate search + int8 rerank.

Builds a synthetic table with the plan's 64-d int8 codes plus a packed binary
signature, indexes the signature with IVF_FLAT/Hamming, and measures the
end-to-end candidate + rerank latency at a 5 M-row scale. Extrapolates to the
1 B target for a sqrt(N) partition policy.

Run with::

    uv run python scripts/analysis/bench_binary_hamming.py --rows 2000000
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
from lancedb.index import IvfFlat

_TARGET_ROWS = 1_000_000_000


def _make_vectors(rows: int, dim: int, clusters: int, rng: np.random.Generator):
    centers = rng.normal(size=(clusters, dim)).astype(np.float32)
    labels = rng.integers(0, clusters, size=rows)
    base = centers[labels] + rng.normal(scale=0.4, size=(rows, dim)).astype(np.float32)
    base /= np.linalg.norm(base, axis=1, keepdims=True)
    low = base.min(axis=0)
    high = base.max(axis=0)
    scale = np.maximum((high - low) / 255.0, 1e-6)
    codes = np.rint((base - low) / scale).clip(0, 255).astype(np.uint8)
    decoded = low + codes.astype(np.float32) * scale
    decoded /= np.linalg.norm(decoded, axis=1, keepdims=True)
    return codes, decoded, low, scale


def _signature(codes: np.ndarray, levels: int) -> np.ndarray:
    """Pack per-dimension threshold planes into bytes for Hamming search."""
    q = (codes.astype(np.int16) * levels // 256).clip(0, levels - 1)
    planes = [
        ((q >> bit) & 1).astype(np.uint8) for bit in range(int(math.log2(levels)))
    ]
    return np.packbits(np.concatenate(planes, axis=1), axis=1).astype(np.uint8)


def _table(rows: int, codes: np.ndarray, signature: np.ndarray, dim: int, start: int):
    packed = np.zeros((rows, 34), dtype=np.uint8).tobytes()
    ids = np.arange(start, start + rows, dtype=np.uint64)
    return pa.table(
        {
            "vector_binary": pa.array(
                [row for row in signature],
                type=pa.list_(pa.uint8(), signature.shape[1]),
            ),
            "vector": pa.array([row for row in codes], type=pa.list_(pa.uint8(), dim)),
            "id": pa.array(ids, pa.uint64()),
            "game_id": pa.array(ids // 80, pa.uint64()),
            "ply": pa.array((np.arange(rows) % 80 + 1).astype(np.uint16), pa.uint16()),
            "packed_position": pa.array(
                [packed[index * 34 : (index + 1) * 34] for index in range(rows)],
                pa.binary(34),
            ),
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


def _write(db, name: str, codes: np.ndarray, signature: np.ndarray, dim: int):
    table = None
    batch = 1_000_000
    for start in range(0, len(codes), batch):
        stop = min(start + batch, len(codes))
        data = _table(
            stop - start, codes[start:stop], signature[start:stop], dim, start
        )
        if table is None:
            table = db.create_table(name, data=data)
        else:
            table.add(data)
    return table


def _exact_top(vectors: np.ndarray, query: np.ndarray, k: int = 10) -> np.ndarray:
    return np.argsort(-(vectors @ query))[:k]


def _codes_from_arrow(table_result, dim: int) -> np.ndarray:
    column = table_result.column("vector").combine_chunks()
    return np.asarray(column.flatten(), dtype=np.uint8).reshape(-1, dim)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rows", type=int, default=2_000_000)
    parser.add_argument("--dim", type=int, default=64)
    parser.add_argument("--clusters", type=int, default=256)
    parser.add_argument("--parts", type=int, default=1024)
    parser.add_argument("--queries", type=int, default=10)
    parser.add_argument("--pools", default="500,2000")
    parser.add_argument("--path", type=Path, default=Path("data/tmp-binary-bench"))
    args = parser.parse_args(argv)

    if args.path.exists():
        shutil.rmtree(args.path)
    args.path.mkdir(parents=True)
    rng = np.random.default_rng(21)
    codes, vectors, low, scale = _make_vectors(args.rows, args.dim, args.clusters, rng)
    queries = vectors[: args.queries]
    exact = [_exact_top(vectors, query) for query in queries]
    rows_per_part = args.rows / args.parts
    sqrt_parts = round(math.sqrt(_TARGET_ROWS))

    db = lancedb.connect(str(args.path))
    print(
        f"rows={args.rows} dim={args.dim} parts={args.parts} "
        f"rows/part={rows_per_part:.0f}; 1B sqrt parts={sqrt_parts}"
    )

    for levels, label in (
        (2, "64-bit (8B)"),
        (4, "128-bit (16B)"),
        (16, "256-bit (32B)"),
    ):
        signature = _signature(codes, levels)
        table = _write(db, f"positions_{levels}", codes, signature, args.dim)
        started = time.perf_counter()
        table.create_index(
            "vector_binary",
            config=IvfFlat(distance_type="hamming", num_partitions=args.parts),
            replace=True,
        )
        build = time.perf_counter() - started
        query_sig = _signature(codes[: args.queries], levels)
        # Fixed query overhead: one probe, one row, ids only.
        fixed_times = []
        for index in range(args.queries):
            builder = (
                table.search(query_sig[index], vector_column_name="vector_binary")
                .distance_type("hamming")
                .nprobes(1)
                .limit(1)
                .select(["id"])
            )
            started = time.perf_counter()
            builder.to_arrow()
            fixed_times.append(time.perf_counter() - started)
        fixed_ms = float(np.median(fixed_times)) * 1000
        pools = [int(value) for value in args.pools.split(",")]
        for pool in pools:
            for nprobes in (10, 20, 40):
                times, id_times, reranks, recalls = [], [], [], []
                for index in range(args.queries):
                    builder = (
                        table.search(
                            query_sig[index],
                            vector_column_name="vector_binary",
                        )
                        .distance_type("hamming")
                        .nprobes(nprobes)
                        .limit(pool)
                        .select(["id", "vector"])
                    )
                    started = time.perf_counter()
                    result = builder.to_arrow()
                    elapsed = time.perf_counter() - started
                    id_builder = (
                        table.search(
                            query_sig[index],
                            vector_column_name="vector_binary",
                        )
                        .distance_type("hamming")
                        .nprobes(nprobes)
                        .limit(pool)
                        .select(["id"])
                    )
                    started = time.perf_counter()
                    id_builder.to_arrow()
                    id_elapsed = time.perf_counter() - started
                    ids = np.asarray(result.column("id").combine_chunks())
                    candidate_codes = _codes_from_arrow(result, args.dim)
                    started = time.perf_counter()
                    decoded = low + candidate_codes.astype(np.float32) * scale
                    decoded /= np.maximum(
                        np.linalg.norm(decoded, axis=1, keepdims=True), 1e-12
                    )
                    scores = decoded @ queries[index]
                    top = ids[np.argsort(-scores)[:10]]
                    rerank = time.perf_counter() - started
                    times.append(elapsed)
                    id_times.append(id_elapsed)
                    reranks.append(rerank)
                    recalls.append(len(set(top.tolist()) & set(exact[index])) / 10)
                median = float(np.median(times))
                id_median = float(np.median(id_times))
                scan_ms = max(id_median * 1000 - fixed_ms, 1e-3)
                scan_rate = scan_ms / (nprobes * rows_per_part)
                scan_1b = scan_rate * nprobes * (_TARGET_ROWS / sqrt_parts)
                fetch_ms = max(median * 1000 - id_median * 1000, 0.0)
                estimate = fixed_ms / 1000 + scan_1b / 1000 + fetch_ms / 1000
                rerank_ms = float(np.median(reranks)) * 1000
                print(
                    f"{label} pool={pool} nprobes={nprobes}: "
                    f"search={median * 1000:.1f} ms, rerank={rerank_ms:.1f} ms, "
                    f"recall@10={np.mean(recalls):.3f}, "
                    f"1B est={estimate:.2f} s "
                    f"(fixed {fixed_ms:.1f} ms, build {build:.1f}s)"
                )
        db.drop_table(f"positions_{levels}")
    shutil.rmtree(args.path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
