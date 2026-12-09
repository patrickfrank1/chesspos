"""Benchmark LanceDB exact scan vs a tuned NumPy scan for the position rows.

Creates a synthetic table with the plan's 64-d int8 layout, measures exact
(candidate-pool) search latency, and extrapolates to the 834 M-row post-cut
target. Run with::

    uv run python scripts/analysis/bench_exact_scan.py --rows 5000000
"""

from __future__ import annotations

import argparse
import shutil
import time
from pathlib import Path

import lancedb
import numpy as np
import pyarrow as pa

_TARGET_ROWS = 834_000_000


def _batch(rows: int, dim: int, rng: np.random.Generator) -> pa.Table:
    vectors = rng.integers(0, 256, size=(rows, dim), dtype=np.uint8)
    packed = rng.integers(0, 256, size=(rows * 34,), dtype=np.uint8).tobytes()
    return pa.table(
        {
            "vector": pa.array(
                [row for row in vectors], type=pa.list_(pa.uint8(), dim)
            ),
            "packed_position": pa.array(
                [packed[index * 34 : (index + 1) * 34] for index in range(rows)],
                type=pa.binary(34),
            ),
            "position_hash": pa.array(
                rng.integers(0, 2**63, size=rows, dtype=np.uint64), pa.uint64()
            ),
            "game_id": pa.array(np.arange(rows, dtype=np.uint64), pa.uint64()),
            "ply": pa.array(
                rng.integers(1, 121, size=rows, dtype=np.uint16), pa.uint16()
            ),
            "year": pa.array(
                rng.integers(1990, 2027, size=rows, dtype=np.uint16), pa.uint16()
            ),
            "white_elo": pa.array(
                rng.integers(1000, 2900, size=rows, dtype=np.uint16), pa.uint16()
            ),
            "black_elo": pa.array(
                rng.integers(1000, 2900, size=rows, dtype=np.uint16), pa.uint16()
            ),
            "result": pa.array(
                rng.integers(0, 4, size=rows, dtype=np.uint8), pa.uint8()
            ),
            "split": pa.array(
                rng.integers(0, 2, size=rows, dtype=np.uint8), pa.uint8()
            ),
            "n_pieces": pa.array(
                rng.integers(2, 33, size=rows, dtype=np.uint8), pa.uint8()
            ),
        }
    )


def _select(builder):
    return builder.select(
        [
            "game_id",
            "ply",
            "packed_position",
            "white_elo",
            "black_elo",
            "year",
            "result",
            "split",
            "n_pieces",
            "_distance",
        ]
    )


def _time_lance(table, query, *, limit: int, repeats: int) -> list[float]:
    times = []
    for index in range(repeats):
        builder = _select(table.search(query)).limit(limit)
        started = time.perf_counter()
        builder.to_list()
        elapsed = time.perf_counter() - started
        if index > 0:
            times.append(elapsed)
    return times


def _numpy_scan(vectors: np.ndarray, query: np.ndarray, *, chunk: int = 1_000_000):
    """Cosine score every row in float32 chunks and return the top 500."""
    q = query.astype(np.float32)
    q_norm = float(np.linalg.norm(q))
    best = np.empty(0, dtype=np.float32)
    started = time.perf_counter()
    for start in range(0, len(vectors), chunk):
        block = vectors[start : start + chunk].astype(np.float32)
        norms = np.linalg.norm(block, axis=1)
        scores = (block @ q) / np.maximum(norms * q_norm, 1e-12)
        keep = np.argpartition(scores, -min(500, len(scores)))[-500:]
        best = np.concatenate([best, scores[keep]])
        best = np.sort(best)[-500:]
    return time.perf_counter() - started


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rows", type=int, default=2_000_000)
    parser.add_argument("--dim", type=int, default=64)
    parser.add_argument("--path", type=Path, default=Path("data/tmp-exact-bench"))
    parser.add_argument("--repeats", type=int, default=4)
    args = parser.parse_args(argv)

    if args.path.exists():
        shutil.rmtree(args.path)
    args.path.mkdir(parents=True)
    rng = np.random.default_rng(11)
    db = lancedb.connect(str(args.path))
    batch_size = min(1_000_000, args.rows)
    table = None
    for start in range(0, args.rows, batch_size):
        rows = min(batch_size, args.rows - start)
        data = _batch(rows, args.dim, rng)
        if table is None:
            table = db.create_table("positions", data=data)
        else:
            table.add(data)
    print(f"rows={table.count_rows()} dim={args.dim} path={args.path}")

    query = rng.integers(0, 256, size=args.dim, dtype=np.uint8)
    for limit in (10, 500):
        times = _time_lance(table, query, limit=limit, repeats=args.repeats)
        median = float(np.median(times))
        print(
            f"lance exact limit={limit}: median={median:.3f}s "
            f"({table.count_rows() / median:,.0f} rows/s) "
            f"extrapolated 834M={median * _TARGET_ROWS / table.count_rows():,.0f}s"
        )

    # Pure NumPy over the same target layout, limited by RAM.
    sample = min(args.rows, 2_000_000)
    vectors = rng.integers(0, 256, size=(sample, args.dim), dtype=np.uint8)
    scan = _numpy_scan(vectors, query)
    print(
        f"numpy scan={scan:.3f}s for {sample:,} rows "
        f"({sample / scan:,.0f} rows/s) "
        f"extrapolated 834M={scan * _TARGET_ROWS / sample:,.0f}s"
    )

    shutil.rmtree(args.path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
