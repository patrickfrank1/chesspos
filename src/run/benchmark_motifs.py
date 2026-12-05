"""Benchmark the motif extractor on real shard segments.

Usage:
    uv run python -m src.run.benchmark_motifs \
        --shard data/motif-etl/cache/train/lichess_db_standard_rated_2023-02/batch_0000.parquet \
        --games 500

Reports CPU ms/position for extraction and for the full ETL table builder
(extraction + 387-byte feature encoding + token packing).
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq

from src.dataset.motif_features import MotifFeatureCodec
from src.dataset.motifs import MotifSchema, extract_features_from_segment
from src.dataset.optimized_dataset import build_tables


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--shard", required=True, help="Path to a source shard")
    parser.add_argument("--games", type=int, default=500, help="Games to benchmark")
    return parser.parse_args()


def segments_from_shard(path: str, games: int):
    parquet = pq.ParquetFile(path)
    remaining = games
    for batch in parquet.iter_batches(batch_size=min(games, 1000), columns=["packed"]):
        if remaining <= 0:
            break
        for row in batch.column("packed").to_pylist()[:remaining]:
            for index in range((len(row) - 1) // 68):
                yield np.asarray(row[1 + index * 68 : 1 + index * 68 + 67], np.int16)
        remaining -= min(remaining, len(batch.column("packed")))
    return


def main() -> int:
    args = parse_args()
    if not Path(args.shard).is_file():
        raise FileNotFoundError(args.shard)
    schema = MotifSchema.default()
    codec = MotifFeatureCodec(schema)
    segments = list(segments_from_shard(args.shard, args.games))
    if not segments:
        raise ValueError("no segments found")
    for segment in segments[:20]:
        extract_features_from_segment(segment, schema)
    started = time.process_time()
    for segment in segments:
        extract_features_from_segment(segment, schema)
    extraction = time.process_time() - started

    batch = next(
        pq.ParquetFile(args.shard).iter_batches(batch_size=min(args.games, 1000))
    )
    build_tables(batch, codec)
    started = time.process_time()
    token_table, feature_table = build_tables(batch, codec)
    builder = time.process_time() - started
    positions = sum(batch.column("n_positions").to_pylist())
    assert token_table is not None
    print(f"positions       {len(segments)}")
    print(
        f"extraction      {extraction:.2f} CPU-s  "
        f"{1000 * extraction / len(segments):.3f} ms/position"
    )
    print(
        f"build_tables    {builder:.2f} CPU-s  "
        f"{1000 * builder / positions:.3f} ms/position  "
        f"({token_table.num_rows} games)"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
