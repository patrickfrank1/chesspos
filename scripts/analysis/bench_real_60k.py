"""Real-data benchmark for the position candidate index on GPU.

Scans a PGN sample, dedups within the batch, embeds positions in token-budget
batches, fits the affine codec, writes a LanceDB int8 position table, builds the
IVF_FLAT/Hamming signature index, and measures exact-vs-candidate retrieval.

Run on the GPU box with::

    PYTHONPATH=/workspace/chesspos python3 scripts/analysis/bench_real_60k.py \
        --pgn /workspace/bench60k/LumbrasGigabase_OTB_20k.pgn \
        --pgn /workspace/bench60k/LumbrasGigabase_Online_20k.pgn \
        --pgn /workspace/bench60k/chessmont_20k.pgn \
        --checkpoint data/models/foundation_64d_allmotifs/best_step16000.pt \
        --out /workspace/bench60k/results.json
"""

from __future__ import annotations

import argparse
import json
import multiprocessing
import os
import shutil
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Sequence

import chess
import numpy as np
import pyarrow as pa

from src.search.dedup import DedupCandidate, plan_dedup
from src.search.embedder import CheckpointEmbedder
from src.search.ingest import record_segments, split_for_game
from src.search.lancedb_store import LancePositionStore
from src.search.pgn import PgnScan, scan_pgn, scan_pgn_files
from src.dataset.token_stream import (
    CASTLE_BASE,
    EP_BASE,
    PIECE_BASE,
    TURN_WHITE,
)
from src.search.schema import (
    UNKNOWN_DATE,
    position_schema,
    result_to_code,
    split_to_code,
)
from src.search.signature import binary_signature, query_signature, signature_bytes
from src.search.vector_codec import fit_affine_codec, save_affine_codec
from segment_worker import tokenize_record


def _scan_one(item) -> PgnScan:
    path, limit = item
    return scan_pgn(path, limit=limit)


def _scan_parallel(paths, limit_per_file):
    if len(paths) == 1:
        return scan_pgn_files(paths, limit_per_file=limit_per_file)
    context = multiprocessing.get_context("spawn")
    with ProcessPoolExecutor(
        max_workers=min(len(paths), 3), mp_context=context
    ) as pool:
        scans = list(pool.map(_scan_one, [(path, limit_per_file) for path in paths]))
    return PgnScan(
        records=tuple(record for scan in scans for record in scan.records),
        games_seen=sum(scan.games_seen for scan in scans),
        empty_games=sum(scan.empty_games for scan in scans),
        parse_failures=sum(scan.parse_failures for scan in scans),
    )


def _codes(store: LancePositionStore) -> np.ndarray:
    table = store.table.to_arrow().select(["vector"])
    column = table.column("vector").combine_chunks()
    return np.asarray(column.flatten(), dtype=np.uint8).reshape(-1, store.dim)


def _exact_top(vectors: np.ndarray, query: np.ndarray, k: int = 10) -> list[int]:
    """Return exact top-k row indices by cosine."""
    scores = vectors @ query
    return np.argsort(-scores)[:k].tolist()


def _metadata_arrays(store: LancePositionStore):
    table = store.table.to_arrow().select(["game_id", "ply"])
    return (
        table.column("game_id").to_numpy(),
        table.column("ply").to_numpy(),
    )


def _candidate_pairs(
    store: LancePositionStore,
    signature: np.ndarray,
    *,
    limit: int,
    nprobes: int,
) -> list[tuple[int, int]]:
    rows = (
        store.table.search(signature, vector_column_name="vector_binary")
        .distance_type("hamming")
        .nprobes(nprobes)
        .limit(limit)
        .select(["game_id", "ply"])
        .to_arrow()
    )
    return list(
        zip(
            rows.column("game_id").to_pylist(),
            rows.column("ply").to_pylist(),
        )
    )


def _embed_batches(embedder, segments, batch_size: int):
    vectors = []
    for start in range(0, len(segments), batch_size):
        vectors.append(
            np.asarray(
                embedder.embed(segments[start : start + batch_size]),
                dtype=np.float32,
            )
        )
    return np.vstack(vectors)


def _calibration_vectors(records, embedder, count: int, batch_size: int):
    started = time.perf_counter()
    segments = []
    for record in records:
        game, _ = record_segments(record)
        segments.extend(game)
        if len(segments) >= count:
            break
    tokenize_seconds = time.perf_counter() - started
    started = time.perf_counter()
    vectors = _embed_batches(embedder, segments[:count], batch_size)
    return vectors, {
        "tokenize_seconds": tokenize_seconds,
        "embed_seconds": time.perf_counter() - started,
    }


def _pack_positions(segments) -> tuple[np.ndarray, np.ndarray]:
    """Vectorised equivalent of encode_position + piece_count for a batch."""
    values = np.stack([np.asarray(segment, dtype=np.int16) for segment in segments])
    if values.ndim != 2 or values.shape[1] != 67:
        raise ValueError("segments must have shape (n, 67)")
    squares = values[:, :64]
    codes = np.zeros((len(values), 64), dtype=np.uint8)
    pieces = (squares >= PIECE_BASE) & (squares < PIECE_BASE + 12)
    codes[pieces] = (squares[pieces] - PIECE_BASE + 1).astype(np.uint8)
    packed = np.zeros((len(values), 34), dtype=np.uint8)
    packed[:, :32] = (codes[:, 0::2] << 4) | codes[:, 1::2]

    flags = (values[:, 64] == TURN_WHITE).astype(np.uint8)
    castle = (values[:, 65] - CASTLE_BASE).astype(np.uint8)
    if np.any(castle > 15):
        raise ValueError("invalid castling token")
    flags |= castle << 1
    ep = values[:, 66].astype(np.int32) - EP_BASE
    valid_ep = ep > 0
    ep_square = np.where(
        ep <= 8,
        chess.A3 + ep - 1,
        chess.A6 + ep - 9,
    ).astype(np.uint8)
    flags[valid_ep] |= 0x20
    packed[:, 32] = flags
    packed[valid_ep, 33] = ep_square[valid_ep]
    counts = pieces.sum(axis=1).astype(np.uint8)
    return packed, counts


def _write_positions(
    records,
    embedder,
    store: LancePositionStore,
    codec,
    batch_size: int,
    write_chunk: int,
    workers: int,
    progress,
) -> int:
    pending_segments: list[np.ndarray] = []
    pending_meta = []
    pending_rows: list[tuple] = []
    written = 0
    wait_seconds = embed_seconds = build_seconds = add_seconds = 0.0

    def write_rows() -> None:
        nonlocal written, build_seconds, add_seconds
        if not pending_rows:
            return
        dim = embedder.dim
        started = time.perf_counter()
        codes = np.stack([row[4] for row in pending_rows]).astype(np.uint8)
        dates = [row[0].metadata.date or UNKNOWN_DATE for row in pending_rows]
        packed, piece_counts = _pack_positions([row[3] for row in pending_rows])
        table = pa.table(
            {
                "vector": pa.FixedSizeListArray.from_arrays(
                    pa.array(codes.reshape(-1)), dim
                ),
                "vector_binary": pa.FixedSizeListArray.from_arrays(
                    pa.array(binary_signature(codes).reshape(-1)),
                    signature_bytes(dim),
                ),
                "packed_position": pa.FixedSizeBinaryArray.from_buffers(
                    pa.binary(34),
                    len(pending_rows),
                    [None, pa.py_buffer(packed.tobytes())],
                ),
                "position_hash": pa.array(
                    [row[2] for row in pending_rows], pa.uint64()
                ),
                "game_id": pa.array(
                    [row[0].game_id for row in pending_rows], pa.uint64()
                ),
                "ply": pa.array([row[1] for row in pending_rows], pa.uint16()),
                "white_elo": pa.array(
                    [row[0].metadata.white_elo for row in pending_rows],
                    pa.uint16(),
                ),
                "black_elo": pa.array(
                    [row[0].metadata.black_elo for row in pending_rows],
                    pa.uint16(),
                ),
                "utc_date": pa.array(dates, pa.date32()),
                "year": pa.array(
                    [date.year if date != UNKNOWN_DATE else 0 for date in dates],
                    pa.uint16(),
                ),
                "result": pa.array(
                    [result_to_code(row[0].metadata.result) for row in pending_rows],
                    pa.uint8(),
                ),
                "split": pa.array(
                    [
                        split_to_code(split_for_game(row[0].game_id))
                        for row in pending_rows
                    ],
                    pa.uint8(),
                ),
                "n_pieces": pa.array(piece_counts, pa.uint8()),
            },
            schema=position_schema(dim, dtype="int8"),
        )
        build_seconds += time.perf_counter() - started
        started = time.perf_counter()
        store.table.add(table)
        add_seconds += time.perf_counter() - started
        written += len(pending_rows)
        pending_rows.clear()
        if progress is not None:
            progress(f"wrote {written:,} positions")

    def embed_batch() -> None:
        nonlocal embed_seconds
        if not pending_segments:
            return
        started = time.perf_counter()
        vectors = np.asarray(embedder.embed(pending_segments), dtype=np.float32)
        codes = codec.quantize(vectors)
        embed_seconds += time.perf_counter() - started
        for index, (record, ply, hash_value, segment) in enumerate(pending_meta):
            pending_rows.append((record, ply, hash_value, segment, codes[index]))
        pending_segments.clear()
        pending_meta.clear()
        if len(pending_rows) >= write_chunk:
            write_rows()

    context = multiprocessing.get_context("spawn")
    with ProcessPoolExecutor(max_workers=workers, mp_context=context) as pool:
        iterator = iter(zip(records, pool.map(tokenize_record, records, chunksize=4)))
        game_no = 0
        while True:
            started = time.perf_counter()
            try:
                item = next(iterator)
            except StopIteration:
                break
            wait_seconds += time.perf_counter() - started
            game_no += 1
            record, (segments, hashes) = item
            for ply, (segment, hash_value) in enumerate(zip(segments, hashes), start=1):
                pending_segments.append(segment)
                pending_meta.append((record, ply, hash_value, segment))
                if len(pending_segments) >= batch_size:
                    embed_batch()
            if progress is not None and game_no % 5000 == 0:
                progress(f"embedded {game_no:,}/{len(records):,} games", flush=True)
    embed_batch()
    write_rows()
    return written, {
        "worker_wait_seconds": wait_seconds,
        "embed_seconds": embed_seconds,
        "table_build_seconds": build_seconds,
        "lance_add_seconds": add_seconds,
    }


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pgn", action="append", required=True)
    parser.add_argument("--limit-per-file", type=int, default=None)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--db", default="/workspace/bench60k/positions")
    parser.add_argument("--embed-batch", type=int, default=2048)
    parser.add_argument("--write-chunk", type=int, default=50_000)
    parser.add_argument("--calibration", type=int, default=200_000)
    parser.add_argument("--workers", type=int, default=min(8, os.cpu_count() or 1))
    parser.add_argument("--queries", type=int, default=50)
    parser.add_argument("--nprobes", type=int, default=20)
    parser.add_argument("--pools", default="500,2000,4000")
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args(argv)

    paths = [Path(path) for path in args.pgn]
    out_path = Path(args.out)
    db_path = Path(args.db)
    if db_path.exists():
        shutil.rmtree(db_path)
    started = time.time()
    print("scanning PGNs...", flush=True)
    scan = _scan_parallel(paths, args.limit_per_file)
    candidates = [
        DedupCandidate(record.game_id, record.metadata, record.source)
        for record in scan.records
    ]
    plan = plan_dedup(candidates)
    accepted_ids = {candidate.game_id for candidate in plan.accepted}
    records = [record for record in scan.records if record.game_id in accepted_ids]
    print(
        f"games_seen={scan.games_seen} empty={scan.empty_games} "
        f"accepted={len(records):,}",
        flush=True,
    )

    embedder = CheckpointEmbedder(
        args.checkpoint, device=args.device, batch_size=args.embed_batch
    )
    print("calibrating codec...", flush=True)
    calibration, calibration_profile = _calibration_vectors(
        records, embedder, args.calibration, args.embed_batch
    )
    codec = fit_affine_codec(calibration)
    save_affine_codec(out_path.with_suffix(".codec.json"), codec)

    store = LancePositionStore(
        db_path,
        dim=embedder.dim,
        dtype="int8",
        codec=codec,
        create=True,
        overwrite=True,
    )
    print("embedding and writing positions...", flush=True)
    embed_started = time.time()
    written, write_profile = _write_positions(
        records,
        embedder,
        store,
        codec,
        args.embed_batch,
        args.write_chunk,
        args.workers,
        progress=lambda message: print(message, flush=True),
    )
    embed_seconds = time.time() - embed_started
    print(f"positions={written:,} embed_s={embed_seconds:.1f}", flush=True)

    print("building indexes...", flush=True)
    index_started = time.time()
    store.create_signature_index()
    store.create_scalar_indexes()
    store.optimize()
    index_seconds = time.time() - index_started
    codes = _codes(store)
    decoded = codec.dequantize(codes)
    decoded /= np.maximum(np.linalg.norm(decoded, axis=1, keepdims=True), 1e-12)
    table_bytes = sum(
        path.stat().st_size for path in db_path.rglob("*") if path.is_file()
    )

    rng = np.random.default_rng(11)
    query_rows = rng.choice(
        len(codes), size=min(args.queries, len(codes)), replace=False
    )
    exact_indices = [_exact_top(decoded, decoded[row], 10) for row in query_rows]
    game_ids, plies = _metadata_arrays(store)
    exact_pairs = [
        list(zip(game_ids[indices].tolist(), plies[indices].tolist()))
        for indices in exact_indices
    ]

    results = {
        "games_seen": scan.games_seen,
        "empty_games": scan.empty_games,
        "games_accepted": len(records),
        "duplicates_exact": plan.duplicates_exact,
        "duplicates_near": plan.duplicates_near,
        "duplicates_ambiguous": plan.duplicates_ambiguous,
        "positions": written,
        "dim": embedder.dim,
        "embed_seconds": embed_seconds,
        "positions_per_second": written / embed_seconds if embed_seconds else 0.0,
        "calibration_profile": calibration_profile,
        "write_profile": write_profile,
        "index_seconds": index_seconds,
        "table_bytes": table_bytes,
        "bytes_per_row": table_bytes / written if written else 0.0,
        "queries": len(query_rows),
        "pools": {},
    }
    for pool in (int(value) for value in args.pools.split(",")):
        latencies = []
        candidate_recalls = []
        reranked_recalls = []
        for row, exact in zip(query_rows, exact_pairs):
            signature = query_signature(codes[row])
            candidates = _candidate_pairs(
                store, signature, limit=pool, nprobes=args.nprobes
            )
            started_query = time.perf_counter()
            hits = store.search_codes(
                codes[row],
                limit=pool,
                candidate_limit=pool,
                nprobes=args.nprobes,
            )
            latencies.append(time.perf_counter() - started_query)
            candidate_set = set(candidates)
            candidate_recalls.append(len(candidate_set & set(exact)) / 10)
            reranked = [(hit.game_id, hit.ply) for hit in hits[:10]]
            reranked_recalls.append(len(set(reranked) & set(exact)) / 10)
        results["pools"][str(pool)] = {
            "latency_ms_median": float(np.median(latencies)) * 1000,
            "candidate_recall_at_10": float(np.mean(candidate_recalls)),
            "reranked_recall_at_10": float(np.mean(reranked_recalls)),
        }
        print(f"pool={pool} {results['pools'][str(pool)]}", flush=True)

    results["elapsed_seconds"] = time.time() - started
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(results, indent=2, sort_keys=True))
    store.close()
    print(json.dumps(results, indent=2, sort_keys=True), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
