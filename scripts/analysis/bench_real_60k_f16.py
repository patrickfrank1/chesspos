"""Real-data benchmark for the float16 + IVF_PQ position index, from scratch.

Builds the database from the same 60k PGN games used by the C 64-bit benchmark,
but through the production path: pass-1 scan and dedup, tokenizer workers,
``CheckpointEmbedder``, ``encode_positions_batch``, ``PositionRow`` validation,
``LancePositionStore.add`` (``rows_to_table``), ``create_index``, ``search`` with
``refine_factor`` and ``group_position_hits``.

Run on the GPU box with::

    PYTHONPATH=/workspace/chesspos python3 \
        scripts/analysis/bench_real_60k_f16.py \
        --pgn /workspace/bench60k/LumbrasGigabase_OTB_20k.pgn \
        --pgn /workspace/bench60k/LumbrasGigabase_Online_20k.pgn \
        --pgn /workspace/bench60k/chessmont_20k.pgn \
        --checkpoint data/models/foundation_64d_allmotifs/best_step16000.pt \
        --db /workspace/bench60k/float16 \
        --out /workspace/bench60k/results_float16.json
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import math
import multiprocessing
import shutil
import time
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from pathlib import Path
from typing import Sequence

import numpy as np
from segment_worker import tokenize_record

from src.search.codec import encode_positions_batch
from src.search.dedup import DedupCandidate, plan_dedup
from src.search.embedder import CheckpointEmbedder
from src.search.ingest import _position_rows, record_segments, split_for_game
from src.search.lancedb_store import LancePositionStore
from src.search.pgn import PgnScan, scan_pgn, scan_pgn_files
from src.search.query import group_position_hits
from src.modeling.varlen import FLASH_AVAILABLE
from src.search.schema import UNKNOWN_DATE, PositionRow


def log(message: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {message}", flush=True)
    return


def _peak_rate(timeline, window_seconds: float) -> float:
    """Maximum positions/s over any window of at most ``window_seconds``."""
    if len(timeline) < 2:
        return 0.0
    best = 0.0
    start = 0
    for end in range(1, len(timeline)):
        end_time, end_count = timeline[end]
        while end_time - timeline[start][0] > window_seconds:
            start += 1
        elapsed = end_time - timeline[start][0]
        if elapsed > 0:
            best = max(best, (end_count - timeline[start][1]) / elapsed)
    return best


def _throughput_summary(profile: dict, rows: int) -> dict:
    embed_timeline = profile.get("embed_timeline", [])
    pipeline_timeline = profile.get("pipeline_timeline", [])
    summary = {
        "positions": rows,
        "embed_only_positions_per_second": rows / profile["embed_seconds"]
        if profile.get("embed_seconds")
        else 0.0,
    }
    for name, timeline in (
        ("embedding", embed_timeline),
        ("pipeline", pipeline_timeline),
    ):
        for window in (5, 10, 30):
            summary[f"peak_{window}s_{name}_positions_per_second"] = _peak_rate(
                timeline, float(window)
            )
    if pipeline_timeline:
        elapsed = pipeline_timeline[-1][0] - pipeline_timeline[0][0]
        summary["measured_pipeline_positions_per_second"] = (
            (pipeline_timeline[-1][1] - pipeline_timeline[0][1]) / elapsed
            if elapsed > 0
            else 0.0
        )
    return summary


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


def _rows_from_batch(
    metadata: Sequence[tuple],
    vectors: np.ndarray,
    packed: np.ndarray,
    pieces: np.ndarray,
) -> list[PositionRow]:
    rows = []
    for index, (record, ply, hash_value, _segment) in enumerate(metadata):
        date = record.metadata.date or UNKNOWN_DATE
        rows.append(
            PositionRow(
                vector=np.asarray(vectors[index], dtype=np.float32),
                packed_position=bytes(packed[index]),
                position_hash=int(hash_value),
                game_id=record.game_id,
                ply=int(ply),
                white_elo=record.metadata.white_elo,
                black_elo=record.metadata.black_elo,
                utc_date=date,
                year=date.year if date != UNKNOWN_DATE else 0,
                result=record.metadata.result,
                split=split_for_game(record.game_id),
                n_pieces=int(pieces[index]),
            )
        )
    return rows


def _write_positions(
    records,
    embedder,
    store: LancePositionStore,
    batch_size: int,
    write_chunk: int,
    workers: int,
) -> tuple[int, dict]:
    pending_segments: list[np.ndarray] = []
    pending_meta: list[tuple] = []
    pending_rows: list[PositionRow] = []
    written = 0
    worker_wait_seconds = 0.0
    embed_seconds = 0.0
    pack_seconds = 0.0
    row_seconds = 0.0
    store_add_seconds = 0.0
    embed_timeline: list[list[float]] = []
    pipeline_timeline: list[list[float]] = []
    dim = embedder.dim
    started_all = time.perf_counter()
    embedded = 0

    def write_rows() -> None:
        nonlocal written, store_add_seconds
        if not pending_rows:
            return
        started = time.perf_counter()
        store.add(pending_rows)
        store_add_seconds += time.perf_counter() - started
        written += len(pending_rows)
        pending_rows.clear()
        log(f"wrote {written:,} positions")

    def embed_batch() -> None:
        nonlocal embedded, embed_seconds, pack_seconds, row_seconds
        if not pending_segments:
            return
        started = time.perf_counter()
        vectors = np.asarray(embedder.embed(pending_segments), dtype=np.float32)
        embed_seconds += time.perf_counter() - started
        embedded += len(vectors)
        embed_timeline.append([round(embed_seconds, 4), float(embedded)])
        if vectors.shape != (len(pending_segments), dim):
            raise RuntimeError(
                f"embedder returned {vectors.shape}, expected "
                f"{(len(pending_segments), dim)}"
            )
        started = time.perf_counter()
        packed, pieces = encode_positions_batch([meta[3] for meta in pending_meta])
        pack_seconds += time.perf_counter() - started
        started = time.perf_counter()
        pending_rows.extend(_rows_from_batch(pending_meta, vectors, packed, pieces))
        row_seconds += time.perf_counter() - started
        pending_segments.clear()
        pending_meta.clear()
        if len(pending_rows) >= write_chunk:
            write_rows()
        pipeline_timeline.append(
            [round(time.perf_counter() - started_all, 4), float(embedded)]
        )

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
            worker_wait_seconds += time.perf_counter() - started
            game_no += 1
            record, (segments, hashes) = item
            for ply, (segment, hash_value) in enumerate(zip(segments, hashes), start=1):
                pending_segments.append(segment)
                pending_meta.append((record, ply, hash_value, segment))
                if len(pending_segments) >= batch_size:
                    embed_batch()
            if game_no % 5000 == 0:
                log(f"embedded {game_no:,}/{len(records):,} games")
    embed_batch()
    write_rows()
    profile = {
        "worker_wait_seconds": worker_wait_seconds,
        "embed_seconds": embed_seconds,
        "pack_seconds": pack_seconds,
        "row_seconds": row_seconds,
        "store_add_seconds": store_add_seconds,
        "embed_timeline": embed_timeline,
        "pipeline_timeline": pipeline_timeline,
    }
    return written, profile


def _verify_fast_rows(records, embedder) -> dict:
    """Compare the batched row builder against production ``_position_rows``."""
    checked = 0
    mismatches = []
    dim = embedder.dim
    for record in records:
        segments, hashes = record_segments(record)
        if not segments:
            continue
        vectors = np.asarray(embedder.embed(segments), dtype=np.float32)
        plies = list(range(1, len(segments) + 1))
        expected = _position_rows(record, segments, hashes, vectors, plies)
        packed, pieces = encode_positions_batch(segments)
        metadata = [
            (record, ply, hash_value, segment)
            for ply, hash_value, segment in zip(plies, hashes, segments)
        ]
        actual = _rows_from_batch(metadata, vectors, packed, pieces)
        if len(actual) != len(expected):
            mismatches.append(
                {
                    "game_id": record.game_id,
                    "reason": "row count",
                    "expected": len(expected),
                    "actual": len(actual),
                }
            )
            continue
        for index, (fast, slow) in enumerate(zip(actual, expected)):
            if not np.allclose(fast.vector, slow.vector, atol=0.0, rtol=0.0):
                mismatches.append(
                    {"game_id": record.game_id, "ply": index + 1, "reason": "vector"}
                )
            for field in (
                "packed_position",
                "position_hash",
                "game_id",
                "ply",
                "white_elo",
                "black_elo",
                "utc_date",
                "year",
                "result",
                "split",
                "n_pieces",
            ):
                if getattr(fast, field) != getattr(slow, field):
                    mismatches.append(
                        {"game_id": record.game_id, "ply": index + 1, "reason": field}
                    )
            checked += 1
        if checked >= 2000:
            break
    return {"rows_checked": checked, "mismatches": mismatches[:20], "dim": dim}


def _exact_top(vectors: np.ndarray, query: np.ndarray, k: int = 10) -> np.ndarray:
    k = min(k, len(vectors))
    scores = vectors @ query
    top = np.argpartition(-scores, k - 1)[:k]
    return top[np.argsort(-scores[top])]


def _ground_truth(vectors, game_ids, plies, query_rows, k=10):
    unique_games, inverse = np.unique(game_ids, return_inverse=True)
    positions = []
    games = []
    for row in query_rows:
        query = vectors[row]
        top = _exact_top(vectors, query, k)
        positions.append((game_ids[top], plies[top]))
        scores = vectors @ query
        best = np.full(unique_games.size, -np.inf, dtype=np.float32)
        np.maximum.at(best, inverse, scores)
        game_k = min(k, unique_games.size)
        game_top = np.argpartition(-best, game_k - 1)[:game_k]
        game_top = game_top[np.argsort(-best[game_top])]
        games.append(unique_games[game_top])
    return positions, games


def _evaluate(store, queries, ground_truth, pools, nprobes_values):
    exact_positions, exact_games = ground_truth
    results = {}
    for nprobes in nprobes_values:
        for pool in pools:
            candidate_recall = []
            position_recall = []
            game_recall = []
            latencies = []
            for index, query in enumerate(queries):
                started = time.perf_counter()
                hits = store.search(
                    query,
                    limit=pool,
                    nprobes=nprobes,
                    refine_factor=1,
                )
                latencies.append((time.perf_counter() - started) * 1000.0)
                exact_g, exact_p = exact_positions[index]
                exact_pairs = set(zip(exact_g.tolist(), exact_p.tolist()))
                candidate_recall.append(
                    len({(hit.game_id, hit.ply) for hit in hits} & exact_pairs) / 10.0
                )
                top = hits[:10]
                position_recall.append(
                    len({(hit.game_id, hit.ply) for hit in top} & exact_pairs) / 10.0
                )
                grouped = group_position_hits(hits, n_games=10)
                game_recall.append(
                    len(
                        {hit.game_id for hit in grouped}
                        & set(exact_games[index].tolist())
                    )
                    / 10.0
                )
            results[f"{nprobes}:{pool}"] = {
                "nprobes": nprobes,
                "pool": pool,
                "candidate_recall_at_10": float(np.mean(candidate_recall)),
                "position_recall_at_10": float(np.mean(position_recall)),
                "game_recall_at_10": float(np.mean(game_recall)),
                "latency_ms_median": float(np.median(latencies)),
                "latency_ms_p95": float(np.percentile(latencies, 95)),
            }
            log(f"nprobes={nprobes} pool={pool}: {results[f'{nprobes}:{pool}']}")
    return results


def _concurrency(store, queries, levels, nprobes: int, pool: int):
    def one(query) -> None:
        store.search(query, limit=pool, nprobes=nprobes, refine_factor=1)

    results = {}
    for level in levels:
        try:
            started = time.perf_counter()
            with ThreadPoolExecutor(max_workers=level) as executor:
                list(executor.map(one, queries))
            elapsed = time.perf_counter() - started
            results[str(level)] = {
                "queries": len(queries),
                "seconds": elapsed,
                "queries_per_second": len(queries) / elapsed if elapsed else 0.0,
            }
        except Exception as error:  # noqa: BLE001 - report, do not abort the run
            results[str(level)] = {"error": repr(error)}
    return results


def _build_index(
    store, index_type: str, partitions: int, sub_vectors: int, rows: int
) -> dict:
    started = time.perf_counter()
    store.create_index(
        index_type=index_type,
        num_partitions=partitions,
        num_sub_vectors=sub_vectors if index_type == "ivf_pq" else None,
    )
    seconds = time.perf_counter() - started
    index = next(iter(store.table.list_indices()))
    return {
        "kind": index_type,
        "num_sub_vectors": sub_vectors,
        "partitions": partitions,
        "build_seconds": seconds,
        "build_rows_per_second": rows / seconds if seconds else 0.0,
        "index_bytes": int(index.size_bytes),
    }


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pgn", action="append", default=[])
    parser.add_argument("--limit-per-file", type=int, default=None)
    parser.add_argument("--checkpoint", default=None)
    parser.add_argument("--db", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--embed-batch", type=int, default=4096)
    parser.add_argument("--write-chunk", type=int, default=50_000)
    parser.add_argument("--workers", type=int, default=16)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--queries", type=int, default=50)
    parser.add_argument("--pools", default="500,2000,4000")
    parser.add_argument("--nprobes", default="10,20,40,80")
    parser.add_argument("--indexes", default="ivf_pq")
    parser.add_argument("--sub-vectors", default="16")
    parser.add_argument("--partitions", type=int, default=0, help="0 = sqrt(rows)")
    parser.add_argument("--concurrency", default="1,4,16")
    parser.add_argument("--reuse-db", action="store_true")
    parser.add_argument("--skip-verify", action="store_true")
    args = parser.parse_args(argv)

    started_all = time.time()
    db_path = Path(args.db)
    out_path = Path(args.out)
    results = {
        "games_seen": 0,
        "games_accepted": 0,
        "positions": 0,
        "write_profile": {},
        "index_seconds": 0.0,
        "table_bytes": 0,
        "live_bytes": 0,
        "queries": 0,
        "pools": {},
        "indexes": {},
    }

    if args.reuse_db:
        store = LancePositionStore(
            db_path, dim=64, dtype="float16", codec=None, create=False
        )
        if store.count() == 0:
            raise SystemExit(f"{db_path} has no rows; run without --reuse-db")
        log(f"reusing {store.count():,} rows from {db_path}")
        rows = store.count()
        results["positions"] = rows
    else:
        if not args.pgn:
            raise SystemExit("--pgn is required unless --reuse-db is set")
        if args.checkpoint is None:
            raise SystemExit("--checkpoint is required unless --reuse-db is set")
        paths = [Path(path) for path in args.pgn]
        if db_path.exists():
            shutil.rmtree(db_path)
        log("scanning PGNs...")
        scan = _scan_parallel(paths, args.limit_per_file)
        candidates = [
            DedupCandidate(record.game_id, record.metadata, record.source)
            for record in scan.records
        ]
        plan = plan_dedup(candidates)
        accepted_ids = {candidate.game_id for candidate in plan.accepted}
        records = [record for record in scan.records if record.game_id in accepted_ids]
        log(
            f"games_seen={scan.games_seen} empty={scan.empty_games} "
            f"accepted={len(records):,}"
        )
        results.update(
            {
                "games_seen": scan.games_seen,
                "empty_games": scan.empty_games,
                "games_accepted": len(records),
                "duplicates_exact": plan.duplicates_exact,
                "duplicates_near": plan.duplicates_near,
                "duplicates_ambiguous": plan.duplicates_ambiguous,
            }
        )

        embedder = CheckpointEmbedder(
            args.checkpoint, device=args.device, batch_size=args.embed_batch
        )
        log(
            f"embedder dim={embedder.dim} device={embedder.device} "
            f"flash={FLASH_AVAILABLE}"
        )
        if not args.skip_verify:
            verification = _verify_fast_rows(records[:10], embedder)
            log(
                f"row-builder verification: {verification['rows_checked']} rows checked"
            )
            if verification["mismatches"]:
                raise RuntimeError(
                    f"batched rows differ from _position_rows: {verification['mismatches']}"
                )
            results["row_builder_verification"] = verification

        store = LancePositionStore(
            db_path,
            dim=embedder.dim,
            dtype="float16",
            codec=None,
            create=True,
            overwrite=True,
        )
        log("embedding and writing float16 positions...")
        embed_started = time.perf_counter()
        rows, write_profile = _write_positions(
            records,
            embedder,
            store,
            args.embed_batch,
            args.write_chunk,
            args.workers,
        )
        embed_seconds = time.perf_counter() - embed_started
        results["positions"] = rows
        results["embed_seconds"] = embed_seconds
        results["positions_per_second"] = rows / embed_seconds if embed_seconds else 0.0
        results["write_profile"] = write_profile
        results["throughput"] = _throughput_summary(write_profile, rows)
        log(
            f"positions={rows:,} in {embed_seconds:.1f}s "
            f"({results['positions_per_second']:,.0f}/s)"
        )
        log(f"throughput: {results['throughput']}")
        del records

    table = store.table
    if table.count_rows() != rows:
        raise RuntimeError(f"table has {table.count_rows():,} rows, expected {rows:,}")

    live_arrow = table.to_arrow()
    results["live_bytes"] = live_arrow.nbytes
    results["live_bytes_per_row"] = live_arrow.nbytes / rows
    log(
        f"live table {live_arrow.nbytes / 1e6:.1f} MB ({live_arrow.nbytes / rows:.1f} B/row)"
    )

    vectors = np.asarray(
        live_arrow.column("vector").combine_chunks().flatten(), dtype=np.float32
    ).reshape(rows, store.dim)
    vectors /= np.maximum(np.linalg.norm(vectors, axis=1, keepdims=True), 1e-12)
    game_ids = live_arrow.column("game_id").to_numpy()
    plies = live_arrow.column("ply").to_numpy()
    del live_arrow

    rng = np.random.default_rng(11)
    query_rows = rng.choice(rows, size=min(args.queries, rows), replace=False)
    queries = np.ascontiguousarray(vectors[query_rows])
    started = time.perf_counter()
    ground_truth = _ground_truth(vectors, game_ids, plies, query_rows)
    results["ground_truth_seconds"] = time.perf_counter() - started
    log(f"ground truth in {results['ground_truth_seconds']:.1f}s")
    del vectors

    pools = [int(value) for value in args.pools.split(",")]
    nprobes_values = [int(value) for value in args.nprobes.split(",")]
    partitions = (
        args.partitions if args.partitions > 0 else max(1, round(math.sqrt(rows)))
    )
    results.update(
        {
            "rows": rows,
            "dim": store.dim,
            "queries": len(query_rows),
            "pools": pools,
            "nprobes": nprobes_values,
            "partitions": partitions,
        }
    )

    index_started = time.perf_counter()
    for index_type in [
        value.strip() for value in args.indexes.split(",") if value.strip()
    ]:
        sub_vectors_values = (
            [int(value) for value in args.sub_vectors.split(",")]
            if index_type == "ivf_pq"
            else [0]
        )
        for sub_vectors in sub_vectors_values:
            name = index_type + (f"_sv{sub_vectors}" if index_type == "ivf_pq" else "")
            log(f"building {name} ({partitions} partitions)")
            built = _build_index(store, index_type, partitions, sub_vectors, rows)
            log(
                f"{name} built in {built['build_seconds']:.1f}s, "
                f"{built['index_bytes'] / 1e6:.1f} MB "
                f"({built['index_bytes'] / rows:.1f} B/row)"
            )
            metrics = _evaluate(store, queries, ground_truth, pools, nprobes_values)
            concurrency_nprobes = 20 if 20 in nprobes_values else nprobes_values[0]
            concurrency_pool = 2000 if 2000 in pools else pools[-1]
            concurrency = _concurrency(
                store,
                queries,
                [int(value) for value in args.concurrency.split(",")],
                concurrency_nprobes,
                concurrency_pool,
            )
            results["indexes"][name] = {
                **built,
                "index_bytes_per_row": built["index_bytes"] / rows,
                "concurrency_nprobes": concurrency_nprobes,
                "concurrency_pool": concurrency_pool,
                "concurrency": concurrency,
                "metrics": metrics,
            }
    results["index_seconds"] = time.perf_counter() - index_started

    store.create_scalar_indexes()
    started = time.perf_counter()
    table.optimize(cleanup_older_than=dt.timedelta(0))
    results["cleanup_seconds"] = time.perf_counter() - started
    results["table_bytes"] = int(store.byte_size())
    results["bytes_per_row"] = results["table_bytes"] / rows
    log(
        f"on-disk after cleanup {results['table_bytes'] / 1e6:.1f} MB ({results['bytes_per_row']:.1f} B/row)"
    )

    results["elapsed_seconds"] = time.time() - started_all
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(results, indent=2, sort_keys=True))
    log(f"wrote {out_path}")
    print(json.dumps(results, indent=2, sort_keys=True), flush=True)
    store.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
