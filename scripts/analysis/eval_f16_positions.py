"""Board-level recall analysis for the float16 IVF_PQ position index.

The strict ``(game_id, ply)`` recall used by the C 64-bit benchmark
under-counts matches when identical positions occur at several plies/games:
the exact top-10 and the returned top-10 can contain the same boards but
different identities. This script measures both:

- strict ``(game_id, ply)`` recall, for comparability, and
- distinct-board recall using the 34-byte packed position (the semantic
  "did we return the same positions?" metric),
- game-level recall (U1 grouping).

It runs against an existing database/index; no ingest or re-embedding.

Run with::

    PYTHONPATH=/workspace/chesspos python3 \
        scripts/analysis/eval_f16_positions.py \
        --db /workspace/bench60k/f16_full \
        --out /workspace/bench60k/eval_float16_boards.json
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Sequence

import numpy as np

from src.search.lancedb_store import LancePositionStore
from src.search.query import group_position_hits


def log(message: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {message}", flush=True)
    return


def _exact_top(vectors: np.ndarray, query: np.ndarray, k: int = 10) -> np.ndarray:
    k = min(k, len(vectors))
    scores = vectors @ query
    top = np.argpartition(-scores, k - 1)[:k]
    return top[np.argsort(-scores[top])]


def _ground_truth(vectors, game_ids, query_rows, k: int = 10):
    unique_games, inverse = np.unique(game_ids, return_inverse=True)
    positions = []
    games = []
    for row in query_rows:
        query = vectors[row]
        positions.append(_exact_top(vectors, query, k))
        scores = vectors @ query
        best = np.full(unique_games.size, -np.inf, dtype=np.float32)
        np.maximum.at(best, inverse, scores)
        game_k = min(k, unique_games.size)
        game_top = np.argpartition(-best, game_k - 1)[:game_k]
        game_top = game_top[np.argsort(-best[game_top])]
        games.append(unique_games[game_top])
    return positions, games


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--db", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--queries", type=int, default=50)
    parser.add_argument("--pools", default="500,2000,4000")
    parser.add_argument("--nprobes", default="10,20,40,80")
    args = parser.parse_args(argv)

    started_all = time.time()
    store = LancePositionStore(args.db, dim=64, dtype="float16", create=False)
    rows = store.count()
    log(f"{rows:,} rows")

    live = store.table.to_arrow()
    vectors = np.asarray(
        live.column("vector").combine_chunks().flatten(), dtype=np.float32
    ).reshape(rows, store.dim)
    vectors /= np.maximum(np.linalg.norm(vectors, axis=1, keepdims=True), 1e-12)
    game_ids = live.column("game_id").to_numpy()
    plies = live.column("ply").to_numpy()
    packed = live.column("packed_position").combine_chunks()

    rng = np.random.default_rng(11)
    query_rows = rng.choice(rows, size=min(args.queries, rows), replace=False)
    queries = np.ascontiguousarray(vectors[query_rows])
    exact_rows, exact_games = _ground_truth(vectors, game_ids, query_rows)
    exact_boards = [
        {bytes(packed[int(index)].as_py()) for index in indices}
        for indices in exact_rows
    ]
    exact_pairs = [
        set(zip(game_ids[indices].tolist(), plies[indices].tolist()))
        for indices in exact_rows
    ]
    del vectors, live
    log("ground truth ready")

    pools = [int(value) for value in args.pools.split(",")]
    nprobes_values = [int(value) for value in args.nprobes.split(",")]
    results = {"rows": rows, "pools": pools, "nprobes": nprobes_values, "metrics": {}}
    for nprobes in nprobes_values:
        for pool in pools:
            board_recall = []
            board_recall_pool = []
            position_recall = []
            game_recall = []
            latencies = []
            for index, query in enumerate(queries):
                started = time.perf_counter()
                hits = store.search(query, limit=pool, nprobes=nprobes, refine_factor=1)
                latencies.append((time.perf_counter() - started) * 1000.0)
                hit_boards = {hit.packed_position for hit in hits}
                board_recall_pool.append(
                    len(hit_boards & exact_boards[index])
                    / max(1, len(exact_boards[index]))
                )
                top_boards = {hit.packed_position for hit in hits[:10]}
                board_recall.append(
                    len(top_boards & exact_boards[index])
                    / max(1, len(exact_boards[index]))
                )
                position_recall.append(
                    len(
                        {(hit.game_id, hit.ply) for hit in hits[:10]}
                        & exact_pairs[index]
                    )
                    / max(1, len(exact_pairs[index]))
                )
                grouped = group_position_hits(hits, n_games=10)
                game_recall.append(
                    len(
                        {hit.game_id for hit in grouped}
                        & set(exact_games[index].tolist())
                    )
                    / max(1, len(exact_games[index]))
                )
            results["metrics"][f"{nprobes}:{pool}"] = {
                "nprobes": nprobes,
                "pool": pool,
                "board_recall_at_10": float(np.mean(board_recall)),
                "board_recall_in_pool": float(np.mean(board_recall_pool)),
                "position_recall_at_10": float(np.mean(position_recall)),
                "game_recall_at_10": float(np.mean(game_recall)),
                "latency_ms_median": float(np.median(latencies)),
            }
            log(f"{nprobes}:{pool} -> {results['metrics'][f'{nprobes}:{pool}']}")

    results["elapsed_seconds"] = time.time() - started_all
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(results, indent=2, sort_keys=True))
    log(f"wrote {args.out}")
    print(json.dumps(results, indent=2, sort_keys=True), flush=True)
    store.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
