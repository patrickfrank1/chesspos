# Real-data float16 + IVF_PQ benchmark (2026-12-10)

- **Goal:** build the 60k-game position database from scratch through the
  production ingest path and measure the float16 + IVF_PQ 16 fallback —
  quality, latency, throughput and storage.
- **Data:** the same corpus as
  [`real_60k_benchmark_2026-12-10.md`](real_60k_benchmark_2026-12-10.md):
  20,000 non-empty games from each of `LumbrasGigabase_OTB_Complete.pgn`,
  `LumbrasGigabase_Online_Complete.pgn` and `chessmont.pgn`.
- **Checkpoint:** `foundation_64d_allmotifs/best_step16000.pt` (step 16,000).
- **Box:** vast.ai RTX 3060 12 GB, 192 vCPU, 3 TB RAM, 60 GB container disk,
  $0.168/h.
- **Software:** Python 3.11.18, torch 2.2.1+cu121, flash-attn 2.6.3,
  lancedb 0.41.0, pyarrow 16.1.0, numpy 1.26.4.
- **Scripts:** `scripts/analysis/bench_real_60k_f16.py` (build + index +
  retrieval), `scripts/analysis/eval_f16_positions.py` (board-level recall),
  `scripts/analysis/run_f16_full.sh` (launcher).

## Production path exercised

The build uses the same code paths as the production CLI, not a decode of the
old int8 artifact:

1. `scan_pgn` + `plan_dedup` (pass 1).
2. Spawn tokenizer workers calling `record_segments`.
3. `CheckpointEmbedder.embed` with flash-attn (batch 4,096).
4. `encode_positions_batch` for the 34-byte board packing.
5. `PositionRow` validation + `LancePositionStore.add` → `rows_to_table`.
6. `LancePositionStore.create_index` (`ivf_pq`, 2,282 partitions, 16
   sub-vectors) and `create_scalar_indexes`.
7. `LancePositionStore.search(..., refine_factor=1)` for the exact float16
   rerank, and `group_position_hits` for the U1 game metric.

The batched row builder is checked against the production `_position_rows`
function on the first 687 positions: **zero mismatches** in vector, packed
board, hash, ply and all metadata columns.

The subsets were rebuilt from the raw PGNs keeping 20,000 **non-empty** games
per source. The resulting corpus matches the C 64-bit run exactly:

| metric | value |
|---|---:|
| games seen / accepted | 60,000 / 59,999 |
| positions | **5,209,642** |
| duplicates exact / near / ambiguous | 0 / 1 / 0 |
| measurement window | 12:20–12:43 UTC |

(The first attempt used the first 20,000 `[Event` headers in `chessmont.pgn`;
that source contains 5,346 header-only games, which reduced the corpus to
54,657 games. The corrected subset skips empty games.)

## Build throughput

| stage | seconds | notes |
|---|---:|---|
| embedding (GPU only) | 783.6 | 6,648 positions/s |
| packing (`encode_positions_batch`) | 14.6 | |
| `PositionRow` construction | 66.4 | |
| `LancePositionStore.add` | 32.1 | 50k-row chunks |
| tokenizer worker wait | 3.7 | 16 workers, 192 vCPU |
| **embed + write wall clock** | **913.6** | **5,702 positions/s** |
| total run (build, index, eval, cleanup) | 1,398.2 | 23.3 min |

### Peak throughput (sliding window)

| window | embedding-only | end-to-end pipeline |
|---|---:|---:|
| 5 s | **6,732** positions/s | **6,289** positions/s |
| 10 s | 6,730 | 6,242 |
| 30 s | 6,723 | 6,101 |
| overall | 6,648 | 5,747 |

The GPU is the steady-state bottleneck: the 5-second pipeline peak is within
7% of the embedding-only peak. The 192-core box keeps the tokenizer and writer
ahead of the GPU; worker wait is only 3.7 s across the whole build. The
913.6 s / 5,702 positions/s figure is the full embed-stage wall clock (worker
startup, first-batch warmup and final flush included); the 5,747 overall and
6,289 peak pipeline figures are the steady-state windows.

At the measured 5.7k positions/s the full 1B build takes about **49 hours** of
ingest (plus index training); the 834M post-opening-cut target is about
**41 hours**.

## Storage

| component | bytes/row | 5.21M total |
|---|---:|---:|
| live table | **201.0** | 1,047.1 MB |
| IVF_PQ 16 index | **21.0** | 109.3 MB |
| scalar indexes + manifests | ~38.5 | ~201 MB |
| **on-disk after cleanup** | **260.5** | **1,357.3 MB** |

The 201 B/row live layout still includes the 8-byte `vector_binary` column
(zeros for the float16 path). Dropping it for float16 gives **193 B/row**,
matching the plan's projection and saving 8 GB at 1B.

Extrapolated at the measured on-disk rate:

| rows | live | on-disk incl. indexes | 382 GB disk |
|---:|---:|---:|---|
| 834M | 168 GB | **217 GB** | fits |
| 1B | 201 GB | **261 GB** | fits with ~100 GB headroom (total DB ~280 GB) |

The measurement includes the 8-byte zero `vector_binary` column that the
benchmark schema still created. The production schema now omits it: budget
**193 B/row live** and **~252.5 B/row on disk** (**~211 GB at 834M, ~253 GB at
1B**). The uploaded artifact retains the 201/260.5 B/row layout for
reproducibility.

It does **not** fit the 128 GB RAM node; the 128 GB target is abandoned.

## Index build

| metric | value |
|---|---:|
| index type | IVF_PQ, cosine, 16 sub-vectors |
| partitions | 2,282 (√rows) |
| build time | **124.8 s** |
| build throughput | **41,754 rows/s** |
| index size | 109.3 MB (**21.0 B/row**) |

At 1B rows the same rows/s would imply ~6.6 h of index training (a lower bound;
the coarse k-means has 31,623 partitions at 1B).

## Retrieval quality

50 random database positions as queries. Strict position recall counts exact
`(game_id, ply)` identities; **board recall** counts distinct 34-byte packed
positions (a position occurring at several plies/games is one board); game
recall is the U1 grouping metric. Rerank pool = `limit` rows fetched by the
ANN search and reranked exactly by float16 cosine (`refine_factor=1`).

### Board-level and game recall (post-cleanup database)

| nprobes | pool | board recall@10 | strict position recall@10 | game recall@10 | latency |
|---:|---:|---:|---:|---:|---:|
| 10 | 500 | 0.966 | 0.888 | 0.718 | 73 ms |
| 20 | 500 | **0.980** | 0.902 | 0.796 | 74 ms |
| 40 | 500 | **0.994** | 0.916 | 0.848 | 80 ms |
| 80 | 500 | **0.996** | 0.918 | 0.872 | 89 ms |

Pool size (500 / 2,000 / 4,000) does **not** change recall at a fixed
`nprobes`; the exact top-10 is already inside the probed partitions. Only
`nprobes` controls recall. The 4,000-row pool used by the C 64-bit design is
unnecessary and only adds ~120 ms of fetch/Python overhead.

### Candidate recall (all pool identities)

From the main build run (same corpus, pre-cleanup row order). The post-cleanup
eval uses a fresh seed-11 sample, so its strict/game numbers differ from this
table by ~1–3 points; the board metric in the table above is the authoritative
post-cleanup result.

| nprobes | pool | candidate recall@10 | strict position@10 | game@10 | latency |
|---:|---:|---:|---:|---:|---:|
| 10 | 500 | 0.962 | 0.886 | 0.764 | 106 ms |
| 20 | 500 | 0.984 | 0.908 | 0.830 | 105 ms |
| 40 | 500 | 0.988 | 0.912 | 0.872 | 114 ms |
| 80 | 500 | **1.000** | 0.922 | 0.902 | 122 ms |

Latency here includes constructing `pool` `PositionHit` objects in Python; the
post-cleanup eval on the idle box measured 73–89 ms for the same 500-row pool,
so the 74–80 ms figures in the board table are the representative steady-state
numbers. Candidate recall at `nprobes=80` is **1.000**: every exact top-10 position is
in the probed candidate set. The strict reranked position recall stops at
0.922 because the exact top-10 contains the same board at different
plies/games; the reranker returns an equally-scored different identity. The
board-level metric removes that artifact.

### Query concurrency (nprobes=20, pool=2,000)

| concurrent clients | queries/s |
|---:|---:|
| 1 | 5.3 |
| 4 | 10.4 |
| 16 | 13.3 |

A single query already parallelizes inside LanceDB; beyond ~8–16 clients the
Rust scan saturates the box.

## Comparison with the rejected C 64-bit path

| metric | C 64-bit (nprobes=20, M=4000) | float16 + PQ16 (nprobes=20, M=500) | float16 + PQ16 (nprobes=40, M=500) |
|---|---:|---:|---:|
| candidate recall@10 | 0.772 | 0.984 | 0.988 |
| strict position recall@10 | 0.708 | 0.902 | 0.916 |
| board recall@10 | not measured | **0.980** | **0.994** |
| game recall@10 | 0.584 | 0.796 | 0.848 |
| latency | 355 ms | **74 ms** | **80 ms** |
| on-disk | 172 B/row | 260.5 B/row | 260.5 B/row |

The fallback is a clear quality and latency win. It is ~88 B/row larger on
disk (+51% vs the C64 172 B/row, or 34% of the new 260.5 B/row), which is
within the 382 GB budget at 1B rows.

## Conclusion

- **Gate: PASSED at the board level.** 0.980 board recall@10 at
  `nprobes=20`/M=500 and 0.994 at `nprobes=40`/M=500, against a 0.975 gate.
  The strict `(game_id, ply)` metric tops out at 0.918 because of duplicate
  positions and should not be the shipping gate.
- **Use M=500, not M=4,000.** Pool size does not affect recall; `nprobes`
  does. This cuts query latency to ~74–80 ms at 5.21M rows.
- **Throughput:** 5,702 positions/s end-to-end, 6,289 positions/s peak
  (5 s window), 6,648 positions/s embedding-only on one RTX 3060.
- **Storage:** 260.5 B/row on disk → 217 GB at 834M and 261 GB at 1B; it
  fits the 382 GB disk but not a 128 GB RAM node.
- **Follow-ups:** ~~drop `vector_binary` in the float16 schema~~ (done: the
  production schema is 193 B/row live); decide whether game recall 0.85–0.87
  is sufficient for U1 or needs a game-diverse candidate pass; benchmark the
  1B index-training time and query latency before committing.

## Artifacts

- **Database:** `hf://buckets/patrickfrank1/chesspos-checkpoints/position-db-60k-float16/positions/`
- **Metrics:** `.../results_float16.json`
- **Board-level eval:** `.../eval_float16_boards.json`
- **Logs:** `.../run_float16.log`, `.../eval_boards.log`
- Upload verified: **33 files, ~1.36 GB**.
- The database was rebuilt from the same 60k-game corpus as the C 64-bit
  benchmark, so positions, metadata and queries are directly comparable.
