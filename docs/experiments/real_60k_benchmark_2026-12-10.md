# Real-data 60k-game benchmark (2026-12-10)

- **Goal:** validate the C 64-bit/M=4000 candidate index on real games and
  profile the ingest/embedding path.
- **Data:** 20,000 games from each of `LumbrasGigabase_OTB_Complete.pgn`,
  `LumbrasGigabase_Online_Complete.pgn`, and `chessmont.pgn` (60,000 total;
  59,999 accepted after content dedup).
- **Checkpoint:** `foundation_64d_allmotifs/best_step16000.pt` (step 16,000).
- **Box:** vast.ai RTX 3060 12 GB, 72 vCPU, 755 GB RAM, 40 GB container disk.
- **Software:** torch 2.2.1+cu121, flash-attn 2.6.3, lancedb 0.41.0,
  pyarrow, Python 3.10.
- **Script:** [`scripts/analysis/bench_real_60k.py`](../../scripts/analysis/bench_real_60k.py).

## Pipeline

1. Scan the PGNs with three spawn processes.
2. Dedup within the batch by content hash (`plan_dedup`).
3. Tokenize games with an 8-process spawn pool.
4. Embed positions in batches; fit a 64-d affine int8 codec on a sample.
5. Vectorized 34-byte board packing + fixed-size-list/binary Arrow construction.
6. Append 50k-row chunks to LanceDB.
7. Build the IVF_FLAT/Hamming signature index and scalar indexes.
8. Measure exact vs candidate top-10 and latency for M=500/2000/4000.

## Throughput findings

| stage / variant | result |
|---|---:|
| CPU model (no GPU), 64-d | ~82 positions/s |
| GPU, no flash-attn | ~1,360 positions/s |
| GPU, flash-attn 2.6.3 | **~5,850 positions/s** |
| Two model replicas, two CUDA streams | ~4,550 positions/s (worse) |
| 8192-position batch | CUDA OOM on 12 GB |
| 4096-position batch | best safe batch (~6.3 GB VRAM) |
| 2048-position batch | same throughput as 4096 in the microbenchmark |
| old per-row board packing, 50k | 2.815 s |
| vectorized board packing, 50k | **0.131 s (21.5×)** |
| LanceDB add, 50k rows | ~0.06 s |
| tokenizer worker wait (8 workers) | ~6 s per ~54k positions |

**Optimal parameters on this box**

- GPU: RTX 3060 12 GB; **flash-attn enabled**; **batch 4096**; single stream.
- CPU: **8 tokenizer workers**; the main writer is single-process and more
  workers do not help once the pool is faster than embedding.
- RAM: not limiting (workload well below 16 GB; host had 755 GB).
- VRAM: 4096 batch uses ~6.3 GB; 8192 exceeds 11.6 GB.
- Writes: **50k-row chunks**; adding every 2k rows created thousands of
  fragments and starved the GPU.
- Codec: fit on ~50k stratified-by-game positions; frozen thereafter.

## Correctness

- `encode_positions_batch` is covered by
  [`test/unit/test_position_codec_batch.py`](../../test/unit/test_position_codec_batch.py)
  against `encode_position`/`piece_count` for normal play, castling,
  en passant, promotion and 200 random legal positions.
- The real 60k table was checked with
  [`scripts/analysis/verify_bulk_writes.py`](../../scripts/analysis/verify_bulk_writes.py):
  the first 5,000 written rows match `rows_to_table` on all 13 columns with
  zero mismatches.

## Build result

| metric | value |
|---|---:|
| games seen / accepted | 60,000 / 59,999 |
| positions | **5,209,642** |
| end-to-end wall clock | 1,371.8 s (22.9 min) |
| positions/s (pipeline) | **4,793** |
| embedding seconds | 1,086.8 s |
| table build | 66.0 s |
| LanceDB add | 2.88 s |
| tokenizer worker wait | 4.82 s |
| index build | 53.6 s |
| live table size | 713.7 MB (**137 B/row**) |
| on-disk after version cleanup | **896 MB** (~172 B/row incl. indexes) |
| pre-cleanup disk usage | 1.81 GB (LanceDB retained old versions) |
| calibration tokenize / embed | 9.3 s / 8.8 s |

The **live** table is exactly the planned 137 B/row (713.7 MB). The earlier
1.81 GB figure included retained historical versions; after
`optimize(cleanup_older_than=0)` the directory is **896 MB**, i.e. ~172 B/row
including the Hamming and scalar indexes. Report the post-cleanup number for
capacity planning.

## Retrieval results (nprobes = 20, 50 queries)

| M | candidate recall@10 | reranked position recall@10 | latency |
|---:|---:|---:|---:|
| 500 | 0.744 | 0.682 | 70.0 ms |
| 2,000 | 0.764 | 0.698 | 201.5 ms |
| 4,000 | 0.772 | 0.708 | 355.5 ms |

Game-level recall (U1 metric) at M=4,000:

| nprobes | game recall@10 | position recall@10 | latency |
|---:|---:|---:|---:|
| 20 | 0.584 | 0.708 | 368.5 ms |
| 100 | 0.730 | 0.852 | 379.3 ms |
| 400 | 0.752 | 0.908 | 381.8 ms |

A direct exact-Hamming test on the existing codes gave candidate recall@10 of
**0.915 for 128-bit** and **0.880 for 256-bit** signatures (top-4,000,
20 queries), so a wider signature alone does not reach the 0.975 gate.

**Gate: FAILED.** C 64-bit is not shippable on real data. The 0.975 gate was
measured on synthetic clustered data; real chess positions are much harder.
The plan's fallback applies: float16 primary + IVF_PQ, or a redesigned
game-diverse candidate path. The 64-bit benchmark database is kept only for
reproducibility.

## Conclusions

- Flash-attn is the dominant optimisation (**4.3×**); dual streams and larger
  batches do not improve on this small model.
- Bulk writes and vectorized packing remove the CPU-side stalls, leaving the
  GPU as the steady-state bottleneck.
- Throughput is good (~4.8k positions/s), but retrieval quality is the
  blocker: position recall 0.71 and game recall 0.58 at the default
  nprobes/M. Raising nprobes to 400 only reaches 0.91 position / 0.75 game.
- The measured 64-bit candidate index **fails the real-data 0.975 gate**.
  Switch the plan to the float16 + IVF_PQ fallback before the full build.
## Artifacts

- **Database:** `hf://buckets/patrickfrank1/chesspos-checkpoints/position-db-60k/positions/`
- **Metrics:** `.../results.json`
- **Frozen codec:** `.../results.codec.json`
- **Run log / profiles:** `.../run.log`, `.../profile.json`,
  `.../profile4096.json`
- Upload verified: 32 files, ~939 MB total (843 MB table sync).
- The first 5,000 written rows were re-run through the standard
  `rows_to_table` path: 13 columns, zero mismatches.
