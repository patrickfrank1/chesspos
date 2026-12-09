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

## Retrieval results

<!-- filled from /workspace/bench60k/results.json -->

## Conclusions

- Flash-attn is the dominant optimisation (**4.3×**); dual streams and larger
  batches do not improve on this small model.
- Bulk writes and vectorized packing remove the CPU-side stalls, leaving the
  GPU as the steady-state bottleneck.
- The final database and metrics are uploaded under
  `hf://buckets/patrickfrank1/chesspos-checkpoints/position-db-60k/`.
