# Candidate index comparison (2026-12-09)

- **Question:** LanceDB 0.41 cannot train IVF_FLAT/IVF_PQ/IVF_RQ cosine indexes
  on the 64-d `uint8` position codes. Which candidate index should feed the
  exact int8 rerank at 1 B positions?
- **Decision:** **64-bit binary signature + IVF_FLAT/Hamming, `nprobes=20`,
  M=4 000** (D20, plan §4.3/§6).
- **Status:** synthetic benchmark complete; the real-data recall gate is still
  open (phase 5).

## Method

- 1 M clustered 64-d embeddings: 256 cluster centres, σ=0.4, unit-normalised,
  affine int8 quantised (the plan's codec).
- LanceDB 0.41, `num_partitions=1000` (~√N), `nprobes=20`.
- Candidate search is timed end-to-end: index search + fetching the int8 codes
  for the M-row pool; rerank is exact cosine on the decoded codes.
- 1 B estimates decompose the measured 1 M latency into fixed (~5 ms) + scan
  (scales with `nprobes × rows/partition`) + fetch (scales with M); the fetch
  is **not** multiplied by the row factor.
- Hardware: local 16-CPU box, 30 GB RAM, ~770 MB/s direct disk read.

## Storage at 1 B (on-disk, compressed, including index; raw in parentheses)

| layout | B/row | 1 B total | 834 M post-cut |
|---|---:|---:|---:|
| **C 64-bit, M=4 000 (selected)** | **95 (147)** | **95 GB** | **79 GB** |
| C 128-bit, M=4 000 (fallback) | 111 (165) | 111 GB | 93 GB |
| C 256-bit, M=4 000 | 143 (197) | 143 GB | 119 GB |
| float16 + IVF_PQ 8 | 151 (204) | 151 GB | 126 GB |
| float16 + IVF_PQ 16 | 159 (212) | 159 GB | 133 GB |
| float16 + IVF_RQ 5 | ~203 (257) | ~203 GB | ~169 GB |
| float16 + IVF_FLAT | ~271 (324) | ~271 GB | ~226 GB |

The 64-bit Hamming index itself is **11.4 B/row** (8 B signature + IVF lists);
the 65 B row metadata and the 64 B int8 codes dominate the table.

## Recall and latency (1 M rows, `nprobes=20`)

| layout | M | 1 M search | rerank | recall@10 | 1 B estimate |
|---|---:|---:|---:|---:|---:|
| C 64-bit | 500 | 28–39 ms | 0.3 ms | 0.48–0.50 | ~0.2 s |
| C 64-bit | 2 000 | 52–56 ms | 0.9 ms | 0.91 | ~0.28 s |
| **C 64-bit** | **4 000** | **77–102 ms** | **1.7 ms** | **1.000** | **~0.42–0.52 s** |
| C 64-bit | 8 000 | 195–217 ms | 8–13 ms | 1.000 | ~0.6–0.7 s |
| C 128-bit | 2 000 | 71–143 ms | 0.9 ms | 0.95–0.96 | ~0.30–0.35 s |
| C 128-bit | 4 000 | 241–420 ms* | 1.7 ms | 1.000 | ~0.3–0.8 s |
| C 256-bit | 4 000 | 94–132 ms | 1.7 ms | 1.000 | ~0.50–0.55 s |
| float16 IVF_PQ 8 | 500 | 30–34 ms | — | 0.96 | ~0.35–0.45 s |
| float16 IVF_PQ 16 | 500 | 33–43 ms | — | 0.99 | ~0.35–0.45 s |
| float16 IVF_RQ 5 | 500 | 33–56 ms | — | 0.99 | ~0.7–1.2 s |
| float16 IVF_FLAT | 500 | 30–39 ms | — | 0.99 | ~0.7–1.2 s |

\*128-bit M=4 000 runs were noisy.

## Why C 64-bit + M=4 000

- Recall saturates at 1.000 on the synthetic set at M=4 000 for 64/128/256-bit;
  64-bit is the smallest and fastest variant.
- It is 56 GB smaller than float16 + IVF_PQ 8 and 64 GB smaller than IVF_PQ 16,
  and keeps the total database near the 128 GB RAM target.
- The 1 B query estimate (~0.42–0.52 s) is in the same range as the float16
  paths, and the int8 exact rerank still supplies the final ranking quality.
- M=8 000 does not improve synthetic recall and adds fetch cost.

## Caveats and gate

- Synthetic clustered data; real embeddings may need 128 bits or a larger M.
- Real-data gate: reranked recall@10 ≥ 0.975 at M=4 000. If it misses, switch to
  C 128-bit (111 GB) or float16 + IVF_PQ 16 (159 GB, 0.99 at M=500).
- The partition policy matters: a fixed ~1 M rows/partition instead of √N
  multiplies the scan cost. nprobes=20 and ~√N are the baseline.
- `table.search(...)` must pass `vector_column_name="vector_binary"` when the
  row also stores the int8 `vector` column.

## Scripts

- [`scripts/analysis/bench_binary_hamming.py`](../../scripts/analysis/bench_binary_hamming.py)
- [`scripts/analysis/bench_float16_ann.py`](../../scripts/analysis/bench_float16_ann.py)
- [`scripts/analysis/bench_exact_scan.py`](../../scripts/analysis/bench_exact_scan.py)
