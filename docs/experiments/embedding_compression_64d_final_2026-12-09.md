# Final 64-d bottleneck: retrieval and compression

- **Date:** 2026-12-09
- **Checkpoint:** `foundation_64d_allmotifs`, step 63 603
  (`best_step63603.pt`)
- **Database decision:** this final checkpoint is **not** selected for the
  position-search database; the 16k checkpoint with **affine int8** and a
  decoded rerank is used instead because it retrieves better. See
  [`../plan_position_search_database.md`](../plan_position_search_database.md).
- **Companion:** [`embedding_compression_2026-12-08.md`](embedding_compression_2026-12-08.md)
  (the 16k-step 64-d snapshot and the 128-d model)
- **Artifacts:** `scripts/analysis/embedding_compression.py`,
  `compression_64d_final.json`

## TL;DR

- **The compression trade-offs are unchanged.** int8 at 64 B/vector is still
  effectively lossless (MAP 0.1753 vs 0.1751 float32, top-10 Jaccard 0.976,
  exact top-10 0.868). int4 halves storage but drops top-10 Jaccard to 0.690;
  PQ32 is the best 32 B option (Jaccard 0.770).
- **But the final checkpoint retrieves worse than the 16k snapshot.** Full
  float32 MAP is **0.1751** at step 63 603 vs **0.1885** at step 16 000, even
  though validation loss, motif AUC, and material R² all improved. The 128-d
  model at step 30 000 is still the strongest (MAP 0.1914).
- **The representation became more clustered.** Mean top-10 cosine rose from
  0.552 (16k) to 0.570 (63.6k), mean random-pair cosine from 0.133 to 0.157,
  and effective rank fell from 42.9 to 41.5. The wider 128-d bottleneck keeps
  rank 61.4 and is less collapsed.
- **Checkpoint selection, not quantisation, is now the binding issue.** Pick
  the 64-d checkpoint by retrieval, not by validation loss, and consider
  adding the retrieval benchmark to the training eval.

## Final checkpoint metrics

| metric | 16k | final 63.6k |
|---|---:|---:|
| val loss | 0.2786 | 0.2160 |
| motif probe macro AUC | 0.9164 | 0.9283 |
| material R² | 0.5524 | 0.5817 |
| mean top-10 cosine | 0.5524 | 0.5700 |
| mean random-pair cosine | 0.1327 | 0.1571 |
| effective rank (6 022 positions) | 42.9 | 41.5 |

## Compression results (final 64-d)

| codec | B/vec | self-R@10 | top-10 exact | top-10 Jaccard | MAP | ΔMAP |
|---|---:|---:|---:|---:|---:|---:|
| `fp32` | 256 | 1.000 | 1.000 | 1.000 | 0.1751 | — |
| `fp16` | 128 | 0.999 | 0.993 | 0.999 | 0.1751 | +0.0000 |
| `int8-affine` | 64 | 0.987 | 0.868 | 0.976 | 0.1753 | +0.0002 |
| `int8-global` | 64 | 0.982 | 0.817 | 0.966 | 0.1751 | +0.0000 |
| `int8-absmax` | 66 | 0.987 | 0.873 | 0.977 | 0.1753 | +0.0002 |
| `int4-affine` | 32 | 0.808 | 0.057 | 0.690 | 0.1724 | -0.0027 |
| `int4-global` | 32 | 0.728 | 0.011 | 0.585 | 0.1703 | -0.0048 |
| `pq32` | 32 | 0.863 | 0.140 | 0.770 | 0.1745 | -0.0006 |
| `pca32-int8` | 32 | 0.522 | 0.000 | 0.370 | 0.1732 | -0.0019 |
| `pq16` | 16 | 0.609 | 0.001 | 0.452 | 0.1713 | -0.0038 |
| `binary-itq` | 8 | 0.260 | 0.000 | 0.159 | 0.1292 | -0.0459 |
| `pq8` | 8 | 0.325 | 0.000 | 0.206 | 0.1555 | -0.0196 |

Pareto by top-10 Jaccard:

| budget | codec | Jaccard | MAP |
|---:|---|---:|---:|
| 8 B | `pq8` | 0.206 | 0.1555 |
| 16 B | `pq16` | 0.452 | 0.1713 |
| 32 B | `pq32` | 0.770 | 0.1745 |
| 64 B | `int8-affine` | 0.976 | 0.1753 |
| 128 B | `fp16-centered` | 0.999 | 0.1751 |
| 256 B | `fp32` | 1.000 | 0.1751 |

At 32 B, **PQ32 is now better than int4-affine** on both MAP (0.1745 vs
0.1724) and top-10 Jaccard (0.770 vs 0.690). The int8 knee at 64 B is unchanged.

## Checkpoint comparison

| codec | 16k MAP | final MAP | 128-d MAP | 16k Jaccard | final Jaccard | 128-d Jaccard |
|---|---:|---:|---:|---:|---:|---:|
| `fp32` | 0.1885 | 0.1751 | 0.1914 | 1.000 | 1.000 | 1.000 |
| `int8-affine` | 0.1884 | 0.1753 | 0.1914 | 0.975 | 0.976 | 0.979 |
| `int4-affine` | 0.1855 | 0.1724 | 0.1906 | 0.700 | 0.690 | 0.751 |
| `pq32` | 0.1872 | 0.1745 | 0.1864 | 0.774 | 0.770 | 0.519 |
| `binary-itq` | 0.1399 | 0.1292 | 0.1629 | 0.159 | 0.159 | 0.219 |

The **compression deltas are stable** across checkpoints: int8 loses almost
nothing, int4 loses ~0.003 MAP and ~25–30 points of top-10 Jaccard, binary
loses ~0.05 MAP. Only the absolute full-precision quality moved.

## Retrieval vs training step

<!-- fill from the checkpoint sweep -->

## Interpretation

- The final 64-d model is better at reconstruction/material/motif probes but
  worse at position retrieval. The embedding space is more clustered: random
  pairs have a higher cosine and the effective rank is lower. This is a mild
  representational collapse, not a quantisation problem.
- The 128-d bottleneck retains more effective dimensions (rank 61.4 vs 41.5)
  and remains the best retrieval model.
- The compression experiment is therefore robust: **int8 at 1 B/dim is the
  right storage choice**; the remaining question is which checkpoint to embed.

## Recommendation

1. **Select the 64-d checkpoint by retrieval**, not by validation loss. Use
   the best step from the sweep (or the 16k snapshot if the sweep confirms it).
2. **Add the retrieval benchmark to the 64-d training/eval** so future runs
   can early-stop/select on retrieval MAP.
3. **Keep int8 at 64 B/vector** for the 64-d model; it is lossless within the
   benchmark noise. If 32 B is required, use PQ32 (Jaccard 0.770) rather than
   int4 (0.690).
4. If the best 64-d checkpoint still trails the 128-d model, use **128-d int8
   at 128 B**; the storage difference is 64 GB/1B.
