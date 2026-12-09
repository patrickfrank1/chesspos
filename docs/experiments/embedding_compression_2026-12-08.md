# Compressing the position embedding: 128-d vs 64-d bottleneck

- **Date:** 2026-12-08
- **Status:** complete for the 16k-step 64-d snapshot and the 128-d model. The
  final 64-d checkpoint (step 63 603) is evaluated separately in
  [`embedding_compression_64d_final_2026-12-09.md`](embedding_compression_64d_final_2026-12-09.md);
  it improves training metrics but **regresses on retrieval**.
- **Question:** can the 128-d / 64-d bottleneck vector used as the position
  embedding be compressed or quantised without losing retrieval quality?
- **Artifacts:** `scripts/analysis/embedding_compression.py`,
  `docs/experiments/figures/embedding_compression_2026-12-08.png`

## TL;DR

- **int8 is effectively free.** At 1 byte/dimension (128 B/vector for 128-d,
  64 B/vector for 64-d) the strategic MAP is unchanged (±0.0002), the top-10
  set overlap (Jaccard) is 0.96–0.98, and 82–88 % of queries keep an
  identical top-10. That is a 2× storage cut versus fp16.
- **int4 halves that again, but changes the neighbourhood.** At 0.5 B/dim
  (64 B for 128-d, 32 B for 64-d) MAP stays within noise, but only 6–12 % of
  queries keep an identical top-10 and Jaccard drops to 0.70–0.75. Use it only
  if coarse semantic similarity is enough.
- **Binary and PQ are not competitive at 64–128 dimensions.** Binary (8–16 B)
  loses 0.03–0.06 MAP and most of the top-10. PQ32 (32 B) is the best
  sub-int8 option, but it is still 0.52–0.77 Jaccard.
- **At equal storage, 64-d int8 (64 B) beats 128-d int4 (64 B) on top-10
  agreement** (0.975 vs 0.751), although 128-d int4 is slightly better on MAP
  (0.1906 vs 0.1884).
- **Encoder speed is unchanged.** The 512-wide trunk dominates; 128-d and
  64-d embed at the same rate (8.7 vs 8.9 positions/s on 4 CPU threads).
  Quantisation is a post-hoc storage/search win, not an encoding win.

## Checkpoints

| run | latent | step | params | val loss | motif probe AUC | material R² |
|---|---:|---:|---:|---:|---:|---:|
| `foundation_128d_allmotifs` | 128 | 30 000 | 22.52 M | 0.1782 | 0.9409 | 0.6656 |
| `foundation_64d_allmotifs` | 64 | 16 000 | 22.43 M | 0.2786 | 0.9164 | 0.5524 |

Both are 512-wide, 6-layer attention autoencoders. The latent width is the only
architectural difference (the 512→latent projection is <0.5 % of the
parameters), so encoder throughput is identical.

## Benchmark and protocol

- `patrickfrank1/chess-positions` retrieval benchmark: 25 000 validation
  puzzle positions, 7 strategic themes, 14 cross-puzzle near-duplicate
  queries. The 64-d run is trained on the game corpus, not on these puzzles.
- 6 022-position subset (all near-duplicate positions forced in), 50 %
  calibration split, 1 000 self-query positions, 1 169 strategic queries.
- Metrics:
  - **self-recall@10** — mean fraction of the float32 top-10 recovered.
  - **top-10 exact** — fraction of queries with an identical top-10 set.
  - **top-10 Jaccard** — mean intersection-over-union of the top-10 sets.
  - **top-1** — nearest-neighbour agreement.
  - **strategic MAP** — mean average precision over balanced 10-positive /
    490-negative same-theme pools, with a 1 000-sample bootstrap CI.

## Key results

### 128-d bottleneck (step 30 000)

| codec | B/vec | self-R@10 | top-10 exact | top-10 Jaccard | MAP | ΔMAP |
|---|---:|---:|---:|---:|---:|---:|
| `fp32` | 512 | 1.000 | 1.000 | 1.000 | 0.1914 | — |
| `fp16` | 256 | 1.000 | 0.996 | 0.999 | 0.1914 | +0.0000 |
| `int8-affine` | 128 | 0.988 | 0.883 | 0.979 | 0.1914 | -0.0001 |
| `int8-global` | 128 | 0.982 | 0.823 | 0.968 | 0.1914 | -0.0001 |
| `int8-absmax` | 130 | 0.991 | 0.907 | 0.983 | 0.1914 | -0.0001 |
| `int4-affine` | 64 | 0.851 | 0.115 | 0.751 | 0.1906 | -0.0008 |
| `int4-global` | 64 | 0.753 | 0.025 | 0.619 | 0.1864 | -0.0050 |
| `pca64-int8` | 64 | 0.693 | 0.014 | 0.546 | 0.1916 | +0.0002 |
| `pq32` | 32 | 0.671 | 0.008 | 0.519 | 0.1864 | -0.0051 |
| `pca32-int8` | 32 | 0.435 | 0.000 | 0.291 | 0.1903 | -0.0012 |
| `pq16` | 16 | 0.405 | 0.000 | 0.268 | 0.1816 | -0.0099 |
| `binary-itq` | 16 | 0.345 | 0.001 | 0.219 | 0.1629 | -0.0285 |
| `pq8` | 8 | 0.241 | 0.000 | 0.145 | 0.1796 | -0.0119 |

### 64-d bottleneck (step 16 000)

| codec | B/vec | self-R@10 | top-10 exact | top-10 Jaccard | MAP | ΔMAP |
|---|---:|---:|---:|---:|---:|---:|
| `fp32` | 256 | 1.000 | 1.000 | 1.000 | 0.1885 | — |
| `fp16` | 128 | 1.000 | 0.999 | 1.000 | 0.1885 | +0.0000 |
| `int8-affine` | 64 | 0.986 | 0.861 | 0.975 | 0.1884 | -0.0001 |
| `int8-global` | 64 | 0.980 | 0.800 | 0.963 | 0.1885 | -0.0001 |
| `int8-absmax` | 66 | 0.988 | 0.878 | 0.978 | 0.1885 | +0.0000 |
| `int4-affine` | 32 | 0.816 | 0.063 | 0.700 | 0.1855 | -0.0030 |
| `int4-global` | 32 | 0.717 | 0.013 | 0.573 | 0.1853 | -0.0032 |
| `pq32` | 32 | 0.866 | 0.147 | 0.774 | 0.1872 | -0.0013 |
| `pca32-int8` | 32 | 0.531 | 0.000 | 0.377 | 0.1919 | +0.0033 |
| `pq16` | 16 | 0.607 | 0.004 | 0.451 | 0.1793 | -0.0093 |
| `pq8` | 8 | 0.333 | 0.001 | 0.211 | 0.1743 | -0.0143 |
| `binary-itq` | 8 | 0.263 | 0.000 | 0.159 | 0.1399 | -0.0487 |

![Compression trade-off](figures/embedding_compression_2026-12-08.png)

## The top-10 agreement is the deciding metric

Coarse theme retrieval and exact neighbour agreement diverge sharply:

- **int8** loses almost nothing: self-recall 0.98–0.99, Jaccard 0.96–0.98,
  exact top-10 0.80–0.91.
- **int4** keeps the MAP but not the neighbourhood: self-recall 0.82–0.85,
  Jaccard 0.70–0.75, exact top-10 only 0.06–0.12.
- **binary** is far off: self-recall 0.26–0.35, Jaccard 0.16–0.22.
- **PCA to 32 dims** can even improve MAP (64-d: +0.0033) while destroying
  top-10 agreement (Jaccard 0.38). MAP alone would select it; top-10 agreement
  rejects it.

Pareto frontier by **top-10 Jaccard**:

| budget | 128-d best | Jaccard | 64-d best | Jaccard |
|---:|---|---:|---|---:|
| 8 B | `pq8` | 0.145 | `pq8` | 0.211 |
| 16 B | `pq16-random` | 0.271 | `pq16` | 0.451 |
| 32 B | `pq32` | 0.519 | `pq32` | 0.774 |
| 64 B | `int4-affine` | 0.751 | `int8-affine` | 0.975 |
| 128 B | `int8-affine` | 0.979 | `fp16` | 1.000 |
| 256 B | `fp16` | 0.999 | `fp32` | 1.000 |

The knee is at **64 B/vector**: 64-d int8 keeps 97.5 % of the top-10 set,
while dropping to 32 B (64-d PQ32) costs ~20 points of Jaccard. Below 32 B the
top-10 is no longer reliable.

## Storage at 1 B positions

| encoding | bytes/vector | vectors | + ~60 GB metadata |
|---|---:|---:|---:|
| 512-d fp16 (current) | 1024 | 1024 GB | 1084 GB |
| 128-d fp16 | 256 | 256 GB | 316 GB |
| 128-d int8 | 128 | 128 GB | 188 GB |
| 64-d fp16 | 128 | 128 GB | 188 GB |
| 128-d int4 | 64 | 64 GB | 124 GB |
| 64-d int8 | 64 | 64 GB | 124 GB |
| 64-d int4 | 32 | 32 GB | 92 GB |
| 64-d PQ32 | 32 | 32 GB | 92 GB |
| 64-d PQ16 | 16 | 16 GB | 76 GB |
| 64-d binary | 8 | 8 GB | 68 GB |

The current 512-d fp16 index does not fit the 382 GB local disk. 64-d int8
(124 GB total) and 128-d int8 (188 GB total) both do. At 64 GB of vectors,
64-d int8 also fits in RAM on a 128 GB node, which matters for exact/IVF-FLAT
search at 1 B.

## Recommendation

1. **Default to int8 at 1 B/dim.** It is the only option that preserves both
   theme MAP and top-10 agreement. For the 128-d model that is 128 B/vector;
   for 64-d it is 64 B/vector.
2. **Prefer 64-d int8 over 128-d int4 at 64 B.** The 64-d int8 model has
   slightly lower MAP (0.1884 vs 0.1906) but far better top-10 agreement
   (Jaccard 0.975 vs 0.751, exact 0.861 vs 0.115).
3. **Use int4 only for coarse semantic retrieval.** It is a legitimate 2×
   further cut if "similar position" means same theme/phase rather than the
   same exact neighbours.
4. **Do not use binary for the final ranking.** PQ32 is the best 32 B option;
   binary is a candidate-stage tool at best.
5. **Do not expect a speed-up in encoding.** int8/int4 are storage/search
   optimisations. The encoder is trunk-bound; use the GPU and cross-game
   batching for the ETL.

### Deployment notes

- LanceDB recognises `fixed_size_list<uint8>` as a vector column. The
  **global-scale symmetric** int8 variant is the one that works with native
  cosine on the raw codes. `int8-affine`/`perdim` buy 4–6 points of exact
  top-10 agreement but need a per-dimension query transform.
- Binary vectors are native (`packed uint8` + Hamming), but the quality is not
  there at 64–128 dimensions.
- `IVF_PQ`/`IVF_RQ` compress the **index**, not the table's vector column.
  For disk storage, the column dtype (uint8 or packed bits) is the lever. For
  search memory/latency on an fp16 column, PQ is still useful.

## Caveats

- 6 022-position subset; the bootstrap CIs quantify query noise, not corpus
  shift. The 64-d model is at 16 000 steps and still training, while the 128-d
  model is at 30 000, so the cross-model absolute numbers are a snapshot, not a
  controlled dimension ablation.
- The benchmark is puzzle positions; production is game positions. Compression
  deltas should transfer; absolute MAP may not.
- PQ and per-dim/affine scalar codecs are evaluated with correct
  dequantisation. LanceDB's native cosine on a raw `uint8` column only matches
  the global-scale symmetric variant.
- The near-duplicate recall metric has only 14 queries and is saturated; it is
  not used for the conclusions.

## Reproduce

```bash
# Embed the 6k benchmark subset (CPU shown; add --device cuda for the GPU)
PYTHONPATH=. uv run python scripts/analysis/embedding_compression.py embed \
  --checkpoint data/models/foundation_128d_allmotifs/best.pt \
  --out /tmp/embq/emb_128d.npz --limit 6000 --threads 4

# Evaluate every codec
PYTHONPATH=. uv run python scripts/analysis/embedding_compression.py evaluate \
  --embeddings /tmp/embq/emb_128d.npz \
  --out /tmp/embq/compression_128d.json
```

The raw per-codec metrics are in `compression_128d.json` and
`compression_64d.json` (per-theme MAP included).
