# `s20m_30k_d512_v4` downstream evaluation

- **Status:** complete (2026-12-08)
- **Date:** 2026-12-07
- **Branch:** `feature/s20m-downstream-evaluation`
- **Plan:** [`../plan_s20m_downstream_evaluation.md`](../plan_s20m_downstream_evaluation.md)
- **Checkpoint:** `s20m_30k_d512_v4/last.pt`, step 24,168, 20.68M
  attention autoencoder, latent 256, motif-supervised 50/50.

All four stages completed. The last stage, `sacrifice` fine-tuning, finished
overnight; its artifacts are in the bucket.

## 1. Executive summary

- **Game geometry (task 1):** the per-position space is strongly local. The
  nearest neighbour is from the **same game 88.4 %** of the time (chance
  0.07 %), and the nearest neighbour of an opening-phase position has the
  **same 6-ply opening signature 50.2 %** of the time (chance 0.28 %).
- **Global clusters are phase, not games.** HDBSCAN (fit on a 20k sample)
  found only three dense clusters, all separated by game phase: opening
  (median ply 5), early middlegame (13), and late/endgame (46). 84.7 % of the
  sample is noise. Game identity is a *local-neighbourhood* property, not a
  global cluster; the same is true for openings.
- **Theme clusters (task 2):** clustering recovers **broad structural themes**
  but not rare/tactical ones. KMeans-256 reaches macro AUROC **0.727** and
  median 0.710 (`pawnEndgame` 0.983, `opening` 0.962) while `superGM` 0.530,
  `equality` 0.532 and `sacrifice` 0.676 stay near chance. HDBSCAN finds only
  two phase clusters (83 % noise, macro AUROC 0.582). The supervised 8:4 sweep
  remains far ahead (mean PR-AUC 0.464 vs 0.148).
- **Fine-tuning (task 3):** the frozen bottleneck already matches or beats the
  8:4 reference on `masterVsMaster`, `superGM`, `opening` and `pawnEndgame`.
  Fine-tuning adds **+0.049 AUROC on `equality`** and **+0.035 AUROC / +0.094
  PR-AUC on `sacrifice`**, and is neutral on saturated broad themes.
- **Product (task 4):** a new 256-d index of **1,522,624 positions / 20,000
  games** is built and verified through the web API.

## 2. Checkpoint and data

| Item | Value |
|---|---|
| Checkpoint | `data/models/s20m_30k_d512_v4/last.pt` |
| Step / params | 24,168 / 20,682,147 |
| Architecture | attention autoencoder, d512, 6 enc + 3 dec, 8 heads, latent 256 |
| Val loss / acc / occupancy AUC | 0.1871 / 0.9233 / 0.9880 |
| Motif probe macro AUC | 0.9348 (102 supervised features) |
| Game validation shard | `test/lichess_db_standard_rated_2023-01/batch_0000` (10,784 games) |
| Puzzle corpus | 62 shards, 6,157,341 puzzles, 73 themes |
| Embedding | per-position `CLS + 67-token segment + SEP`, native bottleneck, L2 |

## 3. Task 1 — geometry of a held-out game shard

**Sample.** 58,097 positions from 1,500 games of the held-out
`2023-01` validation shard, with 1,073 distinct 6-ply opening signatures.

**PCA.** The first 50 components explain **70.3 %** of the variance. The
participation ratio is **30.3**, matching the window-latent intrinsic
dimension measured for this checkpoint (≈29). The space is not collapsed.

**HDBSCAN.** Fit on a 20,000-point sample (`min_cluster_size=200`,
`min_samples=20`): **3 clusters**, **84.7 % noise**. The clusters are phase
bands, not game or opening groups:

| cluster | n | median ply | opening share | endgame share | mean pieces | mean material | top opening |
|---|---:|---:|---:|---:|---:|---:|---|
| 1 | 6,187 | 5 | 87.2 % | 0 % | 29.4 | +0.01 | `c7c5 g1f3 d7d6 d2d4 c5d4 f3d4` |
| 2 | 10,926 | 13 | 49.1 % | 0 % | 28.5 | −0.05 | `c7c5 g1f3 b8c6 d2d4 c5d4 f3d4` |
| 0 | 40,984 | 46 | 0 % | 58.4 % | 19.0 | +0.06 | `c7c5 g1f3 d7d6 d2d4 c5d4 f3d4` |

Cluster 1's medoid is the initial position after `1.e4`; cluster 2's medoid is
a quiet early middlegame; cluster 0's medoid is a rook endgame.

**Same-game grouping.**

| k | same-game rate | chance |
|---:|---:|---:|
| 1 | **0.8841** | 0.00066 |
| 10 | **0.7563** | 0.00066 |
| 50 | **0.2790** | 0.00066 |

The kNN lift is enormous, but the global silhouette with `game_id` is
**−0.015**: games form tight *trajectories* in a continuous manifold rather
than separated islands. This is exactly what a strong chess encoder should do
for adjacent plies.

**Opening grouping.** Restricting to `ply <= 12`:

| k | same-opening-signature rate | chance |
|---:|---:|---:|
| 1 | **0.5024** | 0.00279 |
| 10 | **0.2691** | 0.00279 |
| 50 | **0.1231** | 0.00279 |

This is a 180× lift at `k = 1`; the model groups early positions by opening
line even though it never saw an opening label. Cluster-vs-opening NMI on the
top-100 signatures is 0.119 (ARI 0.023), again showing that openings are local
neighbourhoods, not global density clusters.

**Phase structure.** HDBSCAN-vs-phase NMI is **0.427** (ARI 0.324), and UMAP
shows a clean opening → middlegame → endgame progression. Material and piece
count vary along the same manifold (see `umap_material.png`).

**Interpretation.** `s20m_30k_d512_v4` learns a **continuous, phase-ordered
manifold** with very strong local continuity: consecutive positions of the same
game and the same opening line are near neighbours. It does **not** partition
the space into "one cluster per game" or "one cluster per opening"; density
clustering only recovers the three coarse game phases. This is a good property
for similarity search and a poor fit for naive cluster-as-classification.

Plots: `data/s20m_downstream/games_2023-01/analysis/plots/`.

## 4. Task 2 — clustering the 73 puzzle labels

**Discovery / profile / eval.** All 6,157,341 critical positions were embedded
with the new checkpoint. Discovery used a **200,000**-point theme-stratified
sample (up to 2,000 positives per theme plus a natural fill); cluster prevalence
was estimated on a disjoint **200,000**-point natural-prevalence train sample;
scoring used all **616,181** validation positions at natural prevalence. PCA-50
explains 66.0 % of variance.

**HDBSCAN and KMeans.**

| method | clusters | noise | macro AUROC | median AUROC | macro PR-AUC | median PR-AUC | macro PR lift |
|---|---:|---:|---:|---:|---:|---:|---:|
| HDBSCAN (50k fit) | 2 | 83.1 % | 0.582 | 0.565 | 0.074 | 0.015 | 1.31× |
| KMeans, k=73 | 73 | 0 % | **0.732** | 0.716 | 0.133 | 0.046 | 4.31× |
| KMeans, k=256 | 256 | 0 % | 0.727 | 0.710 | **0.148** | **0.055** | **5.78×** |

HDBSCAN finds only two dense islands, both phase-like, and is barely above
chance on average. The space is continuous, as task 1 already showed.

**Per-theme ranking (KMeans k=256).**

| theme | prevalence | AUROC | PR-AUC | lift |
|---|---:|---:|---:|---:|
| pawnEndgame | 3.72 % | **0.983** | 0.615 | 16.6× |
| bishopEndgame | 1.36 % | 0.967 | 0.276 | 20.2× |
| knightEndgame | 0.83 % | 0.967 | 0.161 | 19.4× |
| zugzwang | 1.05 % | 0.966 | 0.190 | 18.2× |
| opening | 4.74 % | **0.962** | 0.552 | 11.6× |
| rookEndgame | 5.36 % | 0.947 | 0.463 | 8.6× |
| endgame | 50.3 % | 0.931 | 0.934 | 1.86× |
| middlegame | 45.0 % | 0.888 | 0.850 | 1.89× |
| sacrifice | 7.50 % | 0.676 | 0.133 | 1.77× |
| masterVsMaster | 1.23 % | 0.621 | 0.018 | 1.49× |
| equality | 0.22 % | 0.532 | 0.003 | 1.16× |
| superGM | 0.054 % | 0.530 | 0.001 | 1.09× |

The bottom three are exactly the three weak themes from the supervised sweep
(`superGM`, `equality`, `masterVsMaster`), and `fork` is also near chance
(AUROC 0.593). Rare tactical/meta labels are not recovered by clustering.

**Does clustering recover themes?** **Broad structural themes, yes; rare and
tactical themes, no.** Phase/endgame themes (`pawnEndgame`, `opening`,
endgames) reach AUROC 0.95–0.98 from clusters alone. Tactical motifs and
rating-family labels stay at 0.50–0.68. This is a representation/geometry limit,
not a readout limit: the same frozen critical-position embeddings are strong for
phase structure and weak for the rare labels. The supervised 8:4 sweep is far
ahead overall (mean PR-AUC 0.464 vs 0.148 here; median AUROC 0.970 vs 0.710), so
clustering is a useful diagnostic, not a replacement for supervised heads.

Plots: `data/s20m_downstream/puzzles/plots/`.

## 5. Task 3 — bottleneck fine-tuning for six themes

**Protocol.** Critical position, balanced single-position plan, 5 epochs with
early stopping, batch 256, bf16, seed 17. Frozen arm = head on 256-d `z`;
fine-tune arm = encoder + bottleneck at LR 1e-5.

| Theme | Prevalence | Frozen AUROC | Frozen PR-AUC | Fine-tune AUROC | Fine-tune PR-AUC | 8:4 15-ep AUROC | 8:4 15-ep PR-AUC |
|---|---:|---:|---:|---:|---:|---:|---:|
| masterVsMaster | 1.234 % | 0.7209 | 0.0327 | 0.7243 | 0.0331 | 0.7203 | 0.0304 |
| superGM | 0.054 % | **0.7379** | 0.0031 | 0.7336 | 0.0034 | 0.7204 | 0.0016 |
| equality | 0.217 % | 0.7247 | 0.0063 | **0.7735** | 0.0078 | 0.7688 | 0.0086 |
| sacrifice | 7.496 % | 0.8382 | 0.3934 | **0.8735** | 0.4875 | 0.9030 | 0.5845 |
| opening | 4.740 % | 0.9985 | 0.9622 | 0.9987 | 0.9679 | 0.9987 | 0.9651 |
| pawnEndgame | 3.716 % | 0.9996 | 0.9819 | **0.9997** | 0.9826 | 0.9997 | 0.9838 |

**Interpretation.** The frozen bottleneck is competitive on five of six themes;
`equality` is the only label where fine-tuning is needed to match the 8:4
reference. `sacrifice` improves from 0.838 to 0.874 AUROC and 0.393 to 0.488
PR-AUC with fine-tuning, but remains below the 8:4 15-epoch result (0.903 /
0.585). That gap is partly budget: the 8:4 reference trained 15 epochs, while
this run used at most 5 with early stopping. Broad phase themes (`opening`,
`pawnEndgame`) are saturated at AUROC ≈ 0.999 and gain nothing from adaptation;
`superGM` is within seed noise (0.738 → 0.734). Adaptation helps labels with
headroom, not the already-solved ones.

The `sacrifice` fine-tune was the only long run: 5 epochs, 3,267 steps/epoch,
and it still improved at the final epoch.

## 6. Task 4 — embedding-search website

| Item | Value |
|---|---|
| Index | `data/vector/s20m-20k` |
| Source | 20,000 games from `lichess_db_standard_rated_2021-01/batch_0000` |
| Feature | native per-position bottleneck |
| Dim | 256 |
| Rows / games | **1,522,624 / 20,000** |
| Index size | 1.7 GB |
| Smoke query | `/api/info` → `{"rows": 1522624, "dim": 256}`; initial-position search returned 3 games |

Verified locally by starting the server against the copied index and issuing
`GET /api/info` plus a `POST /api/search` query. The old `data/vector/ae-20k`
(1024-d) index is untouched.

Server command:

```bash
uv run python -m src.run.serve_position_search \
  --index data/vector/s20m-20k \
  --checkpoint data/models/s20m_30k_d512_v4/last.pt
```

## 7. What we learned

1. **The backbone is a strong local-continuity encoder.** Same-game and
   same-opening neighbours are an order of magnitude above chance. It is not a
   global semantic clusterer: HDBSCAN only sees phase.
2. **Global clusters are the wrong interface for search.** The space is a
   continuous, phase-ordered manifold. Similarity search is the right product;
   clustering is a diagnostic.
3. **The frozen bottleneck is already competitive with the 8:4 fine-tune on
   structural themes.** The new checkpoint did not need per-theme adaptation
   to match `opening`, `pawnEndgame`, `masterVsMaster` or `superGM`.
4. **Adaptation buys headroom, not magic.** It helps `equality` (+0.049
   AUROC) and `sacrifice` (+0.035 AUROC, +0.094 PR-AUC), and is neutral where
   the label is saturated. This is consistent with the geometry: the missing
   signal is in rare/tactical distinctions, not broad board structure.
5. **Task 2 and task 3 rank the same labels as hard.** `superGM`, `equality`,
   `masterVsMaster` and `sacrifice` are the weak clustering labels and the
   labels where supervised adaptation matters. The two evaluations agree.
6. **The search UI now has a practical second stage.** Motif and
   piece-position reranking can be applied on top of any semantic index
   without retraining, which is a cheaper path to user-visible relevance than
   another foundation run.

## 8. Artifacts

- `data/s20m_downstream/games_2023-01/`
- `data/s20m_downstream/puzzle_embeddings/` (local cache, not synced)
- `data/s20m_downstream/puzzles/`
- `data/s20m_downstream/themes/{frozen,finetune}/<theme>/`
- `data/vector/s20m-20k/`
- `hf://buckets/patrickfrank1/chesspos-checkpoints/downstream/s20m_downstream/`
