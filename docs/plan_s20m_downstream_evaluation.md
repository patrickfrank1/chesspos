# Plan: downstream evaluation of `s20m_30k_d512_v4`

- **Status:** In progress
- **Date:** 2026-12-07
- **Branch:** `feature/s20m-downstream-evaluation`
- **Checkpoint:** `s20m_30k_d512_v4` — 20.68M attention autoencoder, `d_model=512`,
  6 encoder / 3 decoder blocks, **latent 256**, motif-supervised 50/50.
  Source: `hf://buckets/patrickfrank1/chesspos-checkpoints/s20m_30k_d512_v4/`
  (`last.pt`, step 24,168, and `best_step24000.pt`).
- **Report:** [`experiments/s20m_downstream_2026-12-07.md`](experiments/s20m_downstream_2026-12-07.md)

## 1. Questions

1. **Geometry.** What does the per-position embedding space look like on a
   held-out game shard? Does it group positions from the same game, the same
   opening line, game phase, or other structure? Use PCA, UMAP and HDBSCAN.
2. **Theme clusters.** On the 73-label puzzle corpus, can unsupervised clusters
   recover the themes well enough to classify them? How does that compare with
   the supervised 8:4 theme sweep?
3. **Fine-tuning.** For the three previously weakest themes plus three
   semantically distinct ones, how much does a head on the bottleneck gain from
   (a) a frozen encoder and (b) full encoder fine-tuning?
4. **Product.** Point the existing embedding-search web UI at the new backbone
   and rebuild its index so the similarity search can be tried locally.

## 2. Decisions (from the kickoff discussion)

| # | Decision |
|---|---|
| D1 | Cluster **per-position** embeddings only; do not use the window-level latent for tasks 1–2. |
| D2 | Task 1 validation unit = one held-out optimized shard: `test/lichess_db_standard_rated_2023-01/batch_0000` (10,784 games). |
| D3 | Task 2 sample = critical position (`packed[0]`) per puzzle, the same unit as the theme sweep. |
| D4 | Weakest three = `masterVsMaster`, `superGM`, `equality` (lowest AUROC and PR-AUC lift in the local 55-theme results). |
| D5 | Semantically distinct three = `sacrifice`, `opening`, `pawnEndgame`. |
| D6 | Task 3 runs **both arms**: frozen encoder + head on `z`, and full encoder fine-tune. |
| D7 | GPU work runs on a rented vast.ai box; artifacts sync to the HF bucket. |
| D8 | Task 4 writes a **new** index at `data/vector/s20m-20k` and leaves `ae-20k` intact. |

## 3. Task 1 — geometry of a held-out game shard

### Data

- Shard: `chess-positions-with-features`,
  `tokens/d6e84d4…/test/lichess_db_standard_rated_2023-01/batch_0000.parquet`.
- 10,784 games, one row per game, `uint8_packed_v1` token streams.
- Sample up to **60,000 positions** from ~1,500 games, with a per-game cap so
  that every sampled game contributes several positions. Reserve an independent
  10,000-position sample for neighbour checks.

### Embedding

For every sampled board, pack it as a single-position window
`CLS + 67-token segment + SEP`, `segment_ids = [0, …, 0]`, and take
`s20m.embed(...)[:, 0]` (the 256-d bottleneck). L2-normalise.

### Metadata derived from the same shard

- `game_id`, ply, result, White/Black Elo.
- Board-derived: material balance, piece count, side to move, castling rights.
- **Opening signature**: reconstruct the move sequence by matching consecutive
  decoded boards with legal moves, then use the first 6 plies as the signature.
  This is a proxy label for "same opening line" (no ECO tags exist in the
  optimized dataset).
- Phase bucket: opening (`ply <= 12`), middlegame (`13–40`), endgame (`> 40`).

### Analysis

1. **PCA** (50 components) on standardised embeddings; report explained
   variance, participation ratio, and 2-D projection.
2. **UMAP** (2-D, `n_neighbors=30`, `min_dist=0.05`) on the PCA-50 space for
   visualisation only.
3. **HDBSCAN** (`min_cluster_size=200`, `min_samples=20`) on the PCA-50 space;
   report noise fraction and cluster sizes.
4. **Same-game grouping.**
   - kNN same-game rate at `k = 1, 10, 50` versus the chance rate implied by
     the sampled games.
   - Silhouette score with `game_id` as the label on games contributing at
     least 5 positions.
   - UMAP panel coloured by game for 20 randomly chosen games.
5. **Opening grouping.**
   - kNN same-opening-signature rate for positions with `ply <= 12`, versus a
     permutation baseline.
   - Cluster purity/NMI/ARI against the top-100 opening signatures.
   - UMAP panel coloured by the 12 most frequent signatures.
6. **Other structure.** For each HDBSCAN cluster: size, median ply, phase mix,
   result mix, Elo, material balance, piece count, and the most enriched opening
   signature. Name each cluster from its medoid board (ASCII/SVG examples).

### Success criteria

No pass/fail gate; the deliverable is a quantified description. The key
numbers are the same-game kNN lift, the opening-signature kNN lift, the phase
trend along PCs, and the cluster composition table.

## 4. Task 2 — clustering the 73-label puzzle corpus

### Data and split

- `data/processed/puzzles/*.parquet` (62 shards, 6,157,341 puzzles, 73 themes).
- Critical position `segments[0]`; identical hash split to the theme sweep
  (`split_for_puzzle`, 90/10).
- Embed the corpus with the new checkpoint and cache float16 vectors
  (`3.15 GB` at 6.15M × 256). If disk pressure appears, fall back to 1M train
  + full validation.

### Clustering

- Discovery sample: **200,000 critical positions**, stratified so every theme
  contributes positives, plus a natural-prevalence random component.
- PCA-50, then UMAP 2-D and HDBSCAN (`min_cluster_size=300`,
  `min_samples=30`) on PCA-50. Report noise fraction.
- Also run MiniBatchKMeans at `k = 73` and `k = 256` on the same sample as a
  dense-cluster control.

### "Can clusters classify the themes?"

Two evaluations, both label-free at fit time:

1. **Cluster profiling.** On a train split, compute each cluster's theme
   prevalence. On an independent natural-prevalence validation sample, assign
   each point to the nearest non-noise cluster centroid (cosine) and score each
   theme with its cluster prevalence. Report per-theme AUROC, PR-AUC, lift, and
   the macro/median over the 73 themes.
2. **Cluster purity.** Per-theme NMI/ARI, cluster enrichment (`purity / prior`),
   and a cluster × theme heatmap.

Baselines: prevalence-only PR-AUC; the 8:4 fully fine-tuned sweep (mean
PR-AUC 0.4643, median AUROC 0.9700); a frozen linear probe on the same
embeddings (optional control).

A negative result is expected for rare mate subtypes; the report separates
"geometry missing" from "clusters present but readout too coarse" using
neighbour purity.

## 5. Task 3 — bottleneck fine-tuning for six themes

### Themes

| Group | Theme | Local prevalence |
|---|---|---:|
| Weakest | `masterVsMaster` | 1.234 % |
| Weakest | `superGM` | 0.054 % |
| Weakest | `equality` | 0.217 % |
| Distinct | `sacrifice` | 7.496 % |
| Distinct | `opening` | 4.740 % |
| Distinct | `pawnEndgame` | 3.716 % |

### Input and arms

- Input: critical position only (`--balanced-single-position --position-index 0`).
- Split: identical `sha1(puzzle_id)` 90/10.
- Arm A — **frozen bottleneck + head**: encoder in `eval()`, no gradients,
  attention-pooled head on the 256-d `z`; head LR `1e-3`, dropout `0.1`.
- Arm B — **full fine-tune**: every encoder parameter trains, encoder LR
  `1e-5`, head LR `1e-3`, dropout `0.1`, grad clip `1.0`.
- Sampling: every positive once per epoch + an equal number of rolling
  negatives; identical for both arms.
- Budget: up to **5 epochs**, early stopping after 2 epochs without validation
  PR-AUC improvement. This is deliberately shorter than the 15-epoch 8:4
  sweep; the report makes the budget explicit and compares arms at equal
  budget, not against the old ceiling.
- Batch 256, bf16 autocast, seed 17.

### Metrics

- Primary: PR-AUC; secondary AUROC, F1 at the validation-optimal threshold,
  precision/recall.
- Compare (i) frozen vs fine-tuned, (ii) new backbone vs the 8:4 sweep number
  where available, (iii) each theme against its prevalence floor.
- Validation: one critical position per held-out puzzle, natural prevalence.

## 6. Task 4 — embedding-search website

- Rebuild the 20k-game 2021 index with the new checkpoint:
  `--data-dir` = the local 2021-01 shard, `--limit-games 20000`,
  `--partition-by year --source-year 2021`, `--output data/vector/s20m-20k`.
- The new latent is 256-d (old index is 1024-d), so this is a fresh index, not
  an append.
- Verify `GET /api/info` reports `dim=256` and a real row count, then run a
  query FEN end-to-end.
- The server command remains:
  `uv run python -m src.run.serve_position_search --index data/vector/s20m-20k --checkpoint <s20m last.pt>`.
- Keep `data/vector/ae-20k` untouched.

## 7. Compute and artifacts

- One vast.ai box (RTX 4090/3090 class, < $0.6/h) for embedding, fine-tuning
  and the index build; CPU-only post-processing where possible.
- Estimated GPU time: checkpoint download + environment ~15 min; task 1
  embeddings ~2 min; task 2 full-corpus embeddings ~15 min; 12 fine-tuning
  runs 4–8 h; index rebuild ~10–20 min. Total ≈ 6–10 h plus provisioning.
- Checkpoints, metrics, plots and sample embeddings sync to
  `hf://buckets/patrickfrank1/chesspos-checkpoints/downstream/s20m_downstream/`.
- Local artifacts:
  - `data/eval/s20m_downstream/games_2023-01/`
  - `data/eval/s20m_downstream/puzzles/`
  - `data/eval/s20m_downstream/themes/`
  - `data/vector/s20m-20k/`
- Plots: PCA/UMAP by game/opening/cluster/phase; theme cluster heatmap; arm
  comparison bars.

## 8. Risks

| Risk | Mitigation |
|---|---|
| Full puzzle embedding cache does not fit on the box | Use 1M train + full val fallback; the cache is rebuilt from shards if needed. |
| HDBSCAN assigns most points to noise | Report noise fraction and use KMeans as the dense control; profile only non-noise clusters. |
| Opening signature reconstruction is slow or ambiguous | Cap at first 12 plies, compare board equality after legal moves; fall back to first-board hash if ambiguous. |
| Fine-tuning budget is shorter than the 8:4 sweep | Compare arms at equal budget; label the cross-model comparison as budget-limited. |
| Rare themes have very few positives | Use all positives per epoch and report bootstrap CIs; do not over-read small AUROC differences. |
| New index embedding is slower/different | Verify dim and a smoke query before starting the server; do not overwrite the old index. |

## 9. Implementation notes

- Reuse `scripts/analysis/extract_critical_embeddings.py` for task 2 with the
  new checkpoint.
- Reuse `src/evaluation/core/embeddings.embed_tokens` for per-position
  embedding; wrap single segments as one-position windows.
- Reuse `src/evaluation/prototype_nn.py` helpers for neighbour/purity metrics
  where they fit.
- Add only thin analysis scripts; keep experiment logic out of `src/` unless a
  reusable abstraction emerges. Any new reusable module gets BDD tests first.
