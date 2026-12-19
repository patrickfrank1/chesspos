# Steering vectors for board motifs and Lichess themes

- **Status:** first build complete — **evaluation review pending**
- **Date:** 2026-12-19
- **Checkpoint:** `data/models/foundation_64d_allmotifs/best_step16000.pt`
  (`sha256`: `ffd7f5eeab5065d92266be6ebcc0a475c09efe6a05e516391547b8e8d878f7af`)
- **Scripts:**
  - [`scripts/analysis/build_steering_vectors.py`](../../scripts/analysis/build_steering_vectors.py)
  - [`scripts/analysis/prepare_theme_steering_pool.py`](../../scripts/analysis/prepare_theme_steering_pool.py)
- **Artifacts:**
  - standalone store: `data/vector/steering-vectors/`
    (`steering_vectors.lance/`, `steering_vectors.parquet`,
    `steering_vectors.manifest.json`)
  - imported table: `../chessdata/position-db-2025-100k/db`
    (`steering_vectors`; existing `positions` and `games` untouched)
  - evaluation table: `data/eval/steering_vectors/evaluation.csv`
  - cached pools and row pickles: `data/eval/steering_vectors/`

## 1. What was built

**315 steering vectors** using logistic regression (`C=1.0`) on
L2-normalized 64-d embeddings, with the intercept stored separately:

| group | rows | notes |
|---|---:|---|
| `board_motif` | 169 | one `position` vector per eligible motif |
| `lichess_theme` | 146 | 73 themes × 2 representations (`whole_sequence`, `single_position`) |
| **total** | **315** | |

All vectors are unit length (max error `2.1e-8` when read back through the
fp32 column), all `vector_id`s are unique, and every description starts with
an approved value-type prefix (`Yes/no:`, `Count:`, `Number:`, `Category:`,
`Level:`). The standalone store and the imported table contain the same 315
rows. Existing tables in the target DB are preserved:

| table | rows |
|---|---:|
| `game_aliases` | 1,861 |
| `game_content` | 100,574 |
| `game_windows` | 304,813 |
| `games` | 100,574 |
| `positions` | 6,928,972 |
| `steering_vectors` | **315** |

## 2. Protocol

### 2.1 Board motifs

The reference motif schema has 208 motifs: 118 count, 70 binary, 1 ordinal,
12 numeric and 7 categorical. The 19 numeric/categorical motifs are not
presence-type motifs and were skipped by design. Of the 189 presence-type
motifs, 169 were built and 20 were excluded (12 with no positive/negative
samples; 8 below the minimum 10 samples in one class).

Sources for each built motif:

- **Puzzle board pool:** 14,999 cached puzzle critical-position embeddings
  (`data/eval/concept_vectors/cache.npz`) with reference motif features.
- **Sample database pool:** 30,000 random positions from the 6.93 M-row
  `positions` table; float16 vectors reused, `packed_position` decoded and
  labelled with the reference extractor.
- **Textbook synthetic samples:** 250 verified positive + 250 verified
  negative boards (10 % of the 2,500 class cap) for the 8 supported motifs:
  `MAT-06`, `KIN-15`, `KIN-18`, `PAW-02`, `PAW-04`, `ACT-14`, `LIN-18`,
  `TAC-14`.

Positives and matched negatives were sampled up to 2,500 per class with
stratification on `(source, piece-count bin, material-balance bin)`. Each
vector was evaluated on a class-balanced 20 % held-out split using a temporary
train-only logistic fit; the stored vector was then refit on all selected
samples.

### 2.2 Supervised Lichess themes

A shared embedding pool of 15,000 unique puzzles was prepared from all 62
processed shards (73 themes); the pool combines 12,000 positive-quota
selections and 3,000 extra negative-pool puzzles. Each theme's selected
positives and negatives were capped at 2,500 per class where available.
Embeddings were cached for:

- `whole_sequence`: all packed segments (capped at 30) through the transformer;
- `single_position`: `packed[1]`, the second packed position after the solver's
  first move.

The same 20 % / 80 % held-out evaluation and final refit procedure was used,
with whole-sequence and second-position vectors fit on the same selected puzzle
indices.

## 3. Results

### 3.1 Overall held-out metrics

`val_auroc` and `val_ap` are computed on the held-out 20 % of the sampled pool.
`search_delta` is the change in the target fraction of the top-20 nearest
neighbors after steering 16 held-out negatives with `λ=+1.0` (baseline top-20
vs steered top-20).

| group | mean / median AUROC | mean / median AP | mean / median search delta |
|---|---:|---:|---:|
| Board motifs (169) | 0.842 / 0.860 | 0.807 / 0.854 | +0.418 / +0.422 |
| Themes — whole sequence (73) | 0.811 / 0.821 | 0.525 / 0.534 | +0.305 / +0.266 |
| Themes — single position (73) | 0.792 / 0.768 | 0.497 / 0.444 | +0.281 / +0.222 |

107 / 169 board vectors reach held-out AUROC ≥ 0.80. For themes, 39 / 73
whole-sequence and 33 / 73 single-position vectors reach AUROC ≥ 0.80.

### 3.2 Board motifs by family

| family | rows | mean AUROC | mean AP | mean search delta |
|---|---:|---:|---:|---:|
| ACT — piece activity | 33 | 0.866 | 0.843 | +0.446 |
| END — endgame | 6 | 0.942 | 0.921 | +0.579 |
| KIN — king safety | 27 | 0.850 | 0.805 | +0.402 |
| LIN — lines and squares | 22 | 0.816 | 0.807 | +0.370 |
| MAT — material and pieces | 13 | 0.942 | 0.886 | +0.606 |
| PAW — pawn structure | 34 | 0.830 | 0.805 | +0.432 |
| SPA — space and centre | 9 | 0.943 | 0.951 | +0.576 |
| STA — game state | 3 | 0.689 | 0.252 | +0.093 |
| TAC — tactics | 22 | 0.730 | 0.696 | +0.248 |

Strongest board vectors are structural/material properties such as
`MAT-11` knight count, `MAT-14` major count, `PAW-33` pawn colour majority
and `SPA-12` queen distance to the enemy king (all AUROC 1.0). The weaker
group is tactical/stateful motifs, for example `TAC-21` exchange available
(0.558), `PAW-18` kingside pawn majority (0.601), `TAC-07` hanging pieces
(0.604), `TAC-18` threats (0.611), `TAC-04` mate in 1 (0.612),
`LIN-18` pins (0.647) and `TAC-14` forks (0.662). Textbooks are included for
all 8 supported motifs; `TAC-14` and `LIN-18` still have modest held-out
metrics.

Excluded board motifs:

- **No samples (12):** `MAT-03`, `MAT-05`, `KIN-21`, `ACT-15`, `ACT-16`,
  `LIN-08`, `LIN-11`, `LIN-17`, `SPA-11`, `SPA-14`, `END-07`, `END-09`.
- **Below minimum class count (8):** `MAT-22` (neg 4), `KIN-05` (pos 7),
  `KIN-28` (neg 2), `PAW-29` (neg 3), `SPA-04` (neg 1), `STA-07` (pos 1),
  `STA-08` (pos 6), `END-03` (pos 4).

### 3.3 Supervised theme representation comparison

Whole-sequence encoding is slightly better on average than single-position
encoding:

| metric | whole mean | single mean | whole − single | whole wins |
|---|---:|---:|---:|---:|
| AUROC | 0.811 | 0.792 | +0.019 | 49 / 73 |
| AP | 0.525 | 0.497 | +0.028 | 47 / 73 |
| search delta | +0.305 | +0.281 | +0.024 | 44 / 73 |

Whole-sequence gains are largest on sequence-level themes such as
`epauletteMate` (+0.156 AUROC), `veryLong` (+0.147), `mateIn1` (+0.141),
`killBoxMate` (+0.106), `swallowstailMate` (+0.096) and `oneMove` (+0.081).
Single-position is better on a minority, notably `superGM` (−0.059 for whole),
`sacrifice` (−0.054), `masterVsMaster` (−0.045), `pin` (−0.037),
`hangingPiece` (−0.032) and `middlegame` (−0.031).

### 3.4 Theme strengths and weaknesses

Highest whole-sequence AUROC: `pawnEndgame` 0.997, `bishopEndgame` 0.996,
`rookEndgame` 0.995, `queenEndgame` 0.993, `knightEndgame` 0.992,
`endgame` 0.989, `zugzwang` 0.986, `opening` 0.985.

Weakest whole-sequence AUROC: `superGM` 0.560, `equality` 0.566,
`deflection` 0.568, `short` 0.576, `hangingPiece` 0.585, `fork` 0.638,
`interference` 0.645, `discoveredCheck` 0.648, `pin` 0.657,
`discoveredAttack` 0.672.

The endgame/opening/phase themes are strong, while rating/abstract themes and
several tactical themes remain hard. Rare mate subtypes generally rank well
(AUROC 0.79–0.95) but have lower absolute AP because their sampled positive
class is small.

## 4. Caveats for evaluation review

1. **Theme sample budget is below the full 2,500/class target for most
   themes.** The 15,000-puzzle pool gives 167–2,500 positives per theme
   (median 351; 10 themes hit 2,500; 57 themes have fewer than 1,000). The
   shared negative pool is 3,000 puzzles, and each theme uses 2,500 negatives.
   Reaching 2,500 positives for every theme needs roughly 79k unique positive
   puzzles across the 73-theme union (plus negatives), which is a much longer
   CPU embedding run (~45–60 min+ for whole sequences at the observed rate).
   Current metrics are valid for the sampled pool but rare-theme estimates are
   noisier and may improve with a larger pool.
2. **Board deduplication / held-out leakage hardening remains a follow-up.**
   Sampling is deterministic and stratified, and each vector has a train/val
   split, but the current caches do not store board-segment hashes, so
   cross-source duplicate boards could theoretically appear in both splits.
   A strict board-hash dedup pass and deterministic hash split should be added
   before treating the board metrics as final benchmark numbers.
3. **No textbook or hard-negative ablation yet.** Textbook samples are included
   for the 8 supported motifs, but `real_only` vs `real+textbook` vs
   `real+textbook+contrastive` ablations are not yet run. Hard-negative mining
   is also not implemented in the first build.
4. **Search evaluation is target-pool diagonal enrichment only.** The stored
   `search_delta` measures top-20 target enrichment on each vector's own
   held-out sample pool. It does not yet include a full motif × motif or
   theme × theme off-diagonal specificity matrix, and `decode_delta` is null
   for all rows.
5. **No mean-difference fallback rows were needed** for the built vectors:
   every built row had at least 41 positives and 42 negatives, so all rows use
   `method=logistic`. Rare motifs below the minimum class threshold were
   excluded rather than fitted with a fallback.

## 5. Reproduce

Board vectors and theme vectors can be rebuilt from cached embeddings with:

```bash
PYTHONPATH=.:scripts/analysis uv run python \
  scripts/analysis/build_steering_vectors.py \
  --stage all \
  --reuse-pools --reuse-board-rows --reuse-theme-rows \
  --work-dir data/eval/steering_vectors \
  --steering-dir data/vector/steering-vectors \
  --import-root ../chessdata/position-db-2025-100k/db
```

To regenerate the supervised theme pool, run:

```bash
PYTHONPATH=.:scripts/analysis uv run python \
  scripts/analysis/prepare_theme_steering_pool.py \
  --max-puzzles 12000 --cap 2500 --negative-pool 3000 \
  --output data/eval/steering_vectors/theme_pool.npz \
  --reuse-cache data/eval/theme_sequence_ablation/embeddings.npz
```

The build is deterministic (`--seed 17`). The manifest records the checkpoint
SHA-256, C value, input paths, theme-pool metadata, build command and row
counts.
