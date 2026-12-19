# Steering vectors for board motifs and Lichess themes

- **Status:** baseline accepted — follow-up evaluations and search integration complete
- **Date:** 2026-12-19
- **Checkpoint:** `data/models/foundation_64d_allmotifs/best_step16000.pt`
  (`sha256`: `ffd7f5eeab5065d92266be6ebcc0a475c09efe6a05e516391547b8e8d878f7af`)
- **Scripts:**
  - [`scripts/analysis/build_steering_vectors.py`](../../scripts/analysis/build_steering_vectors.py)
  - [`scripts/analysis/prepare_theme_steering_pool.py`](../../scripts/analysis/prepare_theme_steering_pool.py)
  - [`scripts/analysis/evaluate_steering_vectors.py`](../../scripts/analysis/evaluate_steering_vectors.py)
- **Artifacts:**
  - standalone store: `data/vector/steering-vectors/`
    (`steering_vectors.lance/`, `steering_vectors.parquet`,
    `steering_vectors.manifest.json`)
  - imported table: `../chessdata/position-db-2025-100k/db`
    (`steering_vectors`; existing `positions` and `games` untouched)
  - evaluation table: `data/eval/steering_vectors/evaluation.csv`
  - follow-up evaluation report: `data/eval/steering_vectors/proposed_eval.json`
  - specificity matrices: `board_search_matrix.npz`, `theme_search_matrix.npz`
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

## 4. Follow-up evaluations (baseline accepted)

These runs were added after the baseline recipe was accepted and do **not**
modify the stored 315 vectors. They cover the four review items: board-hash
deduplication and deterministic splits, textbook/hard-negative ablation,
full diagonal/off-diagonal search specificity, and decoder steering.

### 4.1 Hardened board evaluation

The puzzle and database pools were merged by canonical 34-byte packed-position
hash (`sha1` 80/20 split): 44,992 unique boards from 14,999 puzzle rows and
30,000 database rows. Seven duplicate database boards were removed; there were
no cross-source overlaps. Evaluation fold vectors were fit on the 36,059-board
train split and scored on the 8,933-board validation split.

| metric | baseline random split | hardened hash split |
|---|---:|---:|
| mean / median AUROC | 0.842 / 0.860 | 0.865 / 0.888 |
| mean / median AP | 0.807 / 0.854 | 0.717 / 0.866 |
| diagonal top-20 base → +1 | — | 0.290 → 0.677 |
| diagonal delta (+1) | +0.418 | +0.387 |
| diagonal delta (−1) | — | −0.176 |
| off-diagonal delta (+1) | — | +0.039 |
| specificity delta (+1) | — | **+0.348** |
| motifs with positive diagonal delta | — | **168 / 169** |

The hardened AP is computed on the natural validation prevalence instead of a
balanced split, so it is lower than the baseline AP and not directly
comparable. AUROC is slightly higher and search specificity confirms that the
diagonal gain is much larger than off-diagonal leakage.

### 4.2 Textbook and hard-negative ablation

Evaluated on the same hardened board split for all 8 textbook-supported motifs:

| recipe | mean AUROC | mean AP | mean search delta |
|---|---:|---:|---:|
| `real_only` | **0.843** | **0.667** | 0.425 |
| `real+textbook` (250/class) | 0.837 | 0.661 | **0.432** |
| `real+textbook+hard_negative` (250 hard negatives) | 0.827 | 0.646 | 0.420 |

Textbook samples slightly improve mean search steering (+0.008) but lower
mean classification AUROC/AP slightly (−0.006/−0.005), with mixed per-motif
results: they help `MAT-06`, `KIN-18` and `TAC-14` search, while `PAW-02`,
`PAW-04`, `ACT-14`, `LIN-18` and `KIN-15` are slightly better with real data
only. Hard-negative replacement degrades all three metrics and is **not
validated**; the stored baseline already excludes hard negatives and is kept
unchanged. If the board vectors are rebuilt later, the per-motif ablation
supports keeping textbook slices where they help and dropping them from the
motifs where real-only wins.

### 4.3 Full search specificity matrices

The 73 × 73 theme matrix and 169 × 169 board matrix are saved as `.npz` files
alongside `proposed_eval.json`.

| group | diagonal base → +1 | diagonal delta (+1) | off-diagonal delta (+1) | specificity delta | wins / total |
|---|---:|---:|---:|---:|---:|
| Board motifs (169) | 0.290 → 0.677 | +0.387 | +0.039 | **+0.348** | 168 / 169 |
| Themes — whole sequence (73) | 0.060 → 0.245 | +0.185 | −0.002 | **+0.187** | **73 / 73** |
| Themes — single position (73) | 0.057 → 0.234 | +0.177 | −0.002 | +0.179 | 72 / 73 |

Hardened theme AUROC is 0.816 (whole) vs 0.798 (single). Whole sequence wins
55/73 themes on AUROC, 50/73 on AP, and 37/73 on diagonal search delta, with
average paired gains of +0.018 AUROC and +0.019 AP. Theme AP values in this
run use the natural validation prevalence of the saved puzzle split and are
therefore lower than the balanced-pool AP in section 3.1.

### 4.4 Decoder steering

Using the 10 representative motifs from the prior motif-vector experiment and
12 held-out negative bases per motif, steering the decoder latent at `+1.0`
raises mean target-presence delta by **+0.200** but lowers valid-board rate
from **0.717 → 0.408**. At `+0.5` the target delta is nearly the same
(+0.183) with better validity (0.483); at `−1.0` target delta is −0.108 with
validity 0.342. Only structural motifs steer cleanly (`MAT-06` +0.583,
`KIN-15` +1.000, `END-05` +0.333); tactical motifs are weak or negative
(`TAC-14` −0.167, `KIN-01` −0.250). Nearest-neighbour search steering remains
the reliable mode; decoder steering is evaluated and reported but not used in
the web demos. The optional `decode_delta` field remains null in the stored
table because this was a separate evaluation run.

## 5. Search integration

The steering catalogue is now wired into the CLI and both web demos through
[`src/search/steering.py`](../../src/search/steering.py):

- `SteeringCatalog`/`SteeringChoice` parse `key=lambda` specs, resolve exact
  `vector_id`s or canonical `code`s (bare theme codes default to
  `single_position`), compose multiple vectors on the unit sphere, support
  negative erasure, reject unknown keys and cancellations, and return applied
  metadata.
- **CLI** (`src/run/search_positions.py`): repeatable
  `--steer KEY=LAMBDA`, `--steering-db`, `--steering-table`; applies steering
  to both game and position search, prints steering metadata, and reports it
  in JSON payloads.
- **Position search web UI** (`src/app/position_search/`): `/api/steering`
  catalogue plus add/remove/strength controls for multiple vectors in
  `POST /api/search`; candidate search uses `normalize(q + Σ λ_i v_i)` and
  shows the applied vectors in the status line.
- **Embedding interpolation demo** (`src/app/embedding_interpolation/`):
  `/api/steering` and steering controls; steering affects only each node's
  nearest-neighbour query, while the decoded interpolation line remains
  unsteered. `/api/info` reports the steering catalogue count.
- Both serve CLIs accept `--steering-db` and fall back from the position DB
  root to `data/vector/steering-vectors/`.

Example:

```bash
uv run python -m src.run.search_positions \
  --index ../chessdata/position-db-2025-100k/db \
  --checkpoint data/models/foundation_64d_allmotifs/best_step16000.pt \
  --fen "r1bqkbnr/pppp1ppp/2n5/4p3/4P3/5N2/PPPP1PPP/RNBQKB1R w KQkq - 2 3" \
  --steer board:TAC-14=1.0 \
  --steer theme:fork=-0.5
```

## 6. Remaining limitations

1. **Theme sample budget remains the accepted baseline:** the 15,000-puzzle
   pool gives 167–2,500 positives per theme (median 351; 10 themes hit 2,500;
   57 have fewer than 1,000). The hardened theme evaluation confirms the
   baseline behavior on the saved puzzle-id split; a full 79k-positive union
   remains an optional future expansion.
2. **Board hash deduplication is now verified** for the follow-up evaluation
   (7 duplicate DB boards removed, no cross-source duplicates), but the stored
   baseline vectors were not refit; the hardened evaluation shows the recipe
   holds on a strict split.
3. **Hard-negative slices and decoder steering are not included in stored
   vectors**, and `decode_delta` remains null in the table. The textbook slice
   remains in the accepted baseline despite the mixed ablation result.
4. **No mean-difference fallback rows were needed**: every built board vector
   has at least 41 positives and 42 negatives and uses `method=logistic`.

## 7. Reproduce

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

Run the follow-up evaluation suite from the cached pools:

```bash
PYTHONPATH=. uv run python \
  scripts/analysis/evaluate_steering_vectors.py \
  --stages board themes decode \
  --output-dir data/eval/steering_vectors \
  --reuse-board-pool
```

The build is deterministic (`--seed 17`). The manifest records the checkpoint
SHA-256, C value, input paths, theme-pool metadata, build command and row
counts.
