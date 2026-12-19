# Plan: steering vectors for board motifs and supervised themes

- **Status:** baseline accepted — follow-up evaluations and search integration complete (2026-12-19)
- **Date:** 2026-12-19
- **Checkpoint:** `data/models/foundation_64d_allmotifs/best_step16000.pt`
  (64-d bottleneck, L2-normalized for probing and steering)
- **Scope:** compute, evaluate, store and transfer logistic steering vectors
  for board-derived motifs and the 73 supervised Lichess puzzle themes.
- **Out of scope:** retraining the embedding model; changing the existing
  `positions`/`games` schemas; decoder architecture changes.

## 1. Decisions confirmed

| # | Decision | Choice |
|---|---|---|
| D1 | Direction method | **Logistic regression** as default for all steering vectors (`C=1.0` default; unit embeddings; coefficient vector normalized to unit norm; intercept stored). Rare motifs with too few examples may use stronger regularization or a mean-difference fallback, recorded in metadata. |
| D2 | Sample cap | **2500 positives + 2500 negatives per vector** (up to 5000 samples total), balanced classes, deduplicated. Use all available up to the cap; record `n_pos`, `n_neg`, `k_effective`. |
| D3 | Diversity | Positives should share only the motif/theme. Sample across both sources, across openings/phase/material/rating/year where available, and stratify negatives to match positive strata. |
| D4 | Board motif sources | **Both** sample database positions (`../chessdata/position-db-2025-100k`) and puzzle-corpus board positions, plus verified **textbook synthetic** samples (definitely included for supported motifs) and optional **contrastive/hard-negative** samples. |
| D5 | Supervised theme representations | Store **two vectors per theme**: `whole_sequence` and `single_position` (`packed[1]`, the second packed position after the solver's first move, where the motif is realised). |
| D6 | Checkpoint / compute | `foundation_64d_allmotifs/best_step16000.pt`; CPU is acceptable. Cache intermediate embeddings and sort batches by sequence length. |
| D7 | Storage | Standalone LanceDB under `data/vector/steering-vectors/` **and** an import/copy into the existing DB (`data/vector/steering-vectors` standalone + `../chessdata/position-db-*/db` table `steering_vectors`, target path configurable). |
| D8 | Descriptions | Write at a ~1500-rated-player level in ASD-STE100 Simplified Technical English where it stays natural. Short active sentences, defined terms, no unexplained acronyms. Generate drafts, review **10 random samples** with the user, then fill all rows. |
| D9 | Logistic evaluation | Fit on a training split of the sampled pool; report held-out AUROC/AP and search-steering diagonal/off-diagonal deltas; final vector is refit on all selected samples (up to cap) if validation supports the recipe. |

## 2. What is a steering vector?

For a query position with unit-normalized embedding `q` and a unit steering
vector `v`, steering is:

```text
q' = normalize(q + lambda * v)
```

- `lambda = +1.0` is the default retrieval strength.
- Negative `lambda` steers away from the concept (concept erasure).
- Multiple vectors can be composed: `q' = normalize(q + sum_i lambda_i v_i)`.
- Store `v` unit-normalized in the same 64-d space as the position DB;
  store the logistic intercept separately for scoring/reproduction.

## 3. Catalogue and descriptions

### 3.1 Board-derived motifs
Use the reference motif catalogue (`src/dataset/motifs.py`):

- Binary motifs.
- Count/ordinal motifs binarised as `active > 0`.
- Exclude always-on / extremely rare / non-presence numeric and categorical
  motifs from the main table unless a high-vs-low quantile representation is
  explicitly added later as `kind=property`.
- For each included motif generate:
  - stable `code`: `board:<MOTIF_ID>` (e.g. `board:TAC-14`)
  - name, family, tier, held-out flag, definition description.

### 3.2 Supervised Lichess themes
Use all 73 supervised theme columns from `data/processed/puzzles/*.parquet`.

- Stable `code`: `theme:<theme>` (e.g. `theme:fork`).
- Two rows per theme share the same `code`/description but differ in
  `representation`:
  - `whole_sequence`
  - `single_position` (`packed[1]`, the second packed position after the
    solver's first move).
- Include a theme when it has enough positives/negatives; with 6.15 M puzzles
  all themes should have enough for the 2500/class cap (verify rare themes such
  as `underPromotion`, `balestraMate`).

### 3.3 Descriptions
- Generate human-readable descriptions for every row targeting a ~1500-rated
  chess player.
- Use ASD-STE100 where it remains natural: short sentences, active voice,
  one idea per sentence, define technical terms, avoid unexplained acronyms.
- Save draft descriptions in a review file and **show 10 random samples**
  (mix of board motifs and themes) to the user before final population.
- Store the final description in the vector table and keep the source mapping
  reproducible.

## 4. Sampling design (per vector)

### 4.1 Common rules
- Target **2500 positives and 2500 negatives**, balanced and deduplicated
  (deduplicate by board token segment for positions; by `puzzle_id` for
  themes).
- Use deterministic seeds and record sampling provenance.
- Respect the cap; if a motif has fewer positives in the available pools, use
  all available and record `k_effective`/reason.
- **Stratify negatives to match positives** on available confounders:
  - board motifs: game stage (`n_pieces` bins), material balance bins,
    source, year/rating/Elo, turn/colour where available;
  - themes: puzzle length bucket, rating bucket, board phase/material of the
    motif-bearing position, source shard and theme co-occurrence class.
- Keep separate held-out validation samples not used in the final fit
  (disjoint by board hash / `puzzle_id`) for reporting metrics.

### 4.2 Board motif sources

Target diversity across both real sources and supplementations:

1. **Sample database positions** (`../chessdata/position-db-2025-100k`,
   `positions` table):
   - Use the existing float16 64-d vectors; decode `packed_position` and
     compute motif labels with the reference extractor.
   - Sample across years, Elo, piece-count/phase, material balance and result
     strata (join game metadata where practical).
   - Remember the DB has an opening-prefix cut; record this distribution.
2. **Puzzle-corpus board positions** (`data/processed/puzzles/*.parquet`):
   - Use board positions from the packed sequences (critical and later
     positions as available), labelled by the reference board extractor.
   - Enables diverse boards and rare motifs; no theme label is used here
     (only board-derived motif labels).
3. **Textbook synthetic samples (required for supported motifs):**
   - Build a generator registry with deterministic verified generators;
     verify every synthetic board with the reference extractor and matched
     piece inventory.
   - Include a fixed minimum textbook slice per class where a generator exists
     (e.g. at least 100–250 per class, capped at 10 % of 2500 = 250 per class),
     with additional textbook samples if validation supports them.
   - Record textbook counts in metadata; keep generated pairs/boards
     reproducible from seed.
4. **Contrastive / hard-negative samples (optional, validation-gated):**
   - Hard negatives: nearest opposite-label boards from the embedding space
     (using DB/corpus vectors) as additional negatives.
   - Corrupted positives: minimal one/two-piece edits that remove the motif
     while keeping the board valid, as additional positives/contrast pairs.
   - Run an ablation (`real_only` vs `real+textbook` vs `real+textbook+contrastive`);
     include contrastive slices only if they do not degrade held-out metrics.
     If a mixed blend underperforms real-only for a motif, keep the better
     primary vector and record both recipes in the evaluation report.

### 4.3 Supervised theme sources
- Source: `data/processed/puzzles/*.parquet`, all 73 theme columns.
- Sample a **shared diverse candidate pool** plus per-theme positives up to
  2500, drawing negatives across other themes/shards/ratings/lengths; avoid
  reusing the exact same negatives as positives for the target theme.
- For each selected puzzle extract:
  - `whole_sequence` = all packed segments packed as
    `CLS + (segment + SEP) * n` (cap 30 segments per model limit).
  - `single_position` = `packed[1]` (after solver's first move; verified
    motif-bearing position from the 3,600-puzzle ablation).
- Encode both with the chosen 64-d checkpoint, cache embeddings, and fit
  logistic vectors separately on the same sampled puzzle pool so the two
  representations are directly comparable.
- CPU estimate: sort by sequence length, batch 64–128; ~3 min per 3.6k
  sequences. Cache all embeddings; expected longer run for the full shared pool.

## 5. Logistic fitting and evaluation

For each vector:

1. Use unit-normalized embeddings (`v / ||v||`).
2. Fit `LogisticRegression(C=1.0, max_iter=2000)` on balanced positives and
   negatives (optionally tune `C` on held-out split; store the value).
3. Direction `v = coef_ / ||coef_||`; record intercept and sign convention.
4. Evaluate on disjoint held-out validation boards/puzzles:
   - classification AUROC and AP;
   - top-20 search steering: target enrichment at `λ=+1` vs baseline and
     off-diagonal motif enrichment (specificity);
5. For the final stored vector refit on all selected samples up to the cap
   after the recipe is validated; store both training and validation counts.
6. Record ablation variants (source mix, textbook/contrastive counts) and any
   excluded motifs with reasons.

## 6. Storage and transfer

### 6.1 Standalone Vector DB
Location: `data/vector/steering-vectors/`

```text
data/vector/steering-vectors/
  steering_vectors.lance/       # LanceDB table
  steering_vectors.manifest.json
  steering_vectors.parquet      # optional portable snapshot
```

Table schema (`steering_vectors`):

| column | Arrow type | notes |
|---|---|---|
| `vector_id` | string | unique row id, e.g. `board:TAC-14`, `theme:fork:whole_sequence` |
| `code` | string | canonical motif/theme code, e.g. `board:TAC-14`, `theme:fork` |
| `kind` | string | `board_motif` / `lichess_theme` |
| `name` | string | short display name |
| `description` | string | 1500-player STE100-style definition |
| `family` | string | motif family or theme group |
| `representation` | string | `position` / `whole_sequence` / `single_position` |
| `method` | string | `logistic` (or fallback method) |
| `vector` | `fixed_size_list<float16>[64]` | unit-norm steering direction, DB-compatible |
| `vector_fp32` | `fixed_size_list<float32>[64]` | optional high-precision copy |
| `intercept` | float32 | logistic intercept |
| `n_pos`, `n_neg` | uint32 | samples used |
| `source` | string | e.g. `db+puzzle+textbook+contrastive`, `supervised_sequences` |
| `sample_cap` | uint16 | 2500 |
| `val_auroc`, `val_ap`, `search_delta` | float32 | held-out metrics |
| `decode_delta` | float32 | optional decoder-steering metric |
| `checkpoint` | string | checkpoint path/name |
| `dim` | uint16 | 64 |
| `schema_version` | uint16 | start at 1 |
| `created_at` | string | ISO timestamp |

- Scalar index on `code`/`vector_id`; no ANN index needed (small table).
- Store a `manifest.json` with schema version, model hash, dimension, dtype,
  row count, build command, and source-data versions.

### 6.2 Transfer to existing DB
- Provide an importer/exporter CLI and library helper:
  - copy/create `steering_vectors` table in the target DB root
    (`../chessdata/position-db-*/db`) without modifying `positions`/`games`;
  - verify schema compatibility (`fixed_size_list<float16>[64]`, same
    checkpoint/dim) and atomic replace/versioning;
  - optionally export/import the Parquet snapshot.
- Use the same 64-d normalization convention so `q' = normalize(q + λ v)`
  works against existing position vectors unchanged.

## 7. Implementation stages and tests

1. **Catalogue/descriptions**
   - Generate codes/names/families/descriptions; produce draft review file;
     stop for user review of 10 random samples; finalize.
2. **Sampling utilities**
   - DB/puzzle stratified samplers, textbook generator registry, hard-negative
     miner, dedup, held-out split, cache writers.
   - BDD tests for sampling balance/dedup/stratification, textbook verification,
     and no train/val leakage.
3. **Logistic fitting + evaluation**
   - Shared fit/eval functions, metrics JSON, paired representation comparison
     for themes.
   - BDD tests for coefficient orientation, normalization, intercept, metrics
     shape, deterministic seeds.
4. **Embedding extraction for supervised themes**
   - CPU batch extraction for `whole_sequence` and `single_position`; cache;
     resume/verify against puzzle ids.
5. **Vector DB writer/reader/importer**
   - LanceDB table creation, manifest, standalone path, existing-DB copy,
     Parquet snapshot, `steer(q, v, λ)` helper.
   - BDD tests for schema, roundtrip, row count, transfer idempotence, and
     steering math.
6. **Build run + evaluation report**
   - Generate all vectors, run held-out metrics and ablations, write experiment
     doc `docs/experiments/steering_vectors_<date>.md` and update README.
7. **Integration opportunities (follow-up)**
   - Add steering controls to `position_search` and embedding demos; CLI
     `--steer code=λ`; multi-vector composition; concept erasure; continuous
     board-property vectors; game-window/metadata steering; hard-negative
     mining.

## 8. Opportunities beyond motif/theme retrieval

- **Search UI / CLI steering:** query steering with one or multiple vectors,
  positive/negative weights, and result explanations.
- **Concept composition / erasure:** `+fork −pin`, searching for structural
  analogues without a motif, residualized / orthogonalized motif vectors.
- **Continuous board properties:** material balance, phase/piece count,
  king safety, pawn structure, mobility, space, castling as high-vs-low
  logistic vectors.
- **Game windows and metadata:** opening/ECO family, game phase, result,
  rating/style axes derived from `game_windows` and games metadata.
- **Training augmentation / hard-negative mining:** use vectors to construct
  controlled hard negatives and evaluate contrastive training data.
- **Diagnostics:** measure shared-subspace alignment between motif vectors,
  label-specific vs general tactical axes, and retrieval sensitivity to λ.

## 9. Risks and mitigations

| risk | mitigation |
|---|---|
| Motif vectors not orthogonal (e.g. fork/pin cosine ~0.92) | store cross-cosine diagnostics; offer residualized variants; evaluate multi-vector composition |
| DB distribution bias (opening-prefix cut, phase material skew) | stratify by phase/material/ELO/year; match negatives; evaluate cross-source transfer |
| Textbook distribution mismatch | validate textbook-only vs blended on held-out real boards; require verified generators; cap textbook share |
| Rare motifs lack 2500 positives | use all available; combine sources/textbook; record `k_effective` and skip if below minimum |
| Sequence embedding compute cost on CPU | sort by length, batch, cache; shared candidate pool; resumable extraction |
| Theme label is sequence-level, single-position weaker | store both representations; use whole sequence as primary; record metrics for both |
| Existing DB schema conflict | versioned manifest, fixed fp16[64] vector schema, importer test, never mutate `positions`/`games` |
| Description inaccuracies / jargon | STE100 drafting, 1500-player readability, 10-sample user review before bulk fill |

## 10. Open review gate

Before bulk finalization:

1. User reviews **10 random sample descriptions** (mix of board motifs and
   themes).
2. After the first vector build, user reviews the evaluation table (held-out
   AUROC/AP, search steering delta, source ablations) and confirms whether to
   keep any validation-rejected variants.
