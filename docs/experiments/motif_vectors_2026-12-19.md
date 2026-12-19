# Motif concept vectors: methods, search steering, decoding steering

- **Status:** completed — 149-motif comparison + synthetic/corrupted pilot
- **Date:** 2026-12-19
- **Checkpoint:** `data/models/foundation_64d_allmotifs/best_step16000.pt`
- **Data:** cached 14,999 critical puzzle positions; 11,996 train / 3,003 val
- **Scripts:**
  - [`scripts/analysis/motif_vectors.py`](../../scripts/analysis/motif_vectors.py)
  - [`scripts/analysis/motif_vector_synthetics.py`](../../scripts/analysis/motif_vector_synthetics.py)
- **Artifacts:** `data/eval/motif_vectors/{vectors.npz,report.json,search_enrichment.npz,decode_enrichment.npz,synthetics_report.json}`

## 1. Question

Can we extract a usable vector for each tactical and strategic motif, which
methods produce the best vectors, and are they strong enough to steer
*position search* and *position decoding*?

## 2. Setup

- **Motifs:** 149 presence motifs from the reference motif catalogue with
  ≥100 positive and ≥100 negative training boards: **58 binary**, **90 count**,
  **1 ordinal**, spanning MAT, KIN, PAW, ACT, LIN, TAC, SPA, STA, END.
  Numeric/categorical/always-on/rare motifs were excluded.
- **Embeddings:** L2-normalized 64-d bottleneck vectors (raw norm is a tight
  shell, so normalized and raw linear directions are nearly identical).
- **Methods compared (all 149 motifs):**
  1. `positive_mean` — normalized mean of positive embeddings
  2. `mean_difference` — mean(pos) − mean(neg)
  3. `global_difference` — mean(pos) − mean(all); on unit embeddings this is
     collinear with `mean_difference` (identical rankings)
  4. `paired_nearest_negative` — mean of `pos − nearest non-motif board`
     (sampled 256 positives / 2,048 negatives)
  5. `cross_motif_difference` — positive centroid minus its nearest other-motif
     centroid
  6. `whitened_difference` — covariance-whitened mean difference
     (LDA-style, shrinkage 1e-2·trace/d)
  7. `logistic` — logistic-regression direction
- **Search steering:** add ±1.0·v to 12 non-motif validation boards on the
  unit sphere, search a fixed 2,500-position labelled pool, measure motif
  presence in top-20 neighbours; compare diagonal (target motif) vs
  off-diagonal (all other motifs).
- **Decoder steering:** on 10 representative motifs (5 tactical, 5 strategic),
  steer 12 non-motif validation boards on the unit sphere at fixed base norm,
  decode with the autoencoder decoder, and measure decoded motif presence and
  board validity vs the matched unsteered baseline.

## 3. Classification results (held-out 3,003 boards)

| method | mean AUROC | median AUROC | mean AP | motifs AUROC > 0.8 |
|---|---:|---:|---:|---:|
| `positive_mean` | 0.565 | 0.550 | 0.544 | 11 / 149 |
| `mean_difference` | 0.814 | 0.822 | 0.689 | 94 / 149 |
| `global_difference` | 0.814 | 0.822 | 0.689 | 94 / 149 |
| `paired_nearest_negative` | 0.774 | 0.795 | 0.654 | 74 / 149 |
| `cross_motif_difference` | 0.639 | 0.655 | 0.586 | 32 / 149 |
| `whitened_difference` | 0.856 | 0.874 | 0.737 | 107 / 149 |
| `logistic` | **0.858** | **0.879** | **0.740** | **108 / 149** |

- `logistic` and `whitened_difference` are best; `mean_difference` is a very
  strong simple baseline. `positive_mean` (a point, not a contrast) is weak.
- `cross_motif_difference` (subtracting the nearest other-motif centroid) is
  poor — because motif centroids are highly aligned, this subtracts too much
  shared tactical structure.
- Example high-scoring motifs: material/piece counts (`MAT-13`, `MAT-14`,
  `MAT-17`, `SPA-12`, `MAT-07`, `END-05`) often AUROC **0.95–1.00**.
  Weakest motifs are relational/tactical (`KIN-01/02 king_attacked`,
  `TAC-21 exchange_available`, `LIN-09 weak_colour_complex`, etc.) around
  AUROC 0.60–0.65.

## 4. Search steering

Baseline top-20 target fraction at `lambda = 0` is **0.349** (pool prevalence
weighted across motifs). Results are averages across all 149 motifs.

| method | diag +1.0 | diag delta +1 | diag −1.0 | off-diag delta +1 | specificity delta | motifs with positive delta |
|---|---:|---:|---:|---:|---:|---:|
| `positive_mean` | 0.443 | +0.094 | 0.301 | −0.012 | +0.106 | 120 / 149 |
| `mean_difference` | **0.748** | **+0.399** | 0.118 | +0.022 | **+0.377** | 148 / 149 |
| `global_difference` | **0.748** | **+0.399** | 0.118 | +0.022 | +0.377 | 148 / 149 |
| `paired_nearest_negative` | 0.690 | +0.342 | 0.166 | +0.065 | +0.277 | 145 / 149 |
| `cross_motif_difference` | 0.561 | +0.212 | 0.263 | +0.001 | +0.211 | 121 / 149 |
| `whitened_difference` | 0.726 | +0.378 | 0.136 | +0.036 | +0.342 | **149 / 149** |
| `logistic` | 0.748 | +0.399 | 0.123 | +0.036 | +0.364 | **149 / 149** |

**Search steering works very well.** With mean-difference/logistic vectors,
top-20 target-motif neighbour purity rises from 0.349 to **0.748** (+0.399)
while other motifs change by only +0.02–0.04; 148–149 of 149 motifs improve.
The opposite sign drops target purity to ~0.12. Even `positive_mean` helps a
little (+0.094), but contrastive directions are far stronger.

## 5. Decoder steering (10 representative motifs)

Matched baseline: mean decoded target-motif rate varies per motif; average
baseline board validity is **0.650**.

| method | target delta +1.0 | valid rate at +1.0 | valid delta |
|---|---:|---:|---:|
| `positive_mean` | +0.017 | 0.183 | −0.467 |
| `mean_difference` | +0.217 | 0.425 | −0.225 |
| `global_difference` | +0.217 | 0.425 | −0.225 |
| `paired_nearest_negative` | **+0.308** | 0.425 | −0.225 |
| `cross_motif_difference` | +0.200 | 0.408 | −0.242 |
| `whitened_difference` | +0.142 | 0.283 | −0.367 |
| `logistic` | +0.225 | 0.392 | −0.258 |

Per-motif behaviour is strongly split:

- **Structural/state motifs steer very well:**
  `MAT-06 bishop_pair` mean-diff +1.0 gives **+1.00** target rate (paired
  +0.92, logistic +0.50); `KIN-15 king_castled` mean-diff +0.92 (logistic
  +1.00, paired +0.92, valid up to 1.00); `ACT-09 knight_outpost` +0.17;
  `LIN-18 pins` +0.25; `END-05 rook_endgame` paired +0.25, cross-motif +0.50.
- **Tactical/motif patterns barely steer:**
  `TAC-14 forks` +0.08 at best; `LIN-24 discovered_check_potential` +0.08;
  `KIN-01 king_attacked` 0; `ACT-14 knight_fork` 0.
- Validity drops sharply for every method (0.65 → 0.28–0.43 at full strength;
  `positive_mean` collapses to 0.18). Steering is a nudge, not a validated
  board-generation operator. `paired_nearest_negative` is the best decoder
  steerer on average (+0.308) despite slightly weaker classification than
  logistic.

## 6. Synthetic textbook and corrupted-position methods (pilot)

On five representative motifs (`TAC-14 forks`, `ACT-14 knight_fork`,
`LIN-18 pins`, `MAT-06 bishop_pair`, `PAW-02 isolated_pawn`), we also built:

- **Textbook positions:** 160 generated positive/negative board pairs verified
  with the reference motif extractor, then mean-difference and positive-mean
  vectors.
- **Corrupted positions:** 120 real positive training boards per motif were
  minimally mutated (move/remove/replace a piece) until the motif disappeared
  while remaining valid; vector = mean(unit(pos) − unit(corrupt)). 68–119/120
  valid corrupted pairs per motif.

| motif | data mean-diff AUROC / search +1 | data logistic AUROC / search +1 | textbook AUROC / search +1 | corrupted AUROC / search +1 |
|---|---:|---:|---:|---:|
| `TAC-14` forks | 0.710 / 0.409 | 0.744 / 0.319 | 0.533 / 0.188 | 0.650 / 0.156 |
| `ACT-14` knight_fork | 0.774 / 0.113 | 0.836 / 0.087 | 0.583 / 0.037 | 0.773 / 0.056 |
| `LIN-18` pins | 0.748 / 0.775 | 0.767 / 0.800 | 0.515 / 0.394 | 0.699 / 0.569 |
| `MAT-06` bishop_pair | 0.947 / 0.928 | 0.983 / 0.844 | 0.710 / 0.447 | 0.886 / 0.669 |
| `PAW-02` isolated_pawn | 0.760 / 0.944 | 0.828 / 0.966 | 0.639 / 0.891 | 0.465 / 0.700 |

Decoder highlights for synthetic methods:

- `PAW-02` textbook vector is surprisingly effective: **+0.667 decoded target
  rate with 0.92 validity** (better than data-derived methods' +0.08–0.25 with
  low validity).
- `MAT-06` textbook vector +0.25 / 0.42 valid, corrupted +0.25; data-derived
  mean-diff reaches +1.00 but at 0.42 validity.
- Tactical textbook and corrupted vectors do not fix decoding (forks/pins
  around 0 delta) and transfer weakly to real boards.

**Method verdict for synthetic approaches:**
- Textbook positions are useful for simple **structural** motifs (bishop pair,
  isolated pawn, maybe castling) and can even decode better than noisy data
  vectors; they fail badly for **relational tactical** motifs where minimal
  synthetic boards omit realistic context.
- Corrupted-counterfactual pairs work as a data-derived local contrast
  (best on bishop pair/knight fork/pins among the synthetic options) but are
  weaker than direct contrastive/logistic vectors and fail for isolated pawns.
- `textbook_positive_mean` is useless (AUROC 0.28–0.70, search collapse).

## 7. Conclusions and recommendation

1. **Extraction is possible for every datapoint-supported motif.** We built
   vectors for all 149 presence motifs (`vectors.npz`) with 7 methods.
2. **Best method overall: logistic or whitened mean-difference** for
   classification (mean AUROC 0.86 / AP 0.74); **mean-difference** is almost as
   good, much simpler, and best/tied for search steering.
3. **For steering position search:** contrastive data vectors are high quality.
   `mean_difference` / `logistic` at λ=+1 roughly **double top-20 target-motif
   purity** (0.349 → 0.748) with little cross-motif leakage and improve
   148–149 / 149 motifs. This is the clear success mode.
4. **For steering decoding:** works well for **structural/state motifs**
   (bishop pair, castling, knight outpost, endgame phase, pins) with
   `mean_difference` or `paired_nearest_negative`, reaching +0.3 to +1.0 target
   rate; **weak for pure tactical motifs** (forks, discovered checks, king
   attacks) and validity drops from 65 % to 28–43 %. Decoding needs
   smaller magnitudes, norm/validity regularization, or a learned edit decoder
   before it can reliably generate motif boards.
5. **Do not use** positive mean prototypes or nearest-other-motif centroid
   subtraction; use contrastive data vectors. Textbook synthetic vectors are
   worth keeping for simple structural motifs (especially isolated pawn); for
   tactical motifs, curated real-data contrasts are better.

## 8. Sample-size scaling (2026-12-19 follow-up)

Question: how many labelled boards per motif do we need to derive a good
direction?

Protocol: for every motif draw `k` positives and `k` negatives from train
(balanced, capped at available class count), build directions with
`mean_difference`, `whitened_difference`, and `logistic`, and evaluate on the
held-out validation split. Three seeds are averaged. For a clean curve we also
restrict to the **81 motifs with ≥2,000 train positives and ≥2,000 negatives**
so the same motifs contribute at every `k`; all-149 capped curves look nearly
identical. Decoder steering uses 8 representative motifs × 12 bases × 3 seeds.

Script:
[`scripts/analysis/motif_vector_sample_scaling.py`](../../scripts/analysis/motif_vector_sample_scaling.py);
report: `data/eval/motif_vectors/sample_scaling_report.json`.

### Classification AUROC (fixed 81-motif subset)

| k per class | mean difference | whitened difference | logistic |
|---:|---:|---:|---:|
| 5 | 0.662 | 0.650 | 0.661 |
| 10 | 0.697 | 0.675 | 0.697 |
| 20 | 0.731 | 0.675 | 0.733 |
| 50 | 0.761 | 0.715 | 0.771 |
| 100 | 0.780 | 0.780 | 0.797 |
| 250 | 0.794 | 0.820 | 0.823 |
| 500 | 0.799 | 0.836 | 0.836 |
| 1,000 | 0.803 | 0.845 | 0.844 |
| 2,000 | 0.805 | 0.850 | 0.850 |

AP follows the same curve: mean-difference `0.631 → 0.759` and logistic
`0.631 → 0.808` over `k = 5 → 2,000`; whitened starts lower (`0.622`) and
converges to `0.808` at high `k`.

### Search steering delta (top-20 target fraction, fixed 81-motif subset)

| k per class | mean difference | whitened difference | logistic |
|---:|---:|---:|---:|
| 5 | +0.267 | +0.238 | +0.266 |
| 10 | +0.312 | +0.269 | +0.311 |
| 20 | +0.360 | +0.248 | +0.357 |
| 50 | +0.413 | +0.276 | +0.410 |
| 100 | +0.438 | +0.361 | +0.437 |
| 250 | +0.463 | +0.410 | +0.461 |
| 500 | +0.470 | +0.432 | +0.472 |
| 1,000 | +0.473 | +0.444 | +0.474 |
| 2,000 | +0.477 | +0.451 | +0.474 |

### Decoder steering delta (8 representative motifs)

| k per class | mean difference | whitened difference | logistic |
|---:|---:|---:|---:|
| 5 | +0.264 | +0.215 | +0.254 |
| 10 | +0.326 | +0.285 | +0.295 |
| 20 | +0.257 | +0.274 | +0.264 |
| 50 | +0.278 | +0.257 | +0.274 |
| 100 | +0.299 | +0.240 | +0.313 |
| 250 | +0.278 | +0.229 | +0.319 |
| 500 | +0.288 | +0.236 | +0.330 |
| 1,000 | +0.299 | +0.226 | +0.379 |
| 2,000 | +0.285 | +0.254 | +0.344 |

### Scaling takeaways

1. **Mean difference is extremely sample-efficient.** With only **20
   positives + 20 negatives** per motif it reaches 90 % of its asymptotic
   AUROC (0.731 vs 0.805), and about **100 per class** reaches 95 % (0.780).
   Search steering reaches 90 % of its asymptote around **100 per class**
   (+0.438 vs +0.477) and 95 % around **250**.
2. **Logistic regression needs ~50–100 per class to beat mean difference**
   (AUROC 0.797 vs 0.780 at k=100; 0.823 vs 0.794 at k=250) and reaches 95 %
   at **250 per class**; its run-time is negligible at this scale, so use it
   once you have ≥100 examples per class, otherwise mean difference is just as
   good and simpler.
3. **Whitening is sample-hungry.** The 64-d covariance estimate is noisy below
   ~100 samples per class (AUROC 0.65–0.72 vs 0.66–0.76 for simple mean
   difference); it only overtakes mean difference around k≈100–250, reaches
   95 % of its asymptotic AUROC at **250** (AP at 250) and 95 % of search
   asymptote at **500**. Do **not** whiten when you have <100 examples/class.
4. **Diminishing returns after ~250–500 per class.** Beyond 500 samples per
   class AUROC/AP change by <1 point; search delta changes by ~0.01.
5. **Decoder steering is not sample-limited.** Mean-difference decode delta is
   already ~0.26–0.33 at k=10 and stays flat/noisy; logistic improves somewhat
   with more samples (~0.25→0.34) but the decoder bottleneck dominates. More
   labelled examples will not fix tactical decoding by themselves.

### 8.1 Textbook-sample scaling

Generated a fixed pool of 500 synthetic textbook pairs per motif for the five
pilot motifs (`TAC-14 forks`, `ACT-14 knight_fork`, `LIN-18 pins`,
`MAT-06 bishop_pair`, `PAW-02 isolated_pawn`) and subsampled `k` pairs to
derive textbook vectors (`scripts/analysis/textbook_sample_scaling.py`,
`textbook_scaling_report.json`).

Average over the 5 motifs (textbook mean-difference):

| k pairs | AUROC | AP | search delta | decode delta | valid rate |
|---:|---:|---:|---:|---:|---:|
| 5 | 0.530 | 0.383 | +0.041 | +0.008 | 0.333 |
| 10 | 0.544 | 0.393 | +0.040 | +0.183 | 0.300 |
| 20 | 0.550 | 0.398 | +0.058 | +0.083 | 0.375 |
| 50 | 0.568 | 0.422 | +0.072 | +0.158 | 0.417 |
| 100 | 0.570 | 0.422 | +0.089 | +0.117 | 0.383 |
| 250 | 0.584 | 0.433 | +0.117 | +0.133 | 0.442 |
| 500 | 0.598 | 0.438 | +0.118 | +0.175 | 0.425 |

Per-motif textbook AUROC (mean difference, `k=5 → 500`):

| motif | textbook scaling |
|---|---|
| `TAC-14 forks` | 0.519 → 0.538 (near chance) |
| `ACT-14 knight_fork` | 0.444 → 0.606 |
| `LIN-18 pins` | 0.509 → 0.501 (chance) |
| `MAT-06 bishop_pair` | 0.647 → **0.723** |
| `PAW-02 isolated_pawn` | 0.533 → **0.620** |

Textbook positive-mean is flat and useless (AUROC 0.398–0.400, negative search
delta, decode delta −0.025, 2–4 % valid). More textbook samples slowly improve
structural motifs (`MAT-06`, `PAW-02`) but cannot fix the tactical distribution
mismatch (`TAC-14`, `LIN-18` stay near chance); even 500 synthetic pairs are
well below data-derived vectors.

### 8.2 Supervised Lichess theme labels

Repeated the scaling on the 73 supervised puzzle-theme columns for the same
15k critical positions (`scripts/analysis/supervised_theme_sample_scaling.py`,
`supervised_theme_scaling_report.json`). **42 themes** have ≥100 positives and
≥100 negatives in train; only **7** have ≥2,000 per class (`advantage`,
`crushing`, `endgame`, `long`, `mate`, `middlegame`, `short`).

| k per class | mean-diff AUROC (42/7 fixed) | logistic AUROC (42/7 fixed) | whitened AUROC (42/7 fixed) | mean-diff search delta (42) |
|---:|---:|---:|---:|---:|
| 5 | 0.629 / 0.620 | 0.628 / 0.618 | 0.621 / 0.608 | +0.088 |
| 10 | 0.656 / 0.637 | 0.654 / 0.634 | 0.631 / 0.605 | +0.116 |
| 20 | 0.680 / 0.664 | 0.677 / 0.661 | 0.620 / 0.605 | +0.147 |
| 50 | 0.701 / 0.679 | 0.699 / 0.677 | 0.647 / 0.618 | +0.170 |
| 100 | 0.717 / 0.690 | 0.718 / 0.689 | 0.691 / 0.664 | +0.180 |
| 250 | 0.728 / 0.702 | 0.731 / 0.704 | 0.722 / 0.695 | +0.192 |
| 500 | 0.732 / 0.707 | 0.740 / 0.716 | 0.736 / 0.713 | +0.202 |
| 1,000 | 0.733 / 0.709 | 0.744 / 0.724 | 0.742 / 0.723 | +0.207 |
| 2,000 | 0.734 / 0.709 | 0.746 / 0.730 | 0.745 / 0.729 | +0.208 |

Scaling shape is the same — mean-difference strong with few samples, logistic
slightly better at ≥50–100, whitening catches up around 250–500 — but the
absolute quality is lower (AUROC ~0.73, AP ~0.26–0.31, search delta ~0.21 vs
~0.48 for board-level motifs). The Lichess theme labels are sequence-level and
often reflect the solution move rather than the critical board.

### 8.3 Supervised vs held-out reference motifs

Among the 149 reference motif catalogue entries, **140 are supervised** and
**9 are held-out** (`MAT-06`, `PAW-06`, `PAW-07`, `ACT-25`, `LIN-22`,
`TAC-17`, `SPA-02`, `STA-05`, `END-05`; the 10th held-out `KIN-30` did not pass
the ≥100 class-count filter). Full-vector held-out metrics are nearly
identical, so the scaling curves apply to both:

| reference split | n | mean-diff AUROC/AP | whitened AUROC/AP | logistic AUROC/AP |
|---|---:|---:|---:|---:|
| supervised | 140 | 0.814 / 0.690 | 0.856 / 0.736 | 0.858 / 0.739 |
| held-out | 9 | 0.809 / 0.670 | 0.856 / 0.749 | 0.856 / 0.750 |

## 9. Reproduce

```bash
PYTHONPATH=. uv run python scripts/analysis/motif_vectors.py \
  --output-dir data/eval/motif_vectors

PYTHONPATH=.:scripts/analysis uv run python scripts/analysis/motif_vector_synthetics.py \
  --n-synth 160 --corrupt-samples 120 \
  --output-dir data/eval/motif_vectors

PYTHONPATH=.:scripts/analysis uv run python scripts/analysis/motif_vector_sample_scaling.py \
  --output-dir data/eval/motif_vectors

PYTHONPATH=.:scripts/analysis uv run python scripts/analysis/textbook_sample_scaling.py \
  --output-dir data/eval/motif_vectors

PYTHONPATH=.:scripts/analysis uv run python scripts/analysis/supervised_theme_sample_scaling.py \
  --output-dir data/eval/motif_vectors
```
