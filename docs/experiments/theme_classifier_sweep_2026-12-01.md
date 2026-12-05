# Puzzle-theme classifiers on the 8:4 autoencoder

- **Status:** complete — 73-theme flat sweep, 24-child mate hierarchy, and
  prior-calibration correction all finished (2026-12-01 → 2026-12-05)
- **Checkpoint:** `run_ae_d512l8d4_nodca_100k/best_step86000.pt`
  (26.44 M parameters, 8 encoder + 4 decoder blocks, 512 wide, 256-d latent)
- **Corpus:** all 73 Lichess puzzle themes in `data/processed/puzzles`
  (6,157,341 puzzles / critical positions)
- **Artifacts:**
  `hf://buckets/patrickfrank1/chesspos-checkpoints/downstream/ae8x4_themes_15ep_dropout01/`,
  `…/ae8x4_mate_hierarchy/`, `…/ae8x4_mate_hierarchy_full/`,
  `…/ae8x4_mate_hierarchy_comparison/`

## Question

The 8:4 autoencoder's sacrifice classifier reaches **PR-AUC 0.5694 /
AUROC 0.8990** when it is trained on the critical position (`packed[0]`) with
the published recipe. Does that recipe generalise to every puzzle theme, how do
the themes rank against each other, and can a hierarchy improve the rare mate
subtypes?

## Protocol

Every theme gets its own independent binary classifier. The encoder,
bottleneck and head are fully fine-tuned from the same checkpoint; no weights
are shared between themes.

| Setting | Value |
|---|---|
| Input | one position per puzzle: the critical position where the solver must move (`packed[0]`, i.e. `segments[0]`) |
| Packing | `CLS + 67-token segment + SEP` (68 tokens) |
| Loss | BCE on the 50/50 training plan |
| Dropout | 0.1 in the classification head |
| Sampling | **every positive once per epoch**, plus an equal number of negatives drawn from a rolling permutation of the negative pool |
| Epochs | up to 15, with early stopping after 2 epochs without a validation PR-AUC improvement |
| Optimiser | AdamW, encoder LR `1e-5`, head LR `1e-3`, weight decay 0.01, grad clip 1.0 |
| Fine-tuning | every encoder parameter (`--feature full --unfreeze-all`) |
| Ordering | themes trained rarest first, largest last |
| Batch | 256 |
| Precision | bf16 autocast + FlashAttention varlen |
| Compile | `torch.compile(dynamic=True)` |
| Split | hash-based 90/10 puzzle split (`sha1(puzzle_id)`), identical for every theme |
| Validation | one critical position per held-out puzzle (616,181 samples), natural prevalence |
| Metrics | PR-AUC (primary), AUROC, F1/precision/recall/accuracy at the validation-optimal threshold, ECE and Brier score |

### Why this sampling differs from the published sacrifice run

The published sacrifice run fixed the negative side (5.12 M negatives) and
sampled positives with replacement to match, so one epoch was 10.24 M samples
and each positive was seen roughly 12 times. This sweep instead fixes the
positive side: each epoch exposes every positive once and draws an equal number
of rolling negatives.

For the largest classes the final 15-epoch budget is comparable to the
published run (e.g. `sacrifice`: ≈13.9 M samples vs 10.24 M), so the final
numbers are directly comparable. For the rarest classes the budget is much
smaller, which is the price of fitting 73 independent models on one GPU.

### Epoch and batch selection

A 10-epoch study on five themes showed that the metrics were still improving at
epoch 10, so the final run was extended to **up to 15 epochs** with dropout 0.1
and early stopping. The study was stopped after `sacrifice` (10 epochs, PR-AUC
0.5598 / AUROC 0.8964) and `fork` (8 epochs before the stop, PR-AUC 0.6777 /
AUROC 0.9031); the remaining themes were started later with the final recipe.

A separate batch-size A/B compared batch **256** and batch **64** on
`smotheredMate` and `backRankMate`, 5 epochs each, both with dropout 0.1 and the
same validation plan:

| theme | batch 256 best PR-AUC | batch 64 best PR-AUC |
|---|---:|---:|
| backRankMate | **0.8947** | 0.8801 |
| smotheredMate | **0.8022** | 0.7859 |
| mean | **0.8484** | 0.8330 |

Batch 256 won on both themes and on the mean, with AUROC essentially tied
(0.99780 vs 0.99788). The full sweep therefore uses batch 256.

The full sweep orders themes by ascending positive count, so the cheap rare
classes finish first and the large ones (`endgame`, `short`, `middlegame`) run
last. Early stopping uses patience 2 on validation PR-AUC, and `best.pt` is the
best validation checkpoint regardless of when training stops.

## Results: flat sweep

**73 / 73 themes trained and evaluated, 0 failures.**

| metric | all 73 | excluding `endgame` + `middlegame` |
|---|---:|---:|
| mean PR-AUC | 0.4643 | 0.4492 |
| median PR-AUC | 0.4661 | 0.4399 |
| mean AUROC | 0.9327 | 0.9308 |
| median AUROC | 0.9700 | 0.9692 |
| median F1 | 0.4737 | 0.4648 |
| median PR-AUC / prevalence | 20.4× | — |
| themes with AUROC ≥ 0.99 | 20 | — |
| themes with AUROC ≥ 0.95 | 42 | — |
| themes with AUROC < 0.80 | 7 | — |

PR-AUC is **not directly comparable across themes** because prevalence ranges
from 0.017 % to 50 %. AUROC and the PR-AUC/prevalence lift are the fair
cross-theme summaries; absolute PR-AUC answers "how useful is the top of the
ranking for this theme" and is naturally low for rare themes.

### Selected themes

| theme | prevalence | PR-AUC | PR-AUC / prev | AUROC | raw ECE |
|---|---:|---:|---:|---:|---:|
| endgame | 50.28 % | 1.0000 | 2.0× | 1.0000 | 0.0000 |
| middlegame | 44.98 % | 1.0000 | 2.2× | 1.0000 | 0.0003 |
| queenEndgame | 1.162 % | 0.9864 | 84.9× | 0.9999 | 0.0004 |
| rookEndgame | 5.362 % | 0.9860 | 18.4× | 0.9996 | 0.0018 |
| pawnEndgame | 3.716 % | 0.9838 | 26.5× | 0.9997 | 0.0006 |
| opening | 4.740 % | 0.9651 | 20.4× | 0.9987 | 0.0115 |
| mate | 31.82 % | 0.9530 | 3.0× | 0.9797 | 0.0377 |
| backRankMate | 3.416 % | 0.9319 | 27.3× | 0.9978 | 0.0224 |
| mateIn1 | 14.74 % | 0.9180 | 6.2× | 0.9850 | 0.0741 |
| smotheredMate | 0.389 % | 0.8092 | 208× | 0.9990 | 0.0233 |
| fork | 12.74 % | 0.7098 | 5.6× | 0.9160 | 0.1654 |
| sacrifice | 7.496 % | 0.5845 | 7.8× | 0.9030 | 0.1889 |
| arabianMate | 0.130 % | 0.5081 | 391× | 0.9983 | 0.0213 |
| bodenMate | 0.064 % | 0.3111 | 483× | 0.9972 | 0.0244 |
| doubleBishopMate | 0.053 % | 0.3086 | 583× | 0.9974 | 0.0336 |
| superGM | 0.054 % | 0.0016 | 2.9× | 0.7204 | 0.4073 |

The full 73-row table is in
`data/eval/theme_finetune_15ep_dropout01/summary/summary.md` and in the bucket
`…/ae8x4_themes_15ep_dropout01/summary/`.

### What the model can and cannot see

Three groups behave very differently:

1. **Position structure and game phase — easy.** `endgame`, `middlegame`,
   `opening`, and the endgame-material subtypes reach AUROC ≥ 0.986. The
   encoder already knows what phase a position is in.
2. **Tactical motifs — moderate.** `fork` (0.7098 / 0.9160), `hangingPiece`
   (0.6100 / 0.9692), `discoveredAttack` (0.5946 / 0.9325), `sacrifice`
   (0.5845 / 0.9030), `pin` (0.5459 / 0.9128), `skewer` (0.4963 / 0.9381).
   AUROC is high because the model ranks these well, but the absolute precision
   at the top is limited by prevalence.
3. **Rating / quality / coarse length — hard or impossible.**
   `superGM` (0.0016 / 0.7204), `masterVsMaster` (0.0304 / 0.7203), `equality`
   (0.0086 / 0.7688), `master` (0.2958 / 0.7296), `long` (0.4661 / 0.7176),
   `veryLong` (0.2318 / 0.7463), `short` (0.7927 / 0.7884). These labels depend
   on the players, the result, or the exact game length, not just the board.
   A board-only encoder should not be able to recover them, and it does not.

The rare mate subtypes are the interesting middle case: AUROC is often ≥ 0.997,
so the ranking is nearly perfect, yet PR-AUC is only 0.31–0.51 because there are
so few positives. This motivated the hierarchy.

## Calibration

### Root cause

The classifiers are trained on a 50/50 positive/negative plan but evaluated at
the natural prevalence (0.017 %–50 %). A model that is perfectly calibrated on
the training plan is systematically shifted toward 0.5 on the validation
distribution. The effect is largest for themes whose natural prevalence is far
from 0.5: `superGM` raw ECE 0.4073, `masterVsMaster` 0.3876, `equality` 0.3511,
`mateIn5` 0.3263, `veryLong` 0.3155.

### Fix

The correction is a single logit shift from the training prior to the target
prior:

```text
logit(p_corr) = logit(p_raw)
                + log(target_prevalence / (1 - target_prevalence))
                - log(training_prevalence / (1 - training_prevalence))
```

with `training_prevalence = 0.5` and `target_prevalence` estimated on the
validation split. It is monotone, so PR-AUC and AUROC are unchanged; only the
probabilities and the F1-optimal threshold move. No retraining is needed.

`scripts/analysis/recalibrate_scores.py` writes
`calibration_prior.{json,csv,png}`, `calibration_prior_quantile.*` and
`calibration_compare.png` next to the raw calibration artifacts.

### Effect

On all 73 themes:

| metric | raw | prior-corrected |
|---|---:|---:|
| ECE mean | 0.1312 | **0.0036** |
| ECE median | 0.0978 | **0.0009** |
| ECE max | 0.4073 | **0.0275** |
| Brier mean | 0.0849 | **0.0220** |
| Brier median | 0.0689 | **0.0059** |
| Brier max | 0.2132 | **0.1858** |

ECE improves on **70 of 73** themes, usually by two orders of magnitude. Group
medians show where the gain comes from:

| prevalence group | n | raw ECE | corrected ECE |
|---|---:|---:|---:|
| ≥ 10 % | 12 | 0.0750 | 0.0144 |
| 1–10 % | 30 | 0.1383 | 0.0019 |
| 0.1–1 % | 21 | 0.0960 | 0.0006 |
| < 0.1 % | 10 | 0.1124 | 0.0001 |

The three themes that do not improve are `endgame` (already at 0),
`middlegame` (0.0003 → 0.0005) and `short` (0.0273 → 0.0274). These have
prevalence near the 50 % training prior, so the shift is almost the identity;
their residual ECE is genuine model shape error, not a prior shift. The same
effect explains why the mean Brier score improves less than ECE: the
high-prevalence themes (`short`, `long`, `crushing`, `advantage`) keep a large
irreducible Brier term. Brier improves much more for the 61 themes below 10 %
(median 0.0688 → 0.0033).

It does **not** improve discrimination: `superGM` becomes well calibrated and
still has PR-AUC 0.0016. Calibration and signal are separate properties.
Quantile-bin calibration is similar to uniform-bin calibration in these runs
(corrected ECE median 0.0009 in both cases).

## Mate hierarchy

### Design

The flat `mate` model is reused as the parent. Each of the 24 named mate
subtypes is then trained as a child on `mate == 1` puzzles only, with the other
mate puzzles as negatives, initialised from the parent encoder. The deployment
score is

```text
P(subtype) = P(mate) × P(subtype | mate)
```

Children use the same recipe (15 epochs, batch 256, dropout 0.1, early stopping
2, full fine-tune). The conditional evaluation uses the mate-only validation
set; the end-to-end evaluation uses the full 616k validation set.

### Results

Parent `mate`: **PR-AUC 0.9530 / AUROC 0.9797**.

Across the 24 children:

| metric | hierarchy | flat | delta |
|---|---:|---:|---:|
| mean full-validation PR-AUC | **0.5338** | 0.3440 | **+0.1898** |
| median full-validation PR-AUC | **0.5292** | 0.2713 | +0.2579 |
| mean mate-only conditional PR-AUC | **0.5624** | 0.4161 | **+0.1463** |
| mean full-validation AUROC | **0.9853** | 0.9710 | +0.0143 |

All 24 children improved on full-validation PR-AUC and AUROC, and all 24 also
improved on the mate-only conditional metric. The gain is therefore not just the
parent gate: the children genuinely separate mate-vs-mate better.

Selected children:

| child | flat PR-AUC | hierarchy PR-AUC | gain | flat AUROC | hierarchy AUROC |
|---|---:|---:|---:|---:|---:|
| bodenMate | 0.3111 | **0.7139** | +0.4028 | 0.9972 | 0.9996 |
| doubleBishopMate | 0.3086 | **0.7097** | +0.4011 | 0.9974 | 0.9995 |
| anastasiaMate | 0.4695 | **0.7902** | +0.3206 | 0.9977 | 0.9993 |
| arabianMate | 0.5081 | **0.8026** | +0.2944 | 0.9983 | 0.9987 |
| hookMate | 0.3532 | **0.6379** | +0.2847 | 0.9954 | 0.9968 |
| dovetailMate | 0.0232 | **0.2577** | +0.2346 | 0.9500 | 0.9833 |
| mateIn3 | 0.4679 | **0.6385** | +0.1707 | 0.9244 | 0.9562 |
| smotheredMate | 0.8092 | **0.9728** | +0.1636 | 0.9990 | 0.9998 |
| mateIn2 | 0.8115 | **0.8889** | +0.0774 | 0.9583 | 0.9766 |
| backRankMate | 0.9319 | **0.9803** | +0.0484 | 0.9978 | 0.9993 |
| mateIn1 | 0.9180 | **0.9565** | +0.0385 | 0.9850 | 0.9922 |

End-to-end calibration is good overall (mean ECE **0.0034**, median **0.0007**),
but `mateIn2` (0.0285 vs 0.0146 flat) and `mateIn3` (0.0117 vs 0.0020 flat) are
slightly worse than their flat calibrated counterparts. A product-level
temperature/Platt fit on the end-to-end score would close that gap if exact
probabilities for those two are required.

## What worked

1. **One critical position per puzzle.** It is the right input for a per-puzzle
   label and is much cheaper than packed windows.
2. **Full fine-tuning from `best_step86000.pt`.** Frozen and last-block probes
   were clearly weaker in the earlier downstream experiments; full fine-tuning
   is the lever.
3. **Balanced single-position sampling.** Every positive once per epoch plus
   rolling negatives is tractable and strong: final `sacrifice` reached
   **0.5845 / 0.9030**, slightly above the published fixed-negative
   **0.5694 / 0.8990** at a comparable sample budget.
4. **Batch 256.** Better than 64 on both A/B themes.
5. **15 epochs with early stopping on PR-AUC.** The 10-epoch study was still
   improving; the extra epochs lifted `sacrifice` from 0.5598 to 0.5845.
6. **bf16 + `torch.compile` + FlashAttention varlen** on a 16 GB RTX A4000. The
   whole 73-theme sweep fits on one small GPU.
7. **Prior correction for calibration.** It fixes the 50/50-to-natural shift
   almost exactly, with no retraining and no change to ranking.
8. **Parent → child hierarchy for mate.** Hard negatives plus parent
   initialisation help every subtype, and the biggest gains go to the rarest
   ones.

## What did not work, or needs care

1. **Batch 64.** Slightly worse on both A/B themes (mean best PR-AUC 0.8330 vs
   0.8484).
2. **Stopping at 10 epochs.** The metrics were still climbing; the final recipe
   uses 15.
3. **Raw 50/50 probabilities as deployment probabilities.** They are badly
   calibrated (ECE up to 0.41). Always apply the prior shift before quoting a
   probability.
4. **Reading absolute PR-AUC across themes.** Prevalence varies by three orders
   of magnitude. Use AUROC and lift for cross-theme ranking.
5. **Expecting board-only labels to be recoverable.** `master`, `masterVsMaster`,
   `superGM`, `equality`, `short`, `long`, `veryLong` are player/result/length
   labels; low AUROC there is expected, not a bug.
6. **Rare-theme top-of-ranking precision.** AUROC can be 0.997 while PR-AUC is
   0.31 because there are only 326–800 positives. The hierarchy helps, but the
   absolute ceiling is set by prevalence.
7. **One seed per theme.** The sweep has no seed-variance estimate. The batch
   A/B and the hierarchy comparison are the only repeated measurements.
8. **Validation-selected checkpoints.** `best.pt` and the early-stopping
   patience both use the same validation PR-AUC that is reported, so the
   numbers are mildly optimistic. A separate test split would be cleaner.
9. **73 independent binary models.** There is no joint multi-label model, so
   probabilities do not sum to one and correlations between themes are ignored.
10. **Hierarchy only for mate.** Other natural parent/child structures
    (endgame subtypes, tactical motifs, attack themes) were not explored.

## Artifacts

For every flat theme, `<root>/<theme>/` contains:

- `train.log` — full training log (per-step loss and per-epoch metrics)
- `best.pt`, `last.pt` — fine-tuned checkpoints
- `metrics.json` — validation metrics, prevalence, sample counts
- `scores.npz` — per-sample validation probabilities and labels
- `curves.png` — combined PR and ROC figure
- `pr_curve.png`, `auroc_curve.png` — standalone curves
- `calibration.png`, `calibration.csv`, `calibration.json` — reliability curve, bins, ECE and Brier score
- `calibration_prior.*`, `calibration_prior_quantile.*`, `calibration_compare.png` — prior-corrected calibration
- `analysis.csv` — union of false positives, false negatives and the hardest 10 % (closest to 0.5)
- `false_positives.csv`, `false_negatives.csv`, `hardest_10pct.csv` — the three subsets separately
- `eval.log`, `sync.log`

The aggregate `summary/` directory contains `summary.csv`, `summary.md`,
`summary.json`, `summary_pr_auc.png`, `summary_auroc.png`, and
`summary_scatter.png`.

Hierarchy artifacts add `data/models/mate_hierarchy/{parent,<child>}/` (mate-only
training), `data/models/mate_hierarchy_full/<child>/` (full-validation scores)
and `data/models/mate_hierarchy_comparison/` (end-to-end CSV/MD/JSON and the
PR-AUC comparison plot).

## Reproduction

Flat sweep:

```bash
BATCH_SIZE=256 bash scripts/run_full_sweep.sh
```

Mate hierarchy:

```bash
bash scripts/run_mate_hierarchy.sh
bash scripts/run_mate_hierarchy_full_eval.sh
PYTHONPATH=. python3 scripts/analysis/combine_mate_hierarchy.py \
  --flat-dir data/models/theme_finetune_15ep_dropout01 \
  --hierarchy-dir data/models/mate_hierarchy \
  --full-eval-dir data/models/mate_hierarchy_full \
  --output-dir data/models/mate_hierarchy_comparison
```

Calibration:

```bash
PYTHONPATH=. python3 scripts/analysis/recalibrate_scores.py \
  --root data/models/theme_finetune_15ep_dropout01
```

## Figures

![Flat sweep PR-AUC by theme](figures/theme_sweep_pr_auc.png)

![Flat sweep AUROC by theme](figures/theme_sweep_auroc.png)

![PR-AUC vs prevalence](figures/theme_sweep_scatter.png)

![superGM raw vs prior-corrected calibration](figures/calibration_superGM.png)

![mateIn2 raw vs prior-corrected calibration](figures/calibration_mateIn2.png)

![Mate hierarchy child PR-AUC](figures/mate_hierarchy_pr_auc.png)

![Mate hierarchy vs flat classifiers](figures/mate_hierarchy_comparison.png)

## Next

1. Apply a final product-level calibration to `mateIn2` / `mateIn3` if exact
   end-to-end probabilities are needed.
2. Test the prototype / nearest-neighbour classifier plan in
   `embedding_prototype_nn_2026-12-05.md`: how far can mean critical-position
   embeddings get without a trained head?
3. If the prototype approach works, use it as a cheap first-stage retriever and
   keep the fine-tuned heads as the re-ranker.
