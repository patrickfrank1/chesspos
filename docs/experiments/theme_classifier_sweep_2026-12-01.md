# Puzzle-theme classifier sweep on the 8:4 autoencoder

- **Status:** Batch-size A/B running; final 15-epoch fine-tune queued (started 2026-12-01)
- **Checkpoint:** `run_ae_d512l8d4_nodca_100k/best_step86000.pt`
  (26.44 M parameters, 8 encoder + 4 decoder blocks, 256-d latent)
- **Categories:** all 73 Lichess puzzle themes in
  `data/processed/puzzles` (6,157,341 puzzles)
- **Artifacts:** `hf://buckets/patrickfrank1/chesspos-checkpoints/downstream/ae8x4_themes/`

## Question

The 8:4 autoencoder's sacrifice classifier reaches **PR-AUC 0.5694 /
AUROC 0.8990** when it is trained on the critical position (`packed[0]`) with
the published recipe. Does that recipe generalise to every puzzle theme, and
how do the themes rank against each other?

## Protocol

Every theme gets its own independent binary classifier. The encoder,
bottleneck and head are fully fine-tuned from the same checkpoint; no weights
are shared between themes.

| Setting | Value |
|---|---|
| Input | one position per puzzle: `packed[0]`, the critical position where the solver must move |
| Packing | `CLS + 67-token segment + SEP` (68 tokens) |
| Loss | BCE on the 50/50 training plan |
| Dropout | 0.1 in the classification head |
| Sampling | **every positive once per epoch**, plus an equal number of negatives drawn from a rolling permutation of the negative pool |
| Epochs | up to 15, with early stopping after 2 epochs without a validation PR-AUC improvement |
| Optimiser | AdamW, encoder LR `1e-5`, head LR `1e-3`, weight decay 0.01, grad clip 1.0 |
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
positive side: each epoch exposes every positive once and draws an equal
number of rolling negatives. Three epochs therefore see each positive at most
three times, which keeps a 73-theme sweep tractable on one small GPU.

The trade-off is visible in the sacrifice pilot below: the lower-compute
protocol reaches **0.4894 / 0.8725**, below the published 0.5694 / 0.8990.
Numbers in this sweep are therefore internally comparable across themes but
are not directly comparable to the earlier sacrifice runs.

## Epoch and batch selection

A 10-epoch study on five themes showed that the metrics were still improving
at epoch 10, so the final run was extended to **up to 15 epochs** with dropout
0.1 and early stopping. The study was stopped after `sacrifice` (10 epochs,
PR-AUC **0.5644**, AUROC **0.8972**) and `fork` (8 epochs before the stop,
PR-AUC **0.6777**, AUROC **0.9031**); the remaining themes were started later
with the final recipe.

A separate batch-size A/B compares batch **256** and batch **64** on
`sacrifice`, 5 epochs each, both with dropout 0.1 and the same 200k validation
subset. The chosen batch is used for the full sweep.

The full sweep orders themes by ascending positive count, so the cheap rare
classes finish first and the large ones (`endgame`, `short`, `middlegame`)
run last. Early stopping uses patience 2 on validation PR-AUC, and `best.pt`
is the best validation checkpoint regardless of when training stops.

## Rare themes

All 73 themes are trained, including very rare ones. The smallest validation
sets have about 101 positive positions (`underPromotion`, 1,133 positives in
the corpus; `balestraMate`, 1,364). Their curves are saved, but AUROC/PR-AUC
for those themes carry wide confidence intervals and should be read as
directional.

## Sacrifice pilot

One pilot run of the exact sweep recipe on `sacrifice` (3 epochs):

| epoch | val PR-AUC | val AUROC | F1 |
|---:|---:|---:|---:|
| 1 | 0.4229 | 0.8437 | 0.416 |
| 2 | 0.4712 | 0.8649 | 0.450 |
| 3 | **0.4894** | **0.8725** | **0.462** |

Validation set: 616,181 critical positions, 46,186 positives (7.50 %). The
pilot establishes that the recipe trains stably with compile + FlashAttention
on a 16 GB RTX A4000.

## Artifacts

For every theme, `<root>/<theme>/` contains:

- `train.log` — full training log (per-step loss and per-epoch metrics)
- `best.pt`, `last.pt` — fine-tuned checkpoints
- `metrics.json` — validation metrics, prevalence, sample counts
- `scores.npz` — per-sample validation probabilities and labels
- `curves.png` — combined PR and ROC figure
- `pr_curve.png`, `auroc_curve.png` — standalone curves
- `calibration.png`, `calibration.csv`, `calibration.json` — reliability curve, bins, ECE and Brier score
- `analysis.csv` — union of false positives, false negatives and the hardest 10 % (closest to 0.5)
- `false_positives.csv`, `false_negatives.csv`, `hardest_10pct.csv` — the three subsets separately
- `eval.log`, `sync.log`

The aggregate `summary/` directory contains `summary.csv`, `summary.md`,
`summary.json`, `summary_pr_auc.png`, `summary_auroc.png`, and
`summary_scatter.png`.

## Compute

One RTX A4000 (16 GB, 56 CPU cores, 40 GB RAM) at ~$0.11/h, running themes
sequentially. The pilot and a one-theme smoke test are used to size the full
sweep; progress and final timings are recorded in `sweep.log` on the box and
synced to the bucket.

## Results

_To be filled when the sweep completes._
