# Full fine-tune of the 8:4 autoencoder: sacrifice and score (2026-11-30)

## Status

**Complete.** Ran 2026-11-30 18:02–20:11 UTC on vast.ai instance 63364018
(RTX 6000 Ada, 48 GB), ~2 h / ~$1.1. Per the operator's decision the target was
**one epoch per task**; the score task had already finished three epochs (35
min total) when that decision landed and its checkpoint is the best of the
three, while sacrifice was stopped at the epoch-1 boundary. Artifacts:
`hf://buckets/patrickfrank1/chesspos-checkpoints/downstream/ae8x4_run/`.

## Question

The previous downstream study
([`downstream_probes_2026-11-15.md`](downstream_probes_2026-11-15.md)) showed
that freeze level, not the head or pooling operator, is the lever: full
fine-tuning lifted sacrifice PR-AUC from ~0.20 to 0.455 and score AUC from
0.587 to 0.713 on the transformer checkpoints. This run applies that finding
to the production embedding model — the 8:4 / latent-256 attention autoencoder
(`run_ae_d512l8d4_nodca_100k`, step 86 000, val loss 0.1793) — and asks what
the new model reaches when every parameter of the embedding path trains.

## Checkpoint

| | value |
|---|---|
| file | `run_ae_d512l8d4_nodca_100k/best_step86000.pt` |
| architecture | attention autoencoder, 8 encoder + 4 decoder blocks, d512, d_ff 1024 |
| latent | 256-d, attention-pooled per packed window |
| params | 26.44 M (decoder included) |
| pretraining | 89k of 100k steps, no DCA, masking mixture 0.6 rect / 0.4 skip-gram |

## Why a code change was required

The autoencoder's retrieval embedding is `embed()`, which is decorated with
`@torch.no_grad()`; the downstream wrappers only allowed fine-tuning through
`feature="full"`, which called `encoder.encode()` — a method the autoencoder
did not have. The only previously runnable combination (`feature="native"` +
`--unfreeze-all`) therefore cut the graph at the bottleneck: the encoder
parameters were marked trainable but received no gradients. (The stored
`downstream/ae20m_finetune` arm used `feature="native"`, so its encoder could
not have adapted; those numbers are head-only.)

This branch adds a differentiable `AttentionAutoencoderModel.encode()` that
returns the same bottleneck latent as `embed()` but inside the autograd graph,
and makes `embedding_dim(..., "full")` report the latent width for this
architecture. `feature="full" --unfreeze-all` now trains the encoder blocks,
the attention bottleneck and the task head. The decoder is part of the model
but not of the downstream graph, so it receives no gradient.

## Protocol

Both tasks use the same recipe: full fine-tuning, bf16 autocast, flash-attn
varlen kernel, AdamW with the encoder at **1e-5** and the head at **1e-3**,
weight decay 0.01, gradient clipping 1.0.

### Score regression (runs first)

- Input: one position per sample (`CLS + segment + SEP`), White-POV target in
  `[-1, +1]` from the realised result.
- Head: mean pool → `Linear(256, 256) → GELU → Linear(256, 1) → tanh`,
  small final-layer init.
- Data: `patrickfrank1/chess-positions` `train` split, **200 000 games**
  (180k train / 20k validation by game hash), 16 positions per game per
  epoch, plies ≤ 150, 3 epochs, batch 256.
- Metrics: MSE / MAE / R², decisive-game AUC, Pearson / Spearman.
- Held-out evaluation: 20 000 games from the `test` split, every position.

### Sacrifice classification (runs second)

- Input: a contiguous subsequence of a puzzle's position sequence, packed as
  one window; the autoencoder turns the whole window into one latent.
- Head: attention pooling over the latent → `Linear(256, 256) → GELU →
  Linear(256, 1)`.
- Data: the **full 6.16M-puzzle Lichess corpus** (7.60 % sacrifice
  prevalence), hash-based 90/10 puzzle split, 50/50 positive/negative epoch
  plans from `RollingVariantPlanner`, 3 epochs, batch 128.
- Metrics: PR-AUC (primary), AUROC, F1 at the validation-optimal threshold;
  validation scores every position of every held-out puzzle once, at the
  natural prevalence.

## Compute

~1.4k step/s-equivalent measurements on the box put one sacrifice epoch at
~85 min and one score epoch at ~12 min, so the full run is ~5 h / ~$3.

Both tasks write `last.pt` and `best.pt` (best by validation) after every
epoch, and the run directory is synced to the bucket every 5 minutes. The
sacrifice task resumes from `last.pt` after a crash; the score task restarts
(it is short).

## Results

### Score regression

Validation (21 152 games, 1.65 M positions):

| epoch | val R² | decisive AUC | MAE |
|---:|---:|---:|---:|
| 1 | 0.1151 | 0.7003 | 0.7797 |
| 2 | **0.1237** | **0.7019** | 0.7827 |
| 3 | 0.1135 | 0.7004 | 0.7737 |

Epoch 2 is the best validation checkpoint; epoch 3 gives back the R² it gained
in MAE. The stored `best.pt` is epoch 2.

Held-out `test` split (20 000 games, 1 564 508 positions, every position):

| metric | value |
|---|---:|
| R² | **0.1201** |
| decisive AUC | **0.6984** |
| MAE | 0.7866 |
| Pearson / Spearman | 0.3505 / 0.3250 |
| prediction std | 0.374 (target mean 0.030) |

### Sacrifice classification

One epoch on the full corpus, validation on 616 k held-out puzzles
(2 850 714 positions, natural 7.6 % prevalence):

| metric | value |
|---|---:|
| PR-AUC | **0.4501** |
| AUROC | **0.8273** |
| F1 (val-optimal threshold) | 0.4377 |
| precision / recall | 0.4252 / 0.4509 |
| accuracy | 0.8897 |
| threshold | 0.715 |
| train / val loss | 0.4032 / 0.4355 |

PR-AUC is ~5.9× the 7.6 % prevalence. Accuracy stays below the
always-negative baseline (0.924), as expected on a natural-prevalence split.

### Against the previous checkpoints

| task | model / protocol | metric |
|---|---|---|
| score | frozen 20M AE probe (`ae20m`, 2026-11-23) | R² 0.061, AUC 0.646 |
| score | material-only affine baseline | R² 0.065, AUC 0.656 |
| score | **8:4 AE, full fine-tune (this run)** | **R² 0.120, AUC 0.698** |
| score | 20 m transformer, full fine-tune (2026-11-15) | R² 0.131, AUC 0.713 |
| sacrifice | frozen 20M transformer, full corpus, all positions | PR-AUC 0.224, AUC 0.712 |
| sacrifice | frozen 20M AE, per-position (`ae20m`) | PR-AUC 0.288, AUC 0.745 |
| sacrifice | **8:4 AE, full fine-tune (this run)** | **PR-AUC 0.450, AUC 0.827** |
| sacrifice | 20 m transformer, full fine-tune, 1 M subset | PR-AUC 0.455, AUC 0.834 |

Full fine-tuning roughly doubles the sacrifice result and doubles the score R²
over the material baseline, reproducing the 2026-11-15 finding that adaptation,
not the head, is the lever. The 26.4 M autoencoder lands within 0.011 R² /
0.015 AUC of the 21.2 M transformer on score and within 0.005 PR-AUC /
0.007 AUROC on sacrifice — one epoch on the full corpus for sacrifice, against
one epoch on a 1 M-puzzle subset for the transformer.

## Notes and caveats

- The score target is the realised game result, so the ceiling is below 1; the
  material baseline and the 2026-11-15 numbers are the reference points.
- Sacrifice was stopped at the epoch-1 boundary by request, so it did **not**
  see the epoch-2 and epoch-3 data the earlier plan would have given it. The
  transformer comparison already used one epoch, so the comparison is fair.
- The decoder is part of the checkpoint but not of the downstream graph: every
  trainable parameter of the *embedding path* (8 encoder blocks, bottleneck,
  head) was updated, the 4 decoder blocks received no gradient.
- `sacrifice/best.pt` is 147 MB because the checkpoint also carries the rolling
  planner's per-puzzle cursors (5.67 M int32 slots).
