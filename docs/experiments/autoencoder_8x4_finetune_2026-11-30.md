# Full fine-tune of the 8:4 autoencoder: sacrifice and score (2026-11-30)

## Status

**Running.** Started 2026-11-30 18:02 UTC on vast.ai instance 63364018
(RTX 6000 Ada, 48 GB). Artifacts land in
`hf://buckets/patrickfrank1/chesspos-checkpoints/downstream/ae8x4_run/`.
Results are appended below when the two tasks finish.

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

Pending.
