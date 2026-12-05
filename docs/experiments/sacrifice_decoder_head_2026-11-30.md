# Sacrifice head on the decoder readout (2026-11-30)

## Status

**Complete.** Ran 2026-11-30 23:07–23:47 UTC on vast.ai instance 63403467
(RTX 6000 Ada, 48 GB), ~40 min / ~$0.45. Artifacts:
`hf://buckets/patrickfrank1/chesspos-checkpoints/downstream/ae8x4_run/ae8x4/sacrifice_decoder/`.

## Question

The windowed and single-position runs both put the head on the 256-d window
latent, leaving the four decoder blocks outside the downstream graph. The
hypothesis: the decoder is a pretrained, board-shaped readout of the latent, so
putting the head on its per-token states gives the classifier a richer
representation of the position than a single 256-d vector, and lets the whole
8:4 stack (8 encoder blocks + bottleneck + 4 decoder blocks) train on the label.

## Why this is not a shortcut

`LatentDecoder.forward` builds its input from `from_latent(latent)` plus
segment/slot embeddings only — it never receives the input token identities.
The decoder readout is therefore still a function of the bottleneck latent, and
the head cannot read the board around the bottleneck. (If the decoder saw the
token ids, this experiment would be meaningless.)

## Readout

```
tokens -> encoder (8 blocks) -> bottleneck (256-d)
       -> decoder (4 blocks, latent + position embeddings only)
       -> per-position mean pool over decoded states (512-d)
       -> Linear(512, 256) -> GELU -> Linear(256, 1)
```

Implemented in `218d186`: `AttentionAutoencoderModel.encode_decoder`,
`feature="decoder"`, and `GRADIENT_RECIPES` in the wrappers. Tests cover the
per-position pooling, the width, and a fine-tuning step that updates encoder,
bottleneck, decoder and head.

## Protocol

Identical to the single-position run except for the readout:

- Checkpoint `run_ae_d512l8d4_nodca_100k/best_step86000.pt`.
- Input: `packed[0]` (the critical position), one position per sample.
- Data: full 6.16M-puzzle corpus, hash 90/10 split, 50/50 `SinglePositionPlanner`
  (10.24M samples per epoch).
- Full fine-tune: encoder lr 1e-5, head lr 1e-3, weight decay 0.01, batch 256,
  bf16, one epoch.
- Validation: one critical position per held-out puzzle (616,181 samples),
  PR-AUC (primary), AUROC, F1.

Reference: the latent-head run scored PR-AUC **0.5694** / AUROC **0.8990** on
the same validation set.

## Results

Validation: one critical position per held-out puzzle (616,181 samples,
7.50 % positive).

| metric | latent head | **decoder head** | delta |
|---|---:|---:|---:|
| PR-AUC | 0.5694 | **0.5774** | +0.0080 |
| AUROC | 0.8990 | **0.9018** | +0.0028 |
| F1 (val-optimal) | 0.5231 | **0.5312** | +0.0081 |
| precision / recall | 0.5498 / 0.4988 | 0.5436 / 0.5194 | +0.021 recall |
| accuracy | 0.9318 | 0.9313 | -0.0005 |
| train / val loss | 0.4198 / 0.3709 | 0.4139 / 0.3825 | +0.0116 val |

The decoder readout is a small improvement on every ranking metric and a small
regression in validation loss. At one seed and 616k samples the differences
are inside the noise band we have been using for this task (~0.02 PR-AUC), so
the honest verdict is **no detectable improvement**, at ~35 % extra training
time.

![PR and ROC curves](figures/sacrifice_curves_ae8x4.png)

The figure shows why: the latent-head and decoder-head curves are
indistinguishable, while the window-trained checkpoint (green) sits far below
both on the identical 616k positions. Whatever the window run lost came from
the training task/input, not from the 256-d readout.

## Attribution

Per-square occlusion (`src/run/explain_position.py`, mask mode) on three
held-out sacrifice puzzles that the decoder model scores at p = 1.000. Values
are the drop in predicted probability when the piece on that square is masked.

| puzzle | head | top squares |
|---|---|---|
| `10WP2` | decoder | **f2 +1.000** (black queen next to the king), f1 +0.956, a1 +0.559 |
| `10WP2` | latent | **f2 +1.000**, f8 +0.960, f1 +0.346 |
| `0zbeK` | decoder | **e2 +0.999** (white queen on the attacked file), e1 +0.439 |
| `0z4yv` | decoder | **f5 +0.993** (white queen), f8 +0.287, b8 +0.224 |

Both heads agree on the decisive piece (f2 for `10WP2`); they differ only in
the secondary squares. Attribution does not need the decoder — occlusion works
on either readout — but training the decoder on the label gives it a
board-shaped gradient path, and its attribution still points at the same
pieces.

## Verdict

- **Possible, clean, and stable**: the whole 8:4 stack trains on the label
  without collapse, and the decoder head is the best sacrifice classifier in
  the project by a hair (0.5774 PR-AUC).
- **But not the lever we hoped for**: +0.008 PR-AUC at one seed is not
  evidence that the decoder readout unlocks capacity. The 256-d latent already
  carries what a single-position classifier needs; the earlier gap to the 20M
  transformer is not explained by the readout being too shallow.
- The remaining explainable gap is the *pretraining objective*: the transformer
  was trained with MLM + contrastive terms, the autoencoder with token
  reconstruction only. That is the next thing to test, not more decoder depth.

## Artifacts

- `ae8x4/sacrifice_decoder/{best.pt,last.pt,metrics.json}` — 106 MB, checkpoint
  records `feature="decoder"`, `single_position=true`, `position_index=0`.
- `ae8x4/eval/{decoder,position,window}_scores.npz` — per-sample probabilities
  on the shared critical-position plan, used for the curves.
- `ae8x4/eval/sacrifice_curves.png` — the figure above.
- `ae8x4/attribution/{decoder,position}_*.json` — occlusion reports.
- `ae8x4/decoder.log` — training log.
