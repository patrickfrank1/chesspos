# Sacrifice head on the decoder readout (2026-11-30)

## Status

**Running.** One epoch of the single-position sacrifice task with the
classification head on the autoencoder's decoder output.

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

Pending.

## Attribution

Pending.
