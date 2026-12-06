# ADR-0002: Keep one window bottleneck for the motif-supervised autoencoder

- **Status:** Accepted
- **Date:** 2026-12-06
- **Supersedes:** the proposed per-position-latent variant (one bottleneck
  per position plus a shared bottleneck), which was never implemented.

## Context

The motif-supervised autoencoder compresses a packed window of up to 19
positions into a single attention-pooled latent `z` (`latent_dim`), then
reconstructs every token and predicts per-position motifs through the P1
readout (`MLP(z)` + per-slot FiLM + grouped per-feature heads).

A diagnostic (U) initially suggested the bottleneck was the limiting step:

- U probe on pooled per-position **encoder hidden states**: 0.814 (linear) /
  0.855 (MLP) macro AUC, held-out 0.831/0.893.
- The logged P1 window-latent probe: 0.521 macro AUC.

That comparison was wrong. `motif_probe` indexed the readout's 489 logits with
**schema channel ids** instead of **scalar-logit positions**, so every logged
AUC compared one feature's prediction against another feature's label. After
fixing the alignment (`b205fc9`) and re-scoring the same checkpoint, P1 reaches
**0.794** macro AUC on the 104 supervised binary channels (99.1 % above
chance), and a trained per-position readout control reaches **0.792** — no
advantage.

## Decision

1. **Keep the single window bottleneck.** One `AttentionBottleneck`
   (`d_model → latent_dim`, LayerNorm) per window, feeding the decoder, the
   metadata heads and the P1 motif readout.
2. **Keep P1 as the motif readout.** `--motif-input latent` is the default;
   the per-position readout (`--motif-input position`) remains as a diagnostic
   and ablation path, not as the production configuration.
3. **Do not adopt per-position latents or a split bottleneck.** The supervised
   motif objective does not need them, and they would complicate the retrieval
   embedding and the decoder.
4. **Keep the motif AUC probe aligned with the scalar logits**, with the
   regression test `test_binary_channels_are_scalar_logit_positions` pinning
   the mapping.

## Evidence (2.01M pilot, 5,000 steps, 2026-12-06)

| Measurement | Value |
|---|---|
| P1 motif macro AUC (104 supervised binary channels) | **0.794** |
| Share of supervised features above chance | 99.1 % |
| Per-position readout control (same model family, step 2,000) | 0.792 |
| U probe on encoder hidden (larger probe run) | 0.855 |
| Reconstruction occupancy AUC / piece accuracy | 0.787 / 0.469 |
| Latent-swap delta (decoder's reliance on `z`) | 0.612 |
| Gradient ratio encoder / bottleneck (α = 0.5) | 1.25 / 1.30 |
| Latent `z` participation ratio / rank95 | 10.5 / 21 |
| Pooled per-position hidden participation ratio | 27.6 |

The latent is low-rank, but the trained nonlinear readout still decodes the
supervised motifs at 0.79. Low effective rank is therefore not, by itself, a
reason to restructure the bottleneck.

## Consequences

- The architecture stays simple: one window vector, unchanged decoder,
  retrieval embedding and metadata heads.
- The per-position and wider-latent experiments remain available behind CLI
  flags for future objectives (e.g. per-position retrieval, dense support
  masks), but are not the default.
- Held-out transfer of the **trained head** is ~0.52 because held-out channels
  are never supervised; probes on encoder features reach 0.70–0.89. Whether
  `z` itself carries held-out motifs is still open (a slot-conditioned probe on
  `z` is the right measurement), but it does not affect this decision.
- Scaling to 20M should keep this architecture; the remaining constraints are
  VRAM/batch size on the target GPU and the data volume for long runs.
