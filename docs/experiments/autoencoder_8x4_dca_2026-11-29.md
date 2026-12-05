# 8:4 autoencoder with DCA — aborted at 12.6k steps (2026-11-29)

**Decision:** aborted `run_ae_d512l8d4_100k` at step ~12 600 and relaunched the
same recipe **without DCA**. On the only metric the previous 100k run shares
(full-sequence reconstruction loss), the new architecture was consistently
behind from the first evaluation and the gap was widening, while it burned
1.6× the wall clock per token.

## Setup

| item | value |
|---|---|
| model | 8 enc + 4 dec, `d_model 512`, `d_ff 1024`, latent **256**, 26.56M params |
| DCA | on, `dca_locations="both"`, `k=2` |
| batch | micro 64 × accumulation 4 = **effective 256** (524 288 padded tokens/step) |
| schedule | lr 2e-4, warmup 2000, 100k-step cosine, wd 0.01, grad-clip 1.0 |
| data | `patrickfrank1/chess-positions`, streamed shards, 34 % rect / 66 % skip-gram |
| kernels | bf16 autocast, FlashAttention varlen, `torch.compile(dynamic=True)` |
| memory | chunked CE (8), `--memory-fraction 0.95`, gradient checkpointing **off** |
| box | RTX 6000 Ada 48 GB, torch 2.8.0+cu128, flash-attn 2.8.3.post2, $0.565/h |

`b256` does not fit this GPU: the compiled step OOMs above ~47.6 GB at
micro-batch 128 even with checkpointing, hence the 64 × 4 accumulation.

## Trajectory vs the 6:3 baseline

`run_ae_d512l6h8_100k`: 6 enc + 3 dec, latent 512, 20.4M params, batch 240,
otherwise the same data/masking/schedule. Tokens per step differ by 6.7 %.

| step | 6:3 val_loss | 6:3 val_acc | 8:4+DCA val_loss | 8:4+DCA val_acc |
|---:|---:|---:|---:|---:|
| 2 000 | **0.5917** | 0.8198 | 0.6902 | **0.8350** |
| 4 000 | **0.4291** | 0.8522 | 0.5757 | **0.8590** |
| 6 000 | **0.3838** | 0.8623 | 0.5416 | **0.8695** |
| 8 000 | **0.3619** | 0.8689 | 0.5256 | **0.8768** |
| 10 000 | **0.3466** | 0.8724 | 0.5048 | **0.8853** |
| 12 000 | **0.3277** | 0.8788 | 0.5129 | **0.8868** |
| 20 000 | **0.2800** | 0.8966 | — | — |
| 30 000 | **0.2634** | 0.9006 | — | — |
| 100 000 | **0.2128** | 0.9160 | — | — |

Training loss at 10k: 6:3 **0.403**, 8:4+DCA **0.364**.
Throughput: 6:3 **437k** padded tok/s, 8:4+DCA **270k**.

## Reading

- **Reconstruction loss: behind at every checkpoint**, 0.10 nats at 2k rising to
  0.16 at 10k. The regression is present before any warmup difference could
  matter.
- **Masked-token accuracy: ahead** by 1.3-1.5 pt throughout.
- **Lower train loss but higher val loss.** The 6:3 run's validation loss sat
  *below* its (weighted) training loss; this run's sits well above it. That is
  a widening fit/transfer gap, not just a harder bottleneck.
- The last eval moved the wrong way (0.5048 → 0.5129 at 12k), which is the
  point at which continuing to 100k stopped being defensible at ~$30 and 45 h.

Three caveats, none of which point the other way:

1. `evaluate()` stops after `--eval-batches 20`, so at b64 it scores 1280
   windows while the b240 baseline scored 4800 — nested but different slices of
   the val pool. Worth fixing (fixed window count or seeded shuffle) before the
   next long run.
2. Train loss is `balanced-v1` weighted (pieces 2-4, empty 1, state 2, CLS/SEP
   0); val loss is unweighted. The weighted metric emphasizes the hard tokens,
   so a like-for-like val number would put this run *further* behind, not closer.
3. Latent 256 vs 512 is a deliberately harder reconstruction target, which
   accounts for some of the level difference — but not for a train/val gap that
   the 512 baseline did not have.

## Hardware facts worth keeping

| shape | micro-batch | peak VRAM | s/step | padded tok/s |
|---|---:|---:|---:|---:|
| 8:4 + DCA + checkpointing | 32 | 12.4 GB | — | — |
| 8:4 + DCA + checkpointing | 64 | 24.6 GB | 0.81 | 162k |
| 8:4 + DCA + checkpointing | 128 | OOM (>47.6 GB) | — | — |
| 8:4 + DCA, no checkpointing | 64 | 37.5 GB | 0.63 | 207k |
| 8:4, no DCA, checkpointing | 64 | 16.1 GB | 0.66 | 200k |
| 8:4, no DCA, no checkpointing | 64 | 25.2 GB | 0.51 | 256k |
| 6:3 baseline @ b128 (control) | 128 | 39.7 GB | 0.82 | 319k |

DCA is the memory hog at equal micro-batch (+8.5 GB with checkpointing,
+12.3 GB without): each `GRNv3` composes `S` slots into three full-width
tensors per block. Checkpointing costs ~25 % throughput. Neither is needed at
micro-batch 64, which is why the run used `--no-grad-checkpointing`.

## What runs next

`run_ae_d512l8d4_nodca_100k`, identical in every respect except `--no-dca`:
same 8 enc + 4 dec, latent 256, 64 × 4 accumulation, lr 2e-4, warmup 2000,
chunked CE, flash + compile, masking mixture and token weights. Expected
throughput ~256k padded tok/s (~7 % faster than the DCA arm) and ~25 GB VRAM.

This replaces the plan's short A0-A2 DCA ablation with a long, matched-token
A/B: the two 100k runs then differ only in DCA (and in the 6.7 % token/step
difference inherited from the baseline's b240).

## Reproduction

```bash
python3 -m src.run.train_masked_transformer \
  --model-arch attention_autoencoder \
  --token-weight-preset balanced-v1 --p-rect 0.34 --p-skip-gram 0.66 \
  --data-repo patrickfrank1/chess-positions --data-cache data/hf-cache \
  --stream-shards --streaming --stream-shard-cache data/hf-shards \
  --num-workers 16 --steps 100000 --batch-size 64 --grad-accum-steps 4 \
  --lr 2e-4 --warmup 2000 --max-seq-len 2048 --max-segments 30 --seed 17 \
  --log-every 50 --eval-every 2000 --eval-batches 20 --save-every 500 \
  --bf16 --compile --require-flash --no-grad-checkpointing \
  --no-resume-data-skip --no-dca \
  --checkpoint-dir data/models/ae_d512l8d4_nodca_100k \
  --log-file data/models/ae_d512l8d4_nodca_100k/train.log \
  --upload-bucket patrickfrank1/chesspos-checkpoints \
  --upload-prefix run_ae_d512l8d4_nodca_100k
```

## Artifacts

- aborted run (logs, `best.pt` at 10k, `last.pt` at 12.6k, eval history):
  `hf://buckets/patrickfrank1/chesspos-checkpoints/run_ae_d512l8d4_100k_logs/`
- checkpoints as uploaded during the run:
  `hf://buckets/patrickfrank1/chesspos-checkpoints/run_ae_d512l8d4_100k/`
- baseline: `hf://buckets/patrickfrank1/chesspos-checkpoints/run_ae_d512l6h8_100k/`

---

# Follow-up: loss decomposition on matched checkpoints (2026-11-29)

Two hypotheses were tested on the aborted DCA arm, the current no-DCA run and
the 6:3 baseline, using `decompose_loss.py`: identical windows (first 1280 of
the val pool, same masking seed), identical batching, forward-only.

## H1 "capacity goes to content, not exact reproduction" — supported

Within the current run, between 20k and 27.5k steps:

| metric | 20k | 27.5k | direction |
|---|---:|---:|---|
| masked-token CE | 0.2867 | 0.2701 | better |
| visible-token CE | 1.0140 | 1.0865 | worse |
| total CE | 0.4617 | 0.4665 | flat/worse |
| exact-board rate | 2.2 % | 3.0 % | better |

The masked (inference) and visible (faithful reproduction) halves move in
opposite directions, and the square-level errors are dominated by spurious
pieces on empty squares (547 empty→piece vs 276 piece→empty at 20k), i.e.
capacity is spent on plausible content instead of exact square identity.

## H2 "the 256-d bottleneck cannot reproduce the board" — falsified

1. PCA-truncating the 6:3 model's 512-d latent at inference costs almost
   nothing: CE 0.5413 (full) → 0.5413 (256) → 0.5470 (128). The dimensions
   above ~128 carry variance but not loss-relevant information.
2. At a matched step and on identical windows the 256-d model is **better**
   than the 512-d one: CE 0.4617 vs 0.5455 (20k), exact-board 2.2 % vs 1.2 %,
   wrong squares 5.64 vs 6.23. (Against the baseline's *final* 96k checkpoint
   the picture reverses as expected after 3.5x more steps: 0.4665 vs 0.4950
   raw CE is an artefact of the structural-token bug below — corrected, the
   96k model is ahead, 0.206 vs 0.230, with exact-board 4.6 % vs 3.0 %.)

The binding constraint is the **window-level pooling** (30 boards → one
vector), which no latent width can fix: 30 boards need ~7 kbit, a 512-d
latent holds ~4 kbit at 8 bit/dim.

## Measurement bug: structural tokens dominate val_loss

`evaluate()` scores every non-pad token at full weight, including `CLS`/`SEP`.
Training excludes them (`balanced-v1` weight 0), so the head never learns to
emit them: their CE is 14-19 with **accuracy 0.000**. They are 2.3 % of tokens
but 45-58 % of the reported loss:

| checkpoint | total CE | CLS/SEP contribution | CE without them |
|---|---:|---:|---:|
| current 20k | 0.4617 | 0.2152 | 0.2465 |
| baseline 20k | 0.5455 | 0.2710 | 0.2745 |
| baseline 96k | 0.4950 | 0.2887 | 0.2063 |

The baseline's historical log said 0.2800 at 20k and 0.2127 at 96k — i.e. it
matches the **structural-token-excluded** number within 0.006, while the
current runs include them. The two runs were therefore never reporting the
same metric, which is what produced the "0.10-0.16 nats behind" reading that
motivated the DCA abort. On matched windows and matched steps the current
model is ahead on every reconstruction metric.

Fix (not yet applied): exclude CLS/SEP from the evaluation loss (or pass the
dataset's per-token weights, which are zero there), with a BDD test, and
re-baseline the val curve. Until then, subtract ~0.2 before comparing a
current-run val_loss to a pre-2026-11-29 log.

---

# Three-way at matched steps, CLS/SEP artefact removed (2026-11-29)

All three arms re-scored on identical windows (first 1280 of the val pool,
same masking), at 10k and 12k steps. `CE_cls-` subtracts the CLS/SEP
contribution (CE 14-19 x 2.3 % of tokens) that training never optimises.

| arm | step | raw CE | CLS/SEP | CE_cls- | masked | visible | exact board | wrong sq |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 6:3 / 512 baseline | 10k | 0.5461 | 0.206 | 0.340 | 0.379 | 1.074 | 0.5 % | 7.46 |
| **8:4 / 256 + DCA** | 10k | 0.5047 | 0.211 | **0.294** | **0.333** | 1.048 | **1.0 %** | **6.51** |
| 8:4 / 256 no DCA | 10k | 0.4994 | 0.189 | 0.310 | 0.349 | **0.974** | 0.8 % | 6.87 |
| 6:3 / 512 baseline | 12k | 0.5411 | 0.219 | 0.322 | 0.361 | 1.109 | 0.7 % | 7.06 |
| **8:4 / 256 + DCA** | 12.5k | 0.5077 | 0.228 | **0.280** | **0.318** | 1.106 | **1.4 %** | **6.16** |
| 8:4 / 256 no DCA | 12k | 0.4892 | 0.196 | 0.294 | 0.333 | **0.983** | 1.1 % | 6.49 |

**DCA was the best of the three on reconstruction**, not the worst — the
"0.10-0.16 nats behind" reading that justified the abort was entirely the
CLS/SEP artefact. Both 8:4 arms beat the 6:3 baseline at matched steps.

The latent probes reverse the ranking, and they are what the run is for
(`test_r2_material`, 1024-position pool, same eval code):

| arm | step | R² material | board piece acc | token rank |
|---|---:|---:|---:|---:|
| 6:3 / 512 baseline | 10k | 0.2794 | 0.8932 | 64.9 |
| 8:4 / 256 + DCA | 10k | 0.2116 | 0.9014 | 53.3 |
| 8:4 / 256 no DCA | 10k | **0.3078** | **0.9076** | 58.4 |
| 6:3 / 512 baseline | 12k | 0.2637 | 0.8922 | 62.4 |
| 8:4 / 256 + DCA | 12.5k | 0.2300 | 0.9035 | 51.9 |
| 8:4 / 256 no DCA | 12k | **0.2711** | **0.9072** | 58.0 |

Verdict: the abort stands, but on different grounds than the original note.
DCA reconstructs better and produces a materially worse embedding
(R² 0.21-0.23 vs 0.27-0.31) while costing 20 % throughput (270k vs 325k
tok/s) and 8 GB more VRAM. no-DCA is the best embedding arm at matched steps
on all three probes; the 6:3 baseline sits between them on R² and leads on
rank only because its latent is twice as wide.

Caveat: single seed and a 1024-position probe pool (the no-DCA run's own R²
moved 0.308 -> 0.271 between 10k and 12k), so the 12k gap is inside noise;
the 10k gap and the piece/rank ordering are not.

---

# Fix applied (2026-11-29, `802f00a`)

`AttentionAutoencoderModel.forward` and `loss_from_logits` now supervise only
content/state positions (`gold >= EMPTY`), excluding `CLS`/`SEP`. Training is
numerically unchanged under `balanced-v1` (the structural weights are already
zero; covered by a test), and with weighting disabled the head simply stops
being asked to emit position-determined tokens. Four BDD tests were added.

Verified end to end through `evaluate()` on the 20k checkpoint of the running
no-DCA arm: **val_loss 0.4618 → 0.2505**, val_acc 0.9041 unchanged.

The running job was restarted from step 29 000 to pick the fix up. Its
`best_val_loss` still carries the pre-fix value (0.4618), so the first
post-resume evaluation replaces `best.pt` immediately; that is expected.

When comparing to anything logged before 2026-11-29, subtract ~0.21 from the
old val_loss, or better, re-score both checkpoints with the current code
(see `data/models/decomposition_arms.json` on the box and the probe copies in
`hf://buckets/patrickfrank1/chesspos-checkpoints/run_ae_d512l8d4_nodca_100k/probes/`).

---

# Per-masking-mode accuracy (2026-11-29)

The trainer logs whole-board / random / span eval modes, not the training
mixture's own two modes, so this was measured with a probe that records which
mode each val window actually drew (`masking_modes.py`, 640 windows: 224 rect,
414 skip-gram, 2 random; identical windows for every checkpoint).

Masked-token accuracy over content tokens (structural excluded):

| checkpoint | rect acc | rect piece acc | rect CE | skip-gram acc | skip piece acc | skip CE |
|---|---:|---:|---:|---:|---:|---:|
| 8:4 no-DCA @42k | **0.8718** | **0.8226** | **0.3831** | **0.9222** | **0.9123** | **0.2294** |
| 6:3 baseline @42k | 0.8633 | 0.8052 | 0.4193 | 0.9133 | 0.9014 | 0.2558 |
| 8:4 + DCA @10k | **0.8444** | 0.7485 | **0.4820** | **0.8920** | 0.8748 | **0.3098** |
| 8:4 no-DCA @10k | 0.8332 | **0.7531** | 0.5112 | 0.8876 | **0.8775** | 0.3244 |
| 6:3 baseline @10k | 0.8325 | 0.7391 | 0.5268 | 0.8782 | 0.8699 | 0.3550 |

At 42k the current run is ahead of the 6:3 baseline on both modes (+0.9 pt
acc, +1.7 / +1.1 pt piece accuracy, CE -0.036 / -0.026). At 10k DCA led on raw
accuracy and CE in both modes (the reconstruction advantage already measured),
while no-DCA led on rectangle *piece* accuracy — consistent with the latent
probe ranking no-DCA first.

Rectangle accuracy is lower than skip-gram accuracy for every checkpoint: a
masked rectangle must be filled from the same board's remaining context, while
a fully masked board in a skip-gram window can be inferred from the surrounding
visible boards along the game.

---

# Run evaluation and plateau verdict (2026-11-30, stopped at 89k)

The host stopped the container at step ~89 000. `last.pt` (step 89 000,
`best_val_loss` 0.1793, mixture 0.6/0.4, git `8dbfc39`), `best_step86000.pt`
and the full log are in
`hf://buckets/patrickfrank1/chesspos-checkpoints/run_ae_d512l8d4_nodca_100k/`.
Resuming the last 11k steps needs ~5 h / ~$3.5 of GPU, which is blocked on the
vast.ai account having no credit.

![training curves](figures/ae_8x4_nodca_100k_training.png)

## Plateau: yes, in everything the loss measures

| window | val_loss slope / step | drift over window | eval sd |
|---|---:|---:|---:|
| from 40k | −7.9e-7 | −0.038 | 0.0119 |
| from 60k | −6.7e-7 | −0.019 | 0.0062 |
| from 70k | −4.7e-7 | −0.009 | 0.0033 |
| from 78k | −1.9e-7 | **−0.002** | 0.0011 |

- val_loss over the last 10k steps: **0.1809 → 0.1798** (−0.001, i.e. ~2 eval
  standard deviations over 5 evals, and the slope is 3x smaller than at 60k).
- board piece accuracy: **0.9430 → 0.9428**, flat since 76k.
- material R²: +0.013 over the last 10k, but eval-to-eval sd is 0.013 and the
  probe's 95 % CI is ±0.15, so **no resolvable movement** since ~76k. The
  trajectory (0.31 → 0.54) is real; the last few thousand steps are noise.
- lr is 6.2e-6 at 89k (peak 2e-4), so the cosine had effectively finished:
  the missing 11k steps were worth well under 0.01 val_loss by construction.

## Where it landed vs the previous 100k run

| | 6:3 · 512 · 100k steps | 8:4 · 256 · 89k steps |
|---|---:|---:|
| val_loss (content-only) | 0.2128 | **0.1798** |
| val_acc (masked) | 0.9160 | **0.9169** |
| board piece acc | 0.9318 | **0.9428** |
| material R² | 0.5535 | 0.5445 (inside CI) |
| token rank | 62.4 | 57.2 |
| wall clock | ~26 h | ~24 h (325-365k tok/s) |

The smaller latent with two extra encoder / one extra decoder block wins
clearly on reconstruction and board accuracy at 11 % fewer steps, ties on the
material probe, and uses a less redundant latent (rank 57 of 256 vs 62 of
512). The two regime changes are marked on the figure: CLS/SEP removed from
the loss at 29k, masking mixture 0.6/0.4 at 70k.

## Per-masking-mode accuracy at the end

`mlm_rect_piece_acc` 0.9025, `mlm_skip_gram_piece_acc` 0.9242 (88k). Both
still improving slightly at the stop, but within ±0.001 per 2k steps.

## Final state (2026-11-30)

Converged and closed out at step 89 000; no GPU is running and nothing is
billing. Use these artifacts:

- `run_ae_d512l8d4_nodca_100k/last.pt` — step 89 000, the most-trained weights
  (val_loss 0.1798 at 88k, material R² 0.5445, board piece acc 0.9428)
- `run_ae_d512l8d4_nodca_100k/best_step86000.pt` — lowest val_loss (0.1793)
- `run_ae_d512l8d4_nodca_100k/train.log`, `probes/`, `figures/training.png`

`last.pt` and `best_step86000.pt` differ by 0.0005 val_loss and ~0.01 R², i.e.
inside noise; either is a defensible production checkpoint, with `best_step86000`
matching the repo's "best by validation" convention.

The remaining 11k steps were not run: the account ran out of credit and the
host stopped the container. The plateau analysis above puts their value under
0.01 val_loss, so the run is treated as complete.
