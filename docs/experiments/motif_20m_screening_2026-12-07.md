# 20M motif-supervised autoencoder — screening run v4 (2026-12-07)

**Date:** 2026-12-07
**Branch:** `feature/motif-supervised-bottleneck` (tip `e4a0fc0`)
**Run:** `/workspace/s20m_30k_v4`, 24,168 optimizer steps, one epoch
**Model:** 20.68M (`d512`, 6 enc + 3 dec, 8 heads, `ff1024`, latent 256, motif
hidden 384)
**Objective:** calibrated 50/50, α ramp 0→0.5 over 2,000 steps, motif 0.9 /
meta 0.1, **effective batch 256** (micro 64 × 4 accumulation), **lr 4e-4**
**Wall clock:** 10 h 27 min; 375.5k padded tok/s median; ≈ $3.3

---

## 1. Verdict

| Gate criterion | Threshold | Measured | Verdict |
|---|---|---|---|
| Reconstruction | loss falls, occupancy AUC > 0.5 | `val_loss` 0.6736 → **0.1871**; occupancy AUC 0.833 → **0.988** | **pass** |
| Auxiliary learning | macro AUC above chance, share improving | macro **0.9348**, **102/102** supervised binary features above chance | **pass** |
| Neither dominates | `‖g_aux‖/‖g_recon‖ ∈ [1/3, 3]` at encoder/bottleneck | encoder median **0.728**, bottleneck **0.772** (normalised 0.455) | **pass** |

The model is a large step over the 2M Gate G1 pilot (motif 0.794 → 0.935,
occupancy AUC 0.787 → 0.988) on 10× the parameters and 6.19M games.

![training and validation curves](../assets/motif_20m_v4_curves.png)

---

## 2. Configuration

| Item | Value |
|---|---|
| Model | `attention_autoencoder`, `d512`, 6 enc + 3 dec, 8 heads, `ff1024`, latent 256, `motif_hidden 384`, motif input = window latent |
| Params | 20.68M (encoder, bottleneck, decoder, LM head, motif 459k, metadata ~1k) |
| Batch | micro 64 (`per_rank_batch=32` × 2 ranks) × `--grad-accum-steps 4` = **256** |
| LR | 4e-4 (√ scaling from 2e-4 at batch 64), warmup 200 steps |
| Schedule | 24,168 steps = 6,187,008 windows = one full epoch (corpus: 6,187,113 games) |
| Masking | `p_rect 0.30 / p_skip_gram 0.70`, rect 30–70 % of squares, 10–50 % of boards visible |
| Attention | `native` torch varlen (sm_120), `torch.compile`, grad checkpointing |
| Eval | every 500 steps, 4 batches, motif probe 4 batches, no full eval |
| Logging | every 50 steps |

## 3. Hardware and cost

| Item | Value |
|---|---|
| Instance | vast.ai `64441720` (offer `64068264`), Vietnam |
| GPUs | 2× RTX 5070 Ti 16,303 MiB, sm_120, PCIe x16 |
| Host | 20 cores, 62 GB RAM, 200 GB overlay, ~890 Mb/s |
| Driver / torch | 595.104.02 / CUDA 13.2; torch 2.14.1+cu130 |
| Throughput | **375.5k padded tok/s median** (p10 281k), 11.5 GB VRAM/GPU, GPU 99 % |
| Tokens | 12.67 B padded / ≈7.88 B real |
| Cost | $0.317/h × 10.45 h ≈ **$3.3** (plus ~$0.15 for two short diagnostic pods) |

Gradient accumulation does not change throughput (the model is compute-bound):
it makes each optimizer step 4× longer and 4× larger. `--batch-size` is the
micro-batch; effective batch = `batch_size × grad_accum_steps`
(`src/training/distributed.py:116`), and DDP all-reduce is deferred to the last
micro-batch.

## 4. Data

The optimized repo grew during the session; the run uses the `a147d0b` pin:

| Split | Shards | Games | Positions | Size (features) |
|---|---|---|---|---|
| train | 144 | 6,187,113 | 478.1 M | 29.6 GiB |
| test | 97 | — | — | 3.2 GiB |

The sampler yields **one window per game per epoch**, so 24,168 × 256 = one
epoch with **no game repeated**. A window samples ~19–24 of a game's ~77
positions.

## 5. Training curve

| step | val loss | val acc | recon acc | occ AUC | swap Δ | motif AUC |
|---|---|---|---|---|---|---|
| 500 | 0.6736 | 0.7801 | 0.7782 | 0.8328 | 0.88 | 0.7638 |
| 2,000 | 0.3717 | 0.8702 | 0.8681 | 0.9579 | 2.02 | 0.8670 |
| 5,000 | 0.2841 | 0.8924 | 0.8896 | 0.9729 | 2.45 | 0.9065 |
| 10,000 | 0.2281 | 0.9105 | 0.9097 | 0.9814 | 2.99 | 0.9220 |
| 15,000 | 0.2021 | 0.9189 | 0.9177 | 0.9862 | 3.26 | 0.9304 |
| 20,000 | 0.1896 | 0.9222 | 0.9219 | 0.9878 | 3.44 | 0.9343 |
| 24,168 | **0.1871** | **0.9233** | **0.9228** | **0.9880** | 3.49 | **0.9348** |

- The latent-swap delta (3.49) shows the decoder depends on the bottleneck —
  no posterior collapse.
- Motif AUC plateaus after ~15k steps (0.9304 → 0.9348 over 9k steps) while val
  loss keeps falling: further steps on this corpus mostly refine reconstruction.

## 6. Motif quality by family (final, 8,192 windows)

| family | AUC | n |
|---|---|---|
| MAT | 0.994 | 6 |
| END | 0.982 | 6 |
| STA | 0.975 | 4 |
| KIN | 0.957 | 29 |
| ACT | 0.947 | 30 |
| PAW | 0.945 | 18 |
| **LIN** | **0.850** | 8 |
| **TAC** | **0.840** | 10 |

Overall macro 0.938, 111 features above chance. LIN (lines/diagonals) and TAC
(tactics) are the weak families — relational, per-position properties rather
than material/structure counts.

---

## 7. The motif-probe alignment bug (found and fixed, `e4a0fc0`)

**Symptom.** The in-run `motif_probe_macro_auc` sat at ~0.53 for the whole
first 19k-step run while a fresh readout on the latent reached ~0.76.

**Root cause.** `layout.scalar_channels` maps the 415 scalar **logit positions**
to **schema channel ids**, and the two differ for **116 of 120** binary channels
(e.g. position 39 ↔ schema channel 41). `motif_targets` is stored in schema
order. The training loss selected targets correctly
(`targets.index_select(-1, scalar_channels)`), but the probe selected them with
the raw positions. `b205fc9` had fixed the *logit* side and left the *target*
side on positions, so every logged AUC compared one feature's logits with
another feature's label.

**Evidence.** Scoring identical logits against both label sets on the running
checkpoint: probe mapping **0.5456**, loss mapping **0.8887**. With the fixed
probe at step 10k: **0.8868**.

**Fix.**
- `src/training/motif_probe.py`: new `_binary_target_channels(layout)` =
  `scalar_channels[binary positions]`; targets selected with it.
- Regression tests: one pins the mapping; one is an end-to-end spy model whose
  logits encode the schema channel id (it **fails** on the old code, verified by
  reverting the line); plus a loss-alignment test that fails if the scalar loss
  selects targets by position.
- 56 motif tests pass; ruff clean.

**Consequences.** All `motif_probe_*` lines before `e4a0fc0` are invalid,
including the first 19k-step run (discarded). The Gate G1 document's 0.794 was
measured with the correct mapping and remains valid; its *logged* 0.52 series
was the bug.

---

## 8. Bottleneck intrinsic dimension

7,680 validation windows, clean pass, 20 exact duplicates removed. `z` is
256-dimensional.

| space | dim | PR | r90 | r95 | r99 | top-1 | TwoNN | MLE |
|---|---|---|---|---|---|---|---|---|
| window latent `z` | 256 | **40.0** | 115 | 137 | 162 | 12.5 % | **29.4** | **28.2** |
| pooled position hidden | 512 | 37.3 | 137 | 169 | 234 | 11.6 % | 24.4 | 8.3 |
| token hidden | 512 | 70.8 | 178 | 229 | 337 | 7.1 % | 13.1 | 5.0 |

**Intrinsic dimension ≈ 29** (TwoNN and MLE agree on `z`), with a linear
effective dimension (participation ratio) of 40 and 115/137/162 directions for
90/95/99 % of the variance.

Comparison with the 2M pilot (192-dim latent): PR 10.5, r90 17, r95 21, r99 41,
top-1 24.4 %. The 20M bottleneck uses ~4× the effective dimension and is much
less collapsed; `z` is now as rich as the per-position encoder states, whereas
at 2M the per-position states were 2.6× richer than `z`.

---

## 9. Reconstruction: what the pooled metric hid

`reconstruction_acc_piece` pools visible and masked tokens. Splitting by
visibility and masking mode (512 windows each):

| mode | piece visible | piece masked | empty vis/mask | state vis/mask |
|---|---|---|---|---|
| mixed (the run) | **0.931** | **0.855** | 0.983 / 0.965 | 0.996 / 0.989 |
| rect only | 0.925 | **0.718** | 0.979 / 0.953 | 0.996 / – |
| skip-gram only | 0.933 | 0.886 | 0.984 / 0.967 | 0.998 / 0.989 |

- The pooled 0.8645 is a blend; **visible pieces are 0.93, not 0.99** — piece
  identity is genuinely the hardest token class, not only unidentifiable masked
  content.
- Rect masking destroys masked pieces (0.72); skip-gram is much milder (0.89).

---

## 10. Held-out motif transfer: it works, the head cannot report it

Held-out channels are excluded from the loss, so their output rows receive no
gradient: measured norms **0.55** (held-out, ≈ init 0.58) vs **2.21**
(supervised). The head's held-out AUC (0.463) is therefore a random projection.

Probes trained on the **held-out labels** from frozen features (134k positions,
held-out 30 % of windows):

| readout | held-out macro (8) | supervised macro (108) |
|---|---|---|
| trained head | 0.463 | 0.938 |
| probe on `z` | **0.884** | 0.863 |
| probe on pooled position hidden | **0.922** | 0.906 |

Per channel: MAT-06 0.96/0.999, END-05 0.976/0.997, ACT-25 0.87–0.88/0.92,
KIN-30 0.82–0.86/0.86–0.89, STA-05 0.745/0.794 (z / pooled).

**The representation transfers**; the window bottleneck costs ~0.04 macro
versus per-position states. Independent per-channel output rows with no shared
parameters cannot generalise to unsupervisd channels by construction.

---

## 11. Probe sample size and prevalence are not the TAC/LIN explanation

Trained head, 4-batch (256 windows) vs 8,192 windows:

| probe | n | macro | TAC | LIN |
|---|---|---|---|---|
| 4 batches | 106 | 0.9373 | 0.846 | 0.855 |
| 8,192 windows | 111 | 0.9379 | 0.840 | 0.850 |

Identical. AUC by prevalence (8k): `<1 %` 0.975 (n=17), `1–5 %` 0.926 (18),
`5–20 %` 0.929 (28), `>20 %` 0.935 (48) — rarity is not the cause.

---

## 12. Data and extractor audit

- Semantic audit of **17,761 positions** (240 games, two test shards): decode
  tokens → boards → recompute `extract_features_from_segment` → compare to the
  stored 426-channel rows. **15,634 exact**; mismatches confined to six
  channels.
- **Deferred extractor regression:** `2b3f0e1` changed `LIN-07`
  (`bishop_diagonal_open`) and `ACT-27` (`bishop_outside_pawn_chain`) from
  "pawn anywhere on the diagonal" (the spec) to "first blocker is a pawn", and
  `SPA-12` diverges on multi-queen positions. The pinned dataset predates the
  commit and follows the spec, so the labels used for this run are correct;
  re-running the ETL today would silently change them. Documented in the
  handover as a TODO for another run; do not fix during screening.

## 13. What we got wrong along the way

- The first 19k-step run was launched with an incomplete probe fix; its motif
  numbers are invalid and it was discarded.
- A chain of hypotheses (head under-training, learning rate, label starvation,
  trunk dilution) was built on those invalid probe numbers. None survived the
  controlled measurements: the head learns (0.938), LR/WD/dropout move an
  offline readout by ~0.02, the supervised subset alone supports 0.756, and a
  fresh probe on `z` is *worse* than the trained head.
- The lesson: **verify the measurement path end-to-end against an independent
  reference before drawing conclusions from a metric**, especially when a
  metric disagrees with an offline probe.

## 14. Operational lessons

- `pytorch/pytorch` ships Python 3.10; the repo needs ≥3.11. Use a conda
  Python 3.11 env on vast.ai, install torch 2.14.1+cu130 for sm_120.
- Watchdog completion needs `last.pt.step ≥ --steps`; the training loop saves
  at the final step even when it is not a multiple of `--save-every`
  (`training/loop.py:248`), so the loop terminates cleanly.
- `tail -f | grep` buffers when not a TTY — use `grep --line-buffered` or
  `stdbuf -oL`.
- The local teardown watcher (`/tmp/opencode/shutdown_s20m_v4.sh`) waits for
  completion, syncs and verifies the bucket (`last.pt`, `best_step*`,
  `train.log`), then destroys the instance; on any failure it leaves the pod
  alive. The pod was destroyed at 09:34 UTC, after verification.

## 15. Recommendations

1. **Supervise more positions.** Only ~21 % of training positions get labels
   (5.1 of 23.6 per window); 23 % of windows contribute none. Extend the clean
   second pass from short windows to ~30–50 % of long windows. The head
   demonstrably extracts what it is given; the gate is the limiting factor for
   TAC/LIN.
2. **Per-position readout ablation.** `--motif-input position` (or `z` plus a
   pooled per-position residual) is the only untested explanation for the
   TAC/LIN gap, and per-position states decode held-out motifs 0.04 better.
3. **Replace the transfer metric.** Use a probe on `z` (0.88) instead of the
   untrained held-out head rows; add the visibility-split reconstruction metric
   to the in-run eval.
4. **Piece fidelity is a masking/decoder trade-off.** Ranked below motif work.
   If it matters, reduce the rect share or weight visible tokens; otherwise
   accept 0.93 visible / 0.85 masked.
5. **Data expansion is optional.** One epoch over 144 shards was enough to
   reach the AUC plateau; more data helps the rarest motifs and the main-run
   budget, not the current bottlenecks.

## 16. Artifacts

- Checkpoints: `hf://buckets/patrickfrank1/chesspos-checkpoints/s20m_30k_d512_v4/`
  - `last.pt` — step 24,168, final eval metrics (248 MB)
  - `best_step24000.pt` — best val (0.1871), plus every improvement from
    2,000 → 24,000
  - `train.log`, `watchdog.log`
- Curves: `docs/assets/motif_20m_v4_curves.png`
- Diagnostic scripts (ad-hoc): intrinsic-dimension probe, three-way
  reconstruction/head/readout diagnostic, held-out transfer probe.
