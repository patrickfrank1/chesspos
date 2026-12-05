# Experiment documentation

This directory collects training and analysis experiments. Plans, designs, and
runbooks stay in `docs/`.

## Current status

The Perceiver 6M line is **paused**, not because the forward pass is broken but
because the content embedding does not learn material. A visible-content identity
loss is now implemented on the transformer path, but the recommended next step is
a simpler single-tower contrastive baseline with validated hard negatives. See
[text_embedding_survey_and_simplification_2026-11-10.md](text_embedding_survey_and_simplification_2026-11-10.md)
for the full analysis and plan.

A new line ran the attention autoencoder that compresses each packed window into
a single 512-d bottleneck and reconstructs every token from it. The 6M run was
**stopped at step 42,000** after validation plateaued; the post-mortem traces
the plateau to the frequency weighting (empty squares were 4.9% of the loss
weight but 88% of the errors) plus the 512-d latent capacity, not to the data.
A 20M-parameter follow-up with a 1024-d latent and rebalanced weights then ran
to step 81,600 and was **stopped on 2026-11-23**. A full re-evaluation on a
4,096-position pool showed the extra capacity was real: material R² rose from
**0.463 (6M/512-d)** to **0.750 (20M/1024-d)** and plateaued from ~56k; the
1,024-position training probes that suggested a late decline were noise. A
frozen downstream evaluation then placed the bottleneck ahead of every earlier
frozen checkpoint: score R² **0.051 vs 0.023**, decisive AUC **0.645 vs 0.587**;
sacrifice PR-AUC **0.288 vs 0.203**, AUROC **0.745 vs 0.697**. A clean
pack-size sweep reconstructs 30 positions at **0.969** (6M: 0.753), so the
1,024-d latent is not the remaining constraint. Fine-tuning the whole
autoencoder lifts score to R² **0.068 / AUC 0.666** (past the material
baseline) and sacrifice to PR-AUC **0.341 / AUROC 0.775**. See
[attention_autoencoder_6m_2026-11-22.md](attention_autoencoder_6m_2026-11-22.md).

## Theme-classifier sweep and mate hierarchy (2026-12-05)

The 8:4 autoencoder was fully fine-tuned for every one of the 73 Lichess puzzle
themes on the critical position. The flat sweep finished **73/73** with no
failures; a 24-child mate hierarchy then improved every mate subtype. Key
numbers: flat mean PR-AUC **0.4643** / median AUROC **0.9700**; hierarchy mean
full-validation PR-AUC **0.5338** vs flat **0.3440** (+0.1898), with all 24
children improving. Raw 50/50 probabilities were badly calibrated (ECE up to
0.41), so a prior shift to the natural prevalence is now part of the recipe and
reduces median ECE from 0.0978 to 0.0009 (70/73 themes improve). See
[theme_classifier_sweep_2026-12-01.md](theme_classifier_sweep_2026-12-01.md).

The next planned experiment asks whether mean critical-position embeddings can
serve as a simple nearest-neighbour theme classifier. See
[embedding_prototype_nn_2026-12-05.md](embedding_prototype_nn_2026-12-05.md).

## 8:4 autoencoder downstream results (2026-11-30)

All four sacrifice variants train the same 6.16M-puzzle corpus and differ in
the input and readout; the score run is a separate head on the same encoder.
Only the last three rows are directly comparable (identical 616k-position
validation plan).

| run | input | eval set | params trained | PR-AUC | AUROC | F1 |
|---|---|---|---|---:|---:|---:|
| [windowed](autoencoder_8x4_finetune_2026-11-30.md) | packed subsequences | all positions (2.85M) | enc + bottleneck + head | 0.4501 | 0.8273 | 0.4377 |
| [windowed](autoencoder_8x4_finetune_2026-11-30.md) | packed subsequences | critical position (616k) | enc + bottleneck + head | 0.3027 | 0.7528 | 0.2978 |
| [critical position](sacrifice_single_position_2026-11-30.md) | one position (`packed[0]`) | critical position (616k) | enc + bottleneck + head | 0.5694 | 0.8990 | 0.5231 |
| [decoder head](sacrifice_decoder_head_2026-11-30.md) | one position (`packed[0]`) | critical position (616k) | enc + bottleneck + **decoder** + head | **0.5774** | **0.9018** | **0.5312** |

![Sacrifice PR and ROC curves](figures/sacrifice_curves_ae8x4.png)

Score regression (200k games, 3 epochs, held-out 20k-game test split): R²
**0.1201**, decisive AUC **0.6984**, MAE 0.7866 — against 0.065 / 0.656 / 0.835
for an affine material baseline.

Take-away: the input/task alignment is worth +0.267 PR-AUC on the same
evaluation; putting the head on the decoder adds +0.008 (inside noise) at 35 %
more compute. The window bottleneck is a handicap for per-position labels;
decoder depth is not the fix.

## Experiment reports

| Date | Report | Topic | Outcome |
|---|---|---|---|
| 2026-12-05 | [Theme-classifier sweep and mate hierarchy](theme_classifier_sweep_2026-12-01.md) | Full fine-tune of the 8:4 autoencoder for all 73 puzzle themes, then a parent→child mate hierarchy | Flat **73/73**, mean PR-AUC 0.4643 / median AUROC 0.9700. Hierarchy improves all 24 mate children: mean full-val PR-AUC **0.5338** vs **0.3440** flat (+0.1898). Prior correction cuts median ECE 0.0978 → 0.0009 (70/73 themes improve). |
| 2026-11-30 | [Sacrifice head on the decoder readout](sacrifice_decoder_head_2026-11-30.md) | Head on the 8:4 autoencoder's decoder output, so the label trains encoder + bottleneck + decoder; leak-free because the decoder never sees the token ids | **PR-AUC 0.5774 / AUROC 0.9018** vs 0.5694 / 0.8990 for the latent head — a gain inside seed noise, at ~35 % extra time. Whole stack trains stably; the readout is not the bottleneck. |
| 2026-11-30 | [Sacrifice from the critical position alone](sacrifice_single_position_2026-11-30.md) | Single-position input ablation of the 8:4 autoencoder: `packed[0]` only, full 6.16M corpus, one epoch | **PR-AUC 0.569 / AUROC 0.899** at the critical position, vs 0.303 / 0.753 for the window-trained model on the same set (+0.267 PR-AUC). Ordering verified against the raw CSV. |
| 2026-11-30 | [Full fine-tune of the 8:4 autoencoder](autoencoder_8x4_finetune_2026-11-30.md) | Every parameter of the 8:4 / latent-256 attention autoencoder trained on sacrifice classification (full 6.16M corpus) and score regression (200k games) | Score held-out R² **0.120** / AUC **0.698** (vs 0.065 / 0.656 material baseline). Sacrifice PR-AUC **0.450** / AUROC **0.827** (vs 0.224 / 0.712 frozen). One epoch sacrificed; three for score, best at epoch 2. |
| 2026-11-22 | [Attention autoencoder, one 512-d bottleneck per window](attention_autoencoder_6m_2026-11-22.md) | Single latent per packed window, latent-only decoder, full-sequence reconstruction, 6M params | Stopped at 42k/100k (val loss 1.57 → 0.7415, masked acc 0.33 → 0.650). Plateau = loss/metric mismatch: 88% of errors are empty squares, only 4.9% of loss weight; +3.5 EMPTY bias lifts accuracy to 0.861. 512-d latent caps 30-position reconstruction at 0.753. 20M/1024-d follow-up proposed. |
| 2026-11-23 | [Attention autoencoder, 20M / 1024-d follow-up](attention_autoencoder_6m_2026-11-22.md#results-20m-run-stopped-at-81600) | 20.39M params, 1024-d latent, `balanced-v1` weights, 50/50 rect/skip-gram masking, batch 128 | Stopped at 81.6k/100k. `val_loss` 0.7443 → 0.5022, `val_acc` 0.8087 → 0.9093. Full re-eval on 4,096 positions: material R² **0.750 [0.736,0.765]** vs **0.463** for the 6M/512-d at the same protocol; plateau from ~56k. Capacity added linear material information (PC2 0.14 → 0.37), not tighter neighbourhoods. |
| 2026-11-23 | [Downstream probes on the 20M bottleneck](attention_autoencoder_6m_2026-11-22.md#downstream-probes-on-the-bottleneck-2026-11-23) | Frozen bottleneck embeddings for game-score regression and sacrifice classification | Score held-out R² **0.051 ± 0.004**, decisive AUC **0.645** (previous frozen best 0.023 / 0.587; material baseline 0.068 / 0.655). Sacrifice PR-AUC **0.288**, AUROC **0.745** (previous frozen best 0.203 / 0.697). One epoch is optimal; the proxy overfits after it. |
| 2026-11-24 | [Fine-tuned downstream arms on the 20M bottleneck](attention_autoencoder_6m_2026-11-22.md#fine-tuned-downstream-arms-2026-11-24) | Full autoencoder fine-tuning (encoder + bottleneck) for score and sacrifice | Score test R² **0.0681**, AUC **0.6662**, MAE **0.7982** (clears the material baseline 0.0675 / 0.6549 / 0.829). Sacrifice PR-AUC **0.341**, AUROC **0.775**. Gains over frozen: +0.017 R² and +0.053 PR-AUC; headroom is smaller than the transformer trunk but the frozen start is much stronger. |
| 2026-11-15 | [Downstream probes: sacrifice classification and position score regression](downstream_probes_2026-11-15.md) | Frozen, last-block, and full-model fine-tuning of `run_20m_lazy` and `run_6m_isolated` on two downstream tasks | Score: frozen AUC 0.587 vs 0.656 for a material baseline; full fine-tuning lifts them to 0.713 / 0.700. Sacrifice (1M subset): frozen PR-AUC ~0.20; full fine-tuning lifts 20m to 0.455 / 6m to 0.387 (AUROC 0.834 / 0.802). Pooling is irrelevant; adaptation is the lever. |
| 2026-11-10 | [Perceiver 6M: LR schedule collapse and validation drift](perceiver_6m_lr2e4_2026-11-10.md) | Segment-aware Perceiver IO, LR-schedule extension, NCE guard, resume data replay | First run exploded at ~33.4k; resume run stayed stable but val drifted and material R² stayed negative. Stopped at 41.5k. |
| 2026-11-10 | [Text embedding survey and simplified chess embedding plan](text_embedding_survey_and_simplification_2026-11-10.md) | MTEB/embedding-model patterns, chesspos mapping, hard-negative validation | Recommends a single-tower contrastive baseline, validated hard negatives, large batches, and staged training. |
| 2026-11-09 | [Perceiver content-embedding collapse](analysis_perceiver_content_collapse_2026-11-09.md) | Shared latent readout and large segment embedding | Root-caused a constant-direction collapse; fixed with small segment-embedding init and decoded-slot attention pooling. |
| 2026-11-09 | [run_6m_isolated plateau](analysis_run_6m_isolated_plateau_2026-11-09.md) | Transformer baseline, content-isolated InfoNCE | Lost material in deeper layers because visible content positions lack identity supervision. |
| 2026-10-25 | [Tiny objective sweep](experiment_objective_sweep_2026-10-25.md) | VICReg, invariance, InfoNCE, masking | Selected the current auxiliary objective mix. |
| — | [Previous experiments](previous_experiments.md) | Earlier embedding approaches | Historical notes on representation and pooling experiments. |
| — | [UMAP embedding structure](umap_embedding_structure.md) | Embedding geometry analysis | UMAP analysis of chess-position embeddings and failure modes. |

## Artifacts

Checkpoints, logs, eval histories, and run scripts are synced to:

```text
hf://buckets/patrickfrank1/chesspos-checkpoints/
```

Relevant Perceiver 6M prefixes:

- `run_perceiver6m/`
- `run_perceiver6m_lr2e4/`
- `run_perceiver6m_collapsed_20261109T232217Z/`
- `run_perceiver6m_latentcollapse_20261109T232839Z/`
- `run_perceiver6m_maxseg128_failed_20261109T230652Z/`

Attention autoencoder runs:

- `run_ae_6m_100k/` — `last.pt` (step 42k), `best_stepNNNNN.pt`, `.meta.json`
  sidecars
- `run_ae_6m_100k_logs/` — `train.log`, eval plots, neighbour reports
- `run_ae_20m_100k/` — `last.pt` (step 81,000), `best_step80000.pt`,
  `.meta.json` sidecars, `train.log`
- `run_ae_20m_100k_logs/` — eval history/metrics, PCA plot, neighbour reports,
  watchdog and process logs
- `run_ae_20m_100k_logs/evals/` — full `best_step80000` evaluation (1,024 and
  4,096-position probes, metrics JSON, neighbour reports, PCA plot)
- `run_ae_20m_100k_logs/evals/sweep/` — 6M-vs-20M checkpoint sweep on a fixed
  4,096-position pool
- `run_ae_20m_100k_logs/evals/pack_size/` — clean 1–30 position reconstruction
  sweep on the 20M bottleneck
- `downstream/ae20m/` — frozen bottleneck probes: score (`models/`, `evals/`),
  sacrifice classifier, metrics JSON and predictions
- `downstream/ae20m_finetune/` — fine-tuned arms: score checkpoints/eval,
  sacrifice classifier, metrics

Downstream fine-tunes of the 8:4 autoencoder:

- `downstream/ae8x4_run/ae8x4/score/` — score probe (`best.pt`, `last.pt`,
  `metrics.json`, `predictions.npz`)
- `downstream/ae8x4_run/ae8x4/score_test/` — held-out 20k-game test eval
- `downstream/ae8x4_run/ae8x4/sacrifice/` — sacrifice classifier checkpoints
  and `metrics.json`
- `downstream/ae8x4_run/ae8x4/sacrifice_position/` — single-position ablation
  checkpoint and `metrics.json`
- `downstream/ae8x4_run/ae8x4/sacrifice_decoder/` — decoder-readout arm
  checkpoint, `metrics.json`, attribution reports
- `downstream/ae8x4_run/run.log` — full fine-tune log

## Recurring failure modes

1. **Embedding collapse to a common direction.**
   - Monitor `mean_top10_cosine`, `mean_random_pair_cosine`, and NCE against
     `ln(batch_size)`.
   - VICReg centered variance and invariance alone do not prevent a large
     common additive component.
2. **Train-loss explosion after LR-schedule changes.**
   - Changing `--steps` changes the cosine schedule.
   - A 200k schedule kept LR ~1.6x higher at 30k than the original 72k schedule.
3. **Validation drift and repeated data.**
   - Large streaming resume steps are expensive to fast-forward.
   - Disabling resume skip avoids the wait but replays earlier data.
4. **Material is missing from the pooled content vector.**
   - Per-token information can exist while the pooled retrieval embedding lacks
     a usable material axis.
   - This is a lossy-embedding property, not a requirement for full
     reconstruction. Store FEN/metadata and use filters/heads for material-aware
     tasks; add reconstruction only for generation/editing.
5. **A weighted loss can optimise a different metric than the one you report.**
   - Inverse-frequency weighting made empty squares 4.9% of the loss but 88% of
     the errors; `val_acc` was 21 points below the calibrated accuracy.
   - Log per-class accuracy, calibrated accuracy, and occupancy AUC, not just
     the argmax of the weighted logits.

## Next experiment checklist

- [x] Post-mortem the 6M plateau and stop the run (42k/100k).
- [x] Add the `balanced-v1` per-token weight preset (`--token-weight-preset balanced-v1`).
- [ ] 20M run: d512 / 4+3 / latent 1024 / rebalanced token weights.
- [ ] Memory probe for the 20M batch size before launching.
- [x] Add visible-content identity loss (implemented in `e0941d8`; not trained yet).
- [ ] Build a one-board pair dataset with positives and candidate hard negatives.
- [ ] Add a hard-negative validation/filtering layer.
- [ ] Train a single-tower CLS-pooled contrastive baseline.
- [ ] Add material auxiliary head on the pooled content embedding.
- [ ] Run short 10k–20k comparisons with eval every 1k–2k.
- [ ] Add a validation-loss / material-R² early-stop guard.
- [ ] Implement fast resume-data skipping for streaming shards.
