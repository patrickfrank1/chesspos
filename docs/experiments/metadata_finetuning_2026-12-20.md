# Metadata fine-tuning experiments: ratings, game length, and game result (2026-12-20)

- **Status:** completed (results captured; operational artifacts lost — see §7)
- **Date:** 2026-12-20
- **Plan:** [`../plan_metadata_finetuning.md`](../plan_metadata_finetuning.md)
- **Base checkpoint:** `data/models/foundation_64d_allmotifs/best_step16000.pt`
  (step 16,000), 22.4M attention autoencoder, `d_model=512`, 6 encoder / 4
  decoder blocks, 64-d bottleneck.
- **Implementation:**
  - [`src/modeling/metadata_head.py`](../../src/modeling/metadata_head.py)
  - [`src/training/metadata_finetune.py`](../../src/training/metadata_finetune.py)
  - [`src/run/finetune_metadata.py`](../../src/run/finetune_metadata.py)
  - BDD tests: [`test/unit/test_metadata_finetuning.py`](../../test/unit/test_metadata_finetuning.py) (26 passed)

## 1. Executive summary

Three separate game-level tasks were fine-tuned from the production step-16,000
foundation checkpoint:

- **Game result** (3-class: `1-0`, `0-1`, draw) is strong relative to chance:
  accuracies **71.3–73.9 %** against a **47.2 %** majority baseline. Draw
  recall remains poor (~8 %). Unfrozen models consistently beat frozen heads.
- **Game length** has the clearest benefit from fine-tuning: best known test
  result is **14.28 plies MAE / R² 0.606** for the unfrozen
  `bottleneck+motif` arm, versus **26.66** plies MAE for the mean baseline and
  **16.25 / 0.532** for the foundation step-16,000 metadata head.
- **Player ratings** remain weak/moderate. Best known test result is White Elo
  **151.8 MAE / R² 0.192** for the unfrozen `bottleneck+motif` arm, versus
  **165.6** mean-baseline MAE and **159.0 / 0.112** for the foundation
  metadata head. Unfreezing and motif input help compared with the initial
  screen, but the signal is still limited.
- **Longer early-stopping patience** materially helped the unfrozen length
  model (validation plies MAE improved from ~23.6 in the initial screen to
  ~14.1 in the patience-10 rerun). The initial screen's patience-2 setting was
  too aggressive for some arms.
- **Motif vector input** (mean-pooled 426-d extracted position motif features
  concatenated with the 64-d bottleneck → 490-d classifier input) did not show
  a clear, isolated win over longer patience alone. It gives comparable or
  slightly better results for length/ratings, and roughly flat results for
  game result.

## 2. Protocol

### Data and windows

- **Training pool:** 50,000 games from the optimized training token/feature
  tree (`2020-09` shards), loaded through `load_optimized_game_pool`.
- **Validation:** 5,000 disjoint games from a separate training shard
  (`2020-09/batch_0001`).
- **Test:** the 1,300-game held-out `2020-09` pilot test shard
  (`test/lichess_db_standard_rated_2020-09/batch_0000`). The planned larger
  `2023-01` test shard was not used for the completed runs.
- **Input windows:** clean packed windows, **no MLM masking**; foundation
  validation sampling (`p_single=0.15`, `p_few=0.09`, max 30 positions /
  2,048 tokens, seed 17), one deterministic window per evaluation game.
- **Labels:** ratings `white_elo`/`black_elo` normalised as
  `(elo - 1500) / 400` with missing (`0`) masked; length `log1p(n_positions)`,
  reported after `expm1`; result as 3-class CE ignoring missing class `3`.

### Models and arms

- **Task head:** MLP `input_dim -> 256 -> output_dim` with GELU and dropout
  `0.1`; input dim `64` for bottleneck-only, `490` for bottleneck+motif;
  output dims `2` (ratings), `1` (length), `3` (result).
- **Frozen arm:** encoder and bottleneck frozen in eval mode; only task head
  trains.
- **Unfrozen arm:** encoder + bottleneck + head train (head LR `1e-3`,
  encoder/bottleneck LR `1e-5`); decoder frozen and never executed.
- **Motif-vector input:** the 426 reference motif features from the optimized
  feature tree are mean-pooled over valid positions in the window and
  concatenated with the 64-d bottleneck latent.
- **Optimizer:** AdamW, weight decay `0.01`, grad clip `1.0`, bf16 autocast.
- **Runs:** batch size 16 (reduced from the plan's 64 to coexist safely with
  the database pod), 3 epochs max, evaluation every 250 optimization steps.
  Initial screen used `--early-stop-patience 2`; rerun and motif sets used
  `--early-stop-patience 10`.
- **Training hardware:** RTX 4070 SUPER 12 GB vast.ai pod, run with
  `nice -n 19`, `ionice -c 3`, CPU affinity `0–3`, and
  `OMP_NUM_THREADS=2` while the database split/upload pipeline was running.

## 3. Baselines on the 1,300-game pilot test shard

| Target | Baseline | Value |
|---|---|---:|
| Game result | Majority class accuracy | **47.23 %** |
| | Uniform chance | **33.33 %** |
| | Prior cross-entropy | **0.892** |
| White Elo | Mean-prediction MAE / RMSE | **165.55 / 225.49** |
| Black Elo | Mean-prediction MAE / RMSE | **165.28 / 227.00** |
| Game length | Mean-prediction MAE / RMSE | **26.66 plies / 33.65** |

### Foundation metadata-head reference

Measured earlier on the same 1,300-game shard, but using **masked windows** and
a `ply ≥ 10` result slice (not identical to the clean all-window fine-tuning
test protocol; use as context only):

| Target | Metric | step 16,000 | step 63,603 |
|---|---|---:|---:|
| Game result (`ply ≥ 10`, n=1,043) | Accuracy | 72.4 % | 74.1 % |
| | Macro-F1 | 0.545 | 0.580 |
| | White / Black AUROC | 0.856 / 0.861 | 0.876 / 0.878 |
| | Draw AUROC | 0.712 | 0.755 |
| White Elo | MAE / R² | 159.0 / 0.112 | 155.8 / 0.163 |
| Black Elo | MAE / R² | 160.7 / 0.112 | 156.1 / 0.169 |
| Game length | MAE / R² | 16.25 / 0.532 | 14.95 / 0.589 |

## 4. Initial screen — bottleneck only, patience 2

Full test metrics captured from the completed runs:

| Task | Arm | Test result |
|---|---|---|
| **Game result** | Frozen | Accuracy **71.31 %**, macro-F1 **0.537**, draw recall **8.0 %**, CE **0.661** |
| | Unfrozen | Accuracy **73.62 %**, macro-F1 **0.576**, draw recall **12.6 %**, CE **0.607** |
| **Ratings** | Frozen | White MAE **155.1**, R² **0.146**, RMSE **208.4**, Pearson **0.386**; Black MAE **156.3**, R² **0.148**, RMSE **209.5**, Pearson **0.389** |
| | Unfrozen | White MAE **160.7**, R² **0.123**, RMSE **211.2**, Pearson **0.385**; Black MAE **159.0**, R² **0.155**, RMSE **208.6**, Pearson **0.397** |
| **Game length** | Frozen | MAE **20.10 plies**, R² **0.277**, RMSE **28.60**, Pearson **0.648**, pred mean 66.1 vs target 76.9 |
| | Unfrozen | MAE **23.62 plies**, R² **0.200**, RMSE **30.09**, Pearson **0.686**, pred mean 88.1 vs target 76.9 |

The frozen ratings head is only **~6 %** better in MAE than predicting the
mean; game length is **~25 %** better; game result is **+24–26 pp** above
majority accuracy.

## 5. Patience-10 rerun — bottleneck only

All six arms completed cleanly (`rc=0`), but full test metric JSONs were not
captured before the pod was destroyed. Latest/best validation observations:

| Task | Arm | Validation observation |
|---|---|---|
| Ratings | Frozen | best/last logged ~step 5,000–5,250: White/Black MAE **~150.5–151.3 / 151.5–151.6** |
| | Unfrozen | ~step 5,250: White/Black MAE **~148.7 / 148.5** (val loss 0.247) |
| Game length | Frozen | ~step 7,750–8,000: MAE **~17.8–17.9 plies**, R² **~0.42–0.45** |
| | Unfrozen | best ~step 8,750: MAE **~14.1 plies**, R² **~0.626**; last ~step 9,000: 15.8 / 0.617 |
| Game result | Frozen | ~step 9,250: accuracy **~68.4 %**, macro-F1 **~0.531**, draw recall ~10.9 % |
| | Unfrozen | best ~step 9,000: accuracy **~72.2 %**, macro-F1 **~0.546**; latest ~step 9,250: 71.3 % / 0.572 |

The main effect of patience 10 is the large validation improvement of
`length_unfrozen` (from ~23.6 plies MAE in the initial screen to ~14.1).

## 6. Bottleneck + motif vector — patience 10

All six arms completed cleanly (`rc=0`). Test metrics captured from the
monitoring output (some fields were truncated before pod loss):

| Task | Arm | Test result |
|---|---|---|
| **Game result** | Frozen | Accuracy **71.38 %**, macro-F1 **0.539**, draw recall **8.0 %**, CE **0.672** |
| | Unfrozen | Accuracy **73.92 %**, macro-F1 **0.557**, draw recall **8.0 %**, CE **0.602** |
| **Game length** | Frozen | MAE **17.37 plies**, R² **0.493**, RMSE **23.95**, Pearson **0.709** |
| | Unfrozen | MAE **14.28 plies**, R² **0.606**, RMSE **21.13**, Pearson **0.786** |
| **Ratings** | Frozen | White MAE **154.6**, R² **0.139**, RMSE **209.2**, Pearson **0.384** (Black not captured) |
| | Unfrozen | White MAE **151.8**, R² **0.192**, RMSE **202.7**, Pearson **0.450** (Black not captured) |

## 7. Comparison and interpretation

### Best known result by task

| Task | Best known result | Arm / protocol |
|---|---|---|
| Game result | **73.92 % accuracy / 0.557 macro-F1** | motif unfrozen, pilot test |
| Game length | **14.28 plies MAE / R² 0.606** | motif unfrozen, pilot test |
| Player ratings | **White 151.8 Elo MAE / R² 0.192** | motif unfrozen, pilot test |

### Frozen vs unfrozen and motif effect

- **Game result:** unfrozen beats frozen in every set (+1.5–2.3 pp accuracy,
  higher macro-F1, lower CE). Motif input is roughly neutral: motif unfrozen
  73.9 % vs initial unfrozen 73.6 %; motif frozen 71.4 % vs initial frozen
  71.3 %. Draws remain the weak class.
- **Game length:** patience matters more than arm choice in the initial
  screen; after longer training, unfrozen is much better than frozen. Motif
  input improves the frozen model (17.4 vs 20.1 MAE) and matches the strong
  unfrozen patience-10 validation numbers; because matched patience-10 test
  metrics were lost, the isolated motif contribution cannot be separated from
  the extra training.
- **Ratings:** all models remain modest. Longer patience/motif runs improve
  White Elo MAE from ~159–161 to ~152–155, but R² is still only ~0.14–0.19
  and predictions remain heavily shrunk toward the mean.
- **Coverage caveat:** the planned 2023-01 10,784-game test shard was not
  evaluated; results are on the 1,300-game 2020-09 pilot shard and should be
  treated as a screening result.

### Operational notes / lost artifacts

- The database split pipeline initially moved/removed the checkpoint path
  `/workspace/position-db-otb/models/best_step16000.pt`; the motif run failed
  its first launch and was recovered by copying the checkpoint to an isolated
  path under `/workspace/metadata_finetune/models/` (SHA-256 verified).
- The database split completed (`uploaded-verified` at 19:07 UTC), and the pod
  was subsequently destroyed before the metadata checkpoints/logs under
  `/workspace/metadata_finetune/` were synced. The full `best.pt`/`last.pt`
  files, history JSONs, and untruncated test metrics are therefore unavailable;
  only the metrics recorded in this report/experiment monitoring remain.
- Local implementation and tests are intact. To complete a deployable run,
  rerun on a new GPU pod and sync artifacts **before** any database watchdog
  teardown.
