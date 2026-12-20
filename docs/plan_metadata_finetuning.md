# Plan: specialized fine-tuning for ratings, game length, and game result

- **Status:** completed — results in
  [`experiments/metadata_finetuning_2026-12-20.md`](experiments/metadata_finetuning_2026-12-20.md)
- **Date:** 2026-12-20
- **Proposed branch:** `feature/metadata-finetuning`
- **Base checkpoint:** `data/models/foundation_64d_allmotifs/best_step16000.pt`
  (step 16,000 of `foundation_64d_allmotifs`) — 22.4M attention autoencoder,
  `d_model=512`, 6 encoder / 4 decoder blocks, 64-d bottleneck. All
  fine-tuning arms start from this production retrieval checkpoint.
- **Goal:** train three separate specialized metadata models — one for player
  ratings, one for game length, one for game result — that will be served in
  addition to the foundation model, not as replacements for it.
- **Immediate step:** a small paired screen comparing a frozen encoder against
  an unfrozen encoder for each task before committing to a larger run.
- **Outcome:** the initial screen, patience-10 rerun, and bottleneck+motif
  experiment all completed. Results use the 1,300-game 2020-09 pilot test
  shard; full metric JSONs/checkpoints were lost when the GPU pod was destroyed
  after database teardown (see the report). Implemented trainer and BDD tests:
  `src/run/finetune_metadata.py`, `src/training/metadata_finetune.py`,
  `src/modeling/metadata_head.py`, `test/unit/test_metadata_finetuning.py`.

## 1. Why this is a separate model line

The foundation model already has game-level metadata heads (`result`, `Elo`,
`plies`) trained as a small auxiliary term (`w_meta = 0.1` inside the auxiliary
budget). Those heads are serviceable, but they are not the main objective.

A small ad-hoc evaluation on the 1,300-game held-out pilot test shard
(`test/lichess_db_standard_rated_2020-09/batch_0000`) gave:

| Target | Metric | step 16,000 (base) |
|---|---|---:|
| Game result (`ply ≥ 10`) | Accuracy | 72.4% |
| | Macro-F1 | 0.545 |
| | White / Black AUROC | 0.856 / 0.861 |
| | Draw AUROC | 0.712 |
| White Elo | MAE / R² | 159.0 / 0.112 |
| Black Elo | MAE / R² | 160.7 / 0.112 |
| Game length | MAE / R² | 16.25 plies / 0.532 |

The production embedding must stay retrieval-optimal: the final step-63,603
checkpoint regressed retrieval MAP (0.1751 vs 0.1884 at step 16,000), so it is
not the served foundation embedding. The specialized models therefore start
from the production step-16,000 checkpoint, keeping the same base geometry as
the served foundation while adding task-specific fine-tuning on top. The
step-16,000 metadata-head numbers above are the reference baseline; the
step-63,603 numbers are recorded in the experiment notes only as historical
context and are not used for this plan.

The evaluation above used the foundation validation protocol (masked windows).
Phase 0 below re-baselines everything on the clean serving protocol before
any fine-tuning is judged.

## 2. Questions

1. For each of the three tasks, how much does unfreezing the encoder and
   bottleneck improve held-out performance over a frozen-backbone head?
2. Does a specialized fine-tuned model beat the existing foundation metadata
   heads and a simple frozen-latent probe on the same fixed windows?
3. What is the compute/quality trade-off? Frozen models are tiny and cheap to
   serve; unfrozen models require saving a full encoder checkpoint.
4. Which tasks justify a larger fine-tuning run, and which should remain a
   small frozen head or existing foundation head?

## 3. Decisions

| # | Decision | Choice |
|---|---|---|
| D1 | Initialization | **`foundation_64d_allmotifs/best_step16000.pt` (step 16,000)** for specialized models and both arms. This is the production embedding checkpoint; do not modify it or substitute the final step-63,603 checkpoint. Confirm checkpoint step/hash at launch. |
| D2 | Tasks | **One model per task:** (a) ratings: `white_elo` and `black_elo` pair; (b) game length: `n_positions` (plies); (c) game result: 3-class `1-0 / 0-1 / draw`. No multi-task model in this experiment. |
| D3 | Task loss | Ratings: masked MSE on `(elo - 1500) / 400`, masking missing (`0`) Elo per side. Length: MSE on `log1p(n_positions)`, reported after `expm1`. Result: 3-class cross-entropy, ignoring missing result class `3`. |
| D4 | Task head | Small MLP: `64 -> 256 -> out` with GELU and dropout `0.1`; output dims `2` (ratings), `1` (length), `3` (result logits). Identical head in both arms and all tasks. Also record the existing linear metadata-head baseline. |
| D5 | Arms | **Frozen backbone:** encoder + bottleneck in `eval()` / no gradients; train task head only. **Unfrozen backbone:** encoder + bottleneck + head trainable; decoder frozen and not executed. Head LR `1e-3`, encoder/bottleneck LR `1e-5`. |
| D6 | Window input | Clean packed windows with **no MLM masking**: foundation validation-style sampling (`p_single=0.15`, `p_few=0.09`, full window up to 30 positions / 2,048 tokens, seed 17), one deterministic window per evaluation game. Phase 0 also measures the foundation metadata heads on masked vs clean windows and includes a full-window slice. |
| D7 | Split / sample unit | Split by game; never train on the held-out test shards. Primary test set: `test/lichess_db_standard_rated_2023-01/batch_0000` (10,784 games, time-shifted vs the training years). Keep the 1,300-game 2020-09 pilot shard as a continuity check. |
| D8 | Screen budget | Bounded training pool: **50,000 fixed games** sampled across training shards (record shards, row ranges, seed in a manifest), 5,000 disjoint validation games; 3 epochs max, batch 64, bf16, AdamW, weight decay 0.01, grad clip 1.0, eval every 250 steps, early stop after 2 stale evaluations, seed 17. |
| D9 | Selection gate | Pick the unfrozen arm only if it beats frozen on the task's primary validation metric with a meaningful margin and the paired test/bootstrap CI supports it (thresholds in §6). Otherwise keep the frozen task head. |
| D10 | GPU scheduling | The active database ingestion/indexing build has **absolute priority**. Never run training concurrently on that GPU, never kill/pause/restart its processes, and never write into its work dirs. Prefer a separate cheap GPU for the screen; reuse the existing pod only in an explicitly confirmed idle window or after the build completes. |
| D11 | Serving | Fine-tuned metadata models are separate artifacts. Save a task checkpoint manifest (base checkpoint hash, arm, head config, target normalization, window protocol, metrics). Frozen arm stores the task head only and loads the shared foundation encoder at serving; unfrozen arm stores encoder + bottleneck + head (decoder omitted). |
| D12 | Guardrail | These models are specialized metadata predictors, so retrieval coefficient quality is not a deployment gate. Still report any retrieval/motif regression for the unfrozen arm as diagnostic context, and never overwrite the production foundation checkpoint. |

## 4. Phase 0 — baseline and harness

Before training anything, build one fixed evaluation manifest so all arms see
the same windows:

1. **Data manifest.**
   - Train screen: 50,000 games selected deterministically from training
     shards (spread across months; include exact shard names, row indices, and
     `game_id` list hash).
   - Validation: 5,000 disjoint games from separate training shards.
   - Test: full `test/2023-01/batch_0000` (10,784 games), plus the 1,300-game
     2020-09 pilot shard for continuity with the table in §1.
   - Store per-split counts after filtering: all games for length; both-Elo
     present for ratings; valid result for result.
2. **Fixed windows.** Generate one deterministic clean window per game per
   split with the foundation validation sampling and seed 17. Also generate a
   fixed 4-window-per-game robustness set for final checks. Save metadata
   (`game_id`, window start, number of positions, token length) so windows are
   paired across arms and exact duplicate leakage can be checked.
3. **Baselines on the same manifest.**
   - Foundation metadata heads (step 16,000), on clean and masked windows.
   - Frozen-latent linear probe for each task.
   - Task-mean / class-prior baselines (Elo mean MAE, majority result, mean
     plies).
4. **Harness requirements.** Reuse the optimized dataset readers
   (`src/training/window_dataset.py`, `optimized_data.py`) and metrics
   (`src/training/score_metrics.py`). If the new trainer needs reusable
   modules, write failing BDD tests first as required by `AGENTS.md`.

**Output:** `data/eval/metadata_finetune/baseline_metrics.json` plus the
manifest hashes.

## 5. Phase 1 — small frozen vs unfrozen screen

Run the following six arms against the same Phase 0 manifest:

| Task | Frozen arm | Unfrozen arm |
|---|---|---|
| Ratings | `ratings_frozen` | `ratings_unfrozen` |
| Game length | `length_frozen` | `length_unfrozen` |
| Game result | `result_frozen` | `result_unfrozen` |

### 5.1 Frozen arm

- Load the step-16,000 attention autoencoder, freeze the encoder and
  bottleneck, and encode each fixed window once to a cached 64-d latent
  (`float16` or `float32`; cache keyed by checkpoint + manifest hash).
- Train only the MLP task head on cached latents. Because the encoder is not
  executed across epochs, this arm can train on CPU and is very cheap.
- Use 3 epochs max, early stopping on validation loss, batch size 1024 for
  cached latent training (or 256 if preferring exact parity with the unfrozen
  batch; document the choice).

### 5.2 Unfrozen arm

- Start from the same step-16,000 checkpoint.
- Train encoder + bottleneck + task head; keep the decoder frozen and never
  call it. Use grad checkpointing and bf16 autocast on GPU.
- Parameter groups: head LR `1e-3`, encoder/bottleneck LR `1e-5`, AdamW,
  weight decay `0.01`, grad clip `1.0`, batch 64, 3 epochs max, early stop on
  validation loss.
- If unfrozen is materially worse than expected, run a tiny LR check
  (`3e-6`, `1e-5`, `3e-5`) on validation only before rejecting it; do not
  declare frozen the winner because of one unlucky LR.
- One seed (`17`) for the screen. Repeat borderline tasks with seeds `18/19`.

### 5.3 Metrics

- **Ratings:** White and Black Elo MAE, RMSE, R², Pearson/Spearman;
  normalized validation MSE for model selection; mean-baseline MAE/RMSE;
  per-window and per-Elo-band slices.
- **Game length:** `log1p(plies)` MSE for selection; report MAE/RMSE/R² in
  plies (and moves = plies/2); mean baseline.
- **Game result:** validation cross-entropy for selection; accuracy,
  macro-F1, per-class AUROC/AP, confusion matrix, draw recall, predicted class
  calibration/ECE; majority baseline. Report `ply >= 10` slice matching the
  metadata-head protocol and all-window slice.
- **All:** paired bootstrap 95% CIs over test games; report window-length and
  phase slices (opening vs middlegame/endgame); train/val gap; serving
  latency and checkpoint size.

## 6. Phase 2 — decision gate and larger run

For each task independently, select the arm using validation and report test:

| Task | Primary metric | Unfrozen must beat frozen by at least |
|---|---|---|
| Game result | Accuracy / macro-F1 | +1.5 pp accuracy or +0.015 macro-F1; no CE regression |
| Ratings | Mean Elo MAE | −5 Elo MAE and +0.02 R² |
| Game length | Ply MAE | −0.5 ply MAE and +0.02 R² |

Also require the gain to be outside the paired-CI noise and the model to beat
the existing foundation metadata head and frozen linear probe. Borderline
results (CI includes zero or delta below threshold) default to the cheaper
frozen arm.

If the unfrozen arm clears the gate for a task:

1. Train a larger run from the step-16,000 checkpoint using the selected arm
   and task head on a substantially larger game pool (at least 10× the screen
   pool, or the full training split for one epoch), streaming from the
   optimized dataset.
2. Try the short LR grid (`1e-5`, `3e-5`) and optionally 3 seeds on
   validation; early stop on validation loss.
3. Evaluate on the full held-out 2023-01 test shard and the 2020-09 pilot
   shard; report the same metrics and confidence intervals.
4. If the frozen arm wins (or is within noise), no large run is needed:
   either keep the frozen task head or the existing foundation metadata head,
   whichever is better on validation.

## 7. Artifacts and serving contract

Checkpoints and logs:

```text
data/models/metadata_finetune/
  <task>/<arm>/
    best.pt              # task manifest + head; unfrozen also encoder/bottleneck
    last.pt
    metrics.json
    test_metrics.json
    history.json
    val_predictions.npz
    checkpoint.meta.json # base checkpoint step/hash, arm, task, window protocol
```

Sync the same tree to
`hf://buckets/patrickfrank1/chesspos-checkpoints/metadata_finetune/`.

The serving loader must be able to load one task model without changing the
existing foundation checkpoint or vector database. A learned head expects
the same 64-d window latent produced by `encode_latent` on clean tokens; for
the frozen arm the loader reuses the foundation encoder and attaches the
saved task head. Do not reuse the production database vector table for these
task heads.

## 8. GPU and database-build priority protocol

The running database ingestion/indexing process has absolute priority. Every
GPU experiment must follow these rules:

1. **Default to a separate ephemeral GPU** for Phases 0–1. If the active box
   is busy, do not wait on it or touch it.
2. **Before any command on the existing pod**, run read-only checks for active
   ingestion/indexing/watchdog/finalize/upload processes, GPU utilization and
   memory, load average, and free disk. If any build process is active or the
   GPU has non-idle memory use, do not launch training.
3. **No concurrent GPU sharing.** A 12 GB card already peaks near its limit
   during ingestion; a second process risks OOM and slows the build. Wait for
   an explicitly confirmed idle window or for the build to finish.
4. **Never interfere with the build:** no killing, pausing, renicing,
   restarting, altering environment/config, or deleting files under its work
   directories. Keep any experiment files in a separate directory and check
   disk space before downloads/caches.
5. **Teardown only the experiment pod** (if a separate pod was rented). Never
   destroy or stop the production database pod from this workflow.

## 9. Implementation plan

1. Write BDD tests first for any new reusable code:
   - window manifest determinism and pairing;
   - task target construction and missing-label masks;
   - frozen vs unfrozen parameter selection (frozen arm has no encoder grads;
     unfrozen arm has encoder+bottleneck grads and no decoder grads);
   - metric computation and checkpoint manifest fields.
2. Add a focused trainer (preferred over extending `train_game_probe.py`,
   whose current wrapper always unfreezes all and uses fixed 16-position
   score/Elo sequences):
   `src/run/finetune_metadata.py` with `--task {ratings,length,result}`,
   `--arm {frozen,unfrozen}`, `--checkpoint`, `--manifest`, `--output-dir`,
   `--epochs`, `--lr`, `--encoder-lr`, `--seed`, `--device`.
3. Add shared helpers only if they earn reuse:
   - window-manifest builder/loader;
   - task head + task loss/metrics;
   - serving/inference helper that loads a task checkpoint from the
     foundation checkpoint.
4. Run Phase 0 baseline on a separate GPU/CPU, verify paired windows and
   baseline numbers, then launch the six Phase 1 arms. Log wall-clock, peak
   VRAM, throughput, and cost.
5. Write `docs/experiments/metadata_finetuning_2026-12-20.md` with the
   comparison table, decision, and test results. Only then start a larger
   run for tasks that clear the gate.

## 10. Estimated budget

- Phase 0 baselines: hours on CPU/GPU, mostly embedding manifest windows.
- Phase 1: six short runs (frozen arms are cached-latent head training; the
  three unfrozen arms are the only real GPU cost). Estimate roughly 1–3 h on
  a single modest GPU for the screen, depending on box and data loading.
- Phase 2: only for winning tasks; larger runs are expected to be minutes to
  a few hours per task on a 20–25M model with the bounded window format.
- All artifacts are small relative to the foundation checkpoints; the frozen
  arm is negligible (head only).

## 11. Risks and mitigations

| Risk | Mitigation |
|---|---|
| GPU contention/OOM hurts database ingestion | Strict priority protocol in §8; separate pod by default; no concurrent GPU sharing. |
| Frozen vs unfrozen difference is confounded by LR/head capacity | Same head, same windows, same seeds; small LR check for unfrozen before rejecting; repeat borderline seeds. |
| Elo is a player/era attribute; leakage inflates validation | Held-out 2023 test shard; report time-shift results; mask missing Elo; record player-disjoint check as follow-up. |
| Game-level labels from short/early windows are noisy | Paired windows; report window-length and ply slices; evaluate full-window protocol. |
| Draw class is rare and calibration is poor | Report per-class AUROC/confusion/ECE and draw recall; do not hide it behind accuracy. |
| Frozen arm underfits because head is small | Use the same MLP head and compare against linear probe; if frozen head is the limiter, test a larger head before unfreezing. |
| Fine-tuned model does not beat foundation metadata heads | Gate against foundation baselines; if no gain, keep existing heads and avoid serving another model. |
| Data leakage from same games/players | Game-disjoint split and manifest hash; test on held-out test shards only. |
| Experiment code accidentally overwrites production checkpoints/db | Separate output directories/prefixes; explicit manifest paths; never write into DB build dirs. |
