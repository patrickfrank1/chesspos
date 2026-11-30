# Sacrifice classification from the critical position alone (2026-11-30)

## Status

**Complete.** Ran 2026-11-30 20:26–20:54 UTC on vast.ai instance 63384761
(RTX 6000 Ada, 48 GB), ~28 min / ~$0.3. Artifacts:
`hf://buckets/patrickfrank1/chesspos-checkpoints/downstream/ae8x4_run/ae8x4/sacrifice_position/`.

## Question

The windowed sacrifice run
([`autoencoder_8x4_finetune_2026-11-30.md`](autoencoder_8x4_finetune_2026-11-30.md))
trained on contiguous subsequences of a puzzle and reached PR-AUC 0.4501 /
AUROC 0.8273. This ablation removes the sequence: the model sees **one board**
— the position where the solver has to find the move — and must classify the
puzzle theme. It answers whether the window context was carrying the task or
whether the critical board is enough.

## Where the critical position lives (verified)

The Lichess CSV stores the board *before* the opponent's setup move in `FEN`,
and `Moves` starts with that setup move. `PuzzleDataset.parse_puzzle` applies
every move and packs the results, so the processed row is:

| field | content |
|---|---|
| `previous_position` | the setup board (`FEN`), opponent to move |
| `packed[0]` | after `Moves[0]` — **the critical position, solver to move** |
| `packed[1]` | after `Moves[1]` — the solution has already been played |
| `packed[i]` | after `Moves[i]` |

So "the second position" in the sense of "the setup is first, the first move
leads to the labelled position" is `packed[0]`, not `packed[1]`: the setup
board is stored separately and is not part of `packed`.

Checked on six puzzles from the first parquet shard against the raw CSV
(`scripts/analysis/verify_puzzle_order.py`), four of them `sacrifice=1`:

| check | result |
|---|---|
| `previous_position == encode(FEN)` | true for 6/6 |
| `packed[i] == encode(board after Moves[i])` for every segment | true for 6/6 |

Two of the confirmed examples:

| puzzle | sacrifice | setup FEN | `Moves[0]` (setup) | `Moves[1]` (solver) | `packed[0]` |
|---|---|---|---|---|---|
| `001h8` | 1 | `2r3k1/... b - - 5 34` | `Be2` | `Qxh7+` | `2r3k1/... w - - 0 1` |
| `002e5` | 1 | `r2q4/... b K - 1 21` | `Kg8` | `Qc4+` | `r2q2k1/... w K - 0 1` |

`packed[0]` is therefore the position in which the sacrificing move is to be
found, and the target is the puzzle's `sacrifice` theme.

## Protocol

- Checkpoint: `run_ae_d512l8d4_nodca_100k/best_step86000.pt`, full fine-tune
  (`--feature full --unfreeze-all`: encoder blocks + attention bottleneck + head).
- Input: **one** position per sample, `packed[0]`, packed as
  `CLS + 67-token segment + SEP` (68 tokens).
- Data: the same 6.16M-puzzle corpus and hash-based 90/10 puzzle split as the
  windowed run (train 5,541,160 / val 616,181). Every puzzle has at least one
  packed position, so index 0 is usable for all of them.
- Sampling: `SinglePositionPlanner` keeps the windowed run's 50/50 ratio — all
  negatives once per epoch, positives drawn with replacement to match, so one
  epoch is 10.24M samples (5.12M negatives + 5.12M positives).
- Optimisation: batch 256, encoder lr 1e-5, head lr 1e-3, weight decay 0.01,
  bf16, flash-attn, one epoch.
- Validation: one position per held-out puzzle (616,181 samples), natural 7.6 %
  prevalence; PR-AUC (primary), AUROC, F1 at the validation-optimal threshold.

Note the evaluation sets differ: the windowed run scored **every position** of
every held-out puzzle (2.85M samples), while this run scores exactly the
critical position once per puzzle. The critical-position measurement is the
cleaner one and is also the harder one, since later positions already show the
material imbalance.

## Results

Validation: one critical position per held-out puzzle (616,181 samples,
7.56 % positive).

| metric | value |
|---|---:|
| PR-AUC | **0.5694** |
| AUROC | **0.8990** |
| F1 (val-optimal threshold) | 0.5231 |
| precision / recall | 0.5498 / 0.4988 |
| accuracy | 0.9318 |
| threshold | 0.836 |
| train / val loss | 0.4198 / 0.3709 |

PR-AUC is 7.5× the prevalence; accuracy now clears the always-negative
baseline (0.924).

### The control that matters

The windowed run's 0.4501 was measured over **every** position of each
held-out puzzle, which is a different (and easier) evaluation set. To separate
the training task from the evaluation set, both checkpoints were scored on the
identical critical-position plan (`single_position_control.json`):

| checkpoint | training input | PR-AUC | AUROC | F1 |
|---|---|---|---:|---:|---:|
| windowed run, `sacrifice/best.pt` | contiguous subsequences | 0.3027 | 0.7528 | 0.2978 |
| **this run, `sacrifice_position/best.pt`** | **one critical position** | **0.5694** | **0.8990** | **0.5231** |

Training on the position that is actually being classified nearly doubles
PR-AUC (+0.267) and adds +0.146 AUROC at identical inference cost. The
windowed model also loses 0.15 PR-AUC when it is evaluated at the critical
position instead of over the whole solution (0.4501 → 0.3027), which confirms
that the later positions in a puzzle are easier: by then the sacrificed
material is already off the board.

![PR and ROC curves](figures/sacrifice_curves_ae8x4.png)

### Against the other sacrifice results

| model / task | eval set | PR-AUC | AUROC |
|---|---|---|---:|---:|
| 20M transformer, full FT, 1M windows | all positions | 0.455 | 0.834 |
| 8:4 AE, full FT, windows, full corpus | all positions | 0.450 | 0.827 |
| 8:4 AE, full FT, windows | critical position | 0.303 | 0.753 |
| **8:4 AE, full FT, critical position** | **critical position** | **0.569** | **0.899** |
| frozen 20M transformer, full corpus | all positions | 0.224 | 0.712 |
| frozen 20M AE, per-position (`ae20m`) | per position | 0.288 | 0.745 |

The first two rows are not directly comparable to the last two (different
evaluation sets), but the ordering is unambiguous: a model trained on the
classification input beats every window-trained variant when both are scored
on the same board.

## Reading

- The task is largely **local**: the critical board carries the signal, and
  pooling a multi-position window into one 256-d latent actively hurts,
  because the label is a property of one position but the training target is
  attached to the whole subsequence.
- The window formulation also spent capacity on sequence structure that the
  label does not need. At 28 min for a full-corpus epoch, the single-position
  task is ~2× cheaper per epoch and far stronger.
- If a deployment wants one classifier for arbitrary positions (not just the
  puzzle's critical one), this recipe is the right one: train and evaluate on
  the same kind of input.

## Artifacts

- `ae8x4/sacrifice_position/{best.pt,last.pt,metrics.json}` — 106 MB each,
  checkpoint carries `single_position=true`, `position_index=0`,
  `planner_state.epoch=1`.
- `ae8x4/single_position_control.json` — both checkpoints scored on the
  identical critical-position plan.
- `position.log` — full training log.
- Code: `SinglePositionPlanner`, `build_single_position_plan` and
  `--single-position/--position-index` (`afa7cda`), launcher task
  (`5969ae5`), ordering check `scripts/analysis/verify_puzzle_order.py`.
