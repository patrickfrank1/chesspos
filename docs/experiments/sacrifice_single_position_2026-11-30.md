# Sacrifice classification from the critical position alone (2026-11-30)

## Status

**Running.** Started 2026-11-30 20:26 UTC on vast.ai instance 63384761
(RTX 6000 Ada, 48 GB). One epoch of the single-position training task.
Artifacts land in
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

Pending.
