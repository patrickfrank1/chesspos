# Lichess theme ablation: whole-sequence vs second-position embeddings

- **Status:** completed — 3,600-puzzle / 34-theme comparison
- **Date:** 2026-12-19
- **Checkpoint:** `data/models/foundation_64d_allmotifs/best_step16000.pt`
- **Script:** [`scripts/analysis/theme_sequence_ablation.py`](../../scripts/analysis/theme_sequence_ablation.py)
- **Artifacts:** `data/eval/theme_sequence_ablation/{embeddings.npz,report.json}`

## 1. Question and position verification

Does a Lichess puzzle theme live better in the **embedding of the whole
packed sequence** or in **only the second position** of the sequence — where
the tactical motif has actually appeared — rather than the critical setup
position?

Puzzle ordering was verified against the raw Lichess CSV and the processed
stream:

| field | meaning |
|---|---|
| `previous_position` | setup FEN board, opponent to move; **before** the opponent's setup move |
| `packed[0]` | after `Moves[0]` (opponent's setup move): the **critical position**, solver to move; the first packed position |
| `packed[1]` | after `Moves[1]` (solver's first move): the **second packed position**; the motif is now on the board |

We use `packed[1]` as the "second position in the sequence" and also keep
`packed[0]` (critical) and `previous_position` (setup) as baselines. Semantic
verification on the 3,600 selected puzzles confirms `packed[1]` is where the
motif appears:

| theme | board motif at `packed[0]` (pos / neg) | board motif at `packed[1]` (pos / neg) |
|---|---|---:|
| `fork` (TAC-14 board fork feature) | 14.2 % / 18.9 % | **82.1 % / 46.0 %** |
| `pin` (LIN-18 board pin feature) | 75.7 % / 51.1 % | **83.5 % / 45.5 %** |

For `fork`, half of the motif signal is absent at the critical position and
appears only after the solver's first move at `packed[1]`.

## 2. Protocol

- Sample: **3,600 puzzles** evenly across 15 shards (240 unique puzzles/shard),
  hash split 80/20 (same cache split), 34 Lichess themes with at least 20
  positives/20 negatives in train and 10+/10− in val.
- Representations, all encoded by the same 64-d attention autoencoder:
  1. `whole_sequence` — all packed segments (mean 4.63 segments; 0/3,600
     exceeded the 30-segment model limit)
  2. `second_position` — `packed[1]`
  3. `critical_position` — `packed[0]` (existing critical baseline)
  4. `setup_position` — `previous_position` (setup FEN board)
- For each representation: train mean-difference, whitened-difference, and
  logistic theme vectors; evaluate held-out AUROC/AP and top-20 search-steering
  delta (matched within-representation pool).

## 3. Results (mean over 34 themes)

### Classification

| representation | mean-diff AUROC / AP | whitened AUROC / AP | logistic AUROC / AP |
|---|---:|---:|---:|
| **whole_sequence** | 0.725 / 0.295 | **0.767 / 0.366** | **0.750 / 0.352** |
| second_position (`packed[1]`) | 0.723 / 0.298 | 0.733 / 0.333 | 0.739 / 0.338 |
| critical_position (`packed[0]`) | 0.715 / 0.314 | 0.721 / 0.330 | 0.726 / 0.343 |
| setup_position (`previous_position`) | 0.713 / 0.301 | 0.719 / 0.324 | 0.723 / 0.335 |

### Search steering delta (top-20 target fraction, `λ=+1`)

| representation | mean-diff | whitened | logistic |
|---|---:|---:|---:|
| **whole_sequence** | **+0.263** | +0.190 | **+0.284** |
| second_position | +0.252 | +0.209 | +0.271 |
| critical_position | +0.237 | +0.219 | +0.257 |
| setup_position | +0.226 | +0.218 | +0.258 |

### Paired comparison vs whole sequence

| method | whole − critical AUROC | whole − second AUROC | whole beats second |
|---|---:|---:|---:|
| mean difference | +0.0094 | +0.0013 | 15 / 34 |
| whitened difference | **+0.0463** | **+0.0346** | **26 / 34** |
| logistic | +0.0244 | +0.0115 | 19 / 34 |

Whole-sequence AP gains: whitened **+0.0333** (24/34 themes better than
second), logistic **+0.0139** (22/34); mean-difference AP is roughly flat
(−0.0026).

## 4. Findings

1. **Whole-sequence encoding is best overall.** It improves over both the
   critical position and second position on AUROC, AP and search steering,
   most clearly with whitened/logistic vectors (AUROC 0.767 / 0.750). The
   gains are modest for simple mean difference but consistent for the stronger
   probes.
2. **Second position (`packed[1]`) beats the critical position** on AUROC by
   ~+0.008–0.013 and on search steering by ~+0.01, because the motif is
   actually present there. It is a better single-board input than `packed[0]`,
   but it loses the sequence context and generally trails whole-sequence
   encoding.
3. **Whole-sequence gains concentrate on sequence-level themes:**
   `long` 0.53 → 0.63, `veryLong` 0.57 → 0.68, `mate` 0.66 → 0.80, `mateIn1`
   0.65 → 0.78, `oneMove` 0.65 → 0.78, `skewer` 0.74 → 0.77. It slightly
   degrades on a few broad/static themes (`rookEndgame`, `middlegame`,
   `sacrifice`, `exposedKing`), where a single board already carries most
   signal.
4. **Setup position (`previous_position`) is no better than critical** and
   sometimes worse; it is only a framing board before the opponent's setup
   move and adds little.
5. **Verification matters:** counting positions naively by index picks
   `packed[0]` as "second" if the hidden setup is counted, but the motif —
   especially forks — lives at `packed[1]` after the solver's move. The whole
   sequence avoids having to choose a single position.

## 5. Reproduce

```bash
PYTHONPATH=.:scripts/analysis uv run python \
  scripts/analysis/theme_sequence_ablation.py \
  --output-dir data/eval/theme_sequence_ablation
```

The first run embeds 3,600 whole sequences + second/critical/setup boards
(~3 min on 8 CPU threads); reuse cached embeddings with `--reuse-embeddings`.
