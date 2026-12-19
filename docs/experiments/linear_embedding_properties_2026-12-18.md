# Linear properties of the 64-d position embedding

- **Status:** completed — 15k critical-position linear-probe scan
- **Date:** 2026-12-18
- **Checkpoint:** `data/models/foundation_64d_allmotifs/best_step16000.pt`
- **Embedding:** 64-d bottleneck; raw and L2-normalized compared
- **Script:** [`scripts/analysis/linear_embedding_properties.py`](../../scripts/analysis/linear_embedding_properties.py)
- **Artifacts:** `data/eval/concept_vectors/linear_properties_report.json`,
  `motif_features_f32.npy`, `board_targets.npz`, `piece_codes.npy`
  (git-ignored)

## 1. Setup

- 14,999 unique critical puzzle positions from the cached 15-shard sample
  (same positions/labels as the fork concept-vector experiment).
- 426 motif/board features from the reference motif extractor plus direct
  board targets (piece counts, material balance, turn, castling rights, check,
  en passant) and 64 per-square piece classes (0 empty, 1–12 piece).
- 11,996 train / 3,003 validation hash split. Linear probes use ridge
  regression (closed-form, alpha = 0.01·trace(XᵀX)/d); binary metrics are
  AUROC/AP, continuous metrics are validation R².

## 2. Global geometry

| property | value |
|---|---:|
| raw latent norm, mean ± std | **8.705 ± 0.052** (CV 0.59 %) |
| norm p05 / p50 / p95 | 8.618 / 8.707 / 8.787 |
| mean pairwise cosine (unit vectors) | **0.211** |
| mean resultant length `||mean(unit)||` | **0.460** |
| effective rank, centered unit embeddings | **44.6 / 64** |
| effective rank, centered raw embeddings | 44.6 / 64 |
| variance explained, PC1 / top-10 cumulative | **6.9 % / ~33 %** |

- The raw norm is almost a constant shell (0.6 % coefficient of variation) and
  carries little board information (max |correlation| with any motif/board
  target ≈ 0.27). Normalization therefore does **not** change linear
  decodability: raw and unit medians are identical (continuous R² 0.544,
  binary AUROC 0.906).
- The space is anisotropic (mean pair cosine 0.21) but not low-rank: effective
  rank ≈ 44.6 of 64, with no single dominant PCA axis.

## 3. Board properties are highly linearly accessible

| target | metric | raw / unit |
|---|---|---:|
| white to move | AUROC / AP | **1.000 / 1.000** both |
| total pieces | R² | **0.981 / 0.981** |
| white pieces / black pieces | R² | 0.974 / 0.975 |
| material balance | R² | **0.736 / 0.736** |
| castling rights count | R² | **0.630 / 0.630** |
| in check | AUROC / AP | 0.651 / 0.073 |
| has en passant | AUROC / AP | 0.833 / 0.046 (only 0.13 % positives; noisy) |

Linear readout of the full board (64 independent 13-way ridge classifiers,
argmax per square):

| per-square linear readout | value |
|---|---:|
| mean piece-class accuracy | **87.8 %** |
| median / min / max square accuracy | 87.4 % / 79.5 % / 96.9 % |
| all-empty majority baseline | 71.3 % |
| occupancy accuracy | **88.1 %** |
| exact full-board fraction | **0 / 3,003** |

The bottleneck is therefore much more linearly informative than a pure
semantic embedding: piece counts, material balance, side-to-move and most
individual square occupancies have strong linear readouts. Exact full-board
reconstruction still requires the nonlinear decoder (no validation board was
exact from the linear readout).

## 4. Motif features: binary features are widely decodable, continuous
structure follows material/pawns

- Median over binary motif/Ny targets: **AUROC 0.906**.
- Median over continuous motif targets: **R² 0.544**.
- Top binary features reach **AUROC 1.000**: `MAT-17 queen_present (black)`,
  `END-02 pawnless`, `STA-01 turn`, `KIN-19 king_side_of_board (white)`,
  `MAT-06 bishop_pair (black) 0.999`, `END-05 rook_endgame 0.999`,
  `PAW-20 central_pawn_duo (white) 0.999`.
- Top continuous features are material/pawn structure:
  `MAT-22 total_pieces R²=0.981`, `MAT-07 bishop_count R²=0.976`,
  `MAT-04 pawn_count R²=0.949`, `PAW-29 hole_count R²=0.936`,
  `ACT-30 piece_on_home_square R²=0.932`.
- Tactical/check-type states are weaker linearly: `in_check` AUROC 0.651;
  many motif counts fall below the structural features (continuous median
  R² 0.54).

## 5. PCA axes are chess-interpretable

| axis | variance | strongest correlations (validation) |
|---|---:|---|
| PC1 | 6.9 % | `material_total` −0.88, `total_pieces` −0.85, `piece_count` −0.84 |
| PC2 | 3.7 % | `material_balance` **+0.55**, `material_ratio` ±0.50, `turn` +0.45 |
| PC3 | 3.5 % | `king_side_of_board` −0.39, `king_castled` −0.33, `castling_rights_count` +0.32 |
| PC4 | 3.2 % | `queen_developed` −0.38, `piece_mobility` −0.37, `space` −0.33 |
| PC5 | 2.9 % | `pawn_colour_majority` +0.45, `bishop_square_colours` +0.38 |

The leading linear axes are material/phase (PC1), material balance + turn
(PC2), king safety/castling (PC3), development/mobility/space (PC4), and
pawn/bishop colour complex (PC5).

## 6. Motif concept directions share a low-dimensional subspace

Computed 58 binary-motif mean-difference directions on the normalized training
embeddings:

| property | value |
|---|---:|
| number of binary motif directions | 58 |
| mean absolute off-diagonal cosine | **0.433** |
| median absolute off-diagonal cosine | 0.436 |
| SVD effective rank of the direction matrix | **3.82 / 58** |
| variance explained by PC1 / top-10 | **47.8 % / ~93 %** |

Examples of near-aligned directions: `king_attacked ↔ in_check` (1.000),
`passed_pawn_race ↔ pawn_race_tempo` (0.995), `queen_present ↔
queen_developed` (0.993), `king_centralised ↔ king_on_edge` (−0.993),
`bishop_outside_pawn_chain ↔ bishop_good` (0.992). Even unrelated pairs are
rarely orthogonal (median |cosine| 0.436). This matches the earlier fork/pin
result (cosine 0.917): most motif directions are mixtures of a few shared
tactical/structural axes rather than orthogonal concepts.

## 7. Takeaways

1. **The 64-d bottleneck is a strongly linearly readable board code**, not
   just a semantic similarity space: turn is perfectly separable linearly,
   material/piece counts R² > 0.97, castling R² 0.63, and per-square piece
   class accuracy is 87.8 % from a single linear map. The decoder is still
   needed for exact boards (0 % exact linearly).
2. **Normalization is almost irrelevant for linear information.** The raw norm
   is a very tight shell (CV 0.6 %), which also explains why raw embedding
   arithmetic that doubles norm (A + B) moves sharply out of distribution.
3. **The leading linear axes have clear chess meaning:** material/phase,
   material balance/turn, king safety/castling, development/mobility, and
   pawn/bishop colour.
4. **Individual motif directions are not orthogonal.** Binary motif concept
   directions occupy an effective ~4-dimensional shared subspace with 93 % of
   variance in the top 10 components. If you need a specific concept vector,
   residualize it against controls or train it on matched contrasts.
5. **Best linear targets:** board-level counts/material/side-to-move and
   structural motif flags are easy; check/tactical state and nuanced motif
   counts are significantly harder (e.g. in_check AUROC 0.65).

## 8. Reproduce

```bash
PYTHONPATH=. uv run python scripts/analysis/linear_embedding_properties.py \
  --shards 15 --per-shard 1000 \
  --output-dir data/eval/concept_vectors
```

Requires the cached embeddings from `fork_concept_vector.py` at
`data/eval/concept_vectors/cache.npz`.
