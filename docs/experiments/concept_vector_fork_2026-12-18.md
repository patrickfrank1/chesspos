# Concept vectors in the 64-d embedding: can we find a "fork" vector?

- **Status:** completed — first 15k-position probe and steering evaluation
- **Date:** 2026-12-18
- **Checkpoint:** `data/models/foundation_64d_allmotifs/best_step16000.pt`
- **Embedding:** raw 64-d bottleneck latent; normalized copy for concept
  geometry / classification / nearest-neighbour evaluation
- **Script:** [`scripts/analysis/fork_concept_vector.py`](../../scripts/analysis/fork_concept_vector.py)
- **Artifacts:** `data/eval/concept_vectors/{cache.npz,report.json}`
  (git-ignored)

## 1. Question

Can we construct a single vector in the 64-d embedding space that represents
**fork**?

Candidate constructions:

1. **Average of positive positions** (prototype / point).
2. **Difference of class means** (`mean_pos − mean_neg`).
3. **Paired difference from a very similar opposite board**
   (`x_pos − x_nearest_neg`, averaged over positives) — analogous to
   subtracting a pin position from a similar non-pin position.
4. **Supervised linear probe** (logistic regression direction).
5. As an "entirely different approach", also test the **pin** direction as a
   control and measure specificity, residualization and decoder steering.

## 2. Data and labels

- Sampled 15 shards × 1,000 puzzle rows = **14,999 unique critical-position
  boards** (first token segment of each packed puzzle stream; 1 duplicate
  removed by exact segment bytes).
- Hash split: **11,996 train / 3,003 validation** (`split_for_puzzle`).
- Labels from the reference motif extractor (`src/dataset/motifs.py`):
  - **board fork** — `TAC-14 forks` (white + black) > 0: prevalence
    **17.9 %**
  - **board pin** — `LIN-18 pins` (white + black) > 0: prevalence **51.5 %**
  - **knight fork** — `ACT-14`: prevalence **2.7 %**
  - Puzzle-level theme labels (`fork`, `pin`) were kept for transfer checks.

## 3. Held-out classification results

All scores are cosine/projection scores on L2-normalized validation
embeddings; AUROC and AP (PR-AUC) on 3,003 validation boards.

### Fork

| vector construction | AUROC | AP | prevalence |
|---|---:|---:|---:|
| positive mean prototype | 0.5465 | 0.2138 | 0.180 |
| mean difference (`mean_pos − mean_neg`) | 0.7100 | 0.3015 | 0.180 |
| paired nearest-negative difference | 0.6866 | 0.3071 | 0.180 |
| paired nearest-negative difference (unit diffs) | 0.6895 | 0.3102 | 0.180 |
| logistic regression probe | **0.7440** | **0.3526** | 0.180 |

### Pin (control)

| vector construction | AUROC | AP | prevalence |
|---|---:|---:|---:|
| positive mean prototype | 0.5268 | 0.5649 | 0.519 |
| mean difference | 0.7479 | 0.7124 | 0.519 |
| paired nearest-negative difference | 0.7182 | 0.6805 | 0.519 |
| paired nearest-negative difference (unit diffs) | 0.7211 | 0.6827 | 0.519 |
| logistic regression probe | **0.7673** | **0.7452** | 0.519 |

### Specificity / cross-motif checks

| check | result |
|---|---:|
| cosine(fork mean-diff, pin mean-diff) | **0.917** |
| fork mean-diff scored on pin labels | 0.7356 AUROC / 0.6990 AP |
| pin mean-diff scored on fork labels | 0.6902 AUROC / 0.2783 AP |
| fork mean-diff on knight-fork labels | 0.7203 AUROC / 0.0593 AP (prev 2.8 %) |
| fork mean-diff on puzzle-theme `fork` | 0.5245 AUROC / 0.1340 AP (prev 12.6 %) |
| fork-only vs pin-only contrast (`mean(fork&!pin) − mean(pin&!fork)`) on fork | 0.5485 AUROC / 0.1999 AP |
| fork direction residualized orthogonal to pin direction, on fork | 0.6150 AUROC / 0.2509 AP |
| same residual on pin labels | 0.5022 AUROC / 0.5283 AP |

## 4. Causal / geometry checks

### Nearest-neighbour enrichment (top-20 fork fraction)

Queried 100 non-fork validation bases against the 11,996 training positions.
Baseline top-20 fork fraction at `lambda = 0` is **0.1495** (training
prevalence 0.1793).

| steering direction | λ = −1.0 | λ = −0.5 | λ = 0 | λ = +0.5 | λ = +1.0 |
|---|---:|---:|---:|---:|---:|
| fork mean-difference | 0.0285 | 0.0435 | 0.1495 | 0.3105 | **0.4825** |
| fork paired-difference | 0.0680 | 0.0965 | 0.1495 | 0.2525 | 0.3630 |
| fork logistic | 0.0115 | 0.0605 | 0.1495 | 0.2845 | **0.4660** |
| pin mean-difference (control) | 0.0305 | 0.0425 | 0.1495 | 0.2620 | 0.3455 |

The direction moves the normalized embedding monotonically toward labelled
fork neighbourhoods: +1.0 fork mean-difference raises top-20 fork purity from
**0.150 → 0.483** (~2.7× prevalence), and the opposite sign suppresses it to
0.029. The pin direction also enriches forks somewhat, confirming shared
structure.

### Decoder steering on the normalized sphere

Steered 100 non-fork validation bases on the unit sphere at fixed norm and
decoded each with the autoencoder decoder; `fork_rate` is the fraction of
decoded boards with board-level fork > 0, `valid` is python-chess validity.
Baseline at `lambda = 0`: `fork_rate = 0.03`, `pin_rate = 0.20`,
`valid = 0.73`.

| direction | λ | fork_rate | mean fork count | pin_rate | valid |
|---|---:|---:|---:|---:|---:|
| fork mean-difference | −1.0 | 0.00 | 0.00 | 0.00 | 0.03 |
| | −0.5 | 0.00 | 0.00 | 0.00 | 0.14 |
| | 0.0 | 0.03 | 0.03 | 0.20 | 0.73 |
| | +0.5 | 0.06 | 0.07 | 0.23 | 0.58 |
| | +1.0 | 0.06 | 0.06 | 0.32 | 0.70 |
| fork paired-difference | +0.5 | 0.06 | 0.07 | 0.20 | 0.49 |
| | +1.0 | 0.02 | 0.02 | 0.21 | 0.52 |
| fork logistic | +0.25 | 0.06 | 0.07 | 0.15 | 0.46 |
| | +0.5 | **0.12** | **0.12** | 0.09 | 0.39 |
| | +1.0 | 0.03 | 0.03 | 0.06 | 0.43 |
| pin mean-difference | +1.0 | 0.05 | 0.05 | **0.40** | 0.79 |

Positive steering raises decoded fork rate from 3 % to 6–12 % (2–4×) using the
mean-difference/logistic directions, while negative steering drives it to 0
and produces mostly invalid boards. However, absolute fork rates remain low
and validity drops sharply (73 % → 39–58 %): the vector is a real direction
in representation space, but raw latent steering is a weak board generator.

## 5. Findings

1. **A linearly decodable fork direction exists — but not as a simple
   average.** The positive mean prototype is barely above chance
   (AUROC 0.546), whereas contrastive directions reach **0.71–0.74 AUROC**
   (`AP 0.30–0.35` vs prevalence 0.18). Averaging positives gives a point in
   the space, not a discriminative direction.
2. **Subtracting a very similar opposite board works, but doesn't beat a
   linear probe.** Nearest-negative paired differences reach AP 0.307–0.310
   (slightly higher AP than mean-difference 0.302, lower AUROC 0.687 vs
   0.710); the logistic probe is best on both (AUROC 0.744 / AP 0.353).
3. **The direction is not fork-specific.** Fork and pin mean-differences have
   cosine **0.917** and cross-classify nearly as well as their own labels.
   Contrasting fork-only against pin-only boards gives near-chance fork
   AUROC 0.549. The fork-specific residual orthogonal to pin still carries
   some signal (AUROC 0.615) but is much weaker. The 64-d bottleneck mostly
   encodes a shared tactical/line/attacked-piece component.
4. **The vector behaves directionally in the neighbourhood.** On normalized
   embeddings, adding it monotonically increases top-20 fork neighbour purity
   from 0.150 to 0.483 and subtracting it suppresses forks to 0.029. This is
   the strongest evidence that a usable retrieval-space fork direction exists.
5. **Decoder steering is only weak evidence of board composition.** It doubles
   to quadruples the decoded fork rate (3 % → 6–12 %) at the cost of validity,
   so it works as a nudge, not as a reliable "add a fork" operator.
6. **Board-level forks do not transfer to Lichess puzzle-theme `fork` at the
   critical position.** AUROC 0.524 / AP 0.134 (prevalence 0.126): the theme
   label is sequence-level and often the fork happens on the solution move,
   not on the initial board.

## 6. Recommendation

- Use the **logistic or mean-difference direction** (contrastive training over
  board-level motif labels) as the fork concept vector; do not use the raw
  positive mean.
- For a purer fork vector, **residualize against pin and other tactical
  controls** or train a multi-label supervised head with hard negatives; the
  current single direction is largely a general tactical-tension axis.
- Use the vector for **retrieval / ranking / neighborhood steering** first
  (monotone top-20 enrichment is strong). For board generation, keep raw norm
  fixed and tune small magnitudes, or use classifier-guided decoding instead
  of raw vector addition.
- Next experiment: match positive/negative boards more tightly (same phase,
  material, king safety) or train a small **conditional motif head / linear
  probe on more data** to separate fork from pin; evaluate decoder steering
  against a structural fork checker on generated boards.

## 7. Reproduce

```bash
PYTHONPATH=. uv run python scripts/analysis/fork_concept_vector.py \
  --shards 15 --per-shard 1000 \
  --output-dir data/eval/concept_vectors
```

Reuse the cached embeddings and rerun only evaluation/steering:

```bash
PYTHONPATH=. uv run python scripts/analysis/fork_concept_vector.py \
  --reuse-cache --output-dir data/eval/concept_vectors
```
