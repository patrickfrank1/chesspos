# Prototype nearest-neighbour theme classifier from bottleneck embeddings

- **Status:** planned — no code run yet
- **Date:** 2026-12-05
- **Depends on:** the 73-theme sweep and the 8:4 checkpoint in
  [theme_classifier_sweep_2026-12-01.md](theme_classifier_sweep_2026-12-01.md)
- **Target artifacts:** `data/models/theme_prototypes/`,
  `hf://buckets/patrickfrank1/chesspos-checkpoints/downstream/ae8x4_theme_prototypes/`

## 1. Question

Can a **mean of a handful of critical-position embeddings** act as a useful
nearest-neighbour classifier for each of the 73 puzzle themes, and do those
prototypes land in neighbourhoods that consistently share the same motive?

This is the cheap, training-free counterpart to the fine-tuned sweep. If it
works, a new theme can be added by embedding 5–500 examples instead of training
a 26 M-parameter model.

## 2. Hypotheses

| id | hypothesis | expected signal |
|---|---|---|
| H1 | Prototype PR-AUC rises with `k` and saturates | `k = 5 → 10 → 50 → 100 → 500` curves flatten for most themes |
| H2 | Rare themes gain the most from larger `k` | largest slope for themes with < 1 % prevalence |
| H3 | Broad/structural themes already work at `k = 5` | `endgame`, `opening`, `mate`, `middlegame` near their ceiling at 5 shots |
| H4 | Prototype neighbourhoods are theme-enriched | `precision@50` ≫ prevalence for most themes |
| H5 | Averaging beats a single exemplar | `k ≥ 10` mean prototype > `k = 1` baseline |
| H6 | Prototypes underperform fine-tuned heads, but stay competitive on broad themes | NN PR-AUC below flat PR-AUC overall, small gap on phase themes |

## 3. Design at a glance

```text
critical position (segments[0])
        │
        ▼
shared 8:4 encoder bottleneck (256-d)
        │
        ├──► embed a random subsample of all 6.15 M positions ──► clustering / UMAP
        │
        └──► embed k positives per theme ──► mean ──► L2-normalise ──► prototype
                                                              │
                                                              ├──► cosine scoring on val
                                                              ├──► top-N neighbour purity
                                                              └──► cluster assignment overlay
```

Two evaluations are deliberately separate:

1. **Classification**: prototypes score held-out validation positions; compare
   with prevalence and with the fine-tuned classifiers.
2. **Geometry**: prototypes are queried against a large pool of critical
   positions; check whether the neighbourhood is dominated by the intended
   theme, and whether that neighbourhood is stable across random draws.

## 4. Which encoder? (main design decision)

### Option A — shared frozen foundation encoder (recommended)

Use `data/models/ae_8x4/best_step86000.pt`, the checkpoint that initialised
every fine-tune, and its 256-d bottleneck (`model.embed(...)[:, 0]`). All themes
live in **one space**, so prototypes can be compared, clustered, and overlaid
against each other. This is the only option that makes the cross-theme
"cluster all critical positions and overlay the prototypes" analysis
well-defined.

### Option B — each theme's own fine-tuned encoder

Every theme has its own `best.pt` whose encoder was optimised to separate that
theme. That gives 73 **different** embedding spaces: a prototype from
`bommate/best.pt` is not comparable to one from `fork/best.pt`, so a single
cross-theme clustering/overlay is invalid. It is still a valid **per-theme
retrieval** experiment (embed a pool with theme `t`'s encoder, retrieve theme
`t`), but it costs 73 separate embedding passes and answers a different
question.

**Recommendation:** run Option A as the main experiment. Optionally add a
small Option B arm on 3–5 themes (one broad, one tactical, one rare mate) to see
whether fine-tuning makes a theme's own neighbourhood tighter. Do not mix the
two spaces in one plot or one metric.

## 5. Data and splits

- Source: `data/processed/puzzles/*.parquet` — 62 shards, **6,157,341** puzzles,
  73 theme columns.
- Critical position: `segments[0]` (the position where the solver must move).
  The order was already verified in the sweep; reuse
  `scripts/analysis/verify_puzzle_order.py` as a sanity check.
- Split: identical hash split to the sweep, `split_for_puzzle(puzzle_id, 0.1)`
  → 90 % train / 10 % val (616,181 val positions).
- **Prototypes are built only from train positives.** All classification
  metrics are on val, so there is no prototype/eval leakage.
- Multi-label: a puzzle can carry several themes. Score each theme
  one-vs-rest, exactly like the sweep. Additionally report a
  **single-theme subset** (puzzles with exactly one theme) for a cleaner
  neighbourhood-purity check.
- Rare-theme guard: `underPromotion` has 1,133 positives (~1,020 train) and
  `balestraMate` 1,364 (~1,228 train), so `k = 500` is feasible for every theme.
  Record `k_effective` anyway and report the sampling fraction `k / n_train`.

## 6. Embedding extraction

Model: `data/models/ae_8x4/best_step86000.pt` (26.44 M parameters, 512 wide,
8 encoder / 4 decoder blocks, 256-d latent).

For each critical position:

```text
tokens       = CLS + segment[0] + SEP
segment_ids  = cumsum(tokens == SEP)
embedding    = model.embed(tokens, segment_ids, padding_mask)[0][:, 0]   # [B, 256]
embedding    = embedding / ||embedding||                                    # cosine space
```

The measured throughput on the A4000 is **≈ 2,700 positions/s** (batch 512,
8 workers, bf16). Full corpus ≈ **38 min**; a 1 M sample ≈ **6 min**.

Storage (float16):

| scope | vectors | size |
|---|---:|---:|
| full corpus | 6,157,341 | 3.15 GB |
| 1 M subsample | 1,000,000 | 0.51 GB |
| val only | 616,181 | 0.31 GB |

Write:

```text
data/models/theme_prototypes/embeddings/
  train_critical_f16.npy     # memory-mapped, float16 [N_train, 256]
  train_meta.parquet         # puzzle_id + 73 uint8 labels
  val_critical_f16.npy       # [N_val, 256]
  val_meta.parquet
  manifest.json              # checkpoint hash, counts, dtype, throughput
```

Recommended default: embed **all val positions + a 1 M train subsample**
(≈ 0.8 GB), which fits the box comfortably. Embed the full 6.15 M only after
freeing disk or writing the cache to the bucket.

## 7. Prototype construction

For theme `t`, sample size `k ∈ {5, 10, 50, 100, 500}` and seed
`r ∈ {0, …, 4}`:

```text
S_{t,k,r} = k distinct train positives of theme t, sampled without replacement
p_{t,k,r} = normalize( (1/k) Σ_{i ∈ S} e_i )
```

- If `k > n_train(t)`, use all positives and mark `k_effective`.
- Primary prototype: arithmetic mean, L2-normalised.
- Secondary variants (for the "does averaging help?" question):
  - `k = 1` single exemplar (mean of one = that vector);
  - medoid (the positive closest to the mean), a robust alternative;
  - k-NN over the `k` examples themselves, majority vote.
- Keep the sampled indices. They are needed to **exclude prototype members**
  from neighbourhood queries (otherwise `precision@N` is trivially inflated,
  especially at `k = 5`).

Output:

```text
data/models/theme_prototypes/prototypes/k{K}/seed{S}/
  prototypes_f16.npy      # [73, 256]
  sample_indices.npz      # per-theme train indices
  themes.txt
  manifest.json
```

## 8. Evaluation

### 8.1 Prototype classification (val)

Score every val position against all 73 prototypes:

```text
s_t(x) = cos(e(x), p_t) = <ê(x), p̂_t>
```

`616,181 × 73` dot products is trivial (< 1 min on CPU/GPU). For each theme:

- PR-AUC (primary), AUROC, F1 at the best threshold, precision/recall.
- `lift = PR-AUC / prevalence`.
- Per-theme rank of the correct prototype: for a val position carrying theme
  `t`, where does `p_t` rank among all 73 prototypes? Report median rank and
  `top-1 match` (is the highest-scoring prototype one of the position's true
  themes?).
- Calibration is **secondary**: cosine similarity is not a probability. If
  needed, fit a one-dimensional Platt scaling `P(y=1|s)=σ(a s + b)` on a
  held-out calibration slice carved out of train (not the prototype samples),
  then report ECE/Brier. Do not compare raw cosine values to the fine-tuned
  probabilities.

Compare against:

- prevalence-only baseline (PR-AUC = prevalence);
- flat fine-tuned classifier from the sweep (same val split);
- `k = 1` exemplar and medoid variants.

### 8.2 Neighbourhood purity (the core "overlay" check)

For each prototype `p_{t,k,r}`, query the top `N ∈ {10, 50, 100}` nearest
critical positions in an **analysis pool that excludes the sampled prototype
members**:

```text
precision@N(t,k,r) = (1/N) Σ_{j ∈ TopN(p_t)} 1[t ∈ labels(j)]
lift@N(t,k,r)      = precision@N / prevalence_t
```

Because the data is multi-label, also report:

- `jaccard@N`: mean Jaccard overlap between the query position's theme set and
  each neighbour's theme set;
- `purity@N`: the most frequent theme in the top-N divided by N (secondary,
  cluster-like);
- `retrieval_recall`: fraction of theme-`t` val positives for which `p_t` is the
  nearest prototype among all 73.

**"Consistently shows the same motive"** is operationalised as:

1. `precision@50 ≥ max(0.5, 5 × prevalence_t)`, and
2. the lower bound of a 95 % bootstrap CI over val positives is above
   `prevalence_t`, and
3. the top-50 neighbour sets are stable across the 5 seeds:
   `mean_{r≠r'} Jaccard(TopN(p_{t,r}), TopN(p_{t,r'})) ≥ 0.6`.

Report pass/fail per theme, plus the raw numbers. A prototype can be useful for
ranking even when the strict purity test fails; keep both.

### 8.3 Clustering and overlay

Analysis pool: a **1 M stratified sample** of critical positions (natural
prevalence, with all val positives for themes that would otherwise be too rare
to appear). If disk permits, repeat on the full 6.15 M as a scale check.

- L2-normalise, then `MiniBatchKMeans` with `k = 73` and `k = 256`
  (`n_init = 10`, batch 4096); optionally HDBSCAN on a 100 k UMAP embedding for
  density clusters.
- Metrics: per-theme cluster purity/enrichment, binary NMI/ARI averaged over
  themes, and a cluster × theme contingency heatmap.
- Overlay: assign each prototype to its nearest cluster and report the theme
  composition of that cluster. A good prototype should land in a cluster
  enriched for its own theme.
- 2D visualisation: UMAP (or PCA/t-SNE if UMAP is unavailable) on a 100–200 k
  sample, coloured by dominant theme, with prototypes marked. Separate panels
  for broad themes, tactical motifs, and mate subtypes.
- Also run a **balanced** sample (equal positives per theme, capped) to test
  whether rare themes form separable clusters when not swamped by the broad
  classes.

### 8.4 `k`-scaling and seed stability

For every theme, plot PR-AUC, AUROC, `precision@50`, and `lift@50` versus `k`.
Aggregate by prevalence quartile. Report:

- the saturation point (smallest `k` within 5 % of the `k = 500` value);
- seed standard deviation (5 draws) as error bars;
- the `k` at which the prototype beats the `k = 1` baseline.

## 9. Baselines and controls

| baseline | purpose |
|---|---|
| random prototype (mean of random train positions) | sanity floor; should be near prevalence |
| prevalence-only ranking | PR-AUC floor |
| `k = 1` exemplar | does averaging help? |
| medoid prototype | robust alternative to the mean |
| k-NN over the `k` examples (majority vote) | does the mean lose information? |
| flat fine-tuned classifier (sweep) | practical ceiling |
| frozen linear probe on the same embeddings (optional) | how much is lost by using prototypes instead of a trained head? |

The linear probe is a useful control: if it is much better than the prototype,
the geometry is informative but the mean is the wrong readout.

## 10. Metrics and success criteria

Primary: per-theme **PR-AUC**, **AUROC**, **precision@50**, **lift@50**.

The experiment is a success if:

1. for at least 90 % of themes with ≥ 100 val positives, prototype PR-AUC is
   above prevalence with lift > 2;
2. median `precision@50` is ≥ 0.5 and ≥ 5× prevalence for themes with
   prevalence ≥ 0.1 %;
3. rare themes improve monotonically (or near-monotonically) with `k`;
4. top-50 neighbour sets are stable across seeds (Jaccard ≥ 0.6) for `k ≥ 50`;
5. on broad themes (`endgame`, `opening`, `mate`, `middlegame`), the prototype
   is within 0.10 PR-AUC of the fine-tuned classifier.

A negative result is still useful: report which themes or regions fail and
whether the failure is a geometry problem (neighbours are wrong) or a readout
problem (neighbours are right but the mean is a poor scorer).

## 11. Compute, storage, dependencies

- GPU: the same RTX A4000 (16 GB) is enough. Embedding is the only GPU step;
  scoring, clustering, and UMAP are CPU.
- Disk: the box has **6.6 GB free**. The recommended 1 M train + full val cache
  is ≈ 0.8 GB. The full 6.15 M cache is 3.15 GB and fits only after cleanup
  (`theme_pilot` 207 MB, `theme_batch_ab` 203 MB, `theme_batch_ab_lowdata`
  868 MB, plus optional `last.pt` removal). Ask before deleting.
- Dependencies already available: `numpy`, `torch`, `pyarrow`, `scikit-learn`
  (1.7.2 on the box), `scipy`, `matplotlib`, `pandas`.
- Optional: `umap-learn` for the 2D plots. If we do not want a new dependency,
  use PCA or `sklearn.manifold.TSNE` on a 50 k sample.
- No FAISS needed for the prototype queries: 73 × N cosine is a small matmul.
  FAISS is only useful if we later build a full k-NN graph over millions of
  points.

## 12. Deliverables and code layout

Library code (tested):

```text
src/evaluation/prototype_nn.py
  sample_theme_positives(...)
  build_prototype(...)
  score_prototypes(...)
  neighbour_purity(...)
  bootstrap_ci(...)
  prototype_stability(...)
```

Scripts (thin CLIs):

```text
scripts/analysis/extract_critical_embeddings.py
scripts/analysis/build_theme_prototypes.py
scripts/analysis/evaluate_prototype_nn.py
scripts/analysis/cluster_and_overlay.py
scripts/run_prototype_nn.sh
```

Artifacts:

```text
data/models/theme_prototypes/
  embeddings/{train,val}_critical_f16.npy + *_meta.parquet
  prototypes/k{K}/seed{S}/...
  eval/prototype_metrics_k{K}.csv + .json
  eval/neighbour_purity.csv
  eval/cluster_metrics.json
  eval/summary.csv + summary.md
  figures/pr_auc_vs_k.png
  figures/purity_vs_k.png
  figures/theme_heatmap.png
  figures/umap_prototypes.png
  figures/neighbour_examples/<theme>.png
```

Then append the results to this document (or a dated results section) and add a
row to `docs/experiments/README.md`.

## 13. Test plan (BDD, before implementation)

Per the repository rule, write the failing tests first and get them reviewed
before implementing. Proposed tests in `test/unit/test_prototype_nn.py`:

1. **Prototype mean and normalisation**
   - Given three unit vectors, when the prototype is built, then it equals the
     normalised mean and has unit norm.
2. **Sampling without replacement and `k_effective`**
   - Given a theme with fewer than `k` positives, when sampling, then all
     positives are used once and `k_effective` is reported.
3. **No prototype/eval leakage**
   - Given train and val indices, when scoring, then no val index appears in the
     prototype sample.
4. **Neighbour exclusion**
   - Given a pool containing the prototype members, when querying neighbours,
     then the members are excluded and do not inflate precision.
5. **Purity/lift hand calculation**
   - Given a tiny pool with known labels, when computing `precision@N` and
     `lift@N`, then the values match the hand calculation.
6. **Bootstrap CI**
   - Given a fixed score/label vector and seed, when computing the CI, then it is
     deterministic and brackets the point estimate.
7. **Seed stability**
   - Given two identical neighbour sets, when computing Jaccard stability, then
     the result is 1.0; for disjoint sets it is 0.0.
8. **Rank metrics**
   - Given 3 prototypes and a query, when ranking, then the correct prototype
     rank and top-1 match are returned.
9. **Multi-label Jaccard**
   - Given overlapping theme sets, when computing Jaccard, then the intersection
     over union is correct.

An integration smoke test runs the full pipeline on 2,000 positions and 2
themes and asserts that all expected files are written.

## 14. Risks and mitigations

| risk | mitigation |
|---|---|
| Shared foundation encoder is weaker than the fine-tuned one | report the gap explicitly; the point is the training-free baseline |
| Prototype members leak into their own neighbourhood | exclude sampled indices from the query pool; use val for classification |
| Multi-label overlap makes "same motive" ambiguous | report per-theme precision and Jaccard; add a single-theme subset |
| Rare themes have few val positives → wide CIs | bootstrap CIs; report `k_effective`; do not over-read small differences |
| Embedding anisotropy / norm variation | L2-normalise; optionally whiten or PCA-whiten as a control |
| Clustering is dominated by broad themes | run natural-prevalence and balanced samples separately |
| Full 6.15 M cache does not fit on disk | default to 1 M train + full val; full run after cleanup |
| Base AE saw val positions during self-supervised pretraining | note it; it is not a label leak, and the fine-tuned baselines share the same pretraining |

## 15. Decisions to confirm before implementation

1. **Encoder space:** shared `best_step86000.pt` (recommended) or each theme's
   fine-tuned `best.pt`? Cross-theme clustering only works with the shared one.
2. **Analysis pool size:** 1 M stratified sample (recommended) or the full
   6.15 M after cleanup?
3. **Extra baselines:** include the frozen linear probe and the medoid/k-NN
   variants (recommended), or keep the run minimal?
4. **UMAP:** install `umap-learn` on the box for the overlay plots, or use
   PCA/t-SNE only?
5. **Secondary per-theme fine-tuned arm:** run it on 3–5 representative themes,
   or skip it for this round?
