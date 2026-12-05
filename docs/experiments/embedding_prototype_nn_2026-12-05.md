# Prototype nearest-neighbour theme classifier from bottleneck embeddings

- **Status:** implementation complete; full-corpus extraction running (2026-12-05)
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

**Decision (confirmed): Option A.** Use the shared `best_step86000.pt` encoder
for the main experiment. Do not mix the fine-tuned per-theme spaces in one plot
or one metric. The optional Option B arm is deferred; it can be added later on
3–5 representative themes if the shared-space result leaves a question about
fine-tuning.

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
- **Analysis pool (confirmed): the full 6,157,341 critical positions.** The
  clustering timing sweep in §11 shows the full pool takes well under the
  10-minute budget; the only cost is the 3.15 GB float16 embedding cache, which
  fits in the current free space. Keep a 1 M fallback if disk pressure appears.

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

Measured throughput on the A4000 is **≈ 7,550 positions/s** with batch 1024 and
12 workers (bf16). Full corpus ≈ **14 min**; a 1 M sample ≈ **2 min**. (The
earlier 2,700 positions/s figure used batch 512 and 8 workers.)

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

Confirmed default: embed the **full 6.15 M corpus** into a pre-allocated float16
memory map (3.15 GB), writing shard by shard so peak memory stays low. The
current box has 6.6 GB free, which fits the cache with ~3.4 GB headroom; no
deletion is required. If disk pressure appears during extraction, fall back to
1 M train + full val (0.8 GB).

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

Analysis pool: the **full 6,157,341 critical positions** (confirmed by the
timing sweep). Natural prevalence is preserved; rare themes are covered because
every position is included.

- L2-normalise, then `MiniBatchKMeans` with `k = 73` and `k = 256`
  (`batch_size = 8192`, `n_init = 3`, five effective passes,
  `max_iter = ceil(5 n / 8192)`). Measured on the full pool: **53 s** for
  `k = 73` and **86 s** for `k = 256` (see §11). Optionally HDBSCAN on the
  200 k UMAP sample for density clusters.
- Metrics: per-theme cluster purity/enrichment, binary NMI/ARI averaged over
  themes, and a cluster × theme contingency heatmap.
- Overlay: assign each prototype to its nearest cluster and report the theme
  composition of that cluster. A good prototype should land in a cluster
  enriched for its own theme.
- 2D visualisation: PCA on the full pool (fast) and UMAP on a fixed **200 k**
  sample if `umap-learn` is installed, otherwise t-SNE on 50 k. Colour by
  dominant theme and mark the prototypes. Separate panels for broad themes,
  tactical motifs, and mate subtypes. The 10-minute budget applies to the
  clustering; the 2D projection is a separate visualisation step and is always
  run on a bounded sample.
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
- Embedding: measured **7,550 positions/s** (batch 1024, 12 workers, bf16).
  Full 6.15 M corpus ≈ **14 min**; 1 M ≈ **2 min**.
- Disk: the box has **6.6 GB free**. The full-corpus float16 cache is
  **3.15 GB**, leaving ~3.4 GB headroom, so no cleanup is required. If disk
  pressure appears, fall back to 1 M train + full val (0.8 GB). The already
  synced `theme_pilot` (207 MB), `theme_batch_ab` (203 MB) and
  `theme_batch_ab_lowdata` (868 MB) can be deleted locally first, but do not
  delete them without asking.
- Dependencies already available: `numpy`, `torch`, `pyarrow`, `scikit-learn`
  (1.7.2 on the box), `scipy`, `matplotlib`, `pandas`.
- Optional: `umap-learn` for the 2D plots. If we do not want a new dependency,
  use PCA on the full pool or `sklearn.manifold.TSNE` on a 50 k sample.
- No FAISS needed for the prototype queries: 73 × N cosine is a small matmul.
  FAISS is only useful if we later build a full k-NN graph over millions of
  points.

### Clustering timing sweep (2026-12-05)

`MiniBatchKMeans(batch_size=8192, n_init=3, max_iter=ceil(5n/8192))` on
L2-normalised 256-d embeddings, `OMP_NUM_THREADS=16`, on the A4000 box:

| n | k=73 time | k=256 time |
|---:|---:|---:|
| 150 k | 15.2 s | 46.3 s |
| 500 k | 15.3 s | 47.4 s |
| 1 M | 18.4 s | 48.1 s |
| 2 M | 24.1 s | 53.8 s |
| 4 M | 32.6 s | 67.6 s |
| **6.15 M** | **53.1 s** | **85.7 s** |

Linear fits: `k=73` → `t ≈ 6.11e-6 n + 12.5` (R² 0.973), `k=256` →
`t ≈ 6.51e-6 n + 43.4` (R² 0.981). At the 600 s budget the fits extrapolate to
**≈ 96 M** points for `k=73` and **≈ 85 M** for `k=256`. The actual corpus is
6.15 M, so clustering uses only ~9 % (`k=73`) or ~14 % (`k=256`) of the budget.
**Clustering is not the constraint; embedding time and the 3.15 GB cache are.**
The full pool is therefore the confirmed choice.

## 12. Deliverables and code layout

Library code (implemented and tested):

```text
src/evaluation/prototype_nn.py
  sample_theme_positives(...)
  build_prototype(...)
  score_prototypes(...)
  top_k_neighbours(...)
  neighbour_stats(...)
  jaccard_similarity(...)
  bootstrap_ci(...)
  prototype_stability(...)
  prototype_rank_metrics(...)
```

Tests: `test/unit/test_prototype_nn.py` (33 tests, all passing).

Scripts (implemented):

```text
scripts/analysis/extract_critical_embeddings.py
scripts/analysis/build_theme_prototypes.py
scripts/analysis/evaluate_prototype_nn.py
scripts/analysis/cluster_and_overlay.py
scripts/run_prototype_nn.sh
```

Run the whole experiment with:

```bash
PYTHONPATH=. bash scripts/run_prototype_nn.sh
```

or run the four stages separately; the launcher exposes `CHECKPOINT`, `ROOT`,
`KS`, `SEEDS`, `BATCH_SIZE`, `NEIGHBOUR_KS`, `CLUSTER_KS` and `PLOT_SAMPLE` as
environment overrides.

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
| Full 6.15 M cache is 3.15 GB; it fits in the 6.6 GB free but leaves limited headroom | stream to a preallocated float16 memmap; fall back to 1 M train + full val (0.8 GB) if disk pressure appears |
| Base AE saw val positions during self-supervised pretraining | note it; it is not a label leak, and the fine-tuned baselines share the same pretraining |

## 15. Decisions (confirmed 2026-12-05)

1. **Encoder space — shared foundation checkpoint.** Use
   `data/models/ae_8x4/best_step86000.pt` for every theme. The per-theme
   fine-tuned arm is deferred.
2. **Analysis pool — full 6,157,341 critical positions.** The timing sweep
   shows clustering the full pool takes 53 s (`k=73`) / 86 s (`k=256`), well
   under the 10-minute budget. The 3.15 GB cache fits in the 6.6 GB free disk.
   Keep 1 M as a fallback if disk pressure appears.
3. **Baselines — full set.** Mean prototype, `k=1` exemplar, medoid, k-NN vote,
   frozen linear probe, prevalence floor, and the fine-tuned sweep baseline.
4. **UMAP — optional.** Install `umap-learn` on the box if convenient;
   otherwise use PCA on the full pool and t-SNE on 50 k. The 2D projection is
   always on a bounded sample and is separate from the clustering budget.
5. **Secondary per-theme fine-tuned arm — deferred.** Revisit only if the
   shared-space result needs a fine-tuning comparison.
