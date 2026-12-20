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

## Metadata fine-tuning for ratings, length and result (2026-12-20)

Fine-tuned the production step-16,000 foundation checkpoint on three separate
game-level tasks (ratings, game length, game result) with frozen vs unfrozen
encoders, plus a second set that concatenates the 64-d bottleneck latent with
mean-pooled 426-d extracted motif vectors (490-d input). On the 1,300-game
2020-09 pilot test shard: game result reaches **73.9 % accuracy** (majority
47.2 %), game length reaches **14.28 plies MAE / R² 0.606**, and ratings remain
modest at **White Elo 151.8 MAE / R² 0.192**. Patience-10 early stopping
substantially improved length; motif input is roughly neutral for result and
mixed for length/ratings. Full metric JSONs and checkpoints were not synced
before the pod was destroyed after database teardown; captured metrics and
limitations are documented in
[metadata_finetuning_2026-12-20.md](metadata_finetuning_2026-12-20.md).

## Embedding geometry interpolation (2026-12-18)

A new demo app interpolates linearly between the raw 64-d bottleneck latents of
two positions at 7 equidistant nodes, decodes each node with the autoencoder's
decoder, and queries the position database with the L2-normalized node vector
for the top non-identical nearest position. Design decisions: raw latent for
decoding, normalized vector for search, skip an identical top hit, default
checkpoint `foundation_64d_allmotifs/best_step16000.pt` and database
`../chessdata/position-db-2025-100k`. Implemented with 20 passing BDD tests,
including `Random A` / `Random B` sampling from the database with displayed
provenance metadata, and a horizontal line with A/B at the ends and the 5
interpolated boards between them; initial 7-pair run recorded. Key result:
endpoints decode at **0.948** mean
token accuracy (13/14 valid), **30/35** intermediate boards are valid with a
midpoint legality cliff on diverse same-phase pairs, midpoint norm drops to
**0.709–0.958** of endpoint mean as predicted by cosine geometry, and
nearest-neighbour score drops from **0.932** (endpoints) to **0.813**
(midpoint). See
[embedding_geometry_interpolation_2026-12-18.md](embedding_geometry_interpolation_2026-12-18.md).

## Lichess theme sequence ablation (2026-12-19)

Compared whole-sequence embeddings vs only the second packed position
(`packed[1]`, after the solver's first move) vs the critical position
(`packed[0]`) and setup board (`previous_position`) on 3,600 puzzles / 34
usable Lichess themes. Ordering verified: fork-theme positive boards have a
TAC-14 fork feature on only **14.2 %** of critical positions but **82.1 %** of
second positions. Whole-sequence encoding is best overall: mean-difference
AUROC 0.725/AP 0.295, whitened **0.767/0.366**, logistic **0.750/0.352**;
second position improves slightly over critical (logistic 0.739 vs 0.726) but
trails whole sequence; whitened whole-sequence wins **26/34** themes and
search steering is best with whole mean-diff (+0.263) / logistic (+0.284).
Gains concentrate on sequence themes (`mate`, `mateIn1`, `oneMove`,
`long`, `veryLong`). See
[theme_sequence_ablation_2026-12-19.md](theme_sequence_ablation_2026-12-19.md).

## Motif concept vectors and steering (2026-12-19)

Built motif vectors for all 149 datapoint-supported presence motifs and
compared 7 methods + synthetic textbook/corrupted pilots. Held-out
classification is best with logistic (mean AUROC **0.858**, AP **0.740**) and
whitened mean-difference (0.856/0.737); positive mean fails (0.565). For
**search steering**, mean-difference/logistic raise top-20 target purity from
**0.349 → 0.748** (148–149/149 motifs improve) with only +0.02–0.04 off-diagonal
leakage. For **decoder steering**, structural/state motifs steer well (bishop
pair +1.00 target delta, castling +0.92 with paired +0.92), while tactical
motifs barely move and validity drops 0.65 → 0.28–0.43. Textbook positions
help structural motifs (isolated pawn decode +0.67 at 0.92 validity) but fail
for tactical motifs; corrupted pairs are weaker than direct data vectors.
Sample-size scaling: mean difference reaches 90 % of asymptotic AUROC with
**20 positives + 20 negatives**, 95 % with ~100 per class; logistic beats it
at ≥50–100, whitening needs ≥250 per class. Search steering reaches 95 % of
its asymptote at ~250 per class. Decoder steering is not sample-limited.
Follow-up checks: textbook-sample scaling peaks at AUROC ~0.60 averaged over
5 motifs (structural `MAT-06` 0.72, `PAW-02` 0.62; tactical near chance);
42 usable supervised Lichess themes follow the same scaling shape but at lower
absolute quality (AUROC ~0.73, search delta ~0.21); reference supervised (140)
vs held-out (9) motifs are nearly identical (logistic AUROC 0.858 vs 0.856).
See [motif_vectors_2026-12-19.md](motif_vectors_2026-12-19.md).

## Linear embedding properties (2026-12-18)

A linear-probe scan of the same 15k critical-position embeddings found that
the 64-d bottleneck is strongly linearly readable: side-to-move is **perfectly
separable** (AUROC 1.000), total pieces R² **0.981**, material balance R²
**0.736**, castling rights R² **0.630**, and per-square piece-class readout
averages **87.8 %** (baseline 71.3 %, exact boards still 0 %). Median binary
motif AUROC is **0.906**, median continuous motif R² **0.544**. PCA axes map
to material/phase (PC1), balance/turn (PC2), king/castling (PC3),
development/mobility (PC4) and pawn/bishop colour (PC5). Binary motif
directions are highly non-orthogonal (mean |cos| **0.433**, effective rank
**3.82 / 58**). Raw latent norm is nearly constant (8.705 ± 0.052). See
[linear_embedding_properties_2026-12-18.md](linear_embedding_properties_2026-12-18.md).

## Fork concept vector probe (2026-12-18)

Tested whether a linear "fork" direction exists in the chosen 64-d embedding
using 14,999 critical positions labelled by the board motif extractor.
Averaging positive boards fails (fork AUROC **0.547**), while contrastive
directions work: mean-difference **0.710**, paired-nearest-negative difference
**0.687**, logistic probe **0.744** (AP 0.353 vs prevalence 0.179). The
direction is not fork-specific: fork/pin mean-directions have cosine **0.917**
and cross-classify similarly; orthogonalizing fork against pin leaves weaker
but above-chance signal (AUROC 0.615). Adding the direction in normalized space
raises top-20 fork neighbour purity from **0.150 to 0.483** at `+1.0`
(opposite sign drops to 0.029), and doubles/quadruples decoded fork rate
(3 % → 6–12 %) at lower decoder validity. See
[concept_vector_fork_2026-12-18.md](concept_vector_fork_2026-12-18.md).

## Embedding arithmetic demo (2026-12-18)

A second demo app lets you set up two boards with drag-and-drop (including
arbitrary non-legal setups), load random database positions with metadata, then
compute `A + B` or `A − B` on the raw 64-d latents, decode the result with the
autoencoder decoder, and find its nearest non-identical database neighbour.
Initial run on 4 pairs × 2 operations: addition is a local blend of similar
positions (adjacent `A + B` valid, neighbour score **0.936**), but distant
addition collapses material or loses a king (1/4 additions valid overall);
subtraction decodes more often (3/4 valid) yet sits off-manifold with lower
neighbour scores (**0.578** mean vs **0.837** for addition) and distorted
material. A follow-up 1–2-piece minimal-edit probe (10 random positions, 80
operations) confirms the same scale issue: `A + B` doubles latent norm (≈17.1)
and decodes valid only **7.5 %** of the time (≈11.4 pieces), while `A − B`
yields a small residual (norm ≈3.0) with valid 37.5 % and weak NN **0.514**.
See [embedding_arithmetic_2026-12-18.md](embedding_arithmetic_2026-12-18.md).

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

The prototype nearest-neighbour experiment is now complete. Mean bottleneck
embeddings are a weak standalone theme classifier: at `k=500` mean PR-AUC
**0.1276** / median **0.0382**, versus flat **0.4643 / 0.4661**; the prototype
wins **0/73** themes. Neighbourhoods are theme-enriched (26× lift) but unstable
across seeds (top-50 Jaccard 0.40), and k-means recovers phase clusters rather
than motives (NMI ≈ 0.008). See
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
| 2026-12-20 | [Metadata fine-tuning experiments: ratings, game length, game result](metadata_finetuning_2026-12-20.md) | Separate metadata models from foundation step 16,000; frozen vs unfrozen; bottleneck vs bottleneck+426-d motif vectors; pilot 1.3k test | Result **71.3–73.9 % acc** vs 47.2 % majority; length best **14.28 plies MAE / R² 0.606**; ratings best **White Elo MAE 151.8 / R² 0.192**; motif input mixed; checkpoints/logs lost after pod teardown. |
| 2026-12-19 | [Steering vectors for board motifs and Lichess themes](steering_vectors_2026-12-19.md) | 169 board-motif + 73×2 theme logistic steering vectors; hardened dedup/hash evaluation; textbook/hard-negative ablation; full off-diagonal specificity; decoder steering; CLI + web demo integration | Baseline accepted: board AUROC **0.842/0.860** and search delta +0.418; themes whole AUROC **0.811** vs single 0.792. Hardened hash split board AUROC **0.865**, diag +0.387 / off-diag +0.039 / specificity +0.348 (168/169 positive); themes whole diag +0.185, off-diag −0.002 (73/73). Textbook slightly helps search (+0.008) but lowers AUROC/AP; hard negatives degrade; decoder +1 target +0.200 but validity 0.717→0.408. Search integration adds CLI `--steer code=λ` and steering controls to both demos. |
| 2026-12-19 | [Lichess theme sequence ablation](theme_sequence_ablation_2026-12-19.md) | Whole packed sequence vs second position (`packed[1]`) vs critical (`packed[0]`) vs setup for 34 Lichess themes | Ordering verified: fork board feature at critical **14.2 %** vs second **82.1 %**. Whole-sequence best: whitened AUROC **0.767** / AP **0.366**, logistic **0.750 / 0.352** vs second 0.733/0.333 and critical 0.721/0.330; whole wins 26/34 themes (whitened). Second beats critical modestly. Search delta best whole mean-diff +0.263 / logistic +0.284. |
| 2026-12-19 | [Motif concept vectors: methods, search steering, decoding steering](motif_vectors_2026-12-19.md) | 149 motifs × 7 extraction methods + textbook/corrupted pilots; held-out classification, search steering, decoder steering, sample-size scaling | Best: logistic **AUROC 0.858 / AP 0.740**, whitened 0.856/0.737, mean-diff 0.814/0.689; positive mean fails 0.565. Search top-20 target purity **0.349 → 0.748** (+0.399), 148–149/149 motifs improve, low off-diagonal leakage. Decoder steering works for structural motifs (bishop pair +1.00, castling +0.92) but weak for tactics (forks +0.08) and validity drops 0.65 → ≤0.43. Textbook scaling peaks ~0.60 AUROC (structural MAT-06 0.72, PAW-02 0.62; tactics near chance). 42 supervised Lichess themes scale similarly but lower (AUROC ~0.73, search delta ~0.21). Supervised vs held-out reference motifs near-identical (0.858 vs 0.856). Scaling: mean-diff ~90 % AUROC at 20/class, logistic needs 50–100/class, whitening needs 250+/class; decoder not sample-limited. |
| 2026-12-18 | [Linear properties of the 64-d position embedding](linear_embedding_properties_2026-12-18.md) | 15k-board linear scan: geometry, motif/board linear probes, PCA axes, per-square readout, motif-direction geometry | Turn perfectly linearly separable (**AUROC 1.000**); total pieces R² **0.981**, material balance **0.736**, castling **0.630**; per-square piece accuracy **87.8 %** (exact boards 0 %). Median binary motif AUROC **0.906**, continuous R² **0.544**; PC1 material/phase, PC2 balance/turn, PC3 king/castling, PC4 development. Motif directions mean |cos| **0.433**, effective rank **3.82/58**; norm is tight shell 8.705 ± 0.052. |
| 2026-12-18 | [Concept vectors in the 64-d embedding: a "fork" vector](concept_vector_fork_2026-12-18.md) | 15k critical boards labelled by reference motif extractor; prototype vs mean-difference vs paired-nearest-negative vs logistic direction; specificity, decoder steering and NN enrichment | Positive mean fails (AUROC **0.547**); contrastive fork directions reach AUROC **0.710** (mean-diff) / **0.744** (logistic), AP **0.353** vs prevalence 0.179. Fork/pin directions cosine **0.917** (not isolated); orthogonal residual AUROC **0.615**. NN top-20 fork fraction **0.150 → 0.483** at +1.0, −1.0 → 0.029; decoder fork rate 3 % → 6–12 % with lower validity. |
| 2026-12-18 | [Embedding arithmetic: adding and subtracting boards](embedding_arithmetic_2026-12-18.md) | Drag-and-drop two-board UI; random database loading; raw-latent `A + B` / `A − B`, decoder readout and nearest non-identical DB search | Implemented app + 11 BDD tests. 8-run probe: addition local blend for adjacent positions (valid, NN **0.936**), distant additions collapse/illegal (1/4 valid); subtraction **3/4** valid but off-manifold (mean NN **0.578** vs **0.837** for addition), distorted material. Minimal-edit probe (10 random bases, 80 ops, 1–2 pieces): `A + B` valid **7.5 %** / norm ≈17 vs `A − B` valid **37.5 %** / NN **0.514** — raw arithmetic is dominated by latent scale. |
| 2026-12-18 | [Embedding geometry through latent interpolation](embedding_geometry_interpolation_2026-12-18.md) | 7-node linear interpolation between raw 64-d latents, decoder readout and nearest-neighbour trajectory against the position DB | Implemented demo + 20 BDD tests, including random database position loading with metadata and a horizontal line with A/B at the ends and the 5 interpolated boards between. 7-pair run: endpoint token acc **0.948** (13/14 valid), intermediate valid **30/35** (all 3 diverse same-phase midpoints illegal), midpoint norm **0.709–0.958** of endpoint mean, NN score **0.932 → 0.813** at midpoint, 4 identical hits skipped. |
| 2026-12-05 | [Prototype nearest-neighbour theme classifier](embedding_prototype_nn_2026-12-05.md) | Mean of `k` critical-position bottleneck embeddings vs a fine-tuned per-theme head | At `k=500`: mean PR-AUC **0.1276** / median **0.0382**, AUROC 0.7086; flat heads score 0.4643 / 0.4661 / 0.9327 and win **73/73** themes. Neighbourhood purity is 26× prevalence but top-50 stability is only 0.40 across seeds; clustering NMI ≈ 0.008. |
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

Prototype nearest-neighbour experiment:

- `downstream/ae8x4_theme_prototypes/embeddings/` — 6.15M × 256 float16 cache
- `downstream/ae8x4_theme_prototypes/prototypes/` — k × seed prototype matrices
- `downstream/ae8x4_theme_prototypes/eval/` — classification, purity, stability and figures
- `downstream/ae8x4_theme_prototypes/clusters/` — cluster assignments, metrics and projection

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
