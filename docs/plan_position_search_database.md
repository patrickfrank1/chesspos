# Plan: position-search vector database

- **Status:** design draft — embedding selected (64-d int8, step 16 000);
  **candidate index: float16 primary + IVF_PQ 16, selected on the real 60k-game
  benchmark (5,209,642 positions; board recall@10 0.980 at nprobes=20/M=500
  and 0.994 at nprobes=40/M=500; ~252.5 B/row on disk in the production schema). The earlier C 64-bit
  signature + IVF_FLAT/Hamming is rejected (0.708 strict position / 0.584 game
  recall)**; four game-window embeddings
  (1–30/31–60/61–90/91–120); U1–U6 use-case specification; opening-prefix
  cut/dedup (D15); content-aware game identity and near-duplicate ingest
  (D17–D19, §9.7); ECO/book findings recorded in §3; sample validation
  recorded in §2.1 (the untested branches are listed there)
- **Date:** 2026-12-08 (updated 2026-12-10)
- **Scope:** the LanceDB layout and ETL/query path for (a) retrieving games
  containing positions similar to a query position, (b) displaying the full
  game and its metadata, (c) carrying the opening/ECO code, and (d) deduplicated
  full/incremental ingest from PGN files.
- **Related:** [`position_vector_index.md`](position_vector_index.md),
  [`experiments/embedding_compression_2026-12-08.md`](experiments/embedding_compression_2026-12-08.md),
  [`experiments/embedding_compression_64d_final_2026-12-09.md`](experiments/embedding_compression_64d_final_2026-12-09.md),
  [`experiments/embedding_compression_comparison_2026-12-09.md`](experiments/embedding_compression_comparison_2026-12-09.md),
  [`experiments/candidate_index_2026-12-09.md`](experiments/candidate_index_2026-12-09.md),
  [`experiments/real_60k_benchmark_2026-12-10.md`](experiments/real_60k_benchmark_2026-12-10.md),
  [`experiments/real_60k_float16_benchmark_2026-12-10.md`](experiments/real_60k_float16_benchmark_2026-12-10.md),
  [`plan_motif_feature_etl.md`](plan_motif_feature_etl.md)
- **Out of scope:** training or retraining the embedding model; the selected
  checkpoint is frozen. The plan uses the existing packed position shards for
  the vector path and adds a PGN-derived game/dedup sidecar; the full build
  re-parses PGNs for content hashes, metadata, and dedup.

### Implementation status (2026-12-10)

Implemented on `feature/position-search-database`:

- Phase 1 schemas/codecs: int8 affine codec, 64-bit signature, UCI moves,
  Polyglot hashes, game identity, dedup rules, all-row Arrow schemas, manifest.
- Phase 3a candidate path: int8 stores, the C 64-bit signature +
  IVF_FLAT/Hamming candidate index (`nprobes=20`, M=4,000) and exact int8
  rerank. **Rejected on real data (2026-12-10);** the selected path is
  float16 + IVF_PQ 16 (`nprobes=20–40`, M=500).
- U1/U2/U4/U5/U6 library queries and HTTP endpoints: grouping, replay/assemble,
  position-hash lookup, opening stats/codes and move-sequence lookup.
- Phase 2a/2b: PGN pass-1 scan + dedup planning + games sidecar, pass-2
  position/window ingest with the opening-prefix cut, opening-book tree build
  (+ CLI), and transactional lock/tag/manifest commit with version rollback.
- Opening ingestion (2026-12-10): `--openings-db` resolves PGN ECO headers to
  `games.eco_id` (name match first, then code; `eco_source` stays header). Pass
  2 with `--book-db` writes `opening_occurrences`, `opening_stats`,
  `opening_stats_yearly` and `opening_moves` for the initial contiguous book
  prefix and merges them incrementally (weighted Elo, min/max year, per-move
  counts). BDD coverage: `test/unit/test_opening_ingest.py` plus the new cases
  in `test/unit/test_ingest_pgn.py`.
- Float16 manifests record `signature_bits=0` / `signature_threshold=0` (int8
  keeps 64/128), matching the schema that omits `vector_binary`.
- Dedup policy v2 (2026-12-11): same content at **≥20 plies** is a duplicate
  regardless of names/date/result; shorter games use prefix/initial-aware
  names plus the date/result gate. Real OTB/chessmont sample: 99.7% of
  same-content pairs deduplicated; 30/30 long “kept” samples were name,
  transliteration, or OCR variants.
- U3 analytics: DuckDB `AnalyticsDB` over projected Arrow/Lance tables,
  with grouped aggregate tests.
- Real 60k-game benchmark: 5.21M positions, 4.79k positions/s end-to-end,
  flash-attn (4.3x) + vectorized writes (21.5x packing) + bulk 50k writes;
  live table 137 B/row. The C 64-bit retrieval gate failed (details in §4.3).
- Real float16 + IVF_PQ 16 benchmark, rebuilt from scratch through the
  production ingest path: 5,209,642 positions in 913.6 s (5,702 positions/s
  end-to-end; 6,289/s peak 5 s window; 6,648/s embedding-only); board
  recall@10 0.980 (nprobes=20/M=500) and 0.994 (nprobes=40/M=500); live table
  193 B/row live (the production schema omits the legacy signature), PQ index
  21.0 B/row, ~252.5 B/row on disk. Details in §4.3 and
  the experiment note.
- Production defaults (2026-12-10): the float16 schema has **no
  `vector_binary`**; `LancePositionStore`/`GameWindowsStore` default to float16,
  `create_index()` defaults to **IVF_PQ 16** with ~√N partitions, and `search`
  uses **M=500** candidates with exact float16 rerank. The CLIs, app and
  manifests use these defaults; int8 + Hamming remains explicit legacy.
  BDD coverage: `test/unit/test_float16_defaults.py`.
- CLIs: packed-shard build (float16/IVF_PQ default; int8/codec legacy), the
  pass-1/pass-2 PGN ingest CLI, the search/serve path, and the opening-book
  build CLI.
- Tiny end-to-end integration test (ingest → Hamming search → fetch → replay).

Still open: the legacy `src/dataset/etl.py` games-sidecar output and the full
1 B build. The real-data benchmark rejected C 64-bit and selected float16 +
IVF_PQ 16 (board-level gate passed). The float16/IVF_PQ/M=500 defaults are now
wired into the schema, stores, CLIs and app (`vector_binary` is no longer
created for float16). Remaining: the 1 B index-training/query benchmark, the
window-level recall measurement, and an authoritative `openings` name source
(the opening ingestion test used PGN headers; `../chessdata` books are
code-only).

## 1. Requirements

1. **Primary retrieval:** given a query position, return the games containing
   the most similar positions, ranked by the best matching ply.
2. **Game display:** for a retrieved position, return the entire game
   (headers, players, result, move list, per-ply boards) and the matching ply.
3. **Opening metadata:** return the ECO code, opening name, and variation; make
   opening/ECO a filterable dimension.
4. **Efficient storage:** the 1B-position target must fit the 382 GB local disk
   and, ideally, a single 128 GB RAM node for search.
5. **Efficient queries:** ANN search plus a batched game lookup; no N+1
   queries and no full-table scans for display.
6. **Stable identity:** adding metadata must not change existing `game_id`s.
7. **Duplicate-free ingest:** exact duplicates and near duplicates (same
   canonical start position and mainline moves, matching players/date/result)
   are detected before embedding and are never added as separate games.
8. **Incremental updates:** a new PGN file can be appended to a live database
   without rebuilding the full index, and a failed ingest leaves the previous
   committed state intact.

## 1.1 Use-case specification

| # | use case | primary tables | vector path | indexes |
|---|---|---|---|---|
| U1 | similar positions, with/without metadata filters | `positions`, `games`, `openings` | `positions.vector` IVF_PQ 16 (M=500) + exact float16 rerank, group by game | IVF_PQ 16, year/elo BTree, result/split/n_pieces Bitmap, optional eco/player |
| U2 | similar game windows, all windows or one selected window, with/without filters | `game_windows`, `games`, `openings` | `game_windows.vector` IVF_PQ 16 (M=500) + exact float16 rerank, optional `window_index` filter, group by game | IVF_PQ 16, `window_index`/year/result Bitmap, game_id BTree |
| U3 | classical filters/groupbys, no vectors | `games`, `positions`, `opening_stats` | — | scalar indexes; DuckDB/Polars for groupbys |
| U4 | moves of a game, by game metadata or by position | `games`, `positions` | — | `game_id` BTree, `position_hash` BTree |
| U5 | opening statistics for an opening position | `opening_positions`, `opening_stats`, `opening_stats_yearly`, `opening_moves`, `openings` | — | `position_hash` BTree |
| U6 | opening code(s) for a position or move sequence | `opening_positions`, `opening_position_codes`, `openings` | — | `position_hash` BTree, `eco_id` BTree |

### U1 — similar positions

Input: FEN or packed board; optional filters (`year`, `utc_date`, `white_elo`,
`black_elo`, `result`, `split`, `n_pieces`, `eco_id`, player ids); `k`;
`n_games`.

```text
embed -> float16
  -> IVF_PQ 16 on positions.vector (year partitions; where-prefilter)
  -> top-M (500) -> exact float16 cosine rerank
  -> group by game_id, keep best ply
  -> batch fetch games + openings
```

Returns the usual `GameHit` payload: game metadata, best ply/FEN,
`match_count`, and the semantic/motif scores. If the query hash is an opening
book node, route to the opening path (§7) instead of the post-opening candidate
index; the prefix is not in `positions` (D15).

### U2 — similar game windows

Input: a query game (embed its four windows) or a query window vector; optional
`window_index` (0–3, or null = all four); optional metadata filters; `k`.

```text
query window(s)
  -> float16
  -> IVF_PQ 16 on game_windows.vector
       window_index = k when a single window is selected
       no window filter when searching all four
  -> top-M (500) -> exact float16 cosine rerank
  -> group by game_id
       selected window: best score in that window
       all windows: max or mean over window pairs (choose one; max is the default)
  -> batch fetch games + openings
```

The API can expose the four logical columns as `window_index = 0..3` (or null
for all four); the long `game_windows` table is the storage representation of
those columns. This is the game-level analogue of U1. It is **not** a
position-to-game query:
a position vector and a game-window vector have different granularity. For a
query game, embed its windows and compare window-to-window. If the caller
supplies a single position, use U1 instead.

### U3 — classical filters, groupbys, no vectors

Input: a table (`games`, `positions`, `game_windows`, `openings`), filters,
group-by keys, aggregations.

- Filtered point/range scans use the scalar indexes (BTree/Bitmap).
- Ad hoc groupbys and aggregations over the 1B-row `positions` table use
  **DuckDB/Polars over the Lance/Parquet files**, not LanceDB's vector query
  API. LanceDB is the serving path for filtered ANN and point/batch lookups,
  not a warehouse.
- Serving-time aggregates (opening statistics, player counts, ECO counts) are
  materialized into small tables during the ETL; see U5.
- `games` (~12.8 M rows) is small enough for direct scans; `positions`
  (~1 B rows) is not a good target for repeated full scans.

Filtered position scans return `(game_id, ply)` rows or grouped game rows and
must be paginated/bounded. Examples: games by ECO/year; average Elo by result;
positions with `n_pieces < 10`; all games by a player; count positions per
year.

### U4 — moves of a game

Input: `game_id`, or a position (FEN/packed/`position_hash`).

- By game: `games WHERE game_id = ?` → `moves` + `start_fen`; replay for SAN/FEN.
- By position: `positions WHERE position_hash = ?` → `(game_id, ply)` rows →
  batch fetch `games`. If the position occurs in many games, return the
  matching games ranked by metadata (date/elo) or a bounded sample.
- If the position is an opening book node, the prefix is not in `positions`
  (D15); use `opening_occurrences` when exact game lookup is required, or
  `opening_stats`/`opening_moves` for counts/top games.
- `positions.position_hash` is a stored 64-bit hash (polyglot/Zobrist) with a
  BTree index; the packed board remains the exact verification key.

### U5 — opening statistics for an opening position

Input: FEN/packed/`position_hash`; optional dimensions (`year`, Elo bucket).

- Look up `opening_stats` by `position_hash` for the aggregate row.
- `opening_stats_yearly` gives per-year counts/score; `opening_moves` gives the
  top continuations with counts/score.
- `opening_positions` confirms the position is a book node and links to
  `opening_position_codes`/`openings`.
- If the position is not a book node, return an explicit `in_book = false`
  result; stats can still be computed on demand from `positions` by
  `position_hash` on the analytics path.
- If a dimension is not materialized, fall back to a DuckDB groupby over
  `positions`/`games` by `position_hash` (analytics path, not serving path).

Core stats: `games`, `white_wins`, `black_wins`, `draws`, `score_white`,
`avg_white_elo`, `avg_black_elo`, `first_year`, `last_year`. Optional: per-year
and Elo-bucket breakdowns, top moves.

### U6 — opening code(s) for a position or move sequence

Input: FEN/packed/`position_hash`, or a move sequence.

- Compute the polyglot/Zobrist hash; look up `opening_positions` and join
  `opening_position_codes` → `openings`.
- A position can carry multiple codes (~9% of book positions per §3.1); return
  all of them with `eco`, `name`, `variation`, and a specificity/depth rank.
- For a move sequence, start from the standard position (or a supplied FEN),
  apply the moves, hash each position in turn, and return the deepest match
  plus all codes along the line; `in_book` is true while a book node is found.
- The same table serves “what opening is this?” for a FEN and “what codes does
  this move order reach?” for a PGN/move list.

### API surface (proposed)

| endpoint | use case | input | output |
|---|---|---|---|
| `POST /positions/search` | U1 | FEN/packed, filters, k, n_games | game hits + best ply/FEN + metadata |
| `POST /games/search` | U2 | game_id or window vectors, `window_index` (null=all), filters, k | game hits + best window/score |
| `POST /query` | U3 | table, filters, group_by, aggregates | rows / aggregate rows |
| `GET /games/{game_id}` | U4 | game_id | metadata + UCI/SAN moves + per-ply FEN |
| `GET /games/by-position` | U4 | FEN/packed/hash, limit | games containing the exact position |
| `GET /openings/stats` | U5 | FEN/packed/hash, dimensions | games/W-D-L/score/avg Elo/top moves |
| `GET /openings/codes` | U6 | FEN/packed/hash or moves + start FEN | codes/names/variations, deepest match, `in_book` |

## 2. Validation gate (blocked on the user's sample)

Before defining the final schema, validate on 5–10 raw PGN games that cover:

- a game with `ECO`/`Opening`/`Variation` headers;
- a game without them (derivation path);
- an opening transposition (different move order, same position);
- a non-standard start (`FEN`/`SetUp`), if available;
- a game with missing elo/date/result;
- an unusual/long variation name.

Checks:

1. Parse headers and `mainline_moves()`; recompute `header_id` and compare with
   the existing hash (`Event|Site|Date|Round|White|Black|WhiteElo|BlackElo`,
   SHA-1, first 16 hex). Recompute the content-aware `game_id` and
   `content_hash`; confirm they are deterministic and independent of ECO.
2. Compare **header ECO** vs **longest-prefix derivation** vs **position-hash
   derivation**; record disagreements and transposition behaviour.
3. Confirm the non-standard-start and missing-header behaviour.
4. Confirm the `game_id` is unchanged by adding ECO (it is not in the hash).
5. Measure the per-game storage of the proposed game row.
6. Decide exact vs family ECO filtering and whether `positions.eco_id` is
   required.
7. Run the dedup audit on the sample: exact duplicates, near duplicates
   (different event/site/date spelling), header-only blocks, and the
   “same moves, different players” ambiguous case.

§3.2 covers the position-hash half of check 2, and §3.1 informs the
`positions.eco_id` half of check 6. The longest-prefix comparison, the
exact-vs-family decision and the remaining checks still need the sample.

The user's sample is the first implementation step; no schema should be frozen
before it passes.

### 2.1 Sample validation result (2026-12-09)

Ran the phase-0 checks with
[`scripts/analysis/validate_sample.py`](../scripts/analysis/validate_sample.py)
on three games from each corpus: `LumbrasGigabase_OTB_Complete.pgn`,
`LumbrasGigabase_Online_Complete.pgn`, and `chessmont.pgn` (9 games total).
Full output: [`experiments/sample_validation_2026-12-09.md`](experiments/sample_validation_2026-12-09.md).

| check | result |
|---|---|
| legacy `header_id` recomputation | reproduces `ChessPositionDataset._game_id` exactly |
| `content_hash`/`game_id` determinism | stable across re-parses; ECO headers do not change either id |
| header ECO vs deepest book match | 6/9 exact (66.7%), 8/9 same volume (88.9%) |
| non-standard start games | 0 in the sample (check remains open) |
| games without ECO headers | 0 in the sample (derivation path not exercised) |
| book prefix (`book_end_ply`) | 2–20 plies (median 8) |
| proposed `games` row, moves excluded | 149–201 B (≈305–357 B once ~156 B of moves are added) |
| same-content duplicate pairs | 0 in the sample |
| transposition in the sample | none observed |

Implications:

- The measured 66.7% exact / 88.9% volume agreement matches §3.2's 67–68% /
  91–92%, so the book-derived ECO is confirmed as a **coarse** deriver and must
  be stored with `eco_source`, never silently preferred over the header.
- All three Online samples carried `ECO=A00` while the deepest book match
  produced A46/A00/E90: lichess's `A00` is often an "unclassified" placeholder,
  not a real code. Treat `A00` from the header as low-confidence metadata.
- The row-size estimate is consistent with §5.2 (~340 B/game with moves).
- The untested branches (non-standard starts, missing ECO, transpositions,
  near duplicates) need a targeted sample before the dedup thresholds are
  frozen; they are not blockers for the Phase 1 codecs and schemas.


## 3. Findings: the `OpeningBooksECO` books as the ECO / "in book" source

Measured 2026-12-08 on the `OpeningBooksECO` corpus (unpacked to
`/home/patrick/coding/chessdata/OpeningBooksECO/`): **505 Polyglot books** —
`/home/patrick/coding/chessdata/OpeningBooksECO/eco/A00.bin` …
`/home/patrick/coding/chessdata/OpeningBooksECO/eco/E99.bin` (one per ECO
code) and `/home/patrick/coding/chessdata/OpeningBooksECO/eco_groups/A.bin` …
`/home/patrick/coding/chessdata/OpeningBooksECO/eco_groups/E.bin` (per
volume). All 505 books were walked from the start position with
python-chess; the 8-byte keys match `chess.polyglot.zobrist_hash` and every
stored move is legal, so the corpus can be queried by position hash exactly as
§9.2 proposes.

### 3.1 Scale and shape

| property | value |
|---|---:|
| records (16 B each) | 507,144 |
| stored keys, union of all 505 books | 152,607 |
| positions reachable from the start position | 215,064 |
| — reachable via the 500 per-code books | 194,222 |
| — reachable only via the 5 volume books | 20,842 |
| keys added by `eco_groups/` to the stored-key union | 15,030 |
| per-code positions labelled with more than one ECO code | 18,943 (9.8%) |
| depth from start (ply): median / p90 / p99 / max | 16 / 24 / 33 / 53 |
| max move weight per position: p50 / p90 / p99 / max | 24 / 132 / 1,222 / 65,535 |
| sorted `uint64` array of the 215,064 reached keys | 1.72 MB |
| all reached positions as packed int16 tokens | ~29 MB |

Implications:

- The books carry **codes, not names**. They can derive `games.eco` and a
  "still in book" flag, but the authoritative `openings` dimension (names,
  variations, `family_id`) still needs the lichess `chess-openings` source
  proposed in §9.2. Note that 20,842 of the matched positions come only from
  the volume books and have no specific code, so the deriver must fall back to
  the volume or the game header.
- A position can belong to **several ECO codes** (18,943 reached positions,
  8.8% of the table and 9.8% of those with per-code labels; the start position
  is in all 505 books). A scalar `eco_id` is fine at game level, but a
  per-position `eco_id` is only meaningful as a set.
- Build the table from all 505 books: **every stored key is reachable**, so the
  full 215,064-position reachable set is encodable. The 20,842 volume-only
  positions can be matched for the "in book" flag but carry no specific ECO
  code (volume letter at best).
- The books are deep (median 16 ply, max 53), so they are lines, not just
  short tabiyas.

### 3.2 Deriving ECO from a game

Method: walk `mainline_moves()`; at each ply compute the Polyglot hash and look
it up in the table; keep the **deepest matching position** and the set of codes
that reach it at that depth; break ties by the per-book weight of the move
played, or vote across all matched positions. Codes come from the 500 per-code
books by construction (the volume books only give a letter), so the 20,842
volume-only positions fall back to the volume or the game header.

Measured on 800 elite games (400 each from
`/home/patrick/coding/chesspos/data/raw/lichess_elite_2020-06.pgn` and
`/home/patrick/coding/chesspos/data/raw/lichess_elite_2020-07.pgn`, compared
with the PGN `ECO` header):

| metric | value |
|---|---:|
| same 3-character code | 67–68% |
| same ECO volume (A–E) | 91–92% |

Transpositions are handled by construction (hash, not move string). The
reference labels are lichess's own algorithmic assignments, so some
disagreement is label noise; treat this as a **coarse deriver** for display and
family filters, not as an authoritative classifier. Log book-vs-header
disagreements on the §2 sample.

### 3.3 "Still in book" and opening-prefix truncation

Measured on 400 elite games (mean 82.4 plies;
`/home/patrick/coding/chesspos/data/raw/lichess_elite_2020-06.pgn`):

| metric | value |
|---|---:|
| positions inside the table | 16.6% |
| last in-book ply: median / p10 / p90 / max | 14 / 7 / 21 / 34 |
| positions per game after cutting the prefix | 82.4 → 68.3 (−17%) |
| games left with fewer than 10 positions | 6/400 |

The redundancy is concentrated at the start. Occurrences per unique position
across those 400 games:

| ply | duplication |
|---|---:|
| 1 | 400× |
| 2 | 29× |
| 4 | 4.2× |
| 8 | 1.6× |
| 10 | 1.3× |
| 14 | 1.1× |

So opening-prefix dedup removes ~1.9 KB/game (int16 tokens) and the "same
position stored N times" problem, but it is **not** a general unique-position
dedup: deep book positions — and everything after the book — are almost all
unique.

### 3.4 Consequences for this plan

- **§2 gate:** the position-hash half of check 2 and the `positions.eco_id`
  half of check 6 are informed here; the longest-prefix comparison,
  exact-vs-family filtering and the remaining checks (non-standard starts,
  missing headers, per-game row storage) still need the user's sample.
- **D8 / §5.3:** keep `games.eco` + `games.eco_id`; add an `in_book_plies`
  counter (or `last_book_ply`) as cheap game metadata. Do not denormalise
  `eco_id` onto `positions` by default.
- **§9.2:** the position-hash step is already validated; `eco_source` should
  gain a distinct value for book-derived codes.
- **§11:** do opening-prefix dedup first if dedup is needed; full
  unique-position dedup remains deferred.
- **§8 budget:** the table adds ~1.7 MB (keys) or ~29 MB (encoded positions),
  negligible next to the position index; if the encoded rows are kept they
  replace the ~14 positions/game that would otherwise be stored.

## 4. Decisions

| # | Decision |
|---|---|
| D1 | **Four main tables in the same LanceDB dataset**, not one wide table: `positions` (position search), `games` (display/metadata), `openings` (the ECO/opening dimension), and `game_windows` (up to four game-level embeddings per game). Supporting opening-book/stat tables are added in §5.6. An optional `players` table backs player ids. |
| D2 | **Occurrence model:** one `positions` row per `(game_id, ply)`. Unique-position dedup is deferred (§11); opening-prefix dedup is the cheap first step (§3.3). |
| D3 | **Selected embedding:** `foundation_64d_allmotifs` **step 16 000**, 64-d latent. The retrieval comparison used **affine int8** (`fixed_size_list<uint8>[64]`, 64 B/vector); the selected database representation is **float16** (`fixed_size_list<float16>[64]`, 128 B) from D20. This is the retrieval-optimal 64-d checkpoint in the completed 14k–56k sweep: MAP 0.1884 vs 0.1885 float32, top-10 Jaccard 0.975, exact top-10 0.861, self-R@10 0.986. The final 63.6k checkpoint regressed (MAP 0.1751) and is **not** used. 128-d int8 (128 B) is a fallback only. Binary/PQ are not used for the final ranking (PQ only proposes candidates; exact float16 reranks). See the [comparison](experiments/embedding_compression_comparison_2026-12-09.md). |
| D4 | **Quantisation:** **int8 affine per-dimension (min/max)** was selected for the int8 exact-rerank representation (rejected C-index path). It is the same 64 B/vector as global but has better top-10 agreement (Jaccard 0.975 vs 0.963, exact 0.861 vs 0.800, self-R@10 0.986 vs 0.980). The int8 affine codes were the basis of the rejected C 64-bit candidate index (64-bit signature + IVF_FLAT/Hamming, M=4,000). The **selected database representation is float16 + IVF_PQ 16, M=500** (D20); the int8/signature path is retained only for benchmark reproduction. “ANN on raw uint8 codes” is not available in LanceDB 0.41 (see §6). |
| D5 | **Partition by year** (`year=YYYY`), reusing `PartitionedPositionStore`. `games` is a global table; it is partitioned only if it grows past ~100 M rows. |
| D6 | **Denormalise only small filter fields** onto `positions` (elo, date, year, result, split, n_pieces, optional `eco_id`, optional player ids). Long display strings and moves stay in `games`. |
| D7 | **Moves:** store mainline UCI moves (`list<uint16>`, 2 B/move) plus `start_fen`. SAN is generated on display. An optional compressed `pgn` column preserves annotations if required. |
| D8 | **ECO:** `games` stores `eco` (3-character code), `eco_id` (FK into `openings`), and `eco_source`; the `openings` table is authoritative for opening/variation names. Add `positions.eco_id` only if opening filters are required — and note that ~9% of book positions carry multiple codes (§3.1), so a per-position scalar is ambiguous. |
| D9 | **Sort order:** write `positions` sorted by `(game_id, ply)` so a game's rows are contiguous; index `game_id` with BTree. |
| D10 | **ETL gap:** the current packed shards contain only `packed`, `n_positions`, `game_id`, elos, and `result`. A **games sidecar** must be emitted from the PGN pass (headers + moves + ECO) or backfilled; the packed shards alone cannot populate `games`. |
| D11 | **BDD tests first.** Every schema/codec/store/query unit gets a Gherkin-style pytest; the user reviews the tests before implementation (per `AGENTS.md`). |
| D12 | **Game-window embeddings:** up to four per game, one per fixed ply window — **1–30, 31–60, 61–90, 91–120**. Ignore plies >120 for game vectors; skip empty windows; partial windows embed the available positions. Same checkpoint, **float16, 128 B/vector** (affine int8, 64 B/vector legacy). |
| D13 | **Classical analytics path:** filtered ANN and point/batch lookups go through LanceDB; ad hoc groupbys/aggregations over the 1B-row `positions` table go through **DuckDB/Polars over the Lance/Parquet files**. Serving-time aggregates (opening stats, player/ECO counts) are materialized during the ETL. LanceDB is not treated as a warehouse. |
| D14 | **Exact-position identity:** `positions` stores a 64-bit `position_hash` (polyglot/Zobrist) with a BTree index, in addition to the 34-byte packed board. The hash is the lookup key for exact-position games, opening-book nodes, and opening stats; the packed board is the verification key. |
| D15 | **Opening-prefix cut/dedup:** for each game, compute the **initial contiguous book prefix** (the first non-book ply ends it) from the union of `OpeningBooksECO` nodes; write only plies > `book_end_ply` to the `positions` candidate-index table. Keep the full move list in `games`; store unique book nodes once in `opening_positions`; optionally add `opening_occurrences` (exact opening-position → game lookup) and `opening_position_vectors` (semantic opening search). In-book queries route to the opening path, not the post-opening candidate index. Measured 16.6% of positions in book, ~17% of rows removed, ~15–20 GB saved at 1B. |
| D16 | **Move-sequence dedup:** not worth it for storage. UCI moves are ~2 GB total and the opening prefix is ~0.4 GB; keep the full move list in `games`. Whole-game duplicate detection is handled by `content_hash` (D17/D18), not by replacing move lists with line IDs/tries. |
| D17 | **Game identity is content-aware.** Add `header_id` (the legacy 16-hex header hash) and `content_hash` (128-bit BLAKE2b of variant + canonical `start_fen` + mainline UCI moves). For the new database, `game_id` = first 64 bits of `SHA-1(header_identity ‖ content_hash)`; it is deterministic across re-ingests, independent of ECO/annotations, and fixes the current “same headers, different moves → same id” collision. The old header hash is kept as `header_id` and in `game_aliases` for compatibility. Alternative if the old ids must be preserved: keep `game_id` and add a separate 64-bit `content_id` to every table (+8 B/position, ~8 GB at 1B). |
| D18 | **Near-duplicate policy v2 (2026-12-11):** two games are duplicates when their `content_hash` matches (same variant, canonical start position, and mainline moves) and either (a) the game is **≥20 plies**, or (b) shorter games pass the normalized player/date/result gate (date ±1 day or unknown; result exact or unknown). Long identical move sequences are treated as duplicates regardless of metadata: real games of that length essentially never repeat move-for-move, and the metadata differences are re-publications, name variants, or OCR/date errors. Name matching accepts initials, truncations, and title/team prefixes (e.g. `Le Pen,S` vs `Le Pen, Steven`, `Varga,Zo` vs `Varga, Zoltan`). Exact-metadata duplicates are skipped; metadata-different content duplicates are aliased as near. The canonical row is chosen by metadata completeness; better metadata updates the canonical `games` row. Zero-move/header-only PGN blocks are counted as `empty_games` and skipped before hashing. Dedup runs **before embedding**. Real OTB/chessmont investigation: 30/30 long “kept” samples were name/OCR variants; a ≥20-ply content-first rule deduplicates 99.7% of same-content pairs. |
| D19 | **Incremental ingest is transactional per batch.** One writer, a monotonic `batch_id`, table versions/tags, and an atomically replaced manifest. New rows are queryable immediately (LanceDB scans unindexed rows by default); `optimize()` folds them into the ANN/scalar indexes after commit. A crash before the manifest commit rolls every table back to the recorded versions. A checkpoint or codec change requires a new build, not a mixed append. |
| D20 | **Candidate index (selected on real data 2026-12-10): float16 primary + IVF_PQ 16.** The int8-affine C 64-bit signature + IVF_FLAT/Hamming (`nprobes=20`, M=4,000) reached 1.000 synthetic recall but only 0.772 candidate / 0.708 strict position / 0.584 game recall on 60k real games; nprobes=400 reached 0.978/0.908/0.752, and 128/256-bit exact Hamming candidate recall was 0.915/0.880 — C is rejected. The real float16 + IVF_PQ 16 build (5,209,642 positions) gives **board recall@10 0.980 at nprobes=20/M=500 and 0.994 at nprobes=40/M=500** (candidate 0.984/0.988; strict position 0.902/0.916; game 0.796/0.848) at 74–80 ms. Storage: 193 B/row live in the production schema (the benchmark artifact with the zero signature measured 201) + 21.0 B/row PQ index + ~38 B/row scalar indexes = **~252.5 B/row on disk** (211 GB at 834 M, 253 GB at 1 B). Use 16 sub-vectors, ~√N partitions, nprobes=20–40 and **M=500**; larger pools do not improve recall. Strict `(game_id, ply)` recall is tie-limited and is not the shipping gate; board-level recall is. |

### 4.1 Selected embedding (frozen 2026-12-09)

| property | value |
|---|---|
| checkpoint | `foundation_64d_allmotifs/best_step16000.pt` |
| checkpoint step | 16 000 |
| latent dimension | 64 |
| dtype | **float16 primary** (128 B); int8 affine (64 B) is the rejected C-index representation |
| candidate index | **IVF_PQ, 16 sub-vectors, `nprobes=20–40`, ~sqrt(N) partitions** |
| rerank | **IVF_PQ top-M=500, exact float16 cosine (`refine_factor=1`)** |
| bytes/vector | **128 B float16** (64 B int8 legacy) |
| strategic MAP | 0.1884 (float32 0.1885) |
| top-10 Jaccard | 0.975 |
| top-10 exact | 0.861 |
| self-recall@10 | 0.986 |
| candidate recall@10 (float16 IVF_PQ 16, M=500) | **0.984 real (nprobes=20), 1.000 real (nprobes=80)** |
| board recall@10 (float16 IVF_PQ 16, M=500) | **0.980 real (nprobes=20), 0.994 real (nprobes=40)** |
| reranked Jaccard@10 | 0.975 (int8 compression; the selected float16 path does not quantise) |
| 1B payload | **128 GB float16** (64 GB int8 + 8 GB signature legacy) |
| encoder | 512-wide, 6-layer trunk (same as 128-d); latent width does not materially change encoder throughput |

The binary signature is derived from the frozen affine codes, not from a second
model: `bit_i = 1` when `code_i >= 128`, packed little-endian into 8 bytes. It
was frozen with the codec and recorded in the manifest as
`signature_bits=64`, `signature_threshold=128`. **The signature is no longer
the candidate key** — the selected path stores float16 and uses IVF_PQ 16; the
int8/signature columns are retained only for the rejected-path experiments.

Checkpoint selection is by **retrieval MAP**, not validation loss: the final
63.6k checkpoint had better val loss/motif/material metrics but only 0.1751
retrieval MAP. The 16k checkpoint remains the best measured 64-d snapshot.

A completed 14k–56k sweep (12 sweep checkpoints plus the 16k main-run point,
same benchmark) found **no checkpoint that beats 16k**:

| step | 14k | 16k | 18k | 20k | 22k | 24k | 26k | 28k | 32k | 36k | 40k | 48k | 56k |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| MAP | 0.1858 | **0.1885** | 0.1862 | 0.1844 | 0.1857 | 0.1830 | 0.1753 | 0.1759 | 0.1750 | 0.1754 | 0.1758 | 0.1718 | 0.1737 |

The 14k–24k points have overlapping CIs, so 16k is a point-estimate optimum
rather than a sharply separated one. The **breakpoint is between 24k and 26k**:
MAP drops from ~0.183 to ~0.175 and stays there; the final 63.6k checkpoint
(0.1751) is on that plateau. This is the retrieval/validation divergence that
makes 16k the database choice. See
[`experiments/embedding_compression_comparison_2026-12-09.md`](experiments/embedding_compression_comparison_2026-12-09.md).

### 4.2 Game-window vectors

| property | value |
|---|---|
| windows per game | up to 4 |
| ply ranges | 1–30, 31–60, 61–90, 91–120 |
| positions >120 | ignored for game vectors |
| partial window | embed the available positions |
| empty window | no row |
| model | same 64-d checkpoint (step 16 000) |
| dtype | **float16, 128 B/vector (selected)**; int8 affine, 64 B/vector legacy |
| calibration | none for float16; per-window scale/low for int8 |
| candidate index | **IVF_PQ 16, `nprobes=20–40`, M=500** (window-level recall still to measure) |
| storage | ≤51.2 M rows; ~8–10 GB including metadata (float16) |

The windows are fixed absolute plies, not book-derived: window 1 includes the
opening, windows 2–3 the middlegame, window 4 the late middlegame/early
endgame. This is deliberate: it gives a phase-resolved game representation
and does not depend on the ECO/book derivation.

### 4.3 Candidate index (float16 + IVF_PQ 16 selected 2026-12-10)

**Selected path (real 60k-game benchmark).** Store the 64-d unit-norm
embedding as **float16** (128 B) and build an **IVF_PQ index with 16
sub-vectors** (~√N partitions; 2,282 at 5.21 M). Search probes `nprobes=20–40`
partitions, fetches **M=500** candidates, and reranks them with the exact
float16 cosine (`refine_factor=1`). Measured on the same 5,209,642 positions:

| property | value |
|---|---|
| index | IVF_PQ, cosine, 16 sub-vectors, 2,282 partitions |
| rerank pool | **M=500** (2,000/4,000 do not improve recall) |
| board recall@10 | **0.980** at nprobes=20; **0.994** at nprobes=40; 0.996 at 80 |
| candidate recall@10 | 0.984 at nprobes=20; 0.988 at 40; **1.000** at 80 |
| strict position recall@10 | 0.902 / 0.916 / 0.918 (tie-limited) |
| game recall@10 | 0.796 / 0.848 / 0.872 |
| latency (5.21 M) | **74 ms** at nprobes=20/M=500; 80 ms at 40; 89 ms at 80 |
| live table | **193 B/row** in the production schema (artifact with the zero signature: 201) |
| PQ index | **21.0 B/row** |
| on-disk incl. scalar indexes | **~252.5 B/row** (artifact 260.5) |
| 834 M / 1 B on-disk | ~211 GB / ~253 GB |
| index build (5.21 M) | 124.8 s (**41,754 rows/s**) |

Strict `(game_id, ply)` recall saturates below 1.0 because the exact top-10
contains the same board at several plies/games; the reranker returns an
equally scored different identity. The **board-level** metric (distinct
34-byte packed positions) removes the artifact: compare the candidate row
(1.000 at nprobes=80) with the strict position row (0.922). Board recall is
the shipping gate.

**Why the earlier C 64-bit path was rejected.** LanceDB 0.41 cannot train
IVF_FLAT/IVF_PQ/IVF_RQ directly on the 64-d `uint8` codes (see §6), so the
first design used a **64-bit binary signature per position**, indexed with
**IVF_FLAT/Hamming**, followed by the exact int8 rerank. Full measurements:
[`experiments/candidate_index_2026-12-09.md`](experiments/candidate_index_2026-12-09.md).

| property | C 64-bit (rejected) |
|---|---|
| signature | 64 bits (8 B), bit `i` = affine code `i` >= 128 |
| index | IVF_FLAT, Hamming, `nprobes=20`, ~sqrt(N) partitions |
| rerank pool | M = 4 000, decode int8 with `scale`/`low`, exact cosine |
| real live table | 713.7 MB / 5.21 M rows = **137 B/row** |
| real on-disk incl. index | 896 MB = **~172 B/row** |
| real candidate recall@10 | 0.772 at nprobes=20; 0.978 at nprobes=400 |
| real strict position recall@10 | **0.708** at nprobes=20; 0.908 at nprobes=400 |
| real game recall@10 | **0.584** at nprobes=20; 0.752 at nprobes=400 |
| latency (5.21 M) | 355 ms (M=4,000) |

Real-data comparison (60k games / 5.21 M positions):

| path | on-disk B/row | board recall@10 | latency | 1 B on-disk |
|---|---:|---:|---:|---:|
| **float16 + IVF_PQ 16, M=500 (selected)** | **~252.5** | **0.980 (n=20) / 0.994 (n=40)** | **74 / 80 ms** | **253 GB** |
| C 64-bit + IVF_FLAT/Hamming, M=4,000 (rejected) | 172 | 0.744/0.772 candidate; 0.708 strict position (n=20) | 355 ms | 172 GB |
| C 128-bit / 256-bit exact Hamming (rejected) | — | 0.915 / 0.880 candidate | — | — |
| float16 + IVF_RQ 5 (synthetic only) | ~203 | 0.99 synthetic | — | ~203 GB |
| float16 + IVF_FLAT (synthetic only) | ~271 | 0.99 synthetic | — | ~271 GB |

**Real-data gate (2026-12-10):** the C 64-bit path fails (0.708 strict position
/ 0.584 game recall at nprobes=20; 0.908/0.752 at nprobes=400; 128/256-bit
candidate recall 0.915/0.880). The float16 + IVF_PQ 16 path **passes the
board-level 0.975 gate** (0.980 at nprobes=20/M=500; 0.994 at nprobes=40) and
is the selected path. The C 64-bit DB is retained only as a benchmark
artifact. Full details:
[`experiments/real_60k_float16_benchmark_2026-12-10.md`](experiments/real_60k_float16_benchmark_2026-12-10.md).

## 5. Table schemas

### 5.1 `positions`

One row per game-ply. This is the candidate-index table.

| column | Arrow type | bytes/row | notes |
|---|---|---:|---|
| `vector` | `fixed_size_list<float16>[64]` | 128 | selected float16 embedding; IVF_PQ 16 index + exact rerank source |
| `vector_binary` | `fixed_size_list<uint8>[8]` | 8 | legacy 64-bit signature; **not created for float16** |
| `packed_position` | `fixed_size_binary[34]` | 34 | canonical board; source of truth |
| `position_hash` | `uint64` | 8 | polyglot/Zobrist; exact-position BTree |
| `game_id` | `uint64` | 8 | join key |
| `ply` | `uint16` | 2 | 1-based mainline ply |
| `white_elo` | `uint16` | 2 | filter |
| `black_elo` | `uint16` | 2 | filter |
| `utc_date` | `date32` | 4 | filter |
| `year` | `uint16` | 2 | partition/filter |
| `result` | `uint8` | 1 | filter |
| `split` | `uint8` | 1 | filter |
| `n_pieces` | `uint8` | 1 | phase/material filter |
| `eco_id` (optional) | `uint16` | 2 | only if opening filters are needed |
| `white_id`/`black_id` (optional) | `uint32` each | 8 | only if player filters are needed |
| `phase`/`material` (optional) | `uint8`/`int16` | 3 | only if frequently filtered |

The selected layout stores **float16** in `vector` (128 B) and builds
**IVF_PQ 16** on it; the query probes `nprobes=20–40` partitions, fetches
M=500 candidates and reranks them by exact float16 cosine. `vector_binary`
is not needed on this path and is currently zero-filled; dropping it reduces
the live row from 201 to 193 B. The int8 layout keeps the per-dimension
`scale`/`low` (64 × float32 each, in the manifest) and the 64-bit signature
for the rejected C-index benchmark.

Base row: **193 B** in the production float16 schema (128 vector + 34 board +
8 hash + 23 metadata). The benchmark artifact stored an extra 8 B zero
signature (201 B); the float16 schema no longer creates that column. The
legacy int8 row is ~137 B. Int8 is not used for the full build.

**Opening-prefix cut (D15):** only plies **after** `games.book_end_ply` are
written to this table. `ply` remains the absolute ply, so a game cut at ply 14
starts its indexed rows at ply 15. At 1B source positions the measured cut
leaves ~834 M rows and saves ~15–20 GB. The opening nodes themselves are stored
once in `opening_positions`; see §5.6 and §9.6.

### 5.2 `games`

One row per game.

| column | Arrow type | notes |
|---|---|---|
| `game_id` | `uint64` | primary key; content-aware (D17) |
| `header_id` | `uint64` | legacy header-only hash; BTree; joins to the old dataset |
| `content_hash` | `fixed_size_binary[16]` | BLAKE2b-128 of variant + canonical `start_fen` + UCI moves; BTree; dedup key |
| `n_plies` | `uint16` | mainline length; cheap verification for `content_hash` |
| `dedup_group_size` | `uint32` | metadata variants collapsed into this canonical game (1 = unique) |
| `white`, `black` | `string` (dictionary) | player names |
| `white_elo`, `black_elo` | `uint16` | |
| `result` | `uint8` | |
| `utc_date` | `date32` | |
| `year` | `uint16` | |
| `event`, `site`, `round` | `string` | |
| `eco` | `string` | 3 characters, e.g. `B90` |
| `eco_id` | `uint16` | FK into `openings`; 0 = unknown |
| `eco_source` | `uint8` | 0 unknown, 1 header, 2 derived |
| `book_end_ply` | `uint16` | last ply of the initial contiguous book prefix; positions start after this |
| `start_fen` | `string` | null = standard start |
| `moves` | `list<uint16>` | packed UCI, 2 B/move |
| `split` | `uint8` | |
| `source_id` | `uint16` | optional |
| `pgn` (optional) | `binary`/`string` compressed | only for annotation fidelity |

~340 B/game without PGN (moves + dedup keys included). At ~12.8 M games for
1B positions: **~4.5 GB**; with PGN text ~15–25 GB. Opening/variation names are
not repeated per game; they are resolved through `eco_id`.

### 5.3 `openings`

The authoritative ECO/opening dimension. It is a main table rather than an
inline string on `games`, so names live in one place, `eco_id` is stable, and
the table can be versioned independently of the position index.

| column | Arrow type | notes |
|---|---|---|
| `eco_id` | `uint16` | primary key; stable within a table revision |
| `eco` | `string` | 3-character code, e.g. `B90` |
| `name` | `string` | e.g. `Sicilian Defense` |
| `variation` | `string` | nullable |
| `family_id` | `uint16` | e.g. `B9x` for “B90–B99” |
| `parent_id` | `uint16` | nullable; broader opening line |
| `pgn` | `string` | defining line |

~3.5 k rows; negligible storage. Store the table revision/hash in the index
manifest so `eco_id` values are reproducible. The `games.eco` code remains for
robust filtering even if `eco_id` is 0.

### 5.4 `players` (optional)

Only if player-name filtering/aggregation is a real requirement:

| column | Arrow type |
|---|---|
| `player_id` | `uint32` |
| `name` | `string` |
| `aliases` | `list<string>` |

`positions.white_id`/`black_id` point at it. Otherwise names stay in `games`.

### 5.5 `game_windows`

One row per non-empty game window (up to four per game). This is the
game-level analogue of `positions`: one searchable unit per row, one vector
column, one Hamming candidate index, and a `window_index` filter.

It is deliberately a **separate table rather than four vector columns in
`games`**:

- `positions` already establishes the pattern: per-position rows live in their
  own table, not as columns on the game. Game windows are per-window facts and
  follow the same pattern.
- One IVF_PQ 16 index on `game_windows.vector` covers all four windows; four
  columns in `games` would need four indexes and a per-query fan-out/merge.
- The window policy can change (4 → 5, or book-adjusted boundaries) without
  altering the `games` schema.
- `games` stays one row per game for display/metadata; `game_id` remains the
  primary key.

Storage is small either way (~8–10 GB for the long table with float16).

| column | Arrow type | notes |
|---|---|---|
| `game_id` | `uint64` | FK into `games` |
| `window_index` | `uint8` | 0–3 → 1–30, 31–60, 61–90, 91–120 |
| `start_ply` | `uint16` | 1, 31, 61, 91 |
| `end_ply` | `uint16` | 30, 60, 90, 120 |
| `n_positions` | `uint8` | ≤30; partial last window allowed |
| `vector` | `fixed_size_list<float16>[64]` | float16 game-window latent; exact-rerank source |
| `vector_binary` | `fixed_size_list<uint8>[8]` | legacy signature; zero/unused for float16 IVF_PQ 16 |
| `year` | `uint16` | denormalized filter |
| `utc_date` | `date32` | denormalized filter |
| `white_elo`, `black_elo` | `uint16` | denormalized filter |
| `result` | `uint8` | denormalized filter |
| `split` | `uint8` | train/test |

Primary key `(game_id, window_index)`. A game with fewer than 30 plies has only
window 0; a 45-ply game has windows 0 and 1, with `n_positions` = 15 for window
1. Rows are skipped for empty windows. At ~12.8 M games and ≤4 windows/game the
table is ≤51.2 M rows; with 128 B float16 + ~25 B metadata it is ~8–10 GB,
plus an IVF_PQ 16 index of ~21 B/row (~1.1 GB). Window-level recall is not yet
measured; reuse the position-index policy (`nprobes=20–40`, M=500) as the
starting point.

### 5.6 Opening book and statistics tables

These support U5 (opening statistics) and U6 (opening codes). They are small:
book nodes are a subset of positions, and stats are precomputed aggregates.

**`opening_positions`** — the book-node graph:

| column | Arrow type | notes |
|---|---|---|
| `position_hash` | `uint64` | primary key; polyglot/Zobrist |
| `packed_position` | `fixed_size_binary[34]` | canonical board |
| `book_depth` | `uint16` | minimum ply at which the node appears in the book |
| `in_book` | `uint8` | 1 if the node is in the book |

Book edges are not stored on the node: transpositions can reach the same
position through several parents. The edge view comes from `opening_moves`
(below); `opening_positions` is the node set.

**`opening_occurrences`** (optional) — exact opening-position → game lookup,
needed when the prefix is cut from `positions`:

| column | Arrow type | notes |
|---|---|---|
| `position_hash` | `uint64` | FK into `opening_positions` |
| `game_id` | `uint64` | FK into `games` |
| `ply` | `uint16` | absolute ply |

At 16.6% of 1B positions this is ~166 M rows × ~18 B ≈ **3 GB**. If U4 only
needs counts/top games, `opening_stats`/`opening_moves` can replace it.

**`opening_position_vectors`** (optional) — semantic opening search:

| column | Arrow type | notes |
|---|---|---|
| `position_hash` | `uint64` | FK into `opening_positions` |
| `vector` | `fixed_size_list<uint8>[64]` | affine int8, one per book node |

~100 k–1 M book nodes × 64 B = **6–64 MB**. This is the small ANN table used
for “similar opening positions” after the prefix is removed from `positions`.

**`opening_position_codes`** — many-to-many position → ECO line:

| column | Arrow type | notes |
|---|---|---|
| `position_hash` | `uint64` | FK |
| `eco_id` | `uint16` | FK into `openings` |
| `source` | `uint8` | 0 unknown, 1 header, 2 book |

Primary key `(position_hash, eco_id)`. This handles the ~9% of book positions
that carry multiple codes.

**`opening_stats`** — aggregate per book position:

| column | Arrow type | notes |
|---|---|---|
| `position_hash` | `uint64` | primary key |
| `games` | `uint64` | games that passed through the node |
| `white_wins`, `black_wins`, `draws` | `uint64` | results from that node |
| `score_white` | `float32` | (white + 0.5 draws) / games |
| `avg_white_elo`, `avg_black_elo` | `float32` | |
| `first_year`, `last_year` | `uint16` | coverage |

**`opening_stats_yearly`** — optional dimension table:

| column | Arrow type |
|---|---|
| `position_hash` | `uint64` |
| `year` | `uint16` |
| `games` | `uint32` |
| `white_wins`, `black_wins`, `draws` | `uint32` |
| `score_white` | `float32` |
| `avg_white_elo`, `avg_black_elo` | `float32` |

Primary key `(position_hash, year)`. Elo-bucket or source breakdowns can be
added the same way if U5 needs them.

**`opening_moves`** — continuations:

| column | Arrow type | notes |
|---|---|---|
| `position_hash` | `uint64` | parent |
| `move_uci` | `uint16` | move from the parent |
| `child_hash` | `uint64` | resulting position |
| `games` | `uint32` | games playing this move |
| `white_wins`, `black_wins`, `draws` | `uint32` | |
| `score_white` | `float32` | |
| `is_book` | `uint8` | 1 if the edge is in the book |

Primary key `(position_hash, move_uci)`. It counts all observed continuations
from a node, not only book edges; `child_hash` may or may not be a book node.
This is what powers “top continuations” in the opening-stats response.

Stats are computed from **all games** that passed through the node, not only
from book nodes; the book tables define the positions to report. ECO/code-level
stats are derived by joining `opening_position_codes` to `opening_stats`; add a
materialized `opening_code_stats` only if that becomes a serving path.

### 5.7 Dedup and ingest-provenance tables

These are small (sub-GB) but make the ingest idempotent and auditable.

**`game_content`** — one row per canonical game that uses a given content, the
authoritative dedup index. `content_hash` is **not unique** across canonical
games: two games with identical moves but different players/dates are both
kept (D18), so the table maps one content hash to several canonical games.

| column | Arrow type | notes |
|---|---|---|
| `content_hash` | `fixed_size_binary[16]` | content key; BTree; not unique |
| `canonical_game_id` | `uint64` | FK into `games`; one row per canonical game |
| `n_variants` | `uint32` | metadata variants collapsed into this canonical game |
| `n_plies` | `uint16` | verification |
| `first_seen` | `date32` | ingest date |
| `last_seen` | `date32` | last duplicate seen |

Logical key `(content_hash, canonical_game_id)`; BTree on `content_hash` and
BTree on `canonical_game_id` (LanceDB has no composite BTree). At 12.8 M
canonical games this is ~0.5 GB including index overhead. The `games.content_hash`
BTree is the equivalent access path on the full row; this table is the compact
dedup projection.

**`game_aliases`** — duplicate/legacy ids that resolve to a canonical game:

| column | Arrow type | notes |
|---|---|---|
| `alias_game_id` | `uint64` | primary key; old/duplicate `game_id` |
| `canonical_game_id` | `uint64` | FK into `games` |
| `content_hash` | `fixed_size_binary[16]` | |
| `source` | `string` | PGN path/archive label |
| `reason` | `uint8` | 0 exact, 1 near, 2 header collision, 3 legacy |
| `ingested_at` | `date32` | |

BTree on `alias_game_id`, `canonical_game_id`, `content_hash`. Only duplicates
are stored; at a 1–5% duplicate rate this is 0.1–0.6 M rows.

**`ingest_batches`** — the commit log and manifest anchor:

| column | Arrow type | notes |
|---|---|---|
| `batch_id` | `uint32` | primary key |
| `status` | `uint8` | 0 staged, 1 committed, 2 failed |
| `source` | `string` | PGN path(s); one file per batch is the simplest |
| `source_sha256` | `string` | file hash, or a combined hash for a directory batch |
| `games_seen` | `uint64` | includes empty/header-only blocks |
| `empty_games` | `uint64` | no movetext; skipped before dedup |
| `parse_failures` | `uint64` | malformed/illegal movetext |
| `games_accepted` | `uint64` | |
| `same_content_candidates` | `uint64` | rows whose `content_hash` already exists |
| `duplicates_exact` | `uint64` | |
| `duplicates_near` | `uint64` | |
| `duplicates_ambiguous` | `uint64` | kept, logged |
| `positions` | `uint64` | |
| `game_windows` | `uint64` | |
| `started_at`, `finished_at` | `timestamp` | |
| `table_versions` | `string` | JSON of pre/post versions |

The row is inserted as `staged` before the first write and updated to
`committed` only after all table writes and tags succeed. A crashed batch stays
`staged`/`failed` and is rolled back on the next start. This table is the
human-readable counterpart of `manifest.json`.

## 6. Indexes and partitioning

### Positions

- **Candidate index (selected 2026-12-10):** **float16 primary + IVF_PQ 16**
  on the `vector` column, `nprobes=20–40`, ~sqrt(N) partitions (31,623 at 1B).
  Probe the partitions, fetch **M=500** candidates, and rerank by exact float16
  cosine (`refine_factor=1`). Measured on 5.21 M real positions: board
  recall@10 0.980 (nprobes=20) / 0.994 (40), latency 74–80 ms; index 21.0
  B/row, built in 124.8 s (41.8k rows/s). Pool size beyond 500 does not help.
- **Rejected C 64-bit path (historical):** IVF_FLAT/Hamming on the 64-bit
  `vector_binary` column, `nprobes=20`, M=4,000, int8 decode + exact cosine.
  Real 60k-game result: 0.772 candidate / 0.708 strict position / 0.584 game
  recall at nprobes=20 (0.978/0.908/0.752 at 400), 355 ms. Kept for benchmark
  reproduction only.
  **Why not IVF on the int8 codes (verified 2026-12-09):** LanceDB 0.41 rejects
  training IVF_FLAT/IVF_PQ/IVF_RQ cosine indexes on `fixed_size_list<uint8>`
  (`Unsupported training sample type UInt8 with metric cosine`); a small table
  can appear to succeed with an untrained placeholder
  (`num_indexed_rows=0`). Exact scans on the raw codes work and remain the
  small-build/offline fallback below.
- **Exact-scan cost (measured 2026-12-09, local 16-CPU box):** LanceDB exact
  scan over 5 M synthetic 64-d `uint8` rows runs at ~5.5 M rows/s for the
  top-10 pool and ~4.0 M rows/s for the top-500 pool (0.91 s / 1.26 s). A
  tuned NumPy scan is ~5.0 M rows/s. Linear extrapolation to 834 M rows is
  ~150–210 s of compute; a cold read of the ~100 GB vector+selected-metadata
  payload at the measured 770 MB/s direct-read rate adds ~130 s. Expect
  **~3–6 minutes per unfiltered query at 1 B** (~500–3000× an ANN query), so
  exact scan is only a small-build/correctness/offline path. Year partitions
  reduce it proportionally: a one-year filter scans ~1/15–1/20 of the rows.
- **Candidate-index measurements (2026-12-09, 1 M rows; on-disk bytes/row
  including the index and the 65 B row metadata, raw planning in parentheses):**

  | path | on-disk B/row | 1 B total | board recall@10 (real 5.21 M) | latency real |
  |---|---:|---:|---:|---:|
  | **float16 + IVF_PQ 16, M=500 (selected)** | **~252.5** | **253 GB** | **0.980 (n=20) / 0.994 (n=40)** | **74 / 80 ms** |
  | C 64-bit, M=4,000 (rejected) | 172 | 172 GB | 0.708 strict position / 0.772 candidate (n=20) | 355 ms |
  | C 128/256-bit exact Hamming (rejected) | — | — | 0.915 / 0.880 candidate | — |
  | float16 + IVF_PQ 8, M=500 (synthetic 1 M) | 151 (204) | 151 GB | 0.96 | 33–34 ms |
  | float16 + IVF_RQ 5 (synthetic 1 M) | ~203 (257) | ~203 GB | 0.99 | 33–56 ms |
  | float16 + IVF_FLAT (synthetic 1 M) | ~271 (324) | ~271 GB | 0.99 | 30–39 ms |

  **Real-data result (60k games / 5.21 M positions):** the float16 + IVF_PQ 16
  path passes the board-level 0.975 gate (0.980 at nprobes=20/M=500; 0.994 at
  nprobes=40) and is selected. The C 64-bit path fails (0.708 strict position /
  0.584 game recall at nprobes=20; 0.908/0.752 at nprobes=400); 128/256-bit
  signatures do not close the gap. The synthetic rows are untested on real
  data and must not be used for the final build. Details:
  [`experiments/real_60k_float16_benchmark_2026-12-10.md`](experiments/real_60k_float16_benchmark_2026-12-10.md).
- **Scalar:** BTree on `game_id`, `position_hash`, `year`, `white_elo`,
  `black_elo`; Bitmap on `result`, `split`, `n_pieces`, and `phase` if present.
- **Opening filter:** BTree/Bitmap on `eco_id` if denormalised.
- **Partitioning:** one table per `year=YYYY` (or `year`/`source`), built and
  indexed independently; `--append` for new years; `optimize()` after bulk
  writes.
- **Ordering:** sort by `(game_id, ply)` on write. The builder already emits
  all plies of a game together; preserve that and compact with `optimize()`.

### Games

- BTree on `game_id` (the display lookup), `header_id`, and `content_hash`
  (dedup lookup).
- Bitmap/BTree on `year`, `result`, `eco`/`eco_id` if filtering.
- Dictionary-encode player/event strings; optional full-text index on player
  names if name search is required.

### Game windows

- **Candidate index:** float16 + IVF_PQ 16 (`nprobes=20–40`, M=500), matching
  the selected position path. Window-level recall is still to be measured; the
  table is small enough (≤51 M rows) to validate quickly.
- **Scalar:** BTree on `game_id`, `year`, `white_elo`, `black_elo`; Bitmap on
  `result`, `split`, `window_index`.
- **Layout:** one global table (~51 M rows max) with `year`/elo/result
  denormalized for filters. Partition by year only if it grows past ~100 M
  rows. Sort by `(game_id, window_index)`.

### Openings

- BTree on `eco_id`, `eco`, `family_id`.

### Opening book and stats

- `opening_positions`: BTree on `position_hash` (PK).
- `opening_occurrences`: BTree on `position_hash`; BTree on `game_id` for
  “this game’s opening plies”.
- `opening_position_vectors`: ANN on `vector`; BTree on `position_hash`.
- `opening_position_codes`: BTree on `position_hash`, Bitmap on `eco_id`.
- `opening_stats`: BTree on `position_hash`.
- `opening_stats_yearly`: BTree on `position_hash`, Bitmap on `year`. LanceDB
  does not support composite BTree indexes; if `(position_hash, year)` point
  lookups dominate, add a derived `stats_key` column and index that instead.
- `opening_moves`: BTree on `position_hash`; BTree on `child_hash` if child
  lookups are needed.

### Dedup and ingest provenance

- `game_content`: BTree on `content_hash` (not unique), `canonical_game_id`
  (unique per game).
- `game_aliases`: BTree on `alias_game_id` (PK), `canonical_game_id`,
  `content_hash`.
- `ingest_batches`: BTree on `batch_id`, `status`, `source_sha256`.

## 7. Query path

```text
query position
  -> compute position_hash
  -> if hash in opening_positions:
       route to the opening path:
         opening_position_vectors ANN (if present) for similar opening nodes
         opening_stats / opening_moves for statistics
         opening_position_codes / openings for codes
       do NOT query the post-opening positions candidate index
  -> else:
       embed -> float16 (GPU)
       -> IVF_PQ 16 ANN on positions.vector over the relevant year partitions
            with filters
            (year, elo, result, n_pieces, optional eco_id/player ids)
       -> merge top-M candidates (M=500)
       -> exact float16 cosine rerank (refine_factor=1) -> top-k
       -> group by game_id, keep best ply            # existing group_position_hits
  -> batch SELECT games WHERE game_id IN (top N)   # one BTree lookup, no N+1
     (resolve any legacy/duplicate id through game_aliases first)
  -> resolve openings dimension (cached)
  -> for the selected game: replay moves from start_fen
       -> all plies / SAN / FENs
  -> highlight the hit's ply; decode the hit's packed_position for the FEN
```

Important properties:

- The ANN is a **two-stage search**: an IVF_PQ 16 candidate pool (M=500),
  then exact float16 cosine for the rerank. Real board recall@10 is 0.980 at
  nprobes=20 and 0.994 at nprobes=40; the gate is 0.975. Pool sizes above 500
  do not improve recall — `nprobes` is the recall knob.
- The game lookup is batched (`IN (...)`), not one query per game.
- Display replays the stored move list; it does **not** scan ~80 rows from
  the 1B-row `positions` table.
- The hit already carries `packed_position`, so the matching board is decoded
  directly.
- Motif/piece reranking still computes candidate features on the fly from
  `packed_position` (the vector DB does not store the 387-byte motif record).

### Game-window query

```text
query game window (or a query game split into the same 30-ply windows)
  -> float16
  -> IVF_PQ 16 ANN on game_windows.vector with filters
     (year, elo, result, optional window_index)
  -> top-M=500 candidates -> exact float16 cosine rerank -> top windows
  -> group by game_id, keep the best window score
  -> batch fetch games + openings
```

Game-window vectors are for **game-level similarity**. Do not compare a
single-position vector against a game-window vector: they are the same latent
space but a different granularity. Position-to-game retrieval uses the
`positions` table and groups by `game_id`; game-to-game retrieval uses
`game_windows`. If a query game is available, embed its four windows and take
the best window-pair score (or mean over windows).

### Classical filters/groupbys (U3)

```text
filters + group_by + aggregates
  -> games/game_windows/openings: LanceDB filtered scan or BTree point lookup
  -> positions: DuckDB/Polars over the Lance/Parquet files
  -> serving aggregates: opening_stats / opening_stats_yearly / player counts
```

Do not route a 1 B-row groupby through the vector query API. Filtered ANN is
the serving path; ad hoc analytics belongs to the columnar query engine.
`games` (~12.8 M rows) is small enough to scan directly.

### Game moves by position (U4)

```text
FEN/packed -> position_hash
  -> positions WHERE position_hash = ?
  -> (game_id, ply) occurrences
  -> batch games WHERE game_id IN (...)
  -> moves + start_fen -> replay -> SAN/FEN
```

If the exact position occurs in many games, return a bounded sample or rank by
date/Elo. The packed board is the exact verification key.

### Opening stats and codes (U5/U6)

```text
FEN/packed/move sequence -> position_hash (polyglot/Zobrist)
  -> opening_positions (book node?) + opening_position_codes -> openings
  -> opening_stats / opening_stats_yearly / opening_moves
```

For a move sequence, walk one ply at a time and keep the deepest book match.
If a dimension is not materialized, fall back to the DuckDB analytics path.

## 8. Storage budget at 1 B positions

1 B positions ≈ 12.8 M games at ~78 plies/game.

| item | size |
|---|---:|
| `positions` after the opening cut (~834 M rows, 64-d float16 + 34 B board + 8 B hash + ~23 B metadata; 193 B/row live, ~252.5 B/row on disk incl. PQ + scalar indexes) | ~211 GB |
| `games` (12.8 M × ~340 B) | ~4.5 GB |
| `game_windows` (≤51.2 M rows × ~97 B + Hamming index) | ~5–7 GB |
| dedup/ingest tables (§5.7: `game_content`, `game_aliases`, `ingest_batches`) | ~0.5–0.7 GB |
| `openings` (~3.5 k rows, names + PGN lines) | <1 MB |
| opening book/stats tables (§5.6) | ~1–2 GB |
| `opening_occurrences` (optional, ~166 M × 18 B) | ~3 GB |
| `opening_position_vectors` (optional, ~0.1–1 M × 64 B) | 6–64 MB |
| optional PGN column | ~15–25 GB |
| scalar indexes (BTree/Bitmap; included in the ~252.5 B/row positions figure) | included above |
| **total, no PGN, with occurrences** | **~229 GB at 834 M / ~271 GB at 1 B** |

The **production** float16 layout is **193 B/row live** (~1.01 GB for 5.21 M
positions; the benchmark artifact with the zero-filled signature measured
201 B/row / 1,047 MB), the IVF_PQ 16 index is **21.0 B/row** (109 MB), and the
directory after cleanup is **~252.5 B/row** (~1.32 GB; artifact 260.5 B/row /
1,357 MB). Extrapolated to 834 M this is **~211 GB** and to 1 B **~253 GB**.
The total is ~229 GB at 834 M and ~271 GB at 1 B with the small tables and
optional occurrences; it fits the 382 GB disk with ~110 GB headroom at 1 B but
**not** the 128 GB RAM node.
The 512-d fp16 index is ~1 TB and does not fit.

The 16.6% cut is an **upper bound** measured with “last in-book ply”; the
initial-contiguous-prefix definition in §9.6 may cut less. Re-measure and
update this table after the book build.

**Index-size note:** the measured float16 IVF_PQ 16 index is **21.0 B/row**
(109.3 MB at 5.21 M); scalar BTree/Bitmap indexes add ~38 B/row, for ~252.5
B/row total on disk in the production schema. The exact rerank fetches the 128 B float16 `vector`
column for the 500 candidates. The old Hamming index measured 11.4 B/row
synthetic and ~35 B/row for all indexes on the real int8 table. The binding
issue was candidate quality, not storage.

## 9. ETL changes

### 9.1 Games sidecar (required)

Extend the PGN pass (`src/dataset/etl.py`, `PGNProcessor`) to emit one `games`
row per game alongside the packed positions:

- headers: `White`, `Black`, `WhiteElo`, `BlackElo`, `Result`, `UTCDate`,
  `Event`, `Site`, `Round`, `ECO`, `Opening`, `Variation`, `FEN`/`SetUp`;
- mainline UCI moves (the pass already iterates `game.mainline_moves()`);
- `header_id` (the legacy deterministic header hash) and the content-aware
  `game_id` (D17);
- `content_hash` (variant + canonical start FEN + mainline UCI), `n_plies`,
  `start_fen`;
- `eco_source` and derived ECO when the header is missing;
- the PGN file path + byte offset, so pass 2 can seek without re-scanning the
  whole corpus.

The current shards were written without these fields, so the existing index
needs either a **backfill** from the PGN source or a **sidecar build** that
re-parses the PGNs. Because `content_hash` needs the move list, the sidecar must
come from the PGNs; the packed shards alone cannot populate it.

The existing ETL `_dedup_chunk` only removes consecutive rows with the same
header `game_id`. Keep it as a cheap exact-header pass, but it is **not** the
authoritative dedup: re-publications with different headers survive it. The
content-hash dedup in §9.7 is the filter that decides what is embedded.

### 9.2 ECO derivation

1. Build the `openings` table once from the chosen ECO source
   (`lichess-org/chess-openings` is the proposed source) and assign a stable
   `eco_id` per line; store the table revision/hash in the manifest.
2. Use the PGN `ECO`/`Opening`/`Variation` headers when present; map the header
   to an `eco_id` (by code + name where possible, else the base code row).
3. Otherwise match the game's move sequence against the position-keyed
   `openings` table, taking the longest matching prefix.
4. Match on a position hash (polyglot/Zobrist), not only the move string, so
   transpositions are handled.
5. Record `eco_source` (unknown/header/derived) and log header-vs-derived
   disagreements.

The `game_id` hash does not include ECO, so adding it is backward compatible.

§3.2 validates steps 3–4: the `OpeningBooksECO` books are Polyglot-hash
keyed, so position-hash matching works, including transpositions. Expect
67–68% exact 3-character agreement and 91–92% volume agreement with lichess
headers, so record `eco_source` (adding a book-derived value) and log
disagreements rather than silently preferring the derived code.

### 9.3 Vector build

- **Dedup first.** Run the content-hash dedup (§9.7) before this stage; only
  accepted canonical games are embedded. This is the largest compute saving on
  re-published corpora.
- Embed with the selected checkpoint
  (`foundation_64d_allmotifs/best_step16000.pt`, step 16 000) and write the
  L2-normalized vector as **float16** (`fixed_size_list<float16>[64]`). The
  int8 affine path (`fixed_size_list<uint8>[64]` plus `scale`/`low`) is legacy
  and only used for the rejected C-index benchmark.
- **Freeze the representation.** The float16 path needs no calibration; the
  int8 path computes `low`/`scale` once on a stratified sample (year × source)
  and reuses them for every append.
- Store the checkpoint path, checkpoint step, checkpoint hash, dimension,
  dtype (float16), and index/quantisation mode in the index manifest. Reject a
  build whose
  checkpoint step is not 16 000 unless the caller explicitly overrides it.
- **Batch on the GPU** (§9.7.7): one model replica per GPU, token-budget
  batches, `torch.inference_mode()`, bf16 autocast, pinned host buffers, and
  asynchronous transfers. Quantise on the GPU in the same actor.
- Write the L2-normalized embedding as **float16** in `vector`. No signature
  is needed for the selected path; the zero-filled `vector_binary` column is
  legacy and should be removed from the float16 schema.
- Build the **IVF_PQ 16** index on `vector` with ~sqrt(N) partitions and query
  `nprobes=20–40`. Fetch M=500 candidates and rerank with exact float16 cosine
  (`refine_factor=1`). Exact scan is the small-build/correctness fallback.
- Keep the existing `--partition-by year|source`, `--append`, and `--overwrite`
  flags; add `--vector-dtype fp16|int8-affine|int8-global`, `--index
  ivf_pq|ivf_flat|ivf_rq|hamming`, `--rerank-candidates 500`, `--nprobes 20`,
  `--embed-batch`, `--dedup/--no-dedup`, and `--checkpoint-step`.

### 9.4 Game-window build

- Read each accepted game's packed position stream from the pass-2
  tokenisation (or from the existing shards when they are the source and the
  game is accepted).
- Split into fixed windows: **1–30, 31–60, 61–90, 91–120**. Ignore plies >120
  for game vectors; the `positions` table still indexes all plies.
- For each non-empty window, build `CLS + (segment + SEP) × n` and run the
  selected checkpoint's `embed`; write one `game_windows` row per window with
  `n_positions` ≤ 30. Partial final windows embed the available positions;
  empty windows are skipped.
- Quantise each window with affine int8 using a per-window-index calibration
  (four `scale`/`low` pairs), 64 B/vector. Derive its 64-bit `vector_binary`
  signature and reuse the same Hamming candidate + int8 exact-rerank policy as
  the position index (`nprobes=20`, M=4 000).
- Store the checkpoint step/hash, quantisation mode, and window-policy version
  in the manifest.
- Cost: each 30-position window is ~2048 tokens, so one window for 12.8 M
  games is ~26 B tokens. A full four-window set is ~105 B tokens (~1.5× the
  1 B-position pass); the expected ~2.5 windows/game average is ~65 B tokens
  (~1×). Plan GPU time accordingly.

### 9.5 Position hash and opening book/stats build

- During the position build, compute the 64-bit polyglot/Zobrist
  `position_hash` for every row and store it in `positions`. Verify against the
  packed board on a sample; the packed board remains the exact key.
- Build `opening_positions` from the ECO/Polyglot books: one row per book node
  with `position_hash`, packed board, parent, move, depth. Import the
  `opening_position_codes` many-to-many rows from the book/ECO source.
- Compute `opening_stats` and `opening_stats_yearly` by grouping
  `positions`/`games` by `position_hash` for book nodes (DuckDB/Polars, not
  the serving path). Count **distinct `game_id`** per position, not raw rows:
  a game can repeat a position. Compute `opening_moves` from consecutive
  positions or from the PGN move list for book nodes.
- Recompute per year partition on append; merge aggregates. Keep the
  book/stat table revision and source hashes in the manifest.

### 9.6 Opening-prefix cut (D15)

Run this after `opening_positions` is built and before/alongside the position
build:

```text
book_hashes = set(opening_positions.position_hash)   # broadcast to workers
for each game:
    book_end = 0
    for ply, segment in enumerate(game.positions, start=1):
        h = position_hash(segment)
        if h in book_hashes:
            book_end = ply
        else:
            break                    # initial contiguous prefix only
    games.book_end_ply = book_end
    for ply, segment in enumerate(game.positions, start=1):
        if ply <= book_end:
            if keep_opening_occurrences:
                opening_occurrences.append((position_hash(segment), game_id, ply))
            continue                 # no vector row for the prefix
        positions.append(PositionRow(..., ply=ply))
```

Rules:

- The cut is the **first non-book ply**, not the last book node the game ever
  reaches. A later transposition back into book does not extend the prefix.
- No book match, non-standard start, or a non-book first ply → `book_end = 0`
  and the game keeps all positions.
- `ply` stays absolute; `games.moves` is unchanged and game display replays
  from ply 1.
- The cut applies to `positions` only. `game_windows` still uses the fixed
  1–30/31–60/61–90/91–120 windows from the full game.
- The book nodes are stored once in `opening_positions`; add
  `opening_position_vectors` only if semantic opening search is required.
- Add `opening_occurrences` only if exact opening-position → game lookup is
  required; otherwise `opening_stats`/`opening_moves` cover counts/top games.
- Record the cut policy, book revision/hash, skipped-row counts, and
  `book_end_ply` distribution in the manifest.
- Re-measure the cut with the initial-prefix definition; the earlier 16.6%
  figure was “last in-book ply” and is an upper bound. Update the storage
  estimate from the measured initial-prefix rate.

### 9.7 Ingest, dedup, and incremental updates (implementation guidelines)

This section is the build/update contract for turning PGN files into the
LanceDB dataset. It applies to the first full build and to every later append.

**In one paragraph:** parse each PGN once to compute a deterministic content
hash (variant + canonical start position + mainline UCI moves) and a metadata
fingerprint; drop header-only blocks, dedup exact/near duplicates
**before** embedding; then re-parse only accepted games on the GPU in
token-budget batches, quantise with the frozen affine codec, and append
`positions`/`games`/`game_windows` in large sorted chunks. Each batch commits
through table versions/tags and an atomically replaced manifest, so a crash
rolls back to the last good state and a re-run is idempotent. `optimize()`
folds appended rows into the ANN/scalar indexes; embedded search scans
unindexed rows (correct, slower) until it runs.

#### 9.7.1 Invariants

1. **One model, one codec per database.** Every vector row is produced by the
   checkpoint, dimension, dtype, and affine `scale`/`low` recorded in the
   manifest. A checkpoint or codec change creates a new database (or a
   shadow table); it is never mixed into an existing vector column.
2. **Dedup before embedding.** A game that is an exact or near duplicate is
   rejected before its positions are sent to the GPU. This is the main compute
   saving on re-published corpora.
3. **Stable, deterministic ids.** The same PGN bytes always produce the same
   `game_id` and `content_hash`; re-running an ingest is idempotent.
4. **`content_hash` identifies content, not a unique game.** Two canonical
   games may share it when their metadata says they are different games
   (different players/dates); `game_content` has one row per canonical game and
   is the authoritative dedup projection. Every canonical game has exactly one
   `game_content` row.
5. **The manifest is the commit point.** The serving application opens the
   table versions named in `manifest.json`, not merely the latest table
   version. A crashed batch is invisible and is rolled back.
6. **One writer at a time.** A dataset-level advisory lock serialises ingest.
   Readers can continue on the last committed manifest while a batch is built.

#### 9.7.2 Canonical content hash and game identity

`header_id` is the existing 16-hex hash of the eight header fields. It is
retained for compatibility, but it is **not** sufficient as a game identity:
two different games can share a header, and the same game can be republished
with slightly different headers.

`content_hash` is computed from the game content only:

```text
variant         = normalise(headers.get("Variant", "Standard"))
canonical_start = canonical_fen(start_fen or STARTING_FEN)
                  # piece placement, side, castling, ep; halfmove=0, fullmove=1
moves           = " ".join(move.uci() for move in game.mainline_moves())
payload         = variant + "\x00" + canonical_start + "\x00" + moves
content_hash    = blake2b(payload.encode("utf-8"), digest_size=16).digest()
```

Rules:

- Mainline only. Ignore comments, NAGs, variations, move numbers, and SAN vs
  UCI spelling; UCI normalises castling, promotion, and en passant.
- Include the start position and the variant. A game from a non-standard FEN is
  never a duplicate of a standard-start game. `games.start_fen` keeps the
  original FEN for replay; the hash uses the canonicalised form, so do not
  overwrite the display FEN with the canonical one.
- Do **not** include the result, date, players, ECO, or annotations. Those are
  metadata; the same moves with a corrected result must still dedup.
- Use 128 bits, stored as `fixed_size_binary[16]`. A 64-bit key has a
  non-trivial birthday-collision probability at 100 M+ games.
- `game_id = first 8 bytes of SHA-1(header_identity ‖ content_hash)`, read as
  `uint64`. It is content-aware (D17), deterministic, and does not change when
  ECO or other metadata is added.
- Because the id changes for the new build, any `split` assignment derived from
  it also changes. That is acceptable for the search database; if a training
  corpus must preserve its existing split, derive `split` from `header_id`
  instead (or carry the old split through the sidecar).
- The HF training shards may keep the legacy header id. The search ingest
  computes the content-aware id and stores `header_id` so the two datasets can
  be joined; do not silently change the training shard id unless the training
  split is intentionally rebuilt.
- Keep `n_plies` on `games`; on insert, verify that a `content_hash` match also
  has the same `n_plies` (defence against a hash collision or a corrupt row).
- **Zero-move records are not games.** A PGN block with headers but no movetext
  has no content hash. Count it as `empty_games` and skip it before dedup; do
  not insert an empty-move sentinel into `game_content`. A first scan of
  `chessmont.pgn` found many such header-only blocks; without this rule they all
  collide on the empty move list and look like duplicates.
- If a generated `game_id` already exists with a different `content_hash`,
  append a deterministic salt to the hash input and log the collision. This is
  a ~2^-64 event but must not silently merge two games.

#### 9.7.3 Near-duplicate rule

Two games are dedup candidates when `content_hash` and `n_plies` match. The
metadata check then classifies the pair:

```text
players_match:
    for each colour:
        token sets after NFKD + accent stripping + casefold + punctuation
        removal are equal, or one contains the other with >= 2 tokens,
        or token Jaccard >= 0.9

date_match:
    prefer UTCDate, fall back to Date; parse to a date
    both dates known  -> |date_a - date_b| <= 1 day
    one/both unknown  -> true

result_match:
    equal, or one/both unknown ("*" / missing)

duplicate      = content_match and players_match and date_match and result_match
ambiguous      = content_match and players_match and not (date_match and result_match)
```

| content | players | date | result | decision |
|---|---|---|---|---|
| same | match | match | match | skip new, alias |
| same | match | match | differ | keep both, log ambiguous |
| same | match | differ | any | keep both (rematch) |
| same | differ | any | any | keep both (repeated line / misaligned header) |
| different | — | — | — | keep both |

The “keep both” rows mean one `content_hash` can map to several canonical
games; `game_content` is keyed by `(content_hash, canonical_game_id)`, not by
`content_hash` alone.

- **Event, site, round, Elo, and time control are quality signals, not gates.**
  Re-publications often change the event label, site URL, round, or Elo by a
  few points while keeping players, date, and moves.
- **Same moves, different players → keep both.** This is a genuine repeated
  line (engine matches, exhibitions, or a database error); dropping it would
  lose a real game.
- **Same moves, same players, dates far apart → keep both.** It is a rematch or
  a repeated game, not a re-publication.
- **Ambiguous → keep both and log.** A JSONL audit row records the two ids,
  the differing fields, and the decision. This avoids silently destroying data
  when a result or date is corrupt.
- Normalisation examples: `Carlsen, Magnus` = `Magnus Carlsen`;
  `Nakamura, Hikaru` with accents/case variants matches; `2020.07.12` and
  `2020.07.13` match; `1-0` and `1/2-1/2` do not. Partial/unknown dates such as
  `2026.03.??` or `????.??.??` are treated as missing for `date_match`, but the
  raw string is preserved on the game row.

**Sample audit (preliminary: 20 k games per file).** A first pass over
`LumbrasGigabase_OTB`, `LumbrasGigabase_Online`, and `chessmont` found:

- **OTB:** 20 k games, 0 empty, 11 same-content groups (11 extra rows). All 11
  pairs had **different players** (mean player-token Jaccard 0.006) but the same
  date/event/site and identical long move sequences (49–78 plies). These are
  not duplicates under D18; content-only dedup would wrongly drop 11 games.
- **Online:** 20 k games, 0 empty, 10 same-content groups (17 extra rows). One
  group is the target case: same players/result/Elo, but a different event/site
  label and a missing day in the date. Another group contains bot games whose
  85-ply content reappears under different bot names/dates; D18 keeps them
  because the players differ, but they are a candidate for a source-specific
  bot policy later.
- **chessmont:** 20 k games, 5 346 empty (26.7%) and 14 654 non-empty.
  Among the non-empty games there were only 8 same-content groups (13 extra
  rows), and most pairs had different players/dates/events (short draws from
  different decades). The raw “thousands of duplicates” were empty games
  sharing the empty move list; the non-empty duplicate rate is ~0.09%.

This confirms three rules: skip empty games before hashing, keep the metadata
gate (players/date/result) rather than collapsing every content match, and
report the **non-empty** duplicate rate, not the raw content-hash count. The
20 k audits are a calibration sample; run the same script on the user’s full
sample before freezing the thresholds.

A larger confirmation comes from the 40 `data/raw` monthly files: **340 605
games**, 2 029 duplicate header ids (0.60 %), 669 extra same-content rows
(0.20 %), and 120 same-content groups. Most groups are **2-ply games** with
different players; content-only dedup would collapse them, while the metadata
gate keeps them. The gap between 2 029 header duplicates and 669 content
duplicates also shows that header-only dedup would collapse ~1 360 more rows
than content dedup — some are different games or empty blocks, so the existing
header-id dedup is unsafe as the authoritative filter. This is the strongest
evidence that `content_hash` identifies **content**, not a unique game, and
that `game_content` must allow several canonical games per hash. The same run
took 30 min 55 s on one core (~184 games/s, ~14 k positions/s), matching the
CPU baseline in §9.7.13.

The OTB “different players, same 49–78-ply game” pairs are worth a separate
flag: they may be source header/movetext misalignments rather than genuine
repeated games. Keep both by default (D18) and emit them to the ambiguous
audit log, so a source-specific repair rule can be added later without
weakening the general dedup rule.

At the measured rates (same-content candidates ~0.05–0.2% across the samples,
most of which are kept because the players differ), dedup is a **correctness
and idempotency** feature, not a storage saver: the ~0.5–0.7 GB of dedup tables
costs more disk than it removes from this corpus. Its value is avoiding
duplicate retrieval results, avoiding repeated GPU embedding on re-ingest, and
making appends reproducible. Re-measure on the full corpus; if the rate is much
higher (e.g., overlapping archives), the storage case improves.

#### 9.7.4 Canonical selection and metadata enrichment

When a group of duplicates is found, keep one canonical row:

```text
score = 4 * date_known
      + 2 * both_elos_known
      + 2 * event_and_site_known
      + 1 * result_known_and_not_unknown
      + 1 * pgn_or_annotations_present
tie-break: smaller game_id (deterministic)
```

- A `content_hash` may map to **several canonical games**. First find the
  canonical whose normalised metadata matches the candidate (players/date/
  result). If none matches, the candidate is a new canonical game with the same
  content hash and gets its own `(content_hash, canonical_game_id)` row.
- If the matching canonical wins, skip the new row and insert a `game_aliases`
  row pointing at it. Increment `game_content.n_variants` for that
  `(content_hash, canonical_game_id)`, update `last_seen`, and bump
  `games.dedup_group_size`.
- If the new row wins, update **only the metadata columns** of the matching
  canonical `games` row with
  `merge_insert("game_id").when_matched_update_all().execute(patch)`; never
  rewrite the positions/game-window vectors, because the content is identical.
  Alias any new `header_id`/`game_id` to that canonical. `game_id` is immutable:
  a metadata enrichment does not recompute it, so the id remains the stable
  handle even though the stored players/date/event now come from a better
  source. Keep the original `header_id` and put the enriched header id in
  `game_aliases`.
- If the pair is exact (all normalised metadata equal), skip it and alias.
- `game_aliases.reason` distinguishes exact, near, header-collision, and legacy
  ids so a lookup by an old id still resolves. Resolve a requested id by
  checking `games.game_id` first, then `game_aliases.alias_game_id`; an alias
  must never shadow a live canonical id.
- A duplicate is recorded, not physically deleted, so the dedup decision is
  auditable. A separate `--forget-game` operation can tombstone a canonical row
  if a bad game was admitted; it must also remove the corresponding
  `game_content` row and aliases, otherwise the hash still blocks re-ingest.
- ECO/opening fields are derived after dedup, so they do not affect canonical
  selection. The canonical row gets the same derived ECO as any duplicate would
  have had, because the moves and start position are identical.

#### 9.7.5 Dedup lookup at scale

- `game_content.content_hash` is the authoritative set. At the start of an
  ingest, load the column into a sorted NumPy `S16` array:
  ~205 MB at 12.8 M games, ~1.6 GB at 100 M. Membership testing for a batch is
  a vectorised `np.searchsorted`; because a hash can repeat, use the
  left/right bounds to fetch the full range of canonical games for a hit.
- Fetch metadata only for the hashes that hit. A hit can return **several**
  canonical games for the same content hash; batch the hits through the
  `content_hash` BTree into `game_content` + canonical `games` rows and compare
  the candidate against each. A content hash with no matching metadata creates
  a new canonical game, not a duplicate.
- Resolve duplicates **within the incoming batch** first: sort by
  `content_hash`, group adjacent rows, compare metadata, pick a winner, then
  compare the winners against the existing set. This avoids order-dependent
  decisions and makes the batch idempotent.
- For corpora beyond ~100 M games, partition the candidate table by the first
  byte of `content_hash` and process one bucket at a time; each bucket has a
  bounded hash set. A Bloom filter is an optional negative-screen, not the
  source of truth.
- Keep `game_content` and `game_aliases` indexed with BTree; they are small and
  are also used for ad hoc “find this game by content” queries.

#### 9.7.6 Full build: two passes over the PGNs

The full 1 B-position corpus cannot hold all packed token streams in memory.
Use offsets, not a second copy of the corpus:

```text
inventory      : list PGN files, sizes, sha256, header-only game counts
pass 1 (CPU)   : headers + filters + mainline UCI + content_hash + metadata
                 skip n_plies == 0 as empty_games
                 -> candidate table (source, byte_offset, header_id,
                    content_hash, n_plies, normalised metadata)
dedup          : hash-partitioned sort/group over the candidate table
                 -> accepted games + alias/duplicate counts
pass 2 (CPU/GPU): seek accepted offsets -> parse -> tokenise -> embed -> int8
                 -> write fresh DB directory (positions, games, game_windows,
                    openings, opening book/stats, dedup tables)
index/validate : scalar indexes, Hamming candidate index, opening stats, manifests, smoke tests
publish        : tag the build, write manifest, swap the `current` symlink
```

- **Pass 1 is cheap.** It stores ~100–150 B/game (offset, hashes, metadata), not
  the move list or token stream: roughly 1.3–2 GB for 12.8 M games. The
  `content_hash` is enough to group duplicates; if an ambiguous pair needs the
  moves, re-parse the two offsets rather than storing every move in the
  candidate table. The normalised metadata is for matching only; pass 2 writes
  the raw headers into `games`.
- **Pass 2 re-parses only accepted games.** Parsing is CPU-bound but much
  cheaper than embedding; the offset list keeps memory bounded. Tokenise once
  per accepted game and feed both the position and game-window batches from
  that stream; do not re-parse for windows.
- **Dedup runs between the passes**, so duplicate games never reach the GPU.
  Use the columnar engine chosen for U3 (Polars or DuckDB) to sort/group the
  candidate table by `content_hash`; this is a one-off batch job, not a serving
  query. The within-group metadata comparison is a small Python/Polars step on
  the duplicate groups only.
- **Build into a fresh directory** (`data/position-db-<date>/`). Validate it,
  then atomically repoint `data/position-db` (symlink) or rename. The previous
  build stays available for rollback. If symlinks are undesirable, publish a
  tiny `current.json` pointer and have the app open the directory it names.
- **Filters apply in pass 1.** Subsampling, time-control, variant, and
  malformed-game filters run before hashing so the dedup set reflects the games
  that would actually be indexed.
- The existing packed HF shards are not a substitute for pass 1: they contain
  positions but not the move list/headers needed for `content_hash`, ECO, or
  dedup. A PGN sidecar build is required.

#### 9.7.7 GPU embedding stage

Use Ray Data batch inference (the repo already uses Ray) or an equivalent
actor pool:

```python
ds.map_batches(
    EmbedActor,
    num_gpus=1,
    batch_size=embed_batch_size,       # positions or a token budget
    compute=ray.data.ActorPoolStrategy(size=num_gpus),
)
```

Guidelines:

- **One model replica per GPU.** Load the frozen checkpoint once per actor in
  `__init__`, call `model.eval()`, and keep it on the device.
- **Batch by token budget, not by game count.** Games have 20–120+ plies; a
  fixed game count produces wildly varying padding. Accumulate positions until
  the padded token count (or a maximum position count) reaches the target, then
  run one forward pass. Start with 512–2 048 positions per batch and tune to
  ~80% of GPU memory.
- **Overlap CPU and GPU.** Parse/tokenise in parallel workers and pre-fetch the
  next batch while the GPU runs. Pin host buffers and use
  `tensor.to(device, non_blocking=True)`. Wrap the forward pass in
  `torch.inference_mode()` (not just `no_grad`) and use bf16 autocast, matching
  the existing `embed_tokens` path.
- **Quantise on the GPU.** Apply the frozen per-dimension affine transform
  `q = clip(round((v - low) / scale), 0, 255).astype(uint8)` in the same actor.
  Verify parity against the NumPy codec on a sample; do not let PyTorch and
  NumPy rounding diverge.
- **Calibrate once and freeze.** Compute `low`/`scale` on a stratified sample
  (year × source, all four window indices) and store them in the manifest. Every
  append reuses them. Track the fraction of values clipped at 0/255; if it
  exceeds a small threshold (e.g., 0.1%), the distribution has shifted and the
  codec must be recalibrated with a full vector rebuild.
- **Embed game windows from the same pass.** A window is
  `CLS + (segment + SEP) × n` for n ≤ 30; reuse the game’s already-tokenised
  positions. Do not re-parse for windows.
- **GPU is effectively required for the full build.** At ~123 positions/s on
  an idle CPU, 1 B positions is ~94 days. A GPU at 5 k positions/s is ~2.3
  days; at 20 k/s it is ~14 h. Measure the actual device and record the rate in
  the build manifest.

  | GPU positions/s | 1 B positions |
  |---:|---:|
  | 5 000 | ~2.3 days |
  | 10 000 | ~1.2 days |
  | 20 000 | ~14 h |
  | 50 000 | ~5.6 h |

  These exclude PGN parsing, dedup, window embedding, and index build; add
  those from the phase-5 benchmark. The game-window pass adds roughly one
  additional position-pass-equivalent (see §9.4), so budget ~2× the position
  embedding time for the full build. §9.7.13 gives the end-to-end table and the
  measured CPU feed rate.
- **Keep the CPU side fed.** Measured on the local 16-CPU box (4 000 elite
  games, 314 806 positions, 78.7 plies/game): **15 857 positions/s/core** for
  PGN parse + `board.push`, and **7 009 positions/s/core** with token encoding
  and content hashing (~89 games/s/core). The content hash is negligible; the
  board replay and token encoding dominate. At 16 cores, ideal tokenisation is
  ~112 k positions/s, so the CPU can feed a GPU up to ~100 k positions/s.
  Above that, add cores or optimise the encoder. See §9.7.13.
- **Stream, do not materialise.** Consume the Ray dataset with
  `iter_batches`, and let the LanceDB writer buffer ~100–200 MB per `add`.
  Materialising the full embedded dataset would need the whole vector column in
  RAM/object store and defeat the two-pass design.
- **Deterministic output.** Use the same checkpoint, dtype, codec, and batch
  ordering. Floating-point batch-size differences can change the last bits; the
  int8 quantisation absorbs most of it, but a rebuild should use the same
  `embed_batch_size` and record it in the manifest.

#### 9.7.8 Incremental update flow

For a new PGN file or directory against an existing database:

```text
acquire dataset lock
read manifest; verify checkpoint, codec, dimension, openings/book revisions
hash the input file(s); if a committed ingest_batches row already has the
same source_sha256, skip the file (file-level idempotency)
batch_id = next id; insert ingest_batches(status=staged)
record pre-batch table versions
pass 1 on the new PGNs only: headers, filters, moves, content_hash
dedup against game_content + within the batch
pass 2 on accepted games only: tokenise, cut opening prefix, embed
append games/positions/game_windows/opening_occurrences in large sorted chunks
update opening_stats / opening_stats_yearly deltas
upsert game_content/game_aliases; enrich canonical metadata if the new row wins
create/refresh scalar indexes; optimize() the affected tables/partitions
create tag batch-<id>; write manifest atomically; mark ingest_batches committed
release lock
```

- **Append only, except for metadata.** Positions and game windows are
  append-only; a metadata correction updates `games` via `merge_insert` and an
  alias, not a vector rewrite. If a game’s moves change, it is a different
  `content_hash` and therefore a new game; the old game remains unless an
  explicit tombstone/removal is requested.
- **Sort each write chunk by `(game_id, ply)`** (and `(game_id, window_index)`
  for windows). This preserves locality and compression even though the table
  is not globally re-sorted on every append.
- **Write large chunks.** Target ~100–200 MB or ~0.5–1 M position rows per
  `table.add` call. Tiny appends create many fragments and make compaction
  expensive.
- **Partition by year.** Appends touch only the year partitions present in the
  new games; `optimize()` only those partitions. If a new PGN spans many years,
  group rows by year before writing.
- **Opening stats are incremental.** For each new game, walk its book prefix and
  emit `(position_hash, year, result)` deltas; merge them into
  `opening_stats`/`opening_stats_yearly` and `opening_moves`. Count distinct
  `game_id`, not rows. A full recompute is a fallback for a book revision
  change, not the normal append path. If a metadata enrichment changes a
  canonical game's year or result, apply a subtract-old/add-new delta to the
  affected nodes (or recompute those nodes) so the aggregates stay exact.
- **Book/ECO revision changes require a cut rebuild.** `book_end_ply` depends on
  the book. If the book revision changes, re-run the cut for all games (a PGN
  pass) and rebuild the opening tables; do not mix cut policies in one
  `positions` table. Because the prefix rows were not stored, the safe path is
  a full position rebuild (or a retained raw-vector cache); this is a rare,
  planned operation, not part of the normal append.

#### 9.7.9 Index maintenance and query behaviour during updates

LanceDB facts that drive the design (verified against the current docs):

- Rows appended after an index build stay **outside the vector index** until
  refreshed. Embedded search still scans those unindexed rows by default, so
  results stay correct but the scan is slower. `fast_search=True` would skip
  them and hide recent games.
- `table.optimize()` performs compaction, old-version cleanup, and incremental
  index updates. It is the normal post-append operation.
- `merge_insert` is the metadata-upsert path; it matches on a key, supports a
  conditional `when_matched_update_all(...)`, and is cheaper when the key has a
  scalar index. Duplicate/null keys must be checked by the caller.

Operational rules:

- **After each batch:** `optimize()` the affected tables (or at least nightly).
  Keep `fast_search=False` (the embedded default) until the optimize finishes.
- **Thresholds:** compact when new rows exceed ~5% of a table or the fragment
  count crosses a configured limit. Rebuild the Hamming candidate index with
  `create_index(..., replace=True)` when the table grows by ~20–30%, when
  recall/latency misses the benchmark, or when the codec/checkpoint changes.
- **Retention:** pass `cleanup_older_than` to `optimize()` to reclaim space.
  Keep every version referenced by the current and previous manifests/tags.
  Never set `delete_unverified=True` while another writer may be active.
- **Candidate-index sizing is measured, not defaulted.** The selected path is
  IVF_PQ 16 on the float16 `vector` column: ~sqrt(N) partitions,
  `nprobes=20–40`, M=500, exact float16 rerank. Rebuild when the table grows by
  ~20–30% or recall misses the benchmark. If a filter is highly selective,
  increase `nprobes`/M or run an exact filtered scan rather than returning
  fewer than M candidates. Real board recall@10 is 0.980–0.994 at M=500.
- **Scalar indexes:** `game_id`, `header_id`, `content_hash`, `position_hash`,
  `year`, elo, `utc_date` (BTree); `result`, `split`, `n_pieces`,
  `window_index` (Bitmap). Create them before the first large query and refresh
  them with `optimize()` after appends.

#### 9.7.10 Commit, rollback, and idempotency

- The manifest records, for every table, the **version** the serving app should
  open, plus the current `batch_id`, build id, and source hashes.
- **Commit protocol:** write all table data → create `batch-<id>` tags → write
  `manifest.json.tmp` → fsync → `os.replace` to `manifest.json` → mark
  `ingest_batches` committed. The manifest replace is the single atomic commit
  point.
- **Crash before the manifest replace:** on restart, read the last committed
  manifest, `checkout(version)` + `restore()` every table to those versions,
  delete the staged batch's rows/files, and mark the batch failed. Because
  table versions are immutable, this is exact and cheap.
- **Crash after the manifest replace but before optimize:** the data is already
  queryable via unindexed-row scanning. On restart, run `optimize()` and then
  update the manifest's post-optimize versions (or leave the manifest at the
  pre-optimize versions; both are correct, the latter is slower).
- **Idempotency:** re-running the same PGN produces the same `content_hash`
  values and inserts zero new canonical games. The batch is recorded with
  `games_accepted = 0`. This is a required test, not an aspiration.
- **Locking:** a file lock in the database directory; fail fast with a clear
  message if another ingest is running. Do not run `optimize()` concurrently
  with a writer.

Manifest fields (minimum):

```text
build_id, batch_id, created_at, status
checkpoint, checkpoint_sha256, checkpoint_step
dim, dtype, codec_version, scale_sha256, low_sha256, embed_batch_size
signature_bits, signature_threshold, candidate_index, nprobes, rerank_candidates
openings_revision, book_revision, dedup_policy_version,
content_hash_algorithm
source_pgns: [{path, size, sha256, mtime}]
games_seen, empty_games, games_accepted, duplicates_exact,
duplicates_near, duplicates_ambiguous, positions, game_windows
table_versions: {table: version}, tags: {table: tag}
lancedb_version, manifest_version
```

`scale_sha256`/`low_sha256` let a reader detect a codec mismatch without
loading the arrays. `signature_bits`, `signature_threshold`, `candidate_index`,
`nprobes`, and `rerank_candidates` record the candidate path; a signature or
candidate-index change requires a new build. `table_versions` is what the
application opens; the tags are for human/rollback use. For partitioned
`positions`, `table_versions` contains one entry per year table; a new year is
additive and does not invalidate the existing entries.

#### 9.7.11 Proposed CLI and module surface

These names are proposals; the BDD tests come first.

```bash
# full build into a fresh directory (validate, then swap the symlink)
uv run python -m src.run.build_position_index \
  --pgn-dir data/raw \
  --output data/position-db-2026-12-09 \
  --checkpoint models/foundation_64d_allmotifs/best_step16000.pt \
  --device cuda --dedup --batch-games 4096 --embed-batch 2048 \
  --rerank-candidates 500 --nprobes 20

# incremental append into the live database
uv run python -m src.run.ingest_pgn \
  --db data/position-db \
  --pgn data/raw/lichess_elite_2020-08.pgn \
  --device cuda --batch-games 4096 --embed-batch 2048 \
  --dedup-policy v1 --optimize after-commit
```

| module | responsibility |
|---|---|
| `src/search/game_identity.py` | canonical FEN, `content_hash`, `header_id`, content-aware `game_id` |
| `src/search/dedup.py` | metadata normalisation, duplicate/ambiguous classification, canonical scoring, in-memory hash set |
| `src/search/dedup_store.py` | `game_content`, `game_aliases` LanceDB stores and batched lookups |
| `src/search/ingest.py` | two-pass orchestration, batch commit/rollback, manifest updates |
| `src/search/embed_batch.py` | GPU actor/batch encoder, frozen codec, window batching |
| `src/run/ingest_pgn.py` | incremental CLI |
| `src/run/build_position_index.py` | full-build CLI; `--pgn-dir`, `--dedup`, `--embed-batch`, `--db` |

#### 9.7.12 Benchmarks and gates for this section

- **Dedup quality:** hand-label ~200 duplicate pairs from the sample; measure
  precision/recall of the rule. Report same-content candidates, exact/near
  collapsed, ambiguous kept, and same-content/different-player kept. The 340 k
  `data/raw` sample gives ~0.20 % same-content candidates, mostly 2-ply games
  with different players; those must be kept. Gate: no false-positive drops on
  the labelled set.
- **Dedup speed:** measure pass-1 parse+hash games/s per core and make the
  content hash a small fraction of it (the hash itself is microseconds; the
  board replay dominates). The hash-partitioned sort/group over 12.8 M
  candidates should complete in minutes, not hours. Membership + metadata
  compare on the duplicate groups should be sub-second per 1 k candidates.
- **GPU throughput:** positions/s for batch sizes 512/1 024/2 048/4 096;
  record the best and the memory headroom. Gate: the chosen size saturates the
  GPU and keeps the tokeniser fed.
- **Incremental append:** 100 k-game file end-to-end; no duplicate canonical
  `(content_hash, metadata)` pair (every duplicate is aliased); query latency
  before/after `optimize()`; rollback test after a forced failure.
- **Idempotency:** run the same append twice; second run inserts no games and
  no positions.
- **Storage:** dedup tables < 1 GB at 12.8 M games; positions/game windows
  within the §8 budget.

#### 9.7.13 Capacity planning and measured throughput

This is a planning model, not a measured GPU result. Replace the GPU default
with the phase-5 benchmark before committing to a build date.

**Measured CPU baseline** (local 16-CPU box; 4 000 elite games, 314 806
positions, 78.7 plies/game):

| CPU stage | one core |
|---|---:|
| PGN parse + `board.push` | ~15 857 positions/s |
| + token-stream encode + content hash | **~7 009 positions/s** |
| + hash only (added to the encoder) | negligible |
| tokenized game rate | ~89 games/s |

At 16 cores, ideal tokenisation is ~112 k positions/s and parse-only pass 1 is
~254 k positions/s. Pass 1 is therefore ~1.1 h for 1 B source positions; pass 2
tokenisation is ~2.5 h (windows reuse the same tokens). The CPU is not the
bottleneck until the GPU exceeds ~100 k positions/s.

**Work units at 1 B source positions:** ~12.8 M games, ~78 plies/game;
~0.834 B indexed positions after the 16.6 % opening cut; ~1 B positions inside
game windows; **~1.83 B position-equivalents** total; **~143
position-equivalents/game**.

```text
T_embed       ≈ N_position_equivalents / R_gpu
T_end_to_end  ≈ T_pass1 + max(T_tokenize, T_embed) + T_write_index
```

At 1 B positions, pass 1 + write/index/opening stats add roughly **4–10 h**
(the IVF index build is the main unknown; budget several hours and measure).

| GPU rate | embedding | end-to-end | games/s |
|---:|---:|---:|---:|
| 5 000 pos/s | ~102 h | **~4.4–4.7 days** | ~35 |
| 10 000 pos/s | ~51 h | **~2.3–2.5 days** | ~70 |
| 20 000 pos/s | ~25.5 h | **~1.2–1.5 days** | ~140 |
| 50 000 pos/s | ~10 h | **~0.6–0.8 days** | ~350 |

Smaller corpora (end-to-end, including overhead):

| corpus | source positions | ~10 k/s | ~20 k/s | ~50 k/s |
|---|---:|---:|---:|---:|
| 100 k games | ~7.8 M | ~1–1.5 h | ~40–70 min | ~30–60 min |
| 1 M games | ~78 M | ~5–7 h | ~3–4 h | ~2–3 h |
| 12.8 M games | ~1 B | ~2.3–2.5 days | ~1.2–1.5 days | ~0.6–0.8 days |

Caveats:

- The checkpoint is 22.4 M parameters (512-wide, 6-layer), so 10 k–50 k
  positions/s is a reasonable planning range for a modern GPU, but it is not
  measured here. **Use 20 k positions/s as the default until phase 5.**
- A 30-position game window is a ~2 k-token sequence; attention overhead may
  make its per-position throughput lower than a single-position batch. Measure
  positions/s separately for the position and window passes.
- Index build and opening-stat aggregation can dominate the 4–10 h overhead at
  1 B rows; time them explicitly.
- Dedup savings are small on the sampled corpora (same-content candidates
  ~0.05–0.2%, most kept because the players differ), so dedup does not
  materially shorten the build; overlapping archives would change that.
- Incremental appends are at the low end of the table because they skip the
  full candidate-index rebuild; a 100 k-game append is roughly 30–60 min.

Phase-5 gate: record measured GPU positions/s (both passes), CPU positions/s
per core, write/index time, and end-to-end wall-clock for 100 k / 1 M / 10 M
games. Replace this table with the measured numbers.

Reference behaviour used above: LanceDB vector indexes do not include rows
appended after the build until `optimize()` runs, while embedded search still
scans the unindexed rows by default (`fast_search=True` skips them);
`optimize()` bundles compaction, cleanup, and incremental index updates;
`merge_insert` supports conditional metadata upserts; and table
versions/tags/checkout/restore provide the rollback primitive. PyTorch
`inference_mode`, pinned host buffers, and bf16 autocast are the inference
throughput levers; Ray Data `map_batches(num_gpus=1,
compute=ActorPoolStrategy(...))` is the batch-inference path.

## 10. Code layout and tests

### New/changed modules

| module | change |
|---|---|
| `src/search/schema.py` | `GameRow`, `game_schema`, `GameWindowRow`, `game_window_schema`, `OpeningRow`, `opening_schema`, plus opening node/code/stats/move schemas; `position_hash` on `PositionRow`; `vector_binary` on positions/windows; `content_hash`/`header_id` on `GameRow` |
| `src/search/game_identity.py` | canonical FEN, `content_hash`, `header_id`, content-aware `game_id`, collision handling |
| `src/search/dedup.py` | metadata normalisation, duplicate/ambiguous classification, canonical scoring, in-memory sorted hash set |
| `src/search/dedup_store.py` | `game_content`, `game_aliases`, `ingest_batches` LanceDB stores and batched lookups |
| `src/search/ingest.py` | two-pass ingest orchestration, batch commit/rollback, manifest updates |
| `src/search/embed_batch.py` | GPU actor/batch encoder, frozen codec, game-window batching |
| `src/search/games_store.py` | LanceDB store for `games` (create, add, get by id, batch get, metadata upsert) |
| `src/search/game_windows_store.py` | LanceDB store for `game_windows` (add windows, Hamming candidate search, int8 rerank, group by game) |
| `src/search/openings_store.py` | LanceDB store for `openings` (import, lookup by `eco_id`/code/family) |
| `src/search/openings.py` | parse ECO headers; longest-prefix/position-hash derivation; `eco_id` mapping |
| `src/search/position_hash.py` | polyglot/Zobrist hash for packed boards and move sequences |
| `src/search/opening_cut.py` | initial-contiguous-book-prefix cut, `book_end_ply`, optional occurrences |
| `src/search/opening_ingest.py` | derive occurrences/stats/yearly/moves from a game's book prefix; merge into the opening stores |
| `src/search/opening_book_store.py` | LanceDB stores for `opening_positions`, `opening_occurrences`, `opening_position_vectors`, `opening_position_codes`, `opening_stats`, `opening_stats_yearly`, `opening_moves` |
| `src/search/analytics.py` | DuckDB/Polars groupbys over the columnar files (U3/U5 fallback) |
| `src/search/moves.py` | pack/unpack UCI moves (`uint16`) |
| `src/search/signature.py` | 64-bit binary signature from affine int8 codes (`bit i = code i >= 128`); Hamming candidate support |
| `src/search/index.py` | build `positions` (post-prefix), `games`, `openings`, `game_windows`, and opening book/stats; apply the D15 cut and the D17/D18 content-hash dedup |
| `src/search/query.py` | `fetch_games`, `assemble_game`, `search_game_windows`, `find_games_by_position`, `opening_stats`, `opening_codes`; resolve `game_aliases`; route in-book queries to the opening path |
| `src/run/build_position_index.py` | full-build flags: `--pgn-dir`, `--dedup`, `--embed-batch`, `--db`; int8 dtype, position hash, dedup/cut, four main tables + opening book/stats |
| `src/run/ingest_pgn.py` | incremental append CLI: dedup, GPU embed, batch commit, optimize |
| `scripts/analysis/dedup_audit.py` | sample PGNs; exact/near/ambiguous rates, empty-game rate, metadata-field deltas; threshold calibration |
| `scripts/analysis/ingest_bench.py` | parse/tokenize positions/s per core, GPU positions/s (both passes), write/index time; feeds §9.7.13 |
| `scripts/analysis/bench_binary_hamming.py` | binary signature + Hamming candidate benchmark (M, nprobes, signature width); feeds §4.3/§6 |
| `scripts/analysis/bench_float16_ann.py` | float16 IVF_PQ/RQ/FLAT comparison; feeds §4.3/§6 |
| `scripts/analysis/bench_exact_scan.py` | exact-scan fallback latency |
| `scripts/analysis/bench_embed_variants.py` | CPU/GPU, flash-attn and dual-stream embedding comparison |
| `scripts/analysis/verify_bulk_writes.py` | vectorized vs standard Lance row/table equality |
| `src/run/search_positions.py` | include game metadata + moves in JSON output; game-window mode |
| `src/run/serve_position_search.py` | return full game on demand |
| `src/dataset/etl.py` | emit the games sidecar (headers, moves, ECO, `content_hash`, `header_id`); offset list for pass 2 |

### Tests (BDD, written first)

- `test/unit/test_search_schema.py`: position/game/opening/window/book row
  round-trips, dtype/length validation, `game_id`/`header_id`/`content_hash`
  stability.
- `test/unit/test_openings.py`: header parsing; longest-prefix derivation;
  transposition; missing header; unknown code.
- `test/unit/test_position_hash.py`: polyglot/Zobrist consistency; side/castle/
  en-passant; packed-board verification; collision sample.
- `test/unit/test_opening_book_store.py`: book nodes, many-to-many codes,
  stats, yearly stats, continuations.
- `test/unit/test_opening_ingest.py`: book-prefix observations, continuation
  edges, aggregate population and incremental stats/yearly/move merges.
- `test/unit/test_opening_stats_build.py`: aggregation counts/results/score
  against a small hand-checked corpus.
- `test/unit/test_analytics.py`: DuckDB/Polars filters and groupbys on the
  columnar files.
- `test/unit/test_moves.py`: UCI pack/unpack round-trip, promotion/castle/
  en-passant cases.
- `test/unit/test_position_codec_batch.py`: vectorized 34-byte packing and
  piece counts against the per-position encoder, including ep/promotion.
- `test/unit/test_signature.py`: 64-bit signature stability, threshold bits,
  byte packing, and candidate recall on a small hand-checked set.
- `test/unit/test_games_store.py`: create/add/batch-get; dictionary strings;
  ECO dimension lookup; `content_hash`/`header_id` round-trip; metadata upsert
  does not touch move/vector columns.
- `test/unit/test_game_windows.py`: window boundaries (1–30/31–60/61–90/
  91–120), partial windows, >120 truncation, empty-window skipping.
- `test/unit/test_game_windows_store.py`: add/search/group; per-window
  calibration; Hamming candidate + int8 rerank.
- `test/integration/test_position_database.py`: tiny LanceDB build (two
  partitions), Hamming query → int8 rerank → group → batch game fetch → replay
  moves; verify no N+1 and correct matching ply; game-window search → group by
  game.
- `test/unit/test_query_games.py`: grouping, exclusion, metadata propagation.
- `test/unit/test_query_game_moves.py`: moves by `game_id`; occurrence lookup
  by position hash; bounded sampling for popular positions.
- `test/unit/test_opening_prefix_cut.py`: initial contiguous prefix; no book
  match; non-book first ply; transposition back into book does not extend the
  prefix; game entirely in book; trailing positions preserved; absolute `ply`.
- `test/unit/test_query_routing.py`: in-book query routes to the opening path;
  out-of-book query uses the positions candidate index; no prefix rows in
  `positions`.
- `test/unit/test_opening_occurrences.py`: exact opening-position → games;
  counts vs `opening_stats` parity.
- `test/unit/test_query_opening.py`: stats/codes for FEN and move sequences;
  multiple codes per position; deepest book match; unknown position.
- `test/unit/test_game_identity.py`: canonical start FEN (clocks ignored);
  same moves via SAN/UCI/comments → same `content_hash`; different move order or
  start FEN → different; `game_id` stable; same headers + different moves →
  different `game_id`; adding ECO does not change ids; 64-bit collision
  fallback.
- `test/unit/test_dedup.py`: exact duplicate; name-order/accent/case variants;
  date ±1 day; Elo/event/site changes; same moves + different players → keep
  both as separate canonical games sharing one `content_hash`; same moves +
  far-apart dates → keep both; ambiguous result → keep both and log; canonical
  metadata-completeness scoring; within-batch vs against-existing decisions.
- `test/unit/test_dedup_store.py`: `game_content`/`game_aliases` upsert;
  sorted-array membership with duplicate hashes; multi-canonical range lookup;
  batched metadata lookup; alias resolution.
- `test/unit/test_ingest_pgn.py`: full-build two-pass offsets; accepted-only
  embedding; incremental append; idempotent re-run inserts zero rows;
  duplicate counts; batch `staged` → `committed`.
- `test/integration/test_ingest_commit.py`: forced failure before the manifest
  replace → all tables restored to pre-batch versions; failure after commit →
  data visible and `optimize()` resumes; `fast_search` does not hide new rows
  before optimize; manifest is the source of truth.
- `test/unit/test_embed_batch.py`: frozen codec parity (NumPy vs torch);
  game-window batching; clip-rate check; int8 codes stable within the documented
  tolerance across batch sizes on a sample.
- `test/unit/test_manifest.py`: required fields; checkpoint/codec/openings/book
  revision mismatch rejected; table versions/tags recorded.

Acceptance: `uv run ruff format && uv run ruff check`, `uv run ty check`,
`uv run pytest` green.

## 11. Deferred options

- **Unique-position dedup:** `positions_unique` + `occurrences(position_id,
  game_id, ply)`. Can save vector storage for repeated openings, but popular
  positions fan out to millions of games and elo/date filters become
  occurrence-level. Revisit only if storage is the binding constraint.
  The cheaper opening-prefix variant (§3.3) is measured: 16.6% of positions,
  ~1.9 KB/game, a ~29 MB table; do it first if dedup is needed.
- **Global-scale int8:** the simpler native-cosine fallback (Jaccard 0.963,
  exact 0.800). The selected path is float16 + IVF_PQ 16; the 64-bit
  signature + decoded-rerank stage is the rejected C-index alternative (§6).
- **PGN column:** add only if annotations/exact original text are required.
- **Game-level pooling/heads:** the four raw windows are the v1. If a single
  game vector or a learned game head is needed, pool the window latents
  (mean/attention) and evaluate on a game-level benchmark; do not replace the
  four windows until that benchmark exists.
- **Motif features in the DB:** keep computing them on the fly; see §7.

## 12. Phases

| phase | deliverable | gate |
|---|---|---|
| 0 | Validate the user's sample: headers, moves, ECO derivation, `game_id`, content hash, storage | user review |
| 1 | Schema + codecs + BDD tests (positions/games/openings/game_windows/moves, position hash, content hash, dedup, 64-bit signature, opening book/stats) | tests reviewed |
| 2a | `openings` import + games sidecar ETL + ECO derivation + position hashes + opening stats + **opening-prefix cut** | parity on the sample |
| 2b | Canonical `content_hash`/content-aware `game_id`; multi-canonical `game_content`; `game_aliases`; dedup rule + canonical selection; two-pass ingest offsets | dedup precision on the labelled sample; idempotent re-run |
| 3a | All LanceDB stores, indexes, partitioning; float16 + IVF_PQ 16 (nprobes=20–40, M=500) selected; int8 + 64-bit + Hamming legacy | tiny build green; real board-level gate **passed** (0.980/0.994); int8 gate failed |
| 3b | GPU batch encoder; frozen codec; batch commit/rollback, manifest versions/tags, `optimize()` post-append | 100k-game append, forced-failure rollback |
| 4 | Query/display: U1–U6 — position/game-window search, in-book routing, classical filters, game moves, opening stats/codes | integration test |
| 5 | Benchmark 20k/100k/1M/10M: storage, candidate recall, latency, game-window latency, opening-stats latency, display latency, dedup/GPU throughput, end-to-end wall-clock vs §9.7.13, incremental append | **60k real-game float16 + IVF_PQ 16 gate PASSED** at the board level (0.980 at nprobes=20/M=500; 0.994 at nprobes=40; 74–80 ms; ~252.5 B/row). C64 failed (0.708/0.584). Window-level and 1 B benchmarks remain |
| 6 | Full 1B build and migration from the current index (full rebuild with content-aware ids) | storage fits, queries pass |

## 13. Open questions

1. **ECO granularity:** game-level ECO (recommended) or a per-position
   "still in book" flag? §3.1/§3.3 suggest game-level ECO plus an
   `in_book_plies` counter: unambiguous and cheap. A per-position `eco_id` is
   ambiguous because ~9% of book positions carry several codes.
2. **Filtering:** is ECO/opening filtering required (and exact code vs family),
   or is ECO display-only? This decides `positions.eco_id`.
3. **Players:** is player-name filtering required? This decides
   `white_id`/`black_id` + `players`.
4. **PGN fidelity:** do you need original PGN text/annotations, or are headers
   + UCI moves sufficient?
5. **ECO source/version:** which table/revision should be authoritative?
   §3: the `OpeningBooksECO` corpus is position-keyed and good for derivation,
   but it has no names. Use lichess-org/chess-openings for the authoritative
   names/codes and the books for the hash-based match, then reconcile on the
   sample.
6. ~~**Default dimension:** 64-d int8 (64 B) or 128-d int8 (128 B)?~~
   **Resolved 2026-12-09:** 64-d int8 at step 16 000 (64 B/vector); 128-d int8
   is a fallback only (§4.1).
7. **Latency target:** what p95 budget for ANN + game fetch + replay?
   **Baseline 2026-12-09:** the selected path is ~0.42–0.52 s/1B on synthetic
   data; this is a measurement, not yet a p95 target.
8. **Game-window minimum:** skip only empty windows (current plan), or also
   windows with fewer than N positions (e.g., 5)? Partial windows are kept for
   now; a minimum can be added after a game-level benchmark.
   **Whole-game minimum:** the 340 k-game audit’s same-content groups are mostly
   2-ply games. Consider a minimum ply count (e.g., ≥6 or ≥10) for the search
   index; these games are almost entirely opening-book positions, add little
   retrieval value, and inflate `games`/`game_windows`. Measure the distribution
   before deciding.
9. **Game-level benchmark:** which task validates the four windows — same
   opening family, same player, same result, or a human/Stockfish similarity
   set? The four-window policy should be evaluated before tuning boundaries.
10. **Classical analytics engine:** DuckDB, Polars, or both? This is a new
    dependency; serving-time aggregates can be precomputed without it, but
    ad hoc groupbys (U3) need a columnar query engine.
11. **Opening-stats dimensions:** overall only, or per year / Elo bucket /
    source? More dimensions multiply the `opening_stats_*` tables; start with
    overall + yearly.
12. **Popular exact positions:** when a position occurs in millions of games,
    should U4 return a bounded sample, a metadata-ranked page, or an
    occurrence count plus top games? This affects the API contract.
13. **Opening occurrences:** keep `opening_occurrences` for exact
    opening-position → game lookup, or rely on `opening_stats`/`opening_moves`
    counts/top games? The table is ~3 GB at the measured upper bound.
14. **Opening semantic search:** keep `opening_position_vectors` for “similar
    opening positions”, or route all in-book queries to the book/stats/codes
    path? The table is only 6–64 MB.
15. **Initial-prefix rate:** re-measure the cut using the
    initial-contiguous-prefix definition (§9.6); the 16.6% figure is an upper
    bound. Also audit full-game content duplicates before deciding on D16
    whole-game dedup.
16. **Content-aware `game_id` migration:** adopt D17's content-aware id for the
    new build (recommended; no per-position cost), or keep the legacy header id
    and add a 64-bit `content_id` to every table (+8 B/position, ~8 GB at 1B)?
    The former changes ids versus the old index; the latter preserves them.
17. **Dedup thresholds:** is the proposed rule (same `content_hash`, player
    token match, date ±1 day, result match) the right precision/recall point?
    The sample audit found same-content candidates at ~0.05–0.2% in
    OTB/Online/chessmont/`data/raw`, with many “same moves, different players”
    pairs that must be kept; the hand-labelled set should confirm no
    false-positive drops. The date window and player-containment rule are the
    main knobs.
18. **Dedup scope:** should an exact-content duplicate with different players
    but a very close date/event be treated as a duplicate (more aggressive), or
    always kept (current recommendation)? This decides whether repeated engine
    games are collapsed.
19. **GPU target:** which device/batch size is the build target, and what is
    the required positions/s? This sets the full-build wall-clock estimate and
    whether the tokeniser needs a separate CPU pool. §9.7.13 uses 20 k
    positions/s as the planning default until measured; include the IVF index
    build in the target, not only the embedding pass.
20. **Retention/rollback:** how many build/batch versions should be kept for
    rollback (and how often can `optimize(cleanup_older_than=...)` prune)? This
    trades disk for recovery safety.
21. ~~**Candidate index:** IVF_PQ/RQ on the int8 codes, a float16 mirror, a
    binary signature, or a manual IVF?~~ **Resolved 2026-12-10:** float16 +
    IVF_PQ 16, `nprobes=20–40`, M=500, exact float16 rerank. Rationale and
    measurements in §4.3/§6. Gate: real-data recall@10 ≥ 0.975 at M=500; the
    real board-level gate passed (0.980 at nprobes=20, 0.994 at 40).

## 14. Operations: full OTB build

The one-billion-position build runs unattended on a single rented GPU pod
(RTX 4070 12 GB, 13.4 effective cores, 31.8 GB cgroup, 500 GB disk,
$0.189/h). These operational scripts live on the pod under `/workspace`, not
in the repository.

### 14.1 Driver (`/workspace/run_full_ingest.py`)

Reads the PGN once, splits into 100 k-game chunks (10 k-game sub-chunks), and
runs one `src.run.ingest_pgn` per chunk with `--no-index --no-optimize`. State
lives in the work dir:

| file | meaning |
|---|---|
| `progress.json` | `games_done` / `chunk_index` / `batch_id`; written only after a chunk commits |
| `pending.json` | in-flight chunk: sub-chunk paths + LanceDB table versions before the chunk |
| `run.log` | one JSON record per committed chunk (positions, windows, occurrences, rate) |

Resume is two-level. After a process crash, the next run reads `pending.json`,
restores every table to its recorded version, deletes the chunk files, and
re-ingests that chunk. After pod loss, the HF snapshot supplies `db/`,
`book_db/`, `openings_db/`, and `work/progress.json`.

Each chunk runs in its own session with `--chunk-timeout 5400`; on timeout the
driver kills the whole process group. This matters because a SIGKILL of the
ingest parent alone leaves `multiprocessing` workers holding the stdout pipe,
which blocks the driver's `communicate()` forever.

### 14.2 Watchdog (`/workspace/watchdog.py`, under `supervise_watchdog.sh`)

Polls every 60 s and handles four failure classes, then finishes the run:

| condition | action |
|---|---|
| driver gone, log has no `all sources complete` | kill leftover workers, restart the chunk |
| kill leaves orphaned pool workers | killed by process-tree, session, and work-dir scope |
| no progress for 120 min | kill the build, restart |
| GPU OOM | step down one batch ladder rung per failure |
| > 8 failures without progress | stop, leave the pod alive for inspection |
| build complete | finalize → upload → verify → destroy pod |

Batch ladder (embed / window-embed): 1024/128 → 768/96 → 512/64 →
384/32 → 256/32. The 12 GB card peaks at ~11.0 GB on the positions phase at
the 768 rung, so the first OOM steps down immediately instead of paying for a
second failed 35-minute chunk.

Game windows are appended 20 k rows at a time regardless of the embed batch.
Flushing per embed batch (192 rows) creates one Lance data file per flush:
35 k files, ~1.7 MB of block overhead each, and 9.1 KB stored per 154 B row.
Positions flush at 50 k rows and do not show the effect.

Finish sequence: remove leftover chunk PGNs, then run `finalize_db.py`. It
prunes old versions first, because every committed chunk tagged its table
versions (`batch-N`) and Lance refuses to delete tagged versions; the tags are
provenance only and never read back, so they are dropped before
`cleanup_old_versions(delete_unverified=True)`. Small tables are compacted,
then the position and window indexes are built. The positions table must also
be compacted (`--optimize-positions`): its 50 k-row appends are dense but
number one fragment file per append, which reaches ~17 k files and exceeds the
Hub's 10 000 files-per-directory limit. For the same reason the publish
deletes the old `position-db-otb/db` folder before uploading the compacted
tree, and mid-build snapshots are skipped once any table directory crosses
9 000 files.
Upload `db/`, `book_db/`, `openings_db/`, and the work logs to
`patrickfrank1/test` under `position-db-otb/` with three attempts, verify the
remote file list, then destroy the instance. Any failure stops before
destruction.

Snapshots upload the same layout every five committed chunks, so a lost pod
resumes from at most five chunks back.

Successive kill-scoping bugs in this watchdog showed the same root cause: a
pattern match on `src.run.ingest_pgn` is global, so restarts must scope to the
driver's session, its descendants, and ingest children whose `--pgn` lies in
this build's work dir. The sandbox suite (`/workspace/wdtest/wd_selftest.py`)
covers the OOM ladder, stall give-up, orphan cleanup, session teardown, and a
foreign-process guard.
