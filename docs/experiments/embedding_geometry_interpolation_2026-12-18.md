# Embedding geometry through latent interpolation

- **Status:** completed — demo implemented, 20 BDD tests passing, initial
  7-pair run recorded
- **Date:** 2026-12-18
- **Checkpoint:** `data/models/foundation_64d_allmotifs/best_step16000.pt`
  (attention autoencoder, 64-d bottleneck, step 16 000)
- **Database:** `../chessdata/position-db-2025-100k/db` (6,928,972 post-opening
  positions at run time, float16 + IVF_PQ 16)
- **Depends on:** the selected retrieval checkpoint documented in
  [`embedding_compression_64d_final_2026-12-09.md`](embedding_compression_64d_final_2026-12-09.md)
  and [`embedding_compression_comparison_2026-12-09.md`](embedding_compression_comparison_2026-12-09.md),
  the position database in [`../plan_position_search_database.md`](../plan_position_search_database.md),
  and the earlier geometry analysis in
  [`umap_embedding_structure.md`](umap_embedding_structure.md)
- **App:** `src/app/embedding_interpolation/` served by
  `src/run/serve_embedding_interpolation.py`
- **Tests:** `test/unit/test_embedding_interpolation.py`

## 1. Question

What does the geometry of the chosen 64-d autoencoder embedding look like
between two arbitrary chess positions?

Linear interpolation between two position embeddings at **7 equidistant
nodes** answers two concrete questions:

1. **Decoded geometry:** if the interpolated latents are passed back through
   the autoencoder's decoder, do they produce coherent, gradually changing
   boards, or do they collapse to anchors/off-manifold tokens?
2. **Data-manifold geometry:** do the interpolated embeddings move smoothly
   through the position database, with the nearest neighbour changing
   gradually from a neighbour of the first position to a neighbour of the
   second?

The demo app exposes both views side by side for any pair of FENs so specific
pairs can be inspected interactively; the experiment records the systematic
observations from those runs.

## 2. Hypotheses

| id | hypothesis | expected signal |
|---|---|---|
| H1 | The endpoints reconstruct their input positions accurately | decoded FEN at `alpha = 0` and `alpha = 1` matches the inputs or differs only in minor state tokens |
| H2 | Intermediate latents decode to a blend of the endpoint boards | piece sets/structures change progressively across the 7 nodes rather than jumping immediately to one anchor |
| H3 | Nearest neighbours change gradually along the path | early nodes retrieve positions near A, late nodes near B, and middle nodes retrieve plausible intermediate positions |
| H4 | The linear path leaves the data manifold in the middle | intermediate nodes have lower decoder validity / lower reconstruction plausibility and/or higher nearest-neighbour distance than endpoints |
| H5 | Raw latent norm and cosine geometry expose anisotropy | raw norm may dip/rise along the segment; endpoints are not orthogonal in the model's space |
| H6 | Identical endpoint retrieval hides useful neighbours | at `alpha = 0/1` the top hit is the query itself, so skipping identical boards is necessary to expose the next neighbour |

## 3. Design at a glance

```text
FEN A, FEN B
    │
    ▼
TokenStreamEncoder: 67-token segment (64 squares + turn/castle/en-passant)
    │
    ▼
checkpoint encoder + attention bottleneck -> raw 64-d latents z_A, z_B
    │
    ▼
linear interpolation (7 equidistant nodes):
    z_i = (1 - alpha_i) * z_A + alpha_i * z_B,
    alpha_i = i / 6,  i = 0 ... 6
    │
    ├──► raw z_i ──► checkpoint decoder ──► restricted argmax per slot
    │                                      (square/turn/castle/EP ranges)
    │                                      ──► board FEN + SVG + validity
    │
    └──► z_i / ||z_i|| ──► position database search
                                  │
                                  ├──► top 1 hit
                                  └──► skip hit if identical to the decoded
                                       board or endpoint input board; take
                                       the next hit
```

### Decisions

1. **Interpolation space: raw bottleneck latent.** The decoder is trained on
   unnormalized bottleneck vectors, so it receives the raw linear blend
   `z_i`. The raw latent norm is reported per node.
2. **Nearest-neighbour space: normalized embedding.** Each interpolated raw
   latent is L2-normalized before the cosine query against the frozen
   float16/IVF_PQ database, matching how the database vectors were built.
3. **7 equidistant nodes:** `alpha_i = i / 6` for `i = 0, 1, ..., 6`.
4. **Decoder readout:** decoder logits are decoded per slot with a restricted
   argmax over the valid token range for that slot (squares: `EMPTY`/piece
   tokens; turn; castling; en-passant), so structural tokens and padding can
   never leak into the board.
5. **Nearest neighbour display:** exactly **top 1** non-identical position per
   node. If the first hit's packed board is identical to either query input
   position (`A` or `B`) or to the node's decoded board, skip it and take the
   next hit. The skipped count is reported so this is auditable.
6. **Optional database:** the app still embeds, interpolates and decodes when
   no position store is open; the nearest-neighbour field is `null` and
   `/api/info` reports `nn_enabled: false`.
7. **Demo UI:** two FEN inputs with example selectors and `Random A` /
   `Random B` buttons, one submit button, and a horizontal interpolation line:
   Position A (the left query position) is at the left end, Position B (the
   right query position) is at the right end, and the 5 interior decoded nodes
   sit between them. Each node shows alpha, latent norm, cosine to the
   endpoints, decoder validity, and the nearest database position (or an empty
   state).
8. **Random position loading:** `GET /api/random` uniformly samples a stored
   position from the database via `store.random_position()` and returns its
   FEN together with database provenance metadata (game id, ply, player names
   when the games table is available, Elo, date/year, result, split and piece
   count). The UI shows this metadata under the corresponding query input. The
   store method is implemented on the memory, LanceDB and partitioned stores;
   a missing database answers 501 and an empty database 404.

## 4. Implementation map

```text
src/app/embedding_interpolation/interpolation.py
  interpolate_latents(a, b, nodes=7)   # raw linear blend, float32
  board_tokens_from_logits(logits)     # restricted per-slot argmax -> 67 tokens

src/app/embedding_interpolation/backend.py
  CheckpointInterpolationBackend       # raw latent encode + decoder -> boards

src/app/embedding_interpolation/app.py
  create_app(backend, store=None, ...) # FastAPI: /, /api/examples, /api/info,
                                       #         /api/random, /api/interpolate

src/app/embedding_interpolation/static/index.html
  horizontal interpolation line: A at left end, 5 interior nodes, B at right
  end; example selectors and Random A / Random B buttons

src/run/serve_embedding_interpolation.py
  parse_args(argv) / build_app(args) / main(argv)

src/search/{store,memory_store,lancedb_store,partitioned_store}.py
  PositionStore.random_position(rng=None) -> PositionHit | None
```

Default CLI layout mirrors the position-search app:

```bash
uv run python -m src.run.serve_embedding_interpolation \
  --db-root ../chessdata/position-db-2025-100k
```

which resolves the index to `<db-root>/db` and the checkpoint to
`<db-root>/models/best_step16000.pt`. Pass `--index`, `--checkpoint`, `--port`
etc. to override. If the database cannot be opened the app should degrade to
decode-only mode rather than fail.

## 5. API contract

`POST /api/interpolate`

```json
{
  "fen_a": "<FEN>",
  "fen_b": "<FEN>"
}
```

Response shape:

```text
{
  "nn_enabled": true,
  "positions": {
    "a": {"fen": "...", "svg": "..."},
    "b": {"fen": "...", "svg": "..."}
  },
  "nodes": [
    {
      "index": 0,
      "alpha": 0.0,
      "latent_norm": 12.34,
      "cosine_to_a": 1.0,
      "cosine_to_b": 0.42,
      "decoded": {"fen": "...", "svg": "...", "valid": true},
      "skipped_identical": 0,
      "neighbor": {
        "game_id": "0123456789abcdef",
        "ply": 23,
        "score": 0.93,
        "fen": "...",
        "svg": "...",
        "white_elo": 2500,
        "black_elo": 2450,
        "utc_date": "2024-01-01",
        "year": 2024,
        "result": "1-0",
        "split": "train",
        "n_pieces": 24
      }
    }
  ]
}
```

`neighbor` is `null` when no database is configured or no non-identical hit
exists. Invalid FENs return HTTP 400; missing fields return HTTP 422.

`GET /api/random`

Returns a uniformly sampled position in the database with its metadata:

```json
{
  "fen": "...",
  "game_id": "0123456789abcdef",
  "ply": 38,
  "white": "Player A",
  "black": "Player B",
  "white_elo": 2373,
  "black_elo": 2196,
  "utc_date": "2025-01-24",
  "year": 2025,
  "result": "1-0",
  "split": "train",
  "n_pieces": 25
}
```

`white`/`black` are empty strings when the games table is not configured.
Returns HTTP 501 when no database is configured and HTTP 404 when the database
is empty.

## 6. Test plan (BDD, before implementation)

`test/unit/test_embedding_interpolation.py`:

1. **Equidistant raw interpolation** — given two raw latents with different
   norms, when interpolated into 7 nodes, then the rows are the raw linear
   blends at `alpha = i / 6` (not normalized) and endpoints match exactly.
2. **Dimension validation** — mismatched latent widths raise `ValueError`.
3. **Decoder readout** — given synthetic logits with high special-token
   scores, when board tokens are extracted, then the restricted per-slot
   argmax recovers the exact 67-token board segment.
4. **Seven decoded nodes** — `POST /api/interpolate` returns both inputs and
   7 nodes with alpha values, FEN/SVG boards and `neighbor: null` when no
   store is present.
5. **Space separation** — the decoder observes raw latent blends (including
   the unnormalized midpoint), while the store observes 7 unit-norm query
   vectors.
6. **Skip identical endpoint hit** — when the top hit for `alpha = 0` is the
   input board itself, the endpoint node skips it, reports the skipped count,
   and returns the second hit.
6b. **Skip query positions at interior nodes** — near-A and near-B interior
    nodes also skip hits identical to either query position `A` or `B`.
7. **Skip identical decoded middle board** — when the top hit for the middle
   node equals that node's decoded board, the node skips it and returns the
   next hit.
8. **Database availability** — `/api/info` reports `rows`, `dim` and
   `nn_enabled` correctly with and without a store.
9. **Input validation** — invalid FEN returns 400 with a readable message;
   missing `fen_b` returns 422.
10. **Web UI** — the index page contains both FEN inputs (`fen-a`, `fen-b`),
    `random-a` / `random-b` buttons, and calls `/api/random` and
    `/api/interpolate`.
11. **Line layout** — Position A (`endpoint-a`), interpolated nodes
    (`line-nodes`) and Position B (`endpoint-b`) appear in that order inside
    `interpolation-line`.
12. **Random endpoint** — `GET /api/random` returns a FEN from the database on
    repeated calls, carries the row/game metadata (including optional player
    names), and rejects missing (501) or empty (404) databases.
13. **Store random sampling** — memory, LanceDB and partitioned stores sample
    rows through `random_position(rng=...)` and return `None` when empty.
14. **Examples** — `/api/examples` exposes the built-in examples.
15. **CLI defaults** — no arguments resolve
    `../chessdata/position-db-2025-100k` (`db/` index,
    `models/best_step16000.pt`), `positions`, `float16`, `127.0.0.1:8000`;
    explicit flags override.
16. **Real backend smoke** — a tiny saved attention-autoencoder checkpoint
    loads through `CheckpointInterpolationBackend`, returns a finite raw latent
    of the configured width, and decodes a latent into a `chess.Board`.

## 7. Demo run and results (2026-12-18)

### Setup

Ran through `create_app` with the real 64-d checkpoint and the local position
database (`nprobes=20`, `candidate_limit=500`) on 7 position pairs:

| # | pair | rationale |
|---:|---|---|
| 1 | Adjacent plies, Chigorin Ruy Lopez (ply 24 → 26) | local temporal pair |
| 2 | Ruy Lopez middlegame vs Najdorf middlegame | same phase, `1.e4` different structures |
| 3 | King's Indian vs Queen's Gambit | same phase, `1.d4` different structures |
| 4 | Najdorf vs French Winawer | same phase, open vs closed `1.e4` |
| 5 | Ruy Lopez vs Opera Game | quiet vs tactical middlegame |
| 6 | Opera Game middlegame vs Lucena endgame | cross-phase |
| 7 | Database member (`r1bqk1nr/ppp3pp/...`) vs Ruy Lopez | exact DB endpoint (skip test) |

Tests: `uv run pytest -q test/unit/test_embedding_interpolation.py` → **20
passed** (full unit suite **1766 passed, 5 skipped**; `ty check` clean).

### Summary metrics

| metric | result |
|---|---:|
| endpoint token accuracy, mean (min–max) | **0.9478** (0.8507–1.0000) |
| endpoints with exact 67-token reconstruction | **1 / 14** (the database member) |
| endpoint decoded boards valid | **13 / 14** |
| intermediate decoded boards valid | **30 / 35** (85.7 %) |
| midpoint raw-norm / mean endpoint norm, mean (range) | **0.796** (0.709–0.958) |
| nearest-neighbour score, endpoint mean | **0.932** |
| nearest-neighbour score, midpoint mean | **0.813** |
| unique nearest neighbours along 7-node paths | **3–5** (mean 3.86) |
| neighbour identity changes between adjacent nodes | **2–4** (mean 2.86) |
| identical hits skipped across 49 node queries | **4** |

### Per-pair results

`pieces` is the decoded piece count at nodes `alpha = 0, 1/6, ..., 1`;
`valid` counts valid boards among the 5 intermediate nodes.

| pair | endpoint token acc A/B | valid mid | pieces across nodes | mid norm ratio | cos A–B | unique/change | skipped |
|---|---|---:|---|---:|---:|---|---|
| Adjacent plies | 0.940 / 0.970 | 5/5 | 31, 31, 31, 31, 31, 30, 30 | 0.958 | 0.836 | 3 / 2 | 1 at α=0 |
| Ruy Lopez vs Najdorf | 0.970 / 0.925 | 4/5 | 30, 29, 30, 28, 26, 27, 27 | 0.813 | 0.323 | 3 / 2 | — |
| King's Indian vs Queen's Gambit | 0.985 / 0.985 | 4/5 | 31, 31, 30, 29, 26, 25, 25 | 0.736 | 0.083 | 3 / 2 | — |
| Najdorf vs French Winawer | 0.925 / 0.970 | 4/5 | 27, 30, 30, 24, 23, 27, 27 | 0.748 | 0.118 | 4 / 3 | 1 at α=1 |
| Ruy Lopez vs Opera Game | 0.970 / 0.851 | 5/5 | 30, 29, 28, 26, 22, 21, 23 | 0.709 | 0.006 | 4 / 3 | — |
| Opera Game vs Lucena | 0.851 / 0.955 | 4/5 | 23, 20, 18, 11, 6, 4, 2 | 0.783 | 0.227 | 5 / 4 | — |
| DB member vs Ruy Lopez | 1.000 / 0.970 | 4/5 | 32, 32, 33, 29, 31, 31, 30 | 0.822 | 0.350 | 5 / 4 | 2 at α=0, 1/6 |

### Findings

1. **Endpoints decode almost exactly, but not perfectly.** Mean endpoint token
   accuracy is 94.8 % and 13/14 endpoints are valid boards; only the database
   member itself reconstructs all 67 tokens. The Lucena endpoint loses both
   kings and collapses to 2 pieces (5 input pieces), which is why one endpoint
   is invalid.

2. **Intermediate boards are surprisingly coherent, with a midpoint cliff on
   diverse same-phase pairs.** 30/35 intermediate boards are valid, and
   piece/phase progression is smooth for cross-phase pairs (Opera → Lucena:
   23 → 20 → 18 → 11 → 6 → 4 → 2 pieces). However, all three diverse
   same-phase midpoint boards (`alpha = 0.5`) are invalid: Ruy vs Najdorf is
   missing a white king, while King's Indian vs Queen's Gambit and Najdorf vs
   French Winawer each decode two kings of one colour. One DB-member pair also
   inflates to 33 pieces at `alpha = 1/3` (too many kings/white pieces). The
   decoder blends structure but loses exact king identity off the manifold.

3. **Raw norm dips at the midpoint exactly as linear geometry predicts.**
   The midpoint norm is on average 79.6 % of the mean endpoint norm (range
   70.9–95.8 %), smallest for near-orthogonal endpoints (cosine 0.006 → ratio
   0.709) and largest for the adjacent-ply pair (cosine 0.836 → ratio 0.958).
   The embeddings are not orthogonal/isotropic along arbitrary pairs; the raw
   linear path moves closer to the origin in the middle.

4. **Nearest neighbours confirm an off-manifold middle.** Mean nearest-neighbour
   cosine drops from **0.932** at endpoints to **0.813** at the midpoint
   (e.g. King's Indian vs Queen's Gambit: 0.964 → 0.771 → 0.992; Najdorf vs
   French: 0.941 → 0.730 → 0.965). The paths do not form a single smooth chain:
   only 2–4 neighbour changes and 3–5 unique neighbours occur across 7 nodes,
   with the same neighbour often persisting for several adjacent nodes. This is
   consistent with clustered/nearest-basin retrieval around a sparse middle.

5. **Identity skipping works on real data.** Four identical hits were skipped
   across 49 node queries. At the database-member endpoint the top hit is the
   query itself (skipped); the returned next neighbour has score 0.917 instead
   of 1.000. The other example pairs were not exact database rows, so their
   endpoint top hits are non-identical near matches at ~0.94–0.97.

### Hypothesis verdicts

| id | verdict | evidence |
|---|---|---|
| H1 | **partially supported** | 13/14 endpoints valid, mean token acc 0.948, but only 1/14 exact and one endpoint loses both kings |
| H2 | **supported with caveats** | piece counts blend smoothly for cross-phase/diverse pairs; same-phase paths can dip below both endpoints or inflate |
| H3 | **mixed** | neighbour identity changes gradually in count terms (2–4 changes), but often sticks to one basin; not a single smooth chain |
| H4 | **supported** | 30/35 intermediate valid; all 3 diverse same-phase midpoints illegal; midpoint neighbour score 0.813 vs 0.932 endpoints; norm dips to 0.709–0.958 of endpoint mean |
| H5 | **supported** | norm dip tracks endpoint cosine as expected for equal-norm linear blends; cosine range 0.006–0.836 |
| H6 | **supported** | exact DB endpoint top hit skipped; next neighbour returned; 4 skips total |

### Limitations

- Seven hand-picked pairs, keyed to the demo's built-in examples plus one
  adjacent-ply pair and one database-sampled position; this is an exploratory
  geometry probe, not a benchmark.
- The database row count changed during earlier development; the recorded run
  saw 6,928,972 rows. Results do not depend on that exact count beyond nearest
  neighbour candidates.
- The decoder readout uses a restricted per-slot argmax; an unrestricted argmax
  could show different failure tokens, and a beam/validity projection decoder
  is out of scope for this demo.
- The reported "valid" bit uses python-chess legality checks; a decoded board
  can be nearly right (0.95 token accuracy) and still fail because of a king
  token.

### Reproduce

```bash
uv run pytest -q test/unit/test_embedding_interpolation.py
uv run python -m src.run.serve_embedding_interpolation \
  --db-root ../chessdata/position-db-2025-100k --port 8000
```

Open `http://127.0.0.1:8000`, choose two examples (or paste FENs), and submit.
Add `--no-db` for decode-only mode.
