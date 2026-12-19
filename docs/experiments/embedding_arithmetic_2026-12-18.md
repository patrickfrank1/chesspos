# Embedding arithmetic: adding and subtracting boards

- **Status:** completed — demo implemented, 11 BDD tests passing, initial 8-run
  experiment and 80-operation minimal-edit probe recorded
- **Date:** 2026-12-18
- **Checkpoint:** `data/models/foundation_64d_allmotifs/best_step16000.pt`
  (attention autoencoder, 64-d bottleneck, step 16 000)
- **Database:** `../chessdata/position-db-2025-100k/db` (6,928,972 post-opening
  positions at run time, float16 + IVF_PQ 16)
- **App:** `src/app/embedding_arithmetic/` served by
  `src/run/serve_embedding_arithmetic.py`
- **Tests:** `test/unit/test_embedding_arithmetic.py`
- **Related:** [`embedding_geometry_interpolation_2026-12-18.md`](embedding_geometry_interpolation_2026-12-18.md),
  [`../plan_position_search_database.md`](../plan_position_search_database.md)

## 1. Question

Can board embeddings be meaningfully added or subtracted?

Concretely:

1. If two positions are encoded into raw 64-d bottleneck latents `z_A` and
   `z_B`, and we compute `z_A + z_B` or `z_A − z_B`, does the autoencoder's
   decoder produce a coherent board?
2. Is the result close to the data manifold — i.e. does the nearest
   non-identical database position have a high cosine score?
3. Does addition behave like a blend of similar positions, and subtraction
   like a meaningful residual between them?

The demo app lets us set up arbitrary boards interactively with drag and drop
(as well as random database positions), choose `A + B` or `A − B`, decode the
result, and search the database with the normalized result vector.

## 2. Design at a glance

```text
Board A / Board B
  ├── drag-and-drop setup (palette → square, square → square, square → trash)
  ├── random load from LanceDB positions table (with provenance metadata)
  └── editable FEN + turn/castling controls
        │
        ▼
TokenStreamEncoder: 67-token segment each
        │
        ▼
checkpoint encoder + attention bottleneck -> raw 64-d latents z_A, z_B
        │
        ├── operation: z = z_A + z_B  or  z = z_A − z_B   (raw latent arithmetic)
        │
        ├──► decode raw z with autoencoder decoder
        │       restricted per-slot argmax -> board FEN/SVG/validity
        │
        └──► L2-normalize z -> position database search
                top 1 hit, skipping identical board to result / A / B
```

Design decisions:

1. **Arithmetic is in the raw bottleneck latent.** No normalization before
   adding/subtracting or before decoding; the decoder was trained on raw
   latents. Only the database query vector is L2-normalized.
2. **Operations:** `A + B` and `A − B` (`add`, `subtract`).
3. **Arbitrary drag-drop boards are accepted.** The arithmetic app parses
   syntactically valid FENs without requiring `Board.is_valid()` because the
   token encoder can encode any square arrangement; drag-drop setup often
   produces incomplete/edited boards. Result legality is reported explicitly.
4. **Nearest neighbour:** exactly one nearest non-identical position; skip a
   hit if its packed board matches Board A, Board B, or the decoded result.
5. **Random loading:** both boards have a `Random A`/`Random B` button that
   samples uniformly from the database via `store.random_position()` and shows
   the game/ply/player/Elo/date/result metadata.
6. **No examples endpoint:** setup is random loading, drag-and-drop, or manual
   FEN; defaults to the standard start position on load.

## 3. Implementation map

```text
src/app/embedding_arithmetic/arithmetic.py
  combine_latents(a, b, "add" | "subtract")  # raw float32 arithmetic

src/app/embedding_arithmetic/app.py
  create_app(backend, store=None, games_store=None, ...)
    FastAPI: /, /api/info, /api/random, /api/arithmetic

src/app/embedding_arithmetic/static/index.html
  two drag-and-drop board editors + palettes + trash + turn/castling controls
  Random A/B with metadata, operation select (A+B / A−B), decoded result,
  nearest non-identical database neighbour

src/run/serve_embedding_arithmetic.py
  parse_args(argv) / build_app(args) / main(argv)
```

Run:

```bash
uv run python -m src.run.serve_embedding_arithmetic \
  --db-root ../chessdata/position-db-2025-100k --port 10102
```

## 4. API contract

`POST /api/arithmetic`

```json
{
  "fen_a": "<FEN A>",
  "fen_b": "<FEN B>",
  "operation": "add"
}
```

Response:

```text
{
  "nn_enabled": true,
  "elapsed_ms": 420.0,
  "operation": "add",
  "expression": "A + B",
  "positions": {
    "a": {"fen": "...", "svg": "...", "latent_norm": 8.7},
    "b": {"fen": "...", "svg": "...", "latent_norm": 8.7}
  },
  "result": {
    "latent_norm": 14.2,
    "cosine_to_a": 0.81,
    "cosine_to_b": 0.81,
    "decoded": {"fen": "...", "svg": "...", "valid": false},
    "neighbor": { "...position payload..." } | null,
    "skipped_identical": 0
  }
}
```

Errors: invalid FEN → 400; missing/bad operation → 422; absent/empty database
for `/api/random` → 501/404.

## 5. Test plan (BDD)

`test/unit/test_embedding_arithmetic.py`:

1. **Raw arithmetic** — `add` and `subtract` return raw element-wise sums and
   differences in float32.
2. **Validation** — mismatched latent widths and unknown operations raise
   readable `ValueError`s.
3. **Decode from raw result** — API returns expression, norm, decoded
   FEN/SVG/validity for both operations; the decoder receives raw sums and
   differences.
4. **Normalized search** — the store receives unit-norm vectors for the result
   while the decoder receives unnormalized vectors.
5. **Neighbor skipping** — identical result/A/B boards are skipped and the next
   database hit is returned.
6. **Arbitrary drag-drop boards** — incomplete/non-legal FENs are accepted by
   the encoder without a legality gate.
7. **Input validation** — invalid FEN, missing operation and unknown operation
   are rejected with 400/422.
8. **Random metadata** — `/api/random` returns FEN plus database/game metadata.
9. **Random errors** — missing and empty databases return 501/404.
10. **Drag-drop UI** — index contains both board editors, palettes, random
    buttons/meta, operation control and dragstart/dragover/drop handlers.
11. **CLI defaults** — resolves `../chessdata/position-db-2025-100k/db` and
    `models/best_step16000.pt`.

## 6. Initial experiment (2026-12-18)

Ran through the real checkpoint and database via the new app on 4 position pairs
× 2 operations (`nprobes=20`, `candidate_limit=500`).

| pair | op | result pieces (A/B) | valid | norm | cos A/B | piece-match A/B | neighbor score |
|---|---|---:|---|---:|---|---|---:|
| Adjacent Chigorin plies 24/26 | A + B | 28 (31/30) | **yes** | 16.80 | 0.958 / 0.958 | 0.84 / 0.87 | **0.936** |
| Adjacent Chigorin plies 24/26 | A − B | 29 (31/30) | **yes** | 5.02 | 0.286 / −0.287 | 0.37 / 0.32 | 0.498 |
| Ruy Lopez vs Najdorf | A + B | 24 (30/30) | no | 14.27 | 0.813 / 0.814 | 0.47 / 0.51 | 0.833 |
| Ruy Lopez vs Najdorf | A − B | 21 (30/30) | **yes** | 10.21 | 0.581 / −0.582 | 0.56 / 0.15 | 0.599 |
| King's Indian vs Queen's Gambit | A + B | 22 (32/26) | no | 12.83 | 0.733 / 0.738 | 0.51 / 0.36 | 0.771 |
| King's Indian vs Queen's Gambit | A − B | 32 (32/26) | no | 11.81 | 0.674 / −0.680 | 0.62 / 0.15 | 0.685 |
| Opera Game vs Lucena | A + B | **1** (25/5) | no | 13.48 | 0.783 / 0.783 | 0.04 / 0.00 | 0.808 |
| Opera Game vs Lucena | A − B | 31 (25/5) | **yes** | 10.70 | 0.622 / −0.621 | 0.42 / 0.00 | 0.528 |

Decoded results:

- Adjacent `A + B`: `r1b2rk1/2q1bppp/p1np1n2/1p2p3/4P3/2P2N1P/PP3PP1/R1BQR1K1`
  — a coherent middle-position board (28 pieces, valid), neighbour score 0.936.
- Adjacent `A − B`: `rnbqk1nr/1pBppppp/8/2p5/3p4/2P2N2/PP1NPPPP/R2QK2R`
  — a valid but strange reconstruction (29 pieces), weak neighbour 0.498.
- Opera + Lucena collapsed to a single pawn:
  `8/8/8/8/8/8/P7/8 w - - 0 1` (wrong/invalid).
- Opera − Lucena inflated to 31 pieces (from 25 + 5 input pieces):
  `rn1qkbnr/pppppppp/8/8/4P3/5N2/PPPNBPPP/R1BQKB1R` (valid, low neighbour
  0.528).

Summary:

- **Valid decoded results: 4 / 8** overall — `A + B` **1/4** valid,
  `A − B` **3/4** valid.
- **Neighbour score:** addition mean **0.837**, subtraction mean **0.578**.
- **Addition works as a local blend.** For the temporally adjacent pair
  (cos 0.836) the sum decodes to a valid board very close to both inputs
  (piece-match 0.84/0.87, neighbour 0.936).
- **Addition of distant boards collapses material or loses a king.** Ruy +
  Najdorf and King's Indian + Queen's Gambit lose pieces and are invalid;
  middlegame + endgame collapses to a lone pawn.
- **Subtraction leaves the data manifold.** `A − B` has positive cosine to A
  and roughly equal negative cosine to B (≈ ±0.58–0.68), recombines features
  toward A (when subtracting B), but produces inflated/odd material (e.g. 31
  pieces) and low neighbour scores 0.50–0.69.
- **Answer:** adding/subtracting boards works mechanically (the decoder always
  produces a board), and addition is meaningful locally for similar positions;
  it is **not** a general compositional board operator. Subtraction should be
  treated as an embedding residual, not a chess-board difference.

## 7. Minimal-edit probe: add or remove 1–2 pieces (2026-12-18)

### Setup

Sampled 10 random database positions (mean 18.7 pieces; range 6–28) and
created four nearby variants per base by editing **only 1 or 2 pieces**:

- `remove1`, `remove2`: remove 1 or 2 random non-king pieces
- `add1`, `add2`: add 1 or 2 random non-king pieces on random empty squares

That gives 40 pairs × 2 operations = **80 arithmetic operations** through the
same real checkpoint/database app. Direct encoder→decoder round-trips of the
unmodified/perturbed boards were also measured as a baseline.

### Results

| operation | valid results | mean neighbour score | mean result pieces (inputs ≈ 18.4) | piece-match to A / B | cos to A / B | mean raw norm |
|---|---:|---:|---:|---:|---:|---:|
| `A + B` | **3 / 40 (7.5 %)** | **0.956** | **11.4** | 0.506 / 0.506 | 0.984 / 0.984 | 17.08 |
| `A − B` | **15 / 40 (37.5 %)** | **0.514** | **28.4** | 0.175 / 0.161 | 0.170 / −0.170 | 2.96 |

Per edit size:

| kind | op | valid | NN mean | mean pieces |
|---|---|---:|---:|---:|
| add 1 piece | A + B | 1/10 | 0.962 | 11.7 |
| add 2 pieces | A + B | 1/10 | 0.954 | 11.8 |
| remove 1 piece | A + B | 1/10 | 0.959 | 11.5 |
| remove 2 pieces | A + B | 0/10 | 0.950 | 10.7 |
| add 1 piece | A − B | 4/10 | 0.563 | 27.6 |
| add 2 pieces | A − B | 3/10 | 0.538 | 27.6 |
| remove 1 piece | A − B | 4/10 | 0.491 | 28.7 |
| remove 2 pieces | A − B | 4/10 | 0.464 | 29.7 |

Direct baseline: decoding an encoded board without arithmetic gives mean
piece-match **0.767** to A and **0.721** to B, and perturbed B decodes valid
82.5 % of the time with 16.6 pieces (vs 17.7 input). So the encoder/decoder
already loses some 1–2-piece edits, but arithmetic makes it much worse.

### Findings

1. **Near-identical addition doubles the latent norm and collapses material.**
   The endpoints have norm ≈ 8.7; `A + B` has norm ≈ 17.1, directions almost
   identical to both endpoints (cos 0.984), but the decoder emits boards with
   only ≈ 11.4 pieces and validity **7.5 %**. The normalized direction still
   retrieves a very close database neighbour (NN **0.956**), which is why the
   search looks good even though the decoded board is wrong — and 39 identical
   hits had to be skipped.
2. **Near-identical subtraction gives a tiny residual latent.** `A − B` has
   mean norm ≈ 3.0 (~0.35× endpoint), near-zero cosine to the endpoints
   (±0.17), decodes to a material-rich board with ≈ 28.4 pieces (valid 37.5 %),
   and has weak neighbour similarity (NN **0.514**). It behaves like a
   low-magnitude out-of-distribution offset, not a “piece removal” vector.
3. **1 vs 2 piece edits do not matter much.** All four edit sizes show the same
   pattern; validity stays 0–10 % for addition and 30–40 % for subtraction.
   The dominant issue is the latent **scale and off-manifold arithmetic**, not
   how many pieces were changed.
4. **Conclusion:** taking a random position and adding/removing 1–2 pieces does
   not make raw embedding addition/subtraction a piece-edit operator. Addition
   moves off-manifold by doubling the norm, subtraction produces a small
   near-zero residual; both decode poorly. If latent arithmetic is to become a
   board-editing tool, it needs magnitude normalization/rescaling or a
   learned/iterative edit procedure rather than raw `z_A ± z_B`.
