# Position Search API service: documentation and implementation plan

- **Status:** proposed architecture and implementation plan for a separate repository
- **Date:** 2026-12-19
- **Source repository:** `chesspos` (`src/search/`, `src/app/position_search/`, `src/dataset/`)
- **Target repository:** new, standalone `chesspos-position-api` repository
- **Confirmed decisions:**
  1. Python 3.11+ / FastAPI / Pydantic v2, async-first
  2. Read-only serving over immutable, prebuilt LanceDB snapshots in v1
  3. Object storage (S3/GCS-compatible) + stateless API replicas + local disk cache
  4. Bearer API keys, single tenant, rate limits and quotas in v1
  5. Position embeddings and motif features come from a separate async inference service
  6. Query input is FEN or start FEN + UCI moves; JSON responses with FEN + metadata, no SVG rendering
  7. Extended game filters: player names, game id, Elo, year/date, result, ECO, split, event, site, round, ply/move range, source and time control

## 1. Executive summary

The new service exposes the functionality already proven in the local
`position_search` demo and CLI:

1. **Approximate nearest-neighbour position search** on the 64-d frozen
   position embedding, with exact reranking of ANN candidates and optional
   exact-search fallback.
2. **Hybrid search** that reranks ANN candidates with the reference motif
   feature extractor (426 channels) and weighted piece/square matching using
   the existing score formula:

   ```text
   final_score = semantic_score * (1 + motif_strength * motif_score + piece_strength * piece_score)
   ```

3. **Steering search** that applies one or more stored steering vectors to the
   query embedding before ANN:

   ```text
   q' = normalize(q + sum_i lambda_i * v_i)
   ```

   Positive weights boost a concept; negative weights perform concept erasure.
   Multiple vectors compose in one request.
4. **Metadata APIs** for positions, games and the steering-vector catalogue,
   including game search/filter by player names, game id, Elo, dates, result,
   ECO, split, event/site/round, length and source.

The service is intentionally **read-only**: data preparation, index building,
motif/steering fitting and snapshot publication stay in offline pipelines. A
serving replica holds no mutable state, reads one versioned LanceDB snapshot
from shared object storage, and can be added/removed freely behind a load
balancer. A separate inference service owns the embedding model and motif
feature extractor so GPU/CPU model scaling is independent from HTTP/query
scaling.

## 2. Goals, non-goals and design principles

### Goals

- Preserve current demo/CLI search semantics and scores without reimplementing
  chess logic differently.
- Version and pin every dependency of a search result: dataset snapshot,
  schema version, checkpoint/model version and feature extractor version.
- Provide stable, typed, documented HTTP endpoints with predictable errors,
  pagination, auth, rate limits and observability.
- Keep all request-handling paths async and non-blocking; isolate blocking
  library calls behind a narrow adapter where necessary.
- Scale read traffic horizontally: stateless API pods, shared immutable data,
  local cache warm-up, bounded candidate pools and configurable fan-out.
- Make expensive operations bounded and explicit: max `candidate_limit`,
  inference batch size, filter expansion size, concurrency limits and timeouts.
- Make metadata filtering efficient by keeping hot filter columns local to the
  positions table and resolving selective game filters through the games table.

### Non-goals for v1

- Game/position ingestion or index rebuild endpoints.
- Training/refitting embedding models or steering vectors.
- Multi-tenant dataset routing, OAuth/OIDC or user accounts.
- SVG rendering, UI hosting, or full PGN export (clients render/format).
- Exact 1B-scale capacity commitments before the Phase 0 benchmark spike.

### Design principles

- **API layer is thin:** validation, orchestration, response shaping and
  observability; domain logic lives in pure modules.
- **Domain logic is shared by construction:** copy/adapt the proven code from
  `chesspos` rather than rewriting formulas and schemas from memory.
- **Immutable snapshots:** every deployment points at an immutable snapshot
  version; updates are atomic pointer/manifest changes.
- **Fail fast, degradable gracefully:** if an optional enrichment (hybrid
  motifs) fails, return a clear 502/503 or fall back only when explicitly
  configured; never silently change score semantics.
- **Everything observable:** request id, stage timings, candidate counts,
  ANN probes, inference latency, cache hits and error classes are measured.

## 3. Reference functionality in the current repository

The separate repository should vendor/adapt these modules (or extract a small
shared Python package if both repositories stay in one organization):

| Current file | Responsibility to reuse |
|---|---|
| `src/search/schema.py` | Arrow schemas for `positions`, `games`, `openings`; compact result/split codecs; `GameRow`/`PositionRow` definitions |
| `src/search/codec.py` | 34-byte lossless packed position codec and FEN/board conversion |
| `src/search/lancedb_store.py` | LanceDB vector search, exact rerank, scalar indexes, nprobes/refine parameters |
| `src/search/partitioned_store.py` | Optional fan-out across yearly/source partitions |
| `src/search/index_config.py` | IVF_PQ / IVF_HNSW_SQ / IVF_FLAT index configuration |
| `src/search/rerank.py` | Kind-aware motif similarity, piece/square weighted scoring, candidate batching/cache |
| `src/search/query.py` | Grouping position hits by game, game replay/metadata assembly |
| `src/search/games_store.py` | Batched game lookups and metadata fields |
| `src/search/steering.py`, `src/search/steering_vectors.py` | Steering catalogue parsing/resolution/composition and vector schema |
| `src/dataset/motifs.py`, `src/dataset/token_stream.py` | Reference motif schema/extraction and token encoding (inference service) |
| `src/search/embedder.py` | Frozen checkpoint embedding (inference service) |
| `src/app/position_search/app.py` | Existing endpoint behavior as a compatibility reference only; do not serve HTML/static UI from the new API repo |
| `docs/position_vector_index.md` | Data caveats (token vocab, dates/splits, opening cut, index layout) |
| `docs/plan_steering_vectors.md`, `docs/experiments/steering_vectors_2026-12-19.md` | Steering-vector definitions, storage schema, evaluation evidence |

Important semantic details to preserve:

- `positions.vector` is L2-normalized `float16[64]` in the current production
  database; the API must take vector dimension, dtype and metric from the
  dataset manifest, not hardcode 64.
- Position rows carry `packed_position` (34 bytes), `position_hash`,
  `game_id`, `ply`, Elo/date/year/result/split and `n_pieces`.
- Motif matching is kind-aware:
  - binary: co-occurrence (`both >= 0.5`);
  - count: `min(q, c) / max(q, c)`;
  - numeric: relative closeness `max(0, 1 - |q-c| / max(|q|,|c|))`;
  - categorical/ordinal: rounded equality.
- Piece matching is exact `(colour, piece type, square)` identity weighted by
  `square_weight * piece_type_weight`, normalized by total query weight.
- Steering is resolved from stored `steering_vectors` rows by exact
  `vector_id` or canonical `code`; bare theme codes default to
  `single_position`. Unknown keys, non-finite/out-of-range strengths and
  query cancellation return 4xx errors.
- Hybrid scoring uses the **original query board** for motif/piece features;
  steering changes the embedding used for ANN candidate retrieval, not the
  motif/piece query definition. Document this explicitly in the OpenAPI
  description and response metadata.

## 4. Architecture

```text
                    ┌──────────────────────────────┐
  clients ────────► │  API gateway / load balancer  │
  (Bearer API key)  │  TLS, rate limits, request id │
                    └──────────────┬───────────────┘
                                   │ HTTP/JSON
                 ┌─────────────────▼──────────────────┐
                 │  chesspos-position-api replicas     │
                 │  FastAPI + Pydantic v2, async        │
                 │  - validation/auth/error handling    │
                 │  - search orchestration              │
                 │  - filter planner                    │
                 │  - steering composition              │
                 │  - metadata batch fetch              │
                 └───────┬───────────────────┬──────────┘
                         │ async HTTP        │ async LanceDB
                         ▼                   ▼
          ┌───────────────────────┐   ┌──────────────────────────────┐
          │ inference service     │   │ immutable LanceDB snapshots   │
          │ (stateless replicas)  │   │ s3://bucket/chesspos/...      │
          │ - checkpoint embed    │   │  positions.lance/             │
          │ - motif features      │   │  games.lance/                 │
          │ - token/FEN utilities │   │  steering_vectors.lance/      │
          │ - model version pin   │   │  openings.lance/ (optional)   │
          └───────────────────────┘   └──────────────────────────────┘
                         │                   │ local NVMe/disk cache
                         ▼                   ▼
          optional shared Redis/LRU caches (embedding + feature results,
          game metadata, steering catalogue; never required for correctness)
```

### 4.1 Request flow: hybrid + steering search

1. Validate request, parse query position (FEN or `start_fen` + UCI moves,
   optionally PGN later), validate weights/limits/filter schema.
2. Normalize query input and compute a stable position hash/canonical FEN.
3. Call inference service in parallel for:
   - embedding vector of the query position;
   - motif feature vector + active motif summary;
   - optional piece/square display payload if requested.
4. Apply steering catalogue selection (**cached in API pod**, pinned to the
   active dataset snapshot): `q' = normalize(q + Σ λᵢvᵢ)`. Reject unknown
   keys/cancellation with `422`/`400`.
5. Compile filters into a LanceDB predicate:
   - local position filters (Elo/year/date/result/split/packed metadata) push
     down into the vector query;
   - selective game filters (player names, event/site, ECO/round, source/time
     control, game_id) resolve candidate `game_id`s via the games table and
     translate to a bounded `game_id IN (...)` prefilter or a documented
     fallback.
6. Run async ANN query with `nprobes`, `refine_factor`, `candidate_limit`, and
   exact vector rerank in the store adapter. Optionally fan out across
   partitions and merge top candidates.
7. For hybrid requests, call the inference feature service in one batch for
   candidate positions (cache by `packed_position` hash), compute motif and
   piece scores in pure domain code, and sort by exact formula.
8. Group by game if requested (best position per game, `match_count`,
   best ply/fen) and batch-fetch game metadata in one query.
9. Return a typed response containing query fingerprint, applied steering,
   dataset/model versions, result scores/explanations, pagination cursor and
   stage timings.

## 5. Data contracts and LanceDB snapshot design

### 5.1 Snapshot layout

Use immutable, versioned prefixes, for example:

```text
s3://<bucket>/chesspos/position-api/
  datasets/<dataset_name>/<snapshot_version>/
    positions.lance/
    games.lance/
    steering_vectors.lance/
    openings.lance/
    position_manifest.json
  active.json                  # small pointer updated atomically or via CDN/config
```

`position_manifest.json` should contain at least:

```json
{
  "schema_version": 1,
  "snapshot_version": "2026-12-19T15-00-00Z",
  "created_at": "2026-12-19T15:00:00Z",
  "tables": {
    "positions": {"rows": 6928972, "path": "positions.lance", "vector_dim": 64, "vector_dtype": "float16", "metric": "cosine"},
    "games": {"rows": 100574, "path": "games.lance"},
    "steering_vectors": {"rows": 315, "path": "steering_vectors.lance", "dim": 64},
    "openings": {"rows": 0, "path": "openings.lance"}
  },
  "checkpoint": {"path": "foundation_64d_allmotifs/best_step16000.pt", "sha256": "..."},
  "feature_schema": {"name": "MotifSchema.default()", "channels": 426, "version": "..."},
  "indexes": {
    "positions.vector": {"type": "IVF_PQ", "metric": "cosine", "num_partitions": 0, "num_sub_vectors": 0},
    "positions.game_id": "BTree",
    "positions.position_hash": "BTree"
  },
  "source_data": {"puzzle_corpus": "...", "database": "...", "steering_manifest": "..."}
}
```

The API reads the manifest at startup and exposes it through `/v1/info`. A
deployment pins a snapshot version; rollout creates new replicas on the new
version before draining old replicas. No request may mix tables from two
snapshots.

### 5.2 Current tables and required serving extensions

The existing production tables in `chesspos` are the starting point:

- **`positions`** (`src/search/schema.py`):
  `vector`, `packed_position`, `position_hash`, `game_id`, `ply`,
  `white_elo`, `black_elo`, `utc_date`, `year`, `result`, `split`, `n_pieces`.
- **`games`**:
  `game_id`, `header_id`, `content_hash`, `n_plies`, `dedup_group_size`,
  `white`, `black`, `white_elo`, `black_elo`, `result`, `utc_date`, `year`,
  `event`, `site`, `round`, `eco`, `eco_id`, `eco_source`, `book_end_ply`,
  `start_fen`, `moves`, `split`, `source_id`.
- **`steering_vectors`** (`src/search/steering_vectors.py`): vector direction,
  fp32 copy, intercept, code/kind/family/representation/description/metrics,
  provenance, checkpoint, schema version.
- **`openings`** (`src/search/schema.py`): ECO/name/family dimension.

Serving optimizations to add in the offline snapshot build (not request-time):

1. **Denormalize hot filters into `positions`** so ANN prefiltering can use
   local scalar indexes without cross-table joins:
   - keep existing Elo/date/year/result/split/n_pieces;
   - add compact `eco_id`/`source_id`/`event_id`/`site_id`/`time_control_code`
     (or null/0 sentinels), `n_plies`, and optionally `min_elo`/`max_elo` or
     query `white_elo`/`black_elo` directly;
   - do **not** duplicate long player/event strings into every position row
     unless benchmark data proves it necessary.
2. **Add scalar indexes** on positions filter columns used in SQL `where`
   predicates: `game_id`, `position_hash`, `white_elo`, `black_elo`,
   `year`, `utc_date`, `result`, `split`, `n_pieces`, `ply`, plus any new
   denormalized codes. Verify LanceDB prefilter behavior and index hit rates.
3. **Game metadata indexes**:
   - BTree/Bitmap indexes on `game_id`, `year`, `utc_date`, `result`, `split`,
     `white_elo`, `black_elo`, `eco`, `eco_id`, `source_id`, `n_plies`;
   - normalized lowercase search columns `white_norm`, `black_norm`,
     `event_norm`, `site_norm` for case-insensitive matching;
   - exact/prefix name lookups can use scalar BTree indexes. If infix/contains
     matching is required at scale, add a LanceDB FTS/ngram index after a
     Phase 0 spike; otherwise keep `contains` bounded and document it as a
     slower fallback.
4. **Extended fields not present today:** the current `GameRow` has no
   `time_control` or source name string. Add them in the offline exporter
   (nullable columns with compact codes/strings) and columns for move/ply
   filters (`n_plies` already exists; `min/max_moves` are derived client-side
   filters on `n_plies`). `source_id` should resolve through a small
   `sources` dimension table or be denormalized as `source_name`.
5. **Snapshot validation job:** row counts, schema equality, vector norm
   sample checks, null/0 sentinel counts, index existence, manifest hashes.
   The API refuses readiness if the active snapshot fails validation.

### 5.3 Filter resolution strategy

LanceDB vector queries support scalar `where` prefilters, but cross-table
joins are not part of the vector query pipeline. Use a deterministic query
planner:

- **Tier A — position-local filters:** `min_elo/max_elo`, `min_year/max_year`,
  `min_date/max_date`, `result`, `split`, `min_pieces/max_pieces`,
  `min_ply/max_ply`, and denormalized ECO/source/time-control codes compile
  directly into SQL `where` clauses and hit positions scalar indexes.
- **Tier B — selective game filters:** player/name, game_id, event, site,
  round and other game-only filters query `games` first (indexed metadata
  lookup), producing candidate `game_id`s. Translate to a bounded
  `game_id IN (...)` prefilter on positions. Cap the expansion (for example
  10,000 ids per request, configurable) and return a clear 422/400 with
  guidance when a filter is too broad. For broader name/metadata filters,
  evaluate in Phase 0 whether denormalizing the relevant compact IDs or
  partitioning by year/source is cheaper than scanning.
- **Tier C — game listing endpoints:** `GET /v1/games` queries `games`
  directly and does not involve positions or ANN. Use keyset cursor
  pagination with stable sort whitelisted fields (`game_id`, `year`,
  `utc_date`, `white_elo`, `black_elo`, `n_plies`).
- **Filter semantics documented in OpenAPI:** Elo ranges apply to both
  players' Elo in the position filters (matching current `PositionFilter`
  semantics); where separate `min_white_elo`/`min_black_elo` are needed add
  explicit fields in a later version rather than overloading. `0` Elo means
  missing per current schema; expose `elo_missing` behavior explicitly.
  Player names are case-insensitive exact/prefix by default; `contains` is
  explicit opt-in and benchmarked.

### 5.4 Partitioning and large datasets

- Start with one `positions` table per snapshot if it meets latency targets.
- The store adapter supports the existing `partitioned_store` layout (e.g.
  one table per year/source). For a partitioned snapshot, fan out queries
  with `asyncio.TaskGroup`/bounded concurrency, apply the same filters per
  partition, merge and rerank the union of top candidates; return which
  snapshot/partitions were queried in `/v1/info` and timing metadata.
- Partitioning is a data-build decision: it enables pruning and independent
  backfills but adds fan-out overhead; measure before enabling by default.

## 6. Inference service contract

The API must not import Torch or load model checkpoints in its request
processes. The separate inference service owns:

- position tokenization/encoding (`TokenStreamEncoder`), embedding model
  (`CheckpointEmbedder` equivalent), and motif feature extraction
  (`MotifSchema.default()` / `extract_features`), plus any piece/square
  analysis helpers;
- model/feature versions and warm-up/readiness.

Minimum internal endpoints (JSON or compact Arrow/msgpack; internal auth/mTLS
in production):

```text
POST /internal/v1/analyze
{
  "positions": [
    {"fen": "..."},
    {"start_fen": "...", "moves": ["e2e4", "e7e5"]},
    {"packed_position_b64": "..."}
  ]
}
->
{
  "model": {"checkpoint": "...", "sha256": "...", "dim": 64},
  "feature_schema": {"name": "MotifSchema.default()", "channels": 426, "version": "..."},
  "results": [
    {
      "fen": "...",
      "packed_position_b64": "...",
      "position_hash": "0123456789abcdef",
      "embedding": [0.123, ...],
      "motif_features": [0.0, 1.0, ...],
      "active_motifs": [{"id": "TAC-14", "name": "forks", "kind": "count", ...}],
      "pieces": [{"square": 0, "piece": "R", "piece_key": "white_rook", "piece_id": 4}, ...]
    }
  ],
  "timing_ms": 12.3
}
```

Production requirements:

- Async request handler with bounded batch size (e.g. 512 boards) and request
  timeout; per-candidate batches for hybrid reranking use the existing
  motif-feature cache keyed by packed position hash/model version.
- Always L2-normalize embeddings before returning; API still asserts shapes and
  normalizes defensively.
- Version pinning: API sends expected `model_version`/feature schema; mismatch
  returns 503/409 and never silently mixes vectors from different checkpoints.
- Connection pooling, retries only for idempotent analyze calls with jitter,
  circuit breaker and concurrency semaphore in API client.
- Health/readiness distinguish model loaded vs warming; expose metrics.

## 7. API design

### 7.1 General conventions

- Base path: `/v1`; JSON UTF-8; OpenAPI 3.1 generated from FastAPI/Pydantic.
- Authentication: `Authorization: Bearer <api-key>` on all `/v1` routes except
  `/health/*` (and optionally `/v1/info` if configured public). API keys are
  hashed at rest, scoped `read`/`search`, rate limited per key; never log keys.
- Request correlation: accept/propagate `X-Request-ID`; generate if absent;
  return it in response headers and error bodies.
- Error format: RFC 9457 `application/problem+json`:

  ```json
  {
    "type": "https://api.example/errors/invalid-position",
    "title": "Invalid position",
    "status": 422,
    "detail": "FEN is not a reachable chess position: ...",
    "instance": "/v1/positions/search",
    "request_id": "req_...",
    "errors": [{"field": "query.fen", "code": "invalid_fen", "message": "..."}]
  }
  ```

- Status codes: `200` success, `201` not used in read-only v1, `400` malformed
  JSON/query, `401/403` auth, `404` unknown game/id/code, `409` dataset/version
  mismatch where applicable, `422` semantic validation (invalid FEN, weights,
  steering cancellation), `429` rate limit with `Retry-After`, `500` internal,
  `502/503/504` upstream inference/storage failures/timeouts.
- Limits are explicit and configurable: max request body, max batch positions,
  max `limit`, max `candidate_limit`, max steering terms, max weight values,
  max filter expansion. Exceeded limits return 422 with field error.
- Datasets pinning: every response includes `dataset` metadata
  (`snapshot_version`, `checkpoint_sha256`, `schema_version`); optional request
  `dataset_version` required/matched when serving multiple snapshots.
- Pagination: list endpoints use opaque base64url cursor encoding sort keys
  and dataset version; search endpoints use bounded top-k pagination with
  cursor tied to request fingerprint + dataset version (document that cursor
  cannot cross a dataset reload). Never expose unbounded offsets.
- Caching: GET metadata/catalogue endpoints send `ETag` and
  `Cache-Control` (auth-aware; no public cache by default). Search POSTs are
  not cached at HTTP layer, but internal caches may cache embeddings and
  candidate motif features keyed by version.
- OpenAPI examples, descriptions and SDK generation are first-class.

### 7.2 Endpoint summary

| Method | Path | Purpose |
|---|---|---|
| `GET` | `/health/live` | Process liveness |
| `GET` | `/health/ready` | Snapshot/index/model/cache readiness |
| `GET` | `/v1/info` | Dataset, snapshot, schema, checkpoint, index and limits |
| `POST` | `/v1/positions/analyze` | Parse position, return canonical FEN/hash, motifs, pieces, controls (optional; useful for search clients/UI) |
| `POST` | `/v1/positions/search` | ANN + optional hybrid rerank + steering; returns positions or grouped games |
| `GET` | `/v1/games` | Filter/search game metadata (names, id, Elo, dates, result, ECO, event, etc.) with pagination |
| `GET` | `/v1/games/{game_id}` | Game metadata; optional replay moves with `include=moves` |
| `GET` | `/v1/steering-vectors` | List/filter steering catalogue (`kind`, `code`, `representation`, `family`) |
| `GET` | `/v1/steering-vectors/{vector_id}` | Steering vector metadata/description (not raw vector by default) |
| `GET` | `/v1/motifs` | Reference motif schema/catalogue metadata for clients |
| `GET` | `/v1/openings/{eco}` | Optional ECO/opening lookup backed by openings table |

### 7.3 `POST /v1/positions/search`

Request schema (conceptual; implement as strict Pydantic models with
`extra="forbid"`):

```json
{
  "query": {
    "fen": "r1bqkbnr/pppp1ppp/2n5/4p3/4P3/5N2/PPPP1PPP/RNBQKB1R w KQkq - 2 3"
  },
  "limit": 20,
  "candidate_limit": 500,
  "group_by": "position",
  "hybrid": {
    "motif_strength": 0.0,
    "motif_weights": {"TAC-14": 1.0},
    "piece_strength": 0.0,
    "square_weights": [],
    "piece_type_weights": {}
  },
  "steering": [
    {"key": "board:TAC-14", "strength": 1.0},
    {"key": "theme:fork", "strength": -0.5}
  ],
  "ann": {"nprobes": 20, "refine_factor": null, "exact": false},
  "filters": {
    "position": {"min_pieces": 8, "max_pieces": 32, "min_ply": 1, "max_ply": 200},
    "game": {
      "game_ids": ["0123456789abcdef"],
      "player": "Carlsen",
      "name_match": "prefix",
      "min_elo": 2400,
      "max_elo": 3000,
      "min_year": 2015,
      "max_year": 2026,
      "min_date": "2020-01-01",
      "max_date": "2026-12-31",
      "result": "1-0",
      "split": "test",
      "eco": "C65",
      "event": "Wijk aan Zee",
      "site": "Wijk aan Zee NED",
      "round": "1",
      "min_plies": 20,
      "max_plies": 200,
      "min_moves": 10,
      "max_moves": 100,
      "source": "lichess_elite",
      "time_control": "classical"
    }
  }
}
```

Query input union: exactly one of `fen` or `moves` (with optional
`start_fen`, defaulting to the standard starting position; accept UCI moves;
reject illegal moves with 422). `group_by` is `position` (default)
or `game`; for `game`, return best position per game plus `match_count`.
`limit` maximum e.g. 100 positions / 100 games; `candidate_limit` maximum e.g.
5000; hybrid reranking always operates over the fetched candidate pool (not
the full table) and response includes `candidate_count` and `reranked`.

Response shape:

```json
{
  "dataset": {
    "snapshot_version": "2026-12-19T15-00-00Z",
    "schema_version": 1,
    "checkpoint_sha256": "...",
    "model_version": "...",
    "feature_schema_version": "..."
  },
  "query": {
    "fen": "...",
    "position_hash": "0123456789abcdef",
    "packed_position": "base64...",
    "steering": [
      {
        "key": "board:TAC-14",
        "vector_id": "board:TAC-14",
        "code": "board:TAC-14",
        "name": "forks",
        "representation": "position",
        "strength": 1.0
      }
    ]
  },
  "group_by": "position",
  "count": 20,
  "candidate_count": 500,
  "reranked": true,
  "results": [
    {
      "rank": 1,
      "position": {
        "game_id": "0123456789abcdef",
        "ply": 42,
        "fen": "...",
        "position_hash": "fedcba9876543210",
        "n_pieces": 24,
        "white_elo": 2700,
        "black_elo": 2650,
        "year": 2024,
        "utc_date": "2024-05-06",
        "result": "1-0",
        "split": "test"
      },
      "game": {
        "game_id": "0123456789abcdef",
        "white": "Carlsen, Magnus",
        "black": "Nepomniachtchi, Ian",
        "white_elo": 2700,
        "black_elo": 2650,
        "result": "1-0",
        "utc_date": "2024-05-06",
        "event": "...",
        "site": "...",
        "round": "...",
        "eco": "...",
        "eco_id": 123,
        "n_plies": 120,
        "split": "test",
        "source": "...",
        "time_control": "..."
      },
      "scores": {
        "semantic": 0.9123,
        "motif": 0.6421,
        "piece": 0.0,
        "final": 0.9123
      },
      "explanations": {
        "matched_motifs": ["TAC-14"],
        "motif_scores": {"TAC-14": 0.6421}
      }
    }
  ],
  "next_cursor": null,
  "timing_ms": {
    "parse": 0.4,
    "inference": 8.1,
    "ann": 12.3,
    "metadata": 1.2,
    "rerank": 15.4,
    "total": 37.4
  }
}
```

Notes:
- For `group_by=game`, results contain `game`, `best_position`, `match_count`,
  `scores` and `explanations` as in the existing `group_ranked_hits`.
- `packed_position` optional (base64/hex) if clients need canonical re-encode;
  FEN is mandatory. No SVG.
- If `steering` is empty, omit or return empty list; if a bare theme code is
  used, response `vector_id` shows the resolved representation
  (`single_position` default).
- `ann.exact=true` maps to LanceDB bypass-vector-index path and should be
  guarded by a higher rate-limit cost/max limit because it can scan the table.

### 7.4 `POST /v1/positions/analyze`

Input same query union (`fen` or `start_fen`+`moves`). Response returns:

```json
{
  "fen": "...",
  "position_hash": "0123456789abcdef",
  "motifs": [{"id": "TAC-14", "name": "forks", "kind": "count", "family": "TAC", "channels": 2}],
  "squares": [{"square": 0, "piece": "R", "weight": 1.0}],
  "piece_types": [{"key": "white_rook", "label": "White rook", "weight": 1.0}]
}
```

This endpoint lets clients build hybrid controls without duplicating motif
feature extraction. It does not require a position DB and can serve as a
health check for the inference model.

### 7.5 Game metadata endpoints

`GET /v1/games` query params:

- identity: `game_id` (exact; repeatable or comma list), `header_id`;
- players: `white`, `black`, `player` (matches either side),
  `name_match=exact|prefix|contains` (default `prefix`);
- rating: `min_elo`, `max_elo` (both players semantics), optionally
  `min_white_elo`, `min_black_elo`, `max_white_elo`, `max_black_elo`;
- dates: `min_year`, `max_year`, `min_date`, `max_date`;
- game fields: `result`, `split`, `eco`, `event`, `site`, `round`, `source`,
  `time_control`;
- length: `min_plies`, `max_plies`, `min_moves`, `max_moves`;
- pagination/sort: `limit` (max 200), `cursor`, `sort` whitelist
  (`game_id`, `year`, `utc_date`, `white_elo`, `black_elo`, `n_plies`,
  default `year:desc,game_id:asc`).

Response: `items` with game summary metadata + `next_cursor` + `count`/limit.
`GET /v1/games/{game_id}` returns full metadata; with `include=moves` returns
decoded UCI/SAN move replay (document payload size; optional `max_plies` or
pagination for long games). Exact position lookup `GET /v1/positions/hash/{hash}`
can be added in Phase 4 if needed.

### 7.6 Steering and motif catalogue endpoints

- `GET /v1/steering-vectors?kind=board_motif|lichess_theme&code=...&representation=...&family=...&cursor=...&limit=...`
  returns metadata/description/metrics, not raw vectors by default. A separate
  raw-vector export should be internal/admin-only.
- `GET /v1/steering-vectors/{vector_id}` returns one row; unknown -> 404.
- The steering catalogue is loaded and indexed in memory at startup from the
  snapshot's `steering_vectors.lance` (315 rows today), pinned to snapshot
  version, and refreshed only on rolling deployment; no Lance query per
  search.
- `GET /v1/motifs` returns schema/channel/family metadata (not per-board
  features) so clients can select `motif_weights`.

## 8. Async implementation design

### 8.1 FastAPI/service structure

```text
src/chesspos_api/
  main.py                 # app factory, lifespan, middleware, error handlers
  config.py               # pydantic-settings, env only; no secrets in code/logs
  api/
    deps.py               # auth, request id, settings, service dependencies
    errors.py             # RFC 9457 handlers
    schemas/
      common.py           # dataset/version, pagination, problem, limits
      search.py           # query union, hybrid, steering, filters, results
      games.py
      catalog.py
  domain/
    chess.py              # FEN/moves parsing, packed position, hashing
    scoring.py            # motif/piece score formulas (port rerank.py pure parts)
    steering.py           # catalogue, resolution, composition (port steering.py)
    filters.py            # filter model -> position predicate + game resolver
    grouping.py           # group hits by game, score explanations
  services/
    search_service.py     # orchestration (inference -> steering -> store -> hybrid -> metadata)
    games_service.py
    catalog_service.py
    inference_client.py   # httpx AsyncClient, retries/timeouts/circuit breaker/version check
  stores/
    base.py               # PositionStore/GamesStore/SteeringStore protocols (async)
    lancedb.py            # AsyncConnection/AsyncTable adapter + row decoding
    cache.py              # in-process LRU / optional Redis interface
    manifests.py          # snapshot active pointer, manifest validation
  observability/
    logging.py            # JSON logs, request id, no secrets
    metrics.py            # Prometheus/OpenTelemetry
  validation/
    snapshot_checks.py
```

### 8.2 LanceDB async and blocking boundaries

LanceDB's Python client provides `connect_async`/`AsyncConnection` and async
table query/vector-search APIs (see references). Use those first in the store
adapter. Where a specific operation (e.g. a sync Arrow conversion or utility)
has no async form, wrap it in a bounded `anyio.to_thread.run_sync` worker
rather than calling it directly in an async endpoint. Keep one connection per
worker/process/event loop lifecycle; do not share synchronous handles across
threads or event loops. Verify the exact installed LanceDB version in Phase 0
and pin it in `uv.lock`.

Store adapter responsibilities:

- open snapshot tables at lifespan startup (and validate schema/manifest);
- build SQL `where` clauses with safe literal escaping and only whitelisted
  columns;
- run vector query with `nprobes`, `limit=candidate_limit`, prefilter, optional
  `refine_factor`, exact bypass;
- return decoded domain hits (no Lance rows leaking into API layer);
- provide async metadata lookups and batched game fetches;
- fan-out across partitioned tables with bounded concurrency and deterministic
  merge.

### 8.3 Inference client and caching

- `httpx.AsyncClient` with pool limits (e.g. max connections per pod
  configured from settings), connect/read timeouts, retry budget for transient
  5xx/timeouts, circuit breaker, and per-request concurrency semaphore.
- Cache embedding/feature analyses in-process LRU keyed by
  `(snapshot/model_version, packed_position_hash)` and optionally shared
  Redis; cache candidate motif features by `(feature_schema_version,
  packed_position_bytes)`. The existing `_MotifCache` in `rerank.py` is the
  reference behavior.
- Never cache across model/schema versions. Keep cache entries bounded and
  report hit/miss metrics.

### 8.4 Cancellation, timeouts and backpressure

- Propagate client disconnect cancellation to HTTP calls and store queries.
- End-to-end deadline budget per endpoint; fail with 504/503 before holding
  workers unboundedly.
- Bound hybrid rerank concurrency and batch size; process candidate score
  computation in chunks with NumPy vectorization where possible.
- Rate limit by API key at gateway and app; separate heavy-cost weight for
  `exact=true` and very large `candidate_limit`.

## 9. Horizontal scalability and performance plan

1. **Stateless API pods:** no local writes, no sticky sessions; API keys/rate
   limit counters can be at gateway or Redis; local disk is only a disposable
   cache.
2. **Snapshot serving on object storage:** LanceDB supports S3/GCS/Azure
   URIs and storage options; configure credentials via workload identity/env
   or secret manager, never source files. Warm hot index/data files into
   local NVMe/disk cache; monitor object-store request latency and cache hit
   ratios. Keep snapshots immutable so all replicas serve consistent data.
3. **Index choice:** start from the existing offline `IVF_PQ` configuration;
   benchmark recall/latency for `IVF_PQ`, `IVF_HNSW_SQ` and `IVF_FLAT` on the
   target data size before fixing defaults. Tune `nprobes`/`refine_factor`
   and verify scalar prefilter interaction; use `exact=true` only as a
   guarded fallback/benchmark. Store the chosen index config in the manifest.
4. **Query cost guards:** maximum `candidate_limit`, maximum hybrid
   candidate count, inference batch size, timeouts and concurrency limits.
   Reject or downgrade unbounded queries with clear errors.
5. **Caching layers:** (a) per-pod LRU for embedding/features/steering/motif
   schema; (b) optional shared Redis for inference and metadata hot entries;
   (c) CDN/HTTP caching only for public immutable metadata where safe.
6. **Autoscaling:** scale API replicas on CPU + request rate + p95 latency;
   scale inference replicas on queue/latency/GPU utilization independently.
   Readiness must be false until snapshot manifest and indexes load.
7. **Capacity/snapshot rollout:** deploy new snapshot as new prefix and roll
   replicas; keep `/v1/info` version visible for debugging. No in-place table
   mutation during serving.
8. **Initial SLO targets to validate in Phase 0:** API overhead excluding
   inference p95 < 100 ms for ANN search; total search p95 measured against
   inference; recall@20 vs exact ≥ agreed threshold (e.g. 0.95); zero 5xx
   during rolling snapshot switch; metadata list p95 < 50 ms for indexed
   filters. Treat these as benchmark targets, not commitments until measured.

## 10. Security, limits and abuse resistance

- Bearer API keys hashed at rest; rotation/revocation; scopes `read` and
  `search`; key id in audit logs but never key material.
- Rate limits and quotas per key/IP; return `429` + `Retry-After`; cost-based
  limits for `exact`, large candidate limits and hybrid reranks.
- Strict input validation: FEN length/validity, move list limits, weight array
  length 64, non-negative finite weights, steering count/strength bounds,
  filter value enums/ranges, pagination cursor integrity (signed/opaque).
- Safe SQL predicate construction: never interpolate raw strings; validate
  enum/filter names and escape literals for Lance `where`.
- CORS restricted; no HTML/SVG rendering in API; response size limits.
- Secrets from environment/secret manager at runtime only; never log auth
  headers, storage credentials or full model internals.
- Dependency pinning (`uv.lock`), vulnerability scanning, non-root containers,
  read-only filesystem except cache volume.

## 11. Observability and operations

- Structured JSON logs with request id, route, status, latency, dataset
  version, key id hash (not key), candidate counts, error class.
- Prometheus/OpenTelemetry metrics and traces:
  - request rate/errors/latency per endpoint and stage (parse, inference,
    steering, ANN, filter resolution, metadata batch, rerank);
  - ANN `nprobes`, candidate count, exact flags, recall benchmark jobs;
  - inference request latency/error/retry/circuit state, batch size;
  - cache hit/miss, object-store latency, metadata query latency;
  - active snapshot version, loaded row count, readiness state.
- Health endpoints and graceful shutdown: drain in-flight requests; close
  AsyncClient/connections on lifespan exit.
- Runbooks for: inference outage, snapshot validation failure, object-store
  latency, rate-limit incidents, slow metadata filters, hot escalation.

## 12. Testing and validation plan

Follow the existing repository BDD style (Given/When/Then in plain pytest) for
new domain behavior.

1. **Unit/BDD tests:**
   - FEN / `start_fen` + moves parsing, illegal moves, canonical hash/packed
     roundtrip;
   - motif similarity per kind and weighted aggregate (golden vectors from
     `src/search/rerank.py`);
   - piece/square weighted scoring (including zero weights, missing pieces);
   - hybrid score formula and explanation fields;
   - steering spec parsing/resolution, bare theme default, multi-vector
     composition, negative erasure, cancellation/unknown key errors;
   - filter predicate compiler (A/B tiers, escaping, limits);
   - pagination cursor encoding/validation and stable sort;
   - response projections and error RFC 9457 formatting.
2. **Store adapter contract tests:** in-memory fake + small local Lance fixture;
   test async behavior, schema validation, vector dimension mismatch, scalar
   prefilter, exact vs ANN flag, partitioned fan-out merge, metadata batch
   fetch, snapshot version pinning.
3. **Inference client contract tests:** fake async HTTP server; timeouts,
   retries, circuit breaker, version mismatch, batch size limit, cancellation.
4. **API route tests:** FastAPI `TestClient`/ASGI transport with dependency
   overrides; auth 401/403, rate limits, validation 422, upstream errors
   502/503/504, OpenAPI schema snapshot, search examples from demo scenarios
   (ANN, hybrid, steering, grouped games, game filters).
5. **Golden acceptance tests against current `chesspos` fixtures:** compare
   scores/results for fixed FEN/search/filters against a small reference
   LanceDB snapshot produced from the same data; keep numerical tolerance
   explicit (float16 vs float32).
6. **Performance/recall/load tests:** benchmark ANN recall vs exact, candidate
   rerank default 500/5000, inference batching, metadata indexes; load tests
   for throughput/concurrency; verify p95/error SLOs.
7. **CI:** ruff, ty/pyright, unit tests, integration fixture tests, OpenAPI
   diff check, container build, dependency audit.

## 13. Implementation phases and deliverables

### Phase 0 — bootstrap and de-risking spike

- Create `chesspos-position-api` repository with `uv`/`pyproject`, FastAPI
  skeleton, config, structured logging, health endpoints, OpenAPI baseline.
- Pin Python/LanceDB/FastAPI/Pydantic versions; run a spike on object storage
  (S3-compatible) with `connect_async`, snapshot read, scalar prefilter,
  vector index query, metadata filter lookup and latency measurement.
- Finalize snapshot manifest/versioning schema and offline exporter contract
  (including new game columns: normalized names, time control/source, compact
  filter fields).
- Deliverable: benchmark note with verified LanceDB API calls, index choice,
  filter strategy limits and initial SLO numbers.

### Phase 1 — read-only catalogue + metadata API

- Implement async LanceDB store adapter, manifest loader/validation, auth
  dependency, RFC 9457 errors, request id, pagination/error schemas.
- Implement `/health/*`, `/v1/info`, `/v1/games`, `/v1/games/{game_id}` (metadata,
  `include=moves`), `/v1/steering-vectors`, `/v1/steering-vectors/{id}`,
  `/v1/motifs`, optional `/v1/openings/{eco}`.
- Implement metadata filter compiler and indexes validation; unit/route tests.
- Deliverable: game/catalogue endpoints usable without inference service.

### Phase 2 — inference service contract and analyze endpoint

- Implement separate inference service (or initial adapter calling a model
  service process) with `/internal/v1/analyze`, batching, cache, version
  handshake, health/metrics.
- Implement async inference client with timeout/retry/circuit breaker.
- Implement `POST /v1/positions/analyze` and query-position parser.
- Deliverable: FEN/moves -> canonical position + active motifs/pieces/embedding
  end-to-end.

### Phase 3 — search: ANN, hybrid, steering, grouping

- Port steering catalogue/composition from `src/search/steering.py`; load from
  snapshot `steering_vectors.lance` at startup.
- Implement `POST /v1/positions/search`:
  - query embedding + steering -> async ANN with filters;
  - hybrid motif/piece rerank over candidates via batched inference features;
  - group-by-game options, metadata batch fetch, score explanations;
  - cursor pagination and all limits.
- Add contract/golden tests vs current demo/CLI; test hybrid weights and
  steering erasure/composition.
- Deliverable: full search parity endpoint with OpenAPI docs/examples.

### Phase 4 — hardening, scale and rollout

- Object-storage production config + local cache warm-up; partition fan-out
  benchmark; tune ANN/index parameters; implement shared cache interface if
  benchmarks justify Redis.
- Implement API-key rate limits/quotas, cost limits for exact/hybrid, CORS,
  audit logging; load-test at target concurrency and record SLOs.
- Implement snapshot rollout runbook, readiness validation, graceful shutdown,
  dashboards/alerts and runbooks.
- Add optional exact position lookup, batch search endpoint (if use cases
  require), and client SDK/OpenAPI generation.
- Deliverable: production deployment manifests (container + K8s/ECS example),
  load/benchmark report and v1.0 release checklist.

## 14. Open questions to resolve during Phase 0 (not blockers)

- Which object store/identity mechanism is the deployment target (AWS S3 + IAM
  role vs GCS/Azure/MinIO)? Keep storage adapter configurable; no credentials in
  repository.
- Is infix player/event name matching required at scale, or is case-insensitive
  exact/prefix plus bounded `contains` adequate for v1? Measure against LanceDB
  scalar/FTS indexes.
- What are the expected QPS, p95 latency, dataset size (current 6.93M positions
  vs future 100M+) and maximum candidate limits? Use these to choose partition
  strategy and index parameters.
- Will clients need batch search or only single-position search in v1?
- Is `POST /v1/positions/search` alone sufficient, or should there also be a
  separate `POST /v1/games/search` alias for clients that only request grouped
  game hits? Keep one search engine implementation behind both routes if needed.

## 15. References

- Current index/schema notes: `docs/position_vector_index.md`
- Current search store and reranking implementation:
  `src/search/lancedb_store.py`, `src/search/partitioned_store.py`,
  `src/search/index_config.py`, `src/search/rerank.py`, `src/search/query.py`
- Current demo API behavior: `src/app/position_search/app.py`,
  `src/app/position_search/static/index.html`
- Steering library/evaluations: `src/search/steering.py`,
  `src/search/steering_vectors.py`, `docs/plan_steering_vectors.md`,
  `docs/experiments/steering_vectors_2026-12-19.md`
- LanceDB documentation (Context7-verified snippets; verify against pinned
  installed version in Phase 0):
  - Async connection/query APIs:
    `https://github.com/lancedb/lancedb/blob/main/docs/web/management/database.mdx`,
    `https://github.com/lancedb/lancedb/blob/main/docs/src/python/python.md`
  - Object storage connection and scalar-index prefilter:
    `https://github.com/lancedb/lancedb/blob/main/docs/web/snippets/connection.mdx`,
    `https://github.com/lancedb/lancedb/blob/main/docs/web/snippets/indexing.mdx`
  - IVF_PQ index configuration:
    `https://github.com/lancedb/lancedb/blob/main/docs/web/snippets/ivf_pq.mdx`
