# Plan: optimized token + motif-feature dataset ETL

- **Status:** Draft for handoff — decisions recorded; pilot is the first
  implementation step
- **Date:** 2026-12-05
- **Branch:** `feature/motif-supervised-bottleneck`
- **Scope:** build a Ray-orchestrated ETL that reads
  `patrickfrank1/chess-positions/{train,test}` and writes a **new repository**
  containing both (a) an optimized token/metadata representation and (b) the
  426-channel motif vector for every position, one merged Parquet per input
  batch in each tree. The original token dataset remains the source of truth;
  the new repo is derived.
- **Out of scope:** changing the P1 readout/loss heads, the vector store, any
  training run, and implementation itself (handed to another agent).
- **Related:** `docs/plan_motif_supervised_bottleneck.md`,
  `src/dataset/motifs.py`, `src/training/window_dataset.py`,
  `src/training/hf_data.py`.

## Decisions taken

| # | Decision |
|---|---|
| D1 | Create a **new repository**, `patrickfrank1/chess-positions-optimized` (proposed name), separate from the token dataset. |
| D2 | **Optimize the packed token array and the metadata columns** in the new repo. Target layout is a `uint8` content-only binary token blob plus compact metadata dtypes; the pilot may fall back to the original `packed` layout only if the optimization shows no material size/read gain. |
| D3 | Store numeric motif channels as **float32** — exact labels are preferred over the ~10 GB float16 saving. |
| D4 | Write **one merged Parquet per input batch per tree** (tokens and features); parts are internal resume artifacts only. |
| D5 | **Do the pilot first.** The full test/train runs are deferred until the pilot gate passes. |
| D6 | The bounded train subset (Tier 2) is **decided later**, after the pilot. |
| D7 | The original token repository remains the source of truth; the optimized repo is fully derived and regenerable. |
| D8 | Keep **two trees in one repo**: `tokens/` (schema-independent) and `features/` (schema-versioned). A motif-schema change rewrites only `features/`; the optimized tokens are reused. |

---

## 0. Executive summary

**Feasible, but it is a large one-time job.** The source dataset is
**48.49M games / ~3.76B positions** in 723 Parquet shards (60.8 GB). The
current segment extractor runs at **3.52 ms/position**, so the full feature
tree is roughly **3,650 CPU-hours**: ~9.5–12 days on the local 16-core cluster
(at 80–100% utilisation), ~2.4 days on 64 cores, or ~1.2 days on 128 cores.

The new repo has two derived trees:

1. **`tokens/`** — optimized tokens + metadata. The token vocabulary is 52, so
   `uint8` is sufficient; store the 67 content tokens per position as a fixed
   `binary` blob without the repeated `CLS`/`SEP` framing. Optimized metadata
   dtypes (`uint16` positions, `int16` Elo, `uint8` result, `uint64` game id).
   Expected size **~30–45 GB** (pilot measures), down from the original
   60.8 GB.
2. **`features/`** — motif features. Record is **387 bytes/position** with
   float32 numeric channels; raw output is **~1.45 TB**, which must never be
   materialised. Streaming + zstd-compressed Parquet gives **~256 GB**
   (measured 68.1 compressed bytes/position).

The new repo is therefore **~286–301 GB**, replaces the original 60.8 GB token
dataset as the training dependency, and is versioned by source revision and
motif-schema hash.

**Recommendation:** implement the pilot first, then stage:

1. **Pilot** one shard: measure optimized-token size/read time, feature
   throughput/size/compression, and read latency. Gate on parity.
2. **Test split** after the pilot (~173M positions, ~10.5–13 h on 16 cores).
3. **Bounded train subset** — scope decided after the pilot.
4. **Full train split** — deferred; likely a high-core box or ~2 weeks locally.

Do **not** use on-the-fly extraction: the measured segment path is ~22× over
the 15% per-step budget (see §2.1).

---

## 1. Dataset analysis (measured 2026-12-05)

### 1.1 Repository and splits

The repo is public at revision
`d6e84d428b85aa4fdb0d7febb8d006aeb5993cc6`:

| Split | Parquet shards | Size | Games | Est. positions |
|---|---:|---:|---:|---:|
| `train` | 579 | 58.00 GB | 46,253,489 | ~3.58 B |
| `test` | 144 | 2.81 GB | 2,239,970 | ~0.17 B |
| **Total** | **723** | **60.81 GB** | **48,493,459** | **~3.76 B** |

- Sizes and game counts come from the dataset-server `size`/`info` endpoints;
  the Hub tree currently lists 727 `.parquet` entries while the dataset-server
  indexes 723, so the driver must re-list and reconcile at run time (ignore
  any pending/partial entries).
- Position counts are estimated from the local snapshot at **77.3
  positions/game** (test: 1,977,664 games → 152,898,800 positions). Train is
  expected to be similar (77–80); the exact sum requires a pass over the
  `n_positions` column.
- The dataset viewer calls the config `default` with splits `train`/`test`;
  on disk the layout is `{split}/{source}/batch_NNNN.parquet`, where `source`
  is a Lichess DB month or an elite year-month.

### 1.2 Schema

All inspected shards share one schema:

| Column | Type | Use |
|---|---|---|
| `packed` | `list<int16>` | `CLS + (67-token segment + SEP) × n_positions` |
| `n_positions` | `int32` | number of positions (plies) in the game |
| `game_id` | `string` | join/validation key |
| `white_elo` | `int32` | metadata target (0 = missing) |
| `black_elo` | `int32` | metadata target (0 = missing) |
| `result` | `string` | metadata target (`1-0`, `0-1`, `1/2-1/2`, `""`) |

The 67-token segment is 64 square slots + turn + castling + en passant;
the vocabulary is 52 tokens (`docs/adr/0001`). Stored data is gold (no
`MASK`/`PAD`); masking happens at collate time.

### 1.3 Sequence statistics

From the local test snapshot (1.98M games / 152.9M positions):

| Metric | Value |
|---|---|
| Positions/game mean | 77.3 |
| Median | 72 |
| p95 | 141 |
| Max | 601 |
| Games with 1 position | present (filtered games) |

Each shard inspected has **one Parquet row group**. A test shard can be
121 MB uncompressed / 33k games; train shards are larger (~100 MB compressed),
so shard-level tasks must **stream games in batches**, not load a whole shard
into Python objects.

### 1.4 Current feature schema

`MotifSchema.default()` (hash
`ff4f1e76ad6e2864290814b5c0be733c6f80c4eef5e5fa0ba7d02eefd0d12d29`)
expands to **426 channels**:

| Kind | Channels | Encoding |
|---|---:|---|
| binary | 120 | 1 bit each |
| count | 273 | `uint8` |
| numeric | 22 | `float32` (decided: exact) |
| categorical | 9 | `uint8` class id |
| ordinal | 2 | `uint8` rank id |

Ten motifs are held out from supervision but are still computed and stored;
the training head masks their channel indices.

### 1.5 Token and metadata column optimization

The current token dataset stores `packed` as `list<int16>` with
`CLS + (67-token segment + SEP) × n_positions`. This is correct but not
compact: every row carries Arrow list offsets and 2 bytes per token, while the
vocabulary is only 52 values. The new repo should store an optimized
representation. Proposed v1 layout (to be validated in the pilot):

| Field | Current | Proposed | Rationale |
|---|---|---|---|
| token stream | `list<int16>`, `CLS + 68×n` tokens | `binary`, `n_positions × 67` `uint8` content tokens | vocab 52 fits `uint8`; fixed width; no list offsets; drop repeated `CLS`/`SEP` (reconstruct at load) |
| `n_positions` | `int32` | `uint16` | max observed 601 |
| `white_elo` / `black_elo` | `int32` | `int16` | Elo 0–3000, 0 = missing |
| `result` | `string` | `uint8` enum (0=1-0, 1=0-1, 2=1/2, 3=missing) | three values, no string overhead |
| `game_id` | 16-char hex string | `uint64` (fallback `binary(16)` if any id is not 16-hex) | 8 bytes, direct join key |
| `row_index` | absent | `uint32` | input-row alignment/validation |

Raw token bytes drop from ~2 bytes/token to 1 byte/token and the framing
tokens disappear. The expected token tree is **~30–45 GB** compressed versus
60.8 GB for the original dataset; the pilot measures the actual Parquet size
and read speed. A later optional step is 6-bit token packing (~50 bytes/position
raw), but it complicates random access and is not v1.

The optimized token tree is **schema-independent**; only the feature tree is
versioned by the motif schema hash. This means a schema change rewrites the
feature tree without duplicating the tokens.

---

## 2. Feasibility

### 2.1 Why a precomputed optimized dataset (on-the-fly is not viable)

Gate G0 from the motif plan measured 10k positions from a real test shard:

| Path | Mean | Median | p95 | 8-worker step | vs 0.158 ms target |
|---|---:|---:|---:|---:|---:|
| Reference (optimised) | 4.61 ms | 4.19 ms | 9.37 ms | 2.63 s | ~29× |
| Segment extractor | **3.52 ms** | 3.71 ms | 4.91 ms | **2.01 s** | **~22×** |
| Decode only | 0.034 ms | — | — | — | — |

The on-the-fly budget is 15% of a 0.6 s step = 0.09 s/step ≈ **0.158 ms
position** at 8 workers. The segment path is ~22× over; decode is negligible,
so the cost is in feature computation. A full bitboard rewrite would need a
~22× improvement and the profile is spread across many families. A
precomputed optimized dataset is the only realistic path.

### 2.2 Compute estimate

Measured extract+pack throughput: **3.22 ms/position** on 12k positions.
Use **3.5 ms/position** for planning (Ray overhead, I/O, upload).

| Split | Positions | CPU-hours @3.5 ms | 16 cores (100%) | 16 cores (80%) | 64 cores | 128 cores |
|---|---:|---:|---:|---:|---:|---:|
| test | ~173 M | ~168 | ~10.5 h | ~13.2 h | ~2.6 h | ~1.3 h |
| train | ~3.58 B | ~3,485 | ~9.1 d | ~11.3 d | ~2.3 d | ~1.1 d |
| **total** | **~3.76 B** | **~3,653** | **~9.5 d** | **~11.9 d** | **~2.4 d** | **~1.2 d** |

These assume one core per shard and no upload stall. The local cluster has
**16 CPUs / 30 GB RAM**; a 64–128-core CPU box makes the full run practical.

### 2.3 Storage estimate

Feature record (see §4): 15 B bit-packed binaries + 273 B counts + 88 B
float32 numerics + 11 B class ids = **387 B/position**. Float32 is the
decided layout (exact labels).

Measured zstd compression on 4k real positions (buffer level, not Parquet):

| Component | Raw | zstd-3 | zstd-9 |
|---|---:|---:|---:|
| features (float32) | 387 B/pos / 1.45 TB | 78.0 B/pos / 293 GB | **68.1 B/pos / 256 GB** |

Optimized tokens are a separate tree. The original token dataset is 60.8 GB
compressed with `list<int16>`; the proposed `uint8` content-only binary blob is
expected to land at **~30–45 GB** (pilot measures the exact number). The new
repo total is therefore **~286–301 GB** (tokens + features), replacing the
original 60.8 GB token repo as the training dependency. If the pilot keeps the
original `packed` layout as a fallback, add ~60.8 GB instead of ~30–45 GB
(total ~317 GB).

Actual Parquet + zstd sizes will be measured in the pilot; treat **~256 GB**
for features and **~30–45 GB** for tokens as planning numbers.

### 2.4 Disk, memory, network

Current machine (from the Ray skill and live checks):

- **Disk:** 392 GB total, **387 GB free** on `/` (shared with `/tmp`).
- **RAM:** 30 GB total (10 GB free during analysis).
- **CPU:** 16.
- **Ray cluster:** currently **down**; start it per §6 before running.

The full raw feature output (1.45 TB) does **not** fit. The compressed new repo
(~286–301 GB) could fit, but only if the input cache and temporary files are
managed; it is still tight. The safe pattern is:

- stream one shard at a time, write compressed token and feature shards
  locally,
- upload both, then delete the local token/feature shards and input shard,
- keep only a bounded in-flight window (e.g., 2–4 shards).

Upload is a real cost: ~286–301 GB is ~38–40 min at 1 Gbps theoretical,
~6.4–6.7 h at 100 Mbps, plus Hub overhead. Upload per shard and resume on
failure.

### 2.5 Verdict

**Go, with staging.** The pipeline is straightforward Ray ETL; the risk is
compute time and storage/upload volume, not correctness. The optimized repo is
deterministic, schema-hash-versioned, and can be generated incrementally while
training starts on completed shards.

### 2.6 Scope tiers

| Tier | Data | Positions | Time | Purpose |
|---|---|---:|---:|---|
| 0 | pilot: 1 shard subset | 100k–2.5M | 0.1–2.4 h (single core) | validate/cost |
| 1 | full `test` | ~173 M | ~13 h (16c, 80%) | evaluation, probes |
| 2 | bounded `train` subset | TBD | TBD | screening; scope after pilot |
| 3 | full `train` | ~3.58 B | ~11 d (16c, 80%) | 20M main run |

Tier 1 is the first production target after the pilot. Tier 2's subset is
deliberately deferred (D6); it will be chosen once the pilot tells us the
storage/time budget. Tier 3 is not started until the pilot gate passes.

---

## 3. Architecture

```
HF token repo (pinned revision, source of truth)
        │  list shards / sizes
        ▼
Ray driver ── plan ──> work queue: one task per input shard
        │                         │
        │                 ┌───────┴─────────────────────────────┐
        │                 │ Ray worker (num_cpus=1)             │
        │                 │ 1. hf_hub_download(token shard)     │
        │                 │ 2. iter_batches(games, 2k)          │
        │                 │ 3. write optimized tokens+metadata  │
        │                 │ 4. extract_features_from_segment    │
        │                 │ 5. pack 387-byte records per game   │
        │                 │ 6. merge parts -> one file per tree │
        │                 │ 7. upload both + markers            │
        │                 └───────┬─────────────────────────────┘
        │                         ▼
        │              HF optimized repo
        │              tokens/<rev>/{train,test}/<source>/batch_NNNN.parquet
        │              features/<schema>/<rev>/{train,test}/<source>/batch_NNNN.parquet
        │                         │
        ▼                         ▼
training/eval  ── StreamingWindowDataset ── fetch optimized token + feature shards
                   reconstruct CLS/SEP, slice features[start:start+n_segments]
```

Components:

1. **Token optimizer**: converts `packed: list<int16>` into the fixed
   `uint8` content-token blob and optimized metadata columns (§4.1).
2. **Motif codec** (`src/dataset/motif_features.py`): schema-derived feature
   record layout, `encode`, `decode_range`, bit/byte offsets, held-out mask.
3. **ETL task** (`src/run/build_optimized_dataset.py`): shard processor that
   writes both trees in one pass, plus Parquet writers, uploader, marker.
4. **Driver**: lists shards, skips completed ones, submits tasks, bounds
   concurrency, retries, writes a manifest.
5. **Optimized repo**: new HF dataset repo, durable and versioned, with
   separate `tokens/` and `features/` trees.
6. **Reader**: `StreamingWindowDataset` + codec; no original token repo at
   training time. Eager `WindowDataset` gets the same optional path.

---

## 4. Optimized dataset layout

The new repository has two trees. Both use **one merged Parquet per input
batch**, one row per game, with rows in input order.

### 4.1 Token tree (schema-independent)

Row per game:

| Column | Type | Notes |
|---|---|---|
| `game_id` | `uint64` (fallback `binary(16)`) | 16-hex input ids; validate before choosing |
| `n_positions` | `uint16` | max observed 601 |
| `tokens` | `binary` | `n_positions * 67` `uint8` content tokens, no `CLS`/`SEP` |
| `white_elo` | `int16` | 0 = missing |
| `black_elo` | `int16` | 0 = missing |
| `result` | `uint8` | 0=1-0, 1=0-1, 2=1/2-1/2, 3=missing |
| `row_index` | `uint32` | row index in the input shard |

- Token values are 0–51 (`EMPTY`/piece/turn/castle/ep), so `uint8` is exact.
- `CLS` and `SEP` are reconstructed by the reader; they are not stored.
- The file is decoded as `np.frombuffer(tokens, dtype=np.uint8).reshape(
  n_positions, 67)`; no Arrow list offsets.
- File metadata: `source_revision`, `token_layout="uint8_segments_v1"`,
  `segment_tokens=67`, `vocab=52`, `created_at`.
- Estimated size: **~30–45 GB** compressed (pilot measures).

### 4.2 Feature record layout

One fixed-size record per position. The record order is **not** the schema
channel order; the codec derives index lists from `MotifSchema.channels`:

| Section | Channels | Encoding | Bytes |
|---|---:|---|---:|
| Binary | 120 | `np.packbits` little-endian, MSB-first per byte | 15 |
| Count | 273 | `uint8` | 273 |
| Numeric | 22 | `float32` little-endian | 88 |
| Categorical + ordinal | 11 | `uint8` | 11 |
| **Total** | **426** | | **387** |

- Binary bits are packed in schema-channel order; unused trailing bits are
  zero.
- Counts observed up to 67 in the sampled corpus, safely below `uint8`.
- Numeric values fit `float32` exactly for these motifs (material 0–39,
  distances 0–7, ratios 0–1, signed balances ±64). **float32 is the decision**
  (D3); float16 is not used.
- Categorical/ordinal class ids are < 256.
- `n_positions` records are concatenated per game in position order.

### 4.3 Feature Parquet schema (one row per game)

| Column | Type | Notes |
|---|---|---|
| `game_id` | `uint64` (fallback `binary(16)`) | join key, same as token tree |
| `n_positions` | `uint16` | must equal input and segment count |
| `features` | `binary` | `n_positions * 387` bytes |
| `row_index` | `uint32` | row index in the input shard |
| `white_elo` | `int16` | duplicated for self-contained probes |
| `black_elo` | `int16` | duplicated |
| `result` | `uint8` | duplicated enum |

File-level key/value metadata:

```
schema_hash      ff4f1e76...
schema_version   1
source_repo      patrickfrank1/chess-positions
source_revision  d6e84d42...
record_bytes     387
numeric_dtype    float32
count_dtype      uint8
extractor        motifs.extract_features_from_segment
created_at       ISO-8601
```

The row order **must match** the input shard and the token tree so the reader
can align by `row_index`. `game_id`/`n_positions` are validated against the
input.

### 4.4 Path and versioning

The new repository is `patrickfrank1/chess-positions-optimized` (proposed
name, D1):

```
tokens/<source_revision>/{train,test}/<source>/batch_NNNN.parquet
tokens/<source_revision>/{train,test}/<source>/batch_NNNN.complete.json

features/<schema_hash>/<source_revision>/{train,test}/<source>/batch_NNNN.parquet
features/<schema_hash>/<source_revision>/{train,test}/<source>/batch_NNNN.complete.json
```

- **One merged Parquet per input batch per tree** (D4); `_parts/` is only a
  local resume artifact and is not uploaded in the final layout.
- The token tree is schema-independent; a motif-schema change rewrites only
  the feature tree (D8).
- The source revision is in both paths; a token-dataset re-ETL does not
  invalidate the other tree silently.
- The repo mirrors the token repo's `{split}/{source}/batch` layout, so the
  reader derives both new paths from the original relative path.
- `complete.json` records rows, positions, bytes, SHA-256, and timestamps. The
  loader lists only `.parquet` files.
- The original token repo remains the source of truth (D7); the new repo is
  fully derived and can be regenerated.

### 4.5 Why per-game binary blobs

- One row per position would mean ~3.76B rows and destroy sequence locality.
- One giant zstd frame per shard would force the reader to decompress a whole
  shard for one window.
- Per-game rows with Parquet zstd pages give both: compression across
  positions within a game and random access by row/row-group.
- The reader decodes only `[start, start + n_segments)` feature records and the
  matching token rows for a window, not the whole game.
- Both trees are row-aligned, so a single `row_index`/`game_id` joins tokens,
  features, and metadata without a shuffle.

### 4.6 Optional size optimisations (after pilot)

- **6-bit token packing.** The token vocabulary is 52, so 6 bits/token is
  possible (~25% smaller than `uint8`). It complicates random access and the
  reader; evaluate only if the token tree size is a blocker.
- **Per-channel count bit-packing.** Counts dominate features (273 of 387
  bytes). Fixed widths from corpus maxima (e.g., 1–7 bits/channel) could cut
  the raw record by ~100–150 bytes; requires a schema-level `bit_width` table
  and a more complex codec. Defer until the pilot confirms storage is the
  blocker.
- **Delta coding across positions** (consecutive positions are correlated)
  before zstd; complicates random access. Not v1.
- **Drop channels** not needed for a given training run; not v1 (the feature
  tree is the full schema).

---

## 5. ETL pipeline

### 5.1 Work units

- One task per **input Parquet shard**. 723 tasks, far more than 16 cores.
- The task streams the shard with
  `pq.ParquetFile(path).iter_batches(batch_size=GAMES_PER_BATCH)`; do not load
  the whole shard.
- `GAMES_PER_BATCH = 2,000` is a starting point: ~155k positions / ~60 MB raw
  features / ~12 MB compressed per feature part. Tune in the pilot.
- Each batch produces two rows/tables: one optimized-token row per game and
  one feature row per game. Parts are numbered and merged after all parts
  succeed; the final repo has **one merged Parquet per input batch per tree**
  (D4).

### 5.2 Driver

1. Pin `source_revision` (Hub commit SHA); list `{train,test}` shards and
   sizes with `list_split_shards`.
2. Build the expected token and feature paths for each shard.
3. Skip a shard only when **both** `tokens/.../batch_NNNN.complete.json` and
   `features/.../batch_NNNN.complete.json` exist and validate. Optionally
   verify the remote Parquet metadata (`num_rows`) before skipping.
4. Submit tasks with a bounded in-flight window (`max_in_flight = 8–12`);
   use `ray.wait` and retry failed tasks.
5. Maintain a local manifest `data/motif_feature_manifest.json` with
   `{source_revision, schema_hash, shards: [{path, rows, positions,
   token_bytes, feature_bytes, sha256, status}]}`.
6. On completion, print a summary and fail non-zero if any shard failed.

### 5.3 Per-shard task

Pseudo-code (not final implementation):

```python
@ray.remote(num_cpus=1, memory=2_000_000_000, max_retries=2)
def process_shard(source_revision, split, shard_path, schema_hash):
    local = fetch_shard(TOKEN_REPO, shard_path, cache_dir=TOKEN_CACHE,
                        revision=source_revision)
    codec = MotifFeatureCodec(MotifSchema.default())
    token_parts = []
    feature_parts = []
    with pq.ParquetFile(local) as parquet:
        for part_index, batch in enumerate(
            parquet.iter_batches(batch_size=GAMES_PER_BATCH, columns=COLUMNS)
        ):
            token_table, feature_table = build_tables(batch, codec)
            token_parts.append(write_part(token_table, part_index, tree="tokens"))
            feature_parts.append(
                write_part(feature_table, part_index, tree="features")
            )
    token_file = merge_parts(token_parts, token_output_path)
    feature_file = merge_parts(feature_parts, feature_output_path)
    upload_file(OPTIMIZED_REPO, token_file, token_path)
    upload_file(OPTIMIZED_REPO, feature_file, feature_path)
    upload_json(OPTIMIZED_REPO, token_complete_path, {...})
    upload_json(OPTIMIZED_REPO, feature_complete_path, {...})
    delete local input, token parts, feature parts
    return {"shard": shard_path, "rows": ..., "positions": ..., "bytes": ...}
```

Per game:

```python
def encode_game(row, codec, schema):
    segments = split_packed(row["packed"])          # CLS + (67 + SEP)*n
    if len(segments) != row["n_positions"]:
        raise ValueError("n_positions/segment mismatch")
    token_bytes = bytearray()
    feature_bytes = bytearray()
    for segment in segments:
        content = segment[:67]                     # drop framing at rest
        token_bytes += np.asarray(content, dtype=np.uint8).tobytes()
        vector = extract_features_from_segment(segment, schema)
        feature_bytes += codec.encode(vector)      # 387 bytes
    return bytes(token_bytes), bytes(feature_bytes)
```

Validation inside the task:

- `packed[0] == CLS`; every 67th following token is `SEP`; no `PAD`/`MASK`.
- `len(segments) == n_positions`.
- `game_id` non-empty/unique within the shard (log duplicates, fail on
  mismatch).
- token blob length == `n_positions * 67`; feature blob length ==
  `n_positions * 387`.
- Both output row counts equal the input row count.
- Reconstructing `CLS + segment + SEP` from the token blob equals the input
  `packed` for a sampled game (full parity in the pilot).

### 5.4 Parts, merge, and upload

- Write one part per `GAMES_PER_BATCH` to `_parts/tokens/` and
  `_parts/features/` with the respective schemas.
- On retry, skip existing parts that validate (row count + checksum in a small
  `parts.json` per tree).
- Merge parts into the final file with `pyarrow.parquet.ParquetWriter`,
  streaming row groups; preserve row order. Produce **one token file and one
  feature file per input batch** (D4).
- Compute SHA-256 while writing/merging.
- Upload both final files, then their `complete.json` markers. If an upload
  fails, leave the local parts and retry.
- Limit concurrent uploads (2–4) so extraction tasks do not starve on network.

### 5.5 Resume and idempotency

- `tokens/.../batch_NNNN.complete.json` and
  `features/.../batch_NNNN.complete.json` are the commit markers; only trust a
  tree if its marker exists and the remote file size/checksum match.
- A shard is fully done when both trees validate. If only one tree is complete
  (e.g., the feature upload failed), resume that tree; the token tree is
  schema-independent and can be reused.
- Re-running a shard overwrites the final Parquet and marker; at-least-once is
  safe.
- A crashed task leaves `_parts/tokens/` and `_parts/features/`; the driver can
  reuse or delete them.
- Never mark a tree complete before its upload succeeds.

### 5.6 Manifest and progress

- Local JSON manifest plus per-shard markers in the repo.
- Log every N games: shard, rows done, positions/sec, projected ETA, bytes
  written.
- Optional MLflow run or a simple JSONL log; the Ray driver log is the source
  of truth.

---

## 6. Ray orchestration

Current cluster (per the `ray-jobs` skill):

- Head `192.168.1.250`, 16 CPUs, 31 GB RAM, 392 GB disk (387 GB free),
  object store 4 GB.
- The cluster is currently **down**. Start it with:

```bash
RAY_memory_usage_threshold=0.90 \
uv run ray start --head \
    --num-cpus 16 \
    --dashboard-host 0.0.0.0 \
    --object-store-memory 4000000000
```

- Submit as a Ray job (working dir = repo):

```bash
RAY_RUNTIME_ENV_IGNORE_GITIGNORE=1 \
uv run ray job submit \
  --address http://192.168.1.250:8265 \
  --no-wait \
  --runtime-env-json '{"working_dir": ".", "excludes": [".git", "data", ".venv", ".ruff_cache", ".pytest_cache", "mlruns"]}' \
  -- /home/pafrank/coding/chesspos/.venv/bin/python3 \
     -m src.run.build_optimized_dataset \
     --config configs/optimized_dataset.yaml
```

Resource/concurrency guidance:

- `num_cpus=1`, `memory=2 GB` per shard task. One shard's packed batch and
  feature buffers are bounded by `GAMES_PER_BATCH`; 2 GB is generous.
- Start with **8–12 tasks in flight** on the 16-core/30 GB box, leaving room
  for the driver, Ray, and the OS. Increase to 16 only if memory stays below
  ~80%.
- `max_retries=2`; a failed shard is retried. For train shards (~5 h each),
  per-tree parts make retries cheap.
- Upload behaviour is controlled by `upload_mode`:
  - `per_shard` (default): each shard commits its parquet + marker (four
    commits) as it finishes. Durable and resumable, but the Hub caps
    repository commits at **128 per hour**, so a run that completes more than
    ~30 shards per hour must be paced or it will hit HTTP 429.
  - `per_run` (rare, one-off): shard tasks stage their outputs under
    `work_dir` and the driver creates a **single commit** for the whole
    invocation. Use it only when a run is otherwise blocked by the commit
    limit; it keeps no Hub resume markers until the end and stages the whole
    run's output on disk.
- Start the disk watchdog from the Ray skill before a long run:
  `setsid /tmp/opencode/disk_watch.sh >/dev/null 2>&1 < /dev/null &`.
- Monitor with `ray job logs`, `ray status`, and `df -h /`; never restart a
  quiet extraction task (long silent gaps are normal).
- One dataset job at a time; the driver's manifest and per-tree
  `complete.json` markers prevent duplicate work.

After the pilot gate, for the full train split, either:

- run the same driver on a rented 64–128-core CPU box (recommended: ~1–2.5
  days), or
- run the local 16-core job in monthly/source chunks over ~2 weeks with
  resume. Both trees are independent per shard, so chunking is trivial.

---

## 7. Read-side integration

### 7.1 New config fields (`WindowDatasetConfig`)

```python
optimized_repo: str | None = None   # patrickfrank1/chess-positions-optimized
optimized_cache_dir: str = "data/hf-optimized"
source_revision: str | None = None        # token tree path
motif_schema_hash: str | None = None      # feature tree path
optimized_delete: bool = True
```

If `optimized_repo` is `None`, the dataset behaves exactly as today
(`remote_repo`/`data_dir` token path) and no motif targets are emitted.

The reader derives both paths from the optimized repo and the original relative
batch path:

```
tokens/<source_revision>/<split>/<source>/batch_NNNN.parquet
features/<motif_schema_hash>/<source_revision>/<split>/<source>/batch_NNNN.parquet
```

### 7.2 Codec modules

`src/dataset/motif_features.py`:

```python
@dataclass(frozen=True)
class MotifFeatureCodec:
    schema: MotifSchema
    # derived: binary/count/numeric/class index arrays, offsets, record_bytes

    def encode(self, vector: np.ndarray) -> bytes: ...
    def decode(self, blob: bytes, n_positions: int) -> np.ndarray:  # [n, F] float32
        ...
    def decode_range(self, blob: bytes, start: int, count: int) -> np.ndarray:
        ...
    @property
    def held_out_mask(self) -> np.ndarray:  # bool [F]


def decode_tokens(blob: bytes, n_positions: int) -> np.ndarray:
    """Return [n_positions, 67] uint8 content tokens (no CLS/SEP)."""


def reconstruct_packed(tokens: np.ndarray) -> np.ndarray:
    """Return the CLS + (segment + SEP) * n int16 stream the model expects."""
```

- `decode_range` slices the raw feature-record bytes before decoding; it never
  decodes a full game when a window needs 1–19 positions.
- `decode_tokens` reshapes the optimized token blob; `reconstruct_packed`
  rebuilds the framing at the window boundary.
- Unit tests: round-trip exactness, token framing parity, bit order, padding,
  offsets, empty range, held-out mask, and cross-schema rejection.

### 7.3 Streaming dataset changes

- `ShardGames` currently holds `values` + `offsets` from `packed`. Add an
  optimized-data iterator:
  - fetch the token shard with
    `fetch_shard(optimized_repo, token_path, ...)`;
  - fetch the matching feature shard with
    `fetch_shard(optimized_repo, feature_path, ...)`;
  - iterate both with `pq.ParquetFile(...).iter_batches(batch_size=2048,
    columns=["game_id", "n_positions", "tokens" or "features", ...])` in
    parallel; the row order is identical by construction;
  - yield `(segments, feature_blob, metadata)` per game.
- `segments` are built directly from `tokens` (`[n, 67]` uint8); the reader adds
  `CLS`/`SEP` when packing a window. No `_split_segments` scan is needed.
- Memory stays bounded by the batch size, not the whole shard.
- Validate `game_id`, `n_positions`, and row count between the token and
  feature shards (and against the original input in the ETL).
- `_build_window` receives `start` and `len(segments)`; it calls
  `codec.decode_range(feature_blob, start, n)` and adds:
  - `motifs`: `[n, 426]` float32
  - `metadata`: `result`, `white_elo`, `black_elo`, `n_positions`
- `collate_windows` adds:
  - `motif_targets`: `[B, N_max, 426]` float32 (pad zeros)
  - `motif_mask`: `[B, N_max]` bool
  - `metadata_targets`: `[B, ...]`
- The window sampling functions already return contiguous `start` and chosen
  segments, so the slice is exact. If a future sampler mixes non-contiguous
  positions, switch to per-position index gathering.
- The original token repo is **not** read at training time; it is only the ETL
  source.

### 7.4 Training head

The P1 readout produces one vector per segment. The loss gathers
`motif_targets` by segment index (`segment_ids`) and applies the schema-kind
loss:

- binary: masked BCE
- count: masked MSE on `log1p`
- numeric: masked MSE on the schema normaliser
- categorical/ordinal: CE over `cardinality`
- held-out channels: zero weight (`codec.held_out_mask`)

This is a separate implementation phase; this plan only fixes the data
contract.

### 7.5 Evaluation

- Frozen linear probes read the feature tree directly (no re-extraction).
- The held-out generalisation probe reads the stored held-out channels.
- Evaluation can run on the test split as soon as Tier 1 is complete, before
  the full train tree exists.

---

## 8. Validation and parity

### 8.1 Codec tests (write first, per `AGENTS.md`)

- Golden vector round-trip for all kinds.
- `decode_range` at boundaries (0, 1, n-1, n).
- Binary bit order and padding.
- float32 exactness for numeric channels.
- `uint8` bounds for counts/classes.
- Held-out mask matches `schema.held_out_ids`.
- Reject a blob with the wrong `record_bytes`/schema hash.

### 8.2 Shard parity

For a random sample of games per shard:

- decode the feature blob and compare to
  `extract_features_from_segment(segment, schema)` for every position; require
  exact equality (float32 numeric);
- reconstruct `CLS + segment + SEP` from the optimized token blob and compare
  to the input `packed`; require exact equality;
- verify `n_positions`, `game_id`, `row_index`, `result`, Elo in both trees.

### 8.3 Structural checks

- `packed` starts with `CLS`; each segment is 67 tokens followed by `SEP`;
  count == `n_positions`.
- No `PAD`/`MASK` in stored gold tokens.
- Token blob length == `n_positions * 67`; values are 0–51.
- Feature blob length == `n_positions * record_bytes`.
- Row count and game IDs match the input and each other.
- SHA-256 matches each tree's `complete.json`.

### 8.4 Reader smoke test

- Load one optimized token shard + feature shard with
  `StreamingWindowDataset`.
- Build a window and compare the returned tokens/motifs to the reference
  extractor.
- Run one training step with the motif head and a tiny batch on CPU.
- Verify an invalid schema hash/revision fails loudly.

---

## 9. Compute and storage budget

### 9.1 Full run

| Split | Games | Positions | CPU-h | 16c 100% | 16c 80% | 64c | 128c | Features | Tokens | New repo | Raw features |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| test | 2.24 M | 173 M | 168 | 10.5 h | 13.2 h | 2.6 h | 1.3 h | 11.8 GB | ~1.5–2 GB | ~13–14 GB | 67 GB |
| train | 46.25 M | 3.58 B | 3,485 | 9.1 d | 11.3 d | 2.3 d | 1.1 d | 244 GB | ~28–43 GB | ~272–287 GB | 1.39 TB |
| **total** | **48.49 M** | **3.76 B** | **3,653** | **9.5 d** | **11.9 d** | **2.4 d** | **1.2 d** | **~256 GB** | **~30–45 GB** | **~286–301 GB** | **1.45 TB** |

Assumptions: 3.5 ms/position extract+pack; token optimization/writing adds
negligible CPU versus extraction; 100% CPU utilisation; one shard per task; no
upload stall. Actual Parquet/zstd sizes are verified in the pilot.

### 9.2 Staging

| Tier | Scope | Compute | New repo size | Gate |
|---|---|---:|---:|---|
| 0 | pilot: 1 shard subset | 0.1–2.4 h (single core) | ~10–190 MB | token/feature throughput, size, parity |
| 1 | full `test` | ~13 h (16c, 80%) | ~13–14 GB | read-side smoke |
| 2 | bounded `train` subset | TBD | TBD | screening; scope after pilot (D6) |
| 3 | full `train` | ~11 d (16c, 80%) | ~272–287 GB | 20M main run |

Tier 1 is the first production target after the pilot. Tier 2 is deliberately
deferred; its shard subset and size budget are chosen after the pilot. Tier 3
does not start until the pilot gate passes.

### 9.3 Upload

- **~286–301 GB total** (tokens + features). At 1 Gbps: ~38–40 min
  theoretical; at 100 Mbps: ~6.4–6.7 h.
- Upload per shard/tree with 2–4 concurrent uploads; resume on failure.
- Keep the new Hub repo public (source is public Lichess data) unless the
  operator prefers private; confirm quota/visibility before the full run.

---

## 10. Risks and mitigations

| Risk | Mitigation |
|---|---|
| Disk full (raw features 1.45 TB) | Stream per shard, never materialise raw, upload/delete, disk watchdog, preflight `df` |
| Node OOM (30 GB) | `GAMES_PER_BATCH` 2k, 8–12 concurrent tasks, `memory=2 GB` per task, monitor |
| Train shard retry costs ~5 h | Per-batch parts for both trees + `parts.json`, resume at part granularity |
| Upload failure/interrupt | Per-tree `complete.json`, SHA-256, retries, idempotent overwrite |
| Hub rate limits / bandwidth | Bounded download/upload concurrency, exponential backoff, per-shard resume |
| Hub storage/quota (≈286–301 GB) | Confirm repo quota/visibility before the full run; Tier 1 first |
| Schema drift (features) | Schema hash in the feature path/metadata; token tree unaffected |
| Token dataset re-ETL | Source revision in both paths; the new repo is invalidated and re-run |
| Optimized token layout is not smaller/faster | Pilot measures uint8 content-only vs original `packed`; fall back to the original layout |
| `game_id` is not consistently 16-hex | Validate; fall back to `binary(16)` if any id differs |
| Compression worse than pilot | Pilot measures actual Parquet bytes; fall back to count bit-packing |
| Ray cluster down/reboot | Restart per `ray-jobs` skill; markers make resume cheap |
| Duplicate/missing games | Validate row count, `game_id`, `n_positions`, framing in both trees |
| CPU time worse than benchmark | Pilot; stage tiers; rent 64–128-core box for full train |
| Secrets | HF token only via environment; never print/log it |

---

## 11. Phased implementation (tests first)

Per `AGENTS.md`, write failing BDD tests before each implementation step and
get them reviewed. Implementation is handed to another agent; this table is the
handoff contract.

| Phase | Deliverable | Exit criterion |
|---|---|---|
| 0 | This plan; dataset analysis; sign-off | Decisions D1–D8 and pilot scope approved |
| 1 | `motif_features.py` codec + token codec tests | Round-trip, token framing, slicing, schema tests pass |
| 2 | **Pilot**: one shard subset, token variants + features | 100k positions; parity 0; measured token/feature bytes, ms/position, read latency |
| 3 | Ray shard task writes both trees | One full shard; merge/upload dry run; resume after kill |
| 4 | HF upload + per-tree markers + manifest | 10 test shards uploaded; re-run skips them |
| 5 | Full test split | Token/feature row/position counts match; read-side smoke passes |
| 6 | Bounded train subset (scope TBD after pilot) | Screening can load features |
| 7 | Full train split | All shards complete; manifest/SHA verified |
| 8 | Read-side + training head | One real training step with motif targets; probes run |

Phase 8 overlaps the motif training plan; the optimized repo is usable as soon
as the bounded train subset (Phase 6) is complete. **Phase 2 is the immediate
next step; Phases 3–7 are gated on it.**

---

## 12. Open decisions

Resolved (see §0): new repo (D1), token/metadata optimization (D2), float32
(D3), one merged Parquet per input batch per tree (D4), pilot first (D5),
Tier 2 deferred (D6), original token repo as source of truth (D7), separate
`tokens/` and `features/` trees (D8).

Still open:

1. **Repo name:** confirm `patrickfrank1/chess-positions-optimized`.
2. **Token layout:** pilot chooses `uint8` content-only (recommended) vs the
   original `packed` layout as a fallback; 6-bit packing is a later option.
3. **Compression:** Parquet zstd level 9 (recommended) vs level 3; the pilot
   measures time/size.
4. **Count packing:** v1 `uint8` (simple) vs per-channel bit widths (smaller,
   more codec work). Recommend v1; revisit after the pilot.
5. **Concurrency:** 8 vs 12 vs 16 tasks on the 16-core box; the pilot measures
   memory.
6. **Full-train target:** local 16-core over ~2 weeks vs rented 64–128-core box
   over 1–2.5 days. Decide after the pilot.
7. **Tier 2 subset:** deferred (D6); choose the shard list/scope after the
   pilot.
8. **Exact position count:** run a `n_positions`-only scan for the manifest
   before the full run (cheap relative to extraction); the ~3.76B figure is an
   estimate.
9. **`game_id` representation:** `uint64` if all ids are 16-hex, otherwise
   `binary(16)`.
10. **Combined view:** separate `tokens/` and `features/` trees are recommended
    (D8). If a single combined file is needed for a consumer, add a derived
    view later; it duplicates tokens on schema changes.

---

## Appendix A — measured inputs

### A.1 Hub metadata

```
repo          patrickfrank1/chess-positions (public)
revision      d6e84d428b85aa4fdb0d7febb8d006aeb5993cc6
parquet       723 files, 60.81 GB
train         579 files, 58.00 GB, 46,253,489 games
test          144 files,  2.81 GB,  2,239,970 games
memory size   179.7 GB (packed lists expanded)
```

### A.2 Local test snapshot

```
snapshot      436e4ae182b8f71f98027fa31531a922a3077654
test          133 files, 1,977,664 games, 152,898,800 positions, 2.49 GB
positions/game mean 77.3, median 72, p95 141, max 601
one row group per shard; test shard 33,060 games / 121 MB uncompressed
```

### A.3 Extractor benchmark

```
reference (optimised)  4.61 ms mean, 4.19 median, 9.37 p95
segment path           3.52 ms mean, 3.71 median, 4.91 p95
decode only            0.034 ms
parity                 0 / 10,000
```

### A.4 Record/storage prototype

```
channels               120 binary, 273 count, 22 numeric, 9 categorical, 2 ordinal
record float32         387 bytes (decided; float16 not used)
zstd-9 float32         68.1 bytes/position  -> ~256 GB @ 3.76B
raw float32            ~1.45 TB
token tree estimate    ~30–45 GB compressed (pilot measures)
new repo estimate      ~286–301 GB (tokens + features)
```

### A.5 Machine

```
CPU 16, RAM 30 GB, disk 392 GB total / 387 GB free
Ray cluster down at analysis time; start per §6
```

---

## Appendix B — interface sketch

```python
# src/dataset/motif_features.py
@dataclass(frozen=True)
class MotifFeatureCodec:
    schema: MotifSchema
    record_bytes: int
    def encode(self, vector: np.ndarray) -> bytes: ...
    def decode_range(self, blob: bytes, start: int, count: int) -> np.ndarray: ...
    @property
    def held_out_mask(self) -> np.ndarray: ...

def decode_tokens(blob: bytes, n_positions: int) -> np.ndarray: ...
def reconstruct_packed(tokens: np.ndarray) -> np.ndarray: ...

# src/run/build_optimized_dataset.py
@ray.remote(num_cpus=1, memory=2_000_000_000, max_retries=2)
def process_shard(source_revision: str, split: str, path: str) -> dict: ...

# src/training/window_dataset.py
optimized_repo: str | None
source_revision: str | None
motif_schema_hash: str | None
```

---

## Appendix C — first commands

```bash
# Hub inventory / pinned revision
uv run hf datasets info patrickfrank1/chess-positions

# Create the new repo (at implementation time, not now)
uv run hf repo create patrickfrank1/chess-positions-optimized \
  --repo-type dataset --public

# Start the Ray head (if down)
RAY_memory_usage_threshold=0.90 uv run ray start --head \
  --num-cpus 16 --dashboard-host 0.0.0.0 --object-store-memory 4000000000

# Pilot: one shard subset (implementation lands in Phase 2)
uv run python -m src.run.build_optimized_dataset \
  --config configs/optimized_dataset_pilot.yaml

# Submit the staged test run
RAY_RUNTIME_ENV_IGNORE_GITIGNORE=1 uv run ray job submit \
  --address http://192.168.1.250:8265 --no-wait \
  --runtime-env-json '{"working_dir": ".", "excludes": [".git", "data", ".venv", ".ruff_cache", ".pytest_cache", "mlruns"]}' \
  -- /home/pafrank/coding/chesspos/.venv/bin/python3 \
     -m src.run.build_optimized_dataset \
     --config configs/optimized_dataset_test.yaml
```

---

## Appendix D — pilot matrix

The pilot must answer two questions before any production run:

1. Is the optimized token layout smaller/faster than the original?
2. Does the feature tree meet the measured size/throughput and read latency?

Token variants on the same input shard:

| Variant | Layout | Purpose |
|---|---|---|
| A | original `packed: list<int16>` | baseline |
| B | `binary`, 67 `uint8` content tokens/position (no CLS/SEP) | recommended v1 |
| C | `binary`, 69 `uint8` tokens/position (CLS/SEP kept) | isolate framing savings |
| D | optional 6-bit packed | later size option |

For each variant measure:

- compressed Parquet bytes/shard and bytes/position;
- write time and read/decode time for a game/window;
- exact reconstruction parity against the input `packed`;
- `game_id`/metadata round-trip.

Feature-tree pilot (same shard):

- 100k–2.5M positions, fixed 387-byte float32 records;
- extraction+pack ms/position, compressed bytes/position, Parquet file size;
- `decode_range` latency for a 19-position window;
- exact parity against `extract_features_from_segment` (0 mismatches);
- peak RSS and disk for one in-flight shard.

**Pilot gate:** adopt B if it is materially smaller/faster than A with exact
parity; otherwise keep the original token layout in the new repo. The feature
tree must reproduce the reference labels exactly and fit the Tier 1/3 size
projections. Only then start the full test split.

---

## Implementation note (2026-12-05)

This section records the decisions and pilot measurements from the first
implementation, superseding the open items that it resolves.

### Final layout and repo

- Repo: **`patrickfrank1/chess-positions-with-features`** (private; replaces
  the proposed `chess-positions-optimized`).
- Token layout: **`uint8_packed_v1`** — the full current stream
  `CLS + (segment + SEP) × n_positions` stored as `uint8` binary
  (`1 + 68·n` bytes). This is variant C: framing is kept, so the model-facing
  sequence is byte-for-byte backward compatible; only the dtype and Arrow list
  offsets disappear.
- Feature tree: unchanged 387-byte float32 records; one merged Parquet per
  source shard per tree.
- Implementation:
  `src/dataset/motif_features.py` (codecs),
  `src/dataset/optimized_dataset.py` (writer, paths, markers, manifest,
  part-level resume), `src/run/build_optimized_dataset.py` (CLI + Ray driver),
  `src/training/window_dataset.py` (optimized eager/streaming read path),
  `configs/motif_feature_etl*.yaml`.

### Pilot result

Shard `test/lichess_db_standard_rated_2020-09/batch_0000.parquet`, first
1,300 whole games (99,989 positions), single core, local-only:

| Metric | Value |
|---|---|
| Throughput | **3.231 ms/position** (5 min 26 s wall) |
| Peak RSS | **408 MB** |
| Token file | 520,532 B → **5.206 B/position** |
| Feature file | 6,665,638 B → **66.664 B/position** |
| Token parity | **0 mismatches** over 99,989 positions |
| Feature parity | **0 mismatches** vs `extract_features_from_segment` |
| Metadata parity | **0 mismatches** (ids, Elo, result, row order) |
| `decode_range(19)` | **0.0234 ms/call** |
| Read smoke | 8 windows collated: tokens `(8, 4081)`, motifs `(8, 60, 426)` |

Projected at 3.76 B positions: tokens **≈19.6 GB**, features **≈250.7 GB**,
new repo **≈270 GB** — slightly below the plan's 286–301 GB estimate because
the token tree compresses better than expected.

Upload was validated separately with a 4,909-position shard: both trees and
their markers uploaded, a second run skipped them, and the artifacts were
deleted again. Partial pilot shards carry `max_positions` in their markers so
an uncapped production run never mistakes them for complete shards.

Part-level resume is implemented via `_parts/parts.json`: a crashed shard
reuses every completed batch part and only re-encodes the remainder.

### Extractor optimization (2026-12-06)

The 2023 source shards measured **9.66 ms/position** with the reference
extractor, not the 3.52 ms/position of the 2020-09 pilot. Profiling showed the
cost in repeated python-chess primitive lookups (`piece_at`, `piece_type_at`,
ray scans) and Python helper calls, not in the motif formulas.

Implemented in three layers:

1. **Caching** — a 64-entry piece map, pieces-by-type, attack sets, rays,
   first/second blockers, pawn predicates and outpost checks are cached per
   position; `chess.square_file/rank/distance` were replaced by tuple tables.
2. **Bitboards** — attacks, attackers, pawn attack unions and ray blockers are
   derived as `uint64` masks by `src/dataset/motif_accel.py`.
3. **Numba** — `compute_tables()` is an `@njit` kernel that builds the attack,
   attacker, pawn-attack, blocker and occupancy tables once per position.

Measured on the same 2023 shard (`build_tables`, CPU time):

| Version | ms/position | Relative |
|---|---:|---:|
| Reference | 9.66 | 1.00× |
| Cached + bitboards + Numba | **4.76** | **2.03×** |

Correctness gates:

- frozen golden corpus `test/data/motif_golden_v1.npz` (259 edge-case and real
  positions) — all 426 channels bit-exact, SHA-256
  `ab1d10dd244bc0e5d4e87c7fca153c29e9e49ba55aac60fe9423f04a531e242b`;
- differential parity against the pre-optimization extractor on **1,999 real
  2023 positions** — 0 mismatches;
- primitive-level differential tests against python-chess for attacks,
  attackers, pawn attacks, rays and blockers;
- the existing motif suite (46 tests) and the full project suite pass.

Further speedup requires moving the family formulas themselves into Numba;
the current kernel accelerates the shared primitives, which was the dominant
share of the profile.

### Dataset card

`src/dataset/optimized_card.py` renders and publishes the repository README.
It documents both trees, the token/feature schemas and every currently
available token revision and feature schema/source version. The ETL driver
refreshes it at run start and completion; `src/run/update_dataset_card.py`
can refresh it manually.


