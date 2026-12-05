# Plan: precomputed motif-feature sidecar ETL

- **Status:** Draft for review — analysis complete, no ETL code yet
- **Date:** 2026-12-05
- **Branch:** `feature/motif-supervised-bottleneck`
- **Scope:** build a Ray-orchestrated ETL that reads
  `patrickfrank1/chess-positions/{train,test}`, computes the 426-channel motif
  vector for **every position in every game**, and writes a versioned sidecar
  dataset that training and evaluation can load by shard/game/position.
- **Out of scope:** changing the token dataset, the P1 readout/loss heads, the
  vector store, and any training run. Those are separate plans/phases.
- **Related:** `docs/plan_motif_supervised_bottleneck.md`,
  `src/dataset/motifs.py`, `src/training/window_dataset.py`,
  `src/training/hf_data.py`.

---

## 0. Executive summary

**Feasible, but it is a large one-time job.** The source dataset is
**48.49M games / ~3.76B positions** in 723 Parquet shards (60.8 GB). The
current segment extractor runs at **3.52 ms/position**, so the full sidecar is
roughly **3,650 CPU-hours**: ~9.5–12 days on the local 16-core cluster (at
80–100% utilisation), ~2.4 days on 64 cores, or ~1.2 days on 128 cores.

The sidecar record is **387 bytes/position** with float32 numeric channels
(343 with float16). Raw output is **~1.45 TB**, which must never be
materialised; streaming + zstd-compressed Parquet gives **~255 GB**
(measured 68.1 compressed bytes/position on a real shard), suitable for a
separate Hugging Face dataset repo.

**Recommendation:** build the sidecar, but stage it:

1. **Pilot** one shard (throughput, file size, compression, read latency).
2. **Test split** first (~173M positions, ~10.5 CPU-hours on 16 cores).
3. **Bounded train subset** (~10–15%) for the 6M screening and pilot runs.
4. **Full train split** on a high-core box, or over ~2 weeks on the local
   cluster with per-shard resume.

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

| Kind | Channels | Encoding in sidecar |
|---|---:|---|
| binary | 120 | 1 bit each |
| count | 273 | `uint8` |
| numeric | 22 | `float32` (or `float16`) |
| categorical | 9 | `uint8` class id |
| ordinal | 2 | `uint8` rank id |

Ten motifs are held out from supervision but are still computed and stored;
the training head masks their channel indices.

---

## 2. Feasibility

### 2.1 Why the sidecar (on-the-fly is not viable)

Gate G0 from the motif plan measured 10k positions from a real test shard:

| Path | Mean | Median | p95 | 8-worker step | vs 0.158 ms target |
|---|---:|---:|---:|---:|---:|
| Reference (optimised) | 4.61 ms | 4.19 ms | 9.37 ms | 2.63 s | ~29× |
| Segment extractor | **3.52 ms** | 3.71 ms | 4.91 ms | **2.01 s** | **~22×** |
| Decode only | 0.034 ms | — | — | — | — |

The on-the-fly budget is 15% of a 0.6 s step = 0.09 s/step ≈ **0.158 ms
position** at 8 workers. The segment path is ~22× over; decode is negligible,
so the cost is in feature computation. A full bitboard rewrite would need a
~22× improvement and the profile is spread across many families. The sidecar
is the only realistic path.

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

Record layout (see §4): 15 B bit-packed binaries + 273 B counts + 88 B
float32 numerics + 11 B class ids = **387 B/position** (343 B with float16).

Measured zstd compression on 4k real positions (buffer level, not Parquet):

| Numeric | Raw | zstd-3 | zstd-9 |
|---|---:|---:|---:|
| float16 | 343 B/pos / 1.29 TB | 73.3 B/pos / 275 GB | 65.3 B/pos / 245 GB |
| **float32** | **387 B/pos / 1.45 TB** | 78.0 B/pos / 293 GB | **68.1 B/pos / 256 GB** |

Use **float32 numeric** for exact label parity; the compressed cost is only
~11 GB more than float16. Actual Parquet + zstd size will be measured in the
pilot; treat **~255 GB** as the planning number.

### 2.4 Disk, memory, network

Current machine (from the Ray skill and live checks):

- **Disk:** 392 GB total, **387 GB free** on `/` (shared with `/tmp`).
- **RAM:** 30 GB total (10 GB free during analysis).
- **CPU:** 16.
- **Ray cluster:** currently **down**; start it per §6 before running.

The full raw output (1.45 TB) does **not** fit. The compressed output (~255 GB)
would fit, but only if the input cache and temporary files are managed. The
safe pattern is:

- stream one shard at a time, write a compressed sidecar part/shard locally,
- upload it to the Hub,
- delete the local sidecar and input shard,
- keep only a bounded in-flight window (e.g., 2–4 shards).

Upload is a real cost: ~255 GB is ~34 min at 1 Gbps theoretical, ~5.7 h at
100 Mbps, plus Hub overhead. Upload per shard and resume on failure.

### 2.5 Verdict

**Go, with staging.** The pipeline is straightforward Ray ETL; the risk is
compute time and storage/upload volume, not correctness. The sidecar is
deterministic, schema-hash-versioned, and can be generated incrementally while
training starts on completed shards.

### 2.6 Scope tiers

| Tier | Data | Positions | 16-core time | Purpose |
|---|---|---:|---:|---|
| 0 | pilot: 1 shard subset | 100k–2.5M | 0.1–2.2 h | validate/cost |
| 1 | full `test` | ~173 M | ~10.5 h | evaluation, probes |
| 2 | deterministic 10–15% of `train` | ~360–540 M | ~1.1–1.7 d | 6M screening / pilot |
| 3 | full `train` | ~3.58 B | ~9.1 d | 20M main run |

Tier 2 is enough for the 6M screening and Gate G1 pilot; it also lets the
read-side integration be tested before committing to the full train run.

---

## 3. Architecture

```
HF token repo (pinned revision)
        │  list shards / sizes
        ▼
Ray driver ── plan ──> work queue: one task per input shard
        │                         │
        │                 ┌───────┴─────────────────────────────┐
        │                 │ Ray worker (num_cpus=1)             │
        │                 │ 1. hf_hub_download(token shard)     │
        │                 │ 2. iter_batches(games, 2k)          │
        │                 │ 3. extract_features_from_segment    │
        │                 │ 4. pack 387-byte records per game   │
        │                 │ 5. write Parquet part (zstd)        │
        │                 │ 6. merge/upload sidecar shard       │
        │                 │ 7. write _COMPLETE.json             │
        │                 └───────┬─────────────────────────────┘
        │                         ▼
        │              HF features repo
        │              features/<schema>/<rev>/{train,test}/<source>/batch_NNNN.parquet
        │                         │
        ▼                         ▼
training/eval  ── StreamingWindowDataset ── fetch token shard + sidecar
                   slice features[start:start+n_segments]
```

Components:

1. **Codec** (`src/dataset/motif_features.py`): schema-derived record
   layout, `encode`, `decode_range`, bit/byte offsets, held-out mask.
2. **ETL task** (`src/run/precompute_motif_features.py`): shard processor,
   codec, Parquet writer, uploader, marker.
3. **Driver**: lists shards, skips completed ones, submits tasks, bounds
   concurrency, retries, writes a manifest.
4. **Features repo**: separate HF dataset repo, durable and versioned.
5. **Reader**: `StreamingWindowDataset` + codec, optional for eager
   `WindowDataset` validation.

---

## 4. Sidecar data model

### 4.1 Record layout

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
  distances 0–7, ratios 0–1, signed balances ±64). `float16` is a size option
  but loses ~2e-3 absolute precision; use float32 for exact reference parity.
- Categorical/ordinal class ids are < 256.
- `n_positions` records are concatenated per game in position order.

### 4.2 Parquet schema (one row per game)

| Column | Type | Notes |
|---|---|---|
| `game_id` | string | copied from input; join key |
| `n_positions` | int32 | must equal input and segment count |
| `features` | binary | `n_positions * 387` bytes |
| `row_index` | int32 | row index in the input shard |
| `white_elo` | int32 | copied for self-contained metadata |
| `black_elo` | int32 | copied |
| `result` | string | copied (`""` = missing) |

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

The row order **must match** the input shard so the reader can align by
`row_index`. `game_id`/`n_positions` are validated against the input.

### 4.3 Path and versioning

Recommended: a separate dataset repo
`patrickfrank1/chess-positions-features` with:

```
features/<schema_hash>/<source_revision>/{train,test}/<source>/batch_NNNN.parquet
features/<schema_hash>/<source_revision>/{train,test}/<source>/batch_NNNN.complete.json
```

- The schema hash and source revision are both in the path; a schema change
  or a token-dataset re-ETL writes a new tree without invalidating the other.
- The sidecar repo mirrors the token repo's `{split}/{source}/batch` layout,
  so the reader can derive the sidecar path from the token path.
- `complete.json` records rows, positions, bytes, SHA-256, part count, and
  timestamps. The loader lists only `.parquet` files.
- If a single repo is preferred, use the same prefix inside
  `patrickfrank1/chess-positions`; a separate repo is recommended because the
  sidecar is ~4× the token data and cloning the token repo should stay cheap.

### 4.4 Why per-game binary blobs

- One row per position would mean ~3.76B rows and destroy sequence locality.
- One giant zstd frame per shard would force the reader to decompress a whole
  shard for one window.
- Per-game rows with Parquet zstd pages give both: compression across
  positions within a game and random access by row/row-group.
- The reader decodes only `[start, start + n_segments)` records for a window,
  not the whole game.

### 4.5 Optional size optimisations (after pilot)

- **Per-channel count bit-packing.** Counts dominate (273 of 387 bytes).
  Fixed widths from corpus maxima (e.g., 1–7 bits/channel) could cut the raw
  record by ~100–150 bytes; requires a schema-level `bit_width` table and a
  more complex codec. Defer until the pilot confirms storage is the blocker.
- **Delta coding across positions** (consecutive positions are correlated)
  before zstd; complicates random access. Not v1.
- **float16 numeric** saves ~10 GB compressed; only if exact parity is not
  required.
- **Drop channels** not needed for a given training run; not v1 (the sidecar
  is the full schema).

---

## 5. ETL pipeline

### 5.1 Work units

- One task per **input Parquet shard**. 723 tasks, far more than 16 cores.
- The task streams the shard with
  `pq.ParquetFile(path).iter_batches(batch_size=GAMES_PER_BATCH)`; do not load
  the whole shard.
- `GAMES_PER_BATCH = 2,000` is a starting point: ~155k positions / ~60 MB raw
  features / ~12 MB compressed per part. Tune in the pilot.
- A shard's rows are processed in order; parts are numbered and merged after
  all parts succeed.

### 5.2 Driver

1. Pin `source_revision` (Hub commit SHA); list `{train,test}` shards and
   sizes with `list_split_shards`.
2. Build the expected sidecar path for each shard.
3. Skip shards whose `complete.json` exists and validates. Optionally verify
   the remote Parquet metadata (`num_rows`) before skipping.
4. Submit tasks with a bounded in-flight window (`max_in_flight = 8–12`);
   use `ray.wait` and retry failed tasks.
5. Maintain a local manifest `data/motif_feature_manifest.json` with
   `{source_revision, schema_hash, shards: [{path, rows, positions, bytes,
   sha256, status}]}`.
6. On completion, print a summary and fail non-zero if any shard failed.

### 5.3 Per-shard task

Pseudo-code (not final implementation):

```python
@ray.remote(num_cpus=1, memory=2_000_000_000, max_retries=2)
def process_shard(source_revision, split, shard_path, schema_hash):
    local = fetch_shard(TOKEN_REPO, shard_path, cache_dir=TOKEN_CACHE,
                        revision=source_revision)
    codec = MotifFeatureCodec(MotifSchema.default())
    parts = []
    with pq.ParquetFile(local) as parquet:
        for part_index, batch in enumerate(
            parquet.iter_batches(batch_size=GAMES_PER_BATCH, columns=COLUMNS)
        ):
            table = build_sidecar_table(batch, codec)
            part_path = write_part(table, part_index)   # zstd, row groups
            parts.append((part_path, table.num_rows))
    merged = merge_parts(parts, output_path)             # one Parquet/shard
    digest = sha256_file(merged)
    upload_file(FEATURES_REPO, merged, sidecar_path)
    upload_json(FEATURES_REPO, complete_path, {...})
    delete local input and parts
    return {"shard": shard_path, "rows": ..., "positions": ..., "bytes": ...}
```

Per game:

```python
def encode_game(row, codec):
    segments = split_packed(row["packed"])          # CLS + (67 + SEP)*n
    if len(segments) != row["n_positions"]:
        raise ValueError("n_positions/segment mismatch")
    blob = bytearray()
    for segment in segments:
        vector = extract_features_from_segment(segment, schema)
        blob += codec.encode(vector)                # 387 bytes
    return bytes(blob)
```

Validation inside the task:

- `packed[0] == CLS`; every 67th following token is `SEP`; no `PAD`/`MASK`.
- `len(segments) == n_positions`.
- `game_id` non-empty and unique within the shard (log duplicates, fail on
  mismatch).
- `features` blob length == `n_positions * 387`.
- The sidecar row count equals the input row count.

### 5.4 Parts, merge, and upload

- Write one part per `GAMES_PER_BATCH` to `_parts/` with the same Parquet
  schema.
- On retry, skip existing parts that validate (row count + checksum in a small
  `parts.json`).
- Merge parts into the final shard with `pyarrow.parquet.ParquetWriter`,
  streaming row groups; preserve order.
- Compute SHA-256 while writing/merging.
- Upload the final shard, then `complete.json`. If the upload fails, leave the
  local parts and retry.
- Limit concurrent uploads (2–4) so extraction tasks do not starve on network.

### 5.5 Resume and idempotency

- `complete.json` is the commit marker; only trust a shard if the marker exists
  and the remote file size/checksum match.
- Re-running a shard overwrites the final Parquet and marker; at-least-once is
  safe.
- A crashed task leaves `_parts/`; the driver can reuse them or delete them.
- Never mark a shard complete before the upload succeeds.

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
     -m src.run.precompute_motif_features \
     --config configs/motif_features.yaml
```

Resource/concurrency guidance:

- `num_cpus=1`, `memory=2 GB` per shard task. One shard's packed batch and
  feature buffers are bounded by `GAMES_PER_BATCH`; 2 GB is generous.
- Start with **8–12 tasks in flight** on the 16-core/30 GB box, leaving room
  for the driver, Ray, and the OS. Increase to 16 only if memory stays below
  ~80%.
- `max_retries=2`; a failed shard is retried. For train shards (~5 h each),
  parts make retries cheap.
- Upload concurrency 2–4; use a queue/semaphore in the driver.
- Start the disk watchdog from the Ray skill before a long run:
  `setsid /tmp/opencode/disk_watch.sh >/dev/null 2>&1 < /dev/null &`.
- Monitor with `ray job logs`, `ray status`, and `df -h /`; never restart a
  quiet extraction task (long silent gaps are normal).
- One dataset job at a time; the driver's manifest and `complete.json` markers
  prevent duplicate work.

For the full train split, either:

- run the same driver on a rented 64–128-core CPU box (recommended: ~1–2.5
  days), or
- run the local 16-core job in monthly/source chunks over ~2 weeks with
  resume. The sidecar is independent per shard, so chunking is trivial.

---

## 7. Read-side integration

### 7.1 New config fields (`WindowDatasetConfig`)

```python
features_repo: str | None = None        # patrickfrank1/chess-positions-features
features_prefix: str | None = None      # features/<schema_hash>/<source_revision>
features_revision: str | None = None    # usually the same as remote_revision
features_cache_dir: str = "data/hf-features"
features_schema_hash: str | None = None
features_delete: bool = True
```

If `features_repo` is `None`, the dataset behaves exactly as today (backward
compatible).

### 7.2 Codec module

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
```

- `decode_range` slices the raw record bytes before decoding; it never
  decodes a full game when a window needs 1–19 positions.
- Unit tests: round-trip exactness, bit order, padding, offsets, empty range,
  held-out mask, and cross-schema rejection.

### 7.3 Streaming dataset changes

- `ShardGames` currently holds `values` + `offsets` from `packed`. Add an
  optional sidecar iterator:
  - fetch the matching sidecar shard with `fetch_shard(features_repo,
    sidecar_path, ...)`;
  - iterate `pq.ParquetFile(sidecar).iter_batches(batch_size=2048,
    columns=["game_id", "n_positions", "features", ...])` in parallel with the
    token game iterator;
  - yield `(segments, feature_blob, metadata)` per game.
- Memory stays bounded by the sidecar batch, not the whole shard.
- Validate `game_id`, `n_positions`, and row count against the token shard.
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

### 7.4 Training head

The P1 readout produces one vector per segment. The loss gathers
`motif_targets` by segment index (`segment_ids`) and applies the schema-kind
loss:

- binary: masked BCE
- count: masked MSE on `log1p`
- numeric: masked MSE on the schema normaliser
- categorical/ordinal: CE over `cardinality`
- held-out channels: zero weight (`codec.held_out_mask`)

This is a separate implementation phase; the sidecar plan only fixes the
data contract.

### 7.5 Evaluation

- Frozen linear probes read the sidecar features directly (no re-extraction).
- The held-out generalisation probe reads the stored held-out channels.
- Evaluation can run on the test split as soon as Tier 1 is complete, before
  the full train sidecar exists.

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

- decode the sidecar blob and compare to
  `extract_features_from_segment(segment, schema)` for every position;
- require exact equality (float32 numeric);
- verify `n_positions`, `game_id`, `row_index`, `result`, Elo.

### 8.3 Structural checks

- `packed` starts with `CLS`; each segment is 67 tokens followed by `SEP`;
  count == `n_positions`.
- No `PAD`/`MASK` in stored gold tokens.
- Sidecar `features` length == `n_positions * record_bytes`.
- Row count and game IDs match the input.
- SHA-256 matches the `complete.json`.

### 8.4 Reader smoke test

- Load one token shard + sidecar with `StreamingWindowDataset`.
- Build a window and compare the returned `motifs` to the reference extractor.
- Run one training step with the motif head and a tiny batch on CPU.
- Verify an invalid schema hash/revision fails loudly.

---

## 9. Compute and storage budget

### 9.1 Full run

| Split | Games | Positions | CPU-h | 16c 100% | 16c 80% | 64c | 128c | Sidecar | Raw |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| test | 2.24 M | 173 M | 168 | 10.5 h | 13.2 h | 2.6 h | 1.3 h | 11.8 GB | 67 GB |
| train | 46.25 M | 3.58 B | 3,485 | 9.1 d | 11.3 d | 2.3 d | 1.1 d | 244 GB | 1.39 TB |
| **total** | **48.49 M** | **3.76 B** | **3,653** | **9.5 d** | **11.9 d** | **2.4 d** | **1.2 d** | **~256 GB** | **1.45 TB** |

Assumptions: 3.5 ms/position extract+pack; 100% CPU utilisation; one shard per
task; no upload stall. Actual Parquet/zstd size is verified in the pilot.

### 9.2 Staging

| Tier | Scope | Compute | Sidecar | Gate |
|---|---|---:|---:|---|
| 0 | pilot: 1 shard subset | 0.1–2.4 h (single core) | 7–170 MB | throughput/size/parity |
| 1 | full `test` | ~13 h (16c, 80%) | ~12 GB | read-side smoke |
| 2 | 10–15% train | ~1.1–1.7 d (16c, 80%) | ~25–37 GB | 6M screening |
| 3 | full train | ~11 d (16c, 80%) | ~244 GB | 20M main run |

Tier 2 is a deterministic, evenly spread shard subset (reuse
`select_shard_subset`/the same shard list as training). It keeps the initial
investment to ~2 days on the local cluster.

### 9.3 Upload

- ~256 GB total. At 1 Gbps: ~34 min theoretical; at 100 Mbps: ~5.7 h.
- Upload per shard with 2–4 concurrent uploads; resume on failure.
- Keep the Hub repo public (source is public Lichess data) unless the operator
  prefers private.

---

## 10. Risks and mitigations

| Risk | Mitigation |
|---|---|
| Disk full (raw output 1.45 TB) | Stream per shard, never materialise raw, upload/delete, disk watchdog, preflight `df` |
| Node OOM (30 GB) | `GAMES_PER_BATCH` 2k, 8–12 concurrent tasks, `memory=2 GB` per task, monitor |
| Train shard retry costs ~5 h | Per-batch parts + `parts.json`, resume at part granularity |
| Upload failure/interrupt | Per-shard `complete.json`, SHA-256, retries, idempotent overwrite |
| Hub rate limits / bandwidth | Bounded download/upload concurrency, exponential backoff, per-shard resume |
| Hub storage/quota (≈256 GB) | Confirm repo quota/visibility before the full run; Tier 2 first |
| Schema drift | Schema hash in path and metadata; loader refuses mismatch |
| Token dataset re-ETL | Source revision in path; sidecar invalidated; re-run |
| float16 precision | Use float32 numeric; float16 is an opt-in size trade-off |
| Compression worse than pilot | Pilot measures actual Parquet bytes; fall back to count bit-packing |
| Ray cluster down/reboot | Restart per `ray-jobs` skill; markers make resume cheap |
| Duplicate/missing games | Validate row count, `game_id`, `n_positions`, sequence framing |
| CPU time worse than benchmark | Pilot; stage tiers; rent 64–128-core box for full train |
| Secrets | HF token only via environment; never print/log it |

---

## 11. Phased implementation (tests first)

Per `AGENTS.md`, write failing BDD tests before each implementation step and
get them reviewed.

| Phase | Deliverable | Exit criterion |
|---|---|---|
| 0 | This plan; dataset analysis; sign-off | Numbers and staging approved |
| 1 | `motif_features.py` codec + tests | Round-trip/slicing/schema tests pass |
| 2 | Local pilot: one shard subset | 100k positions extracted; parity 0; measured B/position and ms/position |
| 3 | Ray shard task + local output | One full shard; merge/upload dry run; resume after kill |
| 4 | HF upload + markers + manifest | 10 test shards uploaded; re-run skips them |
| 5 | Full test split | Sidecar row/position counts match; read-side smoke passes |
| 6 | 10–15% train subset | 6M screening can load features |
| 7 | Full train split | All shards complete; manifest/sha verified |
| 8 | Read-side + training head | One real training step with motif targets; probes run |

Phase 8 overlaps the motif training plan; the sidecar is usable as soon as
Phase 6.

---

## 12. Open decisions

1. **Output repo:** separate `patrickfrank1/chess-positions-features`
   (recommended) vs `features/` inside the token repo.
2. **Numeric dtype:** float32 (exact, ~256 GB) vs float16 (~245 GB).
   Recommend float32.
3. **Compression:** Parquet zstd level 9 (recommended) vs level 3; pilot
   measures time/size.
4. **Count packing:** v1 `uint8` (simple) vs per-channel bit widths (smaller,
   more codec work). Recommend v1; revisit after the pilot.
5. **Shard output:** one merged Parquet per input shard (recommended) vs a
   directory of parts. Parts are used internally for resume; merge at the end.
6. **Concurrency:** 8 vs 12 vs 16 tasks on the 16-core box; pilot measures
   memory.
7. **Run target:** local 16-core over ~2 weeks vs rented 64–128-core box over
   1–2.5 days. Recommend pilot, then rent for the full train split.
8. **Granularity:** full dataset vs Tier 2 subset first. Recommend Tier 1 + 2
   first.
9. **Exact position count:** run a `n_positions`-only scan for the manifest
   before the full run (cheap relative to extraction); the ~3.76B figure is an
   estimate.
10. **Metadata columns in sidecar:** include Elo/result/n_positions
    (recommended, self-contained) vs read from the token shard only.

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
record float32         387 bytes
record float16         343 bytes
zstd-9 float32         68.1 bytes/position  -> ~256 GB @ 3.76B
zstd-9 float16         65.3 bytes/position  -> ~245 GB
raw float32            ~1.45 TB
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

# src/run/precompute_motif_features.py
@ray.remote(num_cpus=1, memory=2_000_000_000, max_retries=2)
def process_shard(source_revision: str, split: str, path: str) -> dict: ...

# src/training/window_dataset.py
features_repo: str | None
features_prefix: str | None
features_revision: str | None
```

---

## Appendix C — first commands

```bash
# Hub inventory / pinned revision
uv run hf datasets info patrickfrank1/chess-positions

# Start the Ray head (if down)
RAY_memory_usage_threshold=0.90 uv run ray start --head \
  --num-cpus 16 --dashboard-host 0.0.0.0 --object-store-memory 4000000000

# Pilot: one shard subset (implementation lands in Phase 2)
uv run python -m src.run.precompute_motif_features \
  --config configs/motif_features_pilot.yaml

# Submit the staged test run
RAY_RUNTIME_ENV_IGNORE_GITIGNORE=1 uv run ray job submit \
  --address http://192.168.1.250:8265 --no-wait \
  --runtime-env-json '{"working_dir": ".", "excludes": [".git", "data", ".venv", ".ruff_cache", ".pytest_cache", "mlruns"]}' \
  -- /home/pafrank/coding/chesspos/.venv/bin/python3 \
     -m src.run.precompute_motif_features \
     --config configs/motif_features_test.yaml
```
