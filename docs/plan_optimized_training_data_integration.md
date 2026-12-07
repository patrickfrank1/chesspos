# Plan: consume the optimized token + motif-feature dataset for training

- **Status:** Implemented (phases 1–7; motif head/loss and the clean
  short-window view are wired into `train_masked_transformer.py`)
- **Date:** 2026-12-06
- **Branch:** `feature/motif-supervised-bottleneck`
- **Scope:** make `patrickfrank1/chess-positions-with-features` usable as the
  training data source for the existing masked-token model, and make the motif
  targets available to the model/training loop.
- **Out of scope:** the motif readout head and motif loss themselves (separate
  phase; see `docs/plan_motif_supervised_bottleneck.md`), the vector store, and
  changing token semantics.

## 1. Current state

The read path already exists:

- `WindowDatasetConfig` accepts `optimized_repo`, `optimized_dir`,
  `optimized_cache_dir`, `source_revision`, `motif_schema_hash`,
  `optimized_delete`, `optimized_batch_size`.
- `StreamingWindowDataset` streams a token shard and its feature shard in
  aligned batches, validates `game_id` / `n_positions` / `row_index`, and yields
  `motifs [n, 426]` plus `metadata`.
- `WindowDataset` supports the same layout eagerly from a local root.
- `collate_windows` emits `motif_targets`, `motif_mask` and
  `metadata_targets`.
- `test/unit/test_optimized_reader.py` covers local and remote streaming.

What is missing is the surrounding plumbing: the training CLIs cannot select
the optimized repo, the downloader assumes the old root layout, validation and
frequency counting still read `packed`, and evaluation cannot move the nested
metadata dict to a device.

## 2. Decisions

| # | Decision |
|---|---|
| T1 | Support **both** remote streaming (`optimized_repo`) and a local downloaded snapshot (`optimized_dir`). Streaming is the default for full splits. |
| T2 | Keep the old source-repo path fully backward compatible when no `optimized_*` option is set. |
| T3 | Add dedicated `optimized_*` / `source_revision` / `motif_schema_hash` config fields rather than overloading `data_repo`. |
| T4 | Require an explicit `source_revision`. Require `motif_schema_hash` only when features are read. |
| T5 | Add `read_features: bool = True`. With `False`, the reader uses only `tokens/` (about 4.5× less disk/IO) and training stays token-only. |
| T6 | Only list shards that have **both** token and feature `.complete.json` markers when features are read. A partial split is never silently mixed. |
| T7 | `data_limit_gb` budgets **token + feature bytes combined** in the derived repo, not the old source size. |
| T8 | Validation uses a bounded in-memory pool of optimized games, not a full split download. |
| T9 | Motif supervision (head/loss) is a separate follow-up; this plan makes the data contract and pipeline ready. |

## 3. New module: `src/training/optimized_data.py`

Keep `hf_data.py` generic; put optimized-layout logic in one module so the
CLIs, dataset and tests share it.

```python
@dataclass(frozen=True)
class OptimizedLayout:
    root: Path                 # snapshot root or cache root
    split: str
    source_revision: str
    motif_schema_hash: str | None
    read_features: bool = True

    @property
    def token_dir(self) -> Path: ...
    @property
    def feature_dir(self) -> Path | None: ...


@dataclass(frozen=True)
class OptimizedShard:
    relative_path: str         # e.g. "train/source/batch_0000.parquet"
    token_path: str            # "tokens/<rev>/<relative>"
    feature_path: str | None
    token_bytes: int
    feature_bytes: int

    @property
    def total_bytes(self) -> int: ...


def list_optimized_shards(
    repo_id: str,
    source_revision: str,
    split: str,
    *,
    motif_schema_hash: str | None = None,
    repo_revision: str | None = None,
    require_markers: bool = True,
) -> list[OptimizedShard]: ...


def download_optimized_split(
    repo_id: str,
    source_revision: str,
    split: str,
    *,
    motif_schema_hash: str | None = None,
    repo_revision: str | None = None,
    cache_dir: str | None = None,
    max_bytes: int | None = None,
) -> tuple[Path, list[OptimizedShard]]:
    """Download selected token/feature pairs and return (snapshot_root, shards)."""


def read_local_optimized_shards(
    root: Path,
    source_revision: str,
    split: str,
    *,
    motif_schema_hash: str | None = None,
    read_features: bool = True,
) -> list[OptimizedShard]: ...
```

`list_optimized_shards` must:

1. list `tokens/<rev>/<split>` recursively;
2. for each `.parquet`, require a sibling `.complete.json`;
3. derive `features/<hash>/<rev>/<relative>` and require its `.parquet` and
   marker when `read_features`;
4. return token and feature sizes from the Hub listing.

`download_optimized_split` must:

- select shards evenly across the split with the existing selection policy,
  using `total_bytes` for the budget;
- call `snapshot_download` with explicit `allow_patterns` for the selected
  token/feature files and markers;
- return the snapshot root and selected shard list.

## 4. Config and CLI

### 4.1 Shared fields (`WindowDatasetConfig`, training configs)

```python
optimized_repo: str | None = None
optimized_repo_revision: str | None = None
optimized_dir: str | None = None
optimized_cache_dir: str = "data/hf-optimized"
source_revision: str | None = None
motif_schema_hash: str | None = None
read_features: bool = True
optimized_delete: bool = True
optimized_batch_size: int = 2048
```

Validation rules:

- at most one of `optimized_repo` / `optimized_dir`;
- optimized mode requires `source_revision`;
- `read_features=True` requires `motif_schema_hash`;
- `motif_schema_hash` must equal `MotifFeatureCodec(MotifSchema.default()).schema_hash`
  (fail loudly rather than reading a different feature tree);
- optimized mode is mutually exclusive with `remote_repo`/`data_dir`.

### 4.2 `train_masked_transformer.py`

Add flags:

```
--optimized-repo
--optimized-repo-revision
--optimized-dir
--optimized-cache
--source-revision
--motif-schema-hash
--read-features / --no-read-features
```

`resolve_data_dirs` becomes `resolve_data_source(args)` returning either:

- legacy: `(train_dir, val_dir)`;
- optimized local: an `OptimizedLayout` for train + a bounded validation pool;
- optimized remote: a `WindowDatasetConfig` for streaming train + validation
  pool from a downloaded test split.

`streaming_train_config` must set `optimized_repo` or `optimized_dir`,
`source_revision`, `motif_schema_hash`, `read_features` instead of
`remote_repo`/`data_dir` when optimized. With `--read-features` and remote
streaming, `--stream-shards` is implied (features cannot be preloaded cheaply).

### 4.3 `ray_train.py` / `train_ray.py`

Add the same fields to `RayTrainingConfig` and explicit argparse flags. In
`train_loop_per_worker`:

- eager train with optimized local: either switch to `StreamingWindowDataset`
  or require a small `data_limit_gb`; streaming is preferred;
- validation uses the bounded optimized pool;
- provenance and checkpoint metadata use the optimized layout.

### 4.4 `configs/training.yaml`

Add a commented optimized section:

```yaml
training:
  optimized_repo: null          # patrickfrank1/chess-positions-with-features
  optimized_repo_revision: null
  optimized_dir: null
  optimized_cache_dir: "data/hf-optimized"
  source_revision: null
  motif_schema_hash: null
  read_features: true
```

## 5. Validation pool and evaluation

### 5.1 Bounded pool

```python
def load_optimized_game_pool(
    layout: OptimizedLayout,
    max_games: int,
    *,
    prefetch_shards: int = 2,
) -> list[OptimizedGame]: ...
```

It lists token/feature pairs for the validation split, iterates
`_iter_optimized_shard` in order, and stops after `max_games`. Memory is bounded
by `max_games × positions/game × (approx 400 B)`.

### 5.2 Batch device movement

Add to `src/training/window_dataset.py`:

```python
def move_batch_to_device(batch, device):
    """Move tensors, including nested metadata dicts, to a device."""
```

Use it in `src/evaluation/eval_suite.py` and `src/evaluation/probes.py` instead
of `{k: v.to(device) for ...}`. Token-only evaluation ignores motif keys.

### 5.3 Eval helpers

`token_prior`, `sample_segments` and `full_eval` currently assume
`list[list[np.ndarray]]`. Add a normalizer:

```python
def game_segments(game) -> list[np.ndarray]:
    return game.segments if isinstance(game, OptimizedGame) else game
```

and apply it in those helpers. This keeps the token eval path working whether
the pool contains plain segment lists or `OptimizedGame` records.

## 6. Token-frequency weighting

- Extract a shared helper that counts a `uint8_packed_v1` blob:
  remove the leading `CLS` and every `SEP`, then `np.bincount`.
- `streaming_unigram_counts` gets a `layout="optimized"` path that scans only
  `tokens/<rev>/<split>/` shards and reads the `tokens` column.
- Add `remote_optimized_unigram_counts(repo, source_revision, split, ...)`
  that lists token shards, fetches token files only, and caches counts with a
  key containing repo, revision, split and schema hash.
- Wire `dataset_token_weights` in both training entry points.

## 7. Provenance and checkpoints

Add:

```python
def collect_optimized_provenance(layout: OptimizedLayout) -> dict:
    """Token shards, games/rows, token bytes, feature bytes, markers."""
```

Extend `checkpoint_hub.build_metadata` with an `optimized` section:

```json
{
  "repo": "patrickfrank1/chess-positions-with-features",
  "repo_revision": "...",
  "source_revision": "...",
  "motif_schema_hash": "...",
  "read_features": true,
  "train": {"shards": [...], "total_bytes": ..., "total_games": ...},
  "val": {...}
}
```

`collect_data_provenance` remains for legacy data and must never be called on
the optimized root (it would count both trees).

## 8. Dependency check

Add `"numba"` to `src/training/preflight.py::REQUIRED_MODULES`. `motifs.py`
now imports the Numba-accelerated module, so training cannot start without it.

## 9. Phases and exit criteria

Per `AGENTS.md`, write failing tests before each implementation phase.

| Phase | Deliverable | Exit criterion |
|---|---|---|
| 0 | This plan, decisions T1–T9 approved | sign-off |
| 1 | `optimized_data.py`: shard discovery, marker filtering, optimized download | unit tests for pairs/markers/budget/patterns pass |
| 2 | Config + CLI plumbing in `train_masked_transformer`, `train_ray`, `training.yaml` | config resolution tests; old path unchanged |
| 3 | Optimized validation pool + eval device/segments helpers | eval smoke on a tiny optimized fixture |
| 4 | Optimized unigram counts (local + remote) | counts equal a reference on a parity fixture |
| 5 | Optimized provenance + checkpoint metadata | metadata contains both tree versions and byte counts |
| 6 | Preflight numba + integration smoke + docs | one real training step and one eval pass on optimized data |
| 7 | Motif head + loss + clean short-window view | masked BCE/MSE/CE, held-out mask, visibility and clean-pass tests pass; pilot smoke run checkpoints |

Phase 6 exit test:

```python
# Given a tiny optimized fixture (or one completed real shard)
config = WindowDatasetConfig(
    optimized_dir=str(root),
    source_revision=REV,
    motif_schema_hash=SCHEMA,
    read_features=True,
    max_seq_len=4096,
)
loader = DataLoader(
    StreamingWindowDataset(config), batch_size=2, collate_fn=collate_windows
)
batch = next(iter(loader))
assert batch["motif_targets"].shape[-1] == 426
assert batch["tokens"].shape[1] > 0
# run one forward/backward step of the existing token model
```

## 10. Test matrix

| Area | Test |
|---|---|
| Discovery | pairs token/feature shards; ignores missing/partial markers; schema mismatch fails |
| Download | correct `allow_patterns`; combined byte budget; pruning keeps pairs |
| CLI | optimized flags resolve into `WindowDatasetConfig`; legacy defaults unchanged |
| Streaming | remote fetch/delete both trees; local streaming does not delete |
| Validation | `max_games` cap; memory bounded; `OptimizedGame` normalized for eval |
| Counts | optimized count == reference count on a fixture with known tokens |
| Provenance | token games counted once; feature bytes reported separately |
| Eval | `move_batch_to_device` handles nested `metadata_targets` |
| Regression | full existing suite; old source-repo training config unchanged |
| Parity | reconstructed tokens equal source `packed` on a sampled shard |

## 11. Risks and mitigations

| Risk | Mitigation |
|---|---|
| Full optimized train split does not fit in RAM/disk | streaming by default; capped validation pool; combined `data_limit_gb` |
| Partial feature tree | require both markers; skip incomplete shards; `read_features=False` fallback |
| Mixing schema versions | explicit hash + codec validation; paths already versioned |
| Numba missing/compiling per worker | add to preflight; `cache=True`; one-time warmup |
| Hub rate limits / download stalls | bounded concurrency; marker-first listing; resume |
| Ray workers each download a full snapshot | prefer remote streaming or shared snapshot path |
| Evaluation breaks on nested metadata | `move_batch_to_device`; token-only evaluation ignores motifs |
| Double-counted provenance | optimized-only provenance implementation; never call legacy collector on the new root |
| Motif labels silently unused | document token-only vs motif-supervised modes; loss phase separate |

## 12. Rollout / commands

Once implemented, training on the completed 2023 shards can use remote
streaming:

```bash
uv run python -m src.run.train_masked_transformer \
  --optimized-repo patrickfrank1/chess-positions-with-features \
  --source-revision d6e84d428b85aa4fdb0d7febb8d006aeb5993cc6 \
  --motif-schema-hash ff4f1e76ad6e2864290814b5c0be733c6f80c4eef5e5fa0ba7d02eefd0d12d29 \
  --stream-shards --streaming \
  --steps 1000
```

Token-only mode (no feature reads) uses `--no-read-features` and omits the
schema hash.

For Ray training, the same fields are added to `configs/training.yaml`; the
job logs must print the optimized repo, source revision, schema hash, selected
shard count and validation-pool size so a checkpoint can be traced back to the
exact data version.

## 13. Open questions

1. Should `--read-features` default to `True` once the full 2023 feature tree
   exists, or stay explicit for reproducible runs?
2. Should validation use a local downloaded test snapshot (repeatable
   evaluation) or remote streaming (less disk, repeated refetches)?
3. Should `data_limit_gb` be interpreted as combined derived bytes (proposed)
   or as token-tree bytes only?
4. Do we want the motif head/loss in the same PR as the data integration, or a
   follow-up PR as proposed?
