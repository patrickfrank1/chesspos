"""Render and publish the README for the optimized dataset repository.

The repository has two independently versioned trees. The card explains the
layout and enumerates every token revision and feature schema/source version
currently present, so the repository is browsable without reverse-engineering
the directory names.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Any, Sequence


@dataclass(frozen=True)
class TokenVersion:
    """One ``tokens/<source_revision>/`` tree."""

    source_revision: str
    shards: int


@dataclass(frozen=True)
class FeatureVersion:
    """One ``features/<schema_hash>/<source_revision>/`` tree."""

    schema_hash: str
    source_revision: str
    shards: int


def _immediate_folders(api: Any, repo_id: str, path: str) -> list[str]:
    prefix = path.rstrip("/")
    folders: list[str] = []
    for entry in api.list_repo_tree(
        repo_id,
        path_in_repo=prefix,
        repo_type="dataset",
        recursive=False,
    ):
        relative = (
            entry.path[len(prefix) + 1 :]
            if entry.path.startswith(prefix)
            else entry.path
        )
        if not relative or "/" in relative:
            continue
        kind = getattr(entry, "type", None)
        is_directory = (
            kind == "directory"
            if kind is not None
            else entry.__class__.__name__ == "RepoFolder"
        )
        if is_directory:
            folders.append(entry.path)
    return sorted(folders)


def _parquet_count(api: Any, repo_id: str, path: str) -> int:
    return sum(
        1
        for entry in api.list_repo_tree(
            repo_id,
            path_in_repo=path,
            repo_type="dataset",
            recursive=True,
        )
        if entry.path.endswith(".parquet")
    )


def discover_versions(
    api: Any, repo_id: str
) -> tuple[list[TokenVersion], list[FeatureVersion]]:
    """List every token revision and feature version in the repository."""
    token_versions: list[TokenVersion] = []
    for path in _immediate_folders(api, repo_id, "tokens"):
        token_versions.append(
            TokenVersion(
                source_revision=path.rsplit("/", 1)[-1],
                shards=_parquet_count(api, repo_id, path),
            )
        )

    feature_versions: list[FeatureVersion] = []
    for schema_path in _immediate_folders(api, repo_id, "features"):
        schema_hash = schema_path.rsplit("/", 1)[-1]
        for revision_path in _immediate_folders(api, repo_id, schema_path):
            feature_versions.append(
                FeatureVersion(
                    schema_hash=schema_hash,
                    source_revision=revision_path.rsplit("/", 1)[-1],
                    shards=_parquet_count(api, repo_id, revision_path),
                )
            )
    token_versions.sort(key=lambda version: version.source_revision)
    feature_versions.sort(
        key=lambda version: (version.schema_hash, version.source_revision)
    )
    return token_versions, feature_versions


def _token_table(versions: Sequence[TokenVersion]) -> str:
    if not versions:
        return "_No token trees have been uploaded yet._\n"
    lines = [
        "| Source revision | Parquet shards | Path |",
        "|---|---:|---|",
    ]
    for version in versions:
        lines.append(
            f"| `{version.source_revision}` | {version.shards} | "
            f"`tokens/{version.source_revision}/` |"
        )
    return "\n".join(lines) + "\n"


def _feature_table(versions: Sequence[FeatureVersion]) -> str:
    if not versions:
        return "_No feature trees have been uploaded yet._\n"
    lines = [
        "| Schema hash | Source revision | Parquet shards | Path |",
        "|---|---|---:|---|",
    ]
    for version in versions:
        lines.append(
            f"| `{version.schema_hash}` | `{version.source_revision}` | "
            f"{version.shards} | "
            f"`features/{version.schema_hash}/{version.source_revision}/` |"
        )
    return "\n".join(lines) + "\n"


def render_dataset_card(
    *,
    optimized_repo: str,
    source_repo: str,
    source_revision: str,
    token_versions: Sequence[TokenVersion] = (),
    feature_versions: Sequence[FeatureVersion] = (),
    generated_at: str | None = None,
) -> str:
    """Render the README for the optimized dataset repository."""
    generated = generated_at or datetime.now(timezone.utc).isoformat()
    return f"""---
license: cc0-1.0
pretty_name: Chess positions with token and motif features
---

# {optimized_repo.split("/")[-1]}

Derived dataset for `{source_repo}`. It stores the same chess positions as the
source token repository together with the precomputed 426-channel motif
feature vector for every position.

The repository has two **row-aligned trees**. Both are joined by
`game_id`, `n_positions` and `row_index`; row order matches the source shard.

## Layout

```
tokens/<source_revision>/<split>/<source>/batch_NNNN.parquet
tokens/<source_revision>/<split>/<source>/batch_NNNN.complete.json

features/<schema_hash>/<source_revision>/<split>/<source>/batch_NNNN.parquet
features/<schema_hash>/<source_revision>/<split>/<source>/batch_NNNN.complete.json
```

- `<split>` is `train` or `test`.
- `<source>` mirrors the source archive/shard directory, e.g.
  `lichess_db_standard_rated_2023-01`.
- `<source_revision>` is the git revision of `{source_repo}`.
  The current pinned source is `{source_revision}`.
- `<schema_hash>` is the full SHA-256 of the motif schema
  (`MotifSchema.default().hash` in the chesspos codebase).

`tokens/` is schema-independent: changing the motif catalogue never
invalidates it. `features/` is versioned by schema; a new schema writes a new
tree and reuses the tokens. Only `.parquet` files are data; a sibling
`.complete.json` marker records rows, positions, bytes and SHA-256 for a
completed shard. Consumers should only read shards with a marker.

## Available versions

### Token trees

{_token_table(token_versions)}

### Feature trees

{_feature_table(feature_versions)}

Shard counts are the number of uploaded Parquet files per version; a version
may be a partial subset of a split while a run is in progress.

## Token schema (`uint8_packed_v1`)

One row per game. `tokens` is the `uint8` copy of the complete
`CLS + (segment + SEP) × n_positions` stream — the framing is kept, so the
model-facing sequence is backward compatible with the original
`list<int16>` repository.

| Column | Type | Meaning |
|---|---|---|
| `game_id` | `uint64` | 16-hex source game id |
| `n_positions` | `uint16` | number of positions/segments |
| `tokens` | `binary` | `1 + 68 × n_positions` bytes |
| `white_elo` | `int16` | 0 = missing |
| `black_elo` | `int16` | 0 = missing |
| `result` | `uint8` | 0=1-0, 1=0-1, 2=1/2-1/2, 3=missing |
| `row_index` | `uint32` | row index in the source shard |

## Feature schema

One row per game. `features` is `n_positions × 387` bytes of fixed-size
records, concatenated in position order. Each record is:

| Section | Channels | Encoding | Bytes |
|---|---:|---|---:|
| binary | 120 | bit-packed, MSB-first per byte | 15 |
| count | 273 | `uint8` | 273 |
| numeric | 22 | `float32` little-endian | 88 |
| categorical + ordinal | 11 | `uint8` class id | 11 |
| **total** | **426** | | **387** |

| Column | Type | Meaning |
|---|---|---|
| `game_id` | `uint64` | join key, same as the token tree |
| `n_positions` | `uint16` | must equal the token tree |
| `features` | `binary` | `n_positions × 387` bytes |
| `row_index` | `uint32` | must equal the token tree |
| `white_elo` | `int16` | duplicated for self-contained probes |
| `black_elo` | `int16` | duplicated |
| `result` | `uint8` | duplicated |

The full schema hash, record size, dtypes and extractor name are also stored
in every feature Parquet file's key/value metadata.

## Reading a window

The read path derives both paths from a source-relative shard path:

```python
token_path = f"tokens/{{source_revision}}/{{relative_shard}}"
feature_path = (
    f"features/{{motif_schema_hash}}/{{source_revision}}/{{relative_shard}}"
)
```

`decode_range` slices the requested `[start, start + n]` feature records
without decoding the whole game, and `decode_tokens` exposes the packed token
stream for the same positions.

## Provenance and regeneration

- Source: `{source_repo}` at `{source_revision}`.
- The repository is fully derived and regenerable from the source token
  repository; the source remains the source of truth.
- Generated by the chesspos optimized-dataset ETL.
- Card generated at `{generated}`.
"""


def publish_dataset_card(
    api: Any,
    repo_id: str,
    *,
    source_repo: str,
    source_revision: str,
) -> str:
    """Discover versions and upload ``README.md`` to the repository root."""
    token_versions, feature_versions = discover_versions(api, repo_id)
    card = render_dataset_card(
        optimized_repo=repo_id,
        source_repo=source_repo,
        source_revision=source_revision,
        token_versions=token_versions,
        feature_versions=feature_versions,
    )
    api.upload_file(
        path_or_fileobj=card.encode("utf-8"),
        path_in_repo="README.md",
        repo_id=repo_id,
        repo_type="dataset",
        commit_message="Update README dataset card",
    )
    return "README.md"
