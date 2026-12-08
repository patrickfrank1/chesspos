"""Write-side model for the optimized token + motif-feature dataset.

The source repository (``patrickfrank1/chess-positions``) stores one row per
game with a packed ``list<int16>`` stream. This module derives a new repository
with two row-aligned trees:

- ``tokens/<revision>/...`` — compact ``uint8`` packed streams plus metadata.
- ``features/<schema_hash>/<revision>/...`` — fixed-size 387-byte motif
  records plus duplicated metadata.

Each source shard becomes one merged Parquet file per tree (D4). Partial files
under ``_parts/`` are local resume artifacts only.
"""

from __future__ import annotations

import ctypes
import gc
import hashlib
import json
import logging
import os
import re
import shutil
import time
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from src.dataset.motif_features import (
    TOKEN_LAYOUT,
    MotifFeatureCodec,
    encode_tokens,
    split_content_positions,
)
from src.dataset.motifs import MotifSchema, extract_features_from_segment

SOURCE_COLUMNS = (
    "packed",
    "n_positions",
    "game_id",
    "white_elo",
    "black_elo",
    "result",
)

TOKEN_TABLE_SCHEMA = pa.schema(
    [
        pa.field("game_id", pa.uint64()),
        pa.field("n_positions", pa.uint16()),
        pa.field("tokens", pa.binary()),
        pa.field("white_elo", pa.int16()),
        pa.field("black_elo", pa.int16()),
        pa.field("result", pa.uint8()),
        pa.field("row_index", pa.uint32()),
    ]
)

FEATURE_TABLE_SCHEMA = pa.schema(
    [
        pa.field("game_id", pa.uint64()),
        pa.field("n_positions", pa.uint16()),
        pa.field("features", pa.binary()),
        pa.field("row_index", pa.uint32()),
        pa.field("white_elo", pa.int16()),
        pa.field("black_elo", pa.int16()),
        pa.field("result", pa.uint8()),
    ]
)

RESULT_TO_ID = {
    "1-0": 0,
    "0-1": 1,
    "1/2-1/2": 2,
    "": 3,
    "*": 3,
}
ID_TO_RESULT = {
    0: "1-0",
    1: "0-1",
    2: "1/2-1/2",
    3: "",
}

try:
    _LIBC = ctypes.CDLL("libc.so.6")
except OSError:  # pragma: no cover - non-glibc platforms
    _LIBC = None


def release_memory() -> None:
    """Return freed allocator memory to the OS after a large batch.

    Ray reuses a worker process for many chunk tasks. Arrow's mimalloc pool
    and the glibc arenas can retain freed tables, so worker RSS creeps up over
    hours until Ray's node-memory monitor kills the worker. Releasing unused
    allocator memory after every batch keeps worker RSS flat.
    """
    pa.default_memory_pool().release_unused()
    if _LIBC is not None and hasattr(_LIBC, "malloc_trim"):
        _LIBC.malloc_trim(0)
    gc.collect()
    return


DEFAULT_SOURCE_REPO = "patrickfrank1/chess-positions"
DEFAULT_OPTIMIZED_REPO = "patrickfrank1/chess-positions-with-features"
DEFAULT_SOURCE_REVISION = "d6e84d428b85aa4fdb0d7febb8d006aeb5993cc6"

TREES = ("tokens", "features")


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


@dataclass
class MotifEtlConfig:
    """Configuration for the optimized dataset ETL and pilot."""

    source_repo: str = DEFAULT_SOURCE_REPO
    source_revision: str = DEFAULT_SOURCE_REVISION
    optimized_repo: str = DEFAULT_OPTIMIZED_REPO
    splits: tuple[str, ...] = ("test",)
    shard_prefixes: tuple[str, ...] = ()
    schema_hash: str = field(default_factory=lambda: MotifSchema.default().hash)
    games_per_batch: int = 2000
    concurrency: int = 8
    chunks_per_shard: int = 1
    task_memory_bytes: int = 1_000_000_000
    max_retries: int = 2
    zstd_level: int = 9
    upload: bool = True
    # "per_shard" uploads each shard's four files as it finishes (durable,
    # resumable default). "per_run" stages them on disk and has the driver
    # create a single Hub commit at the end; use it only for rare one-offs.
    upload_mode: str = "per_shard"
    use_ray: bool = True
    cache_dir: str = "data/motif-etl/cache"
    work_dir: str = "data/motif-etl/work"
    output_dir: str = "data/motif-etl/output"
    manifest_path: str = "data/motif_feature_manifest.json"
    max_positions: int | None = None
    max_shards: int | None = None
    pilot_shard: str | None = None
    token_layout: str = TOKEN_LAYOUT

    def __post_init__(self) -> None:
        self.splits = tuple(self.splits)
        self.shard_prefixes = tuple(self.shard_prefixes)
        if not self.source_repo:
            raise ValueError("source_repo cannot be empty")
        if not self.source_revision:
            raise ValueError("source_revision cannot be empty")
        if not self.optimized_repo:
            raise ValueError("optimized_repo cannot be empty")
        if not self.splits or any(not split for split in self.splits):
            raise ValueError("splits must contain at least one non-empty split")
        if any(not prefix for prefix in self.shard_prefixes):
            raise ValueError("shard_prefixes must be non-empty strings")
        if self.games_per_batch <= 0:
            raise ValueError("games_per_batch must be positive")
        if self.concurrency <= 0:
            raise ValueError("concurrency must be positive")
        if self.chunks_per_shard < 1:
            raise ValueError("chunks_per_shard must be at least 1")
        if self.task_memory_bytes <= 0:
            raise ValueError("task_memory_bytes must be positive")
        if self.max_retries < 0:
            raise ValueError("max_retries cannot be negative")
        if not 1 <= self.zstd_level <= 22:
            raise ValueError("zstd_level must be between 1 and 22")
        if self.max_positions is not None and self.max_positions <= 0:
            raise ValueError("max_positions must be positive or None")
        if self.max_shards is not None and self.max_shards <= 0:
            raise ValueError("max_shards must be positive or None")
        if self.token_layout != TOKEN_LAYOUT:
            raise ValueError(
                f"unsupported token layout {self.token_layout!r}; "
                f"expected {TOKEN_LAYOUT!r}"
            )
        if self.upload_mode not in ("per_shard", "per_run"):
            raise ValueError(
                f"unsupported upload_mode {self.upload_mode!r}; "
                "expected 'per_shard' or 'per_run'"
            )
        return

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "MotifEtlConfig":
        """Build a config from a YAML/JSON mapping."""
        values = dict(data)
        if "splits" in values:
            values["splits"] = tuple(values["splits"])
        if "shard_prefixes" in values:
            values["shard_prefixes"] = tuple(values["shard_prefixes"])
        return cls(**values)


@dataclass(frozen=True)
class EncodedGame:
    """One source game encoded into both on-disk trees."""

    game_id: int
    n_positions: int
    tokens: bytes
    features: bytes
    white_elo: int
    black_elo: int
    result: int
    row_index: int


def result_to_id(value: str) -> int:
    """Map a PGN result string to the compact enum."""
    try:
        return RESULT_TO_ID[value]
    except KeyError as error:
        raise ValueError(f"unknown result value: {value!r}") from error


def game_id_to_int(value: str | int) -> int:
    """Parse a 16-hex game id into a ``uint64`` join key."""
    if isinstance(value, int):
        if not 0 <= value < 2**64:
            raise ValueError(f"game id out of uint64 range: {value}")
        return value
    if not isinstance(value, str) or len(value) != 16:
        raise ValueError(f"game id must be 16 hex characters: {value!r}")
    try:
        return int(value, 16)
    except ValueError as error:
        raise ValueError(f"game id must be 16 hex characters: {value!r}") from error


def int_to_game_id(value: int) -> str:
    """Render a ``uint64`` join key back to 16 lowercase hex characters."""
    if not 0 <= value < 2**64:
        raise ValueError(f"game id out of uint64 range: {value}")
    return f"{value:016x}"


def _compact_elo(value: Any, name: str) -> int:
    number = int(value)
    if not 0 <= number <= 32767:
        raise ValueError(f"{name} must be in [0, 32767], got {number}")
    return number


def encode_game(
    row: Mapping[str, Any],
    codec: MotifFeatureCodec,
    row_index: int,
    *,
    include_features: bool = True,
) -> EncodedGame:
    """Validate one source row and encode both on-disk representations."""
    packed = np.asarray(row["packed"], dtype=np.int16)
    n_positions = int(row["n_positions"])
    if n_positions < 0 or n_positions > 65535:
        raise ValueError(f"n_positions must fit uint16, got {n_positions}")
    if not 0 <= row_index < 2**32:
        raise ValueError(f"row_index must fit uint32, got {row_index}")
    token_blob = encode_tokens(packed, n_positions)
    feature_blob = b""
    if include_features:
        segments = split_content_positions(packed)
        if len(segments) != n_positions:
            raise ValueError(
                f"n_positions/segment mismatch: {n_positions} != {len(segments)}"
            )
        feature_blob = b"".join(
            codec.encode(extract_features_from_segment(segment, codec.schema))
            for segment in segments
        )
    return EncodedGame(
        game_id=game_id_to_int(row["game_id"]),
        n_positions=n_positions,
        tokens=token_blob,
        features=feature_blob,
        white_elo=_compact_elo(row["white_elo"], "white_elo"),
        black_elo=_compact_elo(row["black_elo"], "black_elo"),
        result=result_to_id(str(row["result"])),
        row_index=row_index,
    )


def token_table(games: Sequence[EncodedGame]) -> pa.Table:
    """Build the optimized token table from encoded games."""
    return pa.table(
        {
            "game_id": pa.array([game.game_id for game in games], pa.uint64()),
            "n_positions": pa.array([game.n_positions for game in games], pa.uint16()),
            "tokens": pa.array([game.tokens for game in games], pa.binary()),
            "white_elo": pa.array([game.white_elo for game in games], pa.int16()),
            "black_elo": pa.array([game.black_elo for game in games], pa.int16()),
            "result": pa.array([game.result for game in games], pa.uint8()),
            "row_index": pa.array([game.row_index for game in games], pa.uint32()),
        },
        schema=TOKEN_TABLE_SCHEMA,
    )


def feature_table(games: Sequence[EncodedGame]) -> pa.Table:
    """Build the motif-feature table from encoded games."""
    return pa.table(
        {
            "game_id": pa.array([game.game_id for game in games], pa.uint64()),
            "n_positions": pa.array([game.n_positions for game in games], pa.uint16()),
            "features": pa.array([game.features for game in games], pa.binary()),
            "row_index": pa.array([game.row_index for game in games], pa.uint32()),
            "white_elo": pa.array([game.white_elo for game in games], pa.int16()),
            "black_elo": pa.array([game.black_elo for game in games], pa.int16()),
            "result": pa.array([game.result for game in games], pa.uint8()),
        },
        schema=FEATURE_TABLE_SCHEMA,
    )


def _row_from_batch(batch: pa.RecordBatch | pa.Table, index: int) -> dict[str, Any]:
    return {column: batch.column(column)[index].as_py() for column in SOURCE_COLUMNS}


def build_tables(
    batch: pa.RecordBatch | pa.Table,
    codec: MotifFeatureCodec,
    start_row_index: int = 0,
    trees: Sequence[str] = TREES,
) -> tuple[pa.Table | None, pa.Table | None]:
    """Encode one source batch into the requested trees.

    Returns ``(token_table, feature_table)``; a tree that was not requested is
    returned as ``None``. Row indices continue from ``start_row_index``.
    """
    requested = set(trees)
    unknown = requested - set(TREES)
    if unknown:
        raise ValueError(f"unknown tree(s): {sorted(unknown)}")
    encoded = [
        encode_game(
            _row_from_batch(batch, index),
            codec,
            row_index=start_row_index + index,
            include_features="features" in requested,
        )
        for index in range(batch.num_rows)
    ]
    tokens = token_table(encoded) if "tokens" in requested else None
    features = feature_table(encoded) if "features" in requested else None
    return tokens, features


def token_path(source_revision: str, relative_path: str) -> str:
    """Repo path for a source-relative Parquet shard in the token tree."""
    relative = relative_path.lstrip("/")
    return f"tokens/{source_revision}/{relative}"


def feature_path(schema_hash: str, source_revision: str, relative_path: str) -> str:
    """Repo path for a source-relative Parquet shard in the feature tree."""
    relative = relative_path.lstrip("/")
    return f"features/{schema_hash}/{source_revision}/{relative}"


def marker_path(parquet_path: str | Path) -> str:
    """Return the ``complete.json`` marker path for a Parquet file."""
    path = str(parquet_path)
    if not path.endswith(".parquet"):
        raise ValueError(f"not a Parquet path: {path}")
    return path.removesuffix(".parquet") + ".complete.json"


def staged_output_paths(
    config: MotifEtlConfig,
    relative_path: str,
    trees: Sequence[str],
) -> list[tuple[Path, str]]:
    """Local staging paths paired with repo paths for one shard's trees.

    Used by ``upload_mode == "per_run"``: the shard task leaves the merged
    Parquet and marker files under ``config.work_dir``; the driver commits
    every shard in one go and then deletes the staged files.
    """
    work_root = Path(config.work_dir) / relative_path.removesuffix(".parquet")
    items: list[tuple[Path, str]] = []
    for tree in trees:
        if tree == "tokens":
            repo_path = token_path(config.source_revision, relative_path)
        elif tree == "features":
            repo_path = feature_path(
                config.schema_hash, config.source_revision, relative_path
            )
        else:
            raise ValueError(f"unknown tree: {tree!r}")
        output = work_root / repo_path
        items.append((output, repo_path))
        items.append((output.with_suffix(".complete.json"), marker_path(repo_path)))
    return items


def feature_path_from_token_path(token: str, schema_hash: str) -> str:
    """Derive the feature-tree path from a token-tree path."""
    path = token.lstrip("/")
    if not path.startswith("tokens/"):
        raise ValueError(f"not a token-tree path: {token}")
    parts = path.split("/")
    if len(parts) < 4:
        raise ValueError(f"token path is missing a revision/shard: {token}")
    revision = parts[1]
    relative = "/".join(parts[2:])
    return f"features/{schema_hash}/{revision}/{relative}"


def split_from_path(relative_path: str) -> str:
    """Return the split component of a source-relative shard path."""
    return relative_path.lstrip("/").split("/", 1)[0]


@dataclass(frozen=True)
class ShardPlan:
    """One source shard and its derived output paths."""

    path: str
    split: str
    token_path: str
    feature_path: str
    token_marker: str
    feature_marker: str


def plan_shards(
    shard_paths: Iterable[str | tuple[str, int]], config: MotifEtlConfig
) -> list[ShardPlan]:
    """Build one plan per source shard."""
    plans: list[ShardPlan] = []
    for entry in shard_paths:
        path = entry[0] if isinstance(entry, tuple) else entry
        split = split_from_path(path)
        if split not in config.splits:
            raise ValueError(
                f"shard {path!r} is outside configured splits {config.splits}"
            )
        tokens = token_path(config.source_revision, path)
        features = feature_path(config.schema_hash, config.source_revision, path)
        plans.append(
            ShardPlan(
                path=path,
                split=split,
                token_path=tokens,
                feature_path=features,
                token_marker=marker_path(tokens),
                feature_marker=marker_path(features),
            )
        )
    return plans


def chunk_manifest_path(
    config: MotifEtlConfig,
    relative_path: str,
    chunk_index: int,
    chunk_count: int,
) -> Path:
    """Path of one chunk's completion manifest under the shard's parts dir."""
    work_root = Path(config.work_dir) / relative_path.removesuffix(".parquet")
    return (
        work_root
        / "_parts"
        / "chunks"
        / f"chunk_{chunk_index:03d}_of_{chunk_count:03d}.json"
    )


def chunk_batch_range(
    num_rows: int,
    games_per_batch: int,
    chunk_index: int,
    chunk_count: int,
) -> tuple[int, int]:
    """Half-open batch range owned by one chunk of a source shard."""
    total_batches = (num_rows + games_per_batch - 1) // games_per_batch
    start = total_batches * chunk_index // chunk_count
    end = total_batches * (chunk_index + 1) // chunk_count
    return start, end


def _load_combined_parts(
    config: MotifEtlConfig,
    relative_path: str,
) -> dict[str, Any]:
    """Merge the legacy parts manifest with every completed chunk manifest."""
    parts_root = (
        Path(config.work_dir) / relative_path.removesuffix(".parquet") / "_parts"
    )
    combined = _load_parts_manifest(parts_root / "parts.json")
    combined.setdefault("parts", {})
    chunks_dir = parts_root / "chunks"
    if not chunks_dir.is_dir():
        return combined
    for path in sorted(chunks_dir.glob("*.json")):
        payload = _load_json(path)
        if payload is None:
            continue
        if payload.get("source_revision") != config.source_revision:
            continue
        if payload.get("schema_hash") != config.schema_hash:
            continue
        entries = payload.get("parts")
        if not isinstance(entries, dict):
            continue
        for key, entry in entries.items():
            combined["parts"].setdefault(str(key), entry)
    return combined


def chunk_is_complete(
    config: MotifEtlConfig,
    relative_path: str,
    chunk_index: int,
    chunk_count: int,
    trees: Sequence[str],
) -> bool:
    """Whether a chunk's manifest and part files are still valid."""
    payload = _load_json(
        chunk_manifest_path(config, relative_path, chunk_index, chunk_count)
    )
    if payload is None:
        return False
    if payload.get("chunk_index") != chunk_index:
        return False
    if payload.get("chunk_count") != chunk_count:
        return False
    if payload.get("source_revision") != config.source_revision:
        return False
    if payload.get("schema_hash") != config.schema_hash:
        return False
    manifest_trees = set(payload.get("trees", []))
    if not set(trees).issubset(manifest_trees):
        return False
    entries = payload.get("parts")
    if not isinstance(entries, dict):
        return True
    parts_root = (
        Path(config.work_dir) / relative_path.removesuffix(".parquet") / "_parts"
    )
    return all(
        _reusable_parts(parts_root, int(key), entry, trees)
        for key, entry in entries.items()
    )


def sha256_file(path: str | Path, chunk_size: int = 1 << 20) -> str:
    """Return the SHA-256 hex digest of a file."""
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        while True:
            chunk = handle.read(chunk_size)
            if not chunk:
                break
            digest.update(chunk)
    return digest.hexdigest()


def _metadata_bytes(metadata: Mapping[str, str] | None) -> dict[bytes, bytes]:
    if not metadata:
        return {}
    return {
        str(key).encode("utf-8"): str(value).encode("utf-8")
        for key, value in metadata.items()
    }


def write_parquet_part(
    table: pa.Table,
    path: str | Path,
    metadata: Mapping[str, str] | None = None,
    compression: str = "zstd",
    compression_level: int = 9,
) -> None:
    """Write one intermediate part with the final schema metadata."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    payload = table.replace_schema_metadata(_metadata_bytes(metadata))
    pq.write_table(
        payload,
        target,
        compression=compression,
        compression_level=compression_level,
    )
    return


def merge_parquet_parts(
    part_paths: Sequence[str | Path],
    output_path: str | Path,
    metadata: Mapping[str, str] | None = None,
    compression: str = "zstd",
    compression_level: int = 9,
) -> dict[str, Any]:
    """Merge parts in order into one Parquet file and return its digest."""
    if not part_paths:
        raise ValueError("cannot merge zero parts")
    target = Path(output_path)
    target.parent.mkdir(parents=True, exist_ok=True)
    first = pq.read_schema(part_paths[0])
    schema = first.with_metadata(_metadata_bytes(metadata))
    with pq.ParquetWriter(
        target,
        schema,
        compression=compression,
        compression_level=compression_level,
    ) as writer:
        for part in part_paths:
            writer.write_table(
                pq.read_table(part).replace_schema_metadata(_metadata_bytes(metadata)),
                row_group_size=None,
            )
    return {"sha256": sha256_file(target), "bytes": target.stat().st_size}


def complete_marker(
    *,
    tree: str,
    relative_path: str,
    rows: int,
    positions: int,
    size_bytes: int,
    sha256: str,
    source_revision: str,
    schema_hash: str | None = None,
    token_layout: str | None = None,
    max_positions: int | None = None,
    created_at: str | None = None,
) -> dict[str, Any]:
    """Build a per-tree completion marker."""
    marker: dict[str, Any] = {
        "tree": tree,
        "shard": relative_path,
        "rows": int(rows),
        "positions": int(positions),
        "bytes": int(size_bytes),
        "sha256": sha256,
        "source_revision": source_revision,
        "created_at": created_at or _utc_now(),
    }
    if max_positions is not None:
        marker["max_positions"] = int(max_positions)
    if tree == "tokens":
        marker["token_layout"] = token_layout or TOKEN_LAYOUT
    elif tree == "features":
        if schema_hash is None:
            raise ValueError("feature markers require schema_hash")
        marker["schema_hash"] = schema_hash
        marker["record_bytes"] = 387
        marker["numeric_dtype"] = "float32"
        marker["count_dtype"] = "uint8"
    else:
        raise ValueError(f"unknown tree: {tree!r}")
    return marker


def _tree_metadata(config: MotifEtlConfig, tree: str) -> dict[str, str]:
    if tree == "tokens":
        return {
            "source_revision": config.source_revision,
            "token_layout": config.token_layout,
            "segment_tokens": "67",
            "vocab": "52",
            "created_at": _utc_now(),
        }
    return {
        "schema_hash": config.schema_hash,
        "schema_version": "1",
        "source_repo": config.source_repo,
        "source_revision": config.source_revision,
        "record_bytes": "387",
        "numeric_dtype": "float32",
        "count_dtype": "uint8",
        "extractor": "motifs.extract_features_from_segment",
        "created_at": _utc_now(),
    }


def _load_json(path: str | Path) -> dict[str, Any] | None:
    try:
        with open(path, encoding="utf-8") as handle:
            payload = json.load(handle)
    except FileNotFoundError:
        return None
    if not isinstance(payload, dict):
        raise ValueError(f"expected a JSON object in {path}")
    return payload


def _write_json_atomic(path: str | Path, payload: Mapping[str, Any]) -> None:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    temporary = target.with_name(target.name + ".tmp")
    temporary.write_text(
        json.dumps(payload, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    os.replace(temporary, target)
    return


def read_manifest(path: str | Path, config: MotifEtlConfig) -> dict[str, Any]:
    """Load the local manifest, initialising it when absent."""
    payload = _load_json(path)
    if payload is None:
        return {
            "source_revision": config.source_revision,
            "schema_hash": config.schema_hash,
            "shards": {},
        }
    payload.setdefault("shards", {})
    return payload


def update_manifest(
    path: str | Path,
    config: MotifEtlConfig,
    shard: str,
    entry: Mapping[str, Any],
) -> None:
    """Insert or replace one shard entry in the local manifest."""
    payload = read_manifest(path, config)
    payload["source_revision"] = config.source_revision
    payload["schema_hash"] = config.schema_hash
    shards = payload.setdefault("shards", {})
    if not isinstance(shards, dict):
        raise ValueError(f"manifest {path} has a non-object shards field")
    shards[shard] = dict(entry)
    _write_json_atomic(path, payload)
    return


def staging_manifest_path(config: MotifEtlConfig) -> Path:
    """Path of the per-run staging manifest (``upload_mode == "per_run"``)."""
    return Path(config.work_dir) / "_per_run_staged.json"


def load_staging_manifest(config: MotifEtlConfig) -> dict[str, Path]:
    """Return repo path -> staged file from an earlier per-run invocation.

    Entries from a different source revision/schema or whose local file has
    since disappeared are ignored, so a stale manifest cannot block a run.
    """
    payload = _load_json(staging_manifest_path(config))
    if payload is None:
        return {}
    if payload.get("source_revision") != config.source_revision:
        return {}
    if payload.get("schema_hash") != config.schema_hash:
        return {}
    files = payload.get("files")
    if not isinstance(files, dict):
        return {}
    staged: dict[str, Path] = {}
    for repo_path, local in files.items():
        path = Path(str(local))
        if path.exists():
            staged[str(repo_path)] = path
    return staged


def write_staging_manifest(
    config: MotifEtlConfig,
    files: Mapping[str, str | Path],
) -> None:
    """Record repo path -> staged local file for a later single commit."""
    _write_json_atomic(
        staging_manifest_path(config),
        {
            "source_revision": config.source_revision,
            "schema_hash": config.schema_hash,
            "files": {repo_path: str(local) for repo_path, local in files.items()},
        },
    )
    return


def _local_marker(
    config: MotifEtlConfig, tree: str, relative: str
) -> dict[str, Any] | None:
    path = Path(config.output_dir) / marker_path(
        token_path(config.source_revision, relative)
        if tree == "tokens"
        else feature_path(config.schema_hash, config.source_revision, relative)
    )
    return _load_json(path)


def _marker_valid(
    marker: Mapping[str, Any] | None,
    tree: str,
    config: MotifEtlConfig,
) -> bool:
    if marker is None:
        return False
    if marker.get("tree") != tree:
        return False
    if marker.get("source_revision") != config.source_revision:
        return False
    if marker.get("max_positions") != config.max_positions:
        return False
    if tree == "tokens":
        return marker.get("token_layout") == config.token_layout
    return marker.get("schema_hash") == config.schema_hash


def _fetch_source(config: MotifEtlConfig, relative: str) -> Path:
    from src.training.hf_data import fetch_shard

    return fetch_shard(
        config.source_repo,
        relative,
        cache_dir=config.cache_dir,
        revision=config.source_revision,
    )


logger = logging.getLogger(__name__)


def retry_after_seconds(error: BaseException) -> float | None:
    """Seconds to wait before retrying a Hub rate-limit error.

    Returns ``None`` when the error is not a 429. The Hub usually reports the
    wait in the message rather than a ``Retry-After`` header, so both are
    checked.
    """
    response = getattr(error, "response", None)
    status = getattr(response, "status_code", None)
    if status != 429:
        return None
    headers = getattr(response, "headers", None) or {}
    for name in ("Retry-After", "retry-after"):
        value = headers.get(name)
        if value:
            try:
                return max(0.0, float(value))
            except (TypeError, ValueError):
                break
    text = str(error)
    match = re.search(r"retry in\s+(\d+)\s+minutes", text, re.IGNORECASE)
    if match:
        return float(match.group(1)) * 60.0
    match = re.search(r"retry in\s+(\d+)\s+seconds", text, re.IGNORECASE)
    if match:
        return float(match.group(1))
    return 60.0


def commit_hub_files(
    config: MotifEtlConfig,
    items: Sequence[tuple[str | Path, str]],
    *,
    max_attempts: int = 5,
    max_sleep_seconds: float = 1800.0,
    sleep=time.sleep,
) -> None:
    """Commit one or more files to the optimized repo in a single commit.

    Batching the token Parquet, token marker, feature Parquet and feature marker
    into one commit keeps the driver well below the Hub's commit rate limit.
    A 429 response is honoured by sleeping for the advertised window before
    retrying, instead of immediately re-submitting the task.
    """
    from huggingface_hub import CommitOperationAdd, HfApi

    if not items:
        return
    operations = [
        CommitOperationAdd(path_in_repo=repo_path, path_or_fileobj=str(local))
        for local, repo_path in items
    ]
    api = HfApi()
    for attempt in range(1, max_attempts + 1):
        try:
            api.create_commit(
                repo_id=config.optimized_repo,
                repo_type="dataset",
                operations=operations,
                commit_message=(
                    f"Add {len(operations)} optimized token/feature files "
                    f"({config.source_revision[:12]})"
                ),
            )
            return
        except Exception as error:  # noqa: BLE001 - inspect the HTTP status
            delay = retry_after_seconds(error)
            if delay is None or attempt == max_attempts:
                raise
            delay = min(delay, max_sleep_seconds)
            logger.warning(
                "Hub commit rate-limited; sleeping %.0fs (attempt %d/%d)",
                delay,
                attempt,
                max_attempts,
            )
            sleep(delay)
    return


def _load_parts_manifest(path: str | Path) -> dict[str, Any]:
    payload = _load_json(path)
    if payload is None:
        return {"parts": {}}
    parts = payload.get("parts")
    if not isinstance(parts, dict):
        return {"parts": {}}
    return payload


def _save_parts_manifest(path: str | Path, payload: Mapping[str, Any]) -> None:
    _write_json_atomic(path, payload)
    return


def _reusable_parts(
    parts_root: Path,
    batch_index: int,
    entry: Mapping[str, Any] | None,
    trees: Sequence[str],
) -> bool:
    if entry is None:
        return False
    rows = int(entry.get("rows", -1))
    for tree in trees:
        part = parts_root / tree / f"part_{batch_index:05d}.parquet"
        if not part.is_file():
            return False
        try:
            if pq.ParquetFile(part).metadata.num_rows != rows:
                return False
        except Exception:  # noqa: BLE001 - a corrupt part must be rebuilt
            return False
    return True


def _batch_position_limit(
    batch: pa.RecordBatch | pa.Table,
    positions_seen: int,
    max_positions: int | None,
    rows_seen: int,
) -> int:
    """How many leading rows of a batch fit under the pilot position cap."""
    if max_positions is None:
        return batch.num_rows
    counts = batch.column("n_positions").to_pylist()
    total = positions_seen
    take = 0
    for count in counts:
        if rows_seen + take > 0 and total + int(count) > max_positions:
            break
        total += int(count)
        take += 1
    return take


def process_source_shard(
    config: MotifEtlConfig,
    relative_path: str,
    *,
    source_path: str | Path | None = None,
    trees: Sequence[str] = TREES,
    upload_file=None,
    upload_files=None,
) -> dict[str, Any]:
    """Derive both optimized trees for one source shard.

    ``trees`` selects which trees to (re)build; the driver passes only the
    trees whose markers are missing. When ``config.upload`` is false the merged
    files and markers are written under ``config.output_dir`` instead.

    ``upload_files`` receives ``[(local, repo_path), ...]`` and is expected to
    commit the whole shard at once. ``upload_file`` is the legacy single-file
    hook kept for tests; when supplied it is called once per file.
    """
    requested = tuple(dict.fromkeys(trees))
    unknown = set(requested) - set(TREES)
    if unknown:
        raise ValueError(f"unknown tree(s): {sorted(unknown)}")

    if not config.upload:
        written = {
            tree: _marker_valid(
                _local_marker(config, tree, relative_path), tree, config
            )
            for tree in TREES
        }
        requested = tuple(tree for tree in requested if not written[tree])
        if not requested:
            existing = {
                tree: _local_marker(config, tree, relative_path) or {} for tree in TREES
            }
            entry = {
                "status": "complete",
                "rows": int(existing["tokens"].get("rows", 0)),
                "positions": int(existing["tokens"].get("positions", 0)),
                "token_bytes": int(existing["tokens"].get("bytes", 0)),
                "feature_bytes": int(existing["features"].get("bytes", 0)),
                "max_positions": config.max_positions,
                "updated_at": _utc_now(),
            }
            update_manifest(config.manifest_path, config, relative_path, entry)
            return {
                "shard": relative_path,
                "rows": entry["rows"],
                "positions": entry["positions"],
                "token_bytes": entry["token_bytes"],
                "feature_bytes": entry["feature_bytes"],
                "tokens_written": False,
                "features_written": False,
                "skipped": True,
                "max_positions": config.max_positions,
                "elapsed_seconds": 0.0,
                "ms_per_position": 0.0,
            }

    fetched = source_path is None
    local_source = (
        Path(source_path)
        if source_path is not None
        else _fetch_source(config, relative_path)
    )
    codec = MotifFeatureCodec(MotifSchema.default())
    if codec.schema_hash != config.schema_hash:
        raise ValueError(
            "configured schema_hash does not match MotifSchema.default(): "
            f"{config.schema_hash} != {codec.schema_hash}"
        )

    started = datetime.now(timezone.utc)
    work_root = Path(config.work_dir) / relative_path.removesuffix(".parquet")
    parts_root = work_root / "_parts"
    final_root = work_root if config.upload else Path(config.output_dir)
    parts: dict[str, list[Path]] = {tree: [] for tree in requested}
    rows = 0
    positions = 0
    parts_manifest_path = parts_root / "parts.json"
    reuse_parts = config.max_positions is None
    if reuse_parts:
        parts_manifest = _load_combined_parts(config, relative_path)
        parts_manifest["shard"] = relative_path
        parts_manifest["source_revision"] = config.source_revision
        parts_manifest.setdefault("parts", {})
    else:
        parts_manifest = {"parts": {}}

    parquet = pq.ParquetFile(local_source)
    for batch_index, batch in enumerate(
        parquet.iter_batches(
            batch_size=config.games_per_batch, columns=list(SOURCE_COLUMNS)
        )
    ):
        take = _batch_position_limit(batch, positions, config.max_positions, rows)
        if take == 0:
            break
        stopped_at_cap = config.max_positions is not None and take < batch.num_rows
        if take < batch.num_rows:
            batch = batch.slice(0, take)
        entry = parts_manifest["parts"].get(str(batch_index))
        if (
            reuse_parts
            and not stopped_at_cap
            and _reusable_parts(parts_root, batch_index, entry, requested)
        ):
            assert entry is not None
            rows += int(entry["rows"])
            positions += int(entry["positions"])
            for tree in requested:
                parts[tree].append(
                    parts_root / tree / f"part_{batch_index:05d}.parquet"
                )
            continue
        token_rows, feature_rows = build_tables(
            batch, codec, start_row_index=rows, trees=requested
        )
        for tree, table in (("tokens", token_rows), ("features", feature_rows)):
            if table is None:
                continue
            part = parts_root / tree / f"part_{batch_index:05d}.parquet"
            write_parquet_part(
                table,
                part,
                metadata=_tree_metadata(config, tree),
                compression_level=config.zstd_level,
            )
            parts[tree].append(part)
        batch_positions = sum(batch.column("n_positions").to_pylist())
        parts_manifest["parts"][str(batch_index)] = {
            "rows": batch.num_rows,
            "positions": batch_positions,
        }
        _save_parts_manifest(parts_manifest_path, parts_manifest)
        positions += batch_positions
        rows += batch.num_rows
        release_memory()
        if stopped_at_cap:
            break
        if config.max_positions is not None and positions >= config.max_positions:
            break

    if rows == 0:
        raise ValueError(f"source shard {relative_path} contains no games")

    markers: dict[str, dict[str, Any]] = {}
    outputs: dict[str, Path] = {}
    for tree in requested:
        if not parts[tree]:
            raise ValueError(f"no parts were written for tree {tree!r}")
        repo_path = (
            token_path(config.source_revision, relative_path)
            if tree == "tokens"
            else feature_path(config.schema_hash, config.source_revision, relative_path)
        )
        output = final_root / repo_path
        digest = merge_parquet_parts(
            parts[tree],
            output,
            metadata=_tree_metadata(config, tree),
            compression_level=config.zstd_level,
        )
        marker = complete_marker(
            tree=tree,
            relative_path=relative_path,
            rows=rows,
            positions=positions,
            size_bytes=int(digest["bytes"]),
            sha256=str(digest["sha256"]),
            source_revision=config.source_revision,
            schema_hash=config.schema_hash,
            token_layout=config.token_layout,
            max_positions=config.max_positions,
        )
        markers[tree] = marker
        outputs[tree] = output

    release_memory()

    if config.upload:
        local_markers = {
            tree: outputs[tree].with_suffix(".complete.json") for tree in requested
        }
        for tree, local_marker in local_markers.items():
            _write_json_atomic(local_marker, markers[tree])
        if config.upload_mode == "per_shard":
            files: list[tuple[Path, str]] = []
            for tree in requested:
                repo_path = (
                    token_path(config.source_revision, relative_path)
                    if tree == "tokens"
                    else feature_path(
                        config.schema_hash, config.source_revision, relative_path
                    )
                )
                files.append((outputs[tree], repo_path))
                files.append((local_markers[tree], marker_path(repo_path)))
            if upload_files is not None:
                upload_files(files)
            elif upload_file is not None:
                for local, path_in_repo in files:
                    upload_file(local, path_in_repo)
            else:
                commit_hub_files(config, files)
    else:
        for tree, marker in markers.items():
            repo_path = (
                token_path(config.source_revision, relative_path)
                if tree == "tokens"
                else feature_path(
                    config.schema_hash, config.source_revision, relative_path
                )
            )
            _write_json_atomic(Path(config.output_dir) / marker_path(repo_path), marker)

    elapsed = (datetime.now(timezone.utc) - started).total_seconds()
    previous = read_manifest(config.manifest_path, config)["shards"].get(
        relative_path, {}
    )
    token_bytes = (
        int(markers["tokens"]["bytes"])
        if "tokens" in markers
        else int(previous.get("token_bytes", 0))
    )
    feature_bytes = (
        int(markers["features"]["bytes"])
        if "features" in markers
        else int(previous.get("feature_bytes", 0))
    )
    entry = {
        "status": "complete",
        "rows": rows,
        "positions": positions,
        "token_bytes": token_bytes,
        "feature_bytes": feature_bytes,
        "max_positions": config.max_positions,
        "updated_at": _utc_now(),
    }
    update_manifest(config.manifest_path, config, relative_path, entry)

    shutil.rmtree(parts_root, ignore_errors=True)
    if config.upload and config.upload_mode == "per_shard":
        for output in outputs.values():
            output.unlink(missing_ok=True)
            output.with_suffix(".complete.json").unlink(missing_ok=True)
    if fetched:
        Path(local_source).unlink(missing_ok=True)

    return {
        "shard": relative_path,
        "rows": rows,
        "positions": positions,
        "token_bytes": entry["token_bytes"],
        "feature_bytes": entry["feature_bytes"],
        "tokens_written": "tokens" in requested,
        "features_written": "features" in requested,
        "skipped": False,
        "max_positions": config.max_positions,
        "elapsed_seconds": elapsed,
        "ms_per_position": (1000.0 * elapsed / positions if positions else 0.0),
    }


def process_source_chunk(
    config: MotifEtlConfig,
    relative_path: str,
    chunk_index: int,
    chunk_count: int,
    *,
    source_path: str | Path | None = None,
    trees: Sequence[str] = TREES,
) -> dict[str, Any]:
    """Process one batch range of a source shard and record its own manifest.

    Chunk tasks never merge or upload; ``process_source_shard`` runs afterwards,
    reuses every chunk's parts and writes the merged Parquet + marker. Each
    chunk writes only parts for its own batch range and its own manifest, so
    concurrent chunks for one shard cannot corrupt shared state.
    """
    if config.max_positions is not None:
        raise ValueError("chunked processing is not supported with max_positions")
    if chunk_count < 1 or not 0 <= chunk_index < chunk_count:
        raise ValueError(
            f"invalid chunk {chunk_index}/{chunk_count} for {relative_path}"
        )
    requested = tuple(dict.fromkeys(trees))
    unknown = set(requested) - set(TREES)
    if unknown:
        raise ValueError(f"unknown tree(s): {sorted(unknown)}")

    local_source = (
        Path(source_path)
        if source_path is not None
        else _fetch_source(config, relative_path)
    )
    codec = MotifFeatureCodec(MotifSchema.default())
    if codec.schema_hash != config.schema_hash:
        raise ValueError(
            "configured schema_hash does not match MotifSchema.default(): "
            f"{config.schema_hash} != {codec.schema_hash}"
        )

    parquet = pq.ParquetFile(local_source)
    start, end = chunk_batch_range(
        parquet.metadata.num_rows,
        config.games_per_batch,
        chunk_index,
        chunk_count,
    )
    parts_root = (
        Path(config.work_dir) / relative_path.removesuffix(".parquet") / "_parts"
    )
    combined = _load_combined_parts(config, relative_path)
    chunk_entries: dict[str, dict[str, int]] = {}
    row_index = start * config.games_per_batch
    rows = 0
    positions = 0
    for batch_index, batch in enumerate(
        parquet.iter_batches(
            batch_size=config.games_per_batch, columns=list(SOURCE_COLUMNS)
        )
    ):
        if batch_index < start:
            continue
        if batch_index >= end:
            break
        entry = combined["parts"].get(str(batch_index))
        if _reusable_parts(parts_root, batch_index, entry, requested):
            assert entry is not None
            rows += int(entry["rows"])
            positions += int(entry["positions"])
            row_index += int(entry["rows"])
            chunk_entries[str(batch_index)] = dict(entry)
            continue
        token_table, feature_table = build_tables(
            batch, codec, start_row_index=row_index, trees=requested
        )
        for tree, table in (("tokens", token_table), ("features", feature_table)):
            if table is None:
                continue
            part = parts_root / tree / f"part_{batch_index:05d}.parquet"
            write_parquet_part(
                table,
                part,
                metadata=_tree_metadata(config, tree),
                compression_level=config.zstd_level,
            )
        batch_positions = sum(batch.column("n_positions").to_pylist())
        chunk_entries[str(batch_index)] = {
            "rows": batch.num_rows,
            "positions": batch_positions,
        }
        rows += batch.num_rows
        positions += batch_positions
        row_index += batch.num_rows
        release_memory()

    _write_json_atomic(
        chunk_manifest_path(config, relative_path, chunk_index, chunk_count),
        {
            "chunk_index": chunk_index,
            "chunk_count": chunk_count,
            "batch_start": start,
            "batch_end": end,
            "rows": rows,
            "positions": positions,
            "source_revision": config.source_revision,
            "schema_hash": config.schema_hash,
            "trees": list(requested),
            "parts": chunk_entries,
        },
    )
    return {
        "shard": relative_path,
        "chunk_index": chunk_index,
        "chunk_count": chunk_count,
        "rows": rows,
        "positions": positions,
        "trees": list(requested),
    }
