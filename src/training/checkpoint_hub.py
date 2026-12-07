"""Upload training checkpoints plus metadata to a HuggingFace bucket.

Checkpoints are mutable artifacts (overwritten ``last.pt``, step-versioned
bests), so they go to an HF bucket — S3-like object storage via
``batch_bucket_files`` — rather than a git-backed repo. A ``.meta.json``
sidecar is written next to every checkpoint so each one is self-describing.
"""

from __future__ import annotations

import json
from pathlib import Path

import pyarrow.parquet as pq
from huggingface_hub import batch_bucket_files

from src.training.optimized_data import (
    OptimizedLayout,
    OptimizedShard,
    read_local_optimized_shards,
)


def collect_data_provenance(data_dir: Path) -> dict:
    """Describe the training data under ``data_dir``.

    Works uniformly for hub-downloaded snapshots and local directories:
    recursively finds ``*.parquet`` shards and reports per-shard path (relative
    to ``data_dir``), size in bytes, and game (row) count from parquet
    metadata — no data is read.
    """
    data_dir = Path(data_dir)
    shards = []
    total_bytes = 0
    total_games = 0
    for shard in sorted(data_dir.rglob("*.parquet")):
        rows = pq.ParquetFile(shard).metadata.num_rows
        size = shard.stat().st_size
        total_bytes += size
        total_games += rows
        shards.append(
            {
                "path": shard.relative_to(data_dir).as_posix(),
                "size": size,
                "games": rows,
            }
        )
    return {
        "shards": shards,
        "total_bytes": total_bytes,
        "total_games": total_games,
    }


def summarize_optimized_shards(shards: list[OptimizedShard]) -> dict:
    """Summarise remote optimized shard listings for checkpoint metadata."""
    return {
        "shards": [
            {
                "path": shard.relative_path,
                "token_bytes": shard.token_bytes,
                "feature_bytes": shard.feature_bytes,
                "games": None,
            }
            for shard in shards
        ],
        "total_token_bytes": sum(shard.token_bytes for shard in shards),
        "total_feature_bytes": sum(shard.feature_bytes for shard in shards),
        "total_bytes": sum(shard.total_bytes for shard in shards),
        "total_games": None,
    }


def collect_optimized_provenance(layout: OptimizedLayout) -> dict:
    """Describe one optimized split, counting token games exactly once.

    Token and feature bytes are reported separately so the checkpoint records
    both tree versions and the real footprint of the derived dataset.
    """
    shards = read_local_optimized_shards(
        layout.root,
        layout.source_revision,
        layout.split,
        motif_schema_hash=layout.motif_schema_hash,
        read_features=layout.read_features,
    )
    entries = []
    total_token_bytes = 0
    total_feature_bytes = 0
    total_games = 0
    for shard in shards:
        rows = pq.ParquetFile(layout.root / shard.token_path).metadata.num_rows
        total_token_bytes += shard.token_bytes
        total_feature_bytes += shard.feature_bytes
        total_games += rows
        entries.append(
            {
                "path": shard.relative_path,
                "token_bytes": shard.token_bytes,
                "feature_bytes": shard.feature_bytes,
                "games": rows,
            }
        )
    return {
        "split": layout.split,
        "source_revision": layout.source_revision,
        "motif_schema_hash": layout.motif_schema_hash,
        "read_features": layout.read_features,
        "shards": entries,
        "total_token_bytes": total_token_bytes,
        "total_feature_bytes": total_feature_bytes,
        "total_bytes": total_token_bytes + total_feature_bytes,
        "total_games": total_games,
    }


def build_metadata(
    training_config: dict,
    model_config: dict,
    n_params: int,
    step: int,
    best_val_loss: float,
    data_repo: str | None,
    data_limit_gb: float | None,
    train_provenance: dict,
    val_provenance: dict,
    git_commit: str | None,
    optimized: dict | None = None,
) -> dict:
    """Assemble the metadata payload accompanying a checkpoint."""
    return {
        "training": dict(training_config),
        "model": {**model_config, "n_params": n_params},
        "step": step,
        "best_val_loss": best_val_loss,
        "data": {
            "repo": data_repo,
            "limit_gb": data_limit_gb,
            "train": train_provenance,
            "val": val_provenance,
            "optimized": optimized,
        },
        "git_commit": git_commit,
    }


def upload_log(
    log_path: Path,
    bucket_id: str,
    prefix: str = "checkpoints",
    remote_name: str = "train.log",
) -> None:
    """Upload a training log file to a bucket.

    The log is a mutable artifact that is overwritten on every call, so the
    bucket copy always reflects the latest sync point.
    """
    batch_bucket_files(
        bucket_id,
        add=[(Path(log_path), f"{prefix}/{remote_name}")],
    )
    return


def upload_file(
    path: Path,
    bucket_id: str,
    remote_path: str,
) -> None:
    """Upload one artifact to a bucket under an explicit remote path."""
    batch_bucket_files(bucket_id, add=[(Path(path), remote_path)])
    return


def upload_checkpoint(
    checkpoint_path: Path,
    bucket_id: str,
    remote_name: str,
    metadata: dict,
    prefix: str = "checkpoints",
) -> None:
    """Upload a checkpoint file and its metadata sidecar to a bucket.

    Both files are committed together: ``{prefix}/{remote_name}.pt`` and
    ``{prefix}/{remote_name}.meta.json``.
    """
    encoded = json.dumps(metadata, indent=2, sort_keys=True).encode("utf-8")
    batch_bucket_files(
        bucket_id,
        add=[
            (Path(checkpoint_path), f"{prefix}/{remote_name}.pt"),
            (encoded, f"{prefix}/{remote_name}.meta.json"),
        ],
    )
    return
