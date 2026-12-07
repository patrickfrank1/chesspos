"""Discovery and download helpers for the optimized token + feature dataset.

The optimized repo stores two row-aligned trees:

- ``tokens/<source_revision>/<split>/...``
- ``features/<schema_hash>/<source_revision>/<split>/...``

This module is the single place that knows how those path components combine.
Training entry points, the streaming reader and validation use it so the two
trees are always listed and downloaded as pairs.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from src.dataset.optimized_dataset import (
    feature_path,
    marker_path,
    token_path,
)
from src.training.hf_data import list_repo_files, select_shard_subset, snapshot_download


@dataclass(frozen=True)
class OptimizedLayout:
    """One split of an optimized dataset rooted at a local snapshot."""

    root: Path
    split: str
    source_revision: str
    motif_schema_hash: str | None
    read_features: bool = True
    repo: str | None = None
    repo_revision: str | None = None

    @property
    def token_dir(self) -> Path:
        """Local directory holding the split's token shards."""
        return self.root / "tokens" / self.source_revision / self.split

    @property
    def feature_dir(self) -> Path | None:
        """Local directory holding the split's feature shards, if read."""
        if not self.read_features or self.motif_schema_hash is None:
            return None
        return (
            self.root
            / "features"
            / self.motif_schema_hash
            / self.source_revision
            / self.split
        )


@dataclass(frozen=True)
class OptimizedShard:
    """One token/feature shard pair, addressed by repo-relative paths."""

    relative_path: str
    token_path: str
    feature_path: str | None
    token_bytes: int
    feature_bytes: int

    @property
    def total_bytes(self) -> int:
        """Bytes charged against a download budget (token + feature)."""
        return self.token_bytes + self.feature_bytes


@dataclass(frozen=True)
class OptimizedSource:
    """Resolved train and validation layouts for one training run."""

    train: OptimizedLayout
    val: OptimizedLayout
    remote: bool


def _feature_path_for(
    source_revision: str, relative_path: str, motif_schema_hash: str | None
) -> str | None:
    if motif_schema_hash is None:
        return None
    return feature_path(motif_schema_hash, source_revision, relative_path)


def list_optimized_shards(
    repo_id: str,
    source_revision: str,
    split: str,
    *,
    motif_schema_hash: str | None = None,
    repo_revision: str | None = None,
    require_markers: bool = True,
) -> list[OptimizedShard]:
    """List token shards (and their feature partners) from the Hub.

    With ``motif_schema_hash`` set, only pairs where both trees are present are
    returned; when ``require_markers`` is true, both ``.complete.json`` markers
    must also exist. Partial shards are therefore never silently mixed into a
    run.
    """
    prefix = f"tokens/{source_revision}/{split}"
    files = list_repo_files(repo_id, prefix, revision=repo_revision)
    if motif_schema_hash is not None:
        feature_prefix = f"features/{motif_schema_hash}/{source_revision}/{split}"
        files.update(list_repo_files(repo_id, feature_prefix, revision=repo_revision))
    shards: list[OptimizedShard] = []
    for path in sorted(files):
        if not path.endswith(".parquet"):
            continue
        relative = path.split("/", 2)[-1]
        if relative == path:
            continue
        if require_markers and marker_path(path) not in files:
            continue
        feature = _feature_path_for(source_revision, relative, motif_schema_hash)
        feature_bytes = 0
        if feature is not None:
            if feature not in files:
                continue
            if require_markers and marker_path(feature) not in files:
                continue
            feature_bytes = files[feature]
        shards.append(
            OptimizedShard(
                relative_path=relative,
                token_path=path,
                feature_path=feature,
                token_bytes=files[path],
                feature_bytes=feature_bytes,
            )
        )
    return shards


def read_local_optimized_shards(
    root: Path | str,
    source_revision: str,
    split: str,
    *,
    motif_schema_hash: str | None = None,
    read_features: bool = True,
    require_markers: bool = True,
) -> list[OptimizedShard]:
    """List local token shards (and feature partners) for one split.

    The tree layout is validated identically to the remote listing: every
    selected shard has its Parquet file and, when required, its sibling
    completion marker.
    """
    root = Path(root)
    token_root = root / "tokens" / source_revision / split
    shards: list[OptimizedShard] = []
    for token in sorted(token_root.rglob("*.parquet")):
        relative = token.relative_to(root / "tokens" / source_revision).as_posix()
        token_repo_path = token_path(source_revision, relative)
        if require_markers and not (root / marker_path(token_repo_path)).is_file():
            continue
        schema_hash = motif_schema_hash if read_features else None
        feature_repo_path = _feature_path_for(source_revision, relative, schema_hash)
        feature_local: Path | None = None
        feature_bytes = 0
        if feature_repo_path is not None:
            feature_local = root / feature_repo_path
            if not feature_local.is_file():
                continue
            if (
                require_markers
                and not (root / marker_path(feature_repo_path)).is_file()
            ):
                continue
            feature_bytes = feature_local.stat().st_size
        shards.append(
            OptimizedShard(
                relative_path=relative,
                token_path=token_repo_path,
                feature_path=feature_repo_path,
                token_bytes=token.stat().st_size,
                feature_bytes=feature_bytes,
            )
        )
    return shards


def _selected_patterns(
    shards: list[OptimizedShard], *, require_markers: bool
) -> list[str]:
    patterns: list[str] = []
    for shard in shards:
        patterns.append(shard.token_path)
        if require_markers:
            patterns.append(marker_path(shard.token_path))
        if shard.feature_path is not None:
            patterns.append(shard.feature_path)
            if require_markers:
                patterns.append(marker_path(shard.feature_path))
    return patterns


def _prune_split(
    snapshot_root: Path,
    token_dir: str,
    feature_dir: str | None,
    allowed: set[str],
) -> None:
    for directory in (token_dir, feature_dir):
        if directory is None:
            continue
        base = snapshot_root / directory
        if not base.is_dir():
            continue
        for path in sorted(base.rglob("*")):
            if not path.is_file():
                continue
            if not (path.name.endswith(".parquet") or path.name.endswith(".json")):
                continue
            relative = path.relative_to(snapshot_root).as_posix()
            if relative not in allowed:
                path.unlink(missing_ok=True)
    return


def download_optimized_split(
    repo_id: str,
    source_revision: str,
    split: str,
    *,
    motif_schema_hash: str | None = None,
    repo_revision: str | None = None,
    cache_dir: str | None = None,
    max_bytes: int | None = None,
    log=None,
) -> tuple[Path, list[OptimizedShard]]:
    """Download token/feature pairs for one split.

    Returns the snapshot root and the selected shards. With ``max_bytes`` the
    budget covers the **combined** token + feature bytes of a shard pair, and
    shards are selected evenly across the split before downloading. Stale
    files from an earlier bounded download are pruned from both trees.
    """
    log = log or (lambda message: None)
    shards = list_optimized_shards(
        repo_id,
        source_revision,
        split,
        motif_schema_hash=motif_schema_hash,
        repo_revision=repo_revision,
    )
    if not shards:
        raise ValueError(
            f"no complete optimized shards under tokens/{source_revision}/{split} "
            f"in {repo_id}"
        )
    selected = shards
    if max_bytes is not None:
        total = sum(shard.total_bytes for shard in shards)
        log(
            f"downloading {repo_id} split={split}: {len(shards)} shard pairs, "
            f"{total / 1024**3:.2f} GiB total; budget "
            f"{max_bytes / 1024**3:.2f} GiB"
        )
        by_relative = {shard.relative_path: shard for shard in shards}
        keep = set(
            select_shard_subset(
                [(shard.relative_path, shard.total_bytes) for shard in shards],
                max_bytes,
            )
        )
        selected = [by_relative[relative] for relative in sorted(keep)]
        log(f"selected {len(selected)} of {len(shards)} shard pairs")
        allow_patterns = _selected_patterns(selected, require_markers=True)
    else:
        allow_patterns = _selected_patterns(shards, require_markers=True)
        log(f"downloading {repo_id} split={split} (unbounded) ...")

    snapshot = snapshot_download(
        repo_id=repo_id,
        repo_type="dataset",
        allow_patterns=allow_patterns,
        cache_dir=cache_dir,
        revision=repo_revision,
    )
    snapshot_root = Path(snapshot)
    if max_bytes is not None:
        feature_dir = (
            f"features/{motif_schema_hash}/{source_revision}/{split}"
            if motif_schema_hash is not None
            else None
        )
        _prune_split(
            snapshot_root,
            f"tokens/{source_revision}/{split}",
            feature_dir,
            set(allow_patterns),
        )
    log(f"downloaded {repo_id} split={split} to {snapshot_root}")
    return snapshot_root, selected


def resolve_optimized_source(
    *,
    optimized_repo: str | None,
    optimized_dir: str | None,
    source_revision: str | None,
    motif_schema_hash: str | None,
    read_features: bool,
    repo_revision: str | None = None,
    cache_dir: str | None = None,
    streaming: bool = True,
    max_bytes: int | None = None,
    log=None,
) -> OptimizedSource:
    """Resolve the train/val layouts, downloading only what is needed.

    Local directories are used as-is. A remote repo is streamed for training
    when ``streaming`` is true (only the validation split is downloaded);
    otherwise both splits are snapshot-downloaded.
    """
    if source_revision is None:
        raise ValueError("optimized mode requires a source_revision")
    if read_features and motif_schema_hash is None:
        raise ValueError("reading features requires a motif_schema_hash")

    schema_hash = motif_schema_hash if read_features else None
    if optimized_dir:
        if optimized_repo:
            raise ValueError("optimized_dir and optimized_repo are mutually exclusive")
        root = Path(optimized_dir)
        train = OptimizedLayout(
            root=root,
            split="train",
            source_revision=source_revision,
            motif_schema_hash=schema_hash,
            read_features=read_features,
            repo=optimized_repo,
            repo_revision=repo_revision,
        )
        val = OptimizedLayout(
            root=root,
            split="test",
            source_revision=source_revision,
            motif_schema_hash=schema_hash,
            read_features=read_features,
            repo=optimized_repo,
            repo_revision=repo_revision,
        )
        return OptimizedSource(train=train, val=val, remote=False)

    if not optimized_repo:
        raise ValueError("optimized mode requires optimized_repo or optimized_dir")

    if streaming:
        train = OptimizedLayout(
            root=Path(cache_dir or "data/hf-optimized"),
            split="train",
            source_revision=source_revision,
            motif_schema_hash=schema_hash,
            read_features=read_features,
            repo=optimized_repo,
            repo_revision=repo_revision,
        )
        val_root, _ = download_optimized_split(
            optimized_repo,
            source_revision,
            "test",
            motif_schema_hash=schema_hash,
            repo_revision=repo_revision,
            cache_dir=cache_dir,
            log=log,
        )
        val = OptimizedLayout(
            root=val_root,
            split="test",
            source_revision=source_revision,
            motif_schema_hash=schema_hash,
            read_features=read_features,
            repo=optimized_repo,
            repo_revision=repo_revision,
        )
        return OptimizedSource(train=train, val=val, remote=True)

    train_root, _ = download_optimized_split(
        optimized_repo,
        source_revision,
        "train",
        motif_schema_hash=schema_hash,
        repo_revision=repo_revision,
        cache_dir=cache_dir,
        max_bytes=max_bytes,
        log=log,
    )
    val_root, _ = download_optimized_split(
        optimized_repo,
        source_revision,
        "test",
        motif_schema_hash=schema_hash,
        repo_revision=repo_revision,
        cache_dir=cache_dir,
        log=log,
    )
    train = OptimizedLayout(
        root=train_root,
        split="train",
        source_revision=source_revision,
        motif_schema_hash=schema_hash,
        read_features=read_features,
        repo=optimized_repo,
        repo_revision=repo_revision,
    )
    val = OptimizedLayout(
        root=val_root,
        split="test",
        source_revision=source_revision,
        motif_schema_hash=schema_hash,
        read_features=read_features,
        repo=optimized_repo,
        repo_revision=repo_revision,
    )
    return OptimizedSource(train=train, val=val, remote=False)
