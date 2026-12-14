"""Dataset lock, table tags/versions and the atomic manifest commit point."""

from __future__ import annotations

import dataclasses
import fcntl
from pathlib import Path
from typing import Mapping, Sequence

import lancedb

from src.search.manifest import BuildManifest, write_manifest

LOCK_NAME = ".ingest.lock"
MANIFEST_NAME = "manifest.json"


class DatasetLock:
    """A non-blocking, dataset-level advisory writer lock."""

    def __init__(self, root: str | Path) -> None:
        self.path = Path(root) / LOCK_NAME
        self._handle = None

    def __enter__(self) -> "DatasetLock":
        self.path.parent.mkdir(parents=True, exist_ok=True)
        handle = self.path.open("a+", encoding="utf-8")
        try:
            fcntl.flock(handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as error:
            handle.close()
            raise RuntimeError(
                f"another ingest holds the dataset lock at {self.path}"
            ) from error
        self._handle = handle
        return self

    def __exit__(self, exc_type, exc_value, traceback) -> bool:
        if self._handle is not None:
            fcntl.flock(self._handle.fileno(), fcntl.LOCK_UN)
            self._handle.close()
            self._handle = None
        return False


def table_versions(root: str | Path, table_names: Sequence[str]) -> dict[str, int]:
    """Return the current LanceDB version of each named table."""
    db = lancedb.connect(str(root))
    return {name: int(db.open_table(name).version) for name in table_names}


def tag_tables(root: str | Path, table_names: Sequence[str], tag: str) -> None:
    """Tag the current version of every table with the batch tag."""
    db = lancedb.connect(str(root))
    for name in table_names:
        table = db.open_table(name)
        table.tags.create(tag, int(table.version))
    return


def rollback_tables(root: str | Path, versions: Mapping[str, int]) -> None:
    """Restore every table to the recorded immutable version."""
    db = lancedb.connect(str(root))
    for name, version in versions.items():
        table = db.open_table(name)
        table.checkout(int(version))
        table.restore()
    return


def commit_batch(
    root: str | Path,
    manifest: BuildManifest,
    table_names: Sequence[str],
) -> BuildManifest:
    """Tag table versions and atomically write the new manifest."""
    versions = table_versions(root, table_names)
    tag = manifest.tag_name()
    tag_tables(root, table_names, tag)
    committed = dataclasses.replace(
        manifest,
        status="committed",
        table_versions=versions,
        tags={name: tag for name in table_names},
    )
    write_manifest(Path(root) / MANIFEST_NAME, committed)
    return committed
