"""BDD tests for the dataset lock, tags and commit/rollback path."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import lancedb
import pyarrow as pa
import pytest

from bdd import given, then, when
from src.search.commit import (
    DatasetLock,
    commit_batch,
    rollback_tables,
    table_versions,
)
from src.search.manifest import MANIFEST_VERSION, BuildManifest, read_manifest


def _manifest(**overrides) -> BuildManifest:
    values: dict[str, Any] = dict(
        build_id="2026-12-09T00:00:00Z",
        batch_id=3,
        created_at="2026-12-09T00:00:00Z",
        status="staged",
        checkpoint="models/checkpoint.pt",
        checkpoint_sha256="abc",
        checkpoint_step=16000,
        dim=64,
        dtype="int8",
        codec_version="affine-v1",
        scale_sha256="scale",
        low_sha256="low",
        embed_batch_size=2048,
        openings_revision="openings@1",
        book_revision="book@1",
        dedup_policy_version="v1",
        content_hash_algorithm="blake2b-128",
        source_pgns=(),
        games_seen=1,
        empty_games=0,
        games_accepted=1,
        duplicates_exact=0,
        duplicates_near=0,
        duplicates_ambiguous=0,
        positions=1,
        game_windows=0,
        table_versions={},
        tags={},
        lancedb_version="0.41.0",
        manifest_version=MANIFEST_VERSION,
    )
    values.update(overrides)
    return BuildManifest(**values)


def _db(root: Path) -> None:
    db = lancedb.connect(str(root))
    for name in ("games", "positions"):
        db.create_table(name, data=pa.table({"id": pa.array([1], pa.uint64())}))
    return


def test_commit_tags_versions_and_writes_the_manifest(tmp_path):
    with given("a small database with two tables"):
        root = tmp_path / "db"
        _db(root)
        manifest = _manifest()

    with when("the batch is committed"):
        committed = commit_batch(root, manifest, ["games", "positions"])

    with then("the manifest and tags describe the committed versions"):
        assert committed.status == "committed"
        assert committed.table_versions == {"games": 1, "positions": 1}
        assert committed.tags == {"games": "batch-3", "positions": "batch-3"}
        assert read_manifest(root / "manifest.json") == committed
        db = lancedb.connect(str(root))
        assert "batch-3" in db.open_table("games").tags.list()
    return


def test_table_versions_are_integers(tmp_path):
    with given("two database tables"):
        root = tmp_path / "db"
        _db(root)

    with when("their versions are read"):
        versions = table_versions(root, ["games", "positions"])

    with then("every version is a positive integer"):
        assert versions == {"games": 1, "positions": 1}
        assert all(isinstance(value, int) for value in versions.values())
    return


def test_rollback_restores_the_recorded_rows(tmp_path):
    with given("a table with one committed row"):
        root = tmp_path / "db"
        db = lancedb.connect(str(root))
        table = db.create_table(
            "games", data=pa.table({"id": pa.array([1], pa.uint64())})
        )
        versions = table_versions(root, ["games"])

    with when("a second row is appended and then rolled back"):
        table.add(pa.table({"id": pa.array([2], pa.uint64())}))
        assert table.count_rows() == 2
        rollback_tables(root, versions)
        restored = db.open_table("games")

    with then("only the committed row remains and the version is newest"):
        assert restored.count_rows() == 1
        assert restored.version > versions["games"]
    return


def test_dataset_lock_is_exclusive(tmp_path):
    with given("a held dataset lock"):
        root = tmp_path / "db"
        root.mkdir()

        with DatasetLock(root):
            with when("a second writer tries to acquire the lock"):
                with pytest.raises(RuntimeError, match="dataset lock"):
                    DatasetLock(root).__enter__()

    with then("the lock is reusable after release"):
        with DatasetLock(root):
            pass
    return
