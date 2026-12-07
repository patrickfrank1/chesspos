"""Specification for the optimized dataset discovery/download helpers."""

from __future__ import annotations

from pathlib import Path

import pytest

from bdd import given, then, when
from optimized_support import make_etl_config, make_source_corpus
from src.dataset.optimized_dataset import (
    feature_path,
    marker_path,
    process_source_shard,
    token_path,
)
from src.training import optimized_data
from src.training.optimized_data import (
    OptimizedShard,
    download_optimized_split,
    list_optimized_shards,
    read_local_optimized_shards,
    resolve_optimized_source,
)

RELATIVE = "test/source_a/batch_0000.parquet"
REV = "abc123"
SCHEMA = "schema-hash"


@pytest.fixture
def optimized_root(tmp_path):
    """Run the local ETL for one fabricated source shard and return its root."""
    source_root = tmp_path / "source"
    games = make_source_corpus(source_root)
    etl = make_etl_config(tmp_path)
    process_source_shard(etl, RELATIVE, source_path=source_root / RELATIVE)
    return Path(etl.output_dir), games, etl


def make_shard(relative: str, *, token_bytes=100, feature_bytes=400) -> OptimizedShard:
    return OptimizedShard(
        relative_path=relative,
        token_path=token_path(REV, relative),
        feature_path=feature_path(SCHEMA, REV, relative),
        token_bytes=token_bytes,
        feature_bytes=feature_bytes,
    )


def prefix_listing(files: dict[str, int]):
    """A fake repo listing that honours the requested path prefix."""

    def fake(repo_id, prefix, revision=None):
        return {path: size for path, size in files.items() if path.startswith(prefix)}

    return fake


class TestListOptimizedShards:
    def test_pairs_token_and_feature_files_with_markers(self, monkeypatch):
        with given("a repo listing with one complete token/feature pair"):
            relative = "train/a/batch_0000.parquet"
            files = {
                token_path(REV, relative): 100,
                marker_path(token_path(REV, relative)): 1,
                feature_path(SCHEMA, REV, relative): 400,
                marker_path(feature_path(SCHEMA, REV, relative)): 1,
            }
            monkeypatch.setattr(
                optimized_data, "list_repo_files", prefix_listing(files)
            )

        with when("the shards are listed"):
            shards = list_optimized_shards(
                "user/repo", REV, "train", motif_schema_hash=SCHEMA
            )

        with then("the pair is returned with combined bytes"):
            assert len(shards) == 1
            assert shards[0].relative_path == relative
            assert shards[0].token_bytes == 100
            assert shards[0].feature_bytes == 400
            assert shards[0].total_bytes == 500
        return

    def test_partial_feature_tree_is_skipped(self, monkeypatch):
        with given("a token shard whose feature partner is missing"):
            relative = "train/a/batch_0000.parquet"
            files = {
                token_path(REV, relative): 100,
                marker_path(token_path(REV, relative)): 1,
            }
            monkeypatch.setattr(
                optimized_data, "list_repo_files", prefix_listing(files)
            )

        with when("feature-aware shards are listed"):
            shards = list_optimized_shards(
                "user/repo", REV, "train", motif_schema_hash=SCHEMA
            )

        with then("the incomplete pair is not returned"):
            assert shards == []
        return

    def test_missing_marker_is_skipped(self, monkeypatch):
        with given("a token shard without its completion marker"):
            relative = "train/a/batch_0000.parquet"
            files = {token_path(REV, relative): 100}
            monkeypatch.setattr(
                optimized_data, "list_repo_files", prefix_listing(files)
            )

        with when("shards are listed with the marker requirement"):
            shards = list_optimized_shards("user/repo", REV, "train")

        with then("nothing is selected"):
            assert shards == []
        return

    def test_token_only_listing_ignores_features(self, monkeypatch):
        with given("a token shard with no feature tree"):
            relative = "train/a/batch_0000.parquet"
            files = {
                token_path(REV, relative): 100,
                marker_path(token_path(REV, relative)): 1,
            }
            monkeypatch.setattr(
                optimized_data, "list_repo_files", prefix_listing(files)
            )

        with when("shards are listed without a schema hash"):
            shards = list_optimized_shards("user/repo", REV, "train")

        with then("the token shard is returned without a feature path"):
            assert len(shards) == 1
            assert shards[0].feature_path is None
        return


class TestReadLocalOptimizedShards:
    def test_lists_complete_pairs(self, optimized_root):
        with given("an optimized root written by the ETL"):
            root, games, etl = optimized_root

        with when("the local shards are listed"):
            shards = read_local_optimized_shards(
                root, etl.source_revision, "test", motif_schema_hash=etl.schema_hash
            )

        with then("the token and feature files are paired"):
            assert [shard.relative_path for shard in shards] == [RELATIVE]
            assert shards[0].token_bytes > 0
            assert shards[0].feature_bytes > 0
            assert shards[0].total_bytes == (
                shards[0].token_bytes + shards[0].feature_bytes
            )
        return

    def test_token_only_listing_does_not_need_features(self, optimized_root):
        with given("an optimized root and a token-only request"):
            root, games, etl = optimized_root

        with when("the local shards are listed without features"):
            shards = read_local_optimized_shards(
                root,
                etl.source_revision,
                "test",
                motif_schema_hash=None,
                read_features=False,
            )

        with then("the token shard has no feature path"):
            assert len(shards) == 1
            assert shards[0].feature_path is None
            assert shards[0].feature_bytes == 0
        return


class TestDownloadOptimizedSplit:
    def test_unbounded_download_requests_both_trees(self, monkeypatch, tmp_path):
        with given("one complete shard pair on the Hub"):
            shard = make_shard("train/a/batch_0000.parquet")
            monkeypatch.setattr(
                optimized_data, "list_optimized_shards", lambda *a, **k: [shard]
            )
            calls: list[dict] = []

            def fake_snapshot_download(**kwargs):
                calls.append(kwargs)
                return str(tmp_path / "snapshot")

            monkeypatch.setattr(
                optimized_data, "snapshot_download", fake_snapshot_download
            )

        with when("the split is downloaded without a budget"):
            root, selected = download_optimized_split(
                "user/repo", REV, "train", motif_schema_hash=SCHEMA
            )

        with then("token and feature files plus markers are requested"):
            assert root == tmp_path / "snapshot"
            assert selected == [shard]
            assert shard.feature_path is not None
            assert set(calls[0]["allow_patterns"]) == {
                shard.token_path,
                marker_path(shard.token_path),
                shard.feature_path,
                marker_path(shard.feature_path),
            }
        return

    def test_bounded_download_charges_combined_bytes(self, monkeypatch, tmp_path):
        with given("three equal shard pairs and a budget for two"):
            shards = [
                make_shard(f"train/{name}/batch_0000.parquet")
                for name in ("a", "b", "c")
            ]
            monkeypatch.setattr(
                optimized_data, "list_optimized_shards", lambda *a, **k: shards
            )

            def fake_snapshot_download(**kwargs):
                for pattern in kwargs["allow_patterns"]:
                    target = tmp_path / "snapshot" / pattern
                    target.parent.mkdir(parents=True, exist_ok=True)
                    target.touch()
                return str(tmp_path / "snapshot")

            monkeypatch.setattr(
                optimized_data, "snapshot_download", fake_snapshot_download
            )

        with when("the split is downloaded with a two-pair budget"):
            _, selected = download_optimized_split(
                "user/repo",
                REV,
                "train",
                motif_schema_hash=SCHEMA,
                max_bytes=2 * 500,
            )

        with then("two complete pairs are selected"):
            assert [shard.relative_path for shard in selected] == [
                "train/a/batch_0000.parquet",
                "train/b/batch_0000.parquet",
            ]
        return

    def test_bounded_download_prunes_stale_pairs(self, monkeypatch, tmp_path):
        with given("a snapshot cache holding a third stale shard pair"):
            shards = [
                make_shard(f"train/{name}/batch_0000.parquet")
                for name in ("a", "b", "c")
            ]
            root = tmp_path / "snapshot"
            for shard in shards:
                assert shard.feature_path is not None
                for path in (
                    shard.token_path,
                    marker_path(shard.token_path),
                    shard.feature_path,
                    marker_path(shard.feature_path),
                ):
                    target = root / path
                    target.parent.mkdir(parents=True, exist_ok=True)
                    target.touch()
            monkeypatch.setattr(
                optimized_data, "list_optimized_shards", lambda *a, **k: shards
            )
            monkeypatch.setattr(
                optimized_data,
                "snapshot_download",
                lambda **kwargs: str(root),
            )

        with when("the split is downloaded with a two-pair budget"):
            download_optimized_split(
                "user/repo",
                REV,
                "train",
                motif_schema_hash=SCHEMA,
                max_bytes=2 * 500,
            )

        with then("the unselected pair is removed from both trees"):
            assert (root / shards[0].token_path).exists()
            assert (root / shards[1].feature_path).exists()
            assert not (root / shards[2].token_path).exists()
            assert not (root / shards[2].feature_path).exists()
        return

    def test_no_complete_shards_fails_loudly(self, monkeypatch):
        with given("a split with no complete pairs"):
            monkeypatch.setattr(
                optimized_data, "list_optimized_shards", lambda *a, **k: []
            )

        with when("the split is downloaded"):
            with pytest.raises(ValueError):
                download_optimized_split("user/repo", REV, "train")
        with then("the error is actionable"):
            pass
        return


class TestResolveOptimizedSource:
    def test_local_directory_uses_train_and_test_splits(self, tmp_path):
        with given("a local optimized root"):
            root = tmp_path / "optimized"
            root.mkdir()

        with when("the source is resolved"):
            source = resolve_optimized_source(
                optimized_repo=None,
                optimized_dir=str(root),
                source_revision=REV,
                motif_schema_hash=SCHEMA,
                read_features=True,
            )

        with then("train and val point at the same root with different splits"):
            assert source.remote is False
            assert source.train.split == "train"
            assert source.val.split == "test"
            assert source.train.root == root
            assert source.val.root == root
        return

    def test_streaming_remote_downloads_only_validation(self, monkeypatch, tmp_path):
        with given("a remote repo and streaming enabled"):
            calls: list[tuple] = []

            def fake_download(repo, revision, split, **kwargs):
                calls.append((repo, revision, split))
                root = tmp_path / split
                root.mkdir(parents=True, exist_ok=True)
                return root, []

            monkeypatch.setattr(
                optimized_data, "download_optimized_split", fake_download
            )

        with when("the source is resolved"):
            source = resolve_optimized_source(
                optimized_repo="user/repo",
                optimized_dir=None,
                source_revision=REV,
                motif_schema_hash=SCHEMA,
                read_features=True,
                streaming=True,
                cache_dir=str(tmp_path / "cache"),
            )

        with then("only the test split is downloaded and train streams remotely"):
            assert calls == [("user/repo", REV, "test")]
            assert source.remote is True
            assert source.train.repo == "user/repo"
        return

    def test_non_streaming_remote_downloads_both_splits(self, monkeypatch, tmp_path):
        with given("a remote repo and streaming disabled"):
            calls: list[tuple] = []

            def fake_download(repo, revision, split, **kwargs):
                calls.append((split, kwargs.get("max_bytes")))
                root = tmp_path / split
                root.mkdir(parents=True, exist_ok=True)
                return root, []

            monkeypatch.setattr(
                optimized_data, "download_optimized_split", fake_download
            )

        with when("the source is resolved"):
            source = resolve_optimized_source(
                optimized_repo="user/repo",
                optimized_dir=None,
                source_revision=REV,
                motif_schema_hash=SCHEMA,
                read_features=True,
                streaming=False,
                cache_dir=str(tmp_path / "cache"),
                max_bytes=123,
            )

        with then("both splits are downloaded and train is bounded"):
            assert calls == [("train", 123), ("test", None)]
            assert source.remote is False
        return

    def test_features_require_a_schema_hash(self):
        with given("read_features enabled without a schema hash"):
            pass

        with when("the source is resolved"):
            with then("a ValueError is raised"):
                with pytest.raises(ValueError):
                    resolve_optimized_source(
                        optimized_repo="user/repo",
                        optimized_dir=None,
                        source_revision=REV,
                        motif_schema_hash=None,
                        read_features=True,
                    )
        return

    def test_source_revision_is_required(self):
        with given("no source revision"):
            pass

        with when("the source is resolved"):
            with then("a ValueError is raised"):
                with pytest.raises(ValueError):
                    resolve_optimized_source(
                        optimized_repo="user/repo",
                        optimized_dir=None,
                        source_revision=None,
                        motif_schema_hash=SCHEMA,
                        read_features=True,
                    )
        return
