"""Dataset card rendering for the optimized token + feature repository."""

from __future__ import annotations

from typing import Any

from bdd import given, then, when
from src.dataset.optimized_card import (
    FeatureVersion,
    TokenVersion,
    discover_versions,
    publish_dataset_card,
    render_dataset_card,
)


class FakeEntry:
    def __init__(self, path: str, kind: str = "file") -> None:
        self.path = path
        self.type = kind
        return


class FakeApi:
    def __init__(self, entries: list[FakeEntry]) -> None:
        self.entries = entries
        self.uploads: list[dict[str, Any]] = []
        return

    def list_repo_tree(self, repo_id, path_in_repo="", repo_type=None, recursive=False):
        prefix = path_in_repo.rstrip("/")
        for entry in self.entries:
            if prefix and not (
                entry.path == prefix or entry.path.startswith(prefix + "/")
            ):
                continue
            yield entry
        return

    def upload_file(self, **kwargs):
        self.uploads.append(kwargs)
        return


def repository_entries() -> list[FakeEntry]:
    return [
        FakeEntry("tokens", "directory"),
        FakeEntry("tokens/rev1", "directory"),
        FakeEntry("tokens/rev1/test/a/batch_0000.parquet"),
        FakeEntry("tokens/rev1/test/a/batch_0000.complete.json"),
        FakeEntry("tokens/rev1/test/a/batch_0001.parquet"),
        FakeEntry("features", "directory"),
        FakeEntry("features/hash1", "directory"),
        FakeEntry("features/hash1/rev1", "directory"),
        FakeEntry("features/hash1/rev1/test/a/batch_0000.parquet"),
        FakeEntry("features/hash1/rev1/test/a/batch_0000.complete.json"),
        FakeEntry("features/hash2", "directory"),
        FakeEntry("features/hash2/rev1", "directory"),
        FakeEntry("features/hash2/rev1/test/a/batch_0000.parquet"),
    ]


class TestDiscovery:
    def test_lists_every_token_and_feature_version(self):
        with given("a repo with one token revision and two feature schemas"):
            api = FakeApi(repository_entries())

        with when("the versions are discovered"):
            token_versions, feature_versions = discover_versions(api, "user/repo")

        with then("both trees are enumerated with shard counts"):
            assert token_versions == [TokenVersion("rev1", 2)]
            assert feature_versions == [
                FeatureVersion("hash1", "rev1", 1),
                FeatureVersion("hash2", "rev1", 1),
            ]
        return


class TestRendering:
    def test_card_documents_layout_and_all_versions(self):
        with given("known token and feature versions"):
            card = render_dataset_card(
                optimized_repo="user/repo",
                source_repo="patrickfrank1/chess-positions",
                source_revision="d6e84d42",
                token_versions=[TokenVersion("d6e84d42", 82)],
                feature_versions=[FeatureVersion("ff4f1e76", "d6e84d42", 82)],
            )

        with then("the card explains the structure and lists each version"):
            assert "tokens/<source_revision>" in card
            assert "features/<schema_hash>/<source_revision>" in card
            assert "## Available versions" in card
            assert "### Token trees" in card
            assert "### Feature trees" in card
            assert "d6e84d42" in card
            assert "ff4f1e76" in card
            assert "82" in card
            assert "uint8_packed_v1" in card
            assert "387" in card
            assert "complete.json" in card
        return

    def test_empty_repo_is_stated_explicitly(self):
        with given("no versions yet"):
            card = render_dataset_card(
                optimized_repo="user/repo",
                source_repo="source/repo",
                source_revision="abcdef",
            )

        with then("the tables say so instead of being blank"):
            assert "No token trees" in card
            assert "No feature trees" in card
        return


class TestPublish:
    def test_uploads_readme_to_the_repo_root(self):
        with given("a fake Hub API"):
            api = FakeApi(repository_entries())

        with when("the card is published"):
            path = publish_dataset_card(
                api,
                "user/repo",
                source_repo="source/repo",
                source_revision="rev1",
            )

        with then("README.md is uploaded with a commit message"):
            assert path == "README.md"
            assert api.uploads[0]["path_in_repo"] == "README.md"
            assert api.uploads[0]["repo_id"] == "user/repo"
            assert api.uploads[0]["repo_type"] == "dataset"
            assert "README" in api.uploads[0]["commit_message"]
        return
