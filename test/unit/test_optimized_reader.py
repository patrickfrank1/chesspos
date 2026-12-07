"""Specification for the optimized read path (§7 of the ETL plan)."""

from __future__ import annotations

import itertools
import json
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
import torch

from bdd import given, then, when
from optimized_support import (
    make_etl_config,
    make_source_corpus,
)
import src.training.hf_data as hf_data
import src.training.optimized_data as optimized_data
from src.dataset.motif_features import MotifFeatureCodec
from src.dataset.motifs import MotifSchema, extract_features_from_segment
from src.dataset.optimized_dataset import (
    feature_path,
    marker_path,
    process_source_shard,
    token_path,
)
from src.dataset.token_stream import CLS, SEP
from src.training.window_dataset import (
    OptimizedGame,
    StreamingWindowDataset,
    WindowDataset,
    WindowDatasetConfig,
    collate_windows,
)

RELATIVE = "test/source_a/batch_0000.parquet"


@pytest.fixture
def optimized_root(tmp_path):
    """Run the local ETL for one fabricated source shard and return its root."""
    source_root = tmp_path / "source"
    games = make_source_corpus(source_root)
    etl = make_etl_config(tmp_path)
    process_source_shard(etl, RELATIVE, source_path=source_root / RELATIVE)
    return Path(etl.output_dir), games, etl


def make_config(root: Path, etl, **overrides) -> WindowDatasetConfig:
    defaults: dict[str, Any] = {
        "optimized_dir": str(root),
        "source_revision": etl.source_revision,
        "motif_schema_hash": etl.schema_hash,
        "remote_split": "test",
        "max_seq_len": 4096,
        "max_segments": 128,
        "p_single": 0.0,
        "p_few": 0.0,
        "seed": 7,
        "apply_masking": False,
    }
    defaults.update(overrides)
    return WindowDatasetConfig(**defaults)


def packed(segments) -> np.ndarray:
    tokens = [CLS]
    for segment in segments:
        tokens.extend(int(token) for token in segment)
        tokens.append(SEP)
    return np.asarray(tokens, dtype=np.int16)


class TestConfigValidation:
    def test_optimized_mode_requires_revision_and_schema_hash(self):
        with given("an optimized directory without version pins"):
            pass

        with when("the config is built"):
            pass

        with then("ValueError is raised"):
            with pytest.raises(ValueError):
                WindowDatasetConfig(optimized_dir="/tmp/does-not-matter")
            with pytest.raises(ValueError):
                WindowDatasetConfig(
                    optimized_dir="/tmp/does-not-matter",
                    source_revision="abc",
                )
            with pytest.raises(ValueError):
                WindowDatasetConfig(
                    optimized_repo="user/repo",
                    source_revision="abc",
                )
        return

    def test_repo_and_directory_are_mutually_exclusive(self):
        with given("both an optimized repo and a local directory"):
            pass

        with when("the config is built"):
            pass

        with then("ValueError is raised"):
            with pytest.raises(ValueError):
                WindowDatasetConfig(
                    optimized_dir="/tmp/x",
                    optimized_repo="user/repo",
                    source_revision="abc",
                    motif_schema_hash="hash",
                )
        return

    def test_legacy_mode_is_unchanged(self, tmp_path):
        with given("a config with no optimized source"):
            config = WindowDatasetConfig(data_dir=str(tmp_path))

        with when("the config is inspected"):
            pass

        with then("the optimized fields default to inactive"):
            assert config.optimized_repo is None
            assert config.optimized_dir == ""
            assert config.source_revision is None
            assert config.motif_schema_hash is None
        return


class TestEagerOptimizedDataset:
    def test_yields_motifs_and_metadata(self, optimized_root):
        with given("an optimized shard for three source games"):
            root, games, etl = optimized_root
            config = make_config(root, etl)
            codec = MotifFeatureCodec(MotifSchema.default())

        with when("the eager dataset is indexed"):
            dataset = WindowDataset(config)
            samples = [dataset[index] for index in range(len(dataset))]

        with then("every game yields a motif matrix and metadata"):
            assert len(dataset) == len(games)
            for sample, source in zip(samples, games):
                assert sample["motifs"].shape == (
                    source["n_positions"],
                    codec.schema.n_features,
                )
                assert sample["motifs"].dtype == np.float32
                assert sample["metadata"] == {
                    "result": 0 if source["result"] == "1-0" else 3,
                    "white_elo": source["white_elo"],
                    "black_elo": source["black_elo"],
                    "n_positions": source["n_positions"],
                }
                assert np.array_equal(sample["tokens"], packed(source["segments"]))
        return

    def test_motifs_match_the_reference_extractor(self, optimized_root):
        with given("an optimized shard and its reference labels"):
            root, games, etl = optimized_root
            codec = MotifFeatureCodec(MotifSchema.default())
            dataset = WindowDataset(make_config(root, etl))

        with when("a window is sampled"):
            sample = dataset[1]
            start = sample["start_index"]

        with then("the motif rows equal the extractor for those positions"):
            expected = np.stack(
                [
                    extract_features_from_segment(segment, codec.schema)
                    for segment in games[1]["segments"][
                        start : start + len(sample["motifs"])
                    ]
                ]
            )
            assert np.array_equal(sample["motifs"], expected)
        return

    def test_sliced_window_uses_the_start_index(self, optimized_root):
        with given("a config that forces single-position windows"):
            root, games, etl = optimized_root
            config = make_config(root, etl, p_single=1.0)
            dataset = WindowDataset(config)
            codec = MotifFeatureCodec(MotifSchema.default())

        with when("the second game is sampled"):
            sample = dataset[1]
            start = sample["start_index"]

        with then("exactly the feature record at start is decoded"):
            expected = extract_features_from_segment(
                games[1]["segments"][start], codec.schema
            )
            assert sample["motifs"].shape[0] == 1
            assert np.array_equal(sample["motifs"][0], expected)
        return

    def test_games_path_decodes_features_for_validation(self, optimized_root):
        with given("an optimized game supplied directly as validation data"):
            _, games, etl = optimized_root
            codec = MotifFeatureCodec(MotifSchema.default())
            source = games[0]
            blob = b"".join(
                codec.encode(extract_features_from_segment(segment, codec.schema))
                for segment in source["segments"]
            )
            game = OptimizedGame(
                segments=source["segments"],
                feature_blob=blob,
                metadata={
                    "result": 0,
                    "white_elo": source["white_elo"],
                    "black_elo": source["black_elo"],
                    "n_positions": source["n_positions"],
                },
            )
            config = WindowDatasetConfig(
                games=[game],
                motif_schema_hash=etl.schema_hash,
                max_seq_len=4096,
                max_segments=8,
                p_single=1.0,
                p_few=0.0,
                apply_masking=False,
                seed=0,
            )

        with when("the validation dataset is indexed"):
            dataset = WindowDataset(config)
            sample = dataset[0]

        with then("the motif matrix is decoded from the feature blob"):
            assert dataset.codec is not None
            assert sample["motifs"].shape == (1, codec.schema.n_features)
            assert np.array_equal(
                sample["motifs"][0],
                extract_features_from_segment(
                    source["segments"][sample["start_index"]], codec.schema
                ),
            )
        return


class TestStreamingOptimizedDataset:
    def test_epoch_yields_every_game_with_motifs(self, optimized_root):
        with given("an optimized local root"):
            root, games, etl = optimized_root
            dataset = StreamingWindowDataset(make_config(root, etl))

        with when("one epoch is consumed"):
            samples = []
            for sample in dataset:
                samples.append(sample)
                if len(samples) == len(dataset):
                    break

        with then("each game appears once with its motif matrix"):
            assert len(samples) == len(games)
            seen = {sample["tokens"].tobytes() for sample in samples}
            expected = {packed(source["segments"]).tobytes() for source in games}
            assert seen == expected
            for sample in samples:
                assert "motifs" in sample
                assert "metadata" in sample
        return

    def test_motifs_are_exact_for_every_streamed_window(self, optimized_root):
        with given("a streaming dataset with contiguous full-game windows"):
            root, games, etl = optimized_root
            codec = MotifFeatureCodec(MotifSchema.default())
            dataset = StreamingWindowDataset(make_config(root, etl))

        with when("every window is validated against the extractor"):
            mismatches = 0
            samples = []
            for sample in dataset:
                samples.append(sample)
                if len(samples) == len(dataset):
                    break

        with then("each window equals the reference extractor for its positions"):
            assert len(samples) == len(games)
            for sample, source in zip(samples, games):
                start = sample["start_index"]
                n = len(sample["motifs"])
                expected = np.stack(
                    [
                        extract_features_from_segment(segment, codec.schema)
                        for segment in source["segments"][start : start + n]
                    ]
                )
                if not np.array_equal(sample["motifs"], expected):
                    mismatches += 1
            assert mismatches == 0
        return

    def test_remote_mode_fetches_both_trees_and_deletes_them(
        self, optimized_root, monkeypatch, tmp_path
    ):
        with given("a remote optimized repo backed by the local output tree"):
            root, games, etl = optimized_root
            cache = tmp_path / "cache"
            fetched: list[str] = []
            deleted: list[str] = []

            def fake_list(repo_id, prefix, revision=None):
                return {
                    token_path(etl.source_revision, RELATIVE): 1,
                    marker_path(token_path(etl.source_revision, RELATIVE)): 1,
                    feature_path(etl.schema_hash, etl.source_revision, RELATIVE): 1,
                    marker_path(
                        feature_path(etl.schema_hash, etl.source_revision, RELATIVE)
                    ): 1,
                }

            def fake_fetch(repo_id, filename, cache_dir=None, revision=None):
                assert cache_dir is not None
                fetched.append(filename)
                target = Path(cache_dir) / filename
                target.parent.mkdir(parents=True, exist_ok=True)
                target.write_bytes((root / filename).read_bytes())
                return target

            def fake_delete(path):
                deleted.append(Path(path).name)
                Path(path).unlink(missing_ok=True)

            monkeypatch.setattr(optimized_data, "list_repo_files", fake_list)
            monkeypatch.setattr(hf_data, "fetch_shard", fake_fetch)
            monkeypatch.setattr(hf_data, "delete_shard", fake_delete)
            config = WindowDatasetConfig(
                optimized_repo="user/optimized",
                optimized_cache_dir=str(cache),
                source_revision=etl.source_revision,
                motif_schema_hash=etl.schema_hash,
                remote_split="test",
                max_seq_len=4096,
                max_segments=128,
                p_single=0.0,
                p_few=0.0,
                seed=7,
                apply_masking=False,
            )

        with when("one epoch is streamed"):
            dataset = StreamingWindowDataset(config)
            samples = list(itertools.islice(dataset, len(games)))

        with then("token and feature shards are fetched and cleaned up"):
            assert len(samples) == len(games)
            assert token_path(etl.source_revision, RELATIVE) in fetched
            assert (
                feature_path(etl.schema_hash, etl.source_revision, RELATIVE) in fetched
            )
            assert not list(cache.rglob("*.parquet"))
            assert len(deleted) == 2
        return


class TestCollate:
    def test_motif_targets_and_mask_are_padded(self, optimized_root):
        with given("two optimized windows with different segment counts"):
            root, games, etl = optimized_root
            dataset = WindowDataset(make_config(root, etl))
            samples = [dataset[0], dataset[1]]

        with when("the windows are collated"):
            batch = collate_windows(samples)

        with then("motif targets are padded and masked"):
            n_max = max(len(sample["motifs"]) for sample in samples)
            assert batch["motif_targets"].shape == (
                2,
                n_max,
                426,
            )
            assert batch["motif_targets"].dtype == torch.float32
            assert batch["motif_mask"].shape == (2, n_max)
            assert batch["motif_mask"].dtype == torch.bool
            for index, sample in enumerate(samples):
                n = len(sample["motifs"])
                assert batch["motif_mask"][index, :n].all()
                assert not batch["motif_mask"][index, n:].any()
                assert np.array_equal(
                    batch["motif_targets"][index, :n].numpy(),
                    sample["motifs"],
                )
                assert not batch["motif_targets"][index, n:].any()
            assert set(batch["metadata_targets"]) == {
                "result",
                "white_elo",
                "black_elo",
                "n_positions",
            }
            assert batch["metadata_targets"]["result"].shape == (2,)
            assert batch["metadata_targets"]["result"].dtype == torch.int64
        return

    def test_legacy_samples_do_not_gain_motif_keys(self, tmp_path):
        with given("a plain token-only sample"):
            from src.training.window_dataset import _pack

            sample = {
                "tokens": _pack([np.full(67, 4, dtype=np.int16)]),
                "targets": np.full(69, -100, dtype=np.int16),
                "weights": np.zeros(69, dtype=np.float32),
                "game_id": 0,
                "start_index": 0,
            }

        with when("it is collated"):
            batch = collate_windows([sample])

        with then("the old key set is preserved"):
            assert "tokens" in batch
            assert "motif_targets" not in batch
            assert "motif_mask" not in batch
            assert "metadata_targets" not in batch
        return


class TestValidation:
    def test_feature_row_count_mismatch_fails_loudly(self, optimized_root, tmp_path):
        with given("a feature shard with one row removed"):
            root, games, etl = optimized_root
            feature_file = root / feature_path(
                etl.schema_hash, etl.source_revision, RELATIVE
            )
            table = pq.read_table(feature_file)
            pq.write_table(table.slice(0, 2), feature_file)
            config = make_config(root, etl)

        with when("the streaming dataset is consumed"):
            dataset = StreamingWindowDataset(config)

            def consume():
                return [sample for sample in dataset]

        with then("ValueError is raised"):
            with pytest.raises(ValueError):
                consume()
        return

    def test_feature_blob_length_mismatch_fails_loudly(self, optimized_root):
        with given("a feature blob truncated by one byte"):
            root, games, etl = optimized_root
            feature_file = root / feature_path(
                etl.schema_hash, etl.source_revision, RELATIVE
            )
            table = pq.read_table(feature_file)
            blobs = table.column("features").to_pylist()
            blobs[0] = blobs[0][:-1]
            table = table.set_column(
                table.schema.get_field_index("features"),
                "features",
                pa.array(blobs, pa.binary()),
            )
            pq.write_table(table, feature_file)
            config = make_config(root, etl)

        with when("the streaming dataset is consumed"):
            dataset = StreamingWindowDataset(config)

            def consume():
                return [sample for sample in dataset]

        with then("ValueError is raised"):
            with pytest.raises(ValueError):
                consume()
        return

    def test_missing_schema_tree_fails_loudly(self, optimized_root):
        with given("a config pointing at a schema hash with no files"):
            root, games, etl = optimized_root
            config = make_config(root, etl, motif_schema_hash="deadbeef")

        with when("the dataset is created"):
            pass

        with then("the missing tree is reported"):
            with pytest.raises((FileNotFoundError, ValueError)):
                StreamingWindowDataset(config)
        return

    def test_manifest_is_valid_json(self, optimized_root):
        with given("the ETL that produced the optimized root"):
            root, games, etl = optimized_root

        with when("the manifest is read"):
            payload = json.loads(Path(etl.manifest_path).read_text())

        with then("the shard entry is complete"):
            entry = payload["shards"][RELATIVE]
            assert entry["status"] == "complete"
            assert entry["rows"] == len(games)
            assert entry["positions"] == sum(game["n_positions"] for game in games)
        return
