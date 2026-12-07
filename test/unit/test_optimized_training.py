"""Specification for training on the optimized token + feature dataset."""

from __future__ import annotations

import itertools
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import torch

from bdd import given, then, when
from optimized_support import make_etl_config, make_source_corpus
from src.dataset.optimized_dataset import process_source_shard
from src.training import hf_data
from src.training import window_dataset
from src.training.optimized_data import (
    OptimizedLayout,
    read_local_optimized_shards,
)
from src.training.window_dataset import (
    OptimizedGame,
    StreamingWindowDataset,
    WindowDataset,
    WindowDatasetConfig,
    collate_windows,
    game_segments,
    load_optimized_game_pool,
    move_batch_to_device,
    optimized_unigram_counts,
    remote_optimized_unigram_counts,
    unigram_counts,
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


def make_config(root: Path, etl, **overrides: Any) -> WindowDatasetConfig:
    defaults: dict[str, Any] = {
        "optimized_dir": str(root),
        "source_revision": etl.source_revision,
        "motif_schema_hash": etl.schema_hash,
        "remote_split": "test",
        "max_seq_len": 4096,
        "max_segments": 128,
        "p_single": 1.0,
        "p_few": 0.0,
        "seed": 7,
        "apply_masking": False,
    }
    defaults.update(overrides)
    return WindowDatasetConfig(**defaults)


def make_layout(root: Path, etl, **overrides: Any) -> OptimizedLayout:
    defaults: dict[str, Any] = {
        "root": root,
        "split": "test",
        "source_revision": etl.source_revision,
        "motif_schema_hash": etl.schema_hash,
        "read_features": True,
    }
    defaults.update(overrides)
    return OptimizedLayout(**defaults)


class TestReadFeaturesToggle:
    def test_token_only_streaming_has_no_motifs(self, optimized_root):
        with given("an optimized root read without features"):
            root, games, etl = optimized_root
            config = make_config(root, etl, read_features=False, motif_schema_hash=None)

        with when("one epoch is streamed"):
            dataset = StreamingWindowDataset(config)
            samples = list(itertools.islice(dataset, len(games)))

        with then("tokens are present but motif keys are absent"):
            assert len(samples) == len(games)
            for sample in samples:
                assert "tokens" in sample
                assert "motifs" not in sample
                assert "metadata" in sample
        return

    def test_token_only_eager_has_no_motifs(self, optimized_root):
        with given("an optimized root read without features"):
            root, games, etl = optimized_root
            config = make_config(root, etl, read_features=False, motif_schema_hash=None)

        with when("the eager dataset is indexed"):
            dataset = WindowDataset(config)
            samples = [dataset[index] for index in range(len(dataset))]

        with then("no motif matrices are produced"):
            assert len(samples) == len(games)
            assert all("motifs" not in sample for sample in samples)
        return


class TestValidationPool:
    def test_pool_is_capped(self, optimized_root):
        with given("an optimized validation layout with three games"):
            root, games, etl = optimized_root
            layout = make_layout(root, etl)

        with when("a two-game pool is loaded"):
            pool = load_optimized_game_pool(layout, 2)

        with then("only two games are retained"):
            assert len(pool) == 2
            assert all(isinstance(game, OptimizedGame) for game in pool)
        return

    def test_pool_preserves_feature_blobs(self, optimized_root):
        with given("an optimized validation layout"):
            root, games, etl = optimized_root
            layout = make_layout(root, etl)

        with when("the pool is loaded"):
            pool = load_optimized_game_pool(layout, 3)

        with then("each game carries its feature records and metadata"):
            for game, source in zip(pool, games):
                assert len(game.feature_blob) == (source["n_positions"] * 387)
                assert game.metadata["n_positions"] == source["n_positions"]
        return

    def test_token_only_pool_has_empty_feature_blobs(self, optimized_root):
        with given("an optimized validation layout read without features"):
            root, games, etl = optimized_root
            layout = make_layout(root, etl, read_features=False, motif_schema_hash=None)

        with when("the pool is loaded"):
            pool = load_optimized_game_pool(layout, 3)

        with then("the token tree still yields games"):
            assert len(pool) == 3
            assert all(game.feature_blob == b"" for game in pool)
        return

    def test_non_positive_cap_is_rejected(self, optimized_root):
        with given("an optimized validation layout"):
            root, games, etl = optimized_root
            layout = make_layout(root, etl)

        with when("a zero-game pool is requested"):
            with then("ValueError is raised"):
                with pytest.raises(ValueError):
                    load_optimized_game_pool(layout, 0)
        return


class TestEvalHelpers:
    def test_game_segments_normalizes_optimized_games(self, optimized_root):
        with given("an optimized game and a plain segment list"):
            root, games, etl = optimized_root
            layout = make_layout(root, etl)
            optimized = load_optimized_game_pool(layout, 1)[0]
            plain = games[0]["segments"]

        with when("both are normalized"):
            optimized_segments = game_segments(optimized)
            plain_segments = game_segments(plain)

        with then("their segments are returned unchanged"):
            assert optimized_segments == optimized.segments
            assert plain_segments == plain
        return

    def test_move_batch_to_device_recurses_into_metadata(self):
        with given("a collated batch with nested metadata targets"):
            batch = {
                "tokens": torch.zeros(2, 4, dtype=torch.int64),
                "metadata_targets": {
                    "result": torch.zeros(2, dtype=torch.int64),
                },
            }

        with when("the batch is moved to the CPU"):
            moved = move_batch_to_device(batch, torch.device("cpu"))

        with then("both the tensor and the nested dict are moved"):
            assert moved["tokens"].device.type == "cpu"
            assert moved["metadata_targets"]["result"].device.type == "cpu"
        return


class TestOptimizedUnigramCounts:
    def test_local_counts_match_the_reference(self, optimized_root):
        with given("a source corpus and its optimized token tree"):
            root, games, etl = optimized_root

        with when("counts are computed from both representations"):
            reference = unigram_counts([game["segments"] for game in games])
            counts = optimized_unigram_counts(
                root, etl.source_revision, split="test", read_features=False
            )

        with then("the histograms are identical"):
            assert np.array_equal(counts, reference)
        return

    def test_remote_counts_fetch_only_token_shards(
        self, optimized_root, monkeypatch, tmp_path
    ):
        with given("a remote optimized repo backed by the local output tree"):
            root, games, etl = optimized_root
            shards = read_local_optimized_shards(
                root,
                etl.source_revision,
                "test",
                motif_schema_hash=etl.schema_hash,
            )
            fetched: list[str] = []
            deleted: list[str] = []

            def fake_list(*args, **kwargs):
                return shards

            def fake_fetch(repo_id, filename, cache_dir=None, revision=None):
                fetched.append(filename)
                assert cache_dir is not None
                target = Path(cache_dir) / filename
                target.parent.mkdir(parents=True, exist_ok=True)
                target.write_bytes((root / filename).read_bytes())
                return target

            def fake_delete(path):
                deleted.append(Path(path).name)
                Path(path).unlink(missing_ok=True)

            monkeypatch.setattr(window_dataset, "list_optimized_shards", fake_list)
            monkeypatch.setattr(hf_data, "fetch_shard", fake_fetch)
            monkeypatch.setattr(hf_data, "delete_shard", fake_delete)

        with when("counts are computed from the remote token tree"):
            counts = remote_optimized_unigram_counts(
                "user/repo",
                etl.source_revision,
                split="test",
                motif_schema_hash=etl.schema_hash,
                read_features=True,
                cache_dir=str(tmp_path / "cache"),
            )

        with then("only token shards are fetched and the histogram matches"):
            reference = unigram_counts([game["segments"] for game in games])
            assert np.array_equal(counts, reference)
            assert fetched == [shards[0].token_path]
            assert deleted == [Path(shards[0].token_path).name]
        return


class TestCollateMotifTargets:
    def test_optimized_batch_carries_motif_targets(self, optimized_root):
        with given("two optimized windows"):
            root, games, etl = optimized_root
            dataset = WindowDataset(make_config(root, etl))
            samples = [dataset[0], dataset[1]]

        with when("the windows are collated"):
            batch = collate_windows(samples)

        with then("motif targets and metadata are available"):
            assert batch["motif_targets"].shape[-1] == 426
            assert batch["motif_mask"].dtype == torch.bool
            assert "metadata_targets" in batch
        return


class TestTrainingStep:
    def test_one_token_model_step_on_an_optimized_batch(self, optimized_root):
        with given("a tiny optimized corpus and a tiny token model"):
            from src.modeling.factory import build_model
            from src.modeling.transformer import TransformerConfig

            root, games, etl = optimized_root
            dataset = WindowDataset(make_config(root, etl, apply_masking=True))
            samples = [dataset[index] for index in range(len(dataset))]
            batch = move_batch_to_device(collate_windows(samples), torch.device("cpu"))
            model = build_model(
                TransformerConfig(
                    d_model=16,
                    n_heads=2,
                    n_layers=1,
                    d_ff=32,
                    dropout=0.0,
                    max_seq_len=128,
                    max_segments=8,
                )
            )

        with when("one forward/backward step runs"):
            output = model(
                batch["tokens"],
                batch["segment_ids"],
                padding_mask=batch["padding_mask"],
                targets=batch["targets"],
                weights=batch["weights"],
            )
            output["loss"].backward()

        with then("the loss is finite and the model receives gradients"):
            assert torch.isfinite(output["loss"])
            assert any(parameter.grad is not None for parameter in model.parameters())
        return
