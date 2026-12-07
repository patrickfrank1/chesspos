import json
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from bdd import given, then, when
from optimized_support import make_etl_config, make_source_corpus
from src.dataset.optimized_dataset import process_source_shard
from src.training import checkpoint_hub
from src.training.checkpoint_hub import (
    build_metadata,
    collect_data_provenance,
    collect_optimized_provenance,
    summarize_optimized_shards,
    upload_checkpoint,
)
from src.training.optimized_data import OptimizedLayout


@pytest.fixture
def uploads(monkeypatch):
    """Stub huggingface_hub.batch_bucket_files; records upload calls."""
    calls: list[dict] = []

    def fake_batch_bucket_files(bucket_id, add=None, remove=None, **kwargs):
        calls.append({"bucket_id": bucket_id, "add": list(add or [])})
        return calls[-1]

    monkeypatch.setattr(checkpoint_hub, "batch_bucket_files", fake_batch_bucket_files)
    return calls


@pytest.fixture
def checkpoint_file(tmp_path):
    path = tmp_path / "last.pt"
    path.write_bytes(b"checkpoint-bytes")
    return path


class TestUploadCheckpoint:
    def test_uploads_checkpoint_and_metadata(self, uploads, checkpoint_file):
        with given("a local checkpoint file and run metadata"):
            metadata = {"step": 100, "best_val_loss": 6.65}

        with when("the checkpoint is uploaded as last.pt"):
            upload_checkpoint(
                checkpoint_file,
                bucket_id="patrickfrank1/chesspos-checkpoints",
                remote_name="last",
                metadata=metadata,
            )

        with then("the .pt file and its .meta.json sidecar are uploaded together"):
            call = uploads[0]
            assert call["bucket_id"] == "patrickfrank1/chesspos-checkpoints"
            local, remote = call["add"][0]
            assert local == checkpoint_file
            assert remote == "checkpoints/last.pt"
            meta_source, meta_remote = call["add"][1]
            assert meta_remote == "checkpoints/last.meta.json"
            assert json.loads(meta_source) == metadata
        return

    def test_custom_prefix(self, uploads, checkpoint_file):
        with given("a checkpoint and a custom upload prefix"):
            pass

        with when("the checkpoint is uploaded with prefix runs/exp1"):
            upload_checkpoint(
                checkpoint_file,
                bucket_id="patrickfrank1/chesspos-checkpoints",
                remote_name="best_step2000",
                metadata={},
                prefix="runs/exp1",
            )

        with then("both files land under the custom prefix"):
            assert uploads[0]["add"][0][1] == "runs/exp1/best_step2000.pt"
            assert uploads[0]["add"][1][1] == "runs/exp1/best_step2000.meta.json"
        return

    def test_versioned_best_names_are_distinct(self, uploads, checkpoint_file):
        with given("two new best checkpoints at different steps"):
            pass

        with when("each is uploaded with its step-versioned name"):
            upload_checkpoint(
                checkpoint_file,
                bucket_id="b",
                remote_name="best_step1000",
                metadata={},
            )
            upload_checkpoint(
                checkpoint_file,
                bucket_id="b",
                remote_name="best_step2000",
                metadata={},
            )

        with then("neither upload overwrites the other"):
            remotes = {entry[1] for call in uploads for entry in call["add"]}
            assert remotes == {
                "checkpoints/best_step1000.pt",
                "checkpoints/best_step1000.meta.json",
                "checkpoints/best_step2000.pt",
                "checkpoints/best_step2000.meta.json",
            }
        return


def write_shard(directory: Path, archive: str, seeds: tuple[int, ...]):
    shard_dir = directory / archive
    shard_dir.mkdir(parents=True)
    table = pa.table(
        {
            "packed": pa.array(
                [[3, 4, 2, 5, 2, 6]] * len(seeds), type=pa.list_(pa.int64())
            )
        }
    )
    pq.write_table(table, shard_dir / "batch_0000.parquet")
    (shard_dir / "batch_0000.meta.json").touch()
    return


class TestCollectDataProvenance:
    def test_describes_nested_shards_and_ignores_sidecars(self, tmp_path):
        with given("a data directory with two nested shards and meta sidecars"):
            directory = tmp_path / "train"
            write_shard(directory, "arch_a", seeds=(1, 2))
            write_shard(directory, "arch_b", seeds=(3,))

        with when("the data provenance is collected"):
            provenance = collect_data_provenance(directory)

        with then("shards, sizes and game counts are reported, sidecars ignored"):
            assert provenance["total_games"] == 3
            assert provenance["total_bytes"] > 0
            assert [shard["path"] for shard in provenance["shards"]] == [
                "arch_a/batch_0000.parquet",
                "arch_b/batch_0000.parquet",
            ]
            assert all(shard["games"] > 0 for shard in provenance["shards"])
            assert [shard["games"] for shard in provenance["shards"]] == [2, 1]
            assert all(shard["size"] > 0 for shard in provenance["shards"])
        return

    def test_empty_directory(self, tmp_path):
        with given("an empty data directory"):
            directory = tmp_path / "train"
            directory.mkdir()

        with when("the data provenance is collected"):
            provenance = collect_data_provenance(directory)

        with then("the provenance is empty but well-formed"):
            assert provenance == {"shards": [], "total_bytes": 0, "total_games": 0}
        return


class TestBuildMetadata:
    def test_contains_training_model_and_data_sections(self, tmp_path):
        with given("a training run's configuration and data provenance"):
            data_dir = tmp_path / "train"
            write_shard(data_dir, "arch_a", seeds=(1,))
            provenance = collect_data_provenance(data_dir)
            val_provenance = collect_data_provenance(tmp_path)

        with when("the checkpoint metadata is built"):
            metadata = build_metadata(
                training_config={"steps": 100, "batch_size": 8},
                model_config={"d_model": 64},
                n_params=1234,
                step=100,
                best_val_loss=6.5,
                data_repo="patrickfrank1/chess-positions",
                data_limit_gb=10,
                train_provenance=provenance,
                val_provenance=val_provenance,
                git_commit=None,
            )

        with then("training, model, step and data sections are all present"):
            assert metadata["training"] == {"steps": 100, "batch_size": 8}
            assert metadata["model"] == {"d_model": 64, "n_params": 1234}
            assert metadata["step"] == 100
            assert metadata["best_val_loss"] == 6.5
            assert metadata["data"]["repo"] == "patrickfrank1/chess-positions"
            assert metadata["data"]["limit_gb"] == 10
            assert metadata["data"]["train"] == provenance
            assert metadata["data"]["val"] == val_provenance
        return

    def test_metadata_is_json_serializable(self, tmp_path):
        with given("built metadata"):
            metadata = build_metadata(
                training_config={"steps": 100},
                model_config={"d_model": 64},
                n_params=1,
                step=100,
                best_val_loss=6.5,
                data_repo=None,
                data_limit_gb=None,
                train_provenance=collect_data_provenance(tmp_path),
                val_provenance=collect_data_provenance(tmp_path),
                git_commit="abc123",
            )

        with when("the metadata is serialized"):
            encoded = json.dumps(metadata, sort_keys=True)

        with then("it round-trips through JSON"):
            assert json.loads(encoded) == metadata
        return


class TestOptimizedProvenance:
    def test_token_games_are_counted_once(self, tmp_path):
        with given("an optimized root with one token/feature shard pair"):
            source_root = tmp_path / "source"
            games = make_source_corpus(source_root)
            etl = make_etl_config(tmp_path)
            process_source_shard(
                etl,
                "test/source_a/batch_0000.parquet",
                source_path=source_root / "test/source_a/batch_0000.parquet",
            )
            layout = OptimizedLayout(
                root=Path(etl.output_dir),
                split="test",
                source_revision=etl.source_revision,
                motif_schema_hash=etl.schema_hash,
                read_features=True,
            )

        with when("the optimized provenance is collected"):
            provenance = collect_optimized_provenance(layout)

        with then("token games are counted once and both trees are sized"):
            assert provenance["total_games"] == len(games)
            assert provenance["total_token_bytes"] > 0
            assert provenance["total_feature_bytes"] > 0
            assert provenance["total_bytes"] == (
                provenance["total_token_bytes"] + provenance["total_feature_bytes"]
            )
            assert provenance["shards"][0]["games"] == len(games)
            assert provenance["split"] == "test"
            assert provenance["source_revision"] == etl.source_revision
            assert provenance["motif_schema_hash"] == etl.schema_hash
        return

    def test_remote_summary_counts_bytes_not_games(self):
        with given("a remote shard listing"):
            from src.training.optimized_data import OptimizedShard

            shards = [
                OptimizedShard(
                    relative_path="train/a/batch_0000.parquet",
                    token_path="tokens/rev/train/a/batch_0000.parquet",
                    feature_path="features/hash/rev/train/a/batch_0000.parquet",
                    token_bytes=10,
                    feature_bytes=40,
                )
            ]

        with when("the listing is summarised"):
            summary = summarize_optimized_shards(shards)

        with then("combined bytes are reported without reading the shards"):
            assert summary["total_token_bytes"] == 10
            assert summary["total_feature_bytes"] == 40
            assert summary["total_bytes"] == 50
            assert summary["total_games"] is None
        return

    def test_metadata_includes_the_optimized_section(self, tmp_path):
        with given("built metadata with an optimized data section"):
            section = {
                "repo": "user/features",
                "source_revision": "rev",
                "motif_schema_hash": "hash",
            }

        with when("the checkpoint metadata is built"):
            metadata = build_metadata(
                training_config={"steps": 1},
                model_config={"d_model": 8},
                n_params=1,
                step=1,
                best_val_loss=1.0,
                data_repo=None,
                data_limit_gb=None,
                train_provenance={},
                val_provenance={},
                git_commit=None,
                optimized=section,
            )

        with then("the optimized section is stored under data"):
            assert metadata["data"]["optimized"] == section
        return

    def test_legacy_metadata_has_no_optimized_section(self, tmp_path):
        with given("built metadata without an optimized dataset"):
            pass

        with when("the checkpoint metadata is built"):
            metadata = build_metadata(
                training_config={"steps": 1},
                model_config={"d_model": 8},
                n_params=1,
                step=1,
                best_val_loss=1.0,
                data_repo="user/chesspos",
                data_limit_gb=None,
                train_provenance={},
                val_provenance={},
                git_commit=None,
            )

        with then("the optimized field is explicitly null"):
            assert metadata["data"]["optimized"] is None
        return


class TestUploadLog:
    def test_uploads_log_file(self, uploads, tmp_path):
        with given("a local training log file"):
            log_path = tmp_path / "train.log"
            log_path.write_text("step=1 loss=6.9\nstep=2 loss=6.8\n")

        with when("the log is uploaded"):
            checkpoint_hub.upload_log(
                log_path,
                bucket_id="patrickfrank1/chesspos-checkpoints",
                prefix="run_full_v2",
            )

        with then("the log is committed under the prefix as train.log"):
            call = uploads[0]
            assert call["bucket_id"] == "patrickfrank1/chesspos-checkpoints"
            local, remote = call["add"][0]
            assert local == log_path
            assert remote == "run_full_v2/train.log"
        return

    def test_custom_remote_name(self, uploads, tmp_path):
        with given("a log file and a custom remote name"):
            log_path = tmp_path / "worker0.log"
            log_path.write_text("rank=0 step=1\n")

        with when("the log is uploaded with that name"):
            checkpoint_hub.upload_log(
                log_path,
                bucket_id="patrickfrank1/chesspos-checkpoints",
                prefix="run_full_v2",
                remote_name="worker0.log",
            )

        with then("the file lands under the custom name"):
            _, remote = uploads[0]["add"][0]
            assert remote == "run_full_v2/worker0.log"
        return
