from __future__ import annotations

import json
from dataclasses import asdict
from pathlib import Path
from typing import Any
from unittest.mock import patch

import chess
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
import torch

from bdd import given, then, when
from src.dataset.puzzle_variants import (
    EpochPlan,
    PuzzleRecord,
    PuzzleVariantDataset,
    collate_variants,
    load_puzzle_records,
    split_for_puzzle,
)
from src.dataset.token_stream import VOCAB_SIZE, TokenStreamEncoder, pack_stream
from src.evaluation.retrieval import BenchmarkConfig, build_benchmark
from src.modeling.autoencoder.config import AttentionAutoencoderConfig
from src.modeling.autoencoder.model import AttentionAutoencoderModel
from src.modeling.puzzle_classifier import (
    PoolingClassifier,
    PoolingClassifierConfig,
)
from src.modeling.transformer import MaskedStreamTransformer, TransformerConfig
from src.run.classify_position import classify_fen, load_classifier
from src.run.train_puzzle_classifier import (
    build_optimizer,
    build_validation_plan,
    load_parent_encoder,
    parse_args,
    train_epoch,
)
from src.modeling.puzzle_classifier import FrozenEncoderClassifier


def make_training_parquet(path: Path) -> None:
    encoder = TokenStreamEncoder()
    puzzle_ids = []
    packed = []
    labels = []
    for index in range(200):
        board = chess.Board()
        segments = []
        for uci in ("e2e4", "e7e5", "g1f3"):
            board.push_uci(uci)
            segments.append(encoder.encode(board))
        puzzle_ids.append(f"id-{index}")
        packed.append(pack_stream(segments).tolist())
        labels.append(index % 2)
    table = pa.table(
        {
            "puzzle_id": pa.array(puzzle_ids, type=pa.string()),
            "packed": pa.array(packed, type=pa.list_(pa.int16())),
            "sacrifice": pa.array(labels, type=pa.int8()),
        }
    )
    pq.write_table(table, path)
    return


def make_mate_parquet(path: Path) -> None:
    encoder = TokenStreamEncoder()
    puzzle_ids = []
    packed = []
    mate = []
    smothered = []
    for index in range(200):
        board = chess.Board()
        segments = []
        for uci in ("e2e4", "e7e5", "g1f3"):
            board.push_uci(uci)
            segments.append(encoder.encode(board))
        puzzle_ids.append(f"mate-{index}")
        packed.append(pack_stream(segments).tolist())
        mate.append(1 if index % 2 == 0 else 0)
        smothered.append(1 if index % 4 == 0 else 0)
    table = pa.table(
        {
            "puzzle_id": pa.array(puzzle_ids, type=pa.string()),
            "packed": pa.array(packed, type=pa.list_(pa.int16())),
            "mate": pa.array(mate, type=pa.int8()),
            "smotheredMate": pa.array(smothered, type=pa.int8()),
        }
    )
    pq.write_table(table, path)
    return


def tiny_config() -> TransformerConfig:
    return TransformerConfig(
        vocab_size=VOCAB_SIZE,
        d_model=1,
        n_heads=1,
        n_layers=1,
        d_ff=2,
        dropout=0.0,
        max_seq_len=512,
        max_segments=8,
    )


def save_encoder_checkpoint(path: Path) -> None:
    config = tiny_config()
    encoder = MaskedStreamTransformer(config)
    torch.save(
        {"model_config": asdict(config), "model_state": encoder.state_dict()},
        path,
    )
    return


def save_autoencoder_checkpoint(path: Path) -> None:
    config = AttentionAutoencoderConfig(
        vocab_size=VOCAB_SIZE,
        d_model=2,
        n_heads=1,
        n_layers=1,
        d_ff=4,
        dropout=0.0,
        max_seq_len=512,
        max_segments=8,
        latent_dim=4,
        n_decoder_layers=1,
    )
    encoder = AttentionAutoencoderModel(config)
    torch.save(
        {"model_config": asdict(config), "model_state": encoder.state_dict()},
        path,
    )
    return


def save_classifier_checkpoint(path: Path) -> None:
    config = tiny_config()
    encoder = MaskedStreamTransformer(config)
    head = PoolingClassifier(PoolingClassifierConfig(d_model=1))
    torch.save(
        {
            "encoder_config": asdict(config),
            "encoder_state": encoder.state_dict(),
            "head_config": asdict(head.config),
            "head_state": head.state_dict(),
        },
        path,
    )
    return


def make_record(puzzle_id: str, n_positions: int, label: int) -> PuzzleRecord:
    segments = [np.full(3, 10 + index, dtype=np.int16) for index in range(n_positions)]
    return PuzzleRecord(puzzle_id=puzzle_id, segments=segments, label=label)


class TestValidationPlan:
    def test_uses_every_single_position_with_the_sequence_label(self):
        with given("records with three and two positions"):
            records = [make_record("a", 3, 1), make_record("b", 2, 0)]

        with when("the validation plan is built"):
            plan = build_validation_plan(records)

        with then("each position appears once with its puzzle label"):
            assert len(plan) == 5
            assert plan.start.tolist() == [0, 1, 2, 0, 1]
            assert plan.end.tolist() == [0, 1, 2, 0, 1]
            assert plan.puzzle_index.tolist() == [0, 0, 0, 1, 1]
            assert plan.label.tolist() == [1, 1, 1, 0, 0]
        return


class TestLoadRecords:
    def test_loads_packed_sequences_and_theme_labels(self, tmp_path):
        with given("a parquet shard with packed sequences and a sacrifice column"):
            path = tmp_path / "part.parquet"
            make_training_parquet(path)

        with when("the records are loaded"):
            records = load_puzzle_records(tmp_path, "sacrifice")

        with then("each row becomes one labeled puzzle record"):
            assert len(records) == 200
            assert records[0].puzzle_id == "id-0"
            assert records[0].label == 0
            assert len(records[0].segments) == 3
        return

    def test_limit_stops_after_the_requested_number_of_records(self, tmp_path):
        with given("a parquet shard with 200 records"):
            path = tmp_path / "part.parquet"
            make_training_parquet(path)

        with when("the loader is limited to 7 records"):
            records = load_puzzle_records(tmp_path, "sacrifice", limit=7)

        with then("only the requested number is returned"):
            assert len(records) == 7
        return


class TestStepLogging:
    def test_train_epoch_logs_every_n_steps(self, capsys):
        with given("a tiny frozen-encoder model and a plan of eight samples"):
            encoder = MaskedStreamTransformer(tiny_config()).eval()
            head = PoolingClassifier(PoolingClassifierConfig(d_model=1))
            model = FrozenEncoderClassifier(encoder, head)
            records = [make_record(f"p-{i}", 2, i % 2) for i in range(8)]
            plan = EpochPlan(
                puzzle_index=np.arange(8, dtype=np.int32),
                start=np.zeros(8, dtype=np.int16),
                end=np.zeros(8, dtype=np.int16),
                label=np.array([i % 2 for i in range(8)], dtype=np.int8),
            )
            loader = torch.utils.data.DataLoader(
                PuzzleVariantDataset(records, plan),
                batch_size=2,
                collate_fn=collate_variants,
            )
            optimizer = torch.optim.AdamW(model.head.parameters(), lr=1e-3)

        with when("one epoch trains with log_every=2 on epoch 3"):
            train_epoch(
                model,
                loader,
                optimizer,
                torch.device("cpu"),
                pos_weight=None,
                epoch=3,
                log_every=2,
            )

        with then("a log line is printed every two steps with running loss"):
            output = capsys.readouterr().out
            assert output.count("epoch=3 step=") == 2
            assert "step=2/4" in output
            assert "step=4/4" in output
            assert "loss=" in output
        return

    def test_train_epoch_does_not_log_when_log_every_is_zero(self, capsys):
        with given("a tiny frozen-encoder model and a plan of four samples"):
            encoder = MaskedStreamTransformer(tiny_config()).eval()
            head = PoolingClassifier(PoolingClassifierConfig(d_model=1))
            model = FrozenEncoderClassifier(encoder, head)
            records = [make_record(f"p-{i}", 2, i % 2) for i in range(4)]
            plan = EpochPlan(
                puzzle_index=np.arange(4, dtype=np.int32),
                start=np.zeros(4, dtype=np.int16),
                end=np.zeros(4, dtype=np.int16),
                label=np.array([0, 1, 0, 1], dtype=np.int8),
            )
            loader = torch.utils.data.DataLoader(
                PuzzleVariantDataset(records, plan),
                batch_size=2,
                collate_fn=collate_variants,
            )
            optimizer = torch.optim.AdamW(model.head.parameters(), lr=1e-3)

        with when("one epoch trains with log_every=0"):
            train_epoch(
                model,
                loader,
                optimizer,
                torch.device("cpu"),
                pos_weight=None,
                epoch=1,
                log_every=0,
            )

        with then("no step log lines are printed"):
            assert capsys.readouterr().out == ""
        return


class TestFocalLossOptions:
    def test_parse_args_exposes_the_focal_settings(self):
        with given("command line flags selecting focal loss"):
            argv = [
                "train_puzzle_classifier.py",
                "--loss",
                "focal",
                "--focal-gamma",
                "2.5",
                "--focal-alpha",
                "0.75",
            ]

        with when("the arguments are parsed"):
            with patch("sys.argv", argv):
                args = parse_args()

        with then("the focal settings are available to the trainer"):
            assert args.loss == "focal"
            assert args.focal_gamma == 2.5
            assert args.focal_alpha == 0.75
        return

    def test_training_with_focal_loss_writes_a_classifier_checkpoint(self, tmp_path):
        with given("a tiny encoder, a small labeled shard and focal loss selected"):
            save_encoder_checkpoint(tmp_path / "encoder.pt")
            make_training_parquet(tmp_path / "part.parquet")
            argv = [
                "train_puzzle_classifier.py",
                "--data-dir",
                str(tmp_path),
                "--theme",
                "sacrifice",
                "--checkpoint",
                str(tmp_path / "encoder.pt"),
                "--output-dir",
                str(tmp_path / "out"),
                "--epochs",
                "1",
                "--batch-size",
                "8",
                "--num-workers",
                "0",
                "--device",
                "cpu",
                "--val-ratio",
                "0.2",
                "--loss",
                "focal",
                "--focal-gamma",
                "2.0",
                "--focal-alpha",
                "0.5",
            ]

        with when("the training entry point runs"):
            import src.run.train_puzzle_classifier as cli

            with patch("sys.argv", argv):
                exit_code = cli.main()

        with then("best.pt exists and loads as an inference classifier"):
            assert exit_code == 0
            checkpoint = tmp_path / "out" / "best.pt"
            assert checkpoint.exists()
            model = load_classifier(str(checkpoint), torch.device("cpu"))
            probability = classify_fen(model, chess.STARTING_FEN, torch.device("cpu"))
            assert 0.0 <= probability <= 1.0
        return

    def test_training_calibrates_focal_parameters_when_omitted(self, tmp_path, capsys):
        with given("focal loss selected without explicit gamma or alpha"):
            save_encoder_checkpoint(tmp_path / "encoder.pt")
            make_training_parquet(tmp_path / "part.parquet")
            argv = [
                "train_puzzle_classifier.py",
                "--data-dir",
                str(tmp_path),
                "--theme",
                "sacrifice",
                "--checkpoint",
                str(tmp_path / "encoder.pt"),
                "--output-dir",
                str(tmp_path / "out"),
                "--epochs",
                "1",
                "--batch-size",
                "8",
                "--num-workers",
                "0",
                "--device",
                "cpu",
                "--val-ratio",
                "0.2",
                "--loss",
                "focal",
            ]

        with when("the training entry point runs"):
            import src.run.train_puzzle_classifier as cli

            with patch("sys.argv", argv):
                exit_code = cli.main()

        with then("the calibrated parameters are reported and training succeeds"):
            assert exit_code == 0
            output = capsys.readouterr().out
            assert "loss=focal" in output
            assert "focal_gamma=" in output
            assert "focal_alpha=" in output
        return


class TestTrainingSmoke:
    def test_training_writes_a_loadable_classifier_checkpoint(self, tmp_path):
        with given("a tiny encoder, a small labeled shard and both data splits"):
            save_encoder_checkpoint(tmp_path / "encoder.pt")
            make_training_parquet(tmp_path / "part.parquet")
            ids = [f"id-{index}" for index in range(200)]
            assert any(split_for_puzzle(i, 0.2) == "train" for i in ids)
            assert any(split_for_puzzle(i, 0.2) == "val" for i in ids)
            argv = [
                "train_puzzle_classifier.py",
                "--data-dir",
                str(tmp_path),
                "--theme",
                "sacrifice",
                "--checkpoint",
                str(tmp_path / "encoder.pt"),
                "--output-dir",
                str(tmp_path / "out"),
                "--epochs",
                "1",
                "--batch-size",
                "8",
                "--num-workers",
                "0",
                "--device",
                "cpu",
                "--val-ratio",
                "0.2",
            ]

        with when("the training entry point runs"):
            import src.run.train_puzzle_classifier as cli

            with patch("sys.argv", argv):
                exit_code = cli.main()

        with then("best.pt exists and loads as an inference classifier"):
            assert exit_code == 0
            checkpoint = tmp_path / "out" / "best.pt"
            assert checkpoint.exists()
            model = load_classifier(str(checkpoint), torch.device("cpu"))
            probability = classify_fen(model, chess.STARTING_FEN, torch.device("cpu"))
            assert 0.0 <= probability <= 1.0
        return


class TestAutoencoderCheckpoint:
    def test_bottleneck_checkpoint_sizes_the_classifier_head(self, tmp_path):
        with given("a labeled shard and an autoencoder checkpoint"):
            save_autoencoder_checkpoint(tmp_path / "encoder.pt")
            make_training_parquet(tmp_path / "part.parquet")
            argv = [
                "train_puzzle_classifier.py",
                "--data-dir",
                str(tmp_path),
                "--theme",
                "sacrifice",
                "--checkpoint",
                str(tmp_path / "encoder.pt"),
                "--output-dir",
                str(tmp_path / "out"),
                "--epochs",
                "1",
                "--batch-size",
                "8",
                "--num-workers",
                "0",
                "--device",
                "cpu",
                "--val-ratio",
                "0.2",
            ]

        with when("the classifier CLI runs one epoch"):
            import src.run.train_puzzle_classifier as cli

            with patch("sys.argv", argv):
                exit_code = cli.main()

        with then("the head is sized to the bottleneck and the model loads"):
            assert exit_code == 0
            model = load_classifier(
                str(tmp_path / "out" / "best.pt"), torch.device("cpu")
            )
            assert model.head.config.d_model == 4
            probability = classify_fen(model, chess.STARTING_FEN, torch.device("cpu"))
            assert 0.0 <= probability <= 1.0
        return


class TestHeadHiddenDimOption:
    def test_defaults_to_a_two_layer_head(self):
        with given("no head hidden dimension on the command line"):
            argv = ["train_puzzle_classifier.py"]

        with when("the arguments are parsed"):
            with patch("sys.argv", argv):
                args = parse_args()

        with then("the head defaults to a two-layer width of 256"):
            assert args.head_hidden_dim == 256
        return

    def test_accepts_a_custom_hidden_dim(self):
        with given("an explicit head hidden dimension"):
            argv = ["train_puzzle_classifier.py", "--head-hidden-dim", "128"]

        with when("the arguments are parsed"):
            with patch("sys.argv", argv):
                args = parse_args()

        with then("the hidden width is available to the head config"):
            assert args.head_hidden_dim == 128
        return


class TestPoolingOption:
    def test_defaults_to_attention_pooling(self):
        with given("no pooling mode on the command line"):
            argv = ["train_puzzle_classifier.py"]

        with when("the arguments are parsed"):
            with patch("sys.argv", argv):
                args = parse_args()

        with then("the training run uses attention pooling"):
            assert args.pooling == "attention"
        return

    def test_accepts_mean_pooling_for_the_ablation(self):
        with given("an explicit mean pooling mode"):
            argv = ["train_puzzle_classifier.py", "--pooling", "mean"]

        with when("the arguments are parsed"):
            with patch("sys.argv", argv):
                args = parse_args()

        with then("the pooling mode is available to the head config"):
            assert args.pooling == "mean"
        return

    def test_defaults_to_the_native_embedding_recipe(self):
        with given("no feature recipe on the command line"):
            argv = ["train_puzzle_classifier.py"]

        with when("the arguments are parsed"):
            with patch("sys.argv", argv):
                args = parse_args()

        with then("the frozen encoder native embed is the default"):
            assert args.feature == "native"
        return

    def test_accepts_the_full_trunk_recipe_for_the_alternative(self):
        with given("an explicit full-trunk feature recipe"):
            argv = ["train_puzzle_classifier.py", "--feature", "full"]

        with when("the arguments are parsed"):
            with patch("sys.argv", argv):
                args = parse_args()

        with then("the alternative recipe is available to the classifier"):
            assert args.feature == "full"
        return

    def test_chance_abort_is_opt_in(self):
        with given("no chance guard and an explicit guard"):
            default_argv = ["train_puzzle_classifier.py"]
            guarded_argv = ["train_puzzle_classifier.py", "--abort-if-chance"]

        with when("the arguments are parsed"):
            with patch("sys.argv", default_argv):
                default = parse_args()
            with patch("sys.argv", guarded_argv):
                guarded = parse_args()

        with then("the guard is disabled by default"):
            assert default.abort_if_chance is False
            assert guarded.abort_if_chance is True
            assert guarded.chance_margin_z == 1.645
        return

    def test_defaults_to_no_autocast_and_accepts_bf16(self):
        with given("no autocast flag and an explicit bf16 flag"):
            default_argv = ["train_puzzle_classifier.py"]
            bf16_argv = ["train_puzzle_classifier.py", "--amp", "bf16"]

        with when("the arguments are parsed"):
            with patch("sys.argv", default_argv):
                default = parse_args()
            with patch("sys.argv", bf16_argv):
                bf16 = parse_args()

        with then("autocast is opt-in"):
            assert default.amp == "none"
            assert bf16.amp == "bf16"
        return


class TestFocalLossWiring:
    def test_main_passes_the_focal_config_to_train_epoch(self, tmp_path, monkeypatch):
        with given("a tiny labeled shard with focal loss selected"):
            save_encoder_checkpoint(tmp_path / "encoder.pt")
            make_training_parquet(tmp_path / "part.parquet")
            argv = [
                "train_puzzle_classifier.py",
                "--data-dir",
                str(tmp_path),
                "--theme",
                "sacrifice",
                "--checkpoint",
                str(tmp_path / "encoder.pt"),
                "--output-dir",
                str(tmp_path / "out"),
                "--epochs",
                "1",
                "--batch-size",
                "8",
                "--num-workers",
                "0",
                "--device",
                "cpu",
                "--val-ratio",
                "0.2",
                "--loss",
                "focal",
                "--focal-gamma",
                "2.0",
                "--focal-alpha",
                "0.75",
            ]
            import src.run.train_puzzle_classifier as cli

            captured: dict[str, Any] = {}
            original = cli.train_epoch

            def spy(*args, **kwargs):
                captured.update(kwargs)
                return original(*args, **kwargs)

            monkeypatch.setattr(cli, "train_epoch", spy)

        with when("the training entry point runs"):
            with patch("sys.argv", argv):
                exit_code = cli.main()

        with then("the configured focal loss reaches the training epoch"):
            assert exit_code == 0
            focal = captured.get("focal")
            assert focal is not None
            assert focal.gamma == 2.0
            assert focal.alpha == 0.75
        return


class TestRetrievalBenchmarkIntegration:
    def test_training_logs_retrieval_metrics_when_configured(self, tmp_path, capsys):
        with given("a tiny labeled shard and a benchmark built from it"):
            data_dir = tmp_path / "data"
            data_dir.mkdir()
            save_encoder_checkpoint(tmp_path / "encoder.pt")
            make_training_parquet(data_dir / "part.parquet")
            benchmark_dir = build_benchmark(
                BenchmarkConfig(
                    data_dir=str(data_dir),
                    output_dir=str(tmp_path / "bench"),
                    val_ratio=0.5,
                    max_positions=50,
                    max_queries=5,
                    cluster_themes=(),
                    seed=3,
                )
            )
            argv = [
                "train_puzzle_classifier.py",
                "--data-dir",
                str(data_dir),
                "--theme",
                "sacrifice",
                "--checkpoint",
                str(tmp_path / "encoder.pt"),
                "--output-dir",
                str(tmp_path / "out"),
                "--epochs",
                "1",
                "--batch-size",
                "8",
                "--num-workers",
                "0",
                "--device",
                "cpu",
                "--val-ratio",
                "0.5",
                "--retrieval-benchmark",
                str(benchmark_dir),
            ]

        with when("the training entry point runs"):
            import src.run.train_puzzle_classifier as cli

            with patch("sys.argv", argv):
                exit_code = cli.main()

        with then("the retrieval metrics are logged"):
            assert exit_code == 0
            output = capsys.readouterr().out
            assert "retrieval_near_recall@10=" in output
            assert "retrieval_rank_effective=" in output
        return


class TestRetrievalBenchmarkHub:
    def test_parse_args_exposes_the_benchmark_revision(self):
        with given("a Hub benchmark with an explicit revision"):
            argv = [
                "train_puzzle_classifier.py",
                "--retrieval-benchmark",
                "org/chesspos",
                "--retrieval-benchmark-revision",
                "v1",
            ]

        with when("the arguments are parsed"):
            with patch("sys.argv", argv):
                args = parse_args()

        with then("the source and revision reach the loader"):
            assert args.retrieval_benchmark == "org/chesspos"
            assert args.retrieval_benchmark_revision == "v1"
        return

    def test_main_resolves_the_hub_benchmark_with_the_revision(
        self, tmp_path, monkeypatch
    ):
        with given("a tiny run and a stubbed Hub loader"):
            data_dir = tmp_path / "data"
            data_dir.mkdir()
            save_encoder_checkpoint(tmp_path / "encoder.pt")
            make_training_parquet(data_dir / "part.parquet")
            bench_dir = build_benchmark(
                BenchmarkConfig(
                    data_dir=str(data_dir),
                    output_dir=str(tmp_path / "bench"),
                    val_ratio=0.5,
                    max_positions=10,
                    max_queries=3,
                    cluster_themes=(),
                    seed=3,
                )
            )
            from src.evaluation.retrieval import load_benchmark as real_load

            benchmark = real_load(bench_dir)
            calls: dict = {}

            def fake_load(source, revision=None):
                calls["source"] = source
                calls["revision"] = revision
                return benchmark

            import src.run.train_puzzle_classifier as cli

            monkeypatch.setattr(cli, "load_benchmark", fake_load)
            argv = [
                "train_puzzle_classifier.py",
                "--data-dir",
                str(data_dir),
                "--theme",
                "sacrifice",
                "--checkpoint",
                str(tmp_path / "encoder.pt"),
                "--output-dir",
                str(tmp_path / "out"),
                "--epochs",
                "1",
                "--batch-size",
                "8",
                "--num-workers",
                "0",
                "--device",
                "cpu",
                "--val-ratio",
                "0.5",
                "--retrieval-benchmark",
                "org/chesspos",
                "--retrieval-benchmark-revision",
                "v1",
            ]

        with when("the training entry point runs"):
            with patch("sys.argv", argv):
                exit_code = cli.main()

        with then("the loader receives the repo id and the revision"):
            assert exit_code == 0
            assert calls == {"source": "org/chesspos", "revision": "v1"}
        return


class TestFineTuneOptions:
    def test_parse_args_exposes_the_fine_tuning_flags(self):
        with given("last-block and full-encoder fine-tuning flags"):
            last_argv = [
                "train_puzzle_classifier.py",
                "--feature",
                "full",
                "--unfreeze-last-block",
                "--encoder-lr",
                "2e-5",
            ]
            all_argv = [
                "train_puzzle_classifier.py",
                "--feature",
                "full",
                "--unfreeze-all",
            ]

        with when("the arguments are parsed"):
            with patch("sys.argv", last_argv):
                last = parse_args()
            with patch("sys.argv", all_argv):
                all_parameters = parse_args()

        with then("the selected freeze level and encoder LR reach the trainer"):
            assert last.unfreeze_last_block is True
            assert last.unfreeze_all is False
            assert last.encoder_lr == 2e-5
            assert all_parameters.unfreeze_all is True
            assert all_parameters.unfreeze_last_block is False
        return

    def test_parse_args_exposes_early_stop_patience(self):
        with given("an early-stop patience on the command line"):
            argv = ["train_puzzle_classifier.py", "--early-stop-patience", "2"]

        with when("the arguments are parsed"):
            with patch("sys.argv", argv):
                args = parse_args()

        with then("the trainer receives the patience"):
            assert args.early_stop_patience == 2
        return

    def test_parse_args_exposes_the_validation_limit(self):
        with given("a validation limit on the command line"):
            argv = ["train_puzzle_classifier.py", "--val-limit", "200000"]

        with when("the arguments are parsed"):
            with patch("sys.argv", argv):
                args = parse_args()

        with then("the trainer receives the cap"):
            assert args.val_limit == 200000
        return

    def test_parse_args_exposes_torch_compile(self):
        with given("the torch.compile flag on the command line"):
            argv = ["train_puzzle_classifier.py", "--compile"]

        with when("the arguments are parsed"):
            with patch("sys.argv", argv):
                args = parse_args()

        with then("the trainer is asked to compile"):
            assert args.compile is True
        return

    def test_unfreeze_flags_are_mutually_exclusive(self):
        with given("both fine-tuning flags on the command line"):
            argv = [
                "train_puzzle_classifier.py",
                "--unfreeze-last-block",
                "--unfreeze-all",
            ]

        with when("the arguments are parsed"):
            with patch("sys.argv", argv):
                with pytest.raises(SystemExit):
                    parse_args()

        with then("argparse rejects the pair"):
            assert True
        return

    def test_frozen_model_has_a_single_head_group(self):
        with given("a frozen classifier with no trainable encoder parameters"):
            encoder = MaskedStreamTransformer(tiny_config())
            head = PoolingClassifier(PoolingClassifierConfig(d_model=1))
            model = FrozenEncoderClassifier(encoder, head)

        with when("the optimizer is built"):
            optimizer = build_optimizer(
                model, lr=1e-3, encoder_lr=1e-5, weight_decay=0.01
            )

        with then("only the head is optimized at the head LR"):
            assert len(optimizer.param_groups) == 1
            assert optimizer.param_groups[0]["lr"] == 1e-3
            group_params = {id(p) for p in optimizer.param_groups[0]["params"]}
            assert group_params == {
                id(p) for p in model.head.parameters() if p.requires_grad
            }
        return

    def test_unfrozen_encoder_gets_its_own_group(self):
        with given("a classifier with the last block unfrozen"):
            config = TransformerConfig(
                vocab_size=VOCAB_SIZE,
                d_model=1,
                n_heads=1,
                n_layers=2,
                d_ff=2,
                dropout=0.0,
                max_seq_len=512,
                max_segments=8,
            )
            encoder = MaskedStreamTransformer(config)
            head = PoolingClassifier(PoolingClassifierConfig(d_model=1))
            model = FrozenEncoderClassifier(
                encoder, head, feature="full", unfreeze_last_block=True
            )

        with when("the optimizer is built"):
            optimizer = build_optimizer(
                model, lr=1e-3, encoder_lr=1e-5, weight_decay=0.0
            )

        with then("the encoder uses the small LR and the head the large one"):
            assert len(optimizer.param_groups) == 2
            assert sorted(group["lr"] for group in optimizer.param_groups) == [
                1e-5,
                1e-3,
            ]
        return

    def test_autoencoder_bottleneck_joins_the_encoder_group(self):
        with given("a fully unfrozen attention autoencoder classifier"):
            config = AttentionAutoencoderConfig(
                vocab_size=VOCAB_SIZE,
                d_model=2,
                n_heads=1,
                n_layers=1,
                d_ff=4,
                dropout=0.0,
                max_seq_len=512,
                max_segments=8,
                latent_dim=4,
                n_decoder_layers=1,
            )
            encoder = AttentionAutoencoderModel(config)
            head = PoolingClassifier(PoolingClassifierConfig(d_model=4))
            model = FrozenEncoderClassifier(
                encoder, head, feature="native", unfreeze_all=True
            )

        with when("the optimizer is built"):
            optimizer = build_optimizer(
                model, lr=1e-3, encoder_lr=1e-5, weight_decay=0.0
            )

        with then("the bottleneck trains and the unused decoder does not"):
            optimized = {
                id(parameter)
                for group in optimizer.param_groups
                for parameter in group["params"]
            }
            assert id(encoder.bottleneck.query) in optimized
            assert id(encoder.bottleneck.out.weight) in optimized
            assert id(encoder.decoder.from_latent.weight) not in optimized
        return

    def test_train_epoch_reaches_unfrozen_encoder_parameters(self):
        with given("a fully unfrozen classifier and a small plan"):
            encoder = MaskedStreamTransformer(tiny_config())
            head = PoolingClassifier(PoolingClassifierConfig(d_model=1))
            model = FrozenEncoderClassifier(
                encoder, head, feature="full", unfreeze_all=True
            )
            records = [make_record(f"p-{i}", 2, i % 2) for i in range(8)]
            plan = EpochPlan(
                puzzle_index=np.arange(8, dtype=np.int32),
                start=np.zeros(8, dtype=np.int16),
                end=np.zeros(8, dtype=np.int16),
                label=np.array([i % 2 for i in range(8)], dtype=np.int8),
            )
            loader = torch.utils.data.DataLoader(
                PuzzleVariantDataset(records, plan),
                batch_size=2,
                collate_fn=collate_variants,
            )
            optimizer = build_optimizer(
                model, lr=1e-3, encoder_lr=1e-3, weight_decay=0.0
            )

        with when("one training epoch runs"):
            train_epoch(
                model,
                loader,
                optimizer,
                torch.device("cpu"),
                pos_weight=None,
                epoch=1,
                log_every=0,
            )

        with then("the encoder parameters receive gradients"):
            gradients = [
                parameter.grad
                for parameter in model.encoder.parameters()
                if parameter.requires_grad
            ]
            assert any(
                gradient is not None and gradient.abs().sum() > 0
                for gradient in gradients
            )
        return

    def test_fine_tuned_training_writes_the_ablation_flags(self, tmp_path):
        with given("a tiny shard trained with full-encoder fine-tuning"):
            save_encoder_checkpoint(tmp_path / "encoder.pt")
            make_training_parquet(tmp_path / "part.parquet")
            argv = [
                "train_puzzle_classifier.py",
                "--data-dir",
                str(tmp_path),
                "--theme",
                "sacrifice",
                "--checkpoint",
                str(tmp_path / "encoder.pt"),
                "--output-dir",
                str(tmp_path / "out"),
                "--epochs",
                "1",
                "--batch-size",
                "8",
                "--num-workers",
                "0",
                "--device",
                "cpu",
                "--val-ratio",
                "0.2",
                "--feature",
                "full",
                "--unfreeze-all",
                "--encoder-lr",
                "1e-3",
            ]

        with when("the training entry point runs"):
            import src.run.train_puzzle_classifier as cli

            with patch("sys.argv", argv):
                exit_code = cli.main()

        with then("the checkpoint records the fine-tuning recipe"):
            assert exit_code == 0
            checkpoint = torch.load(
                tmp_path / "out" / "best.pt",
                map_location="cpu",
                weights_only=False,
            )
            assert checkpoint["feature"] == "full"
            assert checkpoint["unfreeze_all"] is True
            assert checkpoint["unfreeze_last_block"] is False
            assert checkpoint["encoder_lr"] == 1e-3
        return


class TestResume:
    def test_resume_skips_the_completed_epochs(self, tmp_path, capsys):
        with given("a first run that completed one epoch"):
            save_encoder_checkpoint(tmp_path / "encoder.pt")
            make_training_parquet(tmp_path / "part.parquet")
            argv = [
                "train_puzzle_classifier.py",
                "--data-dir",
                str(tmp_path),
                "--checkpoint",
                str(tmp_path / "encoder.pt"),
                "--output-dir",
                str(tmp_path / "out"),
                "--epochs",
                "1",
                "--batch-size",
                "8",
                "--num-workers",
                "0",
                "--device",
                "cpu",
                "--val-ratio",
                "0.2",
            ]
            import src.run.train_puzzle_classifier as cli

            with patch("sys.argv", argv):
                assert cli.main() == 0
            capsys.readouterr()

        with when("training resumes from that checkpoint for a second epoch"):
            resumed = argv + [
                "--epochs",
                "2",
                "--resume",
                str(tmp_path / "out" / "last.pt"),
            ]
            with patch("sys.argv", resumed):
                exit_code = cli.main()
            output = capsys.readouterr().out

        with then("only the missing epoch runs and the planner advances"):
            assert exit_code == 0
            assert "resumed from" in output
            assert "epoch=1 " not in output
            assert "epoch=2 " in output
            checkpoint = torch.load(
                tmp_path / "out" / "last.pt", map_location="cpu", weights_only=False
            )
            assert checkpoint["epoch"] == 2
            assert checkpoint["planner_state"]["epoch"] == 2
        return

    def test_resume_rejects_a_different_freeze_level(self, tmp_path):
        with given("a checkpoint written by a frozen-encoder run"):
            save_encoder_checkpoint(tmp_path / "encoder.pt")
            make_training_parquet(tmp_path / "part.parquet")
            argv = [
                "train_puzzle_classifier.py",
                "--data-dir",
                str(tmp_path),
                "--checkpoint",
                str(tmp_path / "encoder.pt"),
                "--output-dir",
                str(tmp_path / "out"),
                "--epochs",
                "1",
                "--batch-size",
                "8",
                "--num-workers",
                "0",
                "--device",
                "cpu",
                "--val-ratio",
                "0.2",
            ]
            import src.run.train_puzzle_classifier as cli

            with patch("sys.argv", argv):
                assert cli.main() == 0

        with when("a full fine-tuning run tries to resume it"):
            resumed = argv + [
                "--epochs",
                "2",
                "--feature",
                "full",
                "--unfreeze-all",
                "--resume",
                str(tmp_path / "out" / "last.pt"),
            ]
            with patch("sys.argv", resumed):
                with pytest.raises(ValueError, match="different fine-tuning level"):
                    cli.main()
        return

    def test_resume_keeps_a_better_best_checkpoint(self, tmp_path):
        with given("a run whose stored best is far better than its last epoch"):
            save_encoder_checkpoint(tmp_path / "encoder.pt")
            make_training_parquet(tmp_path / "part.parquet")
            argv = [
                "train_puzzle_classifier.py",
                "--data-dir",
                str(tmp_path),
                "--checkpoint",
                str(tmp_path / "encoder.pt"),
                "--output-dir",
                str(tmp_path / "out"),
                "--epochs",
                "1",
                "--batch-size",
                "8",
                "--num-workers",
                "0",
                "--device",
                "cpu",
                "--val-ratio",
                "0.2",
            ]
            import src.run.train_puzzle_classifier as cli

            with patch("sys.argv", argv):
                assert cli.main() == 0
            last_path = tmp_path / "out" / "last.pt"
            best_path = tmp_path / "out" / "best.pt"
            last = torch.load(last_path, map_location="cpu", weights_only=False)
            last["metrics"]["pr_auc"] = 0.10
            torch.save(last, last_path)
            best = torch.load(best_path, map_location="cpu", weights_only=False)
            best["metrics"]["pr_auc"] = 0.95
            torch.save(best, best_path)

        with when("a resumed epoch scores below the stored best"):
            resumed = argv + ["--epochs", "2", "--resume", str(last_path)]
            with patch("sys.argv", resumed):
                assert cli.main() == 0

        with then("the stored best checkpoint survives the resume"):
            assert (
                torch.load(best_path, map_location="cpu", weights_only=False)["epoch"]
                == 1
            )
        return


class TestSinglePositionInput:
    def test_training_records_the_single_position_input(self, tmp_path):
        with given("a tiny encoder, a labeled shard and single-position input"):
            save_encoder_checkpoint(tmp_path / "encoder.pt")
            make_training_parquet(tmp_path / "part.parquet")
            argv = [
                "train_puzzle_classifier.py",
                "--data-dir",
                str(tmp_path),
                "--checkpoint",
                str(tmp_path / "encoder.pt"),
                "--output-dir",
                str(tmp_path / "out"),
                "--epochs",
                "1",
                "--batch-size",
                "8",
                "--num-workers",
                "0",
                "--device",
                "cpu",
                "--val-ratio",
                "0.2",
                "--single-position",
                "--position-index",
                "0",
            ]

        with when("the training entry point runs"):
            import src.run.train_puzzle_classifier as cli

            with patch("sys.argv", argv):
                exit_code = cli.main()

        with then("the checkpoint records the ablated input mode"):
            assert exit_code == 0
            checkpoint = torch.load(
                tmp_path / "out" / "best.pt", map_location="cpu", weights_only=False
            )
            assert checkpoint["single_position"] is True
            assert checkpoint["position_index"] == 0
            assert checkpoint["planner_state"]["epoch"] == 1
        return

    def test_training_records_the_balanced_single_position_input(self, tmp_path):
        with given("a tiny encoder, a labeled shard and balanced single positions"):
            save_encoder_checkpoint(tmp_path / "encoder.pt")
            make_training_parquet(tmp_path / "part.parquet")
            argv = [
                "train_puzzle_classifier.py",
                "--data-dir",
                str(tmp_path),
                "--checkpoint",
                str(tmp_path / "encoder.pt"),
                "--output-dir",
                str(tmp_path / "out"),
                "--epochs",
                "1",
                "--batch-size",
                "8",
                "--num-workers",
                "0",
                "--device",
                "cpu",
                "--val-ratio",
                "0.2",
                "--balanced-single-position",
                "--position-index",
                "0",
            ]

        with when("the training entry point runs"):
            import src.run.train_puzzle_classifier as cli

            with patch("sys.argv", argv):
                exit_code = cli.main()

        with then("the checkpoint records the balanced input mode"):
            assert exit_code == 0
            checkpoint = torch.load(
                tmp_path / "out" / "best.pt", map_location="cpu", weights_only=False
            )
            assert checkpoint["single_position"] is True
            assert checkpoint["balanced_single_position"] is True
            assert checkpoint["position_index"] == 0
            assert checkpoint["planner_state"]["epoch"] == 1
            history = json.loads((tmp_path / "out" / "history.json").read_text())
            assert len(history) == 1
            assert history[0]["epoch"] == 1
            assert "pr_auc" in history[0]
            assert "auroc" in history[0]
        return

    def test_single_and_balanced_modes_are_mutually_exclusive(self):
        with given("both single-position input flags on the command line"):
            argv = [
                "train_puzzle_classifier.py",
                "--single-position",
                "--balanced-single-position",
            ]

        with when("the arguments are parsed"):
            with patch("sys.argv", argv):
                with pytest.raises(SystemExit):
                    parse_args()

        with then("argparse rejects the pair"):
            assert True
        return

    def test_resume_rejects_a_different_input_mode(self, tmp_path):
        with given("a checkpoint written from window inputs"):
            save_encoder_checkpoint(tmp_path / "encoder.pt")
            make_training_parquet(tmp_path / "part.parquet")
            argv = [
                "train_puzzle_classifier.py",
                "--data-dir",
                str(tmp_path),
                "--checkpoint",
                str(tmp_path / "encoder.pt"),
                "--output-dir",
                str(tmp_path / "out"),
                "--epochs",
                "1",
                "--batch-size",
                "8",
                "--num-workers",
                "0",
                "--device",
                "cpu",
                "--val-ratio",
                "0.2",
            ]
            import src.run.train_puzzle_classifier as cli

            with patch("sys.argv", argv):
                assert cli.main() == 0

        with when("a single-position run tries to resume it"):
            resumed = argv + [
                "--epochs",
                "2",
                "--single-position",
                "--resume",
                str(tmp_path / "out" / "last.pt"),
            ]
            with patch("sys.argv", resumed):
                with pytest.raises(ValueError, match="different input mode"):
                    cli.main()
        return


class TestMateHierarchyInputs:
    def test_parent_encoder_loads_the_classifier_encoder(self, tmp_path):
        with given("a saved classifier checkpoint"):
            save_classifier_checkpoint(tmp_path / "parent.pt")
            saved = torch.load(
                tmp_path / "parent.pt", map_location="cpu", weights_only=False
            )

        with when("the parent encoder is loaded"):
            encoder = load_parent_encoder(
                str(tmp_path / "parent.pt"), torch.device("cpu")
            )

        with then("the encoder weights match the parent checkpoint"):
            loaded = encoder.state_dict()
            for key, value in saved["encoder_state"].items():
                assert torch.equal(loaded[key], value)
        return

    def test_training_records_restrict_theme_and_parent_source(self, tmp_path):
        with given("a mate-only shard and a parent classifier"):
            save_classifier_checkpoint(tmp_path / "parent.pt")
            make_mate_parquet(tmp_path / "part.parquet")
            argv = [
                "train_puzzle_classifier.py",
                "--data-dir",
                str(tmp_path),
                "--theme",
                "smotheredMate",
                "--restrict-theme",
                "mate",
                "--parent-checkpoint",
                str(tmp_path / "parent.pt"),
                "--output-dir",
                str(tmp_path / "out"),
                "--epochs",
                "1",
                "--batch-size",
                "8",
                "--num-workers",
                "0",
                "--device",
                "cpu",
                "--val-ratio",
                "0.2",
                "--balanced-single-position",
                "--position-index",
                "0",
            ]

        with when("the child training entry point runs"):
            import src.run.train_puzzle_classifier as cli

            with patch("sys.argv", argv):
                exit_code = cli.main()

        with then("the checkpoint records the parent restriction and source"):
            assert exit_code == 0
            checkpoint = torch.load(
                tmp_path / "out" / "best.pt", map_location="cpu", weights_only=False
            )
            assert checkpoint["restrict_theme"] == "mate"
            assert checkpoint["parent_checkpoint"] == str(tmp_path / "parent.pt")
        return

    def test_parse_args_exposes_hierarchy_options(self):
        with given("restrict-theme and parent-checkpoint flags"):
            argv = [
                "train_puzzle_classifier.py",
                "--restrict-theme",
                "mate",
                "--parent-checkpoint",
                "parent.pt",
            ]

        with when("the arguments are parsed"):
            with patch("sys.argv", argv):
                args = parse_args()

        with then("both values reach the trainer"):
            assert args.restrict_theme == "mate"
            assert args.parent_checkpoint == "parent.pt"
        return
