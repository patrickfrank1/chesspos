from __future__ import annotations

import json
from typing import Any

import numpy as np
import pytest
import torch
from torch import nn

from bdd import given, then, when
from src.dataset.motif_features import MotifFeatureCodec
from src.dataset.token_stream import SEP
from src.dataset.motifs import MotifSchema
from src.modeling.masking import IGNORE_INDEX
from src.run.finetune_metadata import parse_args
from src.training.metadata_finetune import (
    build_metadata_checkpoint_manifest,
    combine_bottleneck_and_motifs,
    configure_metadata_arm,
    length_targets,
    make_metadata_window_config,
    metadata_manifest_digest,
    metadata_metrics,
    metadata_task_loss,
    ratings_targets,
    result_targets,
)
from src.modeling.metadata_head import build_metadata_head
from src.training.window_dataset import OptimizedGame, WindowDataset


class TinyBackbone(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.encoder = nn.Linear(4, 4)
        self.bottleneck = nn.Linear(4, 4)
        self.decoder = nn.Linear(4, 4)
        return


def make_optimized_game(index: int, n_positions: int = 6) -> OptimizedGame:
    segments = [
        np.full(67, 10 + (index + position) % 30, dtype=np.int16)
        for position in range(n_positions)
    ]
    return OptimizedGame(
        segments=segments,
        feature_blob=b"",
        metadata={
            "result": index % 3,
            "white_elo": 1900 + index * 10,
            "black_elo": 1850 + index * 10,
            "n_positions": n_positions,
        },
    )


class TestMetadataTaskHead:
    def test_output_dimensions_match_the_task(self):
        with given("a batch of 64-d latents"):
            latents = torch.zeros(5, 64)

        with when("task heads are built for all three targets"):
            ratings = build_metadata_head("ratings", input_dim=64)
            length = build_metadata_head("length", input_dim=64)
            result = build_metadata_head("result", input_dim=64)
            outputs = (
                ratings(latents).shape,
                length(latents).shape,
                result(latents).shape,
            )

        with then("ratings has two outputs, length one, and result three"):
            assert outputs == ((5, 2), (5, 1), (5, 3))
        return

    def test_bottleneck_plus_motif_feature_input_is_accepted(self):
        with given("the fused bottleneck plus motif feature input flag"):
            with when("the arguments are parsed"):
                args = parse_args(
                    [
                        "--task",
                        "result",
                        "--arm",
                        "frozen",
                        "--feature-input",
                        "bottleneck+motif",
                        "--manifest",
                        "manifest.json",
                        "--output-dir",
                        "out",
                    ]
                )

        with then("the requested feature input is selected"):
            assert args.feature_input == "bottleneck+motif"
        return

    def test_unknown_task_is_rejected(self):
        with given("an unknown task name"):
            with when("the head is built"):
                with then("a ValueError is raised"):
                    with pytest.raises(ValueError):
                        build_metadata_head("unknown", input_dim=64)
        return


class TestMetadataTargets:
    def test_ratings_are_normalised_and_missing_sides_masked(self):
        with given("games with one missing White Elo and one missing Black Elo"):
            white = [0, 2100]
            black = [1900, 0]

        with when("the rating targets are built"):
            targets, mask = ratings_targets(white, black)

        with then("Elo is scaled by 400 around 1500 and missing sides are masked"):
            np.testing.assert_allclose(
                targets,
                np.array(
                    [[-3.75, 1.0], [1.5, -3.75]],
                    dtype=np.float32,
                ),
            )
            np.testing.assert_array_equal(
                mask,
                np.array([[False, True], [True, False]], dtype=bool),
            )
        return

    def test_length_target_is_log1p_with_every_entry_valid(self):
        with given("games of 0 and 59 plies"):
            plies = np.array([0, 59], dtype=np.int32)

        with when("the length targets are built"):
            targets, mask = length_targets(plies)

        with then("the target is log1p(plies) and the mask is all true"):
            np.testing.assert_allclose(
                targets,
                np.log1p(plies.astype(np.float32)).reshape(2, 1),
                rtol=1e-6,
            )
            assert mask.shape == (2, 1)
            assert mask.all()
        return

    def test_result_target_masks_the_missing_class(self):
        with given("results 1-0, 0-1, draw and missing"):
            results = np.array([0, 1, 2, 3], dtype=np.int64)

        with when("the result targets are built"):
            targets, mask = result_targets(results)

        with then("only the missing result is invalid"):
            np.testing.assert_array_equal(targets, results)
            np.testing.assert_array_equal(
                mask,
                np.array([True, True, True, False], dtype=bool),
            )
        return


class TestMetadataTaskLoss:
    def test_ratings_loss_ignores_masked_elo_sides(self):
        with given("a missing Black Elo with an arbitrary prediction"):
            prediction = torch.tensor([[1.0, 100.0]])
            target = torch.tensor([[1.25, -0.5]])
            mask = torch.tensor([[True, False]])

        with when("the masked MSE is computed"):
            loss = metadata_task_loss("ratings", prediction, target, mask)

        with then("only the valid side contributes"):
            assert float(loss) == pytest.approx(0.0625)
        return

    def test_length_loss_is_masked_mse_in_log_space(self):
        with given("two log1p residuals of 0.1 and 0.2"):
            prediction = torch.tensor([[0.0], [0.0]])
            target = torch.tensor([[0.1], [0.2]])
            mask = torch.ones(2, 1, dtype=torch.bool)

        with when("the length loss is computed"):
            loss = metadata_task_loss("length", prediction, target, mask)

        with then("the mean squared residual is returned"):
            assert float(loss) == pytest.approx((0.01 + 0.04) / 2)
        return

    def test_result_loss_ignores_missing_labels(self):
        with given("two valid results and one masked missing result"):
            logits = torch.tensor([[2.0, 0.0, 0.0], [0.0, 2.0, 0.0], [9.0, 0.0, 0.0]])
            targets = torch.tensor([0, 1, 2], dtype=torch.long)
            mask = torch.tensor([True, True, False])

        with when("the cross-entropy is computed"):
            loss = metadata_task_loss("result", logits, targets, mask)
            expected = torch.nn.functional.cross_entropy(logits[:2], targets[:2])

        with then("the masked sample has no effect"):
            assert float(loss) == pytest.approx(float(expected))
        return


class TestArmConfiguration:
    def test_frozen_arm_trains_only_the_head(self):
        with given("a tiny model with encoder, bottleneck and decoder"):
            model = TinyBackbone()
            head = nn.Linear(4, 2)

        with when("the frozen arm is configured"):
            configure_metadata_arm(model, head, "frozen")

        with then("backbone parameters are frozen in eval mode and the head trains"):
            assert not any(p.requires_grad for p in model.encoder.parameters())
            assert not any(p.requires_grad for p in model.bottleneck.parameters())
            assert not any(p.requires_grad for p in model.decoder.parameters())
            assert all(p.requires_grad for p in head.parameters())
            assert model.encoder.training is False
            assert model.bottleneck.training is False
            assert model.decoder.training is False
            assert head.training is True
        return

    def test_unfrozen_arm_trains_encoder_and_bottleneck_but_not_decoder(self):
        with given("a tiny model with encoder, bottleneck and decoder"):
            model = TinyBackbone()
            head = nn.Linear(4, 2)

        with when("the unfrozen arm is configured"):
            configure_metadata_arm(model, head, "unfrozen")

        with then("encoder and bottleneck train while decoder stays frozen"):
            assert all(p.requires_grad for p in model.encoder.parameters())
            assert all(p.requires_grad for p in model.bottleneck.parameters())
            assert not any(p.requires_grad for p in model.decoder.parameters())
            assert all(p.requires_grad for p in head.parameters())
            assert model.encoder.training is True
            assert model.bottleneck.training is True
            assert model.decoder.training is False
            assert head.training is True
        return

    def test_unknown_arm_is_rejected(self):
        with given("a tiny model and an invalid arm name"):
            model = TinyBackbone()
            head = nn.Linear(4, 2)

        with when("the arm is configured"):
            with then("a ValueError is raised"):
                with pytest.raises(ValueError):
                    configure_metadata_arm(model, head, "partial")
        return


class TestWindowConfigAndManifest:
    def test_clean_window_config_is_deterministic(self):
        with given("three fake optimized games and seed 17"):
            games = [make_optimized_game(index) for index in range(3)]

        with when("two datasets are built from the same clean config"):
            first = WindowDataset(make_metadata_window_config(games, seed=17))
            second = WindowDataset(make_metadata_window_config(games, seed=17))
            first_items = [first[index] for index in range(len(first))]
            second_items = [second[index] for index in range(len(second))]

        with then("windows, starts and metadata match with no masking targets"):
            config = make_metadata_window_config(games, seed=17)
            assert config.apply_masking is False
            assert config.p_single == pytest.approx(0.15)
            assert config.p_few == pytest.approx(0.09)
            assert config.max_seq_len == 2048
            assert config.max_segments == 30
            for left, right in zip(first_items, second_items, strict=True):
                np.testing.assert_array_equal(left["tokens"], right["tokens"])
                assert left["start_index"] == right["start_index"]
                assert left["metadata"] == right["metadata"]
                assert np.all(left["targets"] == IGNORE_INDEX)
        return

    def test_manifest_digest_is_stable_and_order_independent(self):
        with given("two equivalent manifest entry lists with different key order"):
            entries = [
                {"game_id": "a", "start": 3, "window": 2},
                {"game_id": "b", "start": 0, "window": 1},
            ]
            reordered = [
                {"window": 2, "start": 3, "game_id": "a"},
                {"window": 1, "game_id": "b", "start": 0},
            ]

        with when("the digests are computed"):
            first = metadata_manifest_digest(entries)
            second = metadata_manifest_digest(reordered)
            changed = metadata_manifest_digest(
                [entries[0], {"game_id": "b", "start": 4, "window": 1}]
            )

        with then("the digest is a stable hex string that changes with content"):
            assert isinstance(first, str)
            assert len(first) == 64
            assert first == second
            assert first != changed
        return


class TestMetadataMetrics:
    def test_result_metrics_ignore_masked_games(self):
        with given("three perfect predictions and one masked wrong prediction"):
            logits = torch.tensor(
                [[10.0, 0.0, 0.0], [0.0, 10.0, 0.0], [0.0, 0.0, 10.0], [0.0, 0.0, 0.0]]
            )
            targets = torch.tensor([0, 1, 2, 1], dtype=torch.long)
            mask = torch.tensor([True, True, True, False])

        with when("the result metrics are computed"):
            metrics = metadata_metrics("result", logits, targets, mask)

        with then("accuracy, macro-F1 and draw recall are perfect"):
            assert metrics["n"] == 3
            assert metrics["accuracy"] == pytest.approx(1.0)
            assert metrics["macro_f1"] == pytest.approx(1.0)
            assert metrics["draw_recall"] == pytest.approx(1.0)
        return

    def test_ratings_metrics_are_reported_in_elo_units_per_colour(self):
        with given("two valid Elo pairs and one masked sample"):
            prediction = torch.tensor([[0.25, -0.25], [0.5, -0.25], [9.0, 9.0]])
            target = torch.tensor([[0.0, 0.0], [0.5, -0.25], [0.0, 0.0]])
            mask = torch.tensor([[True, True], [True, True], [False, False]])

        with when("the rating metrics are computed"):
            metrics = metadata_metrics("ratings", prediction, target, mask)

        with then("MAE and R2 match the Elo-scale errors"):
            assert metrics["white_n"] == 2
            assert metrics["black_n"] == 2
            assert metrics["white_mae"] == pytest.approx(50.0)
            assert metrics["black_mae"] == pytest.approx(50.0)
            assert metrics["white_r2"] == pytest.approx(0.5)
            assert metrics["black_r2"] == pytest.approx(-1.0)
        return

    def test_length_metrics_are_reported_in_plies(self):
        with given("log1p predictions one ply off on games of 10 and 20 plies"):
            target_plies = torch.tensor([[10.0], [20.0]])
            prediction_plies = torch.tensor([[11.0], [19.0]])
            prediction = torch.log1p(prediction_plies)
            target = torch.log1p(target_plies)
            mask = torch.ones(2, 1, dtype=torch.bool)

        with when("the length metrics are computed"):
            metrics = metadata_metrics("length", prediction, target, mask)

        with then("plies MAE is one and R2 reflects the squared error"):
            assert metrics["n"] == 2
            assert metrics["plies_mae"] == pytest.approx(1.0, abs=1e-5)
            assert metrics["plies_r2"] == pytest.approx(0.96, abs=1e-5)
        return


class TestMotifFeatureInput:
    def test_motif_window_config_enables_feature_reading(self):
        with given("three fake optimized games and the default motif schema"):
            games = [make_optimized_game(index) for index in range(3)]
            schema_hash = MotifSchema.default().hash

        with when("the clean metadata window config is built with a motif schema"):
            config = make_metadata_window_config(
                games, seed=17, motif_schema_hash=schema_hash
            )

        with then("feature reading is enabled with the requested schema hash"):
            assert config.read_features is True
            assert config.motif_schema_hash == schema_hash
            assert config.apply_masking is False
            assert config.seed == 17
        return

    def test_window_dataset_returns_decoded_position_motifs(self):
        with given("an optimized game with two encoded motif vectors"):
            codec = MotifFeatureCodec(MotifSchema.default())
            features = np.zeros((2, codec.schema.n_features), dtype=np.float32)
            features[0, 0] = 1.0
            features[1, 1] = 2.0
            blob = b"".join(codec.encode(row) for row in features)
            game = OptimizedGame(
                segments=[
                    np.full(67, 10, dtype=np.int16),
                    np.full(67, 11, dtype=np.int16),
                ],
                feature_blob=blob,
                metadata={
                    "result": 0,
                    "white_elo": 2000,
                    "black_elo": 1900,
                    "n_positions": 2,
                },
            )

        with when("a clean motif-enabled window is sampled"):
            dataset = WindowDataset(
                make_metadata_window_config(
                    [game], seed=17, motif_schema_hash=codec.schema_hash
                )
            )
            sample = dataset[0]

        with then("the sample carries one 426-d motif vector per window position"):
            assert "motifs" in sample
            assert sample["motifs"].shape[1] == codec.schema.n_features
            assert sample["motifs"].shape[0] == int(
                np.count_nonzero(sample["tokens"] == SEP)
            )
        return

    def test_combine_bottleneck_and_motifs_mean_pools_valid_positions(self):
        with given("two batches with one masked motif position"):
            latent = torch.tensor([[1.0, 2.0], [3.0, 4.0]])
            motifs = torch.tensor(
                [
                    [[1.0, 2.0, 3.0], [3.0, 4.0, 5.0]],
                    [[10.0, 20.0, 30.0], [100.0, 200.0, 300.0]],
                ]
            )
            mask = torch.tensor([[True, True], [True, False]])

        with when("the bottleneck and motif features are combined"):
            combined = combine_bottleneck_and_motifs(latent, motifs, mask)

        with then("the result concatenates the latent with mean motif features"):
            expected = torch.tensor(
                [
                    [1.0, 2.0, 2.0, 3.0, 4.0],
                    [3.0, 4.0, 10.0, 20.0, 30.0],
                ]
            )
            assert combined.shape == (2, 5)
            assert torch.allclose(combined, expected)
        return

    def test_combine_bottleneck_and_motifs_handles_all_masked_motifs(self):
        with given("a batch where no motif position is valid"):
            latent = torch.tensor([[1.0, 2.0]])
            motifs = torch.tensor([[[9.0, 9.0], [9.0, 9.0]]])
            mask = torch.tensor([[False, False]])

        with when("the inputs are combined"):
            combined = combine_bottleneck_and_motifs(latent, motifs, mask)

        with then("the motif part is zero and no NaN is introduced"):
            assert combined.shape == (1, 4)
            assert torch.isfinite(combined).all()
            assert torch.allclose(combined[0, 2:], torch.zeros(2))
        return


class TestCheckpointManifest:
    def test_manifest_contains_serving_provenance(self):
        with given("a frozen ratings run"):
            fields: dict[str, Any] = {
                "task": "ratings",
                "arm": "frozen",
                "feature_input": "bottleneck+motif",
                "base_checkpoint": "data/models/foundation_64d_allmotifs/best_step16000.pt",
                "base_step": 16_000,
                "base_sha256": "a" * 64,
                "head_config": {
                    "input_dim": 64,
                    "hidden_dim": 256,
                    "dropout": 0.1,
                    "output_dim": 2,
                },
                "target_stats": {"scale": 400.0, "offset": 1500.0},
                "window_protocol": {
                    "max_seq_len": 2048,
                    "max_segments": 30,
                    "p_single": 0.15,
                    "p_few": 0.09,
                    "seed": 17,
                    "masking": False,
                },
                "metrics": {"white_mae": 150.0, "black_mae": 151.0},
            }

        with when("the manifest is built"):
            manifest = build_metadata_checkpoint_manifest(**fields)

        with then("all provenance fields are present and JSON-serialisable"):
            for key, value in fields.items():
                assert manifest[key] == value
            assert json.loads(json.dumps(manifest)) == manifest
        return

    def test_manifest_rejects_invalid_task_or_arm(self):
        with given("valid defaults with one invalid field"):
            with when("the manifest is built"):
                with then("a ValueError is raised"):
                    with pytest.raises(ValueError):
                        build_metadata_checkpoint_manifest(
                            task="unknown",
                            arm="frozen",
                            base_checkpoint="base.pt",
                            base_step=16_000,
                            base_sha256="b" * 64,
                            head_config={},
                            target_stats={},
                            window_protocol={},
                            metrics={},
                        )
                    with pytest.raises(ValueError):
                        build_metadata_checkpoint_manifest(
                            task="ratings",
                            arm="partial",
                            base_checkpoint="base.pt",
                            base_step=16_000,
                            base_sha256="b" * 64,
                            head_config={},
                            target_stats={},
                            window_protocol={},
                            metrics={},
                        )
        return


class TestFinetuneCli:
    def test_defaults_match_the_small_screen_plan(self):
        with given("only the required task, arm, manifest and output arguments"):
            with when("the arguments are parsed"):
                args = parse_args(
                    [
                        "--task",
                        "ratings",
                        "--arm",
                        "frozen",
                        "--manifest",
                        "manifest.json",
                        "--output-dir",
                        "out",
                    ]
                )

        with then("the production step-16k base and screen defaults are used"):
            assert args.task == "ratings"
            assert args.arm == "frozen"
            assert args.feature_input == "bottleneck"
            assert (
                args.checkpoint
                == "data/models/foundation_64d_allmotifs/best_step16000.pt"
            )
            assert args.epochs == 3
            assert args.batch_size == 64
            assert args.head_lr == pytest.approx(1e-3)
            assert args.encoder_lr == pytest.approx(1e-5)
            assert args.eval_every == 250
            assert args.early_stop_patience == 2
            assert args.seed == 17
        return

    def test_bottleneck_plus_motif_feature_input_is_accepted(self):
        with given("the fused bottleneck plus motif feature input flag"):
            with when("the arguments are parsed"):
                args = parse_args(
                    [
                        "--task",
                        "result",
                        "--arm",
                        "frozen",
                        "--feature-input",
                        "bottleneck+motif",
                        "--manifest",
                        "manifest.json",
                        "--output-dir",
                        "out",
                    ]
                )

        with then("the requested feature input is selected"):
            assert args.feature_input == "bottleneck+motif"
        return

    def test_unknown_task_is_rejected(self):
        with given("an unknown task value"):
            with when("the arguments are parsed"):
                with then("argparse exits"):
                    with pytest.raises(SystemExit):
                        parse_args(
                            [
                                "--task",
                                "unknown",
                                "--arm",
                                "frozen",
                                "--manifest",
                                "manifest.json",
                                "--output-dir",
                                "out",
                            ]
                        )
        return
