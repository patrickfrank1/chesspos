from __future__ import annotations

import chess
import numpy as np
import pytest
import torch

from bdd import given, then, when
from src.dataset.motifs import MotifKind, MotifSchema, MotifScope, MotifSpec
from src.dataset.token_stream import (
    SEGMENT_LEN,
    SEP,
    TokenStreamEncoder,
    pack_stream,
)
from src.modeling.autoencoder.motif_readout import (
    MotifPredictions,
    build_motif_layout,
)
from src.modeling.masking import MaskingConfig, mask_stream
from src.training.motif_loss import (
    MotifLossConfig,
    fully_visible_positions,
    metadata_loss,
    motif_loss,
)


def zero_predictions(batch: int = 1, slots: int = 2) -> MotifPredictions:
    layout = build_motif_layout()
    logits = torch.zeros(batch, slots, layout.total_outputs)
    valid = torch.ones(batch, slots, dtype=torch.bool)
    n_positions = torch.full((batch,), slots, dtype=torch.long)
    return MotifPredictions(logits=logits, valid=valid, n_positions=n_positions)


def empty_targets(batch: int = 1, slots: int = 2) -> torch.Tensor:
    return torch.zeros(batch, slots, 426)


class TestAlphaSchedule:
    def test_alpha_ramps_linearly_to_the_target(self):
        with given("a 0.5 target with a 2,000-step warmup"):
            config = MotifLossConfig(alpha=0.5, alpha_warmup=2_000)

        with then(
            "the share is zero at the start, half at halfway, and 0.5 at the end"
        ):
            assert config.alpha_at(0) == 0.0
            assert config.alpha_at(1_000) == pytest.approx(0.25)
            assert config.alpha_at(2_000) == pytest.approx(0.5)
            assert config.alpha_at(5_000) == pytest.approx(0.5)
        return


class TestMotifLoss:
    def test_held_out_channels_are_excluded(self):
        with given("zero predictions and one held-out channel changed"):
            layout = build_motif_layout()
            predictions = zero_predictions()
            targets = empty_targets()
            mask = torch.ones(1, 2, dtype=torch.bool)
            changed = targets.clone()
            held = layout.held_out.nonzero().flatten()
            changed[..., held] = 7.0

        with when("both target tensors are scored"):
            plain = motif_loss(predictions, targets, mask, layout)
            ignored = motif_loss(predictions, changed, mask, layout)

        with then("the held-out channels do not affect the loss"):
            assert torch.allclose(plain.loss, ignored.loss)
            assert plain.count == ignored.count
        return

    def test_fully_visible_mask_removes_positions(self):
        with given("two positions where only the first is visible"):
            layout = build_motif_layout()
            predictions = zero_predictions()
            targets = empty_targets()
            mask = torch.ones(1, 2, dtype=torch.bool)
            visible = torch.tensor([[True, False]])

        with when("the masked loss is compared with a one-position slice"):
            masked = motif_loss(predictions, targets, mask, layout, visible=visible)
            single_predictions = MotifPredictions(
                logits=predictions.logits[:, :1],
                valid=torch.ones(1, 1, dtype=torch.bool),
                n_positions=torch.ones(1, dtype=torch.long),
            )
            single = motif_loss(
                single_predictions,
                targets[:, :1],
                torch.ones(1, 1, dtype=torch.bool),
                layout,
            )

        with then("the invisible position contributes nothing"):
            assert torch.allclose(masked.loss, single.loss)
            assert masked.count == single.count
        return

    def test_combine_weights_long_and_short_views_by_count(self):
        with given("two loss results with different counts"):
            layout = build_motif_layout()
            first = motif_loss(
                zero_predictions(1, 2), empty_targets(1, 2), torch.ones(1, 2), layout
            )
            second = motif_loss(
                zero_predictions(2, 1), empty_targets(2, 1), torch.ones(2, 1), layout
            )

        with when("the results are combined"):
            combined = first.combine(second)

        with then("the combined mean is the weighted element mean"):
            expected = (first.total_sum + second.total_sum) / (
                first.count + second.count
            )
            assert torch.allclose(combined.loss, expected)
            assert combined.count == first.count + second.count
        return

    def test_zero_positions_produce_a_finite_zero(self):
        with given("a batch with no valid motif position"):
            layout = build_motif_layout()
            predictions = zero_predictions()
            mask = torch.zeros(1, 2, dtype=torch.bool)

        with when("the loss is computed"):
            result = motif_loss(predictions, empty_targets(), mask, layout)

        with then("the result is finite and zero"):
            assert torch.isfinite(result.loss)
            assert result.loss.item() == 0.0
            assert result.count.item() == 0.0
        return


class TestSuperviseHeldOut:
    def test_held_out_supervision_is_off_by_default(self):
        with given("the default motif loss config"):
            config = MotifLossConfig()

        with then("the formerly held-out motifs stay excluded"):
            assert config.supervise_held_out is False
        return

    def test_supervising_held_out_channels_includes_them_in_the_loss(self):
        with given("zero predictions and a change on every held-out channel"):
            layout = build_motif_layout()
            predictions = zero_predictions()
            targets = empty_targets()
            mask = torch.ones(1, 2, dtype=torch.bool)
            changed = targets.clone()
            held = layout.held_out.nonzero().flatten()
            changed[..., held] = 1.0
            supervised_config = MotifLossConfig(supervise_held_out=True)

        with when("the held-out change is scored with supervision enabled"):
            excluded = motif_loss(predictions, targets, mask, layout)
            included = motif_loss(
                predictions, targets, mask, layout, config=supervised_config
            )
            supervised = motif_loss(
                predictions, changed, mask, layout, config=supervised_config
            )

        with then("the formerly held-out channels add count and respond to targets"):
            assert included.count > excluded.count
            assert not torch.allclose(included.loss, supervised.loss)
        return

    def test_supervising_held_out_class_channels_includes_them_in_the_loss(self):
        with given("a schema with one supervised and one held-out categorical motif"):
            schema = MotifSchema(
                version=1,
                motifs=(
                    MotifSpec(
                        id="TST-01",
                        name="open_channel",
                        kind=MotifKind.CATEGORICAL,
                        scope=MotifScope.GLOBAL,
                        cardinality=3,
                    ),
                    MotifSpec(
                        id="TST-02",
                        name="held_channel",
                        kind=MotifKind.CATEGORICAL,
                        scope=MotifScope.GLOBAL,
                        cardinality=3,
                        held_out=True,
                    ),
                ),
            )
            layout = build_motif_layout(schema)
            logits = torch.zeros(1, 1, layout.total_outputs)
            logits[..., 3:6] = torch.tensor([0.0, -2.0, -2.0])
            predictions = MotifPredictions(
                logits=logits,
                valid=torch.ones(1, 1, dtype=torch.bool),
                n_positions=torch.ones(1, dtype=torch.long),
            )
            mask = torch.ones(1, 1, dtype=torch.bool)
            targets = torch.zeros(1, 1, layout.n_features)
            changed = targets.clone()
            changed[..., schema.index("TST-02")] = 2.0

        with when("the held-out class target is scored with and without supervision"):
            excluded = motif_loss(predictions, targets, mask, layout)
            supervised = motif_loss(
                predictions,
                changed,
                mask,
                layout,
                config=MotifLossConfig(supervise_held_out=True),
            )

        with then("the held-out categorical channel contributes its own count"):
            assert supervised.count > excluded.count
            assert supervised.loss > excluded.loss
        return


class TestVisibility:
    def test_only_whole_unmasked_boards_are_visible(self):
        with given("a ten-board skip-gram window with one visible board"):
            encoder = TokenStreamEncoder()
            board = chess.Board()
            segments = []
            for _ in range(10):
                segments.append(encoder.encode(board))
                board.push(list(board.legal_moves)[0])
            packed = pack_stream(segments).astype(np.int16)
            config = MaskingConfig(
                p_rect=0.0,
                p_skip_gram=1.0,
                skip_gram_unmask_rate=0.10,
                min_context_segments=8,
            )
            masked, targets, _ = mask_stream(packed, config, np.random.default_rng(0))
            tokens = torch.from_numpy(masked.astype(np.int64))[None]
            target_tensor = torch.from_numpy(targets.astype(np.int64))[None]
            segment_ids = torch.from_numpy(np.cumsum(masked == SEP).astype(np.int64))[
                None
            ]
            padding = torch.ones_like(tokens, dtype=torch.bool)

        with when("fully visible positions are counted"):
            visible = fully_visible_positions(
                tokens, target_tensor, segment_ids, padding, SEGMENT_LEN
            )

        with then("exactly the one untouched board is visible"):
            assert visible.shape == (1, 10)
            assert visible.sum().item() == 1
        return


class TestMetadataLoss:
    def test_missing_result_and_elo_are_masked(self):
        with given("result and Elo targets with missing values"):
            result_logits = torch.zeros(2, 3)
            elo_logits = torch.zeros(2, 2)
            plies_logits = torch.zeros(2, 1)
            metadata = {
                "result": torch.tensor([3, 0]),
                "white_elo": torch.tensor([0, 1600]),
                "black_elo": torch.tensor([0, 0]),
                "n_positions": torch.tensor([10, 20]),
            }

        with when("the metadata loss is computed"):
            result = metadata_loss(
                result_logits,
                elo_logits,
                plies_logits,
                metadata,
                torch.tensor([0, 20]),
                MotifLossConfig(),
            )

        with then("it is finite and reports the present targets"):
            assert torch.isfinite(result.loss)
            assert "result" in result.components
            assert "elo" in result.components
            assert "plies" in result.components
        return
