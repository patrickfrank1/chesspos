from __future__ import annotations

from typing import Any

import chess
import numpy as np
import pytest
import torch

from bdd import given, then, when
from src.dataset.motifs import MotifKind
from src.dataset.token_stream import (
    PAD,
    SEP,
    VOCAB_SIZE,
    TokenStreamEncoder,
    pack_stream,
)
from src.modeling.autoencoder.config import AttentionAutoencoderConfig
from src.modeling.autoencoder.model import AttentionAutoencoderModel
from src.modeling.autoencoder.motif_readout import build_motif_layout
from src.modeling.masking import MaskingConfig, mask_stream
from src.training.motif_probe import (
    motif_probe,
    summarize_channel_aucs,
)


def tiny_model(
    motif_head: bool = True, motif_input: str = "latent"
) -> AttentionAutoencoderModel:
    return AttentionAutoencoderModel(
        AttentionAutoencoderConfig(
            vocab_size=VOCAB_SIZE,
            d_model=16,
            n_heads=2,
            n_layers=1,
            n_decoder_layers=1,
            d_ff=32,
            dropout=0.0,
            max_seq_len=512,
            max_segments=8,
            latent_dim=8,
            motif_head=motif_head,
            motif_hidden=16,
            motif_input=motif_input,
        )
    )


def motif_batch(seed: int = 0, positions: int = 6) -> dict[str, Any]:
    encoder = TokenStreamEncoder()
    board = chess.Board()
    segments = []
    for _ in range(positions):
        segments.append(encoder.encode(board))
        board.push(list(board.legal_moves)[0])
    packed = pack_stream(segments)
    masking = MaskingConfig(
        p_rect=1.0,
        p_random=0.0,
        p_board=0.0,
        p_span=0.0,
        p_skip_gram=0.0,
        rect_min_rate=0.30,
        rect_max_rate=0.30,
    )
    masked, targets, weights = mask_stream(packed, masking, np.random.default_rng(seed))
    motif_targets = torch.zeros(1, positions, 426)
    motif_targets[:, :, binary_channel()] = torch.tensor(
        [1.0, 0.0] * (positions // 2), dtype=torch.float32
    )[:positions]
    motif_targets[:, :, heldout_binary_channel()] = torch.tensor(
        [0.0, 1.0] * (positions // 2), dtype=torch.float32
    )[:positions]
    return {
        "tokens": torch.from_numpy(masked.astype(np.int64))[None],
        "segment_ids": torch.from_numpy(np.cumsum(masked == SEP).astype(np.int64))[
            None
        ],
        "padding_mask": torch.from_numpy(masked != PAD)[None],
        "targets": torch.from_numpy(targets.astype(np.int64))[None],
        "weights": torch.from_numpy(weights)[None],
        "motif_targets": motif_targets,
        "motif_mask": torch.ones(1, positions, dtype=torch.bool),
        "metadata_targets": {
            "result": torch.tensor([0]),
            "white_elo": torch.tensor([1600]),
            "black_elo": torch.tensor([1500]),
            "n_positions": torch.tensor([positions]),
        },
        "start_index": torch.tensor([0]),
    }


def binary_channels() -> list[int]:
    layout = build_motif_layout()
    return [
        int(channel)
        for channel, kind in zip(
            layout.scalar_channels.tolist(), layout.scalar_kinds, strict=True
        )
        if kind is MotifKind.BINARY
    ]


def heldout_binary_channels() -> list[int]:
    layout = build_motif_layout()
    return [channel for channel in binary_channels() if bool(layout.held_out[channel])]


def supervised_binary_channels() -> list[int]:
    layout = build_motif_layout()
    return [
        channel for channel in binary_channels() if not bool(layout.held_out[channel])
    ]


def binary_channel() -> int:
    return supervised_binary_channels()[0]


def heldout_binary_channel() -> int:
    return heldout_binary_channels()[0]


class TestSummarizeChannelAucs:
    def test_macro_auc_and_share_above_chance(self):
        with given("one separating, one chance and one inverted channel"):
            scores = np.array(
                [
                    [0.9, 0.5, 0.1],
                    [0.8, 0.5, 0.2],
                    [0.1, 0.5, 0.9],
                    [0.2, 0.5, 0.8],
                ]
            )
            labels = np.array(
                [
                    [1, 1, 1],
                    [1, 0, 1],
                    [0, 1, 0],
                    [0, 0, 0],
                ]
            )
            held_out = np.array([False, False, False])
            names = (
                "MAT-01:material_total:white:0",
                "MAT-03:piece_count:white:0",
                "MAT-04:minor_balance:white:0",
            )

        with when("the channel AUCs are summarized"):
            summary = summarize_channel_aucs(
                scores, labels, held_out, names, min_positives=2
            )

        with then("the macro average and improvement share are exact"):
            assert summary["macro_auc"] == pytest.approx(0.5)
            assert summary["share_above_chance"] == pytest.approx(1.0 / 3.0)
            assert summary["n_features"] == 3.0
        return

    def test_held_out_channels_are_reported_separately(self):
        with given("two supervised channels and one held-out channel"):
            scores = np.array(
                [
                    [0.9, 0.4, 0.7],
                    [0.8, 0.6, 0.6],
                    [0.1, 0.4, 0.7],
                    [0.2, 0.6, 0.6],
                ]
            )
            labels = np.array(
                [
                    [1, 1, 1],
                    [1, 0, 0],
                    [0, 1, 1],
                    [0, 0, 0],
                ]
            )
            held_out = np.array([False, False, True])
            names = (
                "MAT-01:a:white:0",
                "MAT-02:b:white:0",
                "TAC-17:overloaded_defenders:white:0",
            )

        with when("the channel AUCs are summarized"):
            summary = summarize_channel_aucs(
                scores, labels, held_out, names, min_positives=2
            )

        with then("the held-out channel is excluded from the supervised macro"):
            assert summary["macro_auc"] == pytest.approx(0.5)
            assert summary["n_features"] == 2.0

        with then("the held-out channel has its own average"):
            assert summary["heldout_macro_auc"] == pytest.approx(1.0)
            assert summary["heldout_n_features"] == 1.0
        return

    def test_family_aucs_group_channels_by_motif_family(self):
        with given("two MAT channels and one PAW channel"):
            scores = np.array(
                [
                    [0.9, 0.8, 0.1],
                    [0.8, 0.9, 0.2],
                    [0.1, 0.2, 0.9],
                    [0.2, 0.1, 0.8],
                ]
            )
            labels = np.array(
                [
                    [1, 1, 1],
                    [1, 1, 1],
                    [0, 0, 0],
                    [0, 0, 0],
                ]
            )
            held_out = np.array([False, False, False])
            names = (
                "MAT-01:a:white:0",
                "MAT-02:b:white:0",
                "PAW-03:c:white:0",
            )

        with when("the channel AUCs are summarized"):
            summary = summarize_channel_aucs(
                scores, labels, held_out, names, min_positives=2
            )

        with then("the family means are reported"):
            assert summary["family_MAT_auc"] == pytest.approx(1.0)
            assert summary["family_PAW_auc"] == pytest.approx(0.0)
        return

    def test_channels_without_both_classes_are_skipped(self):
        with given("one constant-label channel and one mixed channel"):
            scores = np.array([[0.9], [0.8], [0.1], [0.2], [0.3], [0.4]])
            labels = np.array([[1], [1], [1], [1], [1], [1]])
            held_out = np.array([False])
            names = ("MAT-01:a:white:0",)

        with when("the channel AUCs are summarized"):
            summary = summarize_channel_aucs(
                scores, labels, held_out, names, min_positives=2
            )

        with then("the degenerate channel is not scored"):
            assert summary["n_features"] == 0.0
            assert np.isnan(summary["macro_auc"])
            assert np.isnan(summary["share_above_chance"])
        return


class TestMotifProbe:
    def test_probe_scores_only_binary_channels_with_signal(self):
        with given("a tiny motif model and a window with two varying channels"):
            model = tiny_model()
            batch = motif_batch()

        with when("the motif probe runs"):
            metrics = motif_probe(model, [batch], torch.device("cpu"), min_positives=1)

        with then("only the supervised varying channel is scored"):
            assert metrics["n_features"] == 1.0
            assert 0.0 <= metrics["macro_auc"] <= 1.0
            assert 0.0 <= metrics["share_above_chance"] <= 1.0

        with then("the held-out varying channel has its own entry"):
            assert metrics["heldout_n_features"] == 1.0
            assert 0.0 <= metrics["heldout_macro_auc"] <= 1.0
        return

    def test_masking_does_not_change_the_probe(self):
        with given("the same gold window under two different masks"):
            model = tiny_model()
            first = motif_batch(seed=0)
            second = motif_batch(seed=3)

        with when("the motif probe runs on both"):
            first_metrics = motif_probe(
                model, [first], torch.device("cpu"), min_positives=1
            )
            second_metrics = motif_probe(
                model, [second], torch.device("cpu"), min_positives=1
            )

        with then("the clean-token predictions are identical"):
            assert first_metrics["macro_auc"] == pytest.approx(
                second_metrics["macro_auc"]
            )
            assert first_metrics["heldout_macro_auc"] == pytest.approx(
                second_metrics["heldout_macro_auc"]
            )
        return

    def test_probe_restores_the_training_mode(self):
        with given("a model in training mode"):
            model = tiny_model()
            model.train()
            batch = motif_batch()

        with when("the motif probe runs"):
            motif_probe(model, [batch], torch.device("cpu"), min_positives=1)

        with then("the model is still training"):
            assert model.training is True
        return

    def test_probe_requires_a_motif_head(self):
        with given("a model built without the motif readout"):
            model = tiny_model(motif_head=False)
            batch = motif_batch()

        with when("the motif probe runs"):
            with pytest.raises(ValueError, match="motif"):
                motif_probe(model, [batch], torch.device("cpu"))

        with then("the error is raised before any prediction"):
            assert model.motif is None
        return


class TestSuperviseHeldOutProbe:
    def test_probe_counts_formerly_held_out_channels_when_supervising_all(self):
        with given("a window with one supervised and one held-out varying channel"):
            model = tiny_model()
            batch = motif_batch()

        with when("the probe runs with held-out supervision enabled"):
            metrics = motif_probe(
                model,
                [batch],
                torch.device("cpu"),
                min_positives=1,
                supervise_held_out=True,
            )

        with then("both varying channels join the supervised macro"):
            assert metrics["n_features"] == 2.0
            assert metrics["heldout_n_features"] == 0.0
            assert 0.0 <= metrics["macro_auc"] <= 1.0
        return

    def test_probe_keeps_the_held_out_split_by_default(self):
        with given("a window with one supervised and one held-out varying channel"):
            model = tiny_model()
            batch = motif_batch()

        with when("the probe runs without the flag"):
            metrics = motif_probe(model, [batch], torch.device("cpu"), min_positives=1)

        with then("the two channels are still reported separately"):
            assert metrics["n_features"] == 1.0
            assert metrics["heldout_n_features"] == 1.0
        return


class TestPositionMotifProbe:
    def test_probe_follows_the_position_readout(self):
        with given("a position-mode model and a window with varying channels"):
            model = tiny_model(motif_input="position")
            batch = motif_batch()

        with when("the motif probe runs"):
            metrics = motif_probe(model, [batch], torch.device("cpu"), min_positives=1)

        with then("it scores the per-position features"):
            assert metrics["n_features"] == 1.0
            assert 0.0 <= metrics["macro_auc"] <= 1.0
        return


class TestProbeChannelAlignment:
    def test_binary_channels_are_scalar_logit_positions(self):
        from src.training.motif_probe import _binary_channels

        with given("the default motif layout"):
            layout = build_motif_layout()

        with when("the probe binary channels are selected"):
            positions, names = _binary_channels(layout)

        with then("they index the scalar logits, not the schema"):
            assert positions
            assert max(positions) < layout.n_scalar
            for position, name in zip(positions, names, strict=True):
                channel = int(layout.scalar_channels[position])
                assert layout.schema.channels[channel].name == name
                assert layout.schema.channels[channel].kind is MotifKind.BINARY
        return

    def test_probe_targets_follow_the_schema_channel_ids(self):
        from src.training.motif_probe import (
            _binary_channels,
            _binary_target_channels,
        )

        with given("the default motif layout, whose scalar positions are compacted"):
            layout = build_motif_layout()

        with when("the probe selects its binary target channels"):
            positions, _ = _binary_channels(layout)
            target_channels = _binary_target_channels(layout)

        with then("it uses the schema channel id of each scalar logit"):
            assert target_channels.tolist() == [
                int(layout.scalar_channels[position]) for position in positions
            ]

        with then("that mapping is not the identity, so the bug is observable"):
            assert target_channels.tolist() != positions
        return

    def test_probe_scores_logits_against_their_own_labels(self):
        from types import SimpleNamespace

        from src.training.motif_probe import motif_probe

        class _Predictions:
            def __init__(self, logits: torch.Tensor, valid: torch.Tensor) -> None:
                self.logits = logits
                self.valid = valid

        class _SpyModel(torch.nn.Module):
            """Logits keyed by schema channel id, so misalignment shows up."""

            def __init__(self, layout) -> None:
                super().__init__()
                self.motif = SimpleNamespace(layout=layout)
                self.config = SimpleNamespace(motif_input="latent")
                self._channels = layout.scalar_channels

            def encode_latent(self, tokens, segment_ids, padding_mask):
                return torch.zeros(tokens.shape[0], 8)

            def predict_motifs(self, features, segment_ids):
                slots = 8
                index = torch.arange(slots).view(1, slots, 1)
                wanted = (self._channels.view(1, 1, -1) % 4) == (index % 4)
                scalar = wanted.float() * 2.0 - 1.0
                scalar = scalar * 5.0
                pad = features.new_zeros(
                    features.shape[0],
                    slots,
                    self.motif.layout.total_outputs - self.motif.layout.n_scalar,
                )
                valid = torch.ones(features.shape[0], slots, dtype=torch.bool)
                return _Predictions(torch.cat([scalar, pad], dim=-1), valid)

        with given("a model that encodes the schema channel id into its logits"):
            layout = build_motif_layout()
            model = _SpyModel(layout)
            batch = motif_batch(positions=8)
            targets = torch.zeros(1, 8, layout.n_features)
            for channel in range(layout.n_features):
                for position in range(8):
                    targets[0, position, channel] = float(
                        (position % 4) == (channel % 4)
                    )
            batch["motif_targets"] = targets
            batch["motif_mask"] = torch.ones(1, 8, dtype=torch.bool)

        with when("the motif probe scores the head"):
            metrics = motif_probe(model, [batch], torch.device("cpu"), min_positives=1)

        with then("every channel is separated, so the labels were not scrambled"):
            assert metrics["macro_auc"] == pytest.approx(1.0)
            assert metrics["share_above_chance"] == pytest.approx(1.0)
        return
