from __future__ import annotations

from typing import Any

import chess
import numpy as np
import pytest
import torch

from bdd import given, then, when
from src.dataset.token_stream import (
    PAD,
    SEP,
    VOCAB_SIZE,
    TokenStreamEncoder,
    pack_stream,
)
from src.modeling.autoencoder.config import AttentionAutoencoderConfig
from src.modeling.autoencoder.model import (
    AttentionAutoencoderModel,
    pool_position_hidden,
)
from src.modeling.masking import MaskingConfig, mask_stream
from src.training.motif_loss import MotifLossConfig
from src.training.objectives import AuxiliaryLossConfig, compute_training_loss


def tiny_model(motif_input: str = "position") -> AttentionAutoencoderModel:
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
            motif_head=True,
            motif_hidden=16,
            motif_input=motif_input,
        )
    )


def short_batch() -> dict[str, Any]:
    encoder = TokenStreamEncoder()
    board = chess.Board()
    segments = []
    for _ in range(3):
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
    masked, targets, weights = mask_stream(packed, masking, np.random.default_rng(0))
    return {
        "tokens": torch.from_numpy(masked.astype(np.int64))[None],
        "segment_ids": torch.from_numpy(np.cumsum(masked == SEP).astype(np.int64))[
            None
        ],
        "padding_mask": torch.from_numpy(masked != PAD)[None],
        "targets": torch.from_numpy(targets.astype(np.int64))[None],
        "weights": torch.from_numpy(weights)[None],
        "motif_targets": torch.zeros(1, 3, 426),
        "motif_mask": torch.ones(1, 3, dtype=torch.bool),
        "metadata_targets": {
            "result": torch.tensor([0]),
            "white_elo": torch.tensor([1600]),
            "black_elo": torch.tensor([1500]),
            "n_positions": torch.tensor([3]),
        },
        "start_index": torch.tensor([0]),
    }


class TestPositionPooling:
    def test_pools_each_segment_to_its_mean(self):
        with given("two segments with different hidden rows"):
            hidden = torch.tensor(
                [
                    [
                        [1.0, 2.0],
                        [3.0, 4.0],
                        [10.0, 20.0],
                        [30.0, 40.0],
                        [50.0, 60.0],
                        [0.0, 0.0],
                    ]
                ]
            )
            segment_ids = torch.tensor([[0, 0, 1, 1, 1, 2]])
            padding = torch.tensor([[True, True, True, True, True, False]])

        with when("the position hidden states are pooled"):
            pooled = pool_position_hidden(hidden, segment_ids, padding)

        with then("each slot is the mean over its own tokens only"):
            assert torch.allclose(pooled[0, 0], torch.tensor([2.0, 3.0]))
            assert torch.allclose(pooled[0, 1], torch.tensor([30.0, 40.0]))
        return


class TestPositionMotifMode:
    def test_head_width_follows_the_encoder_width(self):
        with given("a position-mode model and a default latent-mode model"):
            position_model = tiny_model("position")
            latent_model = tiny_model("latent")

        with then("the position head reads d_model and the latent head reads z"):
            assert position_model.motif is not None
            assert latent_model.motif is not None
            assert position_model.motif.trunk[0].in_features == 16
            assert latent_model.motif.trunk[0].in_features == 8
        return

    def test_predictions_cover_every_position(self):
        with given("a position-mode model and three pooled positions"):
            model = tiny_model("position")
            model.eval()
            positions = torch.randn(2, 3, 16)
            segment_ids = torch.tensor(
                [[0] * 67 + [1] + [1] * 67 + [2] + [2] * 67 + [3]] * 2
            )

        with when("motifs are predicted from the position features"):
            predictions = model.predict_motifs(positions, segment_ids)
            readout = model.motif
            assert readout is not None
            expected = readout.layout.total_outputs

        with then("there is one prediction per slot"):
            assert predictions.logits.shape == (2, 3, expected)
            assert predictions.valid.all()
        return

    def test_training_loss_and_gradients_flow_through_the_position_path(self):
        with given("a short window and a position-mode objective"):
            model = tiny_model("position")
            batch = short_batch()
            config = AuxiliaryLossConfig(
                motif=MotifLossConfig(alpha=0.5, alpha_warmup=0)
            )

        with when("the training loss is computed and differentiated"):
            loss, components = compute_training_loss(model, batch, config, step=0)
            assert torch.isfinite(loss)
            assert components["motif"].item() > 0.0
            loss.backward()

        with then("gradients reach the encoder and the position head"):
            assert model.motif is not None
            assert model.encoder.embedding.token_embedding.weight.grad is not None
            assert model.motif.trunk[0].weight.grad is not None
        return

    def test_latent_mode_is_the_default(self):
        with given("a model built without an explicit motif input"):
            model = tiny_model("latent")

        with then("the readout expects the window latent width"):
            assert model.config.motif_input == "latent"
            assert model.motif is not None
            assert model.motif.trunk[0].in_features == 8
        return

    def test_an_unknown_motif_input_is_rejected(self):
        with given("an invalid motif input mode"):
            with pytest.raises(ValueError, match="motif_input"):
                tiny_model("decoder")

        with then("the configuration fails before building"):
            pass
        return
