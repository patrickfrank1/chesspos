from __future__ import annotations

from typing import Any

import chess
import numpy as np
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
from src.modeling.autoencoder.model import AttentionAutoencoderModel
from src.modeling.masking import IGNORE_INDEX, MaskingConfig, mask_stream
from src.run.train_masked_transformer import calibrate_motif_scales
from src.training.motif_loss import MotifLossConfig
from src.training.objectives import AuxiliaryLossConfig, compute_training_loss


def tiny_model(max_seq_len: int = 512) -> AttentionAutoencoderModel:
    return AttentionAutoencoderModel(
        AttentionAutoencoderConfig(
            vocab_size=VOCAB_SIZE,
            d_model=16,
            n_heads=2,
            n_layers=1,
            n_decoder_layers=1,
            d_ff=32,
            dropout=0.0,
            max_seq_len=max_seq_len,
            max_segments=max(8, max_seq_len // 64),
            latent_dim=8,
            motif_head=True,
            motif_hidden=16,
        )
    )


def short_masked_batch() -> dict[str, Any]:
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
    batch = {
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
    return batch


class TestMotifTrainingLoss:
    def test_short_masked_window_gets_a_clean_view(self):
        with given("a short window whose boards are all partially masked"):
            model = tiny_model()
            batch = short_masked_batch()
            config = AuxiliaryLossConfig(
                motif=MotifLossConfig(alpha=0.5, alpha_warmup=0)
            )

        with when("the training loss is computed"):
            loss, components = compute_training_loss(model, batch, config, step=0)

        with then("the motif and metadata components are present"):
            assert torch.isfinite(loss)
            assert {"mlm", "motif", "meta", "aux", "alpha"} <= set(components)
            assert components["motif"].item() > 0.0
            assert components["meta"].item() >= 0.0

        with when("the total loss is differentiated"):
            loss.backward()

        with then("gradients reach the encoder and motif readout"):
            assert model.motif is not None
            assert model.motif.head.weight.grad is not None
            assert model.motif.film.weight.grad is not None
            assert model.encoder.embedding.token_embedding.weight.grad is not None
        return

    def test_disabling_the_clean_view_removes_short_window_signal(self):
        with given("a short window with only partial boards visible"):
            model = tiny_model()
            batch = short_masked_batch()
            config = AuxiliaryLossConfig(
                motif=MotifLossConfig(
                    alpha=0.5,
                    alpha_warmup=0,
                    short_clean=False,
                )
            )

        with when("the training loss is computed"):
            _, components = compute_training_loss(model, batch, config, step=0)

        with then("the masked short positions contribute no motif loss"):
            assert components["motif"].item() == 0.0
        return

    def test_alpha_zero_reduces_to_reconstruction(self):
        with given("a motif-enabled model and alpha zero"):
            model = tiny_model()
            batch = short_masked_batch()
            config = AuxiliaryLossConfig(
                motif=MotifLossConfig(alpha=0.0, alpha_warmup=0)
            )

        with when("the training loss is computed"):
            loss, components = compute_training_loss(model, batch, config, step=0)

        with then("the total is exactly the reconstruction term"):
            assert torch.allclose(loss, components["mlm"], atol=1e-6)
            assert components["alpha"].item() == 0.0
        return

    def test_scale_calibration_sets_both_normalisers(self):
        with given("a tiny motif model and one calibration batch"):
            model = tiny_model()
            batch = short_masked_batch()
            config = AuxiliaryLossConfig(
                motif=MotifLossConfig(alpha=0.5, alpha_warmup=0)
            )

        with when("the scales are calibrated"):
            calibrated = calibrate_motif_scales(
                model,
                [batch],
                config,
                torch.device("cpu"),
                1,
                log=lambda message: None,
            )

        with then("both reference scales are positive"):
            assert calibrated.motif is not None
            assert calibrated.motif.recon_scale > 0
            assert calibrated.motif.aux_scale > 0
        return

    def test_metadata_heads_are_wired(self):
        with given("a motif-enabled model"):
            model = tiny_model()
            latent = torch.randn(2, 8)

        with when("metadata is predicted"):
            output = model.predict_metadata(latent)

        with then("all three game-level heads are present"):
            assert output["result"].shape == (2, 3)
            assert output["elo"].shape == (2, 2)
            assert output["plies"].shape == (2, 1)
        return


def _masked_row(positions: int, seed: int):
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
    return mask_stream(packed, masking, np.random.default_rng(seed))


def mixed_short_long_batch() -> dict[str, Any]:
    short_masked, short_targets, short_weights = _masked_row(3, 0)
    long_masked, long_targets, long_weights = _masked_row(10, 1)
    width = long_masked.size
    tokens = np.full((2, width), PAD, dtype=np.int64)
    tokens[0, : short_masked.size] = short_masked
    tokens[1] = long_masked
    targets = np.full((2, width), IGNORE_INDEX, dtype=np.int64)
    targets[0, : short_targets.size] = short_targets
    targets[1] = long_targets
    weights = np.zeros((2, width), dtype=np.float32)
    weights[0, : short_weights.size] = short_weights
    weights[1] = long_weights

    def plain(value):
        return torch.from_numpy(value)

    return {
        "tokens": plain(tokens),
        "segment_ids": plain(np.cumsum(tokens == SEP, axis=1)),
        "padding_mask": plain(tokens != PAD),
        "targets": plain(targets),
        "weights": plain(weights),
        "motif_targets": torch.zeros(2, 10, 426),
        "motif_mask": torch.ones(2, 10, dtype=torch.bool),
        "metadata_targets": {
            "result": torch.tensor([0, 1]),
            "white_elo": torch.tensor([1600, 1500]),
            "black_elo": torch.tensor([1500, 1600]),
            "n_positions": torch.tensor([3, 10]),
        },
        "start_index": torch.tensor([0, 0]),
    }


class TestMixedWindowLengths:
    def test_a_short_window_inside_a_long_batch_keeps_the_clean_view(self):
        with given("a batch with one 3-position and one 10-position window"):
            model = tiny_model(max_seq_len=1024)
            batch = mixed_short_long_batch()
            config = AuxiliaryLossConfig(
                motif=MotifLossConfig(alpha=0.5, alpha_warmup=0)
            )

        with when("the training loss is computed"):
            loss, components = compute_training_loss(model, batch, config, step=0)

        with then("the short clean view aligns with the batch-wide target width"):
            assert torch.isfinite(loss)
            assert components["motif"].item() > 0.0

        with when("the total loss is differentiated"):
            loss.backward()

        with then("the motif readout receives gradients"):
            assert model.motif is not None
            assert model.motif.head.weight.grad is not None
        return


class TestTargetWidth:
    def test_targets_wider_than_the_readout_are_trimmed(self):
        with given("a 3-position window with 12-column motif targets"):
            model = tiny_model()
            batch = short_masked_batch()
            batch["motif_targets"] = torch.zeros(1, 12, 426)
            batch["motif_mask"] = torch.ones(1, 12, dtype=torch.bool)
            config = AuxiliaryLossConfig(
                motif=MotifLossConfig(alpha=0.5, alpha_warmup=0)
            )

        with when("the training loss is computed"):
            loss, components = compute_training_loss(model, batch, config, step=0)

        with then("the padded target columns are ignored"):
            assert torch.isfinite(loss)
            assert components["motif"].item() > 0.0
        return


class TestMotifLossChannelAlignment:
    def test_scalar_targets_are_selected_with_scalar_channels(self):
        from src.dataset.motifs import MotifKind
        from src.modeling.autoencoder.motif_readout import (
            MotifPredictions,
            build_motif_layout,
        )
        from src.training.motif_loss import motif_loss

        with given("a readout layout whose scalar positions are compacted"):
            layout = build_motif_layout()
            n_scalar = layout.n_scalar

        with when("every scalar logit agrees with the label of its own channel"):
            index = torch.arange(n_scalar)
            positive = index % 3 == 0
            logits = torch.zeros(1, 1, layout.total_outputs)
            logits[0, 0, :n_scalar] = torch.where(
                positive, torch.tensor(20.0), torch.tensor(-20.0)
            )
            targets = torch.zeros(1, 1, layout.n_features)
            targets[0, 0, layout.scalar_channels] = positive.float()
            predictions = MotifPredictions(
                logits=logits,
                valid=torch.ones(1, 1, dtype=torch.bool),
                n_positions=torch.ones(1, dtype=torch.long),
            )
            result = motif_loss(
                predictions,
                targets,
                torch.ones(1, 1, dtype=torch.bool),
                layout,
                config=MotifLossConfig(),
            )

        with then("the binary loss is zero, so no channel is scrambled"):
            assert len(layout.scalar_kinds) == n_scalar
            assert any(kind is MotifKind.BINARY for kind in layout.scalar_kinds)
            assert float(result.components["binary"]) < 1e-3
        return
