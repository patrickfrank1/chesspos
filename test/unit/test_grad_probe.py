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
from src.modeling.autoencoder.model import AttentionAutoencoderModel
from src.modeling.masking import MaskingConfig, mask_stream
from src.training.grad_probe import (
    gradient_balance,
    slice_batch,
    summarize_gradients,
)
from src.training.motif_loss import MotifLossConfig
from src.training.objectives import (
    AuxiliaryLossConfig,
    compute_training_loss,
    compute_training_loss_parts,
)


def tiny_model(motif_head: bool = True) -> AttentionAutoencoderModel:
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
        )
    )


def masked_batch(rows: int = 1, seed: int = 0) -> dict[str, Any]:
    encoder = TokenStreamEncoder()
    board = chess.Board()
    segments = []
    for _ in range(4):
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
    batch = {
        "tokens": torch.from_numpy(masked.astype(np.int64))[None],
        "segment_ids": torch.from_numpy(np.cumsum(masked == SEP).astype(np.int64))[
            None
        ],
        "padding_mask": torch.from_numpy(masked != PAD)[None],
        "targets": torch.from_numpy(targets.astype(np.int64))[None],
        "weights": torch.from_numpy(weights)[None],
        "motif_targets": torch.zeros(1, 4, 426),
        "motif_mask": torch.ones(1, 4, dtype=torch.bool),
        "metadata_targets": {
            "result": torch.tensor([0]),
            "white_elo": torch.tensor([1600]),
            "black_elo": torch.tensor([1500]),
            "n_positions": torch.tensor([4]),
        },
        "start_index": torch.tensor([0]),
    }
    if rows > 1:
        batch = {
            key: (
                value.repeat(rows, *([1] * (value.ndim - 1)))
                if isinstance(value, torch.Tensor)
                else {name: item.repeat(rows) for name, item in value.items()}
            )
            for key, value in batch.items()
        }
    return batch


def parsed_config(**overrides: Any) -> AuxiliaryLossConfig:
    values: dict[str, Any] = {
        "alpha": 0.5,
        "alpha_warmup": 0,
        "recon_scale": 2.0,
        "aux_scale": 4.0,
    }
    values.update(overrides)
    return AuxiliaryLossConfig(motif=MotifLossConfig(**values))


class TestObjectiveParts:
    def test_the_weighted_parts_sum_to_the_total(self):
        with given("a motif objective split 50/50 with known scales"):
            model = tiny_model()
            batch = masked_batch()
            config = parsed_config()

        with when("the loss parts are computed"):
            parts = compute_training_loss_parts(model, batch, config, step=0)

        with then("the total is exactly the two weighted terms"):
            assert parts.reconstruction is not None
            assert parts.auxiliary is not None
            assert torch.allclose(
                parts.total, parts.reconstruction + parts.auxiliary, atol=1e-6
            )

        with then("the scaled values are exposed for logging"):
            motif = config.motif
            assert motif is not None
            alpha = motif.alpha_at(0)
            recon = parts.components["mlm"]
            aux = parts.components["aux"]
            assert parts.components["recon_scaled"].item() == pytest.approx(
                float((1.0 - alpha) * recon / motif.recon_scale)
            )
            assert parts.components["aux_scaled"].item() == pytest.approx(
                float(alpha * aux / motif.aux_scale)
            )
        return

    def test_alpha_zero_returns_a_pure_reconstruction_term(self):
        with given("a motif objective with alpha zero"):
            model = tiny_model()
            batch = masked_batch()
            config = parsed_config(alpha=0.0)

        with when("the loss parts are computed"):
            parts = compute_training_loss_parts(model, batch, config, step=0)

        with then("there is no auxiliary term and no rescaling"):
            assert parts.auxiliary is None
            assert parts.reconstruction is not None
            assert torch.equal(parts.total, parts.reconstruction)
            assert torch.equal(
                parts.components["recon_scaled"], parts.components["mlm"]
            )
        return

    def test_component_gradients_add_up_to_the_total_gradient(self):
        with given("a motif objective split 50/50"):
            model = tiny_model()
            batch = masked_batch()
            config = parsed_config()
            parts = compute_training_loss_parts(model, batch, config, step=0)
            reconstruction = parts.reconstruction
            auxiliary = parts.auxiliary
            assert reconstruction is not None
            assert auxiliary is not None
            params = [p for p in model.parameters() if p.requires_grad]

        with when("each part and the total are differentiated"):
            assert reconstruction is not None
            assert auxiliary is not None
            recon_grads = torch.autograd.grad(
                reconstruction, params, retain_graph=True, allow_unused=True
            )
            aux_grads = torch.autograd.grad(
                auxiliary, params, retain_graph=True, allow_unused=True
            )
            total_grads = torch.autograd.grad(parts.total, params, allow_unused=True)

        with then("the component gradients sum to the total gradient"):
            for recon, aux, total in zip(
                recon_grads, aux_grads, total_grads, strict=True
            ):
                if total is None:
                    assert recon is None and aux is None
                    continue
                combined = torch.zeros_like(total)
                if recon is not None:
                    combined = combined + recon
                if aux is not None:
                    combined = combined + aux
                assert torch.allclose(combined, total, atol=1e-6)
        return


class TestSummarizeGradients:
    def test_norms_ratio_and_cosine_are_reported(self):
        with given("two orthogonal gradient vectors"):
            recon = [torch.tensor([3.0, 0.0])]
            aux = [torch.tensor([0.0, 4.0])]

        with when("the gradients are summarized"):
            summary = summarize_gradients(recon, aux)

        with then("the norms, ratio and cosine are exact"):
            assert summary["recon_norm"] == pytest.approx(3.0)
            assert summary["aux_norm"] == pytest.approx(4.0)
            assert summary["ratio"] == pytest.approx(4.0 / 3.0)
            assert summary["cosine"] == pytest.approx(0.0)
        return

    def test_a_zero_reconstruction_gradient_gives_an_infinite_ratio(self):
        with given("no reconstruction gradient and a non-zero auxiliary one"):
            recon = [torch.zeros(3)]
            aux = [torch.ones(3)]

        with when("the gradients are summarized"):
            summary = summarize_gradients(recon, aux)

        with then("the ratio is infinite and the cosine is undefined as zero"):
            assert summary["recon_norm"] == 0.0
            assert summary["aux_norm"] == pytest.approx(3.0**0.5)
            assert summary["ratio"] == float("inf")
            assert summary["cosine"] == 0.0
        return

    def test_missing_gradients_count_as_zero(self):
        with given("a parameter that only the auxiliary term touches"):
            recon = [None, torch.tensor([1.0])]
            aux = [torch.tensor([2.0]), None]

        with when("the gradients are summarized"):
            summary = summarize_gradients(recon, aux)

        with then("both vectors keep their norms"):
            assert summary["recon_norm"] == pytest.approx(1.0)
            assert summary["aux_norm"] == pytest.approx(2.0)
            assert summary["ratio"] == pytest.approx(2.0)
            assert summary["cosine"] == pytest.approx(0.0)
        return


class TestGradientBalance:
    def test_reports_both_terms_and_every_parameter_group(self):
        with given("a tiny motif model and a masked window"):
            model = tiny_model()
            batch = masked_batch()
            config = parsed_config()

        with when("the gradient balance is probed"):
            metrics = gradient_balance(model, batch, config, step=100)

        with then("the global metrics are present and consistent"):
            assert {"recon_norm", "aux_norm", "ratio", "cosine"} <= set(metrics)
            assert metrics["recon_norm"] > 0.0
            assert metrics["aux_norm"] > 0.0
            assert metrics["ratio"] == pytest.approx(
                metrics["aux_norm"] / metrics["recon_norm"]
            )
            assert -1.0 <= metrics["cosine"] <= 1.0

        with then("each parameter group is scored separately"):
            for group in (
                "encoder",
                "bottleneck",
                "decoder",
                "head",
                "motif",
                "metadata_heads",
            ):
                assert f"ratio_{group}" in metrics
                assert f"recon_norm_{group}" in metrics
                assert f"aux_norm_{group}" in metrics
                assert f"cosine_{group}" in metrics
        return

    def test_the_alpha_normalised_ratio_matches_the_unweighted_objectives(self):
        with given("alpha 0.5 and asymmetric reconstruction/auxiliary scales"):
            model = tiny_model()
            batch = masked_batch()
            config = parsed_config(recon_scale=2.0, aux_scale=4.0)

        with when("the gradient balance is probed"):
            metrics = gradient_balance(model, batch, config, step=0)

        with then("the normalised ratio reverses both weights and scales"):
            motif = config.motif
            assert motif is not None
            alpha = motif.alpha_at(0)
            expected = (
                metrics["ratio"]
                * (1.0 - alpha)
                / motif.recon_scale
                * motif.aux_scale
                / alpha
            )
            assert metrics["ratio_normalized"] == pytest.approx(expected, rel=1e-6)
        return

    def test_probing_leaves_gradients_mode_and_rng_untouched(self):
        with given("a model with an existing backward pass"):
            model = tiny_model()
            batch = masked_batch()
            config = parsed_config()
            loss, _ = compute_training_loss(model, batch, config, step=100)
            loss.backward()
            before = {
                name: parameter.grad.clone()
                for name, parameter in model.named_parameters()
                if parameter.grad is not None
            }
            rng_state = torch.get_rng_state().clone()

        with when("the gradient balance is probed"):
            gradient_balance(model, batch, config, step=100)

        with then("parameter gradients are bit-identical"):
            for name, parameter in model.named_parameters():
                if name in before:
                    assert parameter.grad is not None
                    assert torch.equal(parameter.grad, before[name])

        with then("the model stays in training mode and the RNG is restored"):
            assert model.training is True
            assert torch.equal(torch.get_rng_state(), rng_state)
        return

    def test_the_probe_can_be_capped_to_a_sub_batch(self):
        with given("a two-row batch and a one-row probe cap"):
            model = tiny_model()
            batch = masked_batch(rows=2)
            config = parsed_config()

        with when("the gradient balance is probed with max_rows=1"):
            metrics = gradient_balance(model, batch, config, step=100, max_rows=1)

        with then("the probe still reports finite metrics"):
            assert torch.isfinite(torch.tensor(metrics["ratio"]))
            assert metrics["recon_norm"] > 0.0
            assert metrics["aux_norm"] > 0.0
        return


class TestSliceBatch:
    def test_slices_every_row_tensor_and_metadata_entry(self):
        with given("a two-row batch"):
            batch = masked_batch(rows=2)

        with when("the batch is capped to one row"):
            sliced = slice_batch(batch, 1)

        with then("every row-aligned tensor keeps one row"):
            assert sliced["tokens"].shape[0] == 1
            assert sliced["segment_ids"].shape[0] == 1
            assert sliced["padding_mask"].shape[0] == 1
            assert sliced["targets"].shape[0] == 1
            assert sliced["weights"].shape[0] == 1
            assert sliced["motif_targets"].shape[0] == 1
            assert sliced["motif_mask"].shape[0] == 1
            assert sliced["start_index"].shape[0] == 1
            assert sliced["metadata_targets"]["result"].shape[0] == 1
        return

    def test_a_cap_above_the_batch_size_is_a_no_op(self):
        with given("a one-row batch"):
            batch = masked_batch(rows=1)

        with when("the batch is capped to eight rows"):
            sliced = slice_batch(batch, 8)

        with then("the same rows are returned"):
            assert torch.equal(sliced["tokens"], batch["tokens"])
        return
