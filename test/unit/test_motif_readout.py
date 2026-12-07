from __future__ import annotations

import torch

from bdd import given, then, when
from src.dataset.motifs import MotifSchema
from src.modeling.autoencoder.motif_readout import (
    MotifReadout,
    build_motif_layout,
    predict_motifs,
)


def packed_segment_ids(n_positions: int, batch: int = 1) -> torch.Tensor:
    """Build segment ids that look like a real packed stream.

    Position 0 gets id 0, position 1 id 1, ... and the closing SEP that ends
    the last position increments the id once more, so ``max`` is the number of
    positions, exactly as ``collate_windows`` produces it.
    """
    ids = [0] + [0] * 66
    for position in range(1, n_positions):
        ids.extend([position] * 67)
    ids.append(n_positions)
    return torch.tensor(ids, dtype=torch.long).unsqueeze(0).expand(batch, -1)


class TestMotifLayout:
    def test_schema_expands_to_scalar_and_class_outputs(self):
        with given("the frozen v1 motif schema"):
            schema = MotifSchema.default()

        with when("the readout layout is built"):
            layout = build_motif_layout(schema)

        with then("the 426 channels split into 415 scalars and 11 class heads"):
            assert layout.n_features == 426
            assert layout.n_scalar == 415
            assert len(layout.class_channels) == 11
            assert layout.total_outputs == 415 + sum(layout.class_cardinalities)
            assert layout.scalar_channels.dtype == torch.long
            assert layout.held_out.shape == (426,)
            assert layout.held_out.any()
        return


class TestMotifReadout:
    def test_predicts_one_slot_per_position(self):
        with given("a readout, two windows and a three-position batch"):
            readout = MotifReadout(8, 16, 8)
            latent = torch.randn(2, 8)
            segment_ids = packed_segment_ids(3, batch=2)

        with when("motifs are predicted from the bottleneck"):
            predictions = predict_motifs(readout, latent, segment_ids)

        with then("every position gets a full channel vector"):
            assert predictions.logits.shape == (
                2,
                3,
                readout.layout.total_outputs,
            )
            assert predictions.valid.all()
            assert predictions.n_positions.tolist() == [3, 3]
        return

    def test_zero_film_starts_as_the_shared_trunk(self):
        with given("a readout whose FiLM weights are zero"):
            readout = MotifReadout(8, 16, 8).eval()
            latent = torch.randn(2, 8)
            segment_ids = packed_segment_ids(3, batch=2)

        with when("the same latent is read at every slot"):
            predictions = predict_motifs(readout, latent, segment_ids)
            expected = readout.head(readout.trunk(latent))

        with then("all slots agree with the unharmed shared trunk"):
            for slot in range(3):
                assert torch.allclose(predictions.logits[:, slot], expected, atol=1e-6)
        return

    def test_rejects_slots_beyond_the_table(self):
        with given("a readout with an eight-slot FiLM table"):
            readout = MotifReadout(8, 16, 8)
            latent = torch.randn(1, 8)

        with when("an out-of-range slot is requested"):
            error = None
            try:
                readout(latent, torch.tensor([8]))
            except ValueError as exc:
                error = exc

        with then("the readout raises a clear error"):
            assert error is not None
        return
