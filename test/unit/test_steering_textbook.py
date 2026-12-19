"""BDD tests for verified textbook board generators."""

from __future__ import annotations

import numpy as np

from bdd import given, then, when
from src.dataset.motifs import MotifSchema, extract_features
from src.search.steering_sampling import deduplicate_indices
from src.search.steering_textbook import (
    TEXTBOOK_MOTIFS,
    generate_textbook_pairs,
)


def _mapping() -> dict[str, list[int]]:
    schema = MotifSchema.default()
    mapping: dict[str, list[int]] = {}
    for index, channel in enumerate(schema.channels):
        mapping.setdefault(channel.motif_id, []).append(index)
    return mapping


def test_textbook_generators_make_verified_positive_and_negative_boards():
    with given("the motif schema and textbook motif list"):
        schema = MotifSchema.default()
        mapping = _mapping()
        rng = np.random.default_rng(13)

    with when("two positive/negative pairs are generated for each motif"):
        pairs = {
            motif_id: generate_textbook_pairs(motif_id, rng, schema, mapping, 2)
            for motif_id in TEXTBOOK_MOTIFS
        }

    with then("every board is valid and carries the opposite target label"):
        for motif_id, (positives, negatives) in pairs.items():
            columns = mapping[motif_id]
            assert len(positives) == 2
            assert len(negatives) == 2
            for board in positives:
                assert board.is_valid()
                assert extract_features(board, schema)[columns].sum() > 0
            for board in negatives:
                assert board.is_valid()
                assert extract_features(board, schema)[columns].sum() == 0
        return


def test_textbook_generation_is_deterministic_for_a_fixed_seed():
    with given("the same motif, seed and schema"):
        schema = MotifSchema.default()
        mapping = _mapping()

    with when("the same pair is generated twice"):
        first = generate_textbook_pairs(
            "MAT-06", np.random.default_rng(5), schema, mapping, 2
        )
        second = generate_textbook_pairs(
            "MAT-06", np.random.default_rng(5), schema, mapping, 2
        )

    with then("the generated FEN lists match"):
        assert [board.fen() for board in first[0]] == [
            board.fen() for board in second[0]
        ]
        assert [board.fen() for board in first[1]] == [
            board.fen() for board in second[1]
        ]
        return


def test_deduplicate_indices_helper_is_importable():
    with given("a short key list with a duplicate"):
        keys = ["x", "y", "x"]

    with when("duplicate indices are removed"):
        kept = deduplicate_indices(keys)

    with then("the first occurrences remain"):
        assert kept.tolist() == [0, 1]
        return
