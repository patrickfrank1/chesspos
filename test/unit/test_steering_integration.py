"""BDD tests for steering-vector catalogue and query composition."""

from __future__ import annotations

import numpy as np
import pytest

from bdd import given, then, when
from src.search.steering import (
    SteeringCatalog,
    SteeringChoice,
    parse_steering_specs,
)
from src.search.steering_vectors import SteeringVectorRow


def _row(
    vector_id: str,
    code: str,
    kind: str,
    representation: str,
    vector: np.ndarray,
    *,
    name: str = "concept",
    description: str = "Yes/no: a test concept.",
) -> SteeringVectorRow:
    return SteeringVectorRow(
        vector_id=vector_id,
        code=code,
        kind=kind,
        name=name,
        description=description,
        family="test",
        representation=representation,
        method="logistic",
        vector=np.asarray(vector, dtype=np.float32),
        intercept=0.0,
        n_pos=10,
        n_neg=10,
        source="test",
        sample_cap=2500,
        val_auroc=0.9,
        val_ap=0.8,
        search_delta=0.3,
        decode_delta=None,
        checkpoint="test.pt",
        dim=int(np.asarray(vector).size),
        created_at="2026-12-19T00:00:00+00:00",
    )


def _catalog() -> SteeringCatalog:
    board = np.zeros(4, dtype=np.float32)
    board[1] = 1.0
    whole = np.zeros(4, dtype=np.float32)
    whole[2] = 1.0
    single = np.zeros(4, dtype=np.float32)
    single[3] = 1.0
    return SteeringCatalog(
        [
            _row("board:TAC-14", "board:TAC-14", "board_motif", "position", board),
            _row(
                "theme:fork:whole_sequence",
                "theme:fork",
                "lichess_theme",
                "whole_sequence",
                whole,
            ),
            _row(
                "theme:fork:single_position",
                "theme:fork",
                "lichess_theme",
                "single_position",
                single,
            ),
        ]
    )


def test_parse_steering_specs_supports_positive_and_negative_weights():
    with given("command-line steering specifications"):
        specs = ["board:TAC-14=1.5", "theme:fork=-0.75"]

    with when("the specifications are parsed"):
        choices = parse_steering_specs(specs)

    with then("keys and finite weights are returned in order"):
        assert choices == [
            SteeringChoice("board:TAC-14", 1.5),
            SteeringChoice("theme:fork", -0.75),
        ]
        return


def test_parse_steering_specs_rejects_malformed_values():
    with given("malformed steering specifications"):
        specs = ["board:TAC-14", "board:TAC-14=not-a-number", "=1.0"]

    with when("each specification is parsed"):
        errors = []
        for spec in specs:
            try:
                parse_steering_specs([spec])
            except ValueError as error:
                errors.append(str(error))

    with then("every malformed specification raises a readable ValueError"):
        assert len(errors) == len(specs)
        assert all(error for error in errors)
        return


def test_catalog_resolves_exact_ids_and_bare_theme_codes():
    with given("a catalogue with board, whole-theme and single-theme rows"):
        catalog = _catalog()

    with when("keys are resolved"):
        board = catalog.get("board:TAC-14")
        theme_default = catalog.get("theme:fork")
        theme_whole = catalog.get("theme:fork:whole_sequence")

    with then("bare theme codes prefer single_position and exact ids win"):
        assert board.vector_id == "board:TAC-14"
        assert theme_default.vector_id == "theme:fork:single_position"
        assert theme_whole.vector_id == "theme:fork:whole_sequence"
        return


def test_catalog_rejects_unknown_keys():
    with given("a steering catalogue"):
        catalog = _catalog()

    with when("an unknown key is resolved"):
        with pytest.raises(ValueError, match="unknown steering key"):
            catalog.get("board:UNKNOWN")

    with then("the lookup raises a readable error"):
        return


def test_apply_composes_and_erases_vectors_on_the_unit_sphere():
    with given("a query vector and two orthogonal steering vectors"):
        catalog = _catalog()
        query = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32)

    with when("the query is steered with a composition"):
        steered, applied = catalog.apply(
            query,
            [
                SteeringChoice("board:TAC-14", 1.0),
                SteeringChoice("theme:fork", -0.5),
            ],
        )

    with then("the result is normalize(q + sum(lambda * v)) and reports the terms"):
        expected = np.array([1.0, 1.0, 0.0, -0.5], dtype=np.float32)
        expected /= np.linalg.norm(expected)
        assert np.allclose(steered, expected)
        assert abs(float(np.linalg.norm(steered)) - 1.0) < 1e-6
        assert [item["strength"] for item in applied] == [1.0, -0.5]
        assert applied[0]["vector_id"] == "board:TAC-14"
        assert applied[1]["vector_id"] == "theme:fork:single_position"
        return


def test_apply_rejects_non_finite_or_cancelling_steering():
    with given("a catalogue and a query aligned with a steering vector"):
        catalog = _catalog()
        query = np.array([0.0, 1.0, 0.0, 0.0], dtype=np.float32)

    with when("invalid strengths and exact cancellation are requested"):
        errors = []
        for choice in (
            SteeringChoice("board:TAC-14", float("nan")),
            SteeringChoice("board:TAC-14", -1.0),
        ):
            try:
                catalog.apply(query, [choice])
            except ValueError as error:
                errors.append(str(error))

    with then("both cases raise readable ValueErrors"):
        assert len(errors) == 2
        assert any("finite" in error for error in errors)
        assert any("cancel" in error for error in errors)
        return


def test_catalog_payload_filters_representations_and_keeps_descriptions():
    with given("the combined steering catalogue"):
        catalog = _catalog()

    with when("the payload is requested for position-search rows"):
        payload = catalog.payload(representations=("position", "single_position"))

    with then("only applicable rows with display metadata are returned"):
        assert [item["vector_id"] for item in payload] == [
            "board:TAC-14",
            "theme:fork:single_position",
        ]
        assert payload[0]["description"] == "Yes/no: a test concept."
        assert payload[0]["dim"] == 4
        return
