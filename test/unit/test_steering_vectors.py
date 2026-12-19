"""BDD tests for the steering-vector library and vector store."""

from __future__ import annotations

import lancedb
import numpy as np
import pyarrow as pa
import pytest

from bdd import given, then, when
from src.search.steering_descriptions import (
    all_descriptions,
    review_samples,
)
from src.search.steering_vectors import (
    DEFAULT_DIM,
    MANIFEST_NAME,
    PARQUET_NAME,
    STEERING_TABLE,
    SteeringVectorRow,
    fit_logistic_steering_vector,
    fit_mean_difference_steering_vector,
    import_steering_vectors,
    read_steering_rows,
    score_direction,
    steer_vector,
    steering_schema,
    write_steering_store,
)


def _sample_rows() -> list[SteeringVectorRow]:
    vector_a = np.zeros(DEFAULT_DIM, dtype=np.float32)
    vector_a[0] = 1.0
    vector_b = np.zeros(DEFAULT_DIM, dtype=np.float32)
    vector_b[1] = 1.0
    return [
        SteeringVectorRow(
            vector_id="board:TAC-14",
            code="board:TAC-14",
            kind="board_motif",
            name="forks",
            description="The side attacks two valuable enemy pieces at once.",
            family="TAC",
            representation="position",
            method="logistic",
            vector=vector_a,
            intercept=-0.25,
            n_pos=2500,
            n_neg=2500,
            source="db+puzzle+textbook",
            sample_cap=2500,
            val_auroc=0.9,
            val_ap=0.4,
            search_delta=0.3,
            decode_delta=None,
            checkpoint="foundation_64d_allmotifs/best_step16000.pt",
            dim=DEFAULT_DIM,
            created_at="2026-12-19T00:00:00+00:00",
        ),
        SteeringVectorRow(
            vector_id="theme:fork:whole_sequence",
            code="theme:fork",
            kind="lichess_theme",
            name="fork",
            description="A move attacks two enemy pieces at the same time.",
            family="theme",
            representation="whole_sequence",
            method="logistic",
            vector=vector_b,
            intercept=0.5,
            n_pos=2500,
            n_neg=2500,
            source="supervised_sequences",
            sample_cap=2500,
            val_auroc=0.8,
            val_ap=0.3,
            search_delta=0.2,
            decode_delta=0.1,
            checkpoint="foundation_64d_allmotifs/best_step16000.pt",
            dim=DEFAULT_DIM,
            created_at="2026-12-19T00:00:00+00:00",
        ),
    ]


def test_description_catalogue_covers_motifs_and_themes():
    with given("the motif schema and the Lichess theme descriptions"):
        rows = all_descriptions()

    with when("the review sample and unique codes are inspected"):
        codes = [row["code"] for row in rows]
        sample = review_samples(rows, count=10)

    with then("all 281 entries are unique, typed, described and the sample is mixed"):
        assert len(rows) == 281
        assert len(set(codes)) == 281
        assert all(row["description"].strip() for row in rows)
        prefixes = ("Yes/no: ", "Count: ", "Number: ", "Category: ", "Level: ")
        assert all(
            row["description"].startswith(prefixes)
            for row in rows
            if row["kind"] == "board_motif"
        )
        assert all(
            row["description"].startswith("Yes/no: ")
            for row in rows
            if row["kind"] == "lichess_theme"
        )
        assert sum(row["kind"] == "board_motif" for row in sample) == 5
        assert sum(row["kind"] == "lichess_theme" for row in sample) == 5
        return


def test_logistic_steering_vector_is_unit_norm_and_separates_classes():
    with given("two linearly separable embedding classes"):
        rng = np.random.default_rng(0)
        negative = rng.normal(loc=[-1.0, 0.0, 0.0, 0.0], scale=0.1, size=(40, 4))
        positive = rng.normal(loc=[1.0, 0.0, 0.0, 0.0], scale=0.1, size=(40, 4))
        embeddings = np.vstack([negative, positive])
        labels = np.array([0] * 40 + [1] * 40, dtype=np.int8)

    with when("a logistic steering vector is fitted"):
        direction, intercept = fit_logistic_steering_vector(embeddings, labels)

    with then("the vector is unit norm and points to the positive class"):
        assert abs(float(np.linalg.norm(direction)) - 1.0) < 1e-9
        assert direction[0] > 0.95
        assert np.isfinite(intercept)
        scores = score_direction(embeddings, direction, intercept)
        assert scores[40:].mean() > scores[:40].mean()
        return


def test_logistic_fit_rejects_missing_classes_and_shape_mismatch():
    with given("invalid labels and mismatched feature rows"):
        embeddings = np.eye(4, dtype=np.float32)
        one_class = np.ones(4, dtype=np.int8)
        mismatch = np.array([0, 1, 0], dtype=np.int8)

    with when("the logistic fit is requested"):
        messages = []
        for labels in (one_class, mismatch):
            try:
                fit_logistic_steering_vector(embeddings, labels)
            except ValueError as error:
                messages.append(str(error))

    with then("both invalid cases fail with readable errors"):
        assert any("labels" in message for message in messages)
        assert any("one entry per embedding" in message for message in messages)
        return


def test_mean_difference_fallback_is_unit_norm():
    with given("two unit-cluster classes"):
        embeddings = np.array(
            [[1.0, 0.0], [0.9, 0.1], [-1.0, 0.0], [-0.9, -0.1]],
            dtype=np.float32,
        )
        labels = np.array([1, 1, 0, 0], dtype=np.int8)

    with when("the fallback direction is fitted"):
        direction, intercept = fit_mean_difference_steering_vector(embeddings, labels)

    with then("the mean-difference direction is unit norm"):
        assert abs(float(np.linalg.norm(direction)) - 1.0) < 1e-9
        assert direction[0] > 0.9
        assert intercept == 0.0
        return


def test_steer_vector_moves_on_the_unit_sphere():
    with given("an orthogonal query and steering vector"):
        query = np.array([2.0, 0.0], dtype=np.float32)
        direction = np.array([0.0, 1.0], dtype=np.float32)

    with when("the query is steered in both directions"):
        positive = steer_vector(query, direction, 1.0)
        negative = steer_vector(query, direction, -1.0)
        half = steer_vector(query, direction, 0.5)

    with then("the result follows normalize(q + lambda * v)"):
        assert np.allclose(positive, [2**-0.5, 2**-0.5])
        assert np.allclose(negative, [2**-0.5, -(2**-0.5)])
        assert abs(float(np.linalg.norm(half)) - 1.0) < 1e-9
        assert half[1] > 0.0
        return


def test_steer_vector_rejects_dimension_mismatch_and_cancellation():
    with given("a query and vector that cancel exactly"):
        query = np.array([1.0, 0.0], dtype=np.float32)
        direction = np.array([-1.0, 0.0], dtype=np.float32)

    with when("cancellation and mismatch are requested"):
        errors = []
        for bad_query, bad_direction in (
            (query, direction),
            (query, np.array([1.0, 0.0, 0.0], dtype=np.float32)),
        ):
            try:
                steer_vector(bad_query, bad_direction, 1.0)
            except ValueError as error:
                errors.append(str(error))

    with then("both cases raise readable ValueErrors"):
        assert any("cancels" in error for error in errors)
        assert any("same dimension" in error for error in errors)
        return


def test_steering_schema_has_db_compatible_vector_columns():
    with given("the steering table schema for 64 dimensions"):
        schema = steering_schema(64)

    with when("the vector and metadata fields are inspected"):
        fields = {field.name: field for field in schema}

    with then("vector columns are fixed-size fp16/fp32 lists and metadata exists"):
        assert fields["vector"].type == pa.list_(pa.float16(), 64)
        assert fields["vector_fp32"].type == pa.list_(pa.float32(), 64)
        assert {
            "vector_id",
            "code",
            "kind",
            "description",
            "representation",
            "method",
            "val_auroc",
            "val_ap",
            "search_delta",
            "schema_version",
        } <= set(fields)
        return


def test_write_and_read_steering_store_roundtrip(tmp_path):
    with given("two steering rows"):
        rows = _sample_rows()

    with when("the standalone store is written and read back"):
        root = write_steering_store(tmp_path / "steering-vectors", rows)
        loaded = read_steering_rows(root)

    with then("Lance, Parquet and manifest files carry the same rows"):
        assert (root / "steering_vectors.lance").exists()
        assert (root / PARQUET_NAME).exists()
        assert (root / MANIFEST_NAME).exists()
        assert len(loaded) == 2
        by_id = {row.vector_id: row for row in loaded}
        assert by_id["board:TAC-14"].description == rows[0].description
        assert by_id["theme:fork:whole_sequence"].representation == "whole_sequence"
        assert abs(float(np.linalg.norm(by_id["board:TAC-14"].vector)) - 1.0) < 1e-6
        assert by_id["theme:fork:whole_sequence"].decode_delta == pytest.approx(0.1)
        assert by_id["board:TAC-14"].decode_delta is None
        return


def test_import_steering_vectors_preserves_existing_tables(tmp_path):
    with given("a standalone store and a target DB with positions and games"):
        source = write_steering_store(tmp_path / "source", _sample_rows())
        target_root = tmp_path / "target"
        target_db = lancedb.connect(str(target_root))
        target_db.create_table("positions", data=pa.table({"position_hash": [1, 2, 3]}))
        target_db.create_table("games", data=pa.table({"game_id": [10, 20]}))

    with when("the steering table is imported twice"):
        first = import_steering_vectors(source, target_root)
        second = import_steering_vectors(source, target_root)
        target_db = lancedb.connect(str(target_root))

    with then("only steering_vectors is added and existing tables are untouched"):
        assert first == 2
        assert second == 2
        assert target_db.open_table(STEERING_TABLE).count_rows() == 2
        assert target_db.open_table("positions").count_rows() == 3
        assert target_db.open_table("games").count_rows() == 2
        assert read_steering_rows(target_root)[0].vector_id == "board:TAC-14"
        return
