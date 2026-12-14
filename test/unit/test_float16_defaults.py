"""BDD tests for the production float16 + IVF_PQ defaults."""

from __future__ import annotations

import datetime as dt
import inspect

import numpy as np
import pyarrow as pa
import pytest

from bdd import given, then, when
from position_support import make_position_row
from src.search.game_windows_store import GameWindowsStore
from src.search.lancedb_store import LancePositionStore
from src.search.manifest import BuildManifest
from src.search.query import search_games
from src.search.schema import (
    GameWindowRow,
    IndexManifest,
    game_window_rows_to_table,
    game_window_schema,
    position_schema,
    rows_to_table,
)


def _normalized(rows: int, dim: int, seed: int = 3):
    rng = np.random.default_rng(seed)
    vectors = rng.normal(size=(rows, dim)).astype(np.float32)
    vectors /= np.linalg.norm(vectors, axis=1, keepdims=True)
    return vectors


def _position_rows(vectors: np.ndarray):
    return [
        make_position_row(
            vector=vector,
            game_id=index // 2,
            ply=index % 2 + 1,
            position_hash=index + 1,
        )
        for index, vector in enumerate(vectors)
    ]


def _window_row(game_id: int, vector: np.ndarray) -> GameWindowRow:
    return GameWindowRow(
        game_id=game_id,
        window_index=0,
        start_ply=1,
        end_ply=30,
        n_positions=30,
        vector=vector,
        year=2024,
        utc_date=dt.date(2024, 1, 1),
        white_elo=2500,
        black_elo=2500,
        result="1-0",
        split="train",
    )


def test_float16_position_schema_omits_the_legacy_signature():
    with given("the default position schema"):
        schema = position_schema(64)

    with when("the fields are inspected"):
        fields = {field.name: field for field in schema}

    with then("the vector is float16 and no signature column exists"):
        assert fields["vector"].type == pa.list_(pa.float16(), 64)
        assert "vector_binary" not in fields
    return


def test_float16_rows_to_table_omits_the_legacy_signature():
    with given("a float16 position row"):
        row = make_position_row()

    with when("the row is converted to an Arrow table"):
        table = rows_to_table([row], 8)

    with then("the table has no signature column"):
        assert table.schema == position_schema(8)
        assert "vector_binary" not in table.schema.names
    return


def test_int8_position_schema_keeps_the_legacy_signature():
    with given("the int8 compatibility schema"):
        schema = position_schema(64, dtype="int8")

    with when("the signature field is inspected"):
        signature = schema.field("vector_binary")

    with then("the legacy 64-bit signature is present"):
        assert signature.type == pa.list_(pa.uint8(), 8)
        assert not signature.nullable
    return


def test_float16_store_has_no_signature_column(tmp_path):
    with given("a default position store"):
        store = LancePositionStore(tmp_path / "db", dim=8, create=True, overwrite=True)

    with when("the table schema is inspected"):
        names = store.table.schema.names

    with then("the signature column is absent"):
        assert "vector_binary" not in names
    return


def test_float16_search_reranks_the_candidate_pool(tmp_path):
    with given("an indexed float16 store with 64 positions"):
        vectors = _normalized(64, 8)
        store = LancePositionStore(tmp_path / "db", dim=8, create=True, overwrite=True)
        store.add(_position_rows(vectors))
        store.create_index(index_type="ivf_pq", num_partitions=2, num_sub_vectors=4)

    with when("a stored vector is searched with a candidate pool"):
        hits = store.search(vectors[7], limit=3, candidate_limit=500, nprobes=2)
        exact = store.search(vectors[7], limit=3, exact=True)

    with then("the reranked top-3 matches the exact scan"):
        assert [(hit.game_id, hit.ply) for hit in hits] == [
            (hit.game_id, hit.ply) for hit in exact
        ]
        assert hits[0].game_id == 3
        assert hits[0].ply == 2
        assert hits[0].distance == pytest.approx(0.0, abs=1e-5)
    return


def test_float16_store_rejects_signature_paths(tmp_path):
    with given("a default float16 store"):
        store = LancePositionStore(tmp_path / "db", dim=8, create=True, overwrite=True)

    with when("the legacy signature search or index is requested"):
        with pytest.raises(ValueError, match="signature"):
            store.search_codes(np.zeros(8, dtype=np.uint8), limit=1)
        with pytest.raises(ValueError, match="signature"):
            store.create_signature_index()
    with then("the calls fail with a clear error"):
        pass
    return


def test_create_index_defaults_to_ivf_pq_with_sixteen_subvectors(tmp_path):
    with given("a float16 store with 1024 positions"):
        vectors = _normalized(1024, 64)
        store = LancePositionStore(tmp_path / "db", dim=64, create=True, overwrite=True)
        store.add(_position_rows(vectors))

    with when("the default index is created"):
        store.create_index()
        index = next(iter(store.table.list_indices()))

    with then("the index is IVF_PQ with 16 sub-vectors"):
        assert index.index_type == "IvfPq"
        compression = index.index_details["compression"]
        assert compression["num_sub_vectors"] == 16
    return


def test_game_window_default_schema_is_float16_without_signature():
    with given("the default game-window schema"):
        schema = game_window_schema(64)

    with when("the fields are inspected"):
        fields = {field.name: field for field in schema}

    with then("the vector is float16 and no signature column exists"):
        assert fields["vector"].type == pa.list_(pa.float16(), 64)
        assert "vector_binary" not in fields
        assert game_window_rows_to_table([], 64).schema == schema
    return


def test_float16_game_window_search_reranks(tmp_path):
    with given("a default game-window store with orthogonal vectors"):
        vectors = _normalized(4, 8, seed=9)
        store = GameWindowsStore(tmp_path / "db", dim=8, create=True, overwrite=True)
        store.add([_window_row(index, vector) for index, vector in enumerate(vectors)])

    with when("the first stored vector is searched"):
        hits = store.search(vectors[0], limit=2, candidate_limit=100)

    with then("the exact match is first and the table has no signature"):
        assert hits[0].game_id == 0
        assert hits[0].distance == pytest.approx(0.0, abs=1e-5)
        assert "vector_binary" not in store.table.schema.names
    return


def test_game_window_rejects_signature_index(tmp_path):
    with given("a default float16 game-window store"):
        store = GameWindowsStore(tmp_path / "db", dim=8, create=True, overwrite=True)

    with when("the legacy signature index is requested"):
        with pytest.raises(ValueError, match="signature"):
            store.create_signature_index()
    with then("the call fails with a clear error"):
        pass
    return


def test_production_defaults_are_float16_m500():
    with given("the production entry points"):
        store_signature = inspect.signature(LancePositionStore.__init__)
        search_signature = inspect.signature(LancePositionStore.search)
        games_signature = inspect.signature(search_games)
        manifest_signature = inspect.signature(IndexManifest)
        build_signature = inspect.signature(BuildManifest)

    with when("the defaults are inspected"):
        dtype = store_signature.parameters["dtype"].default
        pool = search_signature.parameters["candidate_limit"].default
        games_pool = games_signature.parameters["candidate_limit"].default
        manifest_pool = manifest_signature.parameters["rerank_candidates"].default
        build_index = build_signature.parameters["candidate_index"].default
        build_pool = build_signature.parameters["rerank_candidates"].default

    with then("float16 and M=500 are the defaults"):
        assert dtype == "float16"
        assert pool == 500
        assert games_pool == 500
        assert manifest_pool == 500
        assert build_index == "ivf_pq"
        assert build_pool == 500
    return
