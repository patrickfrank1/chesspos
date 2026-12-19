"""BDD tests for the embedding-interpolation demo app."""

from __future__ import annotations

import datetime as dt
from pathlib import Path
from typing import Callable, Sequence

import chess
import numpy as np
import torch
from fastapi.testclient import TestClient

from bdd import given, then, when
from position_support import make_position_row
from src.app.embedding_interpolation.app import create_app
from src.app.embedding_interpolation.backend import CheckpointInterpolationBackend
from src.app.embedding_interpolation.interpolation import (
    board_tokens_from_logits,
    interpolate_latents,
)
from src.app.position_search.examples import EXAMPLES
from src.dataset.token_stream import (
    CLS,
    MASK,
    PAD,
    SEP,
    SEGMENT_LEN,
    VOCAB_SIZE,
    TokenStreamEncoder,
)
from src.modeling.autoencoder import (
    AttentionAutoencoderConfig,
    AttentionAutoencoderModel,
)
from src.modeling.factory import config_asdict
from src.run.serve_embedding_interpolation import parse_args as parse_serve_args
from src.search.codec import decode_board
from src.search.games_store import GamesStore
from src.search.lancedb_store import LancePositionStore
from src.search.memory_store import MemoryPositionStore
from src.search.moves import pack_moves
from src.search.partitioned_store import PartitionedPositionStore
from src.search.schema import OP_ECO_SOURCE_HEADER, GameRow
from src.search.steering_vectors import SteeringVectorRow


def _segment_key(segment: np.ndarray) -> tuple[int, ...]:
    return tuple(int(value) for value in np.asarray(segment).ravel())


class FakeInterpolationBackend:
    """Deterministic raw-latent encoder and decoder for API tests."""

    def __init__(
        self,
        mapping: dict[tuple[int, ...], np.ndarray],
        decode: Callable[[np.ndarray], chess.Board],
    ) -> None:
        self.mapping = {
            key: np.asarray(value, dtype=np.float32) for key, value in mapping.items()
        }
        self._decode = decode
        self.dim = int(next(iter(self.mapping.values())).size)
        self.decoded_latents: list[np.ndarray] = []
        return

    def encode_raw(self, segments: Sequence[np.ndarray]) -> np.ndarray:
        rows = [self.mapping[_segment_key(segment)] for segment in segments]
        return np.stack(rows)

    def decode_latents(self, latents: np.ndarray) -> list[chess.Board]:
        values = np.asarray(latents, dtype=np.float32)
        self.decoded_latents.extend(row.copy() for row in values)
        return [self._decode(row) for row in values]


class RecordingStore(MemoryPositionStore):
    """Memory store that records every query vector passed to ``search``."""

    def __init__(self, dim: int) -> None:
        super().__init__(dim)
        self.queries: list[np.ndarray] = []
        return

    def search(self, vector: np.ndarray, **kwargs):
        self.queries.append(np.asarray(vector, dtype=np.float32).copy())
        return super().search(vector, **kwargs)


def _pair() -> tuple[chess.Board, chess.Board]:
    board_a = chess.Board()
    board_b = chess.Board()
    board_b.push_uci("e2e4")
    board_b.push_uci("e7e5")
    return board_a, board_b


def _steering_row(dim: int = 2) -> SteeringVectorRow:
    vector = np.zeros(dim, dtype=np.float32)
    vector[1] = 1.0
    return SteeringVectorRow(
        vector_id="board:TAC-14",
        code="board:TAC-14",
        kind="board_motif",
        name="forks",
        description="Yes/no: the side attacks two pieces at once.",
        family="TAC",
        representation="position",
        method="logistic",
        vector=vector,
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
        dim=dim,
        created_at="2026-12-19T00:00:00+00:00",
    )


def _backend_for(
    board_a: chess.Board,
    board_b: chess.Board,
    vector_a: np.ndarray,
    vector_b: np.ndarray,
    decode: Callable[[np.ndarray], chess.Board],
) -> FakeInterpolationBackend:
    encoder = TokenStreamEncoder()
    return FakeInterpolationBackend(
        {
            _segment_key(encoder.encode(board_a)): vector_a,
            _segment_key(encoder.encode(board_b)): vector_b,
        },
        decode,
    )


def test_interpolate_latents_returns_seven_equidistant_raw_nodes():
    with given("two raw latents with different dimensions and norms"):
        start = np.array([2.0, 0.0], dtype=np.float32)
        end = np.array([0.0, 4.0], dtype=np.float32)

    with when("seven equidistant nodes are interpolated"):
        nodes = interpolate_latents(start, end, nodes=7)

    with then("each node is the raw linear blend at alpha i / 6"):
        assert nodes.shape == (7, 2)
        alphas = np.linspace(0.0, 1.0, 7)
        expected = (1.0 - alphas[:, None]) * start + alphas[:, None] * end
        assert np.allclose(nodes, expected)
        assert np.allclose(nodes[0], start)
        assert np.allclose(nodes[-1], end)
        assert np.allclose(nodes[3], [1.0, 2.0])
        return


def test_interpolate_latents_rejects_mismatched_dimensions():
    with given("two latents with different lengths"):
        start = np.array([1.0, 0.0], dtype=np.float32)
        end = np.array([1.0, 0.0, 0.0], dtype=np.float32)

    with when("the latents are interpolated"):
        try:
            interpolate_latents(start, end, nodes=7)
        except ValueError as error:
            message = str(error)
        else:
            message = ""

    with then("the dimension mismatch is rejected"):
        assert "dimension" in message.lower()
        return


def test_board_tokens_from_logits_restricts_the_argmax_per_slot():
    with given("a board segment with turn, castling and legal en-passant state"):
        encoder = TokenStreamEncoder()
        board = chess.Board()
        for move in ("e2e4", "g8f6", "e4e5", "d7d5"):
            board.push_uci(move)
        segment = encoder.encode(board)
        logits = np.zeros((SEGMENT_LEN, VOCAB_SIZE), dtype=np.float32)
        logits[:, [PAD, MASK, SEP, CLS]] = 100.0
        logits[np.arange(SEGMENT_LEN), segment] = 10.0

    with when("the board tokens are recovered from the logits"):
        tokens = board_tokens_from_logits(logits)

    with then("special tokens are ignored and every slot picks its valid token"):
        assert tokens.shape == (SEGMENT_LEN,)
        assert np.array_equal(tokens, segment)
        assert np.array_equal(encoder.encode(encoder.decode(tokens)), segment)
        return


def test_interpolate_endpoint_returns_seven_decoded_nodes():
    with given("a fake autoencoder backend and two positions"):
        board_a, board_b = _pair()
        backend = _backend_for(
            board_a,
            board_b,
            np.array([2.0, 0.0], dtype=np.float32),
            np.array([0.0, 4.0], dtype=np.float32),
            lambda latent: board_a if latent[0] >= latent[1] else board_b,
        )
        client = TestClient(create_app(backend=backend, store=None))

    with when("the two positions are sent to the interpolation endpoint"):
        response = client.post(
            "/api/interpolate",
            json={"fen_a": board_a.fen(), "fen_b": board_b.fen()},
        )

    with then("the response carries both inputs and seven decoded boards"):
        assert response.status_code == 200
        payload = response.json()
        assert payload["nn_enabled"] is False
        assert payload["positions"]["a"]["fen"] == board_a.fen()
        assert payload["positions"]["b"]["fen"] == board_b.fen()
        assert payload["positions"]["a"]["svg"].startswith("<svg")
        nodes = payload["nodes"]
        assert len(nodes) == 7
        assert np.allclose(
            [node["alpha"] for node in nodes],
            np.linspace(0.0, 1.0, 7),
        )
        assert nodes[0]["alpha"] == 0.0
        assert nodes[-1]["alpha"] == 1.0
        for node in nodes:
            assert node["decoded"]["fen"]
            assert node["decoded"]["svg"].startswith("<svg")
            assert isinstance(node["decoded"]["valid"], bool)
            assert node["neighbor"] is None
            assert node["skipped_identical"] == 0
        assert abs(nodes[0]["cosine_to_a"] - 1.0) < 1e-6
        return


def test_interpolation_decodes_raw_latents_and_searches_with_unit_vectors():
    with given("a recording backend, a recording store and two latents"):
        board_a, board_b = _pair()
        backend = _backend_for(
            board_a,
            board_b,
            np.array([3.0, 0.0], dtype=np.float32),
            np.array([0.0, 4.0], dtype=np.float32),
            lambda latent: board_a,
        )
        store = RecordingStore(dim=2)
        client = TestClient(create_app(backend=backend, store=store))

    with when("the two positions are interpolated"):
        response = client.post(
            "/api/interpolate",
            json={"fen_a": board_a.fen(), "fen_b": board_b.fen()},
        )

    with then("the decoder sees raw latents and the store sees unit vectors"):
        assert response.status_code == 200
        assert len(backend.decoded_latents) == 7
        assert np.allclose(backend.decoded_latents[0], [3.0, 0.0])
        assert np.allclose(backend.decoded_latents[3], [1.5, 2.0])
        assert np.allclose(backend.decoded_latents[-1], [0.0, 4.0])
        assert len(store.queries) == 7
        norms = [float(np.linalg.norm(query)) for query in store.queries]
        assert all(abs(norm - 1.0) < 1e-6 for norm in norms)
        assert np.allclose(store.queries[0], [1.0, 0.0])
        assert np.allclose(store.queries[3], [0.6, 0.8])
        assert np.allclose(store.queries[-1], [0.0, 1.0])
        return


def test_nearest_neighbor_skips_an_identical_endpoint_hit():
    with given("a store whose exact match is one of the input positions"):
        board_a, board_b = _pair()
        board_c = chess.Board()
        board_c.push_uci("d2d4")
        encoder = TokenStreamEncoder()
        store = MemoryPositionStore(dim=2)
        store.add(
            [
                make_position_row(
                    vector=np.array([1.0, 0.0], dtype=np.float32),
                    tokens=encoder.encode(board_a),
                    game_id=1,
                    ply=1,
                    dim=2,
                ),
                make_position_row(
                    vector=np.array([0.8, 0.6], dtype=np.float32),
                    tokens=encoder.encode(board_c),
                    game_id=2,
                    ply=2,
                    dim=2,
                ),
            ]
        )
        backend = _backend_for(
            board_a,
            board_b,
            np.array([1.0, 0.0], dtype=np.float32),
            np.array([0.0, 1.0], dtype=np.float32),
            lambda latent: board_a if latent[0] >= latent[1] else board_b,
        )
        client = TestClient(create_app(backend=backend, store=store))

    with when("the two positions are interpolated"):
        response = client.post(
            "/api/interpolate",
            json={"fen_a": board_a.fen(), "fen_b": board_b.fen()},
        )

    with then("the first endpoint returns the next non-identical neighbour"):
        assert response.status_code == 200
        node = response.json()["nodes"][0]
        assert node["skipped_identical"] == 1
        neighbor = node["neighbor"]
        assert neighbor is not None
        assert neighbor["game_id"] == f"{2:016x}"
        assert neighbor["ply"] == 2
        assert neighbor["fen"] == decode_board(store.rows[1].packed_position).fen()
        assert neighbor["svg"].startswith("<svg")
        assert abs(neighbor["score"] - 0.8) < 1e-6
        return


def test_nearest_neighbor_skips_an_identical_decoded_middle_board():
    with given("a store whose top hit for the middle node equals its decoded board"):
        board_a, board_b = _pair()
        board_c = chess.Board()
        board_c.push_uci("d2d4")
        board_d = chess.Board()
        board_d.push_uci("c2c4")
        encoder = TokenStreamEncoder()
        store = MemoryPositionStore(dim=2)
        store.add(
            [
                make_position_row(
                    vector=np.array([1.0, 1.0], dtype=np.float32),
                    tokens=encoder.encode(board_c),
                    game_id=3,
                    ply=3,
                    dim=2,
                ),
                make_position_row(
                    vector=np.array([1.0, 0.2], dtype=np.float32),
                    tokens=encoder.encode(board_d),
                    game_id=4,
                    ply=4,
                    dim=2,
                ),
            ]
        )
        backend = _backend_for(
            board_a,
            board_b,
            np.array([1.0, 0.0], dtype=np.float32),
            np.array([0.0, 1.0], dtype=np.float32),
            lambda latent: (
                board_c if abs(float(latent[0]) - float(latent[1])) < 1e-6 else board_a
            ),
        )
        client = TestClient(create_app(backend=backend, store=store))

    with when("the two positions are interpolated"):
        response = client.post(
            "/api/interpolate",
            json={"fen_a": board_a.fen(), "fen_b": board_b.fen()},
        )

    with then("the middle node skips the decoded board and returns the next hit"):
        assert response.status_code == 200
        node = response.json()["nodes"][3]
        assert node["decoded"]["fen"]
        assert node["skipped_identical"] == 1
        neighbor = node["neighbor"]
        assert neighbor is not None
        assert neighbor["game_id"] == f"{4:016x}"
        return


def test_nearest_neighbor_skips_query_positions_at_interior_nodes():
    with given("a store containing both query positions and one other row"):
        board_a, board_b = _pair()
        board_d = chess.Board()
        board_d.push_uci("c2c4")
        decoder_board = chess.Board()
        decoder_board.push_uci("d2d4")
        encoder = TokenStreamEncoder()
        store = MemoryPositionStore(dim=2)
        store.add(
            [
                make_position_row(
                    vector=np.array([1.0, 0.0], dtype=np.float32),
                    tokens=encoder.encode(board_a),
                    game_id=1,
                    ply=1,
                    dim=2,
                ),
                make_position_row(
                    vector=np.array([0.0, 1.0], dtype=np.float32),
                    tokens=encoder.encode(board_b),
                    game_id=2,
                    ply=2,
                    dim=2,
                ),
                make_position_row(
                    vector=np.array([0.5, 0.5], dtype=np.float32),
                    tokens=encoder.encode(board_d),
                    game_id=3,
                    ply=3,
                    dim=2,
                ),
            ]
        )
        backend = _backend_for(
            board_a,
            board_b,
            np.array([1.0, 0.0], dtype=np.float32),
            np.array([0.0, 1.0], dtype=np.float32),
            lambda latent: decoder_board,
        )
        client = TestClient(create_app(backend=backend, store=store))

    with when("the two query positions are interpolated"):
        response = client.post(
            "/api/interpolate",
            json={"fen_a": board_a.fen(), "fen_b": board_b.fen()},
        )

    with then("near-A and near-B nodes skip the identical query positions"):
        assert response.status_code == 200
        nodes = response.json()["nodes"]
        for index in (1, 5):
            node = nodes[index]
            assert node["skipped_identical"] == 1
            neighbor = node["neighbor"]
            assert neighbor is not None
            assert neighbor["game_id"] == f"{3:016x}"
        return


def test_info_endpoint_reports_database_availability():
    with given("one app without a database and one with three rows"):
        board_a, board_b = _pair()
        backend = _backend_for(
            board_a,
            board_b,
            np.array([1.0, 0.0], dtype=np.float32),
            np.array([0.0, 1.0], dtype=np.float32),
            lambda latent: board_a,
        )
        no_db_client = TestClient(create_app(backend=backend, store=None))
        store = MemoryPositionStore(dim=2)
        store.add(
            [make_position_row(game_id=index, ply=index, dim=2) for index in (1, 2, 3)]
        )
        with_db_client = TestClient(create_app(backend=backend, store=store))

    with when("the info endpoint is requested from both apps"):
        no_db = no_db_client.get("/api/info").json()
        with_db = with_db_client.get("/api/info").json()

    with then("the response reports row count, dimension and NN availability"):
        assert no_db["nn_enabled"] is False
        assert no_db["rows"] == 0
        assert no_db["dim"] == 2
        assert with_db["nn_enabled"] is True
        assert with_db["rows"] == 3
        assert with_db["dim"] == 2
        return


def test_interpolate_endpoint_rejects_invalid_inputs():
    with given("an app with a fake backend"):
        board_a, board_b = _pair()
        backend = _backend_for(
            board_a,
            board_b,
            np.array([1.0, 0.0], dtype=np.float32),
            np.array([0.0, 1.0], dtype=np.float32),
            lambda latent: board_a,
        )
        client = TestClient(create_app(backend=backend, store=None))

    with when("an invalid FEN or a missing position is submitted"):
        invalid = client.post(
            "/api/interpolate",
            json={"fen_a": "not a fen", "fen_b": board_b.fen()},
        )
        missing = client.post("/api/interpolate", json={"fen_a": board_a.fen()})

    with then("the API returns a readable 400 and a validation 422"):
        assert invalid.status_code == 400
        assert "FEN" in invalid.json()["detail"]
        assert missing.status_code == 422
        return


def test_index_page_serves_the_two_position_form():
    with given("the interpolation web app"):
        board_a, board_b = _pair()
        backend = _backend_for(
            board_a,
            board_b,
            np.array([1.0, 0.0], dtype=np.float32),
            np.array([0.0, 1.0], dtype=np.float32),
            lambda latent: board_a,
        )
        client = TestClient(create_app(backend=backend, store=None))

    with when("the index page is requested"):
        response = client.get("/")

    with then("the page has two FEN inputs, random buttons and the API calls"):
        assert response.status_code == 200
        assert "text/html" in response.headers["content-type"]
        html = response.text
        assert 'id="fen-a"' in html
        assert 'id="fen-b"' in html
        assert 'id="random-a"' in html
        assert 'id="random-b"' in html
        assert 'id="random-meta-a"' in html
        assert 'id="random-meta-b"' in html
        assert "/api/random" in html
        assert "/api/interpolate" in html
        assert 'id="steering-select"' in html
        assert "/api/steering" in html
        return


def test_steering_endpoint_lists_available_vectors():
    with given("an interpolation app with one steering vector"):
        board_a, board_b = _pair()
        backend = _backend_for(
            board_a,
            board_b,
            np.array([1.0, 0.0], dtype=np.float32),
            np.array([0.0, 1.0], dtype=np.float32),
            lambda latent: board_a,
        )
        client = TestClient(
            create_app(
                backend=backend,
                store=None,
                steering_rows=[_steering_row()],
            )
        )

    with when("the steering catalogue and info endpoints are requested"):
        steering = client.get("/api/steering")
        info = client.get("/api/info")

    with then("the vector metadata and count are exposed"):
        assert steering.status_code == 200
        vectors = steering.json()["vectors"]
        assert vectors[0]["vector_id"] == "board:TAC-14"
        assert vectors[0]["description"].startswith("Yes/no: ")
        assert info.json()["steering_vectors"] == 1
        return


def test_interpolate_endpoint_steers_only_neighbor_search_queries():
    with given("a recording store, raw latents and one board steering vector"):
        board_a, board_b = _pair()
        backend = _backend_for(
            board_a,
            board_b,
            np.array([3.0, 0.0], dtype=np.float32),
            np.array([0.0, 4.0], dtype=np.float32),
            lambda latent: board_a,
        )
        store = RecordingStore(dim=2)
        row = _steering_row()
        client = TestClient(
            create_app(
                backend=backend,
                store=store,
                steering_rows=[row],
            )
        )

    with when("the two positions are interpolated with steering"):
        response = client.post(
            "/api/interpolate",
            json={
                "fen_a": board_a.fen(),
                "fen_b": board_b.fen(),
                "steering": [{"key": "board:TAC-14", "strength": 1.0}],
            },
        )

    with then("decoded latents stay raw while search queries are steered"):
        assert response.status_code == 200
        assert len(backend.decoded_latents) == 7
        assert np.allclose(backend.decoded_latents[0], [3.0, 0.0])
        assert np.allclose(backend.decoded_latents[-1], [0.0, 4.0])
        assert len(store.queries) == 7
        for index, query in enumerate(store.queries):
            raw = (1.0 - index / 6.0) * np.array([3.0, 0.0], dtype=np.float32) + (
                index / 6.0
            ) * np.array([0.0, 4.0], dtype=np.float32)
            unit = raw / np.linalg.norm(raw)
            expected = unit + row.vector
            expected /= np.linalg.norm(expected)
            assert np.allclose(query, expected, atol=1e-6)
        payload = response.json()
        assert payload["steering"][0]["vector_id"] == "board:TAC-14"
        assert all(node["steered"] for node in payload["nodes"])
        return


def test_interpolate_endpoint_rejects_unknown_steering_keys():
    with given("an interpolation app with a store and one steering vector"):
        board_a, board_b = _pair()
        backend = _backend_for(
            board_a,
            board_b,
            np.array([1.0, 0.0], dtype=np.float32),
            np.array([0.0, 1.0], dtype=np.float32),
            lambda latent: board_a,
        )
        client = TestClient(
            create_app(
                backend=backend,
                store=RecordingStore(dim=2),
                steering_rows=[_steering_row()],
            )
        )

    with when("an unknown steering key is submitted"):
        response = client.post(
            "/api/interpolate",
            json={
                "fen_a": board_a.fen(),
                "fen_b": board_b.fen(),
                "steering": [{"key": "board:UNKNOWN", "strength": 1.0}],
            },
        )

    with then("the API returns a readable 400"):
        assert response.status_code == 400
        assert "unknown steering key" in response.json()["detail"]
        return


def test_index_page_places_the_query_positions_at_the_ends_of_a_line():
    with given("the interpolation web app"):
        board_a, board_b = _pair()
        backend = _backend_for(
            board_a,
            board_b,
            np.array([1.0, 0.0], dtype=np.float32),
            np.array([0.0, 1.0], dtype=np.float32),
            lambda latent: board_a,
        )
        client = TestClient(create_app(backend=backend, store=None))

    with when("the index page is requested"):
        response = client.get("/")

    with then("position A is left, the interpolated nodes are middle, B is right"):
        assert response.status_code == 200
        html = response.text
        line = html.index('id="interpolation-line"')
        endpoint_a = html.index('id="endpoint-a"')
        middle = html.index('id="line-nodes"')
        endpoint_b = html.index('id="endpoint-b"')
        assert line < endpoint_a < middle < endpoint_b
        return


def test_random_endpoint_returns_a_stored_position():
    with given("a store containing three known positions"):
        boards = []
        board = chess.Board()
        boards.append(board.copy())
        board.push_uci("e2e4")
        boards.append(board.copy())
        board.push_uci("e7e5")
        boards.append(board.copy())
        encoder = TokenStreamEncoder()
        store = MemoryPositionStore(dim=2)
        store.add(
            [
                make_position_row(
                    vector=np.eye(2, dtype=np.float32)[index % 2],
                    tokens=encoder.encode(position),
                    game_id=index + 1,
                    ply=index + 1,
                    dim=2,
                )
                for index, position in enumerate(boards)
            ]
        )
        expected = {decode_board(row.packed_position).fen() for row in store.rows}
        board_a, board_b = _pair()
        backend = _backend_for(
            board_a,
            board_b,
            np.array([1.0, 0.0], dtype=np.float32),
            np.array([0.0, 1.0], dtype=np.float32),
            lambda latent: board_a,
        )
        client = TestClient(create_app(backend=backend, store=store))

    with when("the random endpoint is requested repeatedly"):
        responses = [client.get("/api/random") for _ in range(20)]

    with then("every response is a valid FEN from the database"):
        assert all(response.status_code == 200 for response in responses)
        fens = [response.json()["fen"] for response in responses]
        assert set(fens) <= expected
        assert len(fens) == 20
        return


def test_random_endpoint_returns_position_and_game_metadata(tmp_path):
    with given("one database position with matching game metadata"):
        board = chess.Board()
        board.push_uci("e2e4")
        encoder = TokenStreamEncoder()
        row = make_position_row(
            vector=np.array([1.0, 0.0], dtype=np.float32),
            tokens=encoder.encode(board),
            game_id=0x0123456789ABCDEF,
            ply=7,
            white_elo=2500,
            black_elo=2400,
            utc_date=dt.date(2024, 5, 6),
            year=2024,
            result="1-0",
            split="test",
            dim=2,
        )
        store = MemoryPositionStore(dim=2)
        store.add([row])
        games = GamesStore(tmp_path / "db", create=True, overwrite=True)
        games.add(
            [
                GameRow(
                    game_id=0x0123456789ABCDEF,
                    header_id=1,
                    content_hash=b"\x01" * 16,
                    n_plies=14,
                    dedup_group_size=1,
                    white="Alice",
                    black="Bob",
                    white_elo=2500,
                    black_elo=2400,
                    result="1-0",
                    utc_date=dt.date(2024, 5, 6),
                    year=2024,
                    event="Test",
                    site="Test",
                    round="1",
                    eco="C20",
                    eco_id=1,
                    eco_source=OP_ECO_SOURCE_HEADER,
                    book_end_ply=0,
                    start_fen=None,
                    moves=tuple(pack_moves(["e2e4", "e7e5"])),
                    split="test",
                )
            ]
        )
        board_a, board_b = _pair()
        backend = _backend_for(
            board_a,
            board_b,
            np.array([1.0, 0.0], dtype=np.float32),
            np.array([0.0, 1.0], dtype=np.float32),
            lambda latent: board_a,
        )
        client = TestClient(create_app(backend=backend, store=store, games_store=games))

    with when("a random position is loaded"):
        response = client.get("/api/random")

    with then("the response carries the position FEN and database metadata"):
        assert response.status_code == 200
        assert response.json() == {
            "fen": decode_board(row.packed_position).fen(),
            "game_id": "0123456789abcdef",
            "ply": 7,
            "white": "Alice",
            "black": "Bob",
            "white_elo": 2500,
            "black_elo": 2400,
            "utc_date": "2024-05-06",
            "year": 2024,
            "result": "1-0",
            "split": "test",
            "n_pieces": row.n_pieces,
        }
        return


def test_random_endpoint_handles_missing_and_empty_databases():
    with given("one app without a database and one with an empty store"):
        board_a, board_b = _pair()
        backend = _backend_for(
            board_a,
            board_b,
            np.array([1.0, 0.0], dtype=np.float32),
            np.array([0.0, 1.0], dtype=np.float32),
            lambda latent: board_a,
        )
        no_db_client = TestClient(create_app(backend=backend, store=None))
        empty_client = TestClient(
            create_app(
                backend=backend,
                store=MemoryPositionStore(dim=2),
            )
        )

    with when("the random endpoint is requested"):
        no_db = no_db_client.get("/api/random")
        empty = empty_client.get("/api/random")

    with then("missing and empty databases return readable errors"):
        assert no_db.status_code == 501
        assert "database" in no_db.json()["detail"].lower()
        assert empty.status_code == 404
        assert "empty" in empty.json()["detail"].lower()
        return


def test_store_random_position_samples_stored_rows(tmp_path):
    with given("three rows in memory, LanceDB and partitioned stores"):
        boards = []
        board = chess.Board()
        boards.append(board.copy())
        board.push_uci("e2e4")
        boards.append(board.copy())
        board.push_uci("e7e5")
        boards.append(board.copy())
        encoder = TokenStreamEncoder()
        rows = [
            make_position_row(
                vector=np.eye(2, dtype=np.float32)[index % 2],
                tokens=encoder.encode(position),
                game_id=index + 1,
                ply=index + 1,
                dim=2,
            )
            for index, position in enumerate(boards)
        ]
        expected = {row.packed_position for row in rows}
        memory = MemoryPositionStore(dim=2)
        memory.add(rows)
        lance = LancePositionStore(tmp_path / "db", dim=2, create=True, overwrite=True)
        lance.add(rows)
        partitioned = PartitionedPositionStore(
            tmp_path / "partitioned", dim=2, create=True, overwrite=True
        )
        partitioned.add(rows[:1], partition="first")
        partitioned.add(rows[1:], partition="second")

    with when("each store samples positions with seeded generators"):
        sampled = {}
        for name, store in (
            ("memory", memory),
            ("lance", lance),
            ("partitioned", partitioned),
        ):
            sampled[name] = {
                hit.packed_position
                for seed in range(100)
                if (hit := store.random_position(rng=np.random.default_rng(seed)))
                is not None
            }

    with then("every store can return every stored row"):
        for seen in sampled.values():
            assert seen == expected

    with then("empty stores report no position"):
        assert MemoryPositionStore(dim=2).random_position() is None
        assert (
            PartitionedPositionStore(
                tmp_path / "empty-partitioned", dim=2, create=True, overwrite=True
            ).random_position()
            is None
        )
        empty_lance = LancePositionStore(
            tmp_path / "empty-db", dim=2, create=True, overwrite=True
        )
        assert empty_lance.random_position() is None
        return


def test_examples_endpoint_returns_selectable_positions():
    with given("an app with the built-in examples"):
        board_a, board_b = _pair()
        backend = _backend_for(
            board_a,
            board_b,
            np.array([1.0, 0.0], dtype=np.float32),
            np.array([0.0, 1.0], dtype=np.float32),
            lambda latent: board_a,
        )
        client = TestClient(create_app(backend=backend, store=None))

    with when("the example list is requested"):
        response = client.get("/api/examples")

    with then("it returns every built-in position"):
        assert response.status_code == 200
        examples = response.json()["examples"]
        assert [example["fen"] for example in examples] == [
            example.fen for example in EXAMPLES
        ]
        assert all(example["label"] for example in examples)
        return


def test_serve_cli_defaults_to_the_chosen_database():
    with given("no explicit serve arguments"):
        db_root = Path("..") / "chessdata" / "position-db-2025-100k"

    with when("the arguments are parsed"):
        args = parse_serve_args([])

    with then("the chosen 64-d database layout is selected"):
        assert Path(args.db_root) == db_root
        assert Path(args.index) == db_root / "db"
        assert Path(args.checkpoint) == db_root / "models" / "best_step16000.pt"
        assert args.table == "positions"
        assert args.dtype == "float16"
        assert args.host == "127.0.0.1"
        assert args.port == 8000
        return


def test_serve_cli_accepts_explicit_overrides():
    with given("explicit serve paths and port"):
        argv = [
            "--db-root",
            "/tmp/position-db",
            "--index",
            "/tmp/custom-index",
            "--checkpoint",
            "/tmp/custom.pt",
            "--port",
            "8010",
            "--steering-db",
            "/tmp/steering-db",
        ]

    with when("the arguments are parsed"):
        args = parse_serve_args(argv)

    with then("the explicit values win"):
        assert Path(args.db_root) == Path("/tmp/position-db")
        assert Path(args.index) == Path("/tmp/custom-index")
        assert Path(args.checkpoint) == Path("/tmp/custom.pt")
        assert args.port == 8010
        assert args.steering_db == "/tmp/steering-db"
        return


def test_checkpoint_backend_encodes_raw_latents_and_decodes_boards(tmp_path):
    with given("a tiny attention autoencoder checkpoint"):
        config = AttentionAutoencoderConfig(
            vocab_size=VOCAB_SIZE,
            d_model=16,
            n_heads=2,
            n_layers=1,
            n_decoder_layers=1,
            d_ff=32,
            dropout=0.0,
            max_seq_len=1024,
            max_segments=8,
            latent_dim=8,
            grad_checkpointing=False,
        )
        model = AttentionAutoencoderModel(config).eval()
        torch.save(
            {
                "model_config": config_asdict(config),
                "model_state": model.state_dict(),
            },
            tmp_path / "tiny.pt",
        )
        backend = CheckpointInterpolationBackend(tmp_path / "tiny.pt", device="cpu")

    with when("a position is encoded and the latent is decoded"):
        segment = TokenStreamEncoder().encode(chess.Board())
        latents = backend.encode_raw([segment])
        boards = backend.decode_latents(latents)

    with then("the backend exposes the latent vector and a decoded board"):
        assert backend.dim == 8
        assert latents.shape == (1, 8)
        assert np.isfinite(latents).all()
        assert len(boards) == 1
        assert isinstance(boards[0], chess.Board)
        return
