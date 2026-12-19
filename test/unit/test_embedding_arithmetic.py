"""BDD tests for the embedding-arithmetic demo app."""

from __future__ import annotations

import datetime as dt
from pathlib import Path
from typing import Callable, Sequence

import chess
import numpy as np
from fastapi.testclient import TestClient

from bdd import given, then, when
from position_support import make_position_row
from src.app.embedding_arithmetic.app import create_app
from src.app.embedding_arithmetic.arithmetic import combine_latents
from src.dataset.token_stream import TokenStreamEncoder
from src.run.serve_embedding_arithmetic import parse_args as parse_serve_args
from src.search.codec import decode_board
from src.search.memory_store import MemoryPositionStore


def _segment_key(segment: np.ndarray) -> tuple[int, ...]:
    return tuple(int(value) for value in np.asarray(segment).ravel())


class FakeArithmeticBackend:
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
        return np.stack([self.mapping[_segment_key(segment)] for segment in segments])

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


def _backend_for(
    board_a: chess.Board,
    board_b: chess.Board,
    vector_a: np.ndarray,
    vector_b: np.ndarray,
    decode: Callable[[np.ndarray], chess.Board],
) -> FakeArithmeticBackend:
    encoder = TokenStreamEncoder()
    return FakeArithmeticBackend(
        {
            _segment_key(encoder.encode(board_a)): vector_a,
            _segment_key(encoder.encode(board_b)): vector_b,
        },
        decode,
    )


def test_combine_latents_adds_and_subtracts_raw_vectors():
    with given("two raw latents of different norms"):
        start = np.array([2.0, 0.0], dtype=np.float32)
        end = np.array([0.0, 4.0], dtype=np.float32)

    with when("they are combined with add and subtract"):
        added = combine_latents(start, end, "add")
        subtracted = combine_latents(start, end, "subtract")

    with then("the raw vectors are summed or differenced"):
        assert np.allclose(added, [2.0, 4.0])
        assert np.allclose(subtracted, [2.0, -4.0])
        assert added.dtype == np.float32
        assert subtracted.dtype == np.float32
        return


def test_combine_latents_validates_dimensions_and_operation():
    with given("mismatched latents and an unknown operation"):
        start = np.array([1.0, 0.0], dtype=np.float32)
        end = np.array([1.0, 0.0, 0.0], dtype=np.float32)

    with when("the invalid combinations are requested"):
        dimension_error = ""
        try:
            combine_latents(start, end, "add")
        except ValueError as error:
            dimension_error = str(error)
        operation_error = ""
        try:
            combine_latents(start, start, "divide")
        except ValueError as error:
            operation_error = str(error)

    with then("both errors are readable"):
        assert "dimension" in dimension_error.lower()
        assert "operation" in operation_error.lower()
        return


def test_arithmetic_endpoint_decodes_added_and_subtracted_latents():
    with given("a fake backend with two known raw latents"):
        board_a, board_b = _pair()
        result_board = chess.Board()
        result_board.push_uci("d2d4")
        backend = _backend_for(
            board_a,
            board_b,
            np.array([3.0, 0.0], dtype=np.float32),
            np.array([0.0, 4.0], dtype=np.float32),
            lambda latent: result_board,
        )
        client = TestClient(create_app(backend=backend, store=None))

    with when("addition and subtraction are requested"):
        added = client.post(
            "/api/arithmetic",
            json={
                "fen_a": board_a.fen(),
                "fen_b": board_b.fen(),
                "operation": "add",
            },
        )
        subtracted = client.post(
            "/api/arithmetic",
            json={
                "fen_a": board_a.fen(),
                "fen_b": board_b.fen(),
                "operation": "subtract",
            },
        )

    with then("each result is decoded from the raw combined latent"):
        assert added.status_code == 200
        assert subtracted.status_code == 200
        added_payload = added.json()
        subtracted_payload = subtracted.json()
        assert added_payload["operation"] == "add"
        assert added_payload["expression"] == "A + B"
        assert subtracted_payload["operation"] == "subtract"
        assert subtracted_payload["expression"] == "A − B"
        assert added_payload["nn_enabled"] is False
        assert added_payload["result"]["decoded"]["fen"]
        assert added_payload["result"]["decoded"]["svg"].startswith("<svg")
        assert added_payload["result"]["neighbor"] is None
        assert abs(added_payload["result"]["latent_norm"] - 5.0) < 1e-5
        assert abs(subtracted_payload["result"]["latent_norm"] - 5.0) < 1e-5
        assert np.allclose(backend.decoded_latents[0], [3.0, 4.0])
        assert np.allclose(backend.decoded_latents[1], [3.0, -4.0])
        assert added_payload["positions"]["a"]["fen"] == board_a.fen()
        assert added_payload["positions"]["b"]["fen"] == board_b.fen()
        return


def test_arithmetic_normalizes_only_the_neighbor_query_vector():
    with given("a recording store and two raw latents"):
        board_a, board_b = _pair()
        result_board = chess.Board()
        result_board.push_uci("d2d4")
        backend = _backend_for(
            board_a,
            board_b,
            np.array([3.0, 0.0], dtype=np.float32),
            np.array([0.0, 4.0], dtype=np.float32),
            lambda latent: result_board,
        )
        store = RecordingStore(dim=2)
        client = TestClient(create_app(backend=backend, store=store))

    with when("addition and subtraction are computed"):
        client.post(
            "/api/arithmetic",
            json={
                "fen_a": board_a.fen(),
                "fen_b": board_b.fen(),
                "operation": "add",
            },
        )
        client.post(
            "/api/arithmetic",
            json={
                "fen_a": board_a.fen(),
                "fen_b": board_b.fen(),
                "operation": "subtract",
            },
        )

    with then("the decoder sees raw vectors and the store sees unit vectors"):
        assert len(backend.decoded_latents) == 2
        assert np.allclose(backend.decoded_latents[0], [3.0, 4.0])
        assert np.allclose(backend.decoded_latents[1], [3.0, -4.0])
        assert len(store.queries) == 2
        assert np.allclose(store.queries[0], [0.6, 0.8])
        assert np.allclose(store.queries[1], [0.6, -0.8])
        assert all(
            abs(float(np.linalg.norm(query)) - 1.0) < 1e-6 for query in store.queries
        )
        return


def test_arithmetic_neighbor_skips_result_and_query_boards():
    with given("a store containing the decoded result and the query boards"):
        board_a, board_b = _pair()
        result_board = chess.Board()
        result_board.push_uci("d2d4")
        other_board = chess.Board()
        other_board.push_uci("c2c4")
        encoder = TokenStreamEncoder()
        store = MemoryPositionStore(dim=2)
        store.add(
            [
                make_position_row(
                    vector=np.array([1.0, 1.0], dtype=np.float32),
                    tokens=encoder.encode(result_board),
                    game_id=1,
                    ply=1,
                    dim=2,
                ),
                make_position_row(
                    vector=np.array([1.0, 0.0], dtype=np.float32),
                    tokens=encoder.encode(board_a),
                    game_id=2,
                    ply=2,
                    dim=2,
                ),
                make_position_row(
                    vector=np.array([0.0, 1.0], dtype=np.float32),
                    tokens=encoder.encode(board_b),
                    game_id=3,
                    ply=3,
                    dim=2,
                ),
                make_position_row(
                    vector=np.array([1.0, 0.2], dtype=np.float32),
                    tokens=encoder.encode(other_board),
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
            lambda latent: result_board,
        )
        client = TestClient(create_app(backend=backend, store=store))

    with when("the added latent is queried"):
        response = client.post(
            "/api/arithmetic",
            json={
                "fen_a": board_a.fen(),
                "fen_b": board_b.fen(),
                "operation": "add",
            },
        )

    with then("identical result/query boards are skipped for the next hit"):
        assert response.status_code == 200
        result = response.json()["result"]
        assert result["skipped_identical"] == 1
        neighbor = result["neighbor"]
        assert neighbor is not None
        assert neighbor["game_id"] == f"{4:016x}"
        assert neighbor["fen"] == decode_board(store.rows[3].packed_position).fen()
        return


def test_arithmetic_accepts_arbitrary_drag_drop_board_setups():
    with given("two syntactically valid boards that are not legal positions"):
        empty_board = chess.Board("8/8/8/8/8/8/8/8 w - - 0 1")
        queen_board = chess.Board("8/8/8/8/8/8/8/4Q3 w - - 0 1")
        backend = _backend_for(
            empty_board,
            queen_board,
            np.array([1.0, 0.0], dtype=np.float32),
            np.array([0.0, 1.0], dtype=np.float32),
            lambda latent: chess.Board(),
        )
        client = TestClient(create_app(backend=backend, store=None))

    with when("the arbitrary setups are combined"):
        response = client.post(
            "/api/arithmetic",
            json={
                "fen_a": empty_board.fen(),
                "fen_b": queen_board.fen(),
                "operation": "add",
            },
        )

    with then("the API encodes them without a legality gate"):
        assert response.status_code == 200
        payload = response.json()
        assert payload["positions"]["a"]["fen"] == empty_board.fen()
        assert payload["positions"]["b"]["fen"] == queen_board.fen()
        return


def test_arithmetic_rejects_invalid_inputs():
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

    with when("invalid FENs and bad operations are submitted"):
        invalid_fen = client.post(
            "/api/arithmetic",
            json={
                "fen_a": "not a fen",
                "fen_b": board_b.fen(),
                "operation": "add",
            },
        )
        missing_operation = client.post(
            "/api/arithmetic",
            json={"fen_a": board_a.fen(), "fen_b": board_b.fen()},
        )
        invalid_operation = client.post(
            "/api/arithmetic",
            json={
                "fen_a": board_a.fen(),
                "fen_b": board_b.fen(),
                "operation": "multiply",
            },
        )

    with then("the API returns readable validation errors"):
        assert invalid_fen.status_code == 400
        assert "FEN" in invalid_fen.json()["detail"]
        assert missing_operation.status_code == 422
        assert invalid_operation.status_code == 422
        return


def test_random_endpoint_returns_position_and_metadata():
    with given("one database position"):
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
        board_a, board_b = _pair()
        backend = _backend_for(
            board_a,
            board_b,
            np.array([1.0, 0.0], dtype=np.float32),
            np.array([0.0, 1.0], dtype=np.float32),
            lambda latent: board_a,
        )
        client = TestClient(create_app(backend=backend, store=store))

    with when("a random position is requested"):
        response = client.get("/api/random")

    with then("its FEN and database provenance are returned"):
        assert response.status_code == 200
        payload = response.json()
        assert payload["fen"] == decode_board(row.packed_position).fen()
        assert payload["game_id"] == "0123456789abcdef"
        assert payload["ply"] == 7
        assert payload["white_elo"] == 2500
        assert payload["black_elo"] == 2400
        assert payload["utc_date"] == "2024-05-06"
        assert payload["year"] == 2024
        assert payload["result"] == "1-0"
        assert payload["split"] == "test"
        assert payload["n_pieces"] == row.n_pieces
        assert payload["white"] == ""
        assert payload["black"] == ""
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
            create_app(backend=backend, store=MemoryPositionStore(dim=2))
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


def test_index_page_has_two_drag_drop_editors_and_controls():
    with given("the arithmetic web app"):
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

    with then("both board editors, palettes, random buttons and drag handlers exist"):
        assert response.status_code == 200
        html = response.text
        assert 'id="board-editor-a"' in html
        assert 'id="board-editor-b"' in html
        assert 'id="palette-a"' in html
        assert 'id="palette-b"' in html
        assert 'id="random-a"' in html
        assert 'id="random-b"' in html
        assert 'id="random-meta-a"' in html
        assert 'id="random-meta-b"' in html
        assert 'id="operation"' in html
        assert "/api/arithmetic" in html
        assert "/api/random" in html
        assert "dragstart" in html
        assert "dragover" in html
        assert "drop" in html
        return


def test_serve_cli_defaults_to_the_chosen_database():
    with given("no explicit arithmetic serve arguments"):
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
