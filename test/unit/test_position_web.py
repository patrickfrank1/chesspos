"""BDD tests for the position-search web UI."""

from __future__ import annotations

import datetime as dt
from pathlib import Path

import chess
import numpy as np
from fastapi.testclient import TestClient

from bdd import given, then, when
from position_support import FakeEmbedder, make_position_row
from src.dataset.token_stream import TokenStreamEncoder
from src.search.memory_store import MemoryPositionStore
from src.search.steering_vectors import SteeringVectorRow
from src.run.serve_position_search import parse_args as parse_serve_args
from src.app.position_search.app import create_app
from src.app.position_search.examples import EXAMPLES


class RecordingStore(MemoryPositionStore):
    def __init__(self, dim: int) -> None:
        super().__init__(dim)
        self.queries: list[np.ndarray] = []
        return

    def search(self, vector: np.ndarray, **kwargs):
        self.queries.append(np.asarray(vector, dtype=np.float32).copy())
        return super().search(vector, **kwargs)


def _steering_row(dim: int = 8) -> SteeringVectorRow:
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


def _client() -> tuple[TestClient, MemoryPositionStore]:
    store = MemoryPositionStore(dim=8)
    store.add(
        [
            make_position_row(game_id=1, ply=1),
            make_position_row(game_id=2, ply=2),
            make_position_row(game_id=3, ply=3),
        ]
    )
    app = create_app(store=store, embedder=FakeEmbedder(dim=8))
    return TestClient(app), store


def test_examples_are_legal_positions():
    with given("the built-in example positions"):
        examples = EXAMPLES

    with when("each example FEN is parsed"):
        boards = [chess.Board(example.fen) for example in examples]

    with then("every example is legal, labelled, and unique"):
        assert len(examples) >= 4
        assert all(board.is_valid() for board in boards)
        assert all(example.label.strip() for example in examples)
        assert len({example.fen for example in examples}) == len(examples)
    return


def test_examples_are_middlegames_not_openings():
    with given("the built-in example positions"):
        examples = EXAMPLES
        boards = [chess.Board(example.fen) for example in examples]

    with when("positions after move 10 with 20 or more pieces count as middlegames"):
        middlegames = [
            board
            for board in boards
            if board.fullmove_number >= 10 and len(board.piece_map()) >= 20
        ]

    with then("the dropdown offers several middlegames and no bare start position"):
        assert len(middlegames) >= 5
        assert chess.STARTING_FEN not in {example.fen for example in examples}
    return


def test_index_page_serves_the_search_form():
    with given("the web app"):
        client, _ = _client()

    with when("the index page is requested"):
        response = client.get("/")

    with then("the page contains the FEN input, the example selector and the API call"):
        assert response.status_code == 200
        assert "text/html" in response.headers["content-type"]
        html = response.text
        assert 'id="fen"' in html
        assert 'id="examples"' in html
        assert "/api/search" in html
        assert 'id="steering-select"' in html
        assert "/api/steering" in html
    return


def test_steering_endpoint_lists_available_vectors():
    with given("an app with one steering vector"):
        store = MemoryPositionStore(dim=8)
        store.add([make_position_row()])
        client = TestClient(
            create_app(
                store=store,
                embedder=FakeEmbedder(dim=8),
                steering_rows=[_steering_row()],
            )
        )

    with when("the steering catalogue endpoint is requested"):
        response = client.get("/api/steering")

    with then("the vector metadata and description are returned"):
        assert response.status_code == 200
        vectors = response.json()["vectors"]
        assert vectors[0]["vector_id"] == "board:TAC-14"
        assert vectors[0]["description"].startswith("Yes/no: ")
        assert vectors[0]["representation"] == "position"
        return


def test_search_endpoint_applies_steering_to_the_query_vector():
    with given("a recording store, fake embedder and board steering vector"):
        store = RecordingStore(dim=8)
        store.add([make_position_row()])
        row = _steering_row()
        client = TestClient(
            create_app(
                store=store,
                embedder=FakeEmbedder(dim=8),
                steering_rows=[row],
            )
        )

    with when("a search with steering is posted"):
        response = client.post(
            "/api/search",
            json={
                "fen": chess.STARTING_FEN,
                "n_games": 1,
                "k": 2,
                "steering": [{"key": "board:TAC-14", "strength": 1.0}],
            },
        )

    with then("the store sees normalize(q + lambda * v) and the response explains it"):
        assert response.status_code == 200
        base = FakeEmbedder(dim=8).embed([TokenStreamEncoder().encode(chess.Board())])[
            0
        ]
        expected = np.asarray(base, dtype=np.float32) + row.vector
        expected /= np.linalg.norm(expected)
        assert len(store.queries) == 1
        assert np.allclose(store.queries[0], expected, atol=1e-6)
        payload = response.json()
        assert payload["steering"][0]["vector_id"] == "board:TAC-14"
        assert payload["steering"][0]["strength"] == 1.0
        return


def test_search_endpoint_rejects_unknown_steering_keys():
    with given("an app with one steering vector"):
        store = MemoryPositionStore(dim=8)
        store.add([make_position_row()])
        client = TestClient(
            create_app(
                store=store,
                embedder=FakeEmbedder(dim=8),
                steering_rows=[_steering_row()],
            )
        )

    with when("a search references an unknown vector"):
        response = client.post(
            "/api/search",
            json={
                "fen": chess.STARTING_FEN,
                "steering": [{"key": "board:UNKNOWN", "strength": 1.0}],
            },
        )

    with then("the API answers with a readable 400"):
        assert response.status_code == 400
        assert "unknown steering key" in response.json()["detail"]
        return


def test_serve_cli_accepts_a_steering_database_path():
    with given("explicit steering database path"):
        argv = [
            "--index",
            "data/vector/ae-20k",
            "--checkpoint",
            "run/last.pt",
            "--steering-db",
            "data/vector/steering-vectors",
        ]

    with when("the arguments are parsed"):
        args = parse_serve_args(argv)

    with then("the steering database path is carried on the namespace"):
        assert args.steering_db == "data/vector/steering-vectors"
        return


def test_examples_endpoint_returns_selectable_positions():
    with given("the web app"):
        client, _ = _client()

    with when("the example list is requested"):
        response = client.get("/api/examples")

    with then("it returns every example with an id and a label"):
        assert response.status_code == 200
        examples = response.json()["examples"]
        assert [example["fen"] for example in examples] == [
            example.fen for example in EXAMPLES
        ]
        assert all(example["label"] for example in examples)
    return


def test_search_endpoint_returns_grouped_games_with_boards():
    with given("a store with three games"):
        client, _ = _client()

    with when("the starting position is searched for two games"):
        response = client.post(
            "/api/search",
            json={"fen": chess.STARTING_FEN, "n_games": 2, "k": 10},
        )

    with then("the response carries the query board and ranked game boards"):
        assert response.status_code == 200
        payload = response.json()
        assert payload["query"]["fen"] == chess.STARTING_FEN
        assert payload["query"]["svg"].startswith("<svg")
        games = payload["games"]
        assert len(games) == 2
        assert games[0]["score"] >= games[1]["score"]
        assert games[0]["svg"].startswith("<svg")
        assert {
            "game_id",
            "score",
            "ply",
            "match_count",
            "fen",
            "svg",
            "white_elo",
            "black_elo",
            "result",
            "year",
        } <= set(games[0])
    return


def test_search_endpoint_includes_player_names(tmp_path):
    with given("a games table with the matching game's players"):
        from src.search.games_store import GamesStore
        from src.search.moves import pack_moves
        from src.search.schema import OP_ECO_SOURCE_HEADER, GameRow

        games = GamesStore(tmp_path / "db", create=True, overwrite=True)
        games.add(
            [
                GameRow(
                    game_id=1,
                    header_id=1,
                    content_hash=b"\x01" * 16,
                    n_plies=2,
                    dedup_group_size=1,
                    white="Alice",
                    black="Bob",
                    white_elo=2500,
                    black_elo=2400,
                    result="1-0",
                    utc_date=dt.date(2026, 12, 9),
                    year=2026,
                    event="Test",
                    site="Test",
                    round="1",
                    eco="C20",
                    eco_id=1,
                    eco_source=OP_ECO_SOURCE_HEADER,
                    book_end_ply=0,
                    start_fen=None,
                    moves=tuple(pack_moves(["e2e4", "e7e5"])),
                    split="train",
                )
            ]
        )
        store = MemoryPositionStore(dim=8)
        store.add([make_position_row(game_id=1, ply=1)])
        client = TestClient(
            create_app(
                store=store,
                embedder=FakeEmbedder(dim=8),
                games_store=games,
            )
        )

    with when("the position is searched"):
        response = client.post(
            "/api/search",
            json={"fen": chess.STARTING_FEN, "n_games": 1, "k": 2},
        )

    with then("the returned game carries the player names"):
        assert response.status_code == 200
        game = response.json()["games"][0]
        assert game["white"] == "Alice"
        assert game["black"] == "Bob"
    return


def test_search_endpoint_reports_search_time():
    with given("the web app"):
        client, _ = _client()

    with when("the position is searched"):
        response = client.post(
            "/api/search",
            json={"fen": chess.STARTING_FEN, "n_games": 2, "k": 10},
        )

    with then("the response includes a non-negative search duration"):
        assert response.status_code == 200
        search_ms = response.json()["search_ms"]
        assert isinstance(search_ms, (int, float))
        assert search_ms >= 0.0
    return


def test_index_page_renders_player_names_and_search_time():
    with given("the web app"):
        client, _ = _client()

    with when("the index page is requested"):
        response = client.get("/")

    with then("the page renders player names and the search duration"):
        assert response.status_code == 200
        html = response.text
        assert 'metaRow("players"' in html
        assert "search_ms" in html
        assert "games matched in" in html
    return


def test_search_endpoint_honours_the_game_budget():
    with given("a store with three games"):
        client, _ = _client()

    with when("only one game is requested"):
        response = client.post(
            "/api/search",
            json={"fen": chess.STARTING_FEN, "n_games": 1, "k": 10},
        )

    with then("exactly one game is returned"):
        assert response.status_code == 200
        assert len(response.json()["games"]) == 1
    return


def test_search_endpoint_rejects_an_invalid_fen():
    with given("the web app"):
        client, _ = _client()

    with when("a malformed FEN is searched"):
        response = client.post("/api/search", json={"fen": "not a fen"})

    with then("the API answers with a readable 400 instead of crashing"):
        assert response.status_code == 400
        assert "FEN" in response.json()["detail"]
    return


def test_search_endpoint_requires_a_fen():
    with given("the web app"):
        client, _ = _client()

    with when("a request without a FEN is sent"):
        response = client.post("/api/search", json={})

    with then("request validation rejects it"):
        assert response.status_code == 422
    return


def test_info_endpoint_reports_the_index_size():
    with given("a store with three rows"):
        client, _ = _client()

    with when("the index info is requested"):
        response = client.get("/api/info")

    with then("the row count and dimension are reported"):
        assert response.status_code == 200
        payload = response.json()
        assert payload["rows"] == 3
        assert payload["dim"] == 8
    return


def test_serve_cli_defaults_to_localhost():
    with given("the required serve arguments"):
        argv = ["--index", "data/vector/ae-20k", "--checkpoint", "run/last.pt"]

    with when("the arguments are parsed"):
        args = parse_serve_args(argv)

    with then("the server binds to localhost and the default table"):
        assert args.index == "data/vector/ae-20k"
        assert args.checkpoint == "run/last.pt"
        assert args.host == "127.0.0.1"
        assert args.port == 8000
        assert args.table == "positions"
    return


def test_serve_cli_defaults_to_the_production_database():
    with given("no explicit serve database arguments"):
        db_root = Path("..") / "chessdata" / "position-db-otb"

    with when("the arguments are parsed"):
        args = parse_serve_args([])

    with then("the production database layout is selected"):
        assert Path(args.index) == db_root / "db"
        assert Path(args.checkpoint) == db_root / "models" / "best_step16000.pt"
        assert Path(args.opening_book_db) == db_root / "book_db"
        assert Path(args.openings_db) == db_root / "openings_db"
    return


def test_serve_cli_derives_the_layout_from_a_database_root():
    with given("an explicit database root"):
        db_root = Path("/tmp/position-db")

    with when("the arguments are parsed"):
        args = parse_serve_args(["--db-root", str(db_root)])

    with then("all stores resolve under that root"):
        assert Path(args.index) == db_root / "db"
        assert Path(args.checkpoint) == db_root / "models" / "best_step16000.pt"
        assert Path(args.opening_book_db) == db_root / "book_db"
        assert Path(args.openings_db) == db_root / "openings_db"
    return


def test_serve_cli_explicit_paths_override_the_production_defaults():
    with given("explicit paths for every store"):
        argv = [
            "--index",
            "data/vector/ae-20k",
            "--checkpoint",
            "run/last.pt",
            "--opening-book-db",
            "custom-book",
            "--openings-db",
            "custom-openings",
        ]

    with when("the arguments are parsed"):
        args = parse_serve_args(argv)

    with then("the explicit paths win over the production defaults"):
        assert args.index == "data/vector/ae-20k"
        assert args.checkpoint == "run/last.pt"
        assert args.opening_book_db == "custom-book"
        assert args.openings_db == "custom-openings"
    return


def test_game_endpoint_returns_a_replayed_game(tmp_path):
    with given("a games table and a position store"):
        from src.search.games_store import GamesStore
        from src.search.moves import pack_moves
        from src.search.schema import OP_ECO_SOURCE_HEADER, GameRow

        games = GamesStore(tmp_path / "db", create=True, overwrite=True)
        games.add(
            [
                GameRow(
                    game_id=0x0123456789ABCDEF,
                    header_id=1,
                    content_hash=b"\x01" * 16,
                    n_plies=2,
                    dedup_group_size=1,
                    white="Alice",
                    black="Bob",
                    white_elo=2500,
                    black_elo=2400,
                    result="1-0",
                    utc_date=dt.date(2026, 12, 9),
                    year=2026,
                    event="Test",
                    site="Test",
                    round="1",
                    eco="C20",
                    eco_id=1,
                    eco_source=OP_ECO_SOURCE_HEADER,
                    book_end_ply=0,
                    start_fen=None,
                    moves=tuple(pack_moves(["e2e4", "e7e5"])),
                    split="train",
                )
            ]
        )
        client = TestClient(
            create_app(
                store=MemoryPositionStore(dim=8),
                embedder=FakeEmbedder(dim=8),
                games_store=games,
            )
        )

    with when("the game is requested by its hex id"):
        response = client.get("/api/games/0123456789abcdef")

    with then("the replayed move list is returned"):
        assert response.status_code == 200
        payload = response.json()
        assert payload["white"] == "Alice"
        assert [move["uci"] for move in payload["moves"]] == ["e2e4", "e7e5"]
    return


def test_games_by_position_endpoint_groups_exact_occurrences():
    with given("a position store with a known position hash"):
        store = MemoryPositionStore(dim=8)
        store.add([make_position_row(game_id=7, ply=3, position_hash=42)])
        client = TestClient(create_app(store=store, embedder=FakeEmbedder(dim=8)))

    with when("the position hash is looked up"):
        response = client.get("/api/games/by-position", params={"position_hash": 42})

    with then("the matching game is returned"):
        assert response.status_code == 200
        payload = response.json()
        assert payload["games"][0]["game_id"] == f"{7:016x}"
        assert payload["games"][0]["ply"] == 3
    return


def test_opening_stats_endpoint_requires_the_book(tmp_path):
    with given("an app without opening tables"):
        client = TestClient(
            create_app(
                store=MemoryPositionStore(dim=8),
                embedder=FakeEmbedder(dim=8),
            )
        )

    with when("the opening endpoints are called"):
        stats = client.get("/api/openings/stats", params={"position_hash": 1})
        codes = client.get("/api/openings/codes", params={"position_hash": 1})

    with then("the app reports the missing configuration"):
        assert stats.status_code == 501
        assert codes.status_code == 501
    return
