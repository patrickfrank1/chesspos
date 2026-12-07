"""BDD tests for motif and piece-position reranking."""

from __future__ import annotations

import chess
import numpy as np
import pytest

from bdd import given, then, when
from src.dataset.motifs import MotifKind, MotifSchema, extract_features
from src.search.memory_store import MemoryPositionStore
from src.search.rerank import (
    RerankConfig,
    channel_similarity,
    default_piece_type_weights,
    default_square_weights,
    group_ranked_hits,
    motif_similarity,
    piece_position_score,
    rerank_hits,
)
from src.search.store import PositionHit
from position_support import FakeEmbedder, make_position_row


def _board_after(*moves: str) -> chess.Board:
    board = chess.Board()
    for move in moves:
        board.push_uci(move)
    return board


def _only_motifs(schema: MotifSchema, *motif_ids: str) -> dict[str, float]:
    """Return weights that disable every motif except the requested ones."""
    selected = set(motif_ids)
    return {motif.id: (1.0 if motif.id in selected else 0.0) for motif in schema.motifs}


def _hit(
    *,
    game_id: int,
    ply: int,
    distance: float,
    board: chess.Board | None = None,
) -> PositionHit:
    from src.dataset.token_stream import TokenStreamEncoder

    tokens = TokenStreamEncoder().encode(board or chess.Board())
    row = make_position_row(game_id=game_id, ply=ply, tokens=tokens)
    return PositionHit(
        game_id=row.game_id,
        ply=row.ply,
        packed_position=row.packed_position,
        distance=distance,
        white_elo=row.white_elo,
        black_elo=row.black_elo,
        utc_date=row.utc_date,
        year=row.year,
        result=row.result,
        split=row.split,
        n_pieces=row.n_pieces,
    )


def test_channel_similarity_is_kind_aware():
    with given("the five motif kinds"):
        kinds = MotifKind

    with when("representative query/candidate values are compared"):
        values = {
            "binary_match": channel_similarity(kinds.BINARY, 1, 1),
            "binary_miss": channel_similarity(kinds.BINARY, 1, 0),
            "count_half": channel_similarity(kinds.COUNT, 4, 2),
            "count_missing": channel_similarity(kinds.COUNT, 4, 0),
            "numeric_close": channel_similarity(kinds.NUMERIC, 10, 12),
            "numeric_far": channel_similarity(kinds.NUMERIC, 10, 30),
            "categorical_match": channel_similarity(kinds.CATEGORICAL, 2, 2),
            "categorical_miss": channel_similarity(kinds.CATEGORICAL, 2, 3),
            "ordinal_match": channel_similarity(kinds.ORDINAL, 1, 1),
        }

    with then("the comparison follows each channel kind"):
        assert values["binary_match"] == 1.0
        assert values["binary_miss"] == 0.0
        assert values["count_half"] == pytest.approx(0.5)
        assert values["count_missing"] == 0.0
        assert values["numeric_close"] == pytest.approx(1 - 2 / 12)
        assert values["numeric_far"] == pytest.approx(1 / 3)
        assert values["categorical_match"] == 1.0
        assert values["categorical_miss"] == 0.0
        assert values["ordinal_match"] == 1.0
    return


def test_motif_similarity_uses_active_query_channels_and_weights():
    with given("a starting position and the same position after 1.e4"):
        schema = MotifSchema.default()
        query = chess.Board()
        candidate = _board_after("e2e4")
        query_features = extract_features(query, schema)
        candidate_features = extract_features(candidate, schema)

    with when("only a matching motif is weighted"):
        same_pieces, matched, _ = motif_similarity(
            query_features,
            candidate_features,
            schema,
            _only_motifs(schema, "MAT-22"),
        )

    with when("only the changed turn channel is weighted"):
        turn_only, turn_matched, _ = motif_similarity(
            query_features,
            candidate_features,
            schema,
            _only_motifs(schema, "STA-01"),
        )

    with when("both motifs carry equal weight"):
        mixed, mixed_matched, _ = motif_similarity(
            query_features,
            candidate_features,
            schema,
            _only_motifs(schema, "MAT-22", "STA-01"),
        )

    with then("weights select which motif determines the score"):
        assert same_pieces == pytest.approx(1.0)
        assert "MAT-22" in matched
        assert turn_only == pytest.approx(0.0)
        assert "STA-01" not in turn_matched
        assert mixed == pytest.approx(0.5)
        assert "MAT-22" in mixed_matched
        assert "STA-01" not in mixed_matched
    return


def test_motif_similarity_is_one_for_an_identical_board():
    with given("the same board as query and candidate"):
        schema = MotifSchema.default()
        features = extract_features(chess.Board(), schema)

    with when("all motif weights are one"):
        score, matched, _ = motif_similarity(features, features, schema, {})

    with then("every active motif co-occurs"):
        assert score == pytest.approx(1.0)
        assert len(matched) > 20
    return


def test_piece_position_score_requires_same_colour_and_type():
    with given("a query with a white queen on d1"):
        query = chess.Board(None)
        query.set_piece_at(chess.D1, chess.Piece(chess.QUEEN, chess.WHITE))

    with when("the candidate has a black queen on d1"):
        candidate = chess.Board(None)
        candidate.set_piece_at(chess.D1, chess.Piece(chess.QUEEN, chess.BLACK))
        score = piece_position_score(
            query,
            candidate,
            default_square_weights(),
            default_piece_type_weights(),
        )

    with then("the colour mismatch does not count"):
        assert score == pytest.approx(0.0)
    return


def test_piece_position_score_respects_square_and_piece_weights():
    with given("the starting position and the same position after 1.e4"):
        query = chess.Board()
        candidate = _board_after("e2e4")

    with when("only the e2 square is weighted"):
        square_weights = np.zeros(64, dtype=np.float64)
        square_weights[chess.E2] = 1.0
        score = piece_position_score(
            query,
            candidate,
            square_weights,
            default_piece_type_weights(),
        )

    with when("only white pawns are weighted"):
        piece_weights = {key: 0.0 for key in default_piece_type_weights()}
        piece_weights["white_pawn"] = 1.0
        pawn_score = piece_position_score(
            query,
            candidate,
            default_square_weights(),
            piece_weights,
        )

    with then("the weights select the relevant pieces and squares"):
        assert score == pytest.approx(0.0)
        assert pawn_score == pytest.approx(7 / 8)
    return


def test_reranking_can_overtake_semantic_order_only_when_enabled():
    with given("three candidates whose semantic order differs from motif match"):
        hits = [
            _hit(game_id=1, ply=1, distance=0.30, board=chess.Board()),
            _hit(game_id=2, ply=3, distance=0.10, board=_board_after("e2e4")),
            _hit(
                game_id=3,
                ply=4,
                distance=0.20,
                board=_board_after("e2e4", "e7e5"),
            ),
        ]
        schema = MotifSchema.default()

    with when("no modifier strength is requested"):
        baseline = rerank_hits(
            hits,
            chess.Board(),
            RerankConfig(schema=schema, motif_strength=0.0, piece_strength=0.0),
        )

    with when("motif strength is enabled"):
        boosted = rerank_hits(
            hits,
            chess.Board(),
            RerankConfig(
                schema=schema,
                motif_weights=_only_motifs(schema, "KIN-24"),
                motif_strength=2.0,
                piece_strength=0.0,
            ),
        )

    with then("only the enabled reranker changes the order"):
        assert [ranked.hit.game_id for ranked in baseline] == [2, 3, 1]
        assert baseline[0].final_score == pytest.approx(0.90)
        assert boosted[0].hit.game_id == 1
        assert boosted[0].motif_score > boosted[1].motif_score
        assert boosted[0].matched_motifs
    return


def test_group_ranked_hits_keeps_the_best_reranked_position_per_game():
    with given("two hits from one game and one from another"):
        hits = [
            _hit(game_id=1, ply=1, distance=0.10, board=chess.Board()),
            _hit(game_id=1, ply=2, distance=0.20, board=_board_after("e2e4")),
            _hit(game_id=2, ply=3, distance=0.15, board=_board_after("d2d4")),
        ]
        schema = MotifSchema.default()
        ranked = rerank_hits(
            hits,
            chess.Board(),
            RerankConfig(schema=schema, motif_strength=1.0),
        )

    with when("the ranked hits are grouped"):
        games = group_ranked_hits(ranked, n_games=2)

    with then("the game score comes from its best reranked position"):
        assert games[0].game_id == 1
        assert games[0].best_ply == 1
        assert games[0].match_count == 2
        assert games[0].motif_score >= games[1].motif_score
    return


def test_search_endpoint_accepts_rerank_modifiers():
    with given("a store with three game positions"):
        from fastapi.testclient import TestClient
        from src.app.position_search.app import create_app
        from src.dataset.token_stream import TokenStreamEncoder

        encoder = TokenStreamEncoder()
        rows = [
            make_position_row(
                game_id=1,
                ply=1,
                tokens=encoder.encode(chess.Board()),
            ),
            make_position_row(
                game_id=2,
                ply=3,
                tokens=encoder.encode(_board_after("e2e4")),
            ),
            make_position_row(
                game_id=3,
                ply=4,
                tokens=encoder.encode(_board_after("e2e4", "e7e5")),
            ),
        ]
        store = MemoryPositionStore(dim=8)
        store.add(rows)
        app = create_app(
            store=store,
            embedder=FakeEmbedder(dim=8),
            motif_workers=1,
        )
        client = TestClient(app)

    with when("the motif profile for a FEN is requested"):
        motifs_response = client.post("/api/motifs", json={"fen": chess.STARTING_FEN})

    with then("the response exposes active motifs and piece controls"):
        assert motifs_response.status_code == 200
        payload = motifs_response.json()
        assert len(payload["squares"]) == 64
        assert len(payload["piece_types"]) == 12
        assert any(motif["id"] == "MAT-22" for motif in payload["motifs"])
        assert payload["squares"][chess.E2]["piece"] == "P"

    with when("a reranked search is requested"):
        search_response = client.post(
            "/api/search",
            json={
                "fen": chess.STARTING_FEN,
                "n_games": 2,
                "k": 1,
                "motif_strength": 1.0,
                "piece_strength": 1.0,
            },
        )

    with then("games carry semantic, motif and piece score components"):
        assert search_response.status_code == 200
        games = search_response.json()["games"]
        assert games
        assert {
            "score",
            "semantic_score",
            "motif_score",
            "piece_score",
            "matched_motifs",
        } <= set(games[0])
        assert games[0]["score"] >= games[-1]["score"]
    return


def test_search_uses_ten_times_k_candidates_when_reranking():
    with given("a store that records the requested candidate limit"):

        class RecordingStore(MemoryPositionStore):
            def __init__(self, dim: int) -> None:
                super().__init__(dim)
                self.limits: list[int] = []

            def search(self, vector, **kwargs):
                self.limits.append(int(kwargs["limit"]))
                return super().search(vector, **kwargs)

        from fastapi.testclient import TestClient
        from src.app.position_search.app import create_app

        store = RecordingStore(dim=8)
        store.add([make_position_row(game_id=1, ply=1)])
        app = create_app(
            store=store,
            embedder=FakeEmbedder(dim=8),
            motif_workers=1,
        )
        client = TestClient(app)

    with when("a search with reranking asks for k=3"):
        response = client.post(
            "/api/search",
            json={
                "fen": chess.STARTING_FEN,
                "n_games": 1,
                "k": 3,
                "motif_strength": 1.0,
            },
        )

    with then("the store is asked for ten times k candidates"):
        assert response.status_code == 200
        assert store.limits == [30]
    return
