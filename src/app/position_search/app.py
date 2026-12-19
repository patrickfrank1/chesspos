"""FastAPI app that serves the position-search web UI."""

from __future__ import annotations

from contextlib import asynccontextmanager
from pathlib import Path
import time
from typing import Sequence

import chess
import chess.svg
import numpy as np
from fastapi import FastAPI, HTTPException, Response
from fastapi.responses import HTMLResponse
from pydantic import BaseModel, Field

from src.dataset.motifs import MotifSchema, extract_features
from src.dataset.token_stream import TokenStreamEncoder
from src.search.codec import decode_board
from src.search.query import (
    GameHit,
    assemble_game,
    fetch_games,
    find_games_by_position,
    group_position_hits,
    opening_codes,
    opening_stats,
)
from src.search.schema import game_id_to_int
from src.search.steering import SteeringCatalog, SteeringChoice
from src.search.steering_vectors import SteeringVectorRow
from src.search.rerank import (
    RerankConfig,
    active_motifs,
    default_piece_type_weights,
    default_square_weights,
    group_ranked_hits,
    motif_workers_default,
    piece_type_payload,
    rerank_hits,
    square_payload,
)
from src.app.position_search.examples import EXAMPLES, Example

PAGE_PATH = Path(__file__).with_name("static") / "index.html"
QUERY_BOARD_SIZE = 320
RESULT_BOARD_SIZE = 200


class SteeringInput(BaseModel):
    """One steering vector term applied to the query embedding."""

    key: str = Field(min_length=1, max_length=128)
    strength: float = Field(default=1.0, ge=-8.0, le=8.0)


class SearchRequest(BaseModel):
    """JSON body accepted by ``POST /api/search``."""

    fen: str = Field(min_length=1, description="Position to search for")
    n_games: int = Field(default=10, ge=1, le=100)
    k: int = Field(default=500, ge=1, le=5000)
    motif_strength: float = Field(default=0.0, ge=0.0, le=4.0)
    piece_strength: float = Field(default=0.0, ge=0.0, le=4.0)
    motif_weights: dict[str, float] = Field(default_factory=dict)
    square_weights: list[float] = Field(default_factory=list)
    piece_type_weights: dict[str, float] = Field(default_factory=dict)
    steering: list[SteeringInput] = Field(default_factory=list, max_length=16)


class MotifRequest(BaseModel):
    """JSON body accepted by ``POST /api/motifs``."""

    fen: str = Field(min_length=1, description="Position to analyse")


def _parse_board(fen: str) -> chess.Board:
    try:
        board = chess.Board(fen)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=f"invalid FEN: {exc}") from exc
    if not board.is_valid():
        raise HTTPException(
            status_code=400,
            detail="invalid FEN: the position is not reachable",
        )
    return board


def _square_weights(values: list[float]) -> np.ndarray:
    if not values:
        return default_square_weights()
    if len(values) != 64:
        raise HTTPException(
            status_code=400,
            detail="square_weights must contain exactly 64 values",
        )
    weights = np.asarray(values, dtype=np.float64)
    if np.any(~np.isfinite(weights)) or np.any(weights < 0.0):
        raise HTTPException(
            status_code=400,
            detail="square_weights must be finite and non-negative",
        )
    return weights


def _board_svg(board: chess.Board, size: int) -> str:
    return chess.svg.board(board, size=size)


def _game_payload(game: GameHit, *, white: str = "", black: str = "") -> dict:
    payload = game.to_dict()
    payload["white"] = white
    payload["black"] = black
    payload["svg"] = _board_svg(decode_board(game.best_position), RESULT_BOARD_SIZE)
    return payload


def create_app(
    *,
    store,
    embedder,
    examples: Sequence[Example] = EXAMPLES,
    motif_workers: int | None = None,
    codec=None,
    nprobes: int = 20,
    candidate_limit: int = 500,
    games_store=None,
    opening_book=None,
    openings_store=None,
    steering_rows: Sequence[SteeringVectorRow] = (),
) -> FastAPI:
    """Build the app around an open position store and a checkpoint embedder."""
    examples = tuple(examples)
    encoder = TokenStreamEncoder()
    workers = motif_workers_default() if motif_workers is None else motif_workers
    schema = MotifSchema.default()
    steering_catalog = SteeringCatalog(steering_rows)

    @asynccontextmanager
    async def lifespan(_: FastAPI):
        yield
        store.close()

    app = FastAPI(title="chesspos position search", lifespan=lifespan)
    app.state.store = store
    app.state.embedder = embedder
    app.state.examples = examples
    app.state.motif_workers = workers
    app.state.motif_schema = schema
    app.state.steering_catalog = steering_catalog

    @app.get("/", response_class=HTMLResponse)
    def index() -> HTMLResponse:
        return HTMLResponse(
            PAGE_PATH.read_text(encoding="utf-8"),
            headers={"Cache-Control": "no-store"},
        )

    @app.get("/api/examples")
    def list_examples(response: Response) -> dict:
        response.headers["Cache-Control"] = "no-store"
        return {
            "examples": [
                {"label": example.label, "fen": example.fen} for example in examples
            ]
        }

    @app.get("/api/info")
    def info(response: Response) -> dict:
        response.headers["Cache-Control"] = "no-store"
        return {
            "rows": int(store.count()),
            "dim": int(embedder.dim),
            "steering_vectors": len(steering_catalog),
        }

    @app.get("/api/steering")
    def steering(response: Response) -> dict:
        response.headers["Cache-Control"] = "no-store"
        return {"vectors": steering_catalog.payload()}

    @app.post("/api/motifs")
    def motifs(request: MotifRequest, response: Response) -> dict:
        response.headers["Cache-Control"] = "no-store"
        board = _parse_board(request.fen)
        features = extract_features(board, schema)
        return {
            "fen": board.fen(),
            "svg": _board_svg(board, QUERY_BOARD_SIZE),
            "motifs": active_motifs(features, schema),
            "squares": square_payload(board),
            "piece_types": piece_type_payload(),
        }

    @app.post("/api/search")
    def search(request: SearchRequest) -> dict:
        started = time.perf_counter()
        board = _parse_board(request.fen)
        segment = encoder.encode(board)
        reranking = request.motif_strength > 0.0 or request.piece_strength > 0.0
        pool = request.k * 10 if reranking else request.k
        if codec is not None:
            pool = max(candidate_limit, pool)
        vectors = np.asarray(embedder.embed([segment]), dtype=np.float32)
        if vectors.shape != (1, embedder.dim):
            raise HTTPException(
                status_code=500,
                detail=(
                    f"embedder returned shape {vectors.shape}, "
                    f"expected {(1, embedder.dim)}"
                ),
            )
        applied_steering: list[dict] = []
        if request.steering:
            choices = [
                SteeringChoice(key=item.key, strength=item.strength)
                for item in request.steering
            ]
            try:
                steered, applied_steering = steering_catalog.apply(vectors[0], choices)
            except ValueError as error:
                raise HTTPException(status_code=400, detail=str(error)) from error
            vectors = steered.reshape(1, -1)
        if codec is not None:
            hits = store.search_codes(
                codec.quantize(vectors)[0],
                limit=pool,
                candidate_limit=pool,
                nprobes=nprobes,
            )
        else:
            hits = store.search(
                vectors[0],
                limit=pool,
                nprobes=nprobes,
                candidate_limit=max(candidate_limit, pool),
            )
        if reranking:
            config = RerankConfig(
                schema=schema,
                motif_weights=request.motif_weights,
                motif_strength=request.motif_strength,
                square_weights=_square_weights(request.square_weights),
                piece_type_weights=request.piece_type_weights
                or default_piece_type_weights(),
                piece_strength=request.piece_strength,
                workers=app.state.motif_workers,
            )
            ranked = rerank_hits(hits, board, config)
            games = group_ranked_hits(
                ranked,
                n_games=request.n_games,
                exclude_game_id=None,
            )
        else:
            games = group_position_hits(hits, n_games=request.n_games)
        rows = (
            fetch_games(games_store, [game.game_id for game in games])
            if games_store is not None and games
            else {}
        )
        payload_games = []
        for game in games:
            row = rows.get(game.game_id)
            payload_games.append(
                _game_payload(
                    game,
                    white=row.white if row is not None else "",
                    black=row.black if row is not None else "",
                )
            )
        search_ms = round((time.perf_counter() - started) * 1000.0, 1)
        return {
            "query": {
                "fen": board.fen(),
                "svg": _board_svg(board, QUERY_BOARD_SIZE),
            },
            "search_ms": search_ms,
            "steering": applied_steering,
            "games": payload_games,
        }

    @app.get("/api/games/by-position")
    def games_by_position(position_hash: int, n_games: int = 10) -> dict:
        hits = find_games_by_position(store, position_hash, n_games=n_games)
        fetched = (
            fetch_games(games_store, [hit.game_id for hit in hits])
            if games_store is not None
            else {}
        )
        payload = []
        for hit in hits:
            data = hit.to_dict()
            row = fetched.get(hit.game_id)
            data["game"] = (
                assemble_game(row, hit_ply=hit.best_ply) if row is not None else None
            )
            payload.append(data)
        return {
            "position_hash": f"{int(position_hash):016x}",
            "games": payload,
        }

    @app.get("/api/games/{game_id}")
    def game_by_id(game_id: str) -> dict:
        if games_store is None:
            raise HTTPException(status_code=501, detail="games table not configured")
        try:
            value = game_id_to_int(game_id)
        except ValueError as error:
            raise HTTPException(status_code=400, detail=str(error)) from error
        row = games_store.get(value)
        if row is None:
            raise HTTPException(status_code=404, detail="game not found")
        return assemble_game(row)

    @app.get("/api/openings/stats")
    def opening_stats_endpoint(position_hash: int) -> dict:
        if opening_book is None:
            raise HTTPException(status_code=501, detail="opening book not configured")
        return opening_stats(opening_book, position_hash)

    @app.get("/api/openings/codes")
    def opening_codes_endpoint(position_hash: int) -> dict:
        if opening_book is None or openings_store is None:
            raise HTTPException(status_code=501, detail="opening tables not configured")
        return opening_codes(opening_book, openings_store, position_hash)

    return app
