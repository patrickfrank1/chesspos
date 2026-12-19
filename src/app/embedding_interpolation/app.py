"""FastAPI app that serves the embedding-interpolation web UI."""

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

from src.app.embedding_interpolation.backend import InterpolationBackend
from src.app.embedding_interpolation.interpolation import (
    interpolate_latents,
    normalize_rows,
)
from src.app.position_search.examples import EXAMPLES, Example
from src.dataset.token_stream import TokenStreamEncoder
from src.search.codec import decode_board, encode_board
from src.search.games_store import GamesStore
from src.search.schema import game_id_to_hex
from src.search.steering import SteeringCatalog, SteeringChoice
from src.search.steering_vectors import SteeringVectorRow
from src.search.store import PositionHit, PositionStore

PAGE_PATH = Path(__file__).with_name("static") / "index.html"
INPUT_BOARD_SIZE = 280
NODE_BOARD_SIZE = 260
NEIGHBOR_BOARD_SIZE = 220
INTERPOLATION_NODES = 7
INITIAL_NEIGHBOR_FETCH = 16
MAX_NEIGHBOR_FETCH = 512


class SteeringInput(BaseModel):
    """One steering vector term applied to nearest-neighbour queries."""

    key: str = Field(min_length=1, max_length=128)
    strength: float = Field(default=1.0, ge=-8.0, le=8.0)


class InterpolateRequest(BaseModel):
    """JSON body accepted by ``POST /api/interpolate``."""

    fen_a: str = Field(min_length=1, description="First position")
    fen_b: str = Field(min_length=1, description="Second position")
    steering: list[SteeringInput] = Field(default_factory=list, max_length=16)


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


def _board_svg(board: chess.Board, size: int) -> str:
    return chess.svg.board(board, size=size)


def _position_payload(hit: PositionHit) -> dict:
    board = decode_board(hit.packed_position)
    return {
        "game_id": game_id_to_hex(hit.game_id),
        "score": hit.score,
        "ply": hit.ply,
        "fen": board.fen(),
        "svg": _board_svg(board, NEIGHBOR_BOARD_SIZE),
        "white_elo": hit.white_elo,
        "black_elo": hit.black_elo,
        "utc_date": hit.utc_date.isoformat(),
        "year": hit.year,
        "result": hit.result,
        "split": hit.split,
        "n_pieces": hit.n_pieces,
    }


def _nearest_non_identical(
    store: PositionStore,
    vector: np.ndarray,
    *,
    excluded: set[bytes],
    nprobes: int,
    candidate_limit: int,
) -> tuple[PositionHit | None, int]:
    """Return the nearest hit whose packed board is not in ``excluded``."""
    limit = INITIAL_NEIGHBOR_FETCH
    while True:
        hits = store.search(
            vector,
            limit=limit,
            nprobes=nprobes,
            candidate_limit=max(candidate_limit, limit),
        )
        skipped = 0
        for hit in hits:
            if bytes(hit.packed_position) in excluded:
                skipped += 1
                continue
            return hit, skipped
        if len(hits) < limit or limit >= MAX_NEIGHBOR_FETCH:
            return None, skipped
        limit = min(limit * 2, MAX_NEIGHBOR_FETCH)


def create_app(
    *,
    backend: InterpolationBackend,
    store: PositionStore | None = None,
    games_store: GamesStore | None = None,
    examples: Sequence[Example] = EXAMPLES,
    nprobes: int = 20,
    candidate_limit: int = 500,
    steering_rows: Sequence[SteeringVectorRow] = (),
) -> FastAPI:
    """Build the interpolation app around a backend and optional position store."""
    examples = tuple(examples)
    encoder = TokenStreamEncoder()
    steering_catalog = SteeringCatalog(steering_rows)

    @asynccontextmanager
    async def lifespan(_: FastAPI):
        yield
        if store is not None:
            store.close()
        if games_store is not None:
            games_store.close()

    app = FastAPI(title="chesspos embedding interpolation", lifespan=lifespan)
    app.state.backend = backend
    app.state.store = store
    app.state.games_store = games_store
    app.state.examples = examples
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
            "rows": int(store.count()) if store is not None else 0,
            "dim": int(backend.dim),
            "nn_enabled": store is not None,
            "steering_vectors": len(steering_catalog),
        }

    @app.get("/api/steering")
    def steering(response: Response) -> dict:
        response.headers["Cache-Control"] = "no-store"
        return {"vectors": steering_catalog.payload()}

    @app.get("/api/random")
    def random_position(response: Response) -> dict:
        response.headers["Cache-Control"] = "no-store"
        if store is None:
            raise HTTPException(
                status_code=501,
                detail="position database not configured",
            )
        hit = store.random_position()
        if hit is None:
            raise HTTPException(
                status_code=404,
                detail="position database is empty",
            )
        game = games_store.get(hit.game_id) if games_store is not None else None
        return {
            "fen": decode_board(hit.packed_position).fen(),
            "game_id": game_id_to_hex(hit.game_id),
            "ply": hit.ply,
            "white": game.white if game is not None else "",
            "black": game.black if game is not None else "",
            "white_elo": hit.white_elo,
            "black_elo": hit.black_elo,
            "utc_date": hit.utc_date.isoformat(),
            "year": hit.year,
            "result": hit.result,
            "split": hit.split,
            "n_pieces": hit.n_pieces,
        }

    @app.post("/api/interpolate")
    def interpolate(request: InterpolateRequest, response: Response) -> dict:
        response.headers["Cache-Control"] = "no-store"
        started = time.perf_counter()
        board_a = _parse_board(request.fen_a)
        board_b = _parse_board(request.fen_b)
        choices = [
            SteeringChoice(key=item.key, strength=item.strength)
            for item in request.steering
        ]
        if choices and store is None:
            raise HTTPException(
                status_code=400,
                detail="steering requires a configured position database",
            )
        for choice in choices:
            try:
                steering_catalog.get(choice.key)
            except ValueError as error:
                raise HTTPException(status_code=400, detail=str(error)) from error
        segment_a = encoder.encode(board_a)
        segment_b = encoder.encode(board_b)
        raw = np.asarray(backend.encode_raw([segment_a, segment_b]), dtype=np.float32)
        if raw.shape != (2, backend.dim):
            raise HTTPException(
                status_code=500,
                detail=(
                    f"backend returned latent shape {raw.shape}, "
                    f"expected {(2, backend.dim)}"
                ),
            )
        latent_a = raw[0]
        latent_b = raw[1]
        endpoints = normalize_rows(raw)
        latents = interpolate_latents(
            latent_a,
            latent_b,
            nodes=INTERPOLATION_NODES,
        )
        unit_nodes = normalize_rows(latents)
        decoded_boards = backend.decode_latents(latents)
        if len(decoded_boards) != INTERPOLATION_NODES:
            raise HTTPException(
                status_code=500,
                detail=(
                    f"backend decoded {len(decoded_boards)} boards, "
                    f"expected {INTERPOLATION_NODES}"
                ),
            )
        alphas = np.linspace(0.0, 1.0, INTERPOLATION_NODES)
        input_packed = {encode_board(board_a), encode_board(board_b)}
        nodes = []
        applied_steering: list[dict] = []
        for index, board in enumerate(decoded_boards):
            excluded = set(input_packed)
            excluded.add(encode_board(board))
            search_vector = unit_nodes[index]
            if choices:
                try:
                    search_vector, applied_steering = steering_catalog.apply(
                        unit_nodes[index], choices
                    )
                except ValueError as error:
                    raise HTTPException(status_code=400, detail=str(error)) from error
            neighbor = None
            skipped = 0
            if store is not None:
                hit, skipped = _nearest_non_identical(
                    store,
                    search_vector,
                    excluded=excluded,
                    nprobes=nprobes,
                    candidate_limit=candidate_limit,
                )
                if hit is not None:
                    neighbor = _position_payload(hit)
            nodes.append(
                {
                    "index": index,
                    "alpha": float(alphas[index]),
                    "latent_norm": float(np.linalg.norm(latents[index])),
                    "cosine_to_a": float(np.dot(unit_nodes[index], endpoints[0])),
                    "cosine_to_b": float(np.dot(unit_nodes[index], endpoints[1])),
                    "steered": bool(choices),
                    "decoded": {
                        "fen": board.fen(),
                        "svg": _board_svg(board, NODE_BOARD_SIZE),
                        "valid": bool(board.is_valid()),
                    },
                    "neighbor": neighbor,
                    "skipped_identical": skipped,
                }
            )
        elapsed_ms = round((time.perf_counter() - started) * 1000.0, 1)
        return {
            "nn_enabled": store is not None,
            "elapsed_ms": elapsed_ms,
            "steering": applied_steering,
            "positions": {
                "a": {
                    "fen": board_a.fen(),
                    "svg": _board_svg(board_a, INPUT_BOARD_SIZE),
                    "latent_norm": float(np.linalg.norm(latent_a)),
                },
                "b": {
                    "fen": board_b.fen(),
                    "svg": _board_svg(board_b, INPUT_BOARD_SIZE),
                    "latent_norm": float(np.linalg.norm(latent_b)),
                },
            },
            "nodes": nodes,
        }

    return app
