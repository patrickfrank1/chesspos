"""FastAPI app that serves the embedding-arithmetic web UI."""

from __future__ import annotations

from contextlib import asynccontextmanager
from pathlib import Path
import time
from typing import Literal

import chess
import chess.svg
import numpy as np
from fastapi import FastAPI, HTTPException, Response
from fastapi.responses import HTMLResponse
from pydantic import BaseModel, Field

from src.app.embedding_arithmetic.arithmetic import combine_latents
from src.app.embedding_interpolation.backend import InterpolationBackend
from src.app.embedding_interpolation.interpolation import normalize_rows
from src.dataset.token_stream import TokenStreamEncoder
from src.search.codec import decode_board, encode_board
from src.search.games_store import GamesStore
from src.search.schema import game_id_to_hex
from src.search.store import PositionHit, PositionStore

PAGE_PATH = Path(__file__).with_name("static") / "index.html"
RESULT_BOARD_SIZE = 300
NEIGHBOR_BOARD_SIZE = 240
INITIAL_NEIGHBOR_FETCH = 16
MAX_NEIGHBOR_FETCH = 512


class ArithmeticRequest(BaseModel):
    """JSON body accepted by ``POST /api/arithmetic``."""

    fen_a: str = Field(min_length=1, description="First position")
    fen_b: str = Field(min_length=1, description="Second position")
    operation: Literal["add", "subtract"] = Field(
        description="Combine the raw latents by addition or subtraction"
    )


def _parse_board(fen: str) -> chess.Board:
    """Parse any syntactically valid FEN, allowing drag-drop setup boards."""
    try:
        board = chess.Board(fen)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=f"invalid FEN: {exc}") from exc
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
    nprobes: int = 20,
    candidate_limit: int = 500,
) -> FastAPI:
    """Build the arithmetic app around a backend and optional position store."""
    encoder = TokenStreamEncoder()

    @asynccontextmanager
    async def lifespan(_: FastAPI):
        yield
        if store is not None:
            store.close()
        if games_store is not None:
            games_store.close()

    app = FastAPI(title="chesspos embedding arithmetic", lifespan=lifespan)
    app.state.backend = backend
    app.state.store = store
    app.state.games_store = games_store

    @app.get("/", response_class=HTMLResponse)
    def index() -> HTMLResponse:
        return HTMLResponse(
            PAGE_PATH.read_text(encoding="utf-8"),
            headers={"Cache-Control": "no-store"},
        )

    @app.get("/api/info")
    def info(response: Response) -> dict:
        response.headers["Cache-Control"] = "no-store"
        return {
            "rows": int(store.count()) if store is not None else 0,
            "dim": int(backend.dim),
            "nn_enabled": store is not None,
        }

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

    @app.post("/api/arithmetic")
    def arithmetic(request: ArithmeticRequest, response: Response) -> dict:
        response.headers["Cache-Control"] = "no-store"
        started = time.perf_counter()
        board_a = _parse_board(request.fen_a)
        board_b = _parse_board(request.fen_b)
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
        combined = combine_latents(latent_a, latent_b, request.operation)
        unit_result = normalize_rows(combined[None, :])[0]
        endpoints = normalize_rows(raw)
        decoded = backend.decode_latents(combined[None, :])
        if len(decoded) != 1:
            raise HTTPException(
                status_code=500,
                detail=f"backend decoded {len(decoded)} boards, expected 1",
            )
        result_board = decoded[0]
        neighbor = None
        skipped = 0
        if store is not None:
            excluded = {
                encode_board(board_a),
                encode_board(board_b),
                encode_board(result_board),
            }
            hit, skipped = _nearest_non_identical(
                store,
                unit_result,
                excluded=excluded,
                nprobes=nprobes,
                candidate_limit=candidate_limit,
            )
            if hit is not None:
                neighbor = _position_payload(hit)
        expression = "A + B" if request.operation == "add" else "A − B"
        elapsed_ms = round((time.perf_counter() - started) * 1000.0, 1)
        return {
            "nn_enabled": store is not None,
            "elapsed_ms": elapsed_ms,
            "operation": request.operation,
            "expression": expression,
            "positions": {
                "a": {
                    "fen": board_a.fen(),
                    "svg": _board_svg(board_a, RESULT_BOARD_SIZE),
                    "latent_norm": float(np.linalg.norm(latent_a)),
                },
                "b": {
                    "fen": board_b.fen(),
                    "svg": _board_svg(board_b, RESULT_BOARD_SIZE),
                    "latent_norm": float(np.linalg.norm(latent_b)),
                },
            },
            "result": {
                "latent_norm": float(np.linalg.norm(combined)),
                "cosine_to_a": float(np.dot(unit_result, endpoints[0])),
                "cosine_to_b": float(np.dot(unit_result, endpoints[1])),
                "decoded": {
                    "fen": result_board.fen(),
                    "svg": _board_svg(result_board, RESULT_BOARD_SIZE),
                    "valid": bool(result_board.is_valid()),
                },
                "neighbor": neighbor,
                "skipped_identical": skipped,
            },
        }

    return app
