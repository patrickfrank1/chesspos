"""Group position hits into games and run end-to-end queries."""

from __future__ import annotations

import datetime as dt
from dataclasses import dataclass
from typing import Sequence

import chess
import numpy as np

from src.search.codec import decode_board
from src.search.game_windows_store import GameWindowHit, GameWindowsStore
from src.search.games_store import GamesStore
from src.search.moves import unpack_move
from src.search.opening_book_store import OpeningBookStore
from src.search.openings_store import OpeningsStore
from src.search.position_hash import position_hash
from src.search.schema import GameRow, game_id_to_hex
from src.search.store import PositionFilter, PositionHit, PositionStore
from src.search.vector_codec import AffineCodec


@dataclass(frozen=True)
class GameHit:
    """One game ranked by its best matching position."""

    game_id: int
    score: float
    best_ply: int
    best_position: bytes
    match_count: int
    white_elo: int
    black_elo: int
    utc_date: dt.date
    year: int
    result: str
    split: str
    n_pieces: int
    semantic_score: float | None = None
    motif_score: float = 0.0
    piece_score: float = 0.0
    matched_motifs: tuple[str, ...] = ()

    def to_dict(self) -> dict:
        return {
            "game_id": game_id_to_hex(self.game_id),
            "score": self.score,
            "ply": self.best_ply,
            "match_count": self.match_count,
            "fen": decode_board(self.best_position).fen(),
            "white_elo": self.white_elo,
            "black_elo": self.black_elo,
            "utc_date": self.utc_date.isoformat(),
            "year": self.year,
            "result": self.result,
            "split": self.split,
            "n_pieces": self.n_pieces,
            "semantic_score": self.semantic_score,
            "motif_score": self.motif_score,
            "piece_score": self.piece_score,
            "matched_motifs": list(self.matched_motifs),
        }


def _game_hit(game_id: int, hits: Sequence[PositionHit]) -> GameHit:
    ordered = sorted(hits, key=lambda hit: (hit.distance, hit.ply))
    best = ordered[0]
    return GameHit(
        game_id=game_id,
        score=best.score,
        best_ply=best.ply,
        best_position=best.packed_position,
        match_count=len(hits),
        white_elo=best.white_elo,
        black_elo=best.black_elo,
        utc_date=best.utc_date,
        year=best.year,
        result=best.result,
        split=best.split,
        n_pieces=best.n_pieces,
        semantic_score=best.score,
    )


def group_position_hits(
    hits: Sequence[PositionHit],
    *,
    n_games: int = 10,
    exclude_game_id: int | None = None,
) -> list[GameHit]:
    """Collapse position hits into one ranked entry per game."""
    if n_games <= 0:
        return []
    grouped: dict[int, list[PositionHit]] = {}
    for hit in hits:
        if exclude_game_id is not None and hit.game_id == exclude_game_id:
            continue
        grouped.setdefault(hit.game_id, []).append(hit)
    games = [_game_hit(game_id, group) for game_id, group in grouped.items()]
    games.sort(key=lambda game: (-game.score, game.game_id))
    return games[:n_games]


def search_games_from_vector(
    *,
    store: PositionStore,
    vector: np.ndarray,
    n_games: int = 10,
    candidate_limit: int = 500,
    filter: PositionFilter | None = None,
    nprobes: int | None = 20,
    refine_factor: int | None = None,
    exact: bool = False,
    partitions: Sequence[str] | None = None,
    codec: AffineCodec | None = None,
) -> list[GameHit]:
    """Search game hits from an already-computed query vector."""
    values = np.asarray(vector, dtype=np.float32).ravel()
    if values.size == 0:
        raise ValueError("query vector cannot be empty")
    if codec is not None:
        codes = codec.quantize(values.reshape(1, -1))[0]
        hits = store.search_codes(
            codes,
            limit=candidate_limit,
            candidate_limit=candidate_limit,
            nprobes=nprobes or 20,
            filter=filter,
        )
    else:
        hits = store.search(
            values,
            limit=candidate_limit,
            filter=filter,
            nprobes=nprobes,
            refine_factor=refine_factor,
            exact=exact,
            partitions=partitions,
            candidate_limit=candidate_limit,
        )
    return group_position_hits(
        hits,
        n_games=n_games,
        exclude_game_id=None if filter is None else filter.exclude_game_id,
    )


def search_games(
    *,
    store: PositionStore,
    embedder,
    segment: np.ndarray,
    n_games: int = 10,
    candidate_limit: int = 500,
    filter: PositionFilter | None = None,
    nprobes: int | None = 20,
    refine_factor: int | None = None,
    exact: bool = False,
    partitions: Sequence[str] | None = None,
    codec: AffineCodec | None = None,
) -> list[GameHit]:
    """Embed a query position, search, and group the hits by game."""
    vectors = np.asarray(embedder.embed([segment]), dtype=np.float32)
    if vectors.shape != (1, embedder.dim):
        raise ValueError(
            f"embedder returned shape {vectors.shape}, expected {(1, embedder.dim)}"
        )
    return search_games_from_vector(
        store=store,
        vector=vectors[0],
        n_games=n_games,
        candidate_limit=candidate_limit,
        filter=filter,
        nprobes=nprobes,
        refine_factor=refine_factor,
        exact=exact,
        partitions=partitions,
        codec=codec,
    )


@dataclass(frozen=True)
class PlyRecord:
    """One replayed mainline ply."""

    ply: int
    uci: str
    san: str
    fen: str


@dataclass(frozen=True)
class GameReplay:
    """A replayed game from its stored start position."""

    start_fen: str
    plies: tuple[PlyRecord, ...]


def replay_game(game: GameRow) -> GameReplay:
    """Replay the stored UCI moves into SAN and per-ply FENs."""
    board = chess.Board(game.start_fen) if game.start_fen else chess.Board()
    start_fen = board.fen()
    plies: list[PlyRecord] = []
    for ply, code in enumerate(game.moves, start=1):
        move = chess.Move.from_uci(unpack_move(int(code)))
        if move not in board.legal_moves:
            raise ValueError(
                f"move {move.uci()} at ply {ply} is illegal from {board.fen()}"
            )
        san = board.san(move)
        board.push(move)
        plies.append(PlyRecord(ply=ply, uci=move.uci(), san=san, fen=board.fen()))
    return GameReplay(start_fen=start_fen, plies=tuple(plies))


def assemble_game(game: GameRow, *, hit_ply: int | None = None) -> dict:
    """Build the full display payload for one game."""
    replay = replay_game(game)
    return {
        "game_id": game_id_to_hex(game.game_id),
        "white": game.white,
        "black": game.black,
        "white_elo": game.white_elo,
        "black_elo": game.black_elo,
        "result": game.result,
        "utc_date": game.utc_date.isoformat(),
        "year": game.year,
        "event": game.event,
        "site": game.site,
        "round": game.round,
        "eco": game.eco,
        "eco_id": game.eco_id,
        "eco_source": game.eco_source,
        "start_fen": replay.start_fen,
        "match_ply": hit_ply,
        "moves": [
            {
                "ply": record.ply,
                "uci": record.uci,
                "san": record.san,
                "fen": record.fen,
            }
            for record in replay.plies
        ],
    }


def fetch_games(store: GamesStore, game_ids: Sequence[int]) -> dict[int, GameRow]:
    """Fetch games in one batched lookup (no N+1 queries)."""
    return store.get_many([int(value) for value in game_ids])


def find_games_by_position(
    store: PositionStore,
    position_hash: int,
    *,
    n_games: int = 10,
    limit: int = 1000,
) -> list[GameHit]:
    """Find games containing an exact position, grouped by game."""
    if n_games <= 0 or limit <= 0:
        return []
    hits = store.find_by_position_hash(int(position_hash), limit=limit)
    return group_position_hits(hits, n_games=n_games)


@dataclass(frozen=True)
class GameWindowGameHit:
    """One game ranked by its best matching 30-ply window."""

    game_id: int
    score: float
    window_index: int
    start_ply: int
    end_ply: int
    n_positions: int
    match_count: int
    year: int
    utc_date: dt.date
    white_elo: int
    black_elo: int
    result: str
    split: str

    def to_dict(self) -> dict:
        return {
            "game_id": game_id_to_hex(self.game_id),
            "score": self.score,
            "window_index": self.window_index,
            "start_ply": self.start_ply,
            "end_ply": self.end_ply,
            "n_positions": self.n_positions,
            "match_count": self.match_count,
            "year": self.year,
            "utc_date": self.utc_date.isoformat(),
            "white_elo": self.white_elo,
            "black_elo": self.black_elo,
            "result": self.result,
            "split": self.split,
        }


def group_game_window_hits(
    hits: Sequence[GameWindowHit], *, n_games: int = 10
) -> list[GameWindowGameHit]:
    """Collapse window hits into one ranked entry per game."""
    if n_games <= 0:
        return []
    grouped: dict[int, list[GameWindowHit]] = {}
    for hit in hits:
        grouped.setdefault(hit.game_id, []).append(hit)
    games = []
    for game_id, window_hits in grouped.items():
        best = max(window_hits, key=lambda hit: hit.score)
        games.append(
            GameWindowGameHit(
                game_id=game_id,
                score=best.score,
                window_index=best.window_index,
                start_ply=best.start_ply,
                end_ply=best.end_ply,
                n_positions=best.n_positions,
                match_count=len(window_hits),
                year=best.year,
                utc_date=best.utc_date,
                white_elo=best.white_elo,
                black_elo=best.black_elo,
                result=best.result,
                split=best.split,
            )
        )
    games.sort(key=lambda game: (-game.score, game.game_id))
    return games[:n_games]


def search_game_windows(
    *,
    store: GameWindowsStore,
    codes: np.ndarray,
    n_games: int = 10,
    candidate_limit: int = 500,
    nprobes: int = 20,
    window_index: int | None = None,
    filter: PositionFilter | None = None,
) -> list[GameWindowGameHit]:
    """Search game windows and group the hits by game."""
    hits = store.search(
        codes,
        limit=candidate_limit,
        candidate_limit=candidate_limit,
        nprobes=nprobes,
        window_index=window_index,
        filter=filter,
    )
    return group_game_window_hits(hits, n_games=n_games)


def opening_stats(store: OpeningBookStore, position_hash_value: int) -> dict:
    """Return the U5 opening-statistics payload for one book node."""
    node = store.node(position_hash_value)
    stats = store.stats_for(position_hash_value)
    yearly = store.yearly_for(position_hash_value)
    moves = store.moves_for(position_hash_value)
    payload = {
        "position_hash": f"{int(position_hash_value):016x}",
        "in_book": node is not None,
        "games": stats.games if stats is not None else 0,
        "white_wins": stats.white_wins if stats is not None else 0,
        "black_wins": stats.black_wins if stats is not None else 0,
        "draws": stats.draws if stats is not None else 0,
        "score_white": stats.score_white if stats is not None else 0.0,
        "avg_white_elo": stats.avg_white_elo if stats is not None else 0.0,
        "avg_black_elo": stats.avg_black_elo if stats is not None else 0.0,
        "first_year": stats.first_year if stats is not None else 0,
        "last_year": stats.last_year if stats is not None else 0,
        "yearly": [
            {
                "year": row.year,
                "games": row.games,
                "white_wins": row.white_wins,
                "black_wins": row.black_wins,
                "draws": row.draws,
                "score_white": row.score_white,
            }
            for row in yearly
        ],
        "moves": [
            {
                "move_uci": row.move_uci,
                "games": row.games,
                "white_wins": row.white_wins,
                "black_wins": row.black_wins,
                "draws": row.draws,
                "score_white": row.score_white,
            }
            for row in moves
        ],
    }
    return payload


def _opening_payload(
    store: OpeningBookStore,
    openings_store: OpeningsStore,
    position_hash_value: int,
) -> list[dict]:
    payload = []
    for code in store.codes_for(position_hash_value):
        opening = openings_store.get(code.eco_id)
        payload.append(
            {
                "eco_id": code.eco_id,
                "eco": opening.eco if opening is not None else "",
                "name": opening.name if opening is not None else "",
                "variation": opening.variation if opening is not None else None,
                "source": code.source,
            }
        )
    payload.sort(key=lambda item: (item["eco"], item["eco_id"]))
    return payload


def opening_codes(
    store: OpeningBookStore,
    openings_store: OpeningsStore,
    position_hash_value: int,
) -> dict:
    """Return the U6 codes for one position."""
    codes = _opening_payload(store, openings_store, position_hash_value)
    node = store.node(position_hash_value)
    return {
        "position_hash": f"{int(position_hash_value):016x}",
        "in_book": node is not None or bool(codes),
        "codes": codes,
    }


def opening_codes_for_moves(
    store: OpeningBookStore,
    openings_store: OpeningsStore,
    moves: Sequence[str],
    *,
    start_fen: str | None = None,
) -> dict:
    """Walk a move sequence and return the deepest matching opening codes."""
    board = chess.Board(start_fen) if start_fen else chess.Board()
    matches = []
    for ply, uci in enumerate(moves, start=1):
        board.push(chess.Move.from_uci(str(uci)))
        value = position_hash(board)
        codes = _opening_payload(store, openings_store, value)
        if codes:
            matches.append({"ply": ply, "position_hash": value, "codes": codes})
    deepest = matches[-1] if matches else None
    return {
        "in_book": deepest is not None,
        "deepest_ply": deepest["ply"] if deepest is not None else 0,
        "position_hash": (
            f"{deepest['position_hash']:016x}" if deepest is not None else None
        ),
        "codes": deepest["codes"] if deepest is not None else [],
        "matches": matches,
    }
