"""PGN pass 1: headers, mainline moves, identity and metadata."""

from __future__ import annotations

import multiprocessing
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

import chess.pgn

from src.search.dedup import GameMetadata, parse_pgn_date
from src.search.game_identity import GameIdentity, compute_identity
from src.search.openings import EcoHeader, parse_eco_header
from src.search.rating_filter import RatingFilter


@dataclass(frozen=True)
class GameRecord:
    """One non-empty PGN game with its pass-1 identity and metadata."""

    source: str
    offset: int
    headers: dict[str, str]
    identity: GameIdentity
    metadata: GameMetadata
    moves: tuple[str, ...]
    start_fen: str | None
    eco: EcoHeader | None

    @property
    def game_id(self) -> int:
        return self.identity.game_id

    @property
    def content_hash(self) -> bytes:
        return self.identity.content_hash

    @property
    def n_plies(self) -> int:
        return self.identity.n_plies


@dataclass(frozen=True)
class PgnScan:
    """The result of scanning one PGN file."""

    records: tuple[GameRecord, ...] = ()
    games_seen: int = 0
    empty_games: int = 0
    parse_failures: int = 0
    rating_filtered: int = 0
    invalid_games: int = 0


def _int_header(headers: chess.pgn.Headers, key: str) -> int:
    raw = (headers.get(key) or "").strip()
    try:
        value = int(raw)
    except ValueError:
        return 0
    if 0 <= value < 2**16:
        return value
    return 0


def _supported_variant(headers: chess.pgn.Headers) -> bool:
    variant = (headers.get("Variant") or "").strip().casefold()
    return variant in ("", "standard", "from position", "chess")


def moves_replayable(start_fen: str | None, moves: Sequence[str]) -> bool:
    """Return whether UCI moves replay on a standard python-chess board."""
    try:
        board = chess.Board(start_fen) if start_fen else chess.Board()
        for uci in moves:
            board.push_uci(uci)
    except (chess.IllegalMoveError, ValueError, AssertionError):
        return False
    return True


def _record(source: str, offset: int, game: chess.pgn.Game) -> GameRecord:
    moves = tuple(move.uci() for move in game.mainline_moves())
    identity = compute_identity(game)
    headers = dict(game.headers)
    metadata = GameMetadata(
        content_hash=identity.content_hash,
        n_plies=len(moves),
        white=headers.get("White", ""),
        black=headers.get("Black", ""),
        white_elo=_int_header(game.headers, "WhiteElo"),
        black_elo=_int_header(game.headers, "BlackElo"),
        result=headers.get("Result", ""),
        date=parse_pgn_date(headers),
        event=headers.get("Event", ""),
        site=headers.get("Site", ""),
        has_pgn=True,
    )
    return GameRecord(
        source=source,
        offset=offset,
        headers=headers,
        identity=identity,
        metadata=metadata,
        moves=moves,
        start_fen=identity.start_fen,
        eco=parse_eco_header(headers),
    )


def scan_pgn(
    path: str | Path,
    *,
    limit: int | None = None,
    rating_filter: RatingFilter | None = None,
) -> PgnScan:
    """Scan one PGN, skipping header-only blocks and recording byte offsets."""
    source = str(path)
    records: list[GameRecord] = []
    games_seen = empty_games = parse_failures = rating_filtered = invalid_games = 0
    with Path(path).open("r", encoding="utf-8", errors="ignore") as handle:
        while limit is None or games_seen < limit:
            offset = handle.tell()
            try:
                game = chess.pgn.read_game(handle)
            except (ValueError, IndexError):
                parse_failures += 1
                continue
            if game is None:
                break
            games_seen += 1
            if rating_filter is not None and not rating_filter.accepts(
                _int_header(game.headers, "WhiteElo"),
                _int_header(game.headers, "BlackElo"),
            ):
                rating_filtered += 1
                continue
            if not _supported_variant(game.headers):
                invalid_games += 1
                continue
            if not any(game.mainline_moves()):
                empty_games += 1
                continue
            try:
                record = _record(source, offset, game)
            except (ValueError, IndexError, AssertionError):
                parse_failures += 1
                continue
            if not moves_replayable(record.start_fen, record.moves):
                invalid_games += 1
                continue
            records.append(record)
    return PgnScan(
        records=tuple(records),
        games_seen=games_seen,
        empty_games=empty_games,
        parse_failures=parse_failures,
        rating_filtered=rating_filtered,
        invalid_games=invalid_games,
    )


def _scan_one(
    item: tuple[str, int | None, RatingFilter | None],
) -> PgnScan:
    path, limit, rating_filter = item
    return scan_pgn(path, limit=limit, rating_filter=rating_filter)


def scan_pgn_files(
    paths: Sequence[str | Path],
    *,
    limit_per_file: int | None = None,
    workers: int = 0,
    rating_filter: RatingFilter | None = None,
) -> PgnScan:
    """Scan several PGNs, optionally in parallel worker processes."""
    string_paths = [str(path) for path in paths]
    if workers and workers > 1 and len(string_paths) > 1:
        context = multiprocessing.get_context("spawn")
        with ProcessPoolExecutor(
            max_workers=min(int(workers), len(string_paths)),
            mp_context=context,
        ) as pool:
            scans = list(
                pool.map(
                    _scan_one,
                    [(path, limit_per_file, rating_filter) for path in string_paths],
                )
            )
    else:
        scans = [
            scan_pgn(path, limit=limit_per_file, rating_filter=rating_filter)
            for path in string_paths
        ]
    records: list[GameRecord] = []
    games_seen = empty_games = parse_failures = rating_filtered = invalid_games = 0
    for scan in scans:
        records.extend(scan.records)
        games_seen += scan.games_seen
        empty_games += scan.empty_games
        parse_failures += scan.parse_failures
        rating_filtered += scan.rating_filtered
        invalid_games += scan.invalid_games
    return PgnScan(
        records=tuple(records),
        games_seen=games_seen,
        empty_games=empty_games,
        parse_failures=parse_failures,
        rating_filtered=rating_filtered,
        invalid_games=invalid_games,
    )
