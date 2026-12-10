"""Pass-1 PGN ingest: games sidecar, dedup projection and aliases."""

from __future__ import annotations

import datetime as dt
import hashlib
from collections import Counter
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Mapping, Sequence

import chess
import numpy as np

from src.dataset.token_stream import TokenStreamEncoder
from src.search.codec import encode_position
from src.search.dedup import (
    DedupCandidate,
    DedupPlan,
    GameMetadata,
    plan_dedup,
)
from src.search.dedup_store import DedupStore
from src.search.embed_batch import embed_windows
from src.search.game_windows import game_windows
from src.search.game_windows_store import GameWindowsStore
from src.search.games_store import GamesStore
from src.search.index import piece_count
from src.search.moves import pack_moves
from src.search.opening_cut import compute_opening_cut
from src.search.opening_ingest import opening_observations, write_opening_batch
from src.search.openings import map_eco_to_id
from src.search.pgn import GameRecord, scan_pgn_files
from src.search.position_hash import position_hash
from src.search.schema import (
    OP_ECO_SOURCE_HEADER,
    OP_ECO_SOURCE_UNKNOWN,
    UNKNOWN_DATE,
    GameAliasRow,
    GameContentRow,
    GameRow,
    GameWindowRow,
    PositionRow,
)
from src.search.store import PositionStore
from src.search.vector_codec import AffineCodec


@dataclass(frozen=True)
class IngestStats:
    """Counters for one pass-1 ingest batch."""

    games_seen: int
    empty_games: int
    parse_failures: int
    games_accepted: int
    same_content_candidates: int
    duplicates_exact: int
    duplicates_near: int
    duplicates_ambiguous: int
    positions: int = 0
    game_windows: int = 0
    opening_occurrences: int = 0

    def to_dict(self) -> dict:
        return {
            "games_seen": self.games_seen,
            "empty_games": self.empty_games,
            "parse_failures": self.parse_failures,
            "games_accepted": self.games_accepted,
            "same_content_candidates": self.same_content_candidates,
            "duplicates_exact": self.duplicates_exact,
            "duplicates_near": self.duplicates_near,
            "duplicates_ambiguous": self.duplicates_ambiguous,
            "positions": self.positions,
            "game_windows": self.game_windows,
            "opening_occurrences": self.opening_occurrences,
        }


def split_for_game(game_id: int, train_ratio: float = 0.9) -> str:
    """Derive a deterministic train/test split from the game id."""
    digest = hashlib.sha1(str(int(game_id)).encode("ascii")).digest()
    uniform = int.from_bytes(digest[:8], "big") / 2**64
    return "train" if uniform < train_ratio else "test"


def record_to_game_row(
    record: GameRecord,
    *,
    dedup_group_size: int = 1,
    code_ids: Mapping[str, int] | None = None,
    name_ids: Mapping[tuple[str, str], int] | None = None,
) -> GameRow:
    """Convert a pass-1 record into the ``games`` row shape."""
    date = record.metadata.date or UNKNOWN_DATE
    year = date.year if date != UNKNOWN_DATE else 0
    eco = record.eco.eco if record.eco is not None else ""
    eco_id = 0
    if eco:
        eco_id = map_eco_to_id(
            eco,
            record.eco.name if record.eco is not None else "",
            code_ids=code_ids or {},
            name_ids=name_ids or {},
        )
    return GameRow(
        game_id=record.game_id,
        header_id=record.identity.header_id,
        content_hash=record.content_hash,
        n_plies=record.n_plies,
        dedup_group_size=dedup_group_size,
        white=record.metadata.white,
        black=record.metadata.black,
        white_elo=record.metadata.white_elo,
        black_elo=record.metadata.black_elo,
        result=record.metadata.result,
        utc_date=date,
        year=year,
        event=record.metadata.event,
        site=record.metadata.site,
        round=record.headers.get("Round", ""),
        eco=eco,
        eco_id=eco_id,
        eco_source=OP_ECO_SOURCE_HEADER if eco else OP_ECO_SOURCE_UNKNOWN,
        book_end_ply=0,
        start_fen=record.start_fen,
        moves=tuple(pack_moves(record.moves)),
        split=split_for_game(record.game_id),
        source_id=0,
    )


def existing_candidates(
    records: Sequence[GameRecord],
    dedup_store: DedupStore,
    games_store: GamesStore,
) -> dict[bytes, list[DedupCandidate]]:
    """Build the content-hash lookup for only the hashes in this batch."""
    hashes = {record.content_hash for record in records}
    content_rows = dedup_store.content_rows_for_hashes(hashes)
    games = games_store.get_many([row.canonical_game_id for row in content_rows])
    grouped: dict[bytes, list[DedupCandidate]] = {}
    for row in content_rows:
        game = games.get(row.canonical_game_id)
        if game is None:
            continue
        date = None if game.utc_date == UNKNOWN_DATE else game.utc_date
        metadata = GameMetadata(
            content_hash=row.content_hash,
            n_plies=game.n_plies,
            white=game.white,
            black=game.black,
            white_elo=game.white_elo,
            black_elo=game.black_elo,
            result=game.result,
            date=date,
            event=game.event,
            site=game.site,
            has_pgn=False,
        )
        grouped.setdefault(row.content_hash, []).append(
            DedupCandidate(
                game_id=game.game_id,
                metadata=metadata,
                source="database",
            )
        )
    return grouped


def build_plan(
    records: Sequence[GameRecord],
    *,
    existing: Mapping[bytes, Sequence[DedupCandidate]] | None = None,
) -> DedupPlan:
    """Plan the dedup decisions for a set of pass-1 records."""
    candidates = [
        DedupCandidate(
            game_id=record.game_id,
            metadata=record.metadata,
            source=record.source,
        )
        for record in records
    ]
    return plan_dedup(candidates, existing)


def ingest_pgns(
    paths: Sequence[str | Path],
    *,
    games_store: GamesStore,
    dedup_store: DedupStore,
    limit_per_file: int | None = None,
    today: dt.date | None = None,
    code_ids: Mapping[str, int] | None = None,
    name_ids: Mapping[tuple[str, str], int] | None = None,
) -> IngestStats:
    """Run pass 1 and return only the counters."""
    return ingest_pass1(
        paths,
        games_store=games_store,
        dedup_store=dedup_store,
        limit_per_file=limit_per_file,
        today=today,
        code_ids=code_ids,
        name_ids=name_ids,
    ).stats


@dataclass(frozen=True)
class IngestPass1Result:
    """Pass-1 counters plus the accepted records for pass 2."""

    stats: IngestStats
    accepted: tuple[GameRecord, ...]
    plan: DedupPlan


def ingest_pass1(
    paths: Sequence[str | Path],
    *,
    games_store: GamesStore,
    dedup_store: DedupStore,
    limit_per_file: int | None = None,
    today: dt.date | None = None,
    code_ids: Mapping[str, int] | None = None,
    name_ids: Mapping[tuple[str, str], int] | None = None,
) -> IngestPass1Result:
    """Run pass 1: scan, dedup, write games and the dedup projection."""
    scan = scan_pgn_files(paths, limit_per_file=limit_per_file)
    existing = existing_candidates(scan.records, dedup_store, games_store)
    plan = build_plan(scan.records, existing=existing)
    day = today or dt.date.today()

    records_by_id = {record.game_id: record for record in scan.records}
    alias_counts = Counter(alias.canonical_game_id for alias in plan.aliases)
    rows = [
        record_to_game_row(
            records_by_id[candidate.game_id],
            dedup_group_size=1 + alias_counts.get(candidate.game_id, 0),
            code_ids=code_ids,
            name_ids=name_ids,
        )
        for candidate in plan.accepted
    ]
    games_store.add(rows)

    content_rows = []
    for candidate in plan.accepted:
        record = records_by_id[candidate.game_id]
        content_rows.append(
            GameContentRow(
                content_hash=record.content_hash,
                canonical_game_id=record.game_id,
                n_variants=1 + alias_counts.get(record.game_id, 0),
                n_plies=record.n_plies,
                first_seen=day,
                last_seen=day,
            )
        )
    dedup_store.add_content(content_rows)

    alias_rows = [
        GameAliasRow(
            alias_game_id=alias.alias_game_id,
            canonical_game_id=alias.canonical_game_id,
            content_hash=alias.content_hash,
            source=alias.source,
            reason=alias.reason,
            ingested_at=day,
        )
        for alias in plan.aliases
    ]
    dedup_store.add_alias(alias_rows)

    stats = IngestStats(
        games_seen=scan.games_seen,
        empty_games=scan.empty_games,
        parse_failures=scan.parse_failures,
        games_accepted=len(plan.accepted),
        same_content_candidates=plan.same_content_candidates,
        duplicates_exact=plan.duplicates_exact,
        duplicates_near=plan.duplicates_near,
        duplicates_ambiguous=plan.duplicates_ambiguous,
    )
    accepted = tuple(records_by_id[candidate.game_id] for candidate in plan.accepted)
    return IngestPass1Result(stats=stats, accepted=accepted, plan=plan)


def record_segments(record: GameRecord) -> tuple[list[np.ndarray], list[int]]:
    """Replay a record into token segments and Polyglot position hashes."""
    board = chess.Board(record.start_fen) if record.start_fen else chess.Board()
    encoder = TokenStreamEncoder()
    segments: list[np.ndarray] = []
    hashes: list[int] = []
    for uci in record.moves:
        board.push_uci(uci)
        segments.append(encoder.encode(board))
        hashes.append(position_hash(board))
    return segments, hashes


def _position_rows(
    record: GameRecord,
    segments: Sequence[np.ndarray],
    hashes: Sequence[int],
    vectors: np.ndarray,
    plies: Sequence[int],
) -> list[PositionRow]:
    date = record.metadata.date or UNKNOWN_DATE
    year = date.year if date != UNKNOWN_DATE else 0
    rows = []
    for index, ply in enumerate(plies):
        segment = np.asarray(segments[ply - 1], dtype=np.int16)
        rows.append(
            PositionRow(
                vector=np.asarray(vectors[index], dtype=np.float32),
                packed_position=encode_position(segment),
                position_hash=int(hashes[ply - 1]),
                game_id=record.game_id,
                ply=int(ply),
                white_elo=record.metadata.white_elo,
                black_elo=record.metadata.black_elo,
                utc_date=date,
                year=year,
                result=record.metadata.result,
                split=split_for_game(record.game_id),
                n_pieces=piece_count(segment),
            )
        )
    return rows


def _window_rows(
    record: GameRecord,
    windows,
    vectors: np.ndarray,
) -> list[GameWindowRow]:
    date = record.metadata.date or UNKNOWN_DATE
    year = date.year if date != UNKNOWN_DATE else 0
    return [
        GameWindowRow(
            game_id=record.game_id,
            window_index=window.index,
            start_ply=window.start_ply,
            end_ply=window.end_ply,
            n_positions=window.n_positions,
            vector=np.asarray(vectors[index], dtype=np.float32),
            year=year,
            utc_date=date,
            white_elo=record.metadata.white_elo,
            black_elo=record.metadata.black_elo,
            result=record.metadata.result,
            split=split_for_game(record.game_id),
        )
        for index, window in enumerate(windows)
    ]


def ingest_pass2(
    records: Sequence[GameRecord],
    *,
    embedder,
    positions_store: PositionStore,
    game_windows_store: GameWindowsStore | None = None,
    games_store: GamesStore | None = None,
    book_hashes: set[int] | None = None,
    codec: AffineCodec | None = None,
    window_codec: AffineCodec | None = None,
    window_embedder=None,
    opening_store=None,
) -> IngestStats:
    """Build position rows and game windows for already-accepted games."""
    books = set(book_hashes or ())
    positions = windows_written = opening_occurrences = 0
    opening_batches: list = []
    for record in records:
        segments, hashes = record_segments(record)
        cut = compute_opening_cut(
            hashes, books, keep_occurrences=opening_store is not None
        )
        plies = list(cut.retained_plies)
        if plies:
            retained_segments = [segments[ply - 1] for ply in plies]
            vectors = np.asarray(embedder.embed(retained_segments), dtype=np.float32)
            if codec is not None and not getattr(embedder, "quantized", False):
                vectors = codec.quantize(vectors)
            rows = _position_rows(record, segments, hashes, vectors, plies)
            positions_store.add(rows)
            positions += len(rows)

        if game_windows_store is not None:
            windows = game_windows(record.n_plies)
            window_segments = [
                segments[
                    window.start_ply - 1 : window.start_ply - 1 + window.n_positions
                ]
                for window in windows
            ]
            if window_segments:
                if window_embedder is None:
                    model = getattr(embedder, "model", None)
                    if model is None:
                        raise ValueError("embedder has no model; pass window_embedder")
                    vectors = embed_windows(
                        model,
                        window_segments,
                        getattr(embedder, "device", "cpu"),
                        batch_size=getattr(embedder, "batch_size", 256),
                        bf16=getattr(embedder, "bf16", None),
                    ).numpy()
                else:
                    vectors = np.asarray(
                        window_embedder(window_segments), dtype=np.float32
                    )
                if window_codec is not None:
                    vectors = window_codec.quantize(vectors)
                rows = _window_rows(record, windows, vectors)
                game_windows_store.add(rows)
                windows_written += len(rows)

        if games_store is not None:
            game = games_store.get(record.game_id)
            if game is not None:
                games_store.update_metadata(
                    [replace(game, book_end_ply=cut.book_end_ply)]
                )

        if opening_store is not None:
            opening_batches.append(opening_observations(record, hashes, books))

    if opening_store is not None:
        written = write_opening_batch(opening_store, opening_batches)
        opening_occurrences = written.occurrences

    return IngestStats(
        games_seen=len(records),
        empty_games=0,
        parse_failures=0,
        games_accepted=len(records),
        same_content_candidates=0,
        duplicates_exact=0,
        duplicates_near=0,
        duplicates_ambiguous=0,
        positions=positions,
        game_windows=windows_written,
        opening_occurrences=opening_occurrences,
    )
