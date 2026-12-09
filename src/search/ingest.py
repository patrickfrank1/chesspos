"""Pass-1 PGN ingest: games sidecar, dedup projection and aliases."""

from __future__ import annotations

import datetime as dt
import hashlib
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Mapping, Sequence

from src.search.dedup import (
    DedupCandidate,
    DedupPlan,
    GameMetadata,
    plan_dedup,
)
from src.search.dedup_store import DedupStore
from src.search.games_store import GamesStore
from src.search.moves import pack_moves
from src.search.pgn import GameRecord, scan_pgn_files
from src.search.schema import (
    OP_ECO_SOURCE_HEADER,
    OP_ECO_SOURCE_UNKNOWN,
    UNKNOWN_DATE,
    GameAliasRow,
    GameContentRow,
    GameRow,
)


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
        }


def split_for_game(game_id: int, train_ratio: float = 0.9) -> str:
    """Derive a deterministic train/test split from the game id."""
    digest = hashlib.sha1(str(int(game_id)).encode("ascii")).digest()
    uniform = int.from_bytes(digest[:8], "big") / 2**64
    return "train" if uniform < train_ratio else "test"


def record_to_game_row(record: GameRecord, *, dedup_group_size: int = 1) -> GameRow:
    """Convert a pass-1 record into the ``games`` row shape."""
    date = record.metadata.date or UNKNOWN_DATE
    year = date.year if date != UNKNOWN_DATE else 0
    eco = record.eco.eco if record.eco is not None else ""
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
        eco_id=0,
        eco_source=OP_ECO_SOURCE_HEADER if eco else OP_ECO_SOURCE_UNKNOWN,
        book_end_ply=0,
        start_fen=record.start_fen,
        moves=tuple(pack_moves(record.moves)),
        split=split_for_game(record.game_id),
        source_id=0,
    )


def existing_candidates(
    dedup_store: DedupStore,
    games_store: GamesStore,
) -> dict[bytes, list[DedupCandidate]]:
    """Build the content-hash lookup from the committed dedup/games tables."""
    content_rows = dedup_store.all_content()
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
) -> IngestStats:
    """Run pass 1: scan, dedup, write games and the dedup projection."""
    scan = scan_pgn_files(paths, limit_per_file=limit_per_file)
    existing = existing_candidates(dedup_store, games_store)
    plan = build_plan(scan.records, existing=existing)
    day = today or dt.date.today()

    records_by_id = {record.game_id: record for record in scan.records}
    alias_counts = Counter(alias.canonical_game_id for alias in plan.aliases)
    rows = [
        record_to_game_row(
            records_by_id[candidate.game_id],
            dedup_group_size=1 + alias_counts.get(candidate.game_id, 0),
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

    return IngestStats(
        games_seen=scan.games_seen,
        empty_games=scan.empty_games,
        parse_failures=scan.parse_failures,
        games_accepted=len(plan.accepted),
        same_content_candidates=plan.same_content_candidates,
        duplicates_exact=plan.duplicates_exact,
        duplicates_near=plan.duplicates_near,
        duplicates_ambiguous=plan.duplicates_ambiguous,
    )
