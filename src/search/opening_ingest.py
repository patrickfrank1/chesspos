"""Derive opening observations from games and merge them into the stores."""

from __future__ import annotations

from dataclasses import dataclass
from typing import AbstractSet, Iterable, Sequence

from src.search.moves import pack_move
from src.search.opening_cut import compute_opening_cut
from src.search.opening_stats import (
    MoveStatEntry,
    PositionStatEntry,
    aggregate_move_stats,
    aggregate_position_stats,
    aggregate_yearly_stats,
)
from src.search.pgn import GameRecord
from src.search.schema import (
    UNKNOWN_DATE,
    OpeningMoveRow,
    OpeningOccurrenceRow,
    OpeningStatsRow,
    OpeningStatsYearlyRow,
)


@dataclass(frozen=True)
class OpeningObservationBatch:
    """The opening rows derived from one game."""

    occurrences: tuple[OpeningOccurrenceRow, ...] = ()
    positions: tuple[PositionStatEntry, ...] = ()
    moves: tuple[MoveStatEntry, ...] = ()


@dataclass(frozen=True)
class OpeningIngestStats:
    """Counts written by one opening batch merge."""

    occurrences: int
    stats: int
    yearly: int
    moves: int


def opening_observations(
    record: GameRecord,
    hashes: Sequence[int],
    book_hashes: AbstractSet[int],
) -> OpeningObservationBatch:
    """Derive the initial-contiguous-book-prefix observations for one game.

    ``hashes[i]`` is the position after ``record.moves[i]`` (ply ``i + 1``), so
    an occurrence at ply ``p`` is keyed by ``hashes[p - 1]`` and its played
    continuation is ``record.moves[p]`` when that move exists.
    """
    cut = compute_opening_cut(hashes, book_hashes, keep_occurrences=True)
    date = record.metadata.date or UNKNOWN_DATE
    year = date.year if date != UNKNOWN_DATE else 0
    result = record.metadata.result
    occurrences: list[OpeningOccurrenceRow] = []
    positions: list[PositionStatEntry] = []
    moves: list[MoveStatEntry] = []
    for ply in cut.occurrence_plies:
        position_hash = int(hashes[ply - 1])
        occurrences.append(
            OpeningOccurrenceRow(
                position_hash=position_hash,
                game_id=record.game_id,
                ply=int(ply),
            )
        )
        positions.append(
            PositionStatEntry(
                position_hash=position_hash,
                game_id=record.game_id,
                year=year,
                result=result,
                white_elo=record.metadata.white_elo,
                black_elo=record.metadata.black_elo,
            )
        )
        if ply < len(record.moves):
            child_hash = int(hashes[ply])
            moves.append(
                MoveStatEntry(
                    position_hash=position_hash,
                    move_uci=pack_move(record.moves[ply]),
                    child_hash=child_hash,
                    game_id=record.game_id,
                    result=result,
                    is_book=1 if child_hash in book_hashes else 0,
                )
            )
    return OpeningObservationBatch(
        occurrences=tuple(occurrences),
        positions=tuple(positions),
        moves=tuple(moves),
    )


def _score_white(white: int, draws: int, games: int) -> float:
    return (white + 0.5 * draws) / games if games else 0.0


def _merge_stats(old: OpeningStatsRow | None, new: OpeningStatsRow) -> OpeningStatsRow:
    if old is None:
        return new
    games = old.games + new.games
    white = old.white_wins + new.white_wins
    black = old.black_wins + new.black_wins
    draws = old.draws + new.draws
    years = [
        year
        for year in (old.first_year, old.last_year, new.first_year, new.last_year)
        if year > 0
    ]
    return OpeningStatsRow(
        position_hash=new.position_hash,
        games=games,
        white_wins=white,
        black_wins=black,
        draws=draws,
        score_white=_score_white(white, draws, games),
        avg_white_elo=(
            (old.avg_white_elo * old.games + new.avg_white_elo * new.games) / games
            if games
            else 0.0
        ),
        avg_black_elo=(
            (old.avg_black_elo * old.games + new.avg_black_elo * new.games) / games
            if games
            else 0.0
        ),
        first_year=min(years) if years else 0,
        last_year=max(years) if years else 0,
    )


def _merge_yearly(
    old: OpeningStatsYearlyRow | None, new: OpeningStatsYearlyRow
) -> OpeningStatsYearlyRow:
    if old is None:
        return new
    games = old.games + new.games
    white = old.white_wins + new.white_wins
    black = old.black_wins + new.black_wins
    draws = old.draws + new.draws
    return OpeningStatsYearlyRow(
        position_hash=new.position_hash,
        year=new.year,
        games=games,
        white_wins=white,
        black_wins=black,
        draws=draws,
        score_white=_score_white(white, draws, games),
        avg_white_elo=(
            (old.avg_white_elo * old.games + new.avg_white_elo * new.games) / games
            if games
            else 0.0
        ),
        avg_black_elo=(
            (old.avg_black_elo * old.games + new.avg_black_elo * new.games) / games
            if games
            else 0.0
        ),
    )


def _merge_move(old: OpeningMoveRow | None, new: OpeningMoveRow) -> OpeningMoveRow:
    if old is None:
        return new
    games = old.games + new.games
    white = old.white_wins + new.white_wins
    black = old.black_wins + new.black_wins
    draws = old.draws + new.draws
    return OpeningMoveRow(
        position_hash=new.position_hash,
        move_uci=new.move_uci,
        child_hash=new.child_hash,
        games=games,
        white_wins=white,
        black_wins=black,
        draws=draws,
        score_white=_score_white(white, draws, games),
        is_book=max(old.is_book, new.is_book),
    )


def _merge_stats_rows(
    store,
    rows: Iterable[OpeningStatsRow],
) -> list[OpeningStatsRow]:
    merged = []
    seen: set[int] = set()
    for row in rows:
        if row.position_hash in seen:
            continue
        seen.add(row.position_hash)
        merged.append(_merge_stats(store.stats_for(row.position_hash), row))
    return merged


def _merge_yearly_rows(
    store,
    rows: Iterable[OpeningStatsYearlyRow],
) -> list[OpeningStatsYearlyRow]:
    merged = []
    existing: dict[tuple[int, int], OpeningStatsYearlyRow] = {}
    for row in rows:
        key = (row.position_hash, row.year)
        if key not in existing:
            old = store.yearly_for(row.position_hash)
            existing.update({(item.position_hash, item.year): item for item in old})
        merged.append(_merge_yearly(existing.get(key), row))
    return merged


def _merge_move_rows(
    store,
    rows: Iterable[OpeningMoveRow],
) -> list[OpeningMoveRow]:
    merged = []
    existing: dict[tuple[int, int], OpeningMoveRow] = {}
    for row in rows:
        key = (row.position_hash, row.move_uci)
        if key not in existing:
            old = store.moves_for(row.position_hash)
            existing.update({(item.position_hash, item.move_uci): item for item in old})
        merged.append(_merge_move(existing.get(key), row))
    return merged


def write_opening_batch(
    store,
    batches: Sequence[OpeningObservationBatch],
) -> OpeningIngestStats:
    """Write occurrences and merge the aggregate tables for one batch."""
    occurrences: list[OpeningOccurrenceRow] = []
    position_entries: list[PositionStatEntry] = []
    move_entries: list[MoveStatEntry] = []
    for batch in batches:
        occurrences.extend(batch.occurrences)
        position_entries.extend(batch.positions)
        move_entries.extend(batch.moves)
    if not occurrences and not position_entries and not move_entries:
        return OpeningIngestStats(occurrences=0, stats=0, yearly=0, moves=0)

    store.add_occurrences(occurrences)

    stats_rows = _merge_stats_rows(store, aggregate_position_stats(position_entries))
    yearly_rows = _merge_yearly_rows(store, aggregate_yearly_stats(position_entries))
    move_rows = _merge_move_rows(store, aggregate_move_stats(move_entries))

    store.merge_stats(stats_rows)
    store.merge_yearly(yearly_rows)
    store.merge_moves(move_rows)
    return OpeningIngestStats(
        occurrences=len(occurrences),
        stats=len(stats_rows),
        yearly=len(yearly_rows),
        moves=len(move_rows),
    )
