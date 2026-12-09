"""Aggregate opening statistics from position and move observations."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

from src.search.schema import (
    RESULT_BLACK,
    RESULT_DRAW,
    RESULT_WHITE,
    OpeningMoveRow,
    OpeningStatsRow,
    OpeningStatsYearlyRow,
    result_to_code,
)


@dataclass(frozen=True)
class PositionStatEntry:
    """One game passing through a book node."""

    position_hash: int
    game_id: int
    year: int
    result: str
    white_elo: int = 0
    black_elo: int = 0


@dataclass(frozen=True)
class MoveStatEntry:
    """One game playing a continuation from a book node."""

    position_hash: int
    move_uci: int
    child_hash: int
    game_id: int
    result: str
    is_book: int = 1


def _result_counts(results: Sequence[str]) -> tuple[int, int, int]:
    white = black = draws = 0
    for result in results:
        code = result_to_code(result)
        if code == RESULT_WHITE:
            white += 1
        elif code == RESULT_BLACK:
            black += 1
        elif code == RESULT_DRAW:
            draws += 1
        # Unknown results stay in the game count but are not scored.
    return white, black, draws


def _score_white(white: int, draws: int, games: int) -> float:
    return (white + 0.5 * draws) / games if games else 0.0


def _distinct_games(
    entries: Sequence[PositionStatEntry],
) -> dict[int, dict[int, PositionStatEntry]]:
    grouped: dict[int, dict[int, PositionStatEntry]] = {}
    for entry in entries:
        grouped.setdefault(int(entry.position_hash), {}).setdefault(
            int(entry.game_id), entry
        )
    return grouped


def aggregate_position_stats(
    entries: Sequence[PositionStatEntry],
) -> list[OpeningStatsRow]:
    """Aggregate W/D/L, score and Elo per position, counting distinct games."""
    rows: list[OpeningStatsRow] = []
    for position_hash, games in _distinct_games(entries).items():
        ordered = list(games.values())
        white, black, draws = _result_counts([entry.result for entry in ordered])
        count = len(ordered)
        years = [int(entry.year) for entry in ordered if int(entry.year) > 0]
        rows.append(
            OpeningStatsRow(
                position_hash=position_hash,
                games=count,
                white_wins=white,
                black_wins=black,
                draws=draws,
                score_white=_score_white(white, draws, count),
                avg_white_elo=float(sum(entry.white_elo for entry in ordered) / count),
                avg_black_elo=float(sum(entry.black_elo for entry in ordered) / count),
                first_year=min(years) if years else 0,
                last_year=max(years) if years else 0,
            )
        )
    rows.sort(key=lambda row: row.position_hash)
    return rows


def aggregate_yearly_stats(
    entries: Sequence[PositionStatEntry],
) -> list[OpeningStatsYearlyRow]:
    """Aggregate W/D/L, score and Elo per ``(position_hash, year)``."""
    grouped: dict[tuple[int, int], dict[int, PositionStatEntry]] = {}
    for entry in entries:
        key = (int(entry.position_hash), int(entry.year))
        grouped.setdefault(key, {}).setdefault(int(entry.game_id), entry)
    rows: list[OpeningStatsYearlyRow] = []
    for (position_hash, year), games in grouped.items():
        ordered = list(games.values())
        white, black, draws = _result_counts([entry.result for entry in ordered])
        count = len(ordered)
        rows.append(
            OpeningStatsYearlyRow(
                position_hash=position_hash,
                year=year,
                games=count,
                white_wins=white,
                black_wins=black,
                draws=draws,
                score_white=_score_white(white, draws, count),
                avg_white_elo=float(sum(entry.white_elo for entry in ordered) / count),
                avg_black_elo=float(sum(entry.black_elo for entry in ordered) / count),
            )
        )
    rows.sort(key=lambda row: (row.position_hash, row.year))
    return rows


def aggregate_move_stats(
    entries: Sequence[MoveStatEntry],
) -> list[OpeningMoveRow]:
    """Aggregate continuations, counting each game once per edge."""
    grouped: dict[tuple[int, int], dict[int, MoveStatEntry]] = {}
    for entry in entries:
        key = (int(entry.position_hash), int(entry.move_uci))
        grouped.setdefault(key, {}).setdefault(int(entry.game_id), entry)
    rows: list[OpeningMoveRow] = []
    for (position_hash, move_uci), games in grouped.items():
        ordered = list(games.values())
        white, black, draws = _result_counts([entry.result for entry in ordered])
        count = len(ordered)
        rows.append(
            OpeningMoveRow(
                position_hash=position_hash,
                move_uci=move_uci,
                child_hash=int(ordered[0].child_hash),
                games=count,
                white_wins=white,
                black_wins=black,
                draws=draws,
                score_white=_score_white(white, draws, count),
                is_book=max(int(entry.is_book) for entry in ordered),
            )
        )
    rows.sort(key=lambda row: (row.position_hash, row.move_uci))
    return rows
