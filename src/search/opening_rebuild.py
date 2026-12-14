"""Rebuild opening occurrences and aggregates from the final games table."""

from __future__ import annotations

import multiprocessing
from collections import deque
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Iterable, Sequence

import chess
import lancedb

from src.search.moves import unpack_move_object
from src.search.opening_book_store import (
    MOVES,
    OCCURRENCES,
    STATS,
    YEARLY,
    OpeningBookStore,
)
from src.search.opening_ingest import OpeningObservationBatch
from src.search.position_hash import position_hash
from src.search.schema import (
    RESULT_BLACK,
    RESULT_DRAW,
    RESULT_WHITE,
    OpeningMoveRow,
    OpeningOccurrenceRow,
    OpeningStatsRow,
    OpeningStatsYearlyRow,
    code_to_result,
    result_to_code,
)

_WORKER_BOOK_HASHES: set[int] = set()


@dataclass(frozen=True)
class OpeningRebuildResult:
    """Counts produced by rebuilding the opening tables."""

    games: int = 0
    occurrences: int = 0
    stats: int = 0
    yearly: int = 0
    moves: int = 0

    def to_dict(self) -> dict[str, int]:
        return asdict(self)


GameOpeningInput = tuple[int, str | None, tuple[int, ...], int, int, str, int, int]
# (game_id, start_fen, packed_moves, book_end_ply, year, result,
#  white_elo, black_elo)


def _result_counts(result: str) -> tuple[int, int, int]:
    code = result_to_code(result)
    return (
        1 if code == RESULT_WHITE else 0,
        1 if code == RESULT_BLACK else 0,
        1 if code == RESULT_DRAW else 0,
    )


def _replay_game_batch(
    games: Sequence[GameOpeningInput],
    book_hashes: set[int],
) -> tuple[
    list[tuple[int, int, int]],
    dict[int, list[int]],
    dict[tuple[int, int], list[int]],
    dict[tuple[int, int], list[int]],
]:
    occurrences: list[tuple[int, int, int]] = []
    stats: dict[int, list[int]] = {}
    yearly: dict[tuple[int, int], list[int]] = {}
    moves: dict[tuple[int, int], list[int]] = {}

    for (
        game_id,
        start_fen,
        packed_moves,
        book_end_ply,
        year,
        result,
        white_elo,
        black_elo,
    ) in games:
        book_end = min(int(book_end_ply), len(packed_moves))
        if book_end <= 0:
            continue
        board = chess.Board(start_fen) if start_fen else chess.Board()
        limit = book_end + (1 if book_end < len(packed_moves) else 0)
        hashes: list[int] = []
        for index in range(limit):
            board.push(unpack_move_object(packed_moves[index]))
            hashes.append(position_hash(board))

        white_win, black_win, draw = _result_counts(result)
        seen_positions: set[int] = set()
        seen_edges: set[tuple[int, int]] = set()
        for index in range(book_end):
            pos_hash = hashes[index]
            ply = index + 1
            occurrences.append((pos_hash, game_id, ply))
            if pos_hash not in seen_positions:
                seen_positions.add(pos_hash)
                entry = stats.get(pos_hash)
                if entry is None:
                    stats[pos_hash] = [
                        1,
                        white_win,
                        black_win,
                        draw,
                        year if year > 0 else 0,
                        year if year > 0 else 0,
                        white_elo,
                        black_elo,
                    ]
                else:
                    entry[0] += 1
                    entry[1] += white_win
                    entry[2] += black_win
                    entry[3] += draw
                    if year > 0:
                        if entry[4] == 0 or year < entry[4]:
                            entry[4] = year
                        if year > entry[5]:
                            entry[5] = year
                    entry[6] += white_elo
                    entry[7] += black_elo
                y_entry = yearly.get((pos_hash, year))
                if y_entry is None:
                    yearly[(pos_hash, year)] = [
                        1,
                        white_win,
                        black_win,
                        draw,
                        white_elo,
                        black_elo,
                    ]
                else:
                    y_entry[0] += 1
                    y_entry[1] += white_win
                    y_entry[2] += black_win
                    y_entry[3] += draw
                    y_entry[4] += white_elo
                    y_entry[5] += black_elo

            if index + 1 < len(packed_moves):
                move_uci = int(packed_moves[index + 1])
                edge = (pos_hash, move_uci)
                if edge in seen_edges:
                    continue
                seen_edges.add(edge)
                child_hash = hashes[index + 1]
                is_book = 1 if child_hash in book_hashes else 0
                m_entry = moves.get(edge)
                if m_entry is None:
                    moves[edge] = [
                        1,
                        white_win,
                        black_win,
                        draw,
                        child_hash,
                        is_book,
                    ]
                else:
                    m_entry[0] += 1
                    m_entry[1] += white_win
                    m_entry[2] += black_win
                    m_entry[3] += draw
                    if is_book > m_entry[5]:
                        m_entry[5] = is_book

    return occurrences, stats, yearly, moves


def _init_worker(book_hashes: Sequence[int]) -> None:
    global _WORKER_BOOK_HASHES
    _WORKER_BOOK_HASHES = set(int(value) for value in book_hashes)
    return


def _replay_batch_task(games: Sequence[GameOpeningInput]):
    return _replay_game_batch(games, _WORKER_BOOK_HASHES)


def replay_opening_prefix(
    game_id: int,
    *,
    start_fen: str | None,
    moves: Sequence[int],
    book_end_ply: int,
    book_hashes: set[int],
    year: int,
    result: str,
    white_elo: int,
    black_elo: int,
) -> OpeningObservationBatch:
    """Replay one packed game row into opening observation rows."""
    occurrences, stats, yearly, moves_map = _replay_game_batch(
        [
            (
                int(game_id),
                start_fen,
                tuple(int(code) for code in moves),
                int(book_end_ply),
                int(year),
                result,
                int(white_elo),
                int(black_elo),
            )
        ],
        set(int(value) for value in book_hashes),
    )
    del yearly
    white_win, black_win, draw = _result_counts(result)
    occurrence_rows = tuple(
        OpeningOccurrenceRow(position_hash=pos, game_id=gid, ply=ply)
        for pos, gid, ply in occurrences
    )
    from src.search.opening_stats import MoveStatEntry, PositionStatEntry

    position_entries = tuple(
        PositionStatEntry(
            position_hash=pos,
            game_id=game_id,
            year=int(year),
            result=result,
            white_elo=int(white_elo),
            black_elo=int(black_elo),
        )
        for pos in stats
    )
    move_entries = tuple(
        MoveStatEntry(
            position_hash=pos,
            move_uci=move_uci,
            child_hash=int(values[4]),
            game_id=game_id,
            result=result,
            is_book=int(values[5]),
        )
        for (pos, move_uci), values in moves_map.items()
    )
    del white_win, black_win, draw
    return OpeningObservationBatch(
        occurrences=occurrence_rows,
        positions=position_entries,
        moves=move_entries,
    )


class OpeningAccumulator:
    """Accumulate per-chunk opening aggregates exactly in memory."""

    def __init__(self) -> None:
        self.stats: dict[int, list[int]] = {}
        self.yearly: dict[tuple[int, int], list[int]] = {}
        self.moves: dict[tuple[int, int], list[int]] = {}

    def add(
        self,
        *,
        stats: dict[int, list[int]],
        yearly: dict[tuple[int, int], list[int]],
        moves: dict[tuple[int, int], list[int]],
    ) -> None:
        for key, values in stats.items():
            entry = self.stats.get(key)
            if entry is None:
                self.stats[key] = list(values)
                continue
            entry[0] += values[0]
            entry[1] += values[1]
            entry[2] += values[2]
            entry[3] += values[3]
            if values[4] > 0:
                if entry[4] == 0 or values[4] < entry[4]:
                    entry[4] = values[4]
                if values[4] > entry[5]:
                    entry[5] = values[4]
            if values[5] > 0:
                if entry[4] == 0 or values[5] < entry[4]:
                    entry[4] = values[5]
                if values[5] > entry[5]:
                    entry[5] = values[5]
            entry[6] += values[6]
            entry[7] += values[7]
        for key, values in yearly.items():
            entry = self.yearly.get(key)
            if entry is None:
                self.yearly[key] = list(values)
                continue
            for index in range(6):
                entry[index] += values[index]
        for key, values in moves.items():
            entry = self.moves.get(key)
            if entry is None:
                self.moves[key] = list(values)
                continue
            entry[0] += values[0]
            entry[1] += values[1]
            entry[2] += values[2]
            entry[3] += values[3]
            if values[4]:
                entry[4] = values[4]
            if values[5] > entry[5]:
                entry[5] = values[5]
        return

    def stats_rows(self) -> list[OpeningStatsRow]:
        rows = []
        for pos_hash in sorted(self.stats):
            games, white, black, draws, first, last, sum_w, sum_b = self.stats[pos_hash]
            rows.append(
                OpeningStatsRow(
                    position_hash=pos_hash,
                    games=games,
                    white_wins=white,
                    black_wins=black,
                    draws=draws,
                    score_white=(white + 0.5 * draws) / games if games else 0.0,
                    avg_white_elo=sum_w / games if games else 0.0,
                    avg_black_elo=sum_b / games if games else 0.0,
                    first_year=first,
                    last_year=last,
                )
            )
        return rows

    def yearly_rows(self) -> list[OpeningStatsYearlyRow]:
        rows = []
        for pos_hash, year in sorted(self.yearly):
            games, white, black, draws, sum_w, sum_b = self.yearly[(pos_hash, year)]
            rows.append(
                OpeningStatsYearlyRow(
                    position_hash=pos_hash,
                    year=year,
                    games=games,
                    white_wins=white,
                    black_wins=black,
                    draws=draws,
                    score_white=(white + 0.5 * draws) / games if games else 0.0,
                    avg_white_elo=sum_w / games if games else 0.0,
                    avg_black_elo=sum_b / games if games else 0.0,
                )
            )
        return rows

    def move_rows(self) -> list[OpeningMoveRow]:
        rows = []
        for pos_hash, move_uci in sorted(self.moves):
            games, white, black, draws, child_hash, is_book = self.moves[
                (pos_hash, move_uci)
            ]
            rows.append(
                OpeningMoveRow(
                    position_hash=pos_hash,
                    move_uci=move_uci,
                    child_hash=child_hash,
                    games=games,
                    white_wins=white,
                    black_wins=black,
                    draws=draws,
                    score_white=(white + 0.5 * draws) / games if games else 0.0,
                    is_book=is_book,
                )
            )
        return rows


def _add_in_batches(add, rows, batch_size: int = 50_000) -> None:
    for start in range(0, len(rows), batch_size):
        add(rows[start : start + batch_size])
    return


def _game_chunks(
    arrow, *, batch_size: int, chunk_size: int
) -> Iterable[list[GameOpeningInput]]:
    columns = [
        "game_id",
        "start_fen",
        "moves",
        "book_end_ply",
        "year",
        "result",
        "white_elo",
        "black_elo",
    ]
    batch_size = max(1, int(batch_size))
    chunk_size = max(1, int(chunk_size))
    for batch in arrow.select(columns).to_batches(max_chunksize=batch_size):
        rows = batch.to_pylist()
        for start in range(0, len(rows), chunk_size):
            chunk: list[GameOpeningInput] = []
            for row in rows[start : start + chunk_size]:
                chunk.append(
                    (
                        int(row["game_id"]),
                        row["start_fen"],
                        tuple(int(code) for code in row["moves"]),
                        int(row["book_end_ply"]),
                        int(row["year"]),
                        code_to_result(int(row["result"])),
                        int(row["white_elo"]),
                        int(row["black_elo"]),
                    )
                )
            yield chunk
    return


def rebuild_opening_tables(
    db_path: str | Path,
    book_db_path: str | Path,
    *,
    workers: int = 1,
    batch_size: int = 50_000,
    chunk_size: int = 2_000,
    occurrence_flush: int = 500_000,
) -> OpeningRebuildResult:
    """Recompute opening occurrences/stats/yearly/moves from final games."""
    book = OpeningBookStore(book_db_path)
    book_hashes = book.position_hashes()
    book.reset_tables([OCCURRENCES, STATS, YEARLY, MOVES])
    accumulator = OpeningAccumulator()
    occurrence_buffer: list[tuple[int, int, int]] = []
    games_count = occurrences_count = 0

    def collect_occurrences(rows: Sequence[tuple[int, int, int]]) -> None:
        nonlocal occurrences_count
        if not rows:
            return
        occurrence_buffer.extend(rows)
        occurrences_count += len(rows)
        while len(occurrence_buffer) >= occurrence_flush:
            book.add_occurrences_raw(occurrence_buffer[:occurrence_flush])
            del occurrence_buffer[:occurrence_flush]
        return

    def collect(result) -> None:
        occurrences, stats, yearly, moves = result
        collect_occurrences(occurrences)
        accumulator.add(stats=stats, yearly=yearly, moves=moves)
        return

    db = lancedb.connect(str(db_path))
    arrow = db.open_table("games").to_arrow()
    chunks = _game_chunks(arrow, batch_size=batch_size, chunk_size=chunk_size)
    if workers and int(workers) > 1:
        context = multiprocessing.get_context("spawn")
        with ProcessPoolExecutor(
            max_workers=int(workers),
            mp_context=context,
            initializer=_init_worker,
            initargs=(sorted(book_hashes),),
        ) as pool:
            pending: deque = deque()
            for chunk in chunks:
                games_count += len(chunk)
                pending.append(pool.submit(_replay_batch_task, chunk))
                if len(pending) >= int(workers) * 2:
                    collect(pending.popleft().result())
            while pending:
                collect(pending.popleft().result())
    else:
        for chunk in chunks:
            games_count += len(chunk)
            collect(_replay_game_batch(chunk, book_hashes))

    if occurrence_buffer:
        book.add_occurrences_raw(occurrence_buffer)
        occurrence_buffer.clear()

    stats_rows = accumulator.stats_rows()
    yearly_rows = accumulator.yearly_rows()
    move_rows = accumulator.move_rows()
    _add_in_batches(book.add_stats, stats_rows)
    _add_in_batches(book.add_yearly, yearly_rows)
    _add_in_batches(book.add_moves, move_rows)

    return OpeningRebuildResult(
        games=games_count,
        occurrences=occurrences_count,
        stats=len(stats_rows),
        yearly=len(yearly_rows),
        moves=len(move_rows),
    )
