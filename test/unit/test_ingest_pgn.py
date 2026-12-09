"""BDD tests for PGN pass-1 scanning and dedup planning."""

from __future__ import annotations

import datetime as dt
import json
from pathlib import Path

import numpy as np

from bdd import given, then, when
from src.search.dedup import (
    DedupCandidate,
    GameMetadata,
    DuplicateDecision,
    classify_pair,
    plan_dedup,
)
from src.search.dedup_store import DedupStore
from src.search.game_windows_store import GameWindowsStore
from src.search.games_store import GamesStore
from src.search.ingest import (
    ingest_pass1,
    ingest_pass2,
    ingest_pgns,
    record_segments,
    record_to_game_row,
)
from src.search.memory_store import MemoryPositionStore
from src.search.pgn import scan_pgn


def _pgn(moves: str, **headers: str) -> str:
    values = {
        "Event": "Test",
        "Site": "Test",
        "Date": "2026.12.09",
        "Round": "1",
        "White": "Alice",
        "Black": "Bob",
        "Result": "1-0",
        "WhiteElo": "2500",
        "BlackElo": "2400",
    }
    values.update(headers)
    block = "\n".join(f'[{key} "{value}"]' for key, value in values.items())
    return f"{block}\n\n{moves}\n"


def _write(path: Path, games: list[str]) -> Path:
    path.write_text("\n\n".join(games) + "\n", encoding="utf-8")
    return path


def _meta(
    *,
    content: bytes = b"\x01" * 16,
    white: str = "Alice",
    black: str = "Bob",
    date: dt.date | None = dt.date(2026, 12, 9),
    result: str = "1-0",
    event: str = "Test",
    site: str = "Test",
) -> GameMetadata:
    return GameMetadata(
        content_hash=content,
        n_plies=40,
        white=white,
        black=black,
        white_elo=2500,
        black_elo=2400,
        result=result,
        date=date,
        event=event,
        site=site,
        has_pgn=True,
    )


def _candidate(game_id: int, meta: GameMetadata, source: str = "test.pgn"):
    return DedupCandidate(game_id=game_id, metadata=meta, source=source)


def test_pgn_scan_skips_header_only_blocks(tmp_path):
    with given("a PGN with two games and one header-only block"):
        path = _write(
            tmp_path / "sample.pgn",
            [
                _pgn("1. e4 e5 2. Nf3"),
                _pgn(""),
                _pgn("1. d4 d5", White="Carol", Black="Dave"),
            ],
        )

    with when("the file is scanned"):
        scan = scan_pgn(path)

    with then("empty blocks are counted but not returned as records"):
        assert scan.games_seen == 3
        assert scan.empty_games == 1
        assert len(scan.records) == 2
        assert scan.records[0].n_plies == 3
        assert scan.records[1].headers["White"] == "Carol"
    return


def test_pgn_scan_keeps_identity_metadata_and_eco(tmp_path):
    with given("a game with ECO and a non-standard start"):
        fen = "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBN1 w kq - 0 1"
        path = _write(
            tmp_path / "sample.pgn",
            [
                _pgn(
                    "1. e4 e5",
                    ECO="C20",
                    Opening="King's Pawn Game",
                    FEN=fen,
                    SetUp="1",
                )
            ],
        )

    with when("the file is scanned"):
        record = scan_pgn(path).records[0]

    with then("the pass-1 fields are populated"):
        assert record.content_hash == record.identity.content_hash
        assert record.game_id == record.identity.game_id
        assert record.moves == ("e2e4", "e7e5")
        assert record.start_fen == fen
        assert record.eco is not None
        assert record.eco.eco == "C20"
        assert record.metadata.n_plies == 2
        assert record.metadata.date == dt.date(2026, 12, 9)
    return


def test_pgn_scan_respects_the_limit(tmp_path):
    with given("three games and a one-game limit"):
        path = _write(
            tmp_path / "sample.pgn",
            [_pgn("1. e4"), _pgn("1. d4"), _pgn("1. c4")],
        )

    with when("the file is scanned with a limit"):
        scan = scan_pgn(path, limit=1)

    with then("only one game is seen"):
        assert scan.games_seen == 1
        assert len(scan.records) == 1
    return


def test_exact_duplicates_collapse_and_alias():
    with given("two candidates with identical normalised metadata"):
        first = _candidate(1, _meta())
        second = _candidate(2, _meta(event="Other label", site="https://x"))

    with when("the batch is planned"):
        plan = plan_dedup([first, second])

    with then("one game is accepted and the other is an exact alias"):
        assert [candidate.game_id for candidate in plan.accepted] == [1]
        assert plan.duplicates_exact == 1
        assert plan.aliases[0].alias_game_id == 2
        assert plan.aliases[0].canonical_game_id == 1
        assert plan.aliases[0].reason == 0
        assert plan.same_content_candidates == 2
    return


def test_result_mismatch_is_kept_as_an_ambiguous_alias():
    with given("the same players/date but a different result"):
        first = _candidate(1, _meta(result="1-0"))
        second = _candidate(2, _meta(result="1/2-1/2"))

    with when("the batch is planned"):
        plan = plan_dedup([first, second])

    with then("the duplicate is ambiguous and aliased as near"):
        assert [candidate.game_id for candidate in plan.accepted] == [1]
        assert plan.duplicates_ambiguous == 1
        assert plan.aliases[0].reason == 1
        assert (
            classify_pair(first.metadata, second.metadata)
            is DuplicateDecision.AMBIGUOUS
        )
    return


def test_same_moves_different_players_are_both_kept():
    with given("one content hash under two different player pairs"):
        first = _candidate(1, _meta(white="Alice", black="Bob"))
        second = _candidate(2, _meta(white="Carol", black="Dave"))

    with when("the batch is planned"):
        plan = plan_dedup([first, second])

    with then("both remain canonical games with no alias"):
        assert {candidate.game_id for candidate in plan.accepted} == {1, 2}
        assert plan.aliases == ()
    return


def test_same_players_far_apart_dates_are_both_kept():
    with given("a rematch a year later with identical moves"):
        first = _candidate(1, _meta(date=dt.date(2020, 1, 1)))
        second = _candidate(2, _meta(date=dt.date(2021, 1, 1)))

    with when("the batch is planned"):
        plan = plan_dedup([first, second])

    with then("both are kept"):
        assert {candidate.game_id for candidate in plan.accepted} == {1, 2}
        assert plan.aliases == ()
    return


def test_existing_canonical_game_makes_a_run_idempotent():
    with given("a first planned batch and then the same batch again"):
        batch = [_candidate(1, _meta())]
        first = plan_dedup(batch)

    with when("the same candidates are planned against the accepted games"):
        second = plan_dedup(batch, {batch[0].metadata.content_hash: first.accepted})

    with then("the second run inserts nothing and creates no self-alias"):
        assert second.accepted == ()
        assert second.duplicates_exact == 1
        assert second.aliases == ()
    return


def test_pass1_ingest_writes_games_and_is_idempotent(tmp_path):
    with given("three unique games plus an exact duplicate of the first"):
        path = _write(
            tmp_path / "sample.pgn",
            [
                _pgn("1. e4 e5 2. Nf3 Nc6"),
                _pgn("1. d4 d5 2. c4 e6", White="Carol", Black="Dave"),
                _pgn("1. c4 e5 2. Nc3 Nf6", White="Eve", Black="Frank"),
                _pgn(
                    "1. e4 e5 2. Nf3 Nc6",
                    Event="Republished",
                    Site="https://example.org",
                ),
            ],
        )
        games = GamesStore(tmp_path / "db", create=True, overwrite=True)
        dedup = DedupStore(tmp_path / "db", create=True, overwrite=True)

    with when("the first pass-1 ingest runs"):
        stats = ingest_pgns(
            [path],
            games_store=games,
            dedup_store=dedup,
            today=dt.date(2026, 12, 9),
        )

    with then("accepted games, content rows and one exact alias are written"):
        assert stats.games_seen == 4
        assert stats.games_accepted == 3
        assert stats.duplicates_exact == 1
        assert games.count() == 3
        assert dedup.count_content() == 3
        assert dedup.count_aliases() == 1
        assert stats.positions == 0
    return


def test_pass1_ingest_rerun_inserts_no_games(tmp_path):
    with given("a PGN ingested once"):
        path = _write(
            tmp_path / "sample.pgn",
            [_pgn("1. e4 e5"), _pgn("1. d4 d5", White="Carol", Black="Dave")],
        )
        games = GamesStore(tmp_path / "db", create=True, overwrite=True)
        dedup = DedupStore(tmp_path / "db", create=True, overwrite=True)
        first = ingest_pgns([path], games_store=games, dedup_store=dedup)

    with when("the same file is ingested again"):
        second = ingest_pgns([path], games_store=games, dedup_store=dedup)

    with then("no new games or content rows are inserted"):
        assert first.games_accepted == 2
        assert second.games_accepted == 0
        assert games.count() == 2
        assert dedup.count_content() == 2
        assert dedup.count_aliases() == 0
    return


def test_ingest_cli_reports_the_pass1_stats(tmp_path, capsys):
    with given("a small PGN and a fresh database path"):
        path = _write(tmp_path / "sample.pgn", [_pgn("1. e4 e5")])
        db = tmp_path / "db"

    with when("the pass-1 CLI runs in JSON mode"):
        from src.run.ingest_pgn import main as ingest_main

        code = ingest_main(["--pgn", str(path), "--db", str(db), "--create", "--json"])
        payload = json.loads(capsys.readouterr().out)

    with then("the stats are printed and the exit code is zero"):
        assert code == 0
        assert payload["stats"]["games_seen"] == 1
        assert payload["stats"]["games_accepted"] == 1
        assert payload["stats"]["positions"] == 0
    return


class _FakeEmbedder:
    dim = 8

    def embed(self, segments):
        values = np.ones((len(segments), self.dim), dtype=np.float32)
        return values / np.linalg.norm(values, axis=1, keepdims=True)


def _window_embedder(windows):
    values = np.ones((len(windows), 8), dtype=np.float32)
    return values / np.linalg.norm(values, axis=1, keepdims=True)


def test_pass2_writes_retained_positions_and_game_windows(tmp_path):
    with given("an accepted game with three plies"):
        path = _write(tmp_path / "sample.pgn", [_pgn("1. e4 e5 2. Nf3")])
        record = scan_pgn(path).records[0]
        games = GamesStore(tmp_path / "db", create=True, overwrite=True)
        games.add([record_to_game_row(record)])
        positions = MemoryPositionStore(dim=8)
        windows = GameWindowsStore(
            tmp_path / "windows", dim=8, create=True, overwrite=True
        )

    with when("pass 2 runs with an empty book"):
        stats = ingest_pass2(
            [record],
            embedder=_FakeEmbedder(),
            positions_store=positions,
            game_windows_store=windows,
            games_store=games,
            book_hashes=set(),
            window_embedder=_window_embedder,
        )

    with then("all positions and the single window are written"):
        assert stats.positions == 3
        assert stats.game_windows == 1
        assert positions.count() == 3
        assert windows.count() == 1
        assert [row.ply for row in positions.rows] == [1, 2, 3]
        game = games.get(record.game_id)
        assert game is not None and game.book_end_ply == 0
    return


def test_pass2_applies_the_opening_prefix_cut(tmp_path):
    with given("a game whose first position is a book node"):
        path = _write(tmp_path / "sample.pgn", [_pgn("1. e4 e5 2. Nf3")])
        record = scan_pgn(path).records[0]
        _, hashes = record_segments(record)
        games = GamesStore(tmp_path / "db", create=True, overwrite=True)
        games.add([record_to_game_row(record)])
        positions = MemoryPositionStore(dim=8)

    with when("pass 2 runs with the first position in the book"):
        stats = ingest_pass2(
            [record],
            embedder=_FakeEmbedder(),
            positions_store=positions,
            games_store=games,
            book_hashes={hashes[0]},
        )

    with then("the book prefix is cut and the absolute plies are preserved"):
        assert stats.positions == 2
        assert [row.ply for row in positions.rows] == [2, 3]
        game = games.get(record.game_id)
        assert game is not None and game.book_end_ply == 1
    return


def test_pass1_returns_the_accepted_records_for_pass2(tmp_path):
    with given("two unique games and one duplicate"):
        path = _write(
            tmp_path / "sample.pgn",
            [
                _pgn("1. e4 e5"),
                _pgn("1. e4 e5", Event="Republished"),
                _pgn("1. d4 d5"),
            ],
        )
        games = GamesStore(tmp_path / "db", create=True, overwrite=True)
        dedup = DedupStore(tmp_path / "db", create=True, overwrite=True)

    with when("pass 1 runs"):
        result = ingest_pass1([path], games_store=games, dedup_store=dedup)

    with then("only the accepted canonical records are passed forward"):
        assert result.stats.games_accepted == 2
        assert len(result.accepted) == 2
        assert len(result.plan.aliases) == 1
        accepted_ids = {record.game_id for record in result.accepted}
        assert len(accepted_ids) == 2
        assert result.plan.aliases[0].alias_game_id not in accepted_ids
    return
