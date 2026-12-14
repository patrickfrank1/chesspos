"""BDD tests for the prepare/commit pass-1 pipeline split."""

from __future__ import annotations

import json
import pickle
from pathlib import Path

from bdd import given, then, when
from src.search.dedup_store import DedupStore
from src.search.games_store import GamesStore
from src.search.ingest import (
    ingest_pass1,
    prepare_pass1,
    record_segments,
    write_pass1,
)
from src.search.opening_cut import compute_opening_cut
from src.search.pgn import scan_pgn


def _pgn(moves: str, **headers: str) -> str:
    values = {
        "Event": "Test",
        "Site": "Test",
        "Date": "2024.01.01",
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


def _stores(root: Path):
    games = GamesStore(root / "db", create=True, overwrite=True)
    dedup = DedupStore(root / "db", create=True, overwrite=True)
    return games, dedup


def test_prepare_pass1_is_read_only_and_write_pass1_commits(tmp_path):
    with given("a PGN with one unique game and a duplicate"):
        path = _write(
            tmp_path / "sample.pgn",
            [
                _pgn("1. e4 e5 2. Nf3 Nc6"),
                _pgn("1. e4 e5 2. Nf3 Nc6", Event="Republished"),
                _pgn("1. d4 d5 2. c4 e6", White="Carol", Black="Dave"),
            ],
        )
        games, dedup = _stores(tmp_path)

    with when("pass 1 is prepared without writing"):
        prepared = prepare_pass1([path], games_store=games, dedup_store=dedup)
        empty_counts = (games.count(), dedup.count_content(), dedup.count_aliases())

    with then("nothing is written during preparation"):
        assert empty_counts == (0, 0, 0)
        assert prepared.stats.games_accepted == 2
        assert len(prepared.accepted) == 2

    with when("the prepared result is pickled and written"):
        restored = pickle.loads(pickle.dumps(prepared))
        stats = write_pass1(restored, games_store=games, dedup_store=dedup)

    with then("the committed tables match the pass-1 result"):
        assert stats == prepared.stats
        assert games.count() == 2
        assert dedup.count_content() == 2
        assert dedup.count_aliases() == 1
    return


def test_prepare_write_matches_ingest_pass1(tmp_path):
    with given("two separate stores and the same PGN"):
        path = _write(
            tmp_path / "sample.pgn",
            [
                _pgn("1. e4 e5 2. Nf3"),
                _pgn("1. c4 e5 2. Nc3", White="Carol", Black="Dave"),
            ],
        )
        games_a, dedup_a = _stores(tmp_path / "a")
        games_b, dedup_b = _stores(tmp_path / "b")

    with when("one path uses prepare/write and the other uses ingest_pass1"):
        prepared = prepare_pass1([path], games_store=games_a, dedup_store=dedup_a)
        write_pass1(prepared, games_store=games_a, dedup_store=dedup_a)
        direct = ingest_pass1([path], games_store=games_b, dedup_store=dedup_b)

    with then("the stats and row counts are identical"):
        assert prepared.stats == direct.stats
        assert games_a.count() == games_b.count()
        assert dedup_a.count_content() == dedup_b.count_content()
        assert dedup_a.count_aliases() == dedup_b.count_aliases()
    return


def test_write_pass1_sets_book_end_ply_from_book_hashes(tmp_path):
    with given("a game whose first two positions are book nodes"):
        path = _write(tmp_path / "sample.pgn", [_pgn("1. e4 e5 2. Nf3 Nc6")])
        record = scan_pgn(path).records[0]
        _, hashes = record_segments(record)
        book_hashes = {hashes[0], hashes[1]}
        expected = compute_opening_cut(
            hashes, book_hashes, keep_occurrences=False
        ).book_end_ply
        games, dedup = _stores(tmp_path)

    with when("the prepared plan is written with the book hashes"):
        prepared = prepare_pass1([path], games_store=games, dedup_store=dedup)
        write_pass1(
            prepared,
            games_store=games,
            dedup_store=dedup,
            book_hashes=book_hashes,
        )
        stored = games.get(record.game_id)

    with then("the game row carries the opening-prefix cut"):
        assert expected == 2
        assert stored is not None
        assert stored.book_end_ply == expected
    return


def test_ingest_cli_prepare_and_prepared_modes(tmp_path, capsys):
    with given("a tiny PGN and fresh database path"):
        path = _write(tmp_path / "sample.pgn", [_pgn("1. e4 e5")])
        db = tmp_path / "db"
        plan_path = tmp_path / "plan.pkl"
        marker = tmp_path / "pass1.ready"

    with when("the CLI prepares pass 1 without a checkpoint"):
        from src.run.ingest_pgn import main as ingest_main

        prepare_code = ingest_main(
            [
                "--pgn",
                str(path),
                "--db",
                str(db),
                "--create",
                "--prepare-pass1",
                "--pass1-results-out",
                str(plan_path),
                "--json",
            ]
        )
        prepared_payload = json.loads(capsys.readouterr().out)

    with then("the plan is written and no games are stored yet"):
        assert prepare_code == 0
        assert plan_path.exists()
        assert prepared_payload["stats"]["games_accepted"] == 1
        from src.search.games_store import GamesStore as _GamesStore

        assert _GamesStore(db).count() == 0

    with when("the CLI commits the prepared plan with a marker"):
        commit_code = ingest_main(
            [
                "--db",
                str(db),
                "--prepared-pass1",
                str(plan_path),
                "--pass1-marker",
                str(marker),
                "--json",
            ]
        )
        committed_payload = json.loads(capsys.readouterr().out)

    with then("the pass-1 rows and marker are committed"):
        assert commit_code == 0
        assert marker.exists()
        assert committed_payload["stats"]["games_accepted"] == 1
        from src.search.games_store import GamesStore as _GamesStore

        assert _GamesStore(db).count() == 1
    return
