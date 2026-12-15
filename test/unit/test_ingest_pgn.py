"""BDD tests for PGN pass-1 scanning and dedup planning."""

from __future__ import annotations

import datetime as dt
import json
from pathlib import Path
from typing import cast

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
from src.search.opening_book_store import OpeningBookStore
from src.search.openings_store import OpeningsStore
from src.search.pgn import scan_pgn, scan_pgn_files
from src.search.schema import (
    OP_ECO_SOURCE_HEADER,
    OP_ECO_SOURCE_UNKNOWN,
    OpeningPositionRow,
    OpeningRow,
)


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
    n_plies: int = 40,
    white: str = "Alice",
    black: str = "Bob",
    date: dt.date | None = dt.date(2026, 12, 9),
    result: str = "1-0",
    event: str = "Test",
    site: str = "Test",
) -> GameMetadata:
    return GameMetadata(
        content_hash=content,
        n_plies=n_plies,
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
    with given("a short game with the same players/date but a different result"):
        first = _candidate(1, _meta(n_plies=10, result="1-0"))
        second = _candidate(2, _meta(n_plies=10, result="1/2-1/2"))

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
    with given("one short content hash under two different player pairs"):
        first = _candidate(1, _meta(n_plies=10, white="Alice", black="Bob"))
        second = _candidate(2, _meta(n_plies=10, white="Carol", black="Dave"))

    with when("the batch is planned"):
        plan = plan_dedup([first, second])

    with then("both remain canonical games with no alias"):
        assert {candidate.game_id for candidate in plan.accepted} == {1, 2}
        assert plan.aliases == ()
    return


def test_same_players_far_apart_dates_are_both_kept():
    with given("a short rematch a year later with identical moves"):
        first = _candidate(1, _meta(n_plies=10, date=dt.date(2020, 1, 1)))
        second = _candidate(2, _meta(n_plies=10, date=dt.date(2021, 1, 1)))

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


class _RecordingWindowStore:
    """Window store double that records the size of every append."""

    def __init__(self) -> None:
        self.batches: list[int] = []
        self.total = 0

    def add(self, rows) -> int:
        self.batches.append(len(rows))
        self.total += len(rows)
        return len(rows)


def test_pass2_batches_window_appends_independently_of_embed_batch(tmp_path):
    with given("four short games producing one window each"):
        path = _write(
            tmp_path / "sample.pgn",
            [
                _pgn("1. e4 e5 2. Nf3", White=f"White{i}", Black=f"Black{i}")
                for i in range(4)
            ],
        )
        records = scan_pgn(path).records

    with when("pass 2 runs with a 2-window embed batch and a 3-window write chunk"):
        store = _RecordingWindowStore()
        stats = ingest_pass2(
            records,
            embedder=_FakeEmbedder(),
            positions_store=MemoryPositionStore(dim=8),
            game_windows_store=cast(GameWindowsStore, store),
            book_hashes=set(),
            window_embedder=_window_embedder,
            window_write_chunk=3,
        )

    with then("windows are appended once per write chunk, not per embed batch"):
        assert stats.game_windows == 4
        assert store.total == 4
        assert store.batches == [3, 1]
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


def test_record_to_game_row_maps_the_eco_code_to_an_openings_id(tmp_path):
    with given("a game with an ECO code and opening name"):
        path = _write(
            tmp_path / "sample.pgn",
            [
                _pgn(
                    "1. e4 c5",
                    ECO="B48",
                    Opening="Sicilian",
                    Variation="Taimanov",
                )
            ],
        )
        record = scan_pgn(path).records[0]

    with when("the game row is built with the openings mapping"):
        row = record_to_game_row(record, code_ids={"B48": 4})

    with then("the ECO id and header source are stored"):
        assert row.eco == "B48"
        assert row.eco_id == 4
        assert row.eco_source == OP_ECO_SOURCE_HEADER
    return


def test_record_to_game_row_prefers_the_name_mapping(tmp_path):
    with given("a game whose code and name resolve to different ids"):
        path = _write(
            tmp_path / "sample.pgn",
            [_pgn("1. e4 c5", ECO="B48", Opening="Sicilian")],
        )
        record = scan_pgn(path).records[0]

    with when("the row is built with both mappings"):
        row = record_to_game_row(
            record,
            code_ids={"B48": 4},
            name_ids={("B48", "Sicilian"): 9},
        )

    with then("the name-specific id wins"):
        assert row.eco_id == 9
        assert row.eco_source == OP_ECO_SOURCE_HEADER
    return


def test_record_to_game_row_keeps_unknown_eco_at_zero(tmp_path):
    with given("games with an unmapped code and without an ECO header"):
        path = _write(
            tmp_path / "sample.pgn",
            [
                _pgn("1. e4 e5", ECO="C99"),
                _pgn("1. d4 d5", White="Carol", Black="Dave"),
            ],
        )
        unknown_code, missing = scan_pgn(path).records

    with when("the rows are built with a partial mapping"):
        unknown_row = record_to_game_row(unknown_code, code_ids={"B48": 4})
        missing_row = record_to_game_row(missing, code_ids={"B48": 4})

    with then("a missing mapping leaves eco_id zero but keeps the header source"):
        assert unknown_row.eco == "C99"
        assert unknown_row.eco_id == 0
        assert unknown_row.eco_source == OP_ECO_SOURCE_HEADER

    with then("a missing header is recorded as unknown"):
        assert missing_row.eco == ""
        assert missing_row.eco_id == 0
        assert missing_row.eco_source == OP_ECO_SOURCE_UNKNOWN
    return


def test_pass1_ingest_threads_the_openings_mapping(tmp_path):
    with given("a PGN with one ECO-coded game and an openings mapping"):
        path = _write(tmp_path / "sample.pgn", [_pgn("1. e4 c5", ECO="B48")])
        record = scan_pgn(path).records[0]
        games = GamesStore(tmp_path / "db", create=True, overwrite=True)
        dedup = DedupStore(tmp_path / "db", create=True, overwrite=True)

    with when("pass 1 runs with the mapping"):
        ingest_pgns(
            [path],
            games_store=games,
            dedup_store=dedup,
            code_ids={"B48": 4},
        )

    with then("the stored game points at the openings row"):
        stored = games.get(record.game_id)
        assert stored is not None
        assert stored.eco_id == 4
        assert stored.eco_source == OP_ECO_SOURCE_HEADER
    return


def test_ingest_cli_accepts_an_openings_database():
    with given("the ingest CLI arguments"):
        from src.run.ingest_pgn import parse_args

    with when("an openings database is supplied"):
        args = parse_args(["--pgn", "a.pgn", "--db", "db", "--openings-db", "openings"])

    with then("the path is parsed"):
        assert args.openings_db == "openings"
    return


def test_ingest_cli_links_games_to_the_openings_dimension(tmp_path, capsys):
    with given("an openings dimension containing B48"):
        path = _write(tmp_path / "sample.pgn", [_pgn("1. e4 c5", ECO="B48")])
        openings = OpeningsStore(tmp_path / "openings", create=True, overwrite=True)
        openings.add(
            [
                OpeningRow(
                    eco_id=4,
                    eco="B48",
                    name="Sicilian",
                    variation="Taimanov",
                    family_id=2,
                    parent_id=None,
                    pgn="1. e4 c5",
                )
            ]
        )
        db = tmp_path / "db"

    with when("the pass-1 CLI runs with the openings database"):
        from src.run.ingest_pgn import main as ingest_main

        code = ingest_main(
            [
                "--pgn",
                str(path),
                "--db",
                str(db),
                "--create",
                "--openings-db",
                str(tmp_path / "openings"),
                "--json",
            ]
        )
        capsys.readouterr()

    with then("the stored game carries the linked eco_id"):
        games = GamesStore(db)
        rows = games.table.to_arrow().to_pylist()
        assert code == 0
        assert len(rows) == 1
        assert rows[0]["eco"] == "B48"
        assert rows[0]["eco_id"] == 4
        assert rows[0]["eco_source"] == OP_ECO_SOURCE_HEADER
    return


def test_pass2_writes_opening_occurrences_and_stats(tmp_path):
    with given("a game whose first position is a book node"):
        path = _write(tmp_path / "sample.pgn", [_pgn("1. e4 e5 2. Nf3")])
        record = scan_pgn(path).records[0]
        _, hashes = record_segments(record)
        opening_store = OpeningBookStore(tmp_path / "book", create=True, overwrite=True)
        opening_store.add_positions(
            [
                OpeningPositionRow(
                    position_hash=hashes[0],
                    packed_position=b"\x00" * 34,
                    book_depth=1,
                    in_book=1,
                )
            ]
        )
        games = GamesStore(tmp_path / "db", create=True, overwrite=True)
        games.add([record_to_game_row(record)])
        positions = MemoryPositionStore(dim=8)

    with when("pass 2 runs with the opening store"):
        stats = ingest_pass2(
            [record],
            embedder=_FakeEmbedder(),
            positions_store=positions,
            games_store=games,
            book_hashes={hashes[0]},
            opening_store=opening_store,
        )

    with then("the occurrence and its statistics are written"):
        assert stats.opening_occurrences == 1
        assert opening_store.count_occurrences() == 1
        assert len(opening_store.occurrences_for(hashes[0])) == 1
        opening_stats = opening_store.stats_for(hashes[0])
        assert opening_stats is not None
        assert opening_stats.games == 1
        assert opening_stats.white_wins == 1
    return


def test_ingest_cli_float16_manifest_declares_no_signature(
    tmp_path, monkeypatch, capsys
):
    with given("a tiny PGN, a one-node book and a stub float16 embedder"):
        path = _write(tmp_path / "sample.pgn", [_pgn("1. e4 e5 2. Nf3")])
        checkpoint = tmp_path / "model.pt"
        checkpoint.write_bytes(b"stub")
        record = scan_pgn(path).records[0]
        _, hashes = record_segments(record)
        book = OpeningBookStore(tmp_path / "book", create=True, overwrite=True)
        book.add_positions(
            [
                OpeningPositionRow(
                    position_hash=hashes[0],
                    packed_position=b"\x00" * 34,
                    book_depth=1,
                    in_book=1,
                )
            ]
        )

        class _StubEmbedder:
            dim = 8
            quantized = False
            batch_size = 8
            device = "cpu"
            bf16 = None
            model = object()

            def embed(self, segments):
                return np.ones((len(segments), self.dim), dtype=np.float32)

        seen: dict = {}

        def _stub_embedder(*args, **kwargs):
            seen.update(kwargs)
            return _StubEmbedder()

        monkeypatch.setattr("src.search.embedder.CheckpointEmbedder", _stub_embedder)
        db = tmp_path / "db"

    with when("the CLI ingests with the default float16 dtype"):
        from src.run.ingest_pgn import main as ingest_main

        code = ingest_main(
            [
                "--pgn",
                str(path),
                "--db",
                str(db),
                "--create",
                "--checkpoint",
                str(checkpoint),
                "--book-db",
                str(tmp_path / "book"),
                "--no-windows",
                "--embed-batch",
                "4096",
                "--json",
            ]
        )
        payload = json.loads(capsys.readouterr().out)

    with then("the manifest declares that no signature exists"):
        assert code == 0
        assert seen["batch_size"] == 4096
        assert payload["manifest"]["dtype"] == "float16"
        assert payload["manifest"]["signature_bits"] == 0
        assert payload["manifest"]["signature_threshold"] == 0

    with then("the opening occurrence is reported and stored"):
        assert payload["stats"]["opening_occurrences"] == 1
        reopened = OpeningBookStore(tmp_path / "book")
        assert reopened.count_occurrences() == 1
        assert reopened.stats_for(hashes[0]) is not None
    return


def test_pass1_rerun_keeps_same_moves_with_different_players(tmp_path):
    with given("two separate ingests of the same moves by different players"):
        first = _write(
            tmp_path / "first.pgn",
            [_pgn("1. e4 e5 2. Nf3", White="Alice", Black="Bob")],
        )
        second = _write(
            tmp_path / "second.pgn",
            [_pgn("1. e4 e5 2. Nf3", White="Carol", Black="Dave")],
        )
        games = GamesStore(tmp_path / "db", create=True, overwrite=True)
        dedup = DedupStore(tmp_path / "db", create=True, overwrite=True)
        ingest_pgns([first], games_store=games, dedup_store=dedup)

    with when("the second game is ingested"):
        stats = ingest_pgns([second], games_store=games, dedup_store=dedup)

    with then("the different-player game is kept"):
        assert stats.games_accepted == 1
        assert games.count() == 2
        assert dedup.count_aliases() == 0
    return


def test_ingest_cli_can_skip_indexes_for_bulk_append(tmp_path, monkeypatch, capsys):
    with given("a tiny PGN and a stub float16 embedder"):
        path = _write(tmp_path / "sample.pgn", [_pgn("1. e4 e5 2. Nf3")])
        checkpoint = tmp_path / "model.pt"
        checkpoint.write_bytes(b"stub")

        class _StubEmbedder:
            dim = 8
            quantized = False
            batch_size = 8
            device = "cpu"
            bf16 = None
            model = object()

            def embed(self, segments):
                return np.ones((len(segments), self.dim), dtype=np.float32)

        monkeypatch.setattr(
            "src.search.embedder.CheckpointEmbedder",
            lambda *args, **kwargs: _StubEmbedder(),
        )
        db = tmp_path / "db"

    with when("the CLI ingests with bulk-append flags"):
        from src.run.ingest_pgn import main as ingest_main

        code = ingest_main(
            [
                "--pgn",
                str(path),
                "--db",
                str(db),
                "--create",
                "--checkpoint",
                str(checkpoint),
                "--no-windows",
                "--no-index",
                "--no-optimize",
                "--json",
            ]
        )
        capsys.readouterr()

    with then("the positions table is written without any index"):
        import lancedb

        table = lancedb.connect(str(db)).open_table("positions")
        assert code == 0
        assert table.count_rows() == 3
        assert table.list_indices() == []
    return


def test_pass2_parallel_workers_match_sequential(tmp_path):
    with given("two games and two stores"):
        path = _write(
            tmp_path / "sample.pgn",
            [
                _pgn("1. e4 e5 2. Nf3 Nc6 3. Bb5"),
                _pgn("1. d4 d5 2. c4 e6 3. Nc3", White="Carol", Black="Dave"),
            ],
        )
        records = scan_pgn(path).records
        sequential_positions = MemoryPositionStore(dim=8)
        sequential_windows = GameWindowsStore(
            tmp_path / "seq_windows", dim=8, create=True, overwrite=True
        )
        parallel_positions = MemoryPositionStore(dim=8)
        parallel_windows = GameWindowsStore(
            tmp_path / "par_windows", dim=8, create=True, overwrite=True
        )

    with when("pass 2 runs sequentially and with two workers"):
        sequential = ingest_pass2(
            records,
            embedder=_FakeEmbedder(),
            positions_store=sequential_positions,
            game_windows_store=sequential_windows,
            book_hashes=set(),
            window_embedder=_window_embedder,
        )
        parallel = ingest_pass2(
            records,
            embedder=_FakeEmbedder(),
            positions_store=parallel_positions,
            game_windows_store=parallel_windows,
            book_hashes=set(),
            window_embedder=_window_embedder,
            workers=2,
            embed_batch=2,
            write_chunk=2,
            window_write_chunk=2,
        )

    with then("both paths write the same positions and windows"):
        assert parallel.positions == sequential.positions
        assert parallel.game_windows == sequential.game_windows
        assert [(row.game_id, row.ply) for row in parallel_positions.rows] == [
            (row.game_id, row.ply) for row in sequential_positions.rows
        ]
        assert parallel_windows.count() == sequential_windows.count()
        assert all(
            np.allclose(left.vector, right.vector)
            for left, right in zip(parallel_positions.rows, sequential_positions.rows)
        )
    return


def test_long_same_content_different_players_collapses():
    with given("a long identical game under two different player pairs"):
        first = _candidate(1, _meta(n_plies=40, white="Alice", black="Bob"))
        second = _candidate(2, _meta(n_plies=40, white="Carol", black="Dave"))

    with when("the batch is planned"):
        plan = plan_dedup([first, second])

    with then("the long content duplicate is aliased as a near duplicate"):
        assert [candidate.game_id for candidate in plan.accepted] == [1]
        assert plan.duplicates_near == 1
        assert plan.duplicates_ambiguous == 0
        assert plan.aliases[0].canonical_game_id == 1
        assert plan.aliases[0].reason == 1
    return


def test_long_same_content_different_result_collapses():
    with given("a long identical game with different results"):
        first = _candidate(1, _meta(n_plies=40, result="1-0"))
        second = _candidate(2, _meta(n_plies=40, result="0-1"))

    with when("the batch is planned"):
        plan = plan_dedup([first, second])

    with then("the content duplicate is aliased as a near duplicate"):
        assert [candidate.game_id for candidate in plan.accepted] == [1]
        assert plan.duplicates_near == 1
        assert plan.duplicates_ambiguous == 0
    return


def test_scan_pgn_files_parallel_matches_sequential(tmp_path):
    with given("two PGN files with unique games"):
        first = _write(
            tmp_path / "first.pgn",
            [_pgn("1. e4 e5"), _pgn("1. d4 d5", White="Carol", Black="Dave")],
        )
        second = _write(
            tmp_path / "second.pgn",
            [_pgn("1. c4 e5", White="Eve", Black="Frank")],
        )

    with when("the files are scanned sequentially and with two workers"):
        sequential = scan_pgn_files([first, second])
        parallel = scan_pgn_files([first, second], workers=2)

    with then("the records and counters match"):
        assert [record.game_id for record in parallel.records] == [
            record.game_id for record in sequential.records
        ]
        assert [record.moves for record in parallel.records] == [
            record.moves for record in sequential.records
        ]
        assert parallel.games_seen == sequential.games_seen
        assert parallel.empty_games == sequential.empty_games
        assert parallel.parse_failures == sequential.parse_failures
    return


def test_pass1_parallel_scan_matches_sequential(tmp_path):
    with given("two PGN files and separate stores"):
        first = _write(
            tmp_path / "first.pgn",
            [_pgn("1. e4 e5"), _pgn("1. d4 d5", White="Carol", Black="Dave")],
        )
        second = _write(
            tmp_path / "second.pgn",
            [_pgn("1. c4 e5", White="Eve", Black="Frank")],
        )
        sequential_games = GamesStore(
            tmp_path / "sequential", create=True, overwrite=True
        )
        sequential_dedup = DedupStore(
            tmp_path / "sequential", create=True, overwrite=True
        )
        parallel_games = GamesStore(tmp_path / "parallel", create=True, overwrite=True)
        parallel_dedup = DedupStore(tmp_path / "parallel", create=True, overwrite=True)

    with when("pass 1 scans sequentially and in parallel"):
        sequential = ingest_pass1(
            [first, second],
            games_store=sequential_games,
            dedup_store=sequential_dedup,
        )
        parallel = ingest_pass1(
            [first, second],
            games_store=parallel_games,
            dedup_store=parallel_dedup,
            scan_workers=2,
        )

    with then("the accepted games and counters match"):
        assert parallel.stats.games_accepted == sequential.stats.games_accepted
        assert {record.game_id for record in parallel.accepted} == {
            record.game_id for record in sequential.accepted
        }
        assert parallel_games.count() == sequential_games.count()
        assert parallel_dedup.count_content() == sequential_dedup.count_content()
    return


def test_ingest_cli_accepts_scan_workers():
    with given("the ingest CLI arguments"):
        from src.run.ingest_pgn import parse_args

    with when("a scan worker count is supplied"):
        args = parse_args(["--pgn", "a.pgn", "--db", "db", "--scan-workers", "8"])

    with then("the count is parsed"):
        assert args.scan_workers == 8
    return


def test_pgn_scan_sanitizes_out_of_range_elo(tmp_path):
    with given("a game with implausible Elo values"):
        path = _write(
            tmp_path / "sample.pgn",
            [_pgn("1. e4 e5", WhiteElo="99999", BlackElo="-7")],
        )

    with when("the game is scanned and converted to a game row"):
        record = scan_pgn(path).records[0]
        row = record_to_game_row(record)

    with then("the values are treated as unknown instead of overflowing uint16"):
        assert record.metadata.white_elo == 0
        assert record.metadata.black_elo == 0
        assert row.white_elo == 0
        assert row.black_elo == 0
    return


def test_pgn_scan_rating_filter_skips_low_rated_games(tmp_path):
    with given("games around the inclusive 1800/2000 rating thresholds"):
        path = _write(
            tmp_path / "ratings.pgn",
            [
                _pgn("1. e4", WhiteElo="2000", BlackElo="1800"),
                _pgn("1. d4", WhiteElo="1999", BlackElo="1999"),
                _pgn("1. c4", WhiteElo="2500", BlackElo="1799"),
            ],
        )

    with when("the file is scanned with the rating filter"):
        from src.search.rating_filter import RatingFilter

        scan = scan_pgn(path, rating_filter=RatingFilter())

    with then("only the eligible game is returned and the others are counted"):
        assert scan.games_seen == 3
        assert scan.rating_filtered == 2
        assert len(scan.records) == 1
        assert scan.records[0].metadata.white_elo == 2000
    return


def test_pass1_ingest_applies_the_rating_filter(tmp_path):
    with given("two low-rated games and one eligible game in a PGN"):
        path = _write(
            tmp_path / "ratings.pgn",
            [
                _pgn("1. e4 e5", WhiteElo="2000", BlackElo="1800"),
                _pgn("1. d4 d5", WhiteElo="1999", BlackElo="1999"),
                _pgn("1. c4 e5", WhiteElo="2500", BlackElo="1799"),
            ],
        )
        games = GamesStore(tmp_path / "db", create=True, overwrite=True)
        dedup = DedupStore(tmp_path / "db", create=True, overwrite=True)

    with when("pass 1 runs with the default rating filter"):
        from src.search.rating_filter import RatingFilter

        result = ingest_pass1(
            [path],
            games_store=games,
            dedup_store=dedup,
            rating_filter=RatingFilter(),
        )

    with then("only the eligible game is stored"):
        assert result.stats.games_seen == 3
        assert result.stats.rating_filtered == 2
        assert result.stats.games_accepted == 1
        assert games.count() == 1
        assert len(result.accepted) == 1
    return


def test_ingest_cli_accepts_rating_and_opening_write_flags():
    with given("the ingest CLI arguments"):
        from src.run.ingest_pgn import parse_args

        args = parse_args(
            [
                "--pgn",
                "a.pgn",
                "--db",
                "db",
                "--min-player-elo",
                "1800",
                "--min-top-elo",
                "2000",
                "--no-opening-writes",
            ]
        )

    with then("the flags are exposed"):
        assert args.min_player_elo == 1800
        assert args.min_top_elo == 2000
        assert args.no_opening_writes is True
    return


def test_ingest_cli_rating_filter_reports_skipped_games(tmp_path, capsys):
    with given("a PGN with one eligible and one ineligible game"):
        path = _write(
            tmp_path / "cli_ratings.pgn",
            [
                _pgn(
                    "1. e4 e5",
                    White="Alice",
                    Black="Bob",
                    WhiteElo="2001",
                    BlackElo="1800",
                ),
                _pgn(
                    "1. d4 d5",
                    White="Carol",
                    Black="Dave",
                    WhiteElo="1999",
                    BlackElo="1999",
                ),
            ],
        )
        db = tmp_path / "db"

    with when("the ingest CLI runs with the rating filter"):
        from src.run.ingest_pgn import main as ingest_main

        code = ingest_main(
            [
                "--pgn",
                str(path),
                "--db",
                str(db),
                "--create",
                "--min-player-elo",
                "1800",
                "--min-top-elo",
                "2000",
                "--json",
            ]
        )

    with then("the skipped count is reported"):
        payload = json.loads(capsys.readouterr().out)
        assert code == 0
        assert payload["stats"]["games_seen"] == 2
        assert payload["stats"]["rating_filtered"] == 1
        assert payload["stats"]["games_accepted"] == 1
    return


def test_pgn_scan_skips_unsupported_variants(tmp_path):
    with given("a standard game and a Chess960 game"):
        path = _write(
            tmp_path / "variants.pgn",
            [
                _pgn("1. e4 e5 2. Nf3 Nc6"),
                _pgn("1. d4 d5 2. c4 e6", Variant="Chess960"),
            ],
        )

    with when("the file is scanned"):
        scan = scan_pgn(path)

    with then("only the standard game is returned and the variant is counted"):
        assert scan.games_seen == 2
        assert scan.invalid_games == 1
        assert len(scan.records) == 1
        assert scan.records[0].headers.get("Variant") is None
    return


def test_moves_replayable_rejects_illegal_uci_sequences():
    with given("valid and illegal UCI move sequences"):
        from src.search.pgn import moves_replayable

    with when("replayability is checked on a standard board"):
        valid = moves_replayable(None, ("e2e4", "e7e5"))
        illegal = moves_replayable(None, ("e2e5",))

    with then("only the legal sequence is accepted"):
        assert valid is True
        assert illegal is False
    return
