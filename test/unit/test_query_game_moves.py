"""BDD tests for replaying a game and exact-position game lookup."""

from __future__ import annotations

from typing import Any

import datetime as dt

import chess

from bdd import given, then, when
from src.search.games_store import GamesStore
from src.search.lancedb_store import LancePositionStore
from src.search.moves import pack_moves
from src.search.query import (
    assemble_game,
    fetch_games,
    find_games_by_position,
    replay_game,
)
from src.search.schema import OP_ECO_SOURCE_HEADER, GameRow
from position_support import make_position_row


def _game_row(**overrides) -> GameRow:
    values: dict[str, Any] = dict(
        game_id=1,
        header_id=2,
        content_hash=b"\x03" * 16,
        n_plies=3,
        dedup_group_size=1,
        white="Alice",
        black="Bob",
        white_elo=2500,
        black_elo=2400,
        result="1-0",
        utc_date=dt.date(2020, 7, 12),
        year=2020,
        event="Test",
        site="Test",
        round="1",
        eco="C20",
        eco_id=1,
        eco_source=OP_ECO_SOURCE_HEADER,
        book_end_ply=0,
        start_fen=None,
        moves=tuple(pack_moves(["e2e4", "e7e5", "g1f3"])),
        split="train",
    )
    values.update(overrides)
    return GameRow(**values)


def test_replay_generates_san_and_fen_for_every_ply():
    with given("a stored three-move game"):
        game = _game_row()

    with when("the mainline is replayed"):
        replay = replay_game(game)

    with then("each ply carries UCI, SAN and the resulting FEN"):
        assert [ply.ply for ply in replay.plies] == [1, 2, 3]
        assert [ply.uci for ply in replay.plies] == ["e2e4", "e7e5", "g1f3"]
        assert [ply.san for ply in replay.plies] == ["e4", "e5", "Nf3"]
        assert replay.start_fen == chess.STARTING_FEN
        assert chess.Board(replay.plies[-1].fen).fen() == replay.plies[-1].fen
    return


def test_replay_starts_from_the_stored_fen():
    with given("a game with a non-standard start position"):
        fen = "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBN1 w kq - 0 1"
        game = _game_row(start_fen=fen, moves=(pack_moves(["e2e4"])[0],), n_plies=1)

    with when("the game is replayed"):
        replay = replay_game(game)

    with then("the first ply is applied to the stored position"):
        assert replay.start_fen == fen
        assert replay.plies[0].uci == "e2e4"
        assert (
            replay.plies[0].fen.split()[0]
            == "rnbqkbnr/pppppppp/8/8/4P3/8/PPPP1PPP/RNBQKBN1"
        )
    return


def test_assemble_game_returns_metadata_and_the_matching_ply():
    with given("a stored game and a matching ply"):
        game = _game_row()

    with when("the display payload is assembled"):
        payload = assemble_game(game, hit_ply=2)

    with then("metadata, moves and the highlighted ply are present"):
        assert payload["game_id"] == "0000000000000001"
        assert payload["white"] == "Alice"
        assert payload["black"] == "Bob"
        assert payload["result"] == "1-0"
        assert payload["eco"] == "C20"
        assert payload["match_ply"] == 2
        assert len(payload["moves"]) == 3
        assert payload["moves"][1]["san"] == "e5"
    return


def test_find_games_by_position_groups_occurrences(tmp_path):
    with given("a position that occurs in two games and twice in one"):
        store = LancePositionStore(tmp_path / "db", dim=8, create=True, overwrite=True)
        position_hash = 0x0123456789ABCDEF
        rows = [
            make_position_row(game_id=1, ply=10, position_hash=position_hash),
            make_position_row(game_id=1, ply=20, position_hash=position_hash),
            make_position_row(game_id=2, ply=5, position_hash=position_hash),
            make_position_row(game_id=3, ply=7, position_hash=position_hash + 1),
        ]
        store.add(rows)

    with when("the exact position is looked up"):
        games = find_games_by_position(store, position_hash, n_games=10)

    with then("each game appears once with its best ply"):
        assert {game.game_id for game in games} == {1, 2}
        first = next(game for game in games if game.game_id == 1)
        assert first.best_ply == 10
        assert first.match_count == 2
    return


def test_find_games_by_position_respects_the_bound(tmp_path):
    with given("the same position in three games"):
        store = LancePositionStore(tmp_path / "db", dim=8, create=True, overwrite=True)
        position_hash = 42
        store.add(
            [
                make_position_row(game_id=index, ply=1, position_hash=position_hash)
                for index in range(3)
            ]
        )

    with when("the lookup is bounded to one game"):
        games = find_games_by_position(store, position_hash, n_games=1)

    with then("only one game is returned"):
        assert len(games) == 1
    return


def test_fetch_games_is_a_batched_lookup(tmp_path):
    with given("a games store with three games"):
        store = GamesStore(tmp_path / "db", create=True, overwrite=True)
        store.add([_game_row(game_id=index, n_plies=index + 1) for index in range(3)])

    with when("two ids are fetched together"):
        fetched = fetch_games(store, [2, 0])

    with then("the requested rows come back keyed by id"):
        assert set(fetched) == {0, 2}
        assert fetched[2].n_plies == 3
    return
