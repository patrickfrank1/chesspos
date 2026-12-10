"""BDD tests for grouping game-window hits into games (U2)."""

from __future__ import annotations

import datetime as dt

import numpy as np

from bdd import given, then, when
from src.search.game_windows_store import GameWindowHit, GameWindowsStore
from src.search.query import group_game_window_hits, search_game_windows
from src.search.schema import GameWindowRow


def _vector(index: int, dim: int = 8) -> np.ndarray:
    value = np.zeros(dim, dtype=np.uint8)
    value[index % dim] = 255
    return value


def _row(game_id: int, window_index: int, vector: np.ndarray) -> GameWindowRow:
    starts = (1, 31, 61, 91)
    ends = (30, 60, 90, 120)
    return GameWindowRow(
        game_id=game_id,
        window_index=window_index,
        start_ply=starts[window_index],
        end_ply=ends[window_index],
        n_positions=30,
        vector=vector,
        year=2020,
        utc_date=dt.date(2020, 7, 12),
        white_elo=2500,
        black_elo=2500,
        result="1-0",
        split="train",
    )


def _hit(game_id: int, window_index: int, distance: float) -> GameWindowHit:
    starts = (1, 31, 61, 91)
    ends = (30, 60, 90, 120)
    return GameWindowHit(
        game_id=game_id,
        window_index=window_index,
        start_ply=starts[window_index],
        end_ply=ends[window_index],
        n_positions=30,
        distance=distance,
        year=2020,
        utc_date=dt.date(2020, 7, 12),
        white_elo=2500,
        black_elo=2500,
        result="1-0",
        split="train",
    )


def test_grouping_keeps_the_best_window_per_game():
    with given("window hits from two games, one with two matching windows"):
        hits = [
            _hit(game_id=1, window_index=0, distance=0.10),
            _hit(game_id=1, window_index=1, distance=0.30),
            _hit(game_id=2, window_index=0, distance=0.20),
        ]

    with when("the hits are grouped"):
        games = group_game_window_hits(hits, n_games=2)

    with then("games are ranked by their best window and keep counts"):
        assert [game.game_id for game in games] == [1, 2]
        assert games[0].score == 0.90
        assert games[0].window_index == 0
        assert games[0].match_count == 2
        assert games[1].score == 0.80
    return


def test_grouping_can_return_no_games():
    with given("no window hits"):
        hits: list[GameWindowHit] = []

    with when("the hits are grouped"):
        games = group_game_window_hits(hits, n_games=10)

    with then("the result is empty"):
        assert games == []
    return


def test_game_window_hit_serialises_to_a_hex_game_id():
    with given("a grouped game-window hit"):
        hit = _hit(game_id=0x0123456789ABCDEF, window_index=2, distance=0.1)

    with when("the hit is serialised"):
        payload = group_game_window_hits([hit], n_games=1)[0].to_dict()

    with then("the payload has a hex id and window metadata"):
        assert payload["game_id"] == "0123456789abcdef"
        assert payload["window_index"] == 2
        assert payload["start_ply"] == 61
        assert payload["end_ply"] == 90
        assert payload["score"] == 0.9
    return


def test_search_game_windows_uses_hamming_candidates_and_rerank(tmp_path):
    with given("two games with matching and non-matching windows"):
        store = GameWindowsStore(
            tmp_path / "db", dim=8, dtype="int8", create=True, overwrite=True
        )
        store.add(
            [
                _row(1, 0, _vector(0)),
                _row(1, 1, _vector(0)),
                _row(2, 0, _vector(1)),
            ]
        )

    with when("the first code vector is searched and grouped"):
        games = search_game_windows(
            store=store,
            codes=_vector(0),
            n_games=2,
            candidate_limit=10,
        )

    with then("the game with two matching windows ranks first"):
        assert [game.game_id for game in games] == [1, 2]
        assert games[0].match_count == 2
        assert games[0].score == 1.0
    return
