"""BDD tests for the fixed 30-ply game-window boundaries (D12/§4.2)."""

from __future__ import annotations

import pytest

from bdd import given, then, when
from src.search.game_windows import (
    MAX_PLY,
    WINDOW_RANGES,
    Window,
    game_windows,
    window_index_for_ply,
    window_positions,
)


def test_window_ranges_are_the_frozen_policy():
    with given("the documented window ranges"):
        ranges = WINDOW_RANGES

    with when("they are inspected"):
        values = tuple(ranges)

    with then("the four fixed windows cover plies 1–120"):
        assert values == ((1, 30), (31, 60), (61, 90), (91, 120))
        assert MAX_PLY == 120
    return


def test_window_index_covers_each_boundary():
    with given("plies around every window boundary"):
        cases = {
            0: None,
            1: 0,
            30: 0,
            31: 1,
            60: 1,
            61: 2,
            90: 2,
            91: 3,
            120: 3,
            121: None,
        }

    with when("each ply is mapped to a window"):
        mapped = {ply: window_index_for_ply(ply) for ply in cases}

    with then("the 1-based boundaries are inclusive"):
        assert mapped == cases
    return


def test_empty_game_has_no_windows():
    with given("a game with zero plies"):
        n_plies = 0

    with when("the windows are split"):
        windows = game_windows(n_plies)

    with then("no window is emitted"):
        assert windows == []
    return


def test_short_game_has_one_partial_window():
    with given("a 10-ply game"):
        n_plies = 10

    with when("the windows are split"):
        windows = game_windows(n_plies)

    with then("window 0 holds all ten positions"):
        assert windows == [Window(index=0, start_ply=1, end_ply=30, n_positions=10)]
        assert list(windows[0].plies) == list(range(1, 11))
    return


def test_exactly_thirty_plies_is_one_full_window():
    with given("a 30-ply game"):
        n_plies = 30

    with when("the windows are split"):
        windows = game_windows(n_plies)

    with then("only window 0 is emitted"):
        assert windows == [Window(index=0, start_ply=1, end_ply=30, n_positions=30)]
    return


def test_thirty_one_plies_starts_a_second_window():
    with given("a 31-ply game"):
        n_plies = 31

    with when("the windows are split"):
        windows = game_windows(n_plies)

    with then("window 1 holds a single position"):
        assert [window.index for window in windows] == [0, 1]
        assert windows[1] == Window(index=1, start_ply=31, end_ply=60, n_positions=1)
    return


def test_partial_second_window_matches_the_documented_example():
    with given("a 45-ply game"):
        n_plies = 45

    with when("the windows are split"):
        windows = game_windows(n_plies)

    with then("the plan's n_positions=15 example holds"):
        assert windows[0].n_positions == 30
        assert windows[1].n_positions == 15
        assert len(windows) == 2
    return


def test_sixty_plies_is_two_full_windows():
    with given("a 60-ply game"):
        n_plies = 60

    with when("the windows are split"):
        windows = game_windows(n_plies)

    with then("two full windows are emitted"):
        assert [window.n_positions for window in windows] == [30, 30]
    return


def test_sixty_one_plies_starts_a_third_window():
    with given("a 61-ply game"):
        n_plies = 61

    with when("the windows are split"):
        windows = game_windows(n_plies)

    with then("window 2 holds one position"):
        assert [window.index for window in windows] == [0, 1, 2]
        assert windows[2].n_positions == 1
    return


def test_long_game_is_truncated_at_one_hundred_and_twenty_plies():
    with given("a 148-ply game from the validation sample"):
        n_plies = 148

    with when("the windows are split"):
        windows = game_windows(n_plies)

    with then("four full windows are emitted and the tail is ignored"):
        assert [window.index for window in windows] == [0, 1, 2, 3]
        assert [window.n_positions for window in windows] == [30, 30, 30, 30]
        assert windows[-1].end_ply == 120
    return


def test_window_positions_slice_by_absolute_ply():
    with given("a list of positions indexed from ply 1"):
        positions = list(range(1, 46))

    with when("the two windows are sliced"):
        windows = game_windows(len(positions))
        first = window_positions(positions, windows[0])
        second = window_positions(positions, windows[1])

    with then("each slice contains exactly that window's plies"):
        assert first == positions[:30]
        assert second == positions[30:45]
    return


def test_window_rejects_inconsistent_counts():
    with given("a window whose count does not match its range"):
        invalid = dict(index=0, start_ply=1, end_ply=30, n_positions=31)

    with when("the window is constructed"):
        with pytest.raises(ValueError):
            Window(**invalid)

    with then("the invalid count is rejected"):
        pass
    return
