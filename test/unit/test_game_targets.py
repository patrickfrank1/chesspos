from __future__ import annotations

import numpy as np
import torch

from bdd import given, then, when
from src.dataset.game_outcomes import GameOutcome
from src.dataset.game_targets import (
    GameTargetDataset,
    build_game_target_plan,
    collate_game_targets,
    denormalise_targets,
    game_target_vector,
    normalise_targets,
    target_statistics,
)


def make_outcome(
    game_id: str,
    n_positions: int,
    result: str = "1-0",
    white_elo: int = 2000,
    black_elo: int = 1900,
) -> GameOutcome:
    return GameOutcome(
        game_id=game_id,
        segments=[
            np.full(67, 10 + index, dtype=np.int16) for index in range(n_positions)
        ],
        result=result,
        white_elo=white_elo,
        black_elo=black_elo,
    )


class TestBuildGameTargetPlan:
    def test_samples_unique_starts_within_the_window_cap(self):
        with given("three games with different lengths"):
            records = [
                make_outcome("a", 10),
                make_outcome("b", 4),
                make_outcome("c", 30),
            ]

        with when("two windows per game are sampled"):
            plan = build_game_target_plan(
                records,
                positions_per_game=2,
                window=3,
                max_start=8,
                seed=7,
            )

        with then("starts are unique, in bounds and capped"):
            assert len(plan) == 6
            for game_index, record in enumerate(records):
                starts = plan.start[plan.game_index == game_index]
                assert len(starts) == 2
                assert len(set(starts.tolist())) == 2
                assert int(starts.min()) >= 0
                assert int(starts.max()) <= min(len(record.segments) - 3, 8)
        return

    def test_fixed_start_clamps_short_games(self):
        with given("games shorter and longer than the requested start"):
            records = [make_outcome("short", 4), make_outcome("long", 30)]

        with when("a fixed start is requested"):
            plan = build_game_target_plan(
                records,
                window=3,
                max_start=32,
                fixed_start=5,
            )

        with then("one clamped window per game is returned"):
            assert len(plan) == 2
            np.testing.assert_array_equal(plan.start, np.array([1, 5], dtype=np.int16))
        return

    def test_full_game_sampling_uses_the_whole_game(self):
        with given("one long game and no start cap"):
            records = [make_outcome("long", 40)]

        with when("all positions are sampled"):
            plan = build_game_target_plan(
                records,
                positions_per_game=100,
                window=1,
                max_start=None,
                seed=0,
            )

        with then("the plan reaches the final position"):
            assert len(plan) == 40
            assert int(plan.start.max()) == 39
        return

    def test_same_seed_reproduces_the_plan(self):
        with given("many games and a fixed seed"):
            records = [make_outcome(f"g{index}", 20) for index in range(20)]

        with when("the plan is built twice"):
            first = build_game_target_plan(
                records, positions_per_game=4, window=2, seed=11
            )
            second = build_game_target_plan(
                records, positions_per_game=4, window=2, seed=11
            )

        with then("the starts match exactly"):
            np.testing.assert_array_equal(first.start, second.start)
            np.testing.assert_array_equal(first.game_index, second.game_index)
        return


class TestGameTargetVector:
    def test_score_vectors_follow_white_perspective(self):
        with given("white win, black win and draw games"):
            records = [
                make_outcome("w", 5, "1-0"),
                make_outcome("b", 5, "0-1"),
                make_outcome("d", 5, "1/2-1/2"),
            ]

        with when("the score targets are built"):
            values = [game_target_vector(record, "score") for record in records]

        with then("the targets are +1, -1 and 0"):
            assert [float(value[0]) for value in values] == [1.0, -1.0, 0.0]
        return

    def test_elo_and_length_vectors_are_float32(self):
        with given("a game with known Elo and length"):
            record = make_outcome("g", 12, white_elo=2100, black_elo=2050)

        with when("the targets are built"):
            elo = game_target_vector(record, "elo")
            length = game_target_vector(record, "length")

        with then("the values match the metadata and ply count"):
            assert elo.dtype == np.float32
            assert length.dtype == np.float32
            np.testing.assert_array_equal(elo, np.array([2100, 2050]))
            np.testing.assert_array_equal(length, np.array([12]))
        return


class TestTargetStatistics:
    def test_elo_statistics_are_per_colour(self):
        with given("three games with different Elo pairs"):
            records = [
                make_outcome("a", 5, white_elo=2000, black_elo=1900),
                make_outcome("b", 5, white_elo=2200, black_elo=2100),
                make_outcome("c", 5, white_elo=1800, black_elo=1700),
            ]

        with when("the Elo statistics are computed"):
            mean, std = target_statistics(records, "elo")

        with then("the mean and population std are correct per colour"):
            np.testing.assert_allclose(mean, np.array([2000, 1900]), atol=1e-4)
            np.testing.assert_allclose(std, np.array([163.299, 163.299]), atol=1e-2)
        return

    def test_score_statistics_are_identity(self):
        with given("any games"):
            records = [make_outcome("a", 5, "1-0")]

        with when("the score statistics are computed"):
            mean, std = target_statistics(records, "score")

        with then("the identity transform is used"):
            np.testing.assert_array_equal(mean, np.zeros(1))
            np.testing.assert_array_equal(std, np.ones(1))
        return

    def test_normalisation_round_trips(self):
        with given("values and non-trivial statistics"):
            values = np.array([[10.0], [20.0]], dtype=np.float32)
            mean = np.array([15.0], dtype=np.float32)
            std = np.array([5.0], dtype=np.float32)

        with when("the values are normalised and restored"):
            normalised = normalise_targets(values, mean, std)
            restored = denormalise_targets(normalised, mean, std)

        with then("the original values are recovered"):
            np.testing.assert_allclose(restored, values, atol=1e-5)
        return


class TestGameTargetDataset:
    def test_item_contains_the_window_and_normalised_target(self):
        with given("a length target and one fixed window"):
            record = make_outcome("g", 10)
            plan = build_game_target_plan([record], window=4, fixed_start=2)
            mean = np.array([10.0], dtype=np.float32)
            std = np.array([2.0], dtype=np.float32)

        with when("the dataset item is built"):
            dataset = GameTargetDataset([record], plan, "length", mean, std)
            item = dataset[0]

        with then("the window, raw target and normalised target are correct"):
            assert item["tokens"].ndim == 1
            assert item["padding_mask"].all()
            assert float(item["raw_target"][0]) == 10.0
            assert float(item["target"][0]) == 0.0
            assert int(item["ply"]) == 3
            assert int(item["length"]) == 10
        return

    def test_collate_pads_windows_and_stacks_targets(self):
        with given("two games with different window lengths"):
            records = [make_outcome("a", 8), make_outcome("b", 3)]
            plan = build_game_target_plan(records, window=2, fixed_start=0)
            mean, std = target_statistics(records, "length")

        with when("the samples are collated"):
            dataset = GameTargetDataset(records, plan, "length", mean, std)
            batch = collate_game_targets([dataset[0], dataset[1]])

        with then("tokens are padded and both targets are stacked"):
            assert batch["tokens"].shape[0] == 2
            assert batch["targets"].shape == (2, 1)
            assert batch["raw_targets"].shape == (2, 1)
            assert batch["padding_mask"].dtype == torch.bool
            assert len(batch["game_ids"]) == 2
        return
