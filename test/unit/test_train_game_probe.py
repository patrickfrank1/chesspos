from __future__ import annotations

from bdd import given, then, when
from src.run.train_game_probe import parse_args, update_early_stop


class TestUpdateEarlyStop:
    def test_improvement_resets_the_patience(self):
        with given("a previous best and three failed evaluations"):
            best = 1.0
            failed = 3

        with when("a new best is observed"):
            should_stop, new_best, failed_after = update_early_stop(
                best, failed, 0.9, min_delta=1e-4, patience=5
            )

        with then("the best updates and the counter resets"):
            assert should_stop is False
            assert new_best == 0.9
            assert failed_after == 0
        return

    def test_no_improvement_increments_the_patience(self):
        with given("a best value and one failed evaluation"):
            best = 1.0
            failed = 1

        with when("a worse value is observed"):
            should_stop, new_best, failed_after = update_early_stop(
                best, failed, 1.01, min_delta=1e-4, patience=5
            )

        with then("the best stays and the counter increments"):
            assert should_stop is False
            assert new_best == 1.0
            assert failed_after == 2
        return

    def test_patience_triggers_at_the_threshold(self):
        with given("four failed evaluations and patience five"):
            best = 1.0
            failed = 4

        with when("another worse value is observed"):
            should_stop, _, failed_after = update_early_stop(
                best, failed, 1.0, min_delta=1e-4, patience=5
            )

        with then("training stops"):
            assert should_stop is True
            assert failed_after == 5
        return

    def test_min_delta_ignores_tiny_improvements(self):
        with given("a tiny improvement smaller than min_delta"):
            best = 1.0
            failed = 0

        with when("the value is evaluated"):
            should_stop, new_best, failed_after = update_early_stop(
                best, failed, 0.99995, min_delta=1e-4, patience=5
            )

        with then("it counts as a failed evaluation"):
            assert should_stop is False
            assert new_best == 1.0
            assert failed_after == 1
        return

    def test_zero_patience_disables_early_stopping(self):
        with given("early stopping disabled"):
            best = 1.0
            failed = 100

        with when("a worse value is observed"):
            should_stop, _, failed_after = update_early_stop(
                best, failed, 2.0, min_delta=1e-4, patience=0
            )

        with then("the counter increments but training does not stop"):
            assert should_stop is False
            assert failed_after == 101
        return


class TestParseArgs:
    def test_defaults_use_random_full_game_sampling(self):
        with given("only the required arguments"):
            args = parse_args(["--target", "score", "--output-dir", "out"])

        with when("the defaults are inspected"):
            summary = (
                args.eval_start,
                args.train_max_start,
                args.eval_positions_per_game,
                args.max_steps,
                args.early_stop_patience,
            )

        with then("evaluation is random and early stopping is enabled"):
            assert summary == (None, None, 4, 100_000, 5)
        return
