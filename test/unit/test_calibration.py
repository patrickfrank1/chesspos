from __future__ import annotations

from bdd import given, then, when
from src.training.calibration import (
    calibration_bins,
    prior_correct,
    select_error_analysis,
)


class TestCalibrationBins:
    def test_perfect_predictions_have_zero_error(self):
        with given("two confident negatives and two confident positives"):
            scores = [0.0, 0.0, 1.0, 1.0]
            labels = [0, 0, 1, 1]

        with when("the reliability bins are computed"):
            result = calibration_bins(scores, labels, n_bins=2)

        with then("every non-empty bin is calibrated and the Brier score is zero"):
            assert result["ece"] == 0.0
            assert result["brier"] == 0.0
            assert [row["count"] for row in result["bins"]] == [2, 2]
            assert result["bins"][0]["positive_rate"] == 0.0
            assert result["bins"][1]["positive_rate"] == 1.0
        return

    def test_overconfident_wrong_predictions_have_high_error(self):
        with given("two negative examples scored at 0.9"):
            scores = [0.9, 0.9]
            labels = [0, 0]

        with when("the reliability bins are computed"):
            result = calibration_bins(scores, labels, n_bins=10)

        with then("ECE and Brier reflect the miscalibration"):
            assert 0.89 < result["ece"] < 0.91
            assert 0.80 < result["brier"] < 0.82
            occupied = [row for row in result["bins"] if row["count"]]
            assert len(occupied) == 1
            assert occupied[0]["mean_score"] == 0.9
            assert occupied[0]["positive_rate"] == 0.0
        return

    def test_empty_bins_are_kept_and_counts_sum_to_the_input(self):
        with given("three examples and five bins"):
            scores = [0.1, 0.5, 0.9]
            labels = [0, 1, 0]

        with when("the reliability bins are computed"):
            result = calibration_bins(scores, labels, n_bins=5)

        with then("all bins are returned and the counts add up"):
            assert len(result["bins"]) == 5
            assert sum(row["count"] for row in result["bins"]) == 3
        return


class TestErrorAnalysis:
    def test_selects_false_positives_negatives_and_hardest_examples(self):
        with given("two errors and two near-boundary examples"):
            scores = [0.1, 0.4, 0.6, 0.9]
            labels = [1, 0, 1, 0]
            puzzle_ids = ["a", "b", "c", "d"]

        with when("the error analysis is selected at threshold 0.5"):
            result = select_error_analysis(
                scores, labels, puzzle_ids, threshold=0.5, hard_fraction=0.5
            )

        with then("the union contains the right kind and boolean flags"):
            rows = {row["puzzle_id"]: row for row in result["rows"]}
            assert rows["a"]["is_false_negative"] is True
            assert rows["d"]["is_false_positive"] is True
            assert rows["b"]["is_hardest_10pct"] is True
            assert rows["c"]["is_hardest_10pct"] is True
            assert result["false_negative_count"] == 1
            assert result["false_positive_count"] == 1
            assert result["hard_count"] == 2
        return

    def test_a_hard_example_can_also_be_an_error(self):
        with given("a single false positive closest to the boundary"):
            scores = [0.6]
            labels = [0]
            puzzle_ids = ["a"]

        with when("the analysis uses a 10% hard fraction"):
            result = select_error_analysis(
                scores, labels, puzzle_ids, threshold=0.5, hard_fraction=0.10
            )

        with then("one row carries both flags"):
            assert len(result["rows"]) == 1
            assert result["rows"][0]["is_false_positive"] is True
            assert result["rows"][0]["is_hardest_10pct"] is True
        return


class TestPriorCorrection:
    def test_shifts_a_balanced_score_to_the_target_prevalence(self):
        with given("a balanced model that scores a sample at 0.5"):
            scores = [0.5]

        with when("the target prevalence is one percent"):
            corrected = prior_correct(scores, target_prevalence=0.01)

        with then("the corrected score equals the target prevalence"):
            assert abs(float(corrected[0]) - 0.01) < 1e-12
        return

    def test_is_identity_at_the_training_prior(self):
        with given("raw scores and a target equal to the training prior"):
            scores = [0.1, 0.5, 0.9]

        with when("the correction is applied"):
            corrected = prior_correct(
                scores, target_prevalence=0.5, training_prevalence=0.5
            )

        with then("the scores are unchanged"):
            assert abs(float(corrected[0]) - 0.1) < 1e-12
            assert abs(float(corrected[1]) - 0.5) < 1e-12
            assert abs(float(corrected[2]) - 0.9) < 1e-12
        return

    def test_quantile_bins_keep_every_sample(self):
        with given("skewed scores concentrated near zero"):
            scores = [0.001, 0.002, 0.003, 0.9, 0.95]
            labels = [0, 0, 0, 1, 1]

        with when("quantile bins are computed"):
            result = calibration_bins(scores, labels, n_bins=5, strategy="quantile")

        with then("every sample lands in a bin"):
            assert len(result["bins"]) == 5
            assert sum(row["count"] for row in result["bins"]) == 5
        return
