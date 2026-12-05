from __future__ import annotations

import numpy as np
import pytest

from bdd import given, then, when
from src.evaluation.prototype_nn import (
    NeighbourStats,
    ThemeSample,
    bootstrap_ci,
    build_prototype,
    jaccard_similarity,
    neighbour_stats,
    prototype_rank_metrics,
    prototype_stability,
    sample_theme_positives,
    score_prototypes,
    top_k_neighbours,
)


class TestSampleThemePositives:
    def test_sampling_is_distinct_in_bounds_and_reproducible(self):
        with given("twenty positive indices and k=5"):
            indices = np.arange(20, dtype=np.int64)
            k = 5

        with when("the sample is drawn twice with the same seed"):
            first = sample_theme_positives(indices, k, seed=7)
            second = sample_theme_positives(indices, k, seed=7)

        with then("the sample is a reproducible set of distinct in-range indices"):
            assert isinstance(first, ThemeSample)
            assert len(first.indices) == k
            assert first.k_effective == k
            assert first.total_available == len(indices)
            assert len(np.unique(first.indices)) == k
            assert np.all((first.indices >= 0) & (first.indices < len(indices)))
            np.testing.assert_array_equal(first.indices, second.indices)
        return

    def test_k_larger_than_available_uses_every_index(self):
        with given("three positive indices and k=50"):
            indices = np.array([4, 7, 9], dtype=np.int64)

        with when("the sample is drawn"):
            sample = sample_theme_positives(indices, 50, seed=0)

        with then("all positives are used once and k_effective is capped"):
            assert sample.k_effective == 3
            assert sample.total_available == 3
            np.testing.assert_array_equal(sample.indices, indices)
        return

    def test_different_seeds_draw_different_samples(self):
        with given("twenty positive indices and two seeds"):
            indices = np.arange(20, dtype=np.int64)

        with when("the samples are drawn with different seeds"):
            first = sample_theme_positives(indices, 5, seed=1)
            second = sample_theme_positives(indices, 5, seed=2)

        with then("the draws differ"):
            assert not np.array_equal(first.indices, second.indices)
        return

    def test_sampling_never_returns_indices_outside_the_train_pool(self):
        with given("a train pool and a disjoint validation pool"):
            train = np.array([0, 1, 2], dtype=np.int64)
            val = np.array([3, 4], dtype=np.int64)

        with when("a sample is drawn from the train pool"):
            sample = sample_theme_positives(train, 2, seed=0)

        with then("no validation index appears in the prototype sample"):
            assert set(sample.indices.tolist()).isdisjoint(set(val.tolist()))
        return

    def test_zero_k_is_rejected(self):
        with given("a non-empty pool and k=0"):
            indices = np.arange(5, dtype=np.int64)

        with when("the sample is drawn"):
            with pytest.raises(ValueError):
                sample_theme_positives(indices, 0, seed=0)
        return

    def test_empty_pool_is_rejected(self):
        with given("an empty pool"):
            indices = np.array([], dtype=np.int64)

        with when("the sample is drawn"):
            with pytest.raises(ValueError):
                sample_theme_positives(indices, 5, seed=0)
        return

    def test_two_dimensional_pool_is_rejected(self):
        with given("a two-dimensional pool"):
            indices = np.array([[0, 1], [2, 3]], dtype=np.int64)

        with when("the sample is drawn"):
            with pytest.raises(ValueError):
                sample_theme_positives(indices, 2, seed=0)
        return


class TestBuildPrototype:
    def test_mean_prototype_is_the_normalised_mean(self):
        with given("two embeddings and their indices"):
            embeddings = np.array([[3.0, 0.0], [0.0, 4.0]])
            indices = np.array([0, 1], dtype=np.int64)

        with when("the mean prototype is built"):
            prototype = build_prototype(embeddings, indices)

        with then("it is the unit vector along the mean direction"):
            np.testing.assert_allclose(prototype, np.array([0.6, 0.8]), atol=1e-12)
            assert np.linalg.norm(prototype) == pytest.approx(1.0)
        return

    def test_medoid_prototype_selects_the_closest_sample(self):
        with given("three embeddings around a mean direction"):
            embeddings = np.array([[1.0, 0.0], [0.9, 0.1], [0.0, 1.0]])
            indices = np.array([0, 1, 2], dtype=np.int64)

        with when("the medoid prototype is built"):
            prototype = build_prototype(embeddings, indices, method="medoid")

        with then("the middle sample is the closest to the mean"):
            expected = np.array([0.9, 0.1]) / np.linalg.norm([0.9, 0.1])
            np.testing.assert_allclose(prototype, expected, atol=1e-12)
        return

    def test_empty_indices_are_rejected(self):
        with given("embeddings but no selected indices"):
            embeddings = np.array([[1.0, 0.0], [0.0, 1.0]])
            indices = np.array([], dtype=np.int64)

        with when("the prototype is built"):
            with pytest.raises(ValueError):
                build_prototype(embeddings, indices)
        return

    def test_unknown_method_is_rejected(self):
        with given("a valid sample and an unknown prototype method"):
            embeddings = np.array([[1.0, 0.0], [0.0, 1.0]])
            indices = np.array([0, 1], dtype=np.int64)

        with when("the prototype is built"):
            with pytest.raises(ValueError):
                build_prototype(embeddings, indices, method="median")
        return


class TestScorePrototypes:
    def test_cosine_scores_match_orthogonal_prototypes(self):
        with given("two orthogonal embeddings and prototypes"):
            embeddings = np.array([[3.0, 0.0], [0.0, 2.0]])
            prototypes = np.array([[1.0, 0.0], [0.0, 1.0]])

        with when("the prototypes are scored"):
            scores = score_prototypes(embeddings, prototypes)

        with then("each embedding matches only its own prototype"):
            np.testing.assert_allclose(
                scores, np.array([[1.0, 0.0], [0.0, 1.0]]), atol=1e-12
            )
        return

    def test_scores_are_scale_invariant(self):
        with given("scaled embeddings and prototypes"):
            embeddings = np.array([[5.0, 0.0]])
            prototypes = np.array([[100.0, 0.0]])

        with when("the prototype is scored"):
            scores = score_prototypes(embeddings, prototypes)

        with then("cosine ignores the magnitudes"):
            assert scores[0, 0] == pytest.approx(1.0)
        return

    def test_zero_embedding_has_zero_similarity(self):
        with given("a zero embedding and a unit prototype"):
            embeddings = np.zeros((1, 2))
            prototypes = np.array([[1.0, 0.0]])

        with when("the prototype is scored"):
            scores = score_prototypes(embeddings, prototypes)

        with then("the cosine similarity is zero rather than NaN"):
            assert scores[0, 0] == pytest.approx(0.0)
        return

    def test_score_shape_is_embeddings_by_prototypes(self):
        with given("three embeddings and two prototypes"):
            embeddings = np.eye(3, 2)
            prototypes = np.eye(2)

        with when("the prototypes are scored"):
            scores = score_prototypes(embeddings, prototypes)

        with then(
            "the score matrix has one row per embedding and one column per prototype"
        ):
            assert scores.shape == (3, 2)
        return


class TestTopKNeighbours:
    def test_neighbours_are_returned_by_descending_cosine(self):
        with given("a query and four candidate embeddings"):
            embeddings = np.array([[1.0, 0.0], [0.9, 0.1], [0.8, 0.2], [0.0, 1.0]])
            query = np.array([1.0, 0.0])

        with when("the two nearest neighbours are requested"):
            neighbours = top_k_neighbours(embeddings, query, 2)

        with then("the closest two indices are returned"):
            np.testing.assert_array_equal(neighbours, np.array([0, 1]))
        return

    def test_excluded_indices_are_not_returned(self):
        with given("the same candidates and an exclusion of the closest one"):
            embeddings = np.array([[1.0, 0.0], [0.9, 0.1], [0.8, 0.2], [0.0, 1.0]])
            query = np.array([1.0, 0.0])

        with when("the two nearest neighbours are requested with exclusion"):
            neighbours = top_k_neighbours(
                embeddings, query, 2, exclude=np.array([0], dtype=np.int64)
            )

        with then("the next two candidates are returned"):
            np.testing.assert_array_equal(neighbours, np.array([1, 2]))
        return

    def test_requesting_more_neighbours_than_available_raises(self):
        with given("four candidates, one excluded and k=4"):
            embeddings = np.array([[1.0, 0.0], [0.9, 0.1], [0.8, 0.2], [0.0, 1.0]])
            query = np.array([1.0, 0.0])

        with when("the neighbours are requested"):
            with pytest.raises(ValueError):
                top_k_neighbours(
                    embeddings, query, 4, exclude=np.array([0], dtype=np.int64)
                )
        return

    def test_non_positive_k_is_rejected(self):
        with given("a valid query and k=0"):
            embeddings = np.array([[1.0, 0.0], [0.0, 1.0]])
            query = np.array([1.0, 0.0])

        with when("the neighbours are requested"):
            with pytest.raises(ValueError):
                top_k_neighbours(embeddings, query, 0)
        return


class TestNeighbourStats:
    def test_precision_lift_purity_and_jaccard_match_hand_calculation(self):
        with given("six pool items, four neighbours and a theme-zero query"):
            labels = np.array(
                [
                    [1, 0, 0],
                    [1, 1, 0],
                    [0, 0, 1],
                    [0, 1, 0],
                    [0, 0, 0],
                    [1, 0, 0],
                ],
                dtype=np.int8,
            )
            neighbours = np.array([0, 1, 2, 3], dtype=np.int64)
            query_labels = np.array([1, 0, 0], dtype=np.int8)
            theme_index = 0

        with when("the neighbour stats are computed"):
            stats = neighbour_stats(labels, neighbours, query_labels, theme_index)

        with then("the hand-calculated values match"):
            assert isinstance(stats, NeighbourStats)
            assert stats.precision_at_k == pytest.approx(0.5)
            assert stats.lift == pytest.approx(1.0)
            assert stats.purity == pytest.approx(0.5)
            assert stats.jaccard == pytest.approx(0.375)
        return

    def test_zero_prevalence_gives_zero_lift(self):
        with given("a pool without the queried theme"):
            labels = np.zeros((3, 2), dtype=np.int8)
            neighbours = np.array([0, 1], dtype=np.int64)
            query_labels = np.array([1, 0], dtype=np.int8)

        with when("the neighbour stats are computed"):
            stats = neighbour_stats(labels, neighbours, query_labels, 0)

        with then("precision and lift are zero"):
            assert stats.precision_at_k == 0.0
            assert stats.lift == 0.0
        return


class TestJaccardSimilarity:
    def test_partial_overlap_is_intersection_over_union(self):
        with given("two overlapping theme sets"):
            left = np.array([1, 0, 1], dtype=np.int8)
            right = np.array([1, 1, 1], dtype=np.int8)

        with when("the Jaccard similarity is computed"):
            value = jaccard_similarity(left, right)

        with then("the intersection over union is returned"):
            assert value == pytest.approx(2 / 3)
        return

    def test_identical_and_disjoint_sets(self):
        with given("an identical pair and a disjoint pair"):
            identical = np.array([1, 0, 1], dtype=np.int8)
            disjoint_left = np.array([0, 0, 1], dtype=np.int8)
            disjoint_right = np.array([1, 1, 0], dtype=np.int8)

        with when("the Jaccard similarities are computed"):
            same = jaccard_similarity(identical, identical)
            different = jaccard_similarity(disjoint_left, disjoint_right)

        with then("identical sets score one and disjoint sets score zero"):
            assert same == pytest.approx(1.0)
            assert different == pytest.approx(0.0)
        return

    def test_two_empty_sets_score_zero(self):
        with given("two empty theme sets"):
            left = np.zeros(3, dtype=np.int8)
            right = np.zeros(3, dtype=np.int8)

        with when("the Jaccard similarity is computed"):
            value = jaccard_similarity(left, right)

        with then("the empty-union case is defined as zero"):
            assert value == pytest.approx(0.0)
        return


class TestBootstrapCi:
    def test_ci_brackets_the_mean_and_is_reproducible(self):
        with given("four binary values"):
            values = np.array([0.0, 0.0, 1.0, 1.0])

        with when("the bootstrap CI is computed twice with the same seed"):
            first = bootstrap_ci(values, n_bootstrap=2000, seed=11)
            second = bootstrap_ci(values, n_bootstrap=2000, seed=11)

        with then("the interval brackets the mean and is deterministic"):
            assert first == second
            assert first[0] <= 0.5 <= first[1]
            assert 0.0 <= first[0] <= first[1] <= 1.0
        return

    def test_empty_values_are_rejected(self):
        with given("an empty sample"):
            values = np.array([], dtype=np.float64)

        with when("the bootstrap CI is computed"):
            with pytest.raises(ValueError):
                bootstrap_ci(values)
        return


class TestPrototypeStability:
    def test_identical_neighbour_sets_are_perfectly_stable(self):
        with given("three identical top-k neighbour sets"):
            sets = [
                np.array([0, 1, 2]),
                np.array([0, 1, 2]),
                np.array([0, 1, 2]),
            ]

        with when("the stability is computed"):
            value = prototype_stability(sets)

        with then("the mean pairwise Jaccard is one"):
            assert value == pytest.approx(1.0)
        return

    def test_disjoint_neighbour_sets_are_unstable(self):
        with given("two disjoint top-k neighbour sets"):
            sets = [np.array([0, 1]), np.array([2, 3])]

        with when("the stability is computed"):
            value = prototype_stability(sets)

        with then("the mean pairwise Jaccard is zero"):
            assert value == pytest.approx(0.0)
        return

    def test_partial_overlap_uses_mean_pairwise_jaccard(self):
        with given("two neighbour sets that share one of three items"):
            sets = [np.array([0, 1]), np.array([1, 2])]

        with when("the stability is computed"):
            value = prototype_stability(sets)

        with then("the mean pairwise Jaccard is one third"):
            assert value == pytest.approx(1 / 3)
        return

    def test_fewer_than_two_sets_is_rejected(self):
        with given("a single neighbour set"):
            sets = [np.array([0, 1])]

        with when("the stability is computed"):
            with pytest.raises(ValueError):
                prototype_stability(sets)
        return


class TestPrototypeRankMetrics:
    def test_rank_metrics_match_hand_calculation(self):
        with given("three single-label queries and three prototypes"):
            scores = np.array(
                [
                    [0.9, 0.1, 0.0],
                    [0.1, 0.9, 0.0],
                    [0.8, 0.2, 0.1],
                ]
            )
            labels = np.array([[1, 0, 0], [0, 1, 0], [0, 1, 0]], dtype=np.int8)

        with when("the rank metrics are computed"):
            metrics = prototype_rank_metrics(scores, labels)

        with then("the true themes are ranked first in two of three queries"):
            assert metrics["n_queries"] == 3
            assert metrics["n_pairs"] == 3
            assert metrics["top1_match"] == pytest.approx(2 / 3)
            assert metrics["median_rank"] == pytest.approx(1.0)
            assert metrics["mean_rank"] == pytest.approx(4 / 3)
        return

    def test_multi_label_query_counts_each_true_theme(self):
        with given("one query carrying two themes"):
            scores = np.array([[0.9, 0.8, 0.1]])
            labels = np.array([[1, 1, 0]], dtype=np.int8)

        with when("the rank metrics are computed"):
            metrics = prototype_rank_metrics(scores, labels)

        with then("top-1 is a query-level hit and ranks cover both true themes"):
            assert metrics["n_queries"] == 1
            assert metrics["n_pairs"] == 2
            assert metrics["top1_match"] == pytest.approx(1.0)
            assert metrics["median_rank"] == pytest.approx(1.5)
            assert metrics["mean_rank"] == pytest.approx(1.5)
        return

    def test_tied_scores_use_average_rank(self):
        with given("a query whose first two prototypes are tied"):
            scores = np.array([[0.5, 0.5, 0.0]])
            labels = np.array([[1, 0, 0]], dtype=np.int8)

        with when("the rank metrics are computed"):
            metrics = prototype_rank_metrics(scores, labels)

        with then("the tied true prototype receives the average rank"):
            assert metrics["mean_rank"] == pytest.approx(1.5)
            assert metrics["median_rank"] == pytest.approx(1.5)
        return
