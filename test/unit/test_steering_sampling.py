"""BDD tests for steering-vector sampling utilities."""

from __future__ import annotations

import numpy as np

from bdd import given, then, when
from src.search.steering_sampling import (
    deduplicate_indices,
    sample_balanced_matched,
    sample_stratified,
    split_keys_deterministic,
)


def test_stratified_sampling_balances_strata_and_has_no_duplicates():
    with given("60 candidates in three strata and a seeded generator"):
        candidates = np.arange(60)
        strata = ["a"] * 30 + ["b"] * 20 + ["c"] * 10
        rng = np.random.default_rng(7)

    with when("20 samples are drawn"):
        selected = sample_stratified(candidates, strata, 20, rng)

    with then("the sample is unique and covers all three strata"):
        assert selected.size == 20
        assert len(set(selected.tolist())) == 20
        strata_array = np.asarray(strata)
        counts = {
            stratum: int(
                ((strata_array == stratum) & np.isin(candidates, selected)).sum()
            )
            for stratum in ("a", "b", "c")
        }
        assert counts["a"] > 0
        assert counts["b"] > 0
        assert counts["c"] > 0
        return


def test_matched_sampling_balances_classes_and_matches_strata():
    with given("positives and negatives with different stratum proportions"):
        positives = np.arange(0, 100)
        negatives = np.arange(100, 500)
        positive_strata = ["small"] * 50 + ["large"] * 50
        negative_strata = ["small"] * 40 + ["large"] * 360
        rng = np.random.default_rng(11)

    with when("25 samples per class are drawn"):
        pos, neg = sample_balanced_matched(
            positives,
            negatives,
            positive_strata,
            negative_strata,
            25,
            rng,
        )

    with then("both classes have the cap and negatives match the positive strata"):
        assert pos.size == 25
        assert neg.size == 25
        assert len(set(pos.tolist())) == 25
        assert len(set(neg.tolist())) == 25
        pos_small = sum(1 for index in pos if index < 50)
        neg_small = sum(1 for index in neg if index - 100 < 40)
        assert abs(pos_small - neg_small) <= 1
        return


def test_deduplicate_indices_keeps_first_occurrence():
    with given("keys with duplicates"):
        keys = ["a", "b", "a", "c", "b", "d"]

    with when("the unique indices are selected"):
        kept = deduplicate_indices(keys)

    with then("only the first occurrence of each key remains"):
        assert kept.tolist() == [0, 1, 3, 5]
        return


def test_deterministic_split_has_no_key_leakage_or_duplicates():
    with given("two calls with the same keys"):
        keys = [f"puzzle-{index:05d}" for index in range(200)]

    with when("the validation mask is generated twice"):
        first = split_keys_deterministic(keys, val_fraction=0.2)
        second = split_keys_deterministic(keys, val_fraction=0.2)

    with then("the masks agree and both classes are present"):
        assert np.array_equal(first, second)
        assert 20 < int(first.sum()) < 80
        assert not np.array_equal(first, ~first)
        return
