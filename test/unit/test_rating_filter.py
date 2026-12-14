"""BDD tests for the inclusive rating eligibility policy."""

from __future__ import annotations

import duckdb

from bdd import given, then, when
from src.search.rating_filter import RatingFilter, ineligible_rating_predicate


def test_rating_filter_keeps_inclusive_boundary_ratings():
    with given("the inclusive 1800/2000 policy"):
        policy = RatingFilter()

    with when("games at and around the thresholds are checked"):
        accepted = {
            pair: policy.accepts(*pair)
            for pair in [
                (2000, 1800),
                (1800, 2000),
                (2000, 2000),
                (2500, 1800),
                (1800, 2500),
                (1999, 1999),
                (2500, 1799),
                (1799, 2500),
                (0, 0),
                (0, 2500),
            ]
        }

    with then("only games with both >=1800 and at least one >=2000 pass"):
        assert accepted[(2000, 1800)] is True
        assert accepted[(1800, 2000)] is True
        assert accepted[(2000, 2000)] is True
        assert accepted[(2500, 1800)] is True
        assert accepted[(1800, 2500)] is True
        assert accepted[(1999, 1999)] is False
        assert accepted[(2500, 1799)] is False
        assert accepted[(1799, 2500)] is False
        assert accepted[(0, 0)] is False
        assert accepted[(0, 2500)] is False
    return


def test_ineligible_predicate_matches_the_negation_of_the_policy():
    with given("a table of rating pairs and the SQL deletion predicate"):
        rows = [
            (2000, 1800),
            (1800, 2000),
            (1999, 1999),
            (2500, 1799),
            (1799, 2500),
            (0, 2500),
        ]
        predicate = ineligible_rating_predicate()
        policy = RatingFilter()

    with when("the predicate selects rows with DuckDB"):
        connection = duckdb.connect()
        query = (
            "SELECT white_elo, black_elo FROM (VALUES "
            + ", ".join(f"({w}, {b})" for w, b in rows)
            + f") AS t(white_elo, black_elo) WHERE {predicate}"
        )
        selected = {
            (int(white), int(black))
            for white, black in connection.execute(query).fetchall()
        }
        connection.close()

    with then("exactly the games rejected by the policy are selected"):
        expected = {pair for pair in rows if not policy.accepts(*pair)}
        assert selected == expected
    return
