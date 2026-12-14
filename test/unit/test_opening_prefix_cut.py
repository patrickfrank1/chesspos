"""BDD tests for the opening-prefix cut (D15)."""

from __future__ import annotations

from bdd import given, then, when
from src.search.opening_cut import OpeningCut, compute_opening_cut, initial_book_prefix


def test_initial_prefix_counts_only_leading_book_nodes():
    with given("a sequence that leaves the book and returns to it"):
        hashes = [10, 11, 12, 10, 13]
        book = {10, 11, 13}

    with when("the initial contiguous prefix is counted"):
        prefix = initial_book_prefix(hashes, book)

    with then("the prefix stops at the first non-book ply"):
        assert prefix == 2
    return


def test_game_entirely_in_book_keeps_everything_in_the_opening_tables():
    with given("a game whose every position is a book node"):
        hashes = [10, 11, 12]
        book = {10, 11, 12}

    with when("the cut is computed"):
        cut = compute_opening_cut(hashes, book)

    with then("no positions are written to the ANN table"):
        assert cut == OpeningCut(
            book_end_ply=3,
            retained_plies=(),
            occurrence_plies=(1, 2, 3),
        )
    return


def test_no_book_match_keeps_all_positions():
    with given("a game whose first ply is not in the book"):
        hashes = [20, 11, 12]
        book = {11, 12}

    with when("the cut is computed"):
        cut = compute_opening_cut(hashes, book)

    with then("the whole game is retained with absolute plies"):
        assert cut.book_end_ply == 0
        assert cut.retained_plies == (1, 2, 3)
        assert cut.occurrence_plies == ()
    return


def test_transposition_back_into_book_does_not_extend_the_prefix():
    with given("a book prefix, a non-book ply, then another book node"):
        hashes = [10, 11, 99, 12, 13]
        book = {10, 11, 12, 13}

    with when("the cut is computed"):
        cut = compute_opening_cut(hashes, book)

    with then("only the initial prefix is cut and the tail is retained"):
        assert cut.book_end_ply == 2
        assert cut.retained_plies == (3, 4, 5)
        assert cut.occurrence_plies == (1, 2)
    return


def test_retained_plies_keep_their_absolute_numbering():
    with given("a game cut at ply 14"):
        hashes = list(range(100, 120))
        book = set(hashes[:14])

    with when("the cut is computed"):
        cut = compute_opening_cut(hashes, book)

    with then("indexing starts at ply 15, not ply 1"):
        assert cut.book_end_ply == 14
        assert cut.retained_plies[0] == 15
        assert cut.retained_plies[-1] == 20
    return


def test_empty_game_is_an_empty_cut():
    with given("a game with no positions"):
        hashes: list[int] = []

    with when("the cut is computed"):
        cut = compute_opening_cut(hashes, {1, 2, 3})

    with then("nothing is retained and nothing is an occurrence"):
        assert cut.book_end_ply == 0
        assert cut.retained_plies == ()
        assert cut.occurrence_plies == ()
    return


def test_occurrences_can_be_skipped():
    with given("a book prefix and occurrence collection disabled"):
        hashes = [10, 11, 12]

    with when("the cut is computed without occurrences"):
        cut = compute_opening_cut(hashes, {10, 11, 12}, keep_occurrences=False)

    with then("the cut is unchanged but no occurrence rows are returned"):
        assert cut.book_end_ply == 3
        assert cut.retained_plies == ()
        assert cut.occurrence_plies == ()
    return
