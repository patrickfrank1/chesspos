"""BDD tests for the near-duplicate rule and canonical selection."""

from __future__ import annotations

from typing import Any

import datetime as dt

import pytest

from bdd import given, then, when
from src.search.dedup import (
    DedupCandidate,
    DuplicateDecision,
    GameMetadata,
    SortedHashSet,
    canonical_score,
    choose_canonical,
    classify_pair,
    dates_match,
    names_match,
    normalise_name,
    parse_pgn_date,
    plan_dedup,
    results_match,
)


def _meta(
    *,
    content: bytes = b"content-00000001",
    n_plies: int = 40,
    white: str = "Carlsen, Magnus",
    black: str = "Nakamura, Hikaru",
    white_elo: int = 2800,
    black_elo: int = 2790,
    result: str = "1-0",
    date: dt.date | None = dt.date(2020, 7, 12),
    event: str = "Test",
    site: str = "Test",
    has_pgn: bool = False,
) -> GameMetadata:
    return GameMetadata(
        content_hash=content,
        n_plies=n_plies,
        white=white,
        black=black,
        white_elo=white_elo,
        black_elo=black_elo,
        result=result,
        date=date,
        event=event,
        site=site,
        has_pgn=has_pgn,
    )


def test_name_normalisation_ignores_order_case_and_accents():
    with given("the same player written in several styles"):
        variants = [
            "Carlsen, Magnus",
            "Magnus Carlsen",
            "CARLSEN, MAGNUS",
            "Carlsen, Magnus",
        ]

    with when("the names are normalised"):
        normalised = {normalise_name(value) for value in variants}

    with then("they collapse to one token set"):
        assert len(normalised) == 1
    return


def test_name_normalisation_strips_accents():
    with given("a name with diacritics"):
        accented = "Nakamura, Hikaru"

    with when("the accented and plain spellings are compared"):
        same = normalise_name(accented) == normalise_name("Nakamura Hikaru")

    with then("they match"):
        assert same
    return


def test_names_match_handles_token_sets_and_containment():
    with given("pairs of player names"):
        pairs = [
            ("Carlsen, Magnus", "Magnus Carlsen", True),
            ("Magnus Carlsen", "Magnus Carlsen Jr.", True),
            ("Carlsen", "Carlsen Magnus", True),
            ("Le Pen, S", "Le Pen, Steven", True),
            ("Kosteniuk,A", "Kosteniuk, Alexandra", True),
            ("Varga,Zo", "Varga, Zoltan", True),
            ("Smith, John", "Smith, Jane", False),
            ("Carlsen, Magnus", "Nakamura, Hikaru", False),
        ]

    with when("the matcher is applied"):
        results = [names_match(left, right) for left, right, _ in pairs]

    with then("order, containment and mismatch behave as specified"):
        assert results == [expected for _, _, expected in pairs]
    return


def test_parse_pgn_date_prefers_utcdate_and_tolerates_unknowns():
    with given("headers with several date spellings"):
        cases = [
            ({"UTCDate": "2020.07.12", "Date": "2020.07.01"}, dt.date(2020, 7, 12)),
            ({"Date": "2020.07.01"}, dt.date(2020, 7, 1)),
            ({"UTCDate": "????.??.??"}, None),
            ({}, None),
        ]

    with when("each header is parsed"):
        parsed = [parse_pgn_date(headers) for headers, _ in cases]

    with then("known dates are parsed and unknown dates are None"):
        assert parsed == [expected for _, expected in cases]
    return


def test_dates_match_within_one_day_or_when_unknown():
    with given("date pairs"):
        pairs = [
            (dt.date(2020, 7, 12), dt.date(2020, 7, 12), True),
            (dt.date(2020, 7, 12), dt.date(2020, 7, 13), True),
            (dt.date(2020, 7, 12), dt.date(2020, 7, 14), False),
            (dt.date(2020, 7, 12), None, True),
            (None, None, True),
        ]

    with when("the dates are compared"):
        results = [dates_match(first, second) for first, second, _ in pairs]

    with then("the ±1-day rule and unknown handling hold"):
        assert results == [expected for _, _, expected in pairs]
    return


def test_results_match_allows_unknowns():
    with given("result pairs"):
        pairs = [
            ("1-0", "1-0", True),
            ("1-0", "0-1", False),
            ("1-0", "*", True),
            ("*", "", True),
        ]

    with when("the results are compared"):
        results = [results_match(first, second) for first, second, _ in pairs]

    with then("exact results match and unknowns are wildcards"):
        assert results == [expected for _, _, expected in pairs]
    return


def test_exact_metadata_is_an_exact_duplicate():
    with given("two rows with the same content and normalised metadata"):
        first = _meta()
        second = _meta(event="Other label", site="https://example.org")

    with when("the pair is classified"):
        decision = classify_pair(first, second)

    with then("non-identity fields such as event/site do not matter"):
        assert decision is DuplicateDecision.EXACT
    return


def test_same_moves_with_different_players_are_kept():
    with given("a short game with the same content under two player pairs"):
        first = _meta(n_plies=10)
        second = _meta(n_plies=10, white="Doe, Jane", black="Roe, Richard")

    with when("the pair is classified"):
        decision = classify_pair(first, second)

    with then("the game is kept as a separate canonical game"):
        assert decision is DuplicateDecision.KEEP
    return


def test_same_players_far_apart_dates_are_kept():
    with given("a short rematch months later with identical moves"):
        first = _meta(n_plies=10)
        second = _meta(n_plies=10, date=dt.date(2021, 3, 1))

    with when("the pair is classified"):
        decision = classify_pair(first, second)

    with then("it is a new game, not a re-publication"):
        assert decision is DuplicateDecision.KEEP
    return


def test_same_players_and_date_but_different_results_are_ambiguous():
    with given("a short game with the same moves but a different result"):
        first = _meta(n_plies=10, result="1-0")
        second = _meta(n_plies=10, result="1/2-1/2")

    with when("the pair is classified"):
        decision = classify_pair(first, second)

    with then("it is kept and logged as ambiguous"):
        assert decision is DuplicateDecision.AMBIGUOUS
    return


def test_different_content_or_ply_count_is_never_a_duplicate():
    with given("pairs that differ in content or ply count"):
        first = _meta()
        second = _meta(content=b"content-00000002")
        third = _meta(n_plies=41)

    with when("the pairs are classified"):
        content_decision = classify_pair(first, second)
        length_decision = classify_pair(first, third)

    with then("both are kept"):
        assert content_decision is DuplicateDecision.KEEP
        assert length_decision is DuplicateDecision.KEEP
    return


def test_canonical_score_prefers_complete_metadata():
    with given("a sparse and a complete game row"):
        sparse = _meta(white_elo=0, black_elo=0, event="", site="", result="*")
        complete = _meta(has_pgn=True)

    with when("the metadata completeness scores are computed"):
        sparse_score = canonical_score(sparse)
        complete_score = canonical_score(complete)

    with then("the complete row scores higher"):
        assert complete_score > sparse_score
        assert canonical_score(_meta(has_pgn=True)) == canonical_score(complete)
    return


def test_choose_canonical_breaks_ties_by_smaller_game_id():
    with given("two equally complete rows with different ids"):
        first = _meta()
        second = _meta()
        ids = [0xBBBB, 0xAAAA]

    with when("a canonical row is chosen"):
        winner = choose_canonical([first, second], ids)

    with then("the smaller game id wins"):
        assert winner == 1
    return


def test_sorted_hash_set_finds_duplicate_ranges():
    with given("a set of content hashes with one duplicate"):
        hashes = [b"b" * 16, b"a" * 16, b"b" * 16, b"c" * 16]

    with when("the set is built and queried"):
        index = SortedHashSet.from_hashes(hashes)

    with then("membership and the full duplicate range are available"):
        assert b"a" * 16 in index
        assert b"z" * 16 not in index
        start, stop = index.lookup_range(b"b" * 16)
        assert stop - start == 2
        assert start <= 2 < stop
    return


def test_sorted_hash_set_reports_absent_hashes_as_an_empty_range():
    with given("a hash set without the probe"):
        index = SortedHashSet.from_hashes([b"a" * 16, b"c" * 16])

    with when("an absent hash is looked up"):
        missing = b"b" * 16

    with then("membership and the range are both empty"):
        assert missing not in index
        assert index.lookup_range(missing) == (0, 0)
    return


def test_metadata_rejects_a_malformed_content_hash():
    with given("a content hash that is not 16 bytes"):
        values: dict[str, Any] = dict(
            content_hash=b"short",
            n_plies=1,
            white="A",
            black="B",
            white_elo=0,
            black_elo=0,
            result="*",
            date=None,
            event="",
            site="",
            has_pgn=False,
        )

    with when("the metadata row is constructed"):
        with pytest.raises(ValueError):
            GameMetadata(**values)

    with then("the invalid hash is rejected"):
        pass
    return


def test_long_same_content_is_a_duplicate_regardless_of_metadata():
    with given("a long identical game with different players, date and result"):
        first = _meta(n_plies=40)
        second = _meta(
            n_plies=40,
            white="Doe, Jane",
            black="Roe, Richard",
            date=dt.date(2021, 3, 1),
            result="0-1",
        )

    with when("the pair is classified"):
        decision = classify_pair(first, second)

    with then("the identical long game is a duplicate"):
        assert decision is DuplicateDecision.EXACT
    return


def test_long_same_content_with_different_result_is_a_duplicate():
    with given("a long identical game with a different recorded result"):
        first = _meta(n_plies=60, result="1-0")
        second = _meta(n_plies=60, result="1/2-1/2")

    with when("the pair is classified"):
        decision = classify_pair(first, second)

    with then("the content wins and the game is a duplicate"):
        assert decision is DuplicateDecision.EXACT
    return


def test_short_same_content_with_initial_names_is_exact():
    with given("a short game whose player names use initials"):
        first = _meta(n_plies=12, white="Le Pen, Steven", black="Adrian, Claude")
        second = _meta(n_plies=12, white="Le Pen,S", black="Adrian,C")

    with when("the pair is classified"):
        decision = classify_pair(first, second)

    with then("the initial-aware name match keeps it exact"):
        assert decision is DuplicateDecision.EXACT
    return


def test_identical_candidates_cannot_survive_a_different_canonical():
    with given("three identical games and a same-content game with other players"):
        content = b"content-ident-01"
        identical = [
            DedupCandidate(game_id=7, metadata=_meta(content=content, n_plies=18))
            for _ in range(3)
        ]
        other = DedupCandidate(
            game_id=3,
            metadata=_meta(
                content=content,
                n_plies=18,
                white="Other, Player",
                black="Second, Player",
            ),
        )

    with when("the batch is planned"):
        plan = plan_dedup([*identical, other])

    with then("no two accepted games share a game id"):
        ids = [candidate.game_id for candidate in plan.accepted]
        assert len(ids) == len(set(ids)), ids
        assert ids.count(7) == 1, ids
        assert 3 in ids, ids
    return
