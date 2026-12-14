"""BDD tests for the dedup projection and alias stores."""

from __future__ import annotations

import datetime as dt

from bdd import given, then, when
from src.search.dedup_store import DedupStore
from src.search.schema import GameAliasRow, GameContentRow


def _content(
    canonical_game_id: int,
    *,
    content_hash: bytes = b"\x01" * 16,
    n_variants: int = 1,
    n_plies: int = 40,
    last_seen: dt.date = dt.date(2026, 12, 9),
) -> GameContentRow:
    return GameContentRow(
        content_hash=content_hash,
        canonical_game_id=canonical_game_id,
        n_variants=n_variants,
        n_plies=n_plies,
        first_seen=dt.date(2026, 12, 9),
        last_seen=last_seen,
    )


def _alias(
    alias_game_id: int,
    canonical_game_id: int,
    *,
    content_hash: bytes = b"\x01" * 16,
    reason: int = 1,
) -> GameAliasRow:
    return GameAliasRow(
        alias_game_id=alias_game_id,
        canonical_game_id=canonical_game_id,
        content_hash=content_hash,
        source="data/raw/test.pgn",
        reason=reason,
        ingested_at=dt.date(2026, 12, 9),
    )


def test_content_rows_are_upserted_by_canonical_game(tmp_path):
    with given("a canonical game already recorded"):
        store = DedupStore(tmp_path / "db", create=True, overwrite=True)
        store.add_content([_content(7)])

    with when("a better metadata variant is recorded for the same game"):
        store.add_content([_content(7, n_variants=2, last_seen=dt.date(2026, 12, 10))])

    with then("the row is updated, not duplicated"):
        assert store.count_content() == 1
        rows = store.canonical_games(b"\x01" * 16)
        assert len(rows) == 1
        assert rows[0].n_variants == 2
        assert rows[0].last_seen == dt.date(2026, 12, 10)
    return


def test_one_content_hash_can_have_several_canonical_games(tmp_path):
    with given("two canonical games sharing the same moves"):
        store = DedupStore(tmp_path / "db", create=True, overwrite=True)
        store.add_content([_content(7), _content(8)])

    with when("the content hash is looked up"):
        rows = store.canonical_games(b"\x01" * 16)

    with then("both canonical games are returned"):
        assert {row.canonical_game_id for row in rows} == {7, 8}
        start, stop = store.content_set().lookup_range(b"\x01" * 16)
        assert stop - start == 2
    return


def test_aliases_resolve_to_the_canonical_game(tmp_path):
    with given("an alias table with an exact and a near duplicate"):
        store = DedupStore(tmp_path / "db", create=True, overwrite=True)
        store.add_alias([_alias(8, 7, reason=0), _alias(9, 7, reason=1)])

    with when("the ids are resolved"):
        resolved = store.resolve_ids([7, 8, 9, 99])

    with then("aliases map to the canonical id and live ids are unchanged"):
        assert resolved == {7: 7, 8: 7, 9: 7, 99: 99}
        assert store.resolve_alias(8) == 7
        assert store.resolve_alias(7) == 7
        assert store.count_aliases() == 2
    return


def test_alias_upsert_replaces_the_target(tmp_path):
    with given("an existing alias"):
        store = DedupStore(tmp_path / "db", create=True, overwrite=True)
        store.add_alias([_alias(8, 7)])

    with when("the alias is re-pointed at another canonical game"):
        store.add_alias([_alias(8, 10)])
        resolved = store.resolve_alias(8)

    with then("the new target wins"):
        assert resolved == 10
        assert store.count_aliases() == 1
    return


def test_content_set_is_empty_for_an_empty_store(tmp_path):
    with given("an empty dedup store"):
        store = DedupStore(tmp_path / "db", create=True, overwrite=True)

    with when("the content set is loaded"):
        hashes = store.content_set()

    with then("it has no members"):
        assert len(hashes) == 0
        assert b"\x00" * 16 not in hashes
    return


def test_content_rows_for_hashes_returns_only_requested_rows(tmp_path):
    with given("two canonical games with different content hashes"):
        store = DedupStore(tmp_path / "db", create=True, overwrite=True)
        store.add_content(
            [
                _content(7, content_hash=b"\x01" * 16),
                _content(8, content_hash=b"\x02" * 16),
            ]
        )

    with when("a mixed batch of present and absent hashes is queried"):
        rows = store.content_rows_for_hashes({b"\x01" * 16, b"\x03" * 16})

    with then("only the present canonical row is returned"):
        assert [row.canonical_game_id for row in rows] == [7]
    return
