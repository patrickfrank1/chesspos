"""BDD tests for the Polyglot opening-book builder."""

from __future__ import annotations

import json

import chess
import chess.polyglot

from bdd import given, then, when
from src.search.opening_book import (
    BookTree,
    build_book_tree,
    build_opening_book,
    write_book_tree,
)
from src.search.opening_book_store import OpeningBookStore


class FakeBook:
    """A deterministic edge source keyed by Polyglot position hash."""

    def __init__(self, edges: dict[int, list[str]]) -> None:
        self.edges_by_hash = edges

    def edges(self, board: chess.Board) -> list[chess.Move]:
        key = int(chess.polyglot.zobrist_hash(board))
        return [chess.Move.from_uci(uci) for uci in self.edges_by_hash.get(key, [])]


def _hash(fen: str | None, moves: list[str]) -> int:
    board = chess.Board(fen) if fen else chess.Board()
    for uci in moves:
        board.push_uci(uci)
    return int(chess.polyglot.zobrist_hash(board))


def test_tree_unions_reachable_nodes_and_codes():
    with given("a code book with 1.e4 e5 and a volume book with 1.d4"):
        start = _hash(None, [])
        after_e4 = _hash(None, ["e2e4"])
        after_e4_e5 = _hash(None, ["e2e4", "e7e5"])
        after_d4 = _hash(None, ["d2d4"])
        code_book = FakeBook({start: ["e2e4"], after_e4: ["e7e5"]})
        volume_book = FakeBook({start: ["d2d4"]})

    with when("the tree is built"):
        tree = build_book_tree({"A00": code_book, "A": volume_book})

    with then("all reached positions and labels are preserved"):
        assert set(tree.positions) == {start, after_e4, after_e4_e5, after_d4}
        assert tree.positions[start][1] == 0
        assert tree.positions[after_e4][1] == 1
        assert tree.positions[after_e4_e5][1] == 2
        assert tree.positions[after_d4][1] == 1
        assert tree.codes[after_e4_e5] == {"A00"}
        assert tree.volumes[after_d4] == {"A"}
        assert tree.hashes == set(tree.positions)
    return


def test_tree_keeps_the_minimum_depth_for_shared_nodes():
    with given("two code books reaching the same position at different depths"):
        start = _hash(None, [])
        after_e4 = _hash(None, ["e2e4"])
        after_e4_e5 = _hash(None, ["e2e4", "e7e5"])
        short = FakeBook({start: ["e2e4"]})
        long = FakeBook({start: ["e2e4"], after_e4: ["e7e5"]})

    with when("the tree is built"):
        tree = build_book_tree({"A00": short, "B00": long})

    with then("the shallowest depth and both codes are kept"):
        assert tree.positions[after_e4][1] == 1
        assert tree.codes[after_e4] == {"A00", "B00"}
        assert tree.positions[after_e4_e5][1] == 2
        assert tree.codes[after_e4_e5] == {"B00"}
    return


def test_empty_book_set_builds_an_empty_tree():
    with given("no book readers"):
        readers: dict = {}

    with when("the tree is built"):
        tree = build_book_tree(readers)

    with then("the tree is empty"):
        assert tree == BookTree(positions={}, codes={}, volumes={})
    return


def test_write_book_tree_maps_codes_to_eco_ids(tmp_path):
    with given("a tree with one code-labelled node"):
        start = _hash(None, [])
        after_e4 = _hash(None, ["e2e4"])
        tree = build_book_tree({"B90": FakeBook({start: ["e2e4"]})})
        store = OpeningBookStore(tmp_path / "db", create=True, overwrite=True)

    with when("the tree is written with a code mapping"):
        stats = write_book_tree(store, tree, code_ids={"B90": 17})

    with then("positions and codes are stored with the mapped id"):
        assert stats.positions == 2
        assert stats.codes == 2
        assert store.count_positions() == 2
        assert store.count_codes() == 2
        assert {code.eco_id for code in store.codes_for(after_e4)} == {17}
        assert store.position_hashes() == {start, after_e4}
    return


def test_write_book_tree_drops_unmapped_codes(tmp_path):
    with given("a tree labelled with a code missing from the dimension"):
        tree = build_book_tree({"Z99": FakeBook({_hash(None, []): ["e2e4"]})})
        store = OpeningBookStore(tmp_path / "db", create=True, overwrite=True)

    with when("the tree is written without a mapping"):
        stats = write_book_tree(store, tree)

    with then("positions are still written but no code rows are invented"):
        assert stats.positions == 2
        assert stats.codes == 0
        assert store.count_codes() == 0
    return


def test_build_from_an_empty_directory_is_a_no_op(tmp_path):
    with given("empty eco and eco_groups directories"):
        (tmp_path / "eco").mkdir()
        (tmp_path / "eco_groups").mkdir()
        store = OpeningBookStore(tmp_path / "db", create=True, overwrite=True)

    with when("the book is built"):
        stats = build_opening_book(tmp_path, store)

    with then("the build reports no books or positions"):
        assert stats.books == 0
        assert stats.positions == 0
        assert stats.hashes == 0
    return


def test_build_opening_book_cli_reports_an_empty_corpus(tmp_path, capsys):
    with given("empty book directories"):
        (tmp_path / "books" / "eco").mkdir(parents=True)
        (tmp_path / "books" / "eco_groups").mkdir(parents=True)

    with when("the build CLI runs in JSON mode"):
        from src.run.build_opening_book import main as build_main

        code = build_main(
            [
                "--books",
                str(tmp_path / "books"),
                "--db",
                str(tmp_path / "db"),
                "--create",
                "--json",
            ]
        )
        payload = json.loads(capsys.readouterr().out)

    with then("the empty stats are printed"):
        assert code == 0
        assert payload["books"] == 0
        assert payload["positions"] == 0
        assert payload["codes"] == 0
    return
