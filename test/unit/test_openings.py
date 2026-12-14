"""BDD tests for ECO header parsing and Polyglot-book derivation."""

from __future__ import annotations

import io

import chess
import chess.pgn
import chess.polyglot

from bdd import given, then, when
from src.search.openings import (
    EcoHeader,
    PolyglotBookIndex,
    derive_eco,
    map_eco_to_id,
    parse_eco_header,
)

_STANDARD_FEN = chess.STARTING_FEN


def _game(moves: str, *, fen: str | None = None, **headers: str) -> chess.pgn.Game:
    values = {
        "Event": "Test",
        "Site": "Test",
        "Date": "2026.12.09",
        "Round": "1",
        "White": "Alice",
        "Black": "Bob",
        "Result": "1-0",
    }
    values.update(headers)
    if fen:
        values["FEN"] = fen
        values["SetUp"] = "1"
    header_block = "\n".join(f'[{key} "{value}"]' for key, value in values.items())
    game = chess.pgn.read_game(io.StringIO(f"{header_block}\n\n{moves}\n"))
    assert game is not None
    return game


def _position_hash(fen: str | None, moves: list[str]) -> int:
    board = chess.Board(fen) if fen else chess.Board()
    for uci in moves:
        board.push(chess.Move.from_uci(uci))
    return chess.polyglot.zobrist_hash(board)


def test_eco_header_is_parsed_with_name_and_variation():
    with given("a PGN with ECO, Opening and Variation headers"):
        game = _game(
            "1. e4 c5",
            ECO="B90",
            Opening="Sicilian Defense",
            Variation="Najdorf Variation",
        )

    with when("the headers are parsed"):
        header = parse_eco_header(game.headers)

    with then("all three values are returned"):
        assert header == EcoHeader(
            eco="B90",
            name="Sicilian Defense",
            variation="Najdorf Variation",
        )
    return


def test_missing_eco_header_returns_none():
    with given("a game without ECO headers"):
        game = _game("1. e4 e5")

    with when("the header is parsed"):
        header = parse_eco_header(game.headers)

    with then("no ECO header is reported"):
        assert header is None
    return


def test_partial_eco_header_only_needs_the_code():
    with given("a game with only an ECO code"):
        game = _game("1. e4 e5", ECO="C20")

    with when("the header is parsed"):
        header = parse_eco_header(game.headers)

    with then("name and variation default to empty strings"):
        assert header == EcoHeader(eco="C20", name="", variation="")
    return


def test_derivation_keeps_the_deepest_book_match():
    with given("a book where ply 1 and ply 3 are labelled"):
        book = PolyglotBookIndex.from_mapping(
            {
                _position_hash(None, ["e2e4"]): {"B00"},
                _position_hash(None, ["e2e4", "e7e5", "g1f3"]): {"C40"},
            },
            {},
        )
        game = _game("1. e4 e5 2. Nf3 Nc6 3. Bb5")

    with when("the game's ECO is derived"):
        derived = derive_eco(game, book)

    with then("the deepest matched node wins"):
        assert derived.code == "C40"
        assert derived.codes == ("C40",)
        assert derived.depth == 3
        assert derived.in_book is True
    return


def test_derivation_handles_transpositions():
    with given("a book node keyed by a transposed position"):
        key = _position_hash(None, ["d2d4", "g8f6", "c2c4"])
        book = PolyglotBookIndex.from_mapping({key: {"A50"}}, {})
        first = _game("1. d4 Nf6 2. c4 g6")
        second = _game("1. c4 Nf6 2. d4 g6")

    with when("both move orders are derived"):
        first_derived = derive_eco(first, book)
        second_derived = derive_eco(second, book)

    with then("the position hash, not the move string, decides"):
        assert first_derived.code == "A50"
        assert second_derived.code == "A50"
        assert first_derived.depth == second_derived.depth == 3
    return


def test_out_of_book_game_reports_no_match():
    with given("a game whose first move is not in the book"):
        book = PolyglotBookIndex.from_mapping({}, {})
        game = _game("1. h4 g5")

    with when("the game's ECO is derived"):
        derived = derive_eco(game, book)

    with then("the result is explicitly out of book"):
        assert derived.in_book is False
        assert derived.depth == 0
        assert derived.code == ""
        assert derived.codes == ()
    return


def test_derivation_starts_from_a_non_standard_fen():
    with given("a game that starts from a supplied FEN"):
        fen = "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1"
        key = _position_hash(fen, ["d2d4"])
        book = PolyglotBookIndex.from_mapping({key: {"D00"}}, {})
        game = _game("1. d4 d5", fen=fen)

    with when("the game's ECO is derived"):
        derived = derive_eco(game, book)

    with then("the supplied start position is the baseline"):
        assert derived.code == "D00"
        assert derived.depth == 1
    return


def test_volume_only_match_falls_back_to_the_volume_letter():
    with given("a position present only in a volume book"):
        key = _position_hash(None, ["e2e4", "e7e5"])
        book = PolyglotBookIndex.from_mapping({}, {key: {"C"}})
        game = _game("1. e4 e5")

    with when("the game's ECO is derived"):
        derived = derive_eco(game, book)

    with then("the volume is reported without a specific code"):
        assert derived.code == ""
        assert derived.codes == ()
        assert derived.volume == "C"
        assert derived.in_book is True
    return


def test_multiple_codes_are_sorted_and_all_returned():
    with given("a book position labelled with several ECO codes"):
        key = _position_hash(None, ["e2e4", "e7e5", "g1f3"])
        book = PolyglotBookIndex.from_mapping({key: {"C44", "C40"}}, {})
        game = _game("1. e4 e5 2. Nf3")

    with when("the game's ECO is derived"):
        derived = derive_eco(game, book)

    with then("the deepest set is surfaced and the first code is canonical"):
        assert derived.codes == ("C40", "C44")
        assert derived.code == "C40"
        assert derived.volume == "C"
    return


def test_eco_id_prefers_an_exact_code_and_name_match():
    with given("an ECO table with a specific name row and a base code row"):
        code_ids = {"B90": 4}
        name_ids = {("B90", "Sicilian Defense"): 17}

    with when("a header with and without the name is resolved"):
        named = map_eco_to_id(
            "B90", "Sicilian Defense", code_ids=code_ids, name_ids=name_ids
        )
        code_only = map_eco_to_id("B90", "", code_ids=code_ids, name_ids=name_ids)

    with then("the named row is preferred and the base code is the fallback"):
        assert named == 17
        assert code_only == 4
    return


def test_unknown_eco_resolves_to_zero():
    with given("an empty ECO table"):
        code_ids: dict[str, int] = {}
        name_ids: dict[tuple[str, str], int] = {}

    with when("an unknown code is resolved"):
        value = map_eco_to_id("Z99", "Unknown", code_ids=code_ids, name_ids=name_ids)

    with then("the unknown sentinel is returned"):
        assert value == 0
    return


def test_book_lookup_reports_membership_by_board():
    with given("a book with one known board"):
        board = chess.Board()
        board.push(chess.Move.from_uci("e2e4"))
        book = PolyglotBookIndex.from_mapping(
            {chess.polyglot.zobrist_hash(board): {"B00"}}, {}
        )

    with when("the board and its hash are looked up"):
        lookup = book.lookup(board)
        contains = chess.polyglot.zobrist_hash(board) in book

    with then("both membership paths agree"):
        assert lookup.codes == frozenset({"B00"})
        assert lookup.in_book is True
        assert contains is True
    return


def test_book_lookup_from_a_directory_reads_polyglot_books(tmp_path):
    with given("an empty book directory layout"):
        (tmp_path / "eco").mkdir()
        (tmp_path / "eco_groups").mkdir()

    with when("the index is built from the directory"):
        book = PolyglotBookIndex.from_directory(tmp_path)

    with then("it is empty but usable"):
        assert book.lookup(chess.Board()).in_book is False
        assert chess.polyglot.zobrist_hash(chess.Board()) not in book
    return
