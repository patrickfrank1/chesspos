"""BDD tests for canonical content hashes and content-aware game identity."""

from __future__ import annotations

import hashlib
import io

import chess
import chess.pgn

from bdd import given, then, when
from src.search.game_identity import (
    canonical_start_fen,
    compute_identity,
    content_hash,
    game_id,
    header_id,
    header_identity,
)

_STANDARD = "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1"


def _game(pgn: str) -> chess.pgn.Game:
    game = chess.pgn.read_game(io.StringIO(pgn))
    assert game is not None
    return game


def _pgn(moves: str = "1. e4 e5 2. Nf3 Nc6", **headers: str) -> str:
    base = {
        "Event": "Test",
        "Site": "Test",
        "Date": "2026.12.09",
        "Round": "1",
        "White": "Alice",
        "Black": "Bob",
        "Result": "1-0",
        "WhiteElo": "2500",
        "BlackElo": "2400",
    }
    base.update(headers)
    header_block = "\n".join(f'[{key} "{value}"]' for key, value in base.items())
    return f"{header_block}\n\n{moves}\n"


def test_canonical_start_fen_clears_the_clocks():
    with given("a FEN with non-zero halfmove and fullmove counters"):
        fen = "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 12 30"

    with when("the start position is canonicalised"):
        canonical = canonical_start_fen(fen)

    with then("the clocks are reset and the board is preserved"):
        assert canonical == _STANDARD
        assert canonical_start_fen(None) == _STANDARD
    return


def test_header_identity_and_header_id_match_the_legacy_etl():
    with given("the eight legacy identity headers"):
        headers = {
            "Event": "Test",
            "Site": "Test",
            "Date": "2026.12.09",
            "Round": "1",
            "White": "Alice",
            "Black": "Bob",
            "WhiteElo": "2500",
            "BlackElo": "2400",
        }

    with when("the identity string and hash are computed"):
        identity = header_identity(headers)
        digest = header_id(headers)

    with then("they reproduce the existing ETL formula"):
        expected = "Test|Test|2026.12.09|1|Alice|Bob|2500|2400"
        assert identity == expected
        assert digest == int(
            hashlib.sha1(expected.encode("utf-8")).hexdigest()[:16], 16
        )
        assert 0 <= digest < 2**64
    return


def test_content_hash_ignores_comments_and_variations():
    with given("the same mainline with and without annotations"):
        plain = _game(_pgn())
        annotated = _game(_pgn("1. e4 {logical} e5 (1... c5 2. Nf3) 2. Nf3 Nc6"))

    with when("both identities are computed"):
        first = compute_identity(plain)
        second = compute_identity(annotated)

    with then("the content hash and game id agree"):
        assert first.content_hash == second.content_hash
        assert first.game_id == second.game_id
        assert first.n_plies == second.n_plies == 4
    return


def test_content_hash_is_independent_of_eco_headers():
    with given("the same game with and without ECO/Opening/Variation headers"):
        bare = _game(_pgn())
        labelled = _game(
            _pgn(ECO="C20", Opening="King's Pawn Game", Variation="Open Game")
        )

    with when("the identities are computed"):
        first = compute_identity(bare)
        second = compute_identity(labelled)

    with then("adding ECO does not change either id"):
        assert first.content_hash == second.content_hash
        assert first.header_id == second.header_id
        assert first.game_id == second.game_id
    return


def test_different_moves_produce_a_different_game_id():
    with given("two games with identical headers but different moves"):
        first = _game(_pgn("1. e4 e5"))
        second = _game(_pgn("1. d4 d5"))

    with when("the identities are computed"):
        first_identity = compute_identity(first)
        second_identity = compute_identity(second)

    with then("the header id collides but the content-aware id does not"):
        assert first_identity.header_id == second_identity.header_id
        assert first_identity.content_hash != second_identity.content_hash
        assert first_identity.game_id != second_identity.game_id
    return


def test_same_moves_with_different_result_produce_different_game_ids():
    with given("identical headers and moves but a different result"):
        first = _game(_pgn("1. e4 e5", Result="1-0"))
        second = _game(_pgn("1. e4 e5", Result="0-1"))

    with when("the identities are computed"):
        first_identity = compute_identity(first)
        second_identity = compute_identity(second)

    with then("the content matches but the ids stay distinct"):
        assert first_identity.content_hash == second_identity.content_hash
        assert first_identity.game_id != second_identity.game_id
    return


def test_same_moves_and_result_keep_the_same_game_id():
    with given("two games with identical headers, moves and result"):
        first = _game(_pgn("1. e4 e5", Result="1-0"))
        second = _game(_pgn("1. e4 e5", Result="1-0"))

    with when("the identities are computed"):
        first_identity = compute_identity(first)
        second_identity = compute_identity(second)

    with then("both ids agree"):
        assert first_identity.game_id == second_identity.game_id
    return


def test_different_start_position_produces_a_different_content_hash():
    with given("the same moves from the standard and a different board"):
        standard = _game(_pgn("1. e4 e5"))
        fen = "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBN1 w kq - 0 1"
        non_standard = _game(_pgn("1. e4 e5", FEN=fen, SetUp="1"))

    with when("the content hashes are computed"):
        first = content_hash(
            variant="Standard",
            start_fen=None,
            uci_moves=["e2e4", "e7e5"],
        )
        second = content_hash(
            variant="Standard",
            start_fen=fen,
            uci_moves=["e2e4", "e7e5"],
        )

    with then("the start position is part of the content key"):
        assert first != second
        assert compute_identity(standard).content_hash == first
        assert compute_identity(non_standard).content_hash == second
    return


def test_different_variant_produces_a_different_content_hash():
    with given("the same moves under two variant labels"):
        standard = content_hash(
            variant="Standard",
            start_fen=None,
            uci_moves=["e2e4"],
        )
        chess960 = content_hash(
            variant="Chess960",
            start_fen=None,
            uci_moves=["e2e4"],
        )

    with when("the content hashes are compared"):
        differ = standard != chess960

    with then("the variant is part of the key"):
        assert differ
    return


def test_game_id_is_deterministic_and_content_aware():
    with given("a game and a copy of its identity inputs"):
        game = _game(_pgn())
        identity = compute_identity(game)

    with when("the content-aware id is recomputed from the parts"):
        rebuilt = game_id(game.headers, identity.content_hash)

    with then("it is stable and uses the content hash"):
        assert rebuilt == identity.game_id
        assert compute_identity(game).game_id == identity.game_id
    return


def test_salt_resolves_a_deterministic_id_collision():
    with given("a game identity and a deliberately salted recomputation"):
        game = _game(_pgn())
        base = compute_identity(game)

    with when("the identity is recomputed with a salt"):
        salted = compute_identity(game, salt=1)

    with then("the ids stay deterministic but differ"):
        assert salted.game_id != base.game_id
        assert salted == compute_identity(game, salt=1)
        assert salted.content_hash == base.content_hash
    return


def test_identity_keeps_the_original_start_fen_for_display():
    with given("a game with a non-zero-clock FEN header"):
        fen = "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 6 20"
        game = _game(_pgn("", FEN=fen, SetUp="1"))

    with when("the identity is computed"):
        identity = compute_identity(game)

    with then("the raw FEN is retained while the hash uses the canonical form"):
        assert identity.start_fen == fen
        assert identity.content_hash == content_hash(
            variant="Standard", start_fen=fen, uci_moves=[]
        )
    return
