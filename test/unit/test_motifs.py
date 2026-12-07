"""Phase 1 specification for the motif schema and reference extractor.

These tests are the executable version of the catalogue in
``docs/plan_motif_supervised_bottleneck.md`` (Phase 1). They are written
before the implementation and intentionally fail until
``src/dataset/motifs.py`` exists.
"""

import random

import chess
import numpy as np
import pytest

from bdd import given, then, when
from src.dataset.token_stream import EP_BASE, TokenStreamEncoder, ep_square_token
from src.dataset.motifs import (
    ENDGAME_KQK,
    ENDGAME_MINOR,
    ENDGAME_NONE,
    ENDGAME_PAWN,
    KING_KINGSIDE,
    PHASE_ENDGAME,
    PHASE_OPENING,
    TURN_BLACK_CLASS,
    TURN_WHITE_CLASS,
    MotifKind,
    MotifSchema,
    MotifScope,
    extract_features,
    extract_features_from_segment,
)

START_FEN = chess.STARTING_FEN

CASTLED_FEN = "r1bqk1nr/pppp1ppp/2n5/2b1p3/2B1P3/5N2/PPPP1PPP/RNBQ1RK1 b kq - 5 4"
KQK_FEN = "4k3/8/8/8/8/8/8/3QK3 w - - 0 1"
OPPOSITE_BISHOPS_FEN = "2b1k3/8/8/8/8/8/8/2B1K3 w - - 0 1"
PAWN_FEN = "4k3/1p1p1p1P/6p1/8/2P1PP2/P7/P7/4K3 w - - 0 1"
MATE_FEN = "rnb1kbnr/pppp1ppp/8/4p3/6Pq/5P2/PPPPP2P/RNBQKBNR w KQkq - 1 3"
STALEMATE_FEN = "7k/5Q2/6K1/8/8/8/8/8 b - - 0 1"
MATE_IN_1_FEN = "7k/5Q2/6K1/8/8/8/8/8 w - - 0 1"
EN_PASSANT_FEN = "rnbqkbnr/1pp1pppp/p7/3pP3/8/8/PPPP1PPP/RNBQKBNR w KQkq d6 0 3"
PIN_FEN = "k3r3/8/8/8/8/8/4N3/4K3 w - - 0 1"
FORK_FEN = "k3r3/2N5/8/8/8/8/8/3K4 b - - 0 1"
PASSED_RACE_FEN = "4k3/1P6/8/8/8/8/6p1/4K3 w - - 0 1"
BACK_RANK_WEAK_FEN = "4k3/8/8/8/8/8/5PPP/r5K1 w - - 0 1"
BACK_RANK_LUFT_FEN = "4k3/8/8/8/8/7P/5PP1/r5K1 w - - 0 1"
BACKWARD_FEN = "4k3/8/8/4p3/2P1P3/3P4/1P3P2/4K3 w - - 0 1"
LONG_DIAGONAL_FEN = "4k3/8/8/8/8/2B5/8/4K3 w - - 0 1"
LONG_DIAGONAL_BLOCKED_FEN = "4k3/8/8/8/3P4/2B5/8/4K3 w - - 0 1"
XRAY_FEN = "4k3/8/8/r7/8/n7/8/R3K3 w - - 0 1"
OVERLOAD_FEN = "3r2k1/8/8/8/8/3Bb3/3NQ3/7K w - - 0 1"

HELD_OUT_CLEAR = frozenset({"MAT-06", "PAW-07", "SPA-02", "STA-05", "END-05"})
HELD_OUT_SUBTLE = frozenset({"KIN-30", "PAW-06", "ACT-25", "LIN-22", "TAC-17"})
HELD_OUT_IDS = HELD_OUT_CLEAR | HELD_OUT_SUBTLE

# White/black channels plus explicitly multi-component rows. Categorical and
# ordinal rows are one class-id channel each; their cardinality is the class
# count. MAT-23 is dropped from v1 and the experimental TAC-20 is excluded.
EXPECTED_FEATURES = 426


@pytest.fixture
def schema() -> MotifSchema:
    return MotifSchema.default()


def board(fen: str) -> chess.Board:
    return chess.Board(fen)


def feature(
    schema: MotifSchema,
    values: np.ndarray,
    motif_id: str,
    colour: chess.Color | None = None,
    component: int = 0,
) -> float:
    return float(values[schema.index(motif_id, colour, component)])


class TestSchema:
    def test_motif_ids_are_unique_and_complete(self, schema):
        with given("the default motif schema"):
            ids = [motif.id for motif in schema.motifs]

        with when("the catalogue is inspected"):
            families = {motif_id.split("-")[0] for motif_id in ids}

        with then("ids are unique and every catalogue family is present"):
            assert len(ids) == len(set(ids))
            assert families == {
                "MAT",
                "KIN",
                "PAW",
                "ACT",
                "LIN",
                "TAC",
                "SPA",
                "STA",
                "END",
            }
            assert "TAC-20" not in ids  # experimental tier
        return

    def test_feature_expansion_matches_the_catalogue(self, schema):
        with given("per-colour, global and multi-component motif rows"):
            expanded = sum(motif.channels for motif in schema.motifs)

        with when("the schema expands them into channels"):
            n_features = schema.n_features

        with then("the channel count is the agreed v1 size"):
            assert n_features == expanded
            assert n_features == EXPECTED_FEATURES
            assert len(schema.feature_names) == n_features
            assert len(set(schema.feature_names)) == n_features
        return

    def test_held_out_motifs_are_five_clear_five_subtle(self, schema):
        with given("the five clear and five subtle held-out motifs"):
            expected = HELD_OUT_IDS
            families = {motif_id.split("-")[0] for motif_id in expected}

        with when("the schema reports its held-out set"):
            actual = schema.held_out_ids

        with then("the set is 5/5 and covers every motif family"):
            assert actual == expected
            assert len(HELD_OUT_CLEAR) == 5
            assert len(HELD_OUT_SUBTLE) == 5
            assert HELD_OUT_CLEAR.isdisjoint(HELD_OUT_SUBTLE)
            assert families == {
                "MAT",
                "KIN",
                "PAW",
                "ACT",
                "LIN",
                "TAC",
                "SPA",
                "STA",
                "END",
            }
            for motif in schema.motifs:
                assert motif.held_out is (motif.id in expected)
        return

    def test_per_colour_expansion(self, schema):
        with given("a per-colour motif and a global motif"):
            per_colour = schema.motifs_by_id["MAT-01"]
            global_row = schema.motifs_by_id["MAT-02"]

        with when("their indices are looked up"):
            white = schema.index("MAT-01", chess.WHITE)
            black = schema.index("MAT-01", chess.BLACK)
            overall = schema.index("MAT-02")

        with then("colours get distinct channels and scope is enforced"):
            assert per_colour.scope == MotifScope.PER_COLOUR
            assert global_row.scope == MotifScope.GLOBAL
            assert white != black
            assert overall >= 0
            with pytest.raises(ValueError):
                schema.index("MAT-01")
            with pytest.raises(ValueError):
                schema.index("MAT-02", chess.WHITE)
        return

    def test_multi_component_cardinalities(self, schema):
        with given("an inventory row, an ordinal row and a categorical row"):
            inventory = schema.motifs_by_id["MAT-05"]
            passed_rank = schema.motifs_by_id["PAW-08"]
            castling = schema.motifs_by_id["STA-02"]

        with when("components are looked up"):
            white_pawns = schema.index("MAT-05", chess.WHITE, component=0)
            black_king = schema.index("MAT-05", chess.BLACK, component=5)
            rank_value = schema.index("PAW-08", chess.WHITE)
            castle_value = schema.index("STA-02")

        with then("count rows expand, class rows stay one channel"):
            assert inventory.cardinality == 6
            assert passed_rank.cardinality == 8  # class count
            assert castling.cardinality == 16  # class count
            assert len({white_pawns, black_king, rank_value, castle_value}) == 4
            with pytest.raises(ValueError):
                schema.index("MAT-05", chess.WHITE, component=6)
            with pytest.raises(ValueError):
                schema.index("PAW-08", chess.WHITE, component=1)
            with pytest.raises(ValueError):
                schema.index("STA-02", component=1)
            with pytest.raises(ValueError):
                schema.index("MAT-01", chess.WHITE, component=1)
        return

    def test_schema_hash_and_round_trip_are_stable(self, schema):
        with given("two independently constructed default schemas"):
            other = MotifSchema.default()

        with when("hashes and serialised forms are compared"):
            same_hash = schema.hash == other.hash
            restored = MotifSchema.from_dict(schema.to_dict())

        with then("the schema is deterministic, hashable and round-trippable"):
            assert same_hash
            assert len(schema.hash) == 64
            assert all(character in "0123456789abcdef" for character in schema.hash)
            assert restored == schema
            assert restored.hash == schema.hash
        return


class TestStartingPosition:
    def test_material_and_inventory(self, schema):
        with given("the standard starting position"):
            values = extract_features(board(START_FEN), schema)

        with when("material and inventory motifs are read"):
            white_material = feature(schema, values, "MAT-01", chess.WHITE)
            black_material = feature(schema, values, "MAT-01", chess.BLACK)
            balance = feature(schema, values, "MAT-02")
            white_pawns = feature(schema, values, "MAT-04", chess.WHITE)
            white_non_pawns = feature(schema, values, "MAT-03", chess.WHITE)
            white_knights = feature(schema, values, "MAT-11", chess.WHITE)
            white_rooks = feature(schema, values, "MAT-12", chess.WHITE)
            white_queens = feature(schema, values, "MAT-13", chess.WHITE)
            white_majors = feature(schema, values, "MAT-14", chess.WHITE)
            white_minors = feature(schema, values, "MAT-15", chess.WHITE)
            white_queen_present = feature(schema, values, "MAT-17", chess.WHITE)
            white_extra_queen = feature(schema, values, "MAT-21", chess.WHITE)
            total_pieces = feature(schema, values, "MAT-22")

        with then("the board has symmetric material and the expected counts"):
            assert white_material == 39
            assert black_material == 39
            assert balance == 0
            assert white_pawns == 8
            assert white_non_pawns == 8
            assert white_knights == 2
            assert white_rooks == 2
            assert white_queens == 1
            assert white_majors == 3
            assert white_minors == 4
            assert white_queen_present == 1
            assert white_extra_queen == 0
            assert total_pieces == 30
        return

    def test_piece_inventory_components(self, schema):
        with given("the standard starting position"):
            values = extract_features(board(START_FEN), schema)

        with when("the six inventory components are read per colour"):
            white = [
                feature(schema, values, "MAT-05", chess.WHITE, component=i)
                for i in range(6)
            ]
            black = [
                feature(schema, values, "MAT-05", chess.BLACK, component=i)
                for i in range(6)
            ]

        with then("P,N,B,R,Q,K counts match the board"):
            assert white == [8, 2, 2, 2, 1, 1]
            assert black == [8, 2, 2, 2, 1, 1]
        return

    def test_state_motifs(self, schema):
        with given("the standard starting position"):
            values = extract_features(board(START_FEN), schema)

        with when("state motifs are read"):
            turn = feature(schema, values, "STA-01")
            castling = feature(schema, values, "STA-02")
            en_passant = feature(schema, values, "STA-03")
            phase = feature(schema, values, "STA-04")
            in_check = feature(schema, values, "STA-05")

        with then("turn, castling, ep, phase and check are encoded"):
            assert turn == TURN_WHITE_CLASS
            assert castling == 15  # KQkq
            assert en_passant == 0
            assert phase == PHASE_OPENING
            assert in_check == 0
        return

    def test_king_safety_and_development(self, schema):
        with given("the standard starting position"):
            values = extract_features(board(START_FEN), schema)

        with when("king and development motifs are read"):
            near_white = feature(schema, values, "KIN-06", chess.WHITE)
            ring_white = feature(schema, values, "KIN-08", chess.WHITE)
            on_home = feature(schema, values, "KIN-16", chess.WHITE)
            central = feature(schema, values, "KIN-17", chess.WHITE)
            on_edge = feature(schema, values, "KIN-18", chess.WHITE)
            side = feature(schema, values, "KIN-19", chess.WHITE)
            distance = feature(schema, values, "KIN-21")
            shield = feature(schema, values, "KIN-13", chess.WHITE)
            undeveloped = feature(schema, values, "ACT-01", chess.WHITE)

        with then("the kings are home, uncastled and undeveloped"):
            assert near_white == 9
            assert ring_white == 5
            assert on_home == 1
            assert central == 0
            assert on_edge == 1
            assert side == KING_KINGSIDE
            assert distance == 7
            assert shield == 3
            assert undeveloped == 4
        return

    def test_activity_and_legal_moves(self, schema):
        with given("the standard starting position"):
            values = extract_features(board(START_FEN), schema)

        with when("mobility motifs are read"):
            pawn_moves = feature(schema, values, "ACT-15", chess.WHITE, component=0)
            knight_moves = feature(schema, values, "ACT-15", chess.WHITE, component=1)
            bishop_moves = feature(schema, values, "ACT-15", chess.WHITE, component=2)
            total_moves = feature(schema, values, "ACT-16", chess.WHITE)
            legal = feature(schema, values, "TAC-01")
            captures = feature(schema, values, "TAC-02")
            checks = feature(schema, values, "TAC-03")

        with then("mobility equals the legal move count with no captures or checks"):
            assert (pawn_moves, knight_moves, bishop_moves) == (16, 4, 0)
            assert total_moves == 20
            assert legal == 20
            assert captures == 0
            assert checks == 0
        return

    def test_compactness(self, schema):
        with given("the standard starting position"):
            values = extract_features(board(START_FEN), schema)

        with when("the compactness motif is read"):
            white = feature(schema, values, "SPA-13", chess.WHITE)
            black = feature(schema, values, "SPA-13", chess.BLACK)

        with then("both armies are equally and symmetrically spread"):
            assert white == pytest.approx(2.8666667)
            assert black == pytest.approx(2.8666667)
        return

    def test_rank_distribution_is_relative_to_own_side(self, schema):
        with given("the standard starting position"):
            values = extract_features(board(START_FEN), schema)

        with when("the eight rank components are read"):
            white = [
                feature(schema, values, "SPA-14", chess.WHITE, component=i)
                for i in range(8)
            ]

        with then("component zero is the own back rank"):
            assert white == [8, 8, 0, 0, 0, 0, 0, 0]
        return


class TestPawnStructure:
    def test_counts_and_weaknesses(self, schema):
        with given("a board with doubled, isolated and connected pawns"):
            values = extract_features(board(PAWN_FEN), schema)

        with when("pawn counts and weaknesses are read"):
            white_pawns = feature(schema, values, "PAW-01", chess.WHITE)
            black_pawns = feature(schema, values, "PAW-01", chess.BLACK)
            white_doubled = feature(schema, values, "PAW-03", chess.WHITE)
            black_doubled = feature(schema, values, "PAW-03", chess.BLACK)
            white_connected = feature(schema, values, "PAW-12", chess.WHITE)
            black_connected = feature(schema, values, "PAW-12", chess.BLACK)
            white_islands = feature(schema, values, "PAW-16", chess.WHITE)
            black_islands = feature(schema, values, "PAW-16", chess.BLACK)
            white_di = feature(schema, values, "PAW-34", chess.WHITE)

        with then("isolated, doubled, connected and island counts are correct"):
            assert white_pawns == 4
            assert black_pawns == 2
            assert white_doubled == 1
            assert black_doubled == 0
            assert white_connected == 2
            assert black_connected == 2
            assert white_islands == 4
            assert black_islands == 3
            assert white_di == 2
        return

    def test_passed_and_advanced_pawns(self, schema):
        with given("a board with one advanced passed pawn"):
            values = extract_features(board(PAWN_FEN), schema)

        with when("passed and advanced pawn motifs are read"):
            white_passed = feature(schema, values, "PAW-07", chess.WHITE)
            black_passed = feature(schema, values, "PAW-07", chess.BLACK)
            white_rank = feature(schema, values, "PAW-08", chess.WHITE)
            white_advanced = feature(schema, values, "PAW-22", chess.WHITE)
            white_seventh = feature(schema, values, "PAW-23", chess.WHITE)
            white_edge = feature(schema, values, "PAW-25", chess.WHITE)

        with then("only White's h7 pawn is passed and advanced"):
            assert white_passed == 1
            assert black_passed == 0
            assert white_rank == 7
            assert white_advanced == 1
            assert white_seventh == 1
            assert white_edge == 3
        return

    def test_pawn_chains(self, schema):
        with given("a board where only Black has a diagonal chain"):
            values = extract_features(board(PAWN_FEN), schema)

        with when("pawn chain motifs are read"):
            white_chains = feature(schema, values, "PAW-13", chess.WHITE)
            black_chains = feature(schema, values, "PAW-13", chess.BLACK)
            white_longest = feature(schema, values, "PAW-14", chess.WHITE)
            black_longest = feature(schema, values, "PAW-14", chess.BLACK)
            black_in_chains = feature(schema, values, "PAW-15", chess.BLACK)

        with then("Black's f7-g6 diagonal is one chain of length two"):
            assert white_chains == 0
            assert black_chains == 1
            assert white_longest == 0
            assert black_longest == 2
            assert black_in_chains == 2
        return

    def test_pawn_majorities_and_centre(self, schema):
        with given("a board with unequal wing and centre pawns"):
            values = extract_features(board(PAWN_FEN), schema)

        with when("wing and centre motifs are read"):
            white_queenside = feature(schema, values, "PAW-17", chess.WHITE)
            black_queenside = feature(schema, values, "PAW-17", chess.BLACK)
            white_kingside = feature(schema, values, "PAW-18", chess.WHITE)
            white_central = feature(schema, values, "PAW-19", chess.WHITE)
            white_in_centre = feature(schema, values, "PAW-21", chess.WHITE)
            black_in_centre = feature(schema, values, "PAW-21", chess.BLACK)

        with then("the majorities and central pawns match the board"):
            assert white_queenside == 1
            assert black_queenside == 0
            assert white_kingside == 1
            assert white_central == 1
            assert white_in_centre == 1
            assert black_in_centre == 0
        return

    def test_pawn_mobility(self, schema):
        with given("a board with blocked and advanced pawns"):
            values = extract_features(board(PAWN_FEN), schema)

        with when("pawn mobility is read"):
            white_moves = feature(schema, values, "ACT-15", chess.WHITE, component=0)
            black_moves = feature(schema, values, "ACT-15", chess.BLACK, component=0)

        with then("only unobstructed pushes are counted"):
            assert white_moves == 5
            assert black_moves == 7
        return

    def test_legal_move_count(self, schema):
        with given("the pawn-structure board"):
            values = extract_features(board(PAWN_FEN), schema)

        with when("the global legal move count is read"):
            legal = feature(schema, values, "TAC-01")

        with then("promotion choices are counted as legal moves"):
            assert legal == 13
        return


class TestCastlingAndBishops:
    def test_castled_king_motifs(self, schema):
        with given("White castled kingside and Black still on e8"):
            values = extract_features(board(CASTLED_FEN), schema)

        with when("castling, home-square and shield motifs are read"):
            white_castled = feature(schema, values, "KIN-15", chess.WHITE)
            black_castled = feature(schema, values, "KIN-15", chess.BLACK)
            white_home = feature(schema, values, "KIN-16", chess.WHITE)
            black_home = feature(schema, values, "KIN-16", chess.BLACK)
            white_shield = feature(schema, values, "KIN-13", chess.WHITE)
            black_shield = feature(schema, values, "KIN-13", chess.BLACK)

        with then("only White is castled and its shield is complete"):
            assert white_castled == 1
            assert black_castled == 0
            assert white_home == 0
            assert black_home == 1
            assert white_shield == 3
            assert black_shield == 2
        return

    def test_bishop_pair_and_square_colours(self, schema):
        with given("both sides have two developed bishops"):
            values = extract_features(board(CASTLED_FEN), schema)

        with when("bishop inventory and square-colour motifs are read"):
            white_pair = feature(schema, values, "MAT-06", chess.WHITE)
            black_pair = feature(schema, values, "MAT-06", chess.BLACK)
            white_light = feature(schema, values, "MAT-08", chess.WHITE, component=0)
            white_dark = feature(schema, values, "MAT-08", chess.WHITE, component=1)
            black_light = feature(schema, values, "MAT-08", chess.BLACK, component=0)
            black_dark = feature(schema, values, "MAT-08", chess.BLACK, component=1)

        with then("both pairs exist and each has one bishop per colour"):
            assert white_pair == 1
            assert black_pair == 1
            assert (white_light, white_dark) == (1, 1)
            assert (black_light, black_dark) == (1, 1)
        return

    def test_opposite_bishops_board(self, schema):
        with given("one bishop each on opposite square colours"):
            values = extract_features(board(OPPOSITE_BISHOPS_FEN), schema)

        with when("bishop relationship and endgame motifs are read"):
            opposite = feature(schema, values, "MAT-09")
            same = feature(schema, values, "MAT-10")
            opposite_endgame = feature(schema, values, "END-07")
            white_pair = feature(schema, values, "MAT-06", chess.WHITE)

        with then("the board is flagged as opposite bishops, not a pair"):
            assert opposite == 1
            assert same == 0
            assert opposite_endgame == 1
            assert white_pair == 0
        return


class TestEndgames:
    def test_kqk_material_and_endgame_type(self, schema):
        with given("a king and queen versus king position"):
            values = extract_features(board(KQK_FEN), schema)

        with when("material, ratio and endgame motifs are read"):
            white_material = feature(schema, values, "MAT-01", chess.WHITE)
            black_material = feature(schema, values, "MAT-01", chess.BLACK)
            balance = feature(schema, values, "MAT-02")
            white_ratio = feature(schema, values, "MAT-18", chess.WHITE)
            black_ratio = feature(schema, values, "MAT-18", chess.BLACK)
            endgame_type = feature(schema, values, "END-01")
            pawnless = feature(schema, values, "END-02")
            only_kings = feature(schema, values, "END-03")
            queen_endgame = feature(schema, values, "END-06")
            insufficient = feature(schema, values, "STA-08")

        with then("White is a queen up with mating material"):
            assert white_material == 9
            assert black_material == 0
            assert balance == 9
            assert white_ratio == pytest.approx(1.0)
            assert black_ratio == pytest.approx(0.0)
            assert endgame_type == ENDGAME_KQK
            assert pawnless == 1
            assert only_kings == 0
            assert queen_endgame == 1
            assert insufficient == 0
        return

    def test_kqk_king_mobility(self, schema):
        with given("a king and queen versus king position"):
            values = extract_features(board(KQK_FEN), schema)

        with when("king activity is read"):
            escape = feature(schema, values, "KIN-27", chess.WHITE)
            mobility = feature(schema, values, "KIN-28", chess.WHITE)

        with then("White's king has four safe moves"):
            assert escape == 4
            assert mobility == 4
        return

    def test_opposite_bishops_endgame_type(self, schema):
        with given("a bare opposite-bishops endgame"):
            values = extract_features(board(OPPOSITE_BISHOPS_FEN), schema)

        with when("endgame type motifs are read"):
            endgame_type = feature(schema, values, "END-01")
            minor_endgame = feature(schema, values, "END-04")
            pawnless = feature(schema, values, "END-02")

        with then("it is a pawnless minor endgame"):
            assert endgame_type == ENDGAME_MINOR
            assert minor_endgame == 1
            assert pawnless == 1
        return

    def test_pawn_only_endgame_type(self, schema):
        with given("a kings-and-pawns ending"):
            values = extract_features(board(PAWN_FEN), schema)

        with when("the endgame type is read"):
            endgame_type = feature(schema, values, "END-01")
            phase = feature(schema, values, "STA-04")

        with then("the position is classified as a pawn endgame"):
            assert endgame_type == ENDGAME_PAWN
            assert phase == PHASE_ENDGAME
        return

    def test_opening_phase_is_not_an_endgame(self, schema):
        with given("the standard starting position"):
            values = extract_features(board(START_FEN), schema)

        with when("the endgame type and phase are read"):
            endgame_type = feature(schema, values, "END-01")
            phase = feature(schema, values, "STA-04")

        with then("the opening has no endgame type"):
            assert endgame_type == ENDGAME_NONE
            assert phase == PHASE_OPENING
        return

    def test_passed_pawn_race(self, schema):
        with given("both sides have a passed pawn"):
            values = extract_features(board(PASSED_RACE_FEN), schema)

        with when("the passed-pawn race motif is read"):
            race = feature(schema, values, "END-08")

        with then("the race is detected"):
            assert race == 1
        return


class TestTacticsAndTerminalStates:
    def test_checkmate(self, schema):
        with given("Fool's mate"):
            values = extract_features(board(MATE_FEN), schema)

        with when("terminal and king-safety motifs are read"):
            in_check = feature(schema, values, "STA-05")
            checkmate = feature(schema, values, "STA-06")
            stalemate = feature(schema, values, "STA-07")
            game_over = feature(schema, values, "STA-09")
            legal = feature(schema, values, "TAC-01")
            evasions = feature(schema, values, "TAC-23")
            king_attacked = feature(schema, values, "KIN-01", chess.WHITE)
            attackers = feature(schema, values, "KIN-02", chess.WHITE)
            double_check = feature(schema, values, "KIN-05", chess.WHITE)

        with then("White is checkmated with no legal moves"):
            assert in_check == 1
            assert checkmate == 1
            assert stalemate == 0
            assert game_over == 1
            assert legal == 0
            assert evasions == 0
            assert king_attacked == 1
            assert attackers == 1
            assert double_check == 0
        return

    def test_stalemate(self, schema):
        with given("a classic stalemate position"):
            values = extract_features(board(STALEMATE_FEN), schema)

        with when("terminal motifs are read"):
            in_check = feature(schema, values, "STA-05")
            checkmate = feature(schema, values, "STA-06")
            stalemate = feature(schema, values, "STA-07")
            game_over = feature(schema, values, "STA-09")
            legal = feature(schema, values, "TAC-01")

        with then("Black is stalemated but not in check"):
            assert in_check == 0
            assert checkmate == 0
            assert stalemate == 1
            assert game_over == 1
            assert legal == 0
        return

    def test_mate_in_one(self, schema):
        with given("a position with several mating moves"):
            values = extract_features(board(MATE_IN_1_FEN), schema)

        with when("mate-in-one and checking-move motifs are read"):
            mate_in_one = feature(schema, values, "TAC-04")
            checks = feature(schema, values, "TAC-03")
            checkmate = feature(schema, values, "STA-06")

        with then("a mate in one exists but the position is not yet mate"):
            assert mate_in_one == 1
            assert checks >= 1
            assert checkmate == 0
        return

    def test_en_passant(self, schema):
        with given("a position with a legal en-passant capture"):
            values = extract_features(board(EN_PASSANT_FEN), schema)

        with when("state, capture and passed-pawn motifs are read"):
            en_passant = feature(schema, values, "STA-03")
            captures = feature(schema, values, "TAC-02")
            best_capture = feature(schema, values, "TAC-05")
            white_passed = feature(schema, values, "PAW-07", chess.WHITE)
            black_passed = feature(schema, values, "PAW-07", chess.BLACK)

        with then("the ep target and both legal captures are visible"):
            assert en_passant == ep_square_token(chess.D6) - EP_BASE
            assert captures == 2  # Bxa6 and exd6 e.p.
            assert best_capture == 1
            # Black's e7 pawn is still ahead of e5, so neither side is passed.
            assert white_passed == 0
            assert black_passed == 0
        return

    def test_pin(self, schema):
        with given("a knight pinned to its king by a rook"):
            values = extract_features(board(PIN_FEN), schema)

        with when("pin and attack motifs are read"):
            pins = feature(schema, values, "LIN-18", chess.WHITE)
            pins_to_king = feature(schema, values, "LIN-19", chess.WHITE)
            pins_to_queen = feature(schema, values, "LIN-20", chess.WHITE)
            king_attacked = feature(schema, values, "KIN-01", chess.WHITE)
            attacked = feature(schema, values, "TAC-08", chess.WHITE)

        with then("the knight is absolutely pinned but the king is safe"):
            assert pins == 1
            assert pins_to_king == 1
            assert pins_to_queen == 0
            assert king_attacked == 0
            assert attacked == 1
        return

    def test_knight_fork(self, schema):
        with given("a knight forking a king and a rook"):
            values = extract_features(board(FORK_FEN), schema)

        with when("fork motifs are read for both colours"):
            turn = feature(schema, values, "STA-01")
            white_fork = feature(schema, values, "ACT-14", chess.WHITE)
            white_forks = feature(schema, values, "TAC-14", chess.WHITE)
            black_forks = feature(schema, values, "TAC-14", chess.BLACK)
            black_king_attacked = feature(schema, values, "KIN-01", chess.BLACK)
            black_attackers = feature(schema, values, "KIN-02", chess.BLACK)

        with then("only White's knight has a fork, and Black's king is attacked"):
            assert turn == TURN_BLACK_CLASS
            assert white_fork == 1
            assert white_forks == 1
            assert black_forks == 0
            assert black_king_attacked == 1
            assert black_attackers == 1
        return


class TestHeldOutMotifs:
    def test_back_rank_weak(self, schema):
        with given("a king on the back rank with and without a luft pawn"):
            exposed = extract_features(board(BACK_RANK_WEAK_FEN), schema)
            with_luft = extract_features(board(BACK_RANK_LUFT_FEN), schema)

        with when("the held-out back-rank motif is read"):
            exposed_white = feature(schema, exposed, "KIN-30", chess.WHITE)
            exposed_black = feature(schema, exposed, "KIN-30", chess.BLACK)
            luft_white = feature(schema, with_luft, "KIN-30", chess.WHITE)

        with then("only the exposed king is flagged"):
            assert exposed_white == 1
            assert exposed_black == 0
            assert luft_white == 0
        return

    def test_backward_pawns(self, schema):
        with given("a pawn behind both neighbours whose advance is controlled"):
            values = extract_features(board(BACKWARD_FEN), schema)

        with when("the held-out backward-pawn motif is read"):
            white = feature(schema, values, "PAW-06", chess.WHITE)
            black = feature(schema, values, "PAW-06", chess.BLACK)

        with then("only White's d3 pawn is backward"):
            assert white == 1
            assert black == 0
        return

    def test_bishop_long_diagonal(self, schema):
        with given("a bishop on the long diagonal, clear and blocked"):
            clear = extract_features(board(LONG_DIAGONAL_FEN), schema)
            blocked = extract_features(board(LONG_DIAGONAL_BLOCKED_FEN), schema)

        with when("the held-out long-diagonal motif is read"):
            clear_white = feature(schema, clear, "ACT-25", chess.WHITE)
            blocked_white = feature(schema, blocked, "ACT-25", chess.WHITE)

        with then("the clear bishop is flagged and the blocked one is not"):
            assert clear_white == 1
            assert blocked_white == 0
        return

    def test_xray_attacks(self, schema):
        with given("a rook with one enemy piece behind another"):
            values = extract_features(board(XRAY_FEN), schema)

        with when("the held-out x-ray motif is read"):
            white = feature(schema, values, "LIN-22", chess.WHITE)
            black = feature(schema, values, "LIN-22", chess.BLACK)

        with then("only White's rook sees through an enemy piece"):
            assert white == 1
            assert black == 0
        return

    def test_overloaded_defenders(self, schema):
        with given("one defender covering two separately attacked pieces"):
            values = extract_features(board(OVERLOAD_FEN), schema)

        with when("the held-out overloaded-defender motif is read"):
            white = feature(schema, values, "TAC-17", chess.WHITE)
            black = feature(schema, values, "TAC-17", chess.BLACK)

        with then("only White's queen is overloaded"):
            assert white == 1
            assert black == 0
        return

    def test_centre_occupancy(self, schema):
        with given("the starting position and a board with one central pawn"):
            start = extract_features(board(START_FEN), schema)
            pawns = extract_features(board(PAWN_FEN), schema)

        with when("the held-out centre-occupancy motif is read"):
            start_white = feature(schema, start, "SPA-02", chess.WHITE)
            start_black = feature(schema, start, "SPA-02", chess.BLACK)
            pawns_white = feature(schema, pawns, "SPA-02", chess.WHITE)
            pawns_black = feature(schema, pawns, "SPA-02", chess.BLACK)

        with then("centre occupancy follows the pieces on d4/e4/d5/e5"):
            assert start_white == 0
            assert start_black == 0
            assert pawns_white == 1
            assert pawns_black == 0
        return

    def test_rook_endgame(self, schema):
        with given("a rook endgame and a position that still has queens"):
            rook_endgame = extract_features(board(PIN_FEN), schema)
            opening = extract_features(board(START_FEN), schema)

        with when("the held-out rook-endgame motif is read"):
            rook_value = feature(schema, rook_endgame, "END-05")
            opening_value = feature(schema, opening, "END-05")

        with then("only the queenless rook position is flagged"):
            assert rook_value == 1
            assert opening_value == 0
        return


class TestSegmentPath:
    def test_segment_path_matches_board_path_on_golden_boards(self, schema):
        with given("the golden boards"):
            encoder = TokenStreamEncoder()
            boards = [
                board(START_FEN),
                board(CASTLED_FEN),
                board(PAWN_FEN),
                board(KQK_FEN),
                board(MATE_FEN),
                board(EN_PASSANT_FEN),
                board(PIN_FEN),
                board(FORK_FEN),
            ]

        with when("each board is extracted from its segment and from the board"):
            for item in boards:
                segment = encoder.encode(item)
                from_segment = extract_features_from_segment(segment, schema)
                from_board = extract_features(item, schema)

                with then("the two paths agree exactly"):
                    np.testing.assert_array_equal(from_segment, from_board)
        return

    def test_segment_path_matches_board_path_on_random_games(self, schema):
        with given("random legal positions from several games"):
            encoder = TokenStreamEncoder()
            rng = random.Random(20261205)
            positions = []
            for _ in range(10):
                item = chess.Board()
                for _ in range(60):
                    moves = list(item.legal_moves)
                    if not moves:
                        break
                    item.push(rng.choice(moves))
                    positions.append(item.copy())

        with when("each segment and board pair is extracted"):
            checked = 0
            for item in positions:
                segment = encoder.encode(item)
                from_segment = extract_features_from_segment(segment, schema)
                from_board = extract_features(item, schema)

                with then("the two paths agree exactly"):
                    np.testing.assert_array_equal(from_segment, from_board)
                    checked += 1

        with then("a non-trivial number of positions was covered"):
            assert checked > 100
        return


class TestVectorProperties:
    def test_shape_dtype_and_determinism(self, schema):
        with given("a selection of golden boards"):
            boards = [
                board(START_FEN),
                board(PAWN_FEN),
                board(KQK_FEN),
                board(FORK_FEN),
            ]

        with when("each board is extracted twice"):
            first = [extract_features(item, schema) for item in boards]
            second = [extract_features(item, schema) for item in boards]

        with then("vectors are float32, correctly sized and deterministic"):
            for left, right in zip(first, second):
                assert left.shape == (schema.n_features,)
                assert left.dtype == np.float32
                assert np.array_equal(left, right)
        return

    def test_values_are_finite_and_in_encoding_domain(self, schema):
        with given("a selection of golden boards"):
            boards = [
                board(START_FEN),
                board(CASTLED_FEN),
                board(PAWN_FEN),
                board(MATE_FEN),
                board(EN_PASSANT_FEN),
                board(FORK_FEN),
            ]

        with when("every motif channel is inspected"):
            for item in boards:
                values = extract_features(item, schema)
                assert np.all(np.isfinite(values))
                for index, motif in enumerate(schema.channels):
                    value = values[index]
                    if motif.kind in (MotifKind.BINARY,):
                        assert value in (0.0, 1.0)
                    elif motif.kind == MotifKind.COUNT:
                        assert value >= 0
                        assert float(value).is_integer()
                    elif motif.kind == MotifKind.CATEGORICAL:
                        assert 0 <= value < motif.cardinality
                        assert float(value).is_integer()
                    elif motif.kind == MotifKind.ORDINAL:
                        assert 0 <= value < motif.cardinality
                        assert float(value).is_integer()
                    else:
                        assert motif.kind == MotifKind.NUMERIC
        return

    def test_per_colour_motifs_swap_under_mirroring(self, schema):
        with given("a non-symmetric position and its colour mirror"):
            original = board(PAWN_FEN)
            mirrored = original.mirror()

        with when("the per-colour motifs are compared"):
            original_values = extract_features(original, schema)
            mirrored_values = extract_features(mirrored, schema)

        with then("White and Black channels exchange for every per-colour row"):
            # A vertical mirror flips square colours, so the light/dark
            # components of these rows exchange as well.
            square_colour_rows = {"MAT-08", "PAW-33", "LIN-08"}
            for motif in schema.motifs:
                if motif.scope != MotifScope.PER_COLOUR:
                    continue
                for component in range(motif.n_components):
                    mirrored_component = component
                    if motif.id in square_colour_rows:
                        mirrored_component = 1 - component
                    original_white = schema.index(motif.id, chess.WHITE, component)
                    original_black = schema.index(motif.id, chess.BLACK, component)
                    mirrored_white = schema.index(
                        motif.id, chess.WHITE, mirrored_component
                    )
                    mirrored_black = schema.index(
                        motif.id, chess.BLACK, mirrored_component
                    )
                    assert original_values[original_white] == pytest.approx(
                        mirrored_values[mirrored_black]
                    )
                    assert original_values[original_black] == pytest.approx(
                        mirrored_values[mirrored_white]
                    )
        return
