"""Deterministic chess-motif schema and reference extractor.

The catalogue is defined in ``docs/plan_motif_supervised_bottleneck.md``. This
module is the executable version of that catalogue: ``MotifSchema`` expands it
into flat per-colour channels and ``extract_features`` computes the reference
labels from a ``chess.Board``.

Phase 1 implements the reference (python-chess) path. The fast token-based path
is a later phase and is validated against this one.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from enum import Enum
from functools import cached_property
from itertools import combinations
from typing import Any

import chess
import numpy as np

from src.dataset.motif_accel import (
    DIRECTION_INDEX,
    RAY_LENGTH,
    RAY_SQUARES,
    bits_to_squares,
    compute_tables,
)
from src.dataset.token_stream import (
    CASTLE_BASE,
    EP_BASE,
    TokenStreamEncoder,
    castle_token,
    ep_token,
)

# ---------------------------------------------------------------------------
# Encoding constants shared with the tests, heads and downstream probes.
# ---------------------------------------------------------------------------

TURN_WHITE_CLASS = 0
TURN_BLACK_CLASS = 1

PHASE_OPENING = 0
PHASE_MIDDLEGAME = 1
PHASE_ENDGAME = 2

KING_QUEENSIDE = 0
KING_KINGSIDE = 1

ENDGAME_NONE = 0
ENDGAME_KQK = 1
ENDGAME_KRK = 2
ENDGAME_KPK = 3
ENDGAME_MINOR_ONLY = 4
ENDGAME_MINOR = 5
ENDGAME_ROOK = 6
ENDGAME_QUEEN = 7
ENDGAME_PAWN = 8
ENDGAME_OTHER = 9

# Component order for the multi-channel rows.
PIECE_ORDER = (
    chess.PAWN,
    chess.KNIGHT,
    chess.BISHOP,
    chess.ROOK,
    chess.QUEEN,
    chess.KING,
)
PIECE_VALUES = {
    chess.PAWN: 1,
    chess.KNIGHT: 3,
    chess.BISHOP: 3,
    chess.ROOK: 5,
    chess.QUEEN: 9,
    chess.KING: 0,
}
# For pin targets the king is more valuable than any piece.
PIN_VALUES = dict(PIECE_VALUES)
PIN_VALUES[chess.KING] = 100

SQUARE_COLOUR_LIGHT = 0
SQUARE_COLOUR_DARK = 1

# Fast square lookups. python-chess's helper functions are function calls in the
# hot path; plain tuple indexing is materially cheaper.
SQUARE_FILE = tuple(square % 8 for square in range(64))
SQUARE_RANK = tuple(square // 8 for square in range(64))
SQUARE_INDEX = tuple(tuple(rank * 8 + file for file in range(8)) for rank in range(8))
SQUARE_DISTANCE = tuple(
    tuple(max(abs(a % 8 - b % 8), abs(a // 8 - b // 8)) for b in range(64))
    for a in range(64)
)
REL_RANK_WHITE = tuple(square // 8 + 1 for square in range(64))
REL_RANK_BLACK = tuple(9 - rank for rank in REL_RANK_WHITE)

_PHASE_OPENING_MIN_PIECES = 24
_PHASE_MIDDLEGAME_MIN_PIECES = 14
_REDUCED_MATERIAL_MAX_PIECES = 10


class MotifKind(str, Enum):
    """How a motif channel is encoded and scored."""

    BINARY = "binary"
    COUNT = "count"
    NUMERIC = "numeric"
    CATEGORICAL = "categorical"
    ORDINAL = "ordinal"


class MotifScope(str, Enum):
    """Whether a motif is emitted per colour or once for the board."""

    PER_COLOUR = "per_colour"
    GLOBAL = "global"


@dataclass(frozen=True)
class MotifSpec:
    """One catalogue row before per-colour expansion."""

    id: str
    name: str
    kind: MotifKind
    scope: MotifScope
    cardinality: int = 1
    tier: str = "core"
    held_out: bool = False

    @property
    def n_components(self) -> int:
        """Number of flat components per colour before colour expansion."""
        if self.kind in (MotifKind.CATEGORICAL, MotifKind.ORDINAL):
            return 1
        return self.cardinality

    @property
    def channels(self) -> int:
        """Number of flat channels contributed by this row."""
        colours = 2 if self.scope is MotifScope.PER_COLOUR else 1
        return colours * self.n_components


@dataclass(frozen=True)
class MotifChannel:
    """One flat output channel after per-colour/component expansion."""

    motif_id: str
    name: str
    kind: MotifKind
    scope: MotifScope
    colour: bool | None
    component: int
    cardinality: int


def _pc(
    motif_id: str,
    name: str,
    kind: MotifKind,
    *,
    cardinality: int = 1,
    tier: str = "core",
    held_out: bool = False,
) -> MotifSpec:
    """Build a per-colour catalogue row."""
    return MotifSpec(
        id=motif_id,
        name=name,
        kind=kind,
        scope=MotifScope.PER_COLOUR,
        cardinality=cardinality,
        tier=tier,
        held_out=held_out,
    )


def _g(
    motif_id: str,
    name: str,
    kind: MotifKind,
    *,
    cardinality: int = 1,
    tier: str = "core",
    held_out: bool = False,
) -> MotifSpec:
    """Build a global (single-channel or single-colour) catalogue row."""
    return MotifSpec(
        id=motif_id,
        name=name,
        kind=kind,
        scope=MotifScope.GLOBAL,
        cardinality=cardinality,
        tier=tier,
        held_out=held_out,
    )


# The v1 catalogue. MAT-23 (imbalance_signature) and the experimental TAC-20
# are intentionally absent; see the plan's decisions log.
MOTIFS: tuple[MotifSpec, ...] = (
    # A. Material and inventory.
    _pc("MAT-01", "material_total", MotifKind.NUMERIC),
    _g("MAT-02", "material_balance", MotifKind.NUMERIC),
    _pc("MAT-03", "piece_count", MotifKind.COUNT),
    _pc("MAT-04", "pawn_count", MotifKind.COUNT),
    _pc("MAT-05", "piece_inventory", MotifKind.COUNT, cardinality=6),
    _pc("MAT-06", "bishop_pair", MotifKind.BINARY, held_out=True),
    _pc("MAT-07", "bishop_count", MotifKind.COUNT),
    _pc(
        "MAT-08",
        "bishop_square_colours",
        MotifKind.COUNT,
        cardinality=2,
        tier="extended",
    ),
    _g("MAT-09", "opposite_bishops", MotifKind.BINARY, tier="extended"),
    _g("MAT-10", "same_coloured_bishops", MotifKind.BINARY, tier="extended"),
    _pc("MAT-11", "knight_count", MotifKind.COUNT),
    _pc("MAT-12", "rook_count", MotifKind.COUNT),
    _pc("MAT-13", "queen_count", MotifKind.COUNT),
    _pc("MAT-14", "major_count", MotifKind.COUNT),
    _pc("MAT-15", "minor_count", MotifKind.COUNT),
    _pc(
        "MAT-16",
        "exchange_imbalance",
        MotifKind.CATEGORICAL,
        cardinality=3,
        tier="extended",
    ),
    _pc("MAT-17", "queen_present", MotifKind.BINARY),
    _pc("MAT-18", "material_ratio", MotifKind.NUMERIC, tier="extended"),
    _pc("MAT-19", "material_kingside", MotifKind.NUMERIC, tier="extended"),
    _pc("MAT-20", "material_queenside", MotifKind.NUMERIC, tier="extended"),
    _pc("MAT-21", "extra_queen", MotifKind.BINARY, tier="extended"),
    _g("MAT-22", "total_pieces", MotifKind.COUNT),
    # B. King safety.
    _pc("KIN-01", "king_attacked", MotifKind.BINARY),
    _pc("KIN-02", "king_attacker_count", MotifKind.COUNT),
    _pc("KIN-03", "king_attack_weight", MotifKind.NUMERIC, tier="extended"),
    _pc(
        "KIN-04",
        "king_attackers_by_type",
        MotifKind.COUNT,
        cardinality=5,
        tier="extended",
    ),
    _pc("KIN-05", "double_check", MotifKind.BINARY, tier="extended"),
    _pc("KIN-06", "own_pieces_near_king", MotifKind.COUNT),
    _pc("KIN-07", "enemy_pieces_near_king", MotifKind.COUNT),
    _pc("KIN-08", "king_ring_occupied", MotifKind.COUNT),
    _pc("KIN-09", "king_ring_attacked", MotifKind.COUNT),
    _pc("KIN-10", "king_ring_defended", MotifKind.COUNT),
    _pc("KIN-11", "king_ring_pawn_defended", MotifKind.COUNT, tier="extended"),
    _pc("KIN-12", "king_ring_holes", MotifKind.COUNT, tier="extended"),
    _pc("KIN-13", "king_shield_pawns", MotifKind.COUNT),
    _pc("KIN-14", "king_shield_gaps", MotifKind.COUNT, tier="extended"),
    _pc("KIN-15", "king_castled", MotifKind.BINARY),
    _pc("KIN-16", "king_on_home_square", MotifKind.BINARY),
    _pc("KIN-17", "king_centralised", MotifKind.BINARY),
    _pc("KIN-18", "king_on_edge", MotifKind.BINARY),
    _pc("KIN-19", "king_side_of_board", MotifKind.CATEGORICAL, cardinality=2),
    _g("KIN-20", "king_opposition", MotifKind.BINARY, tier="extended"),
    _g("KIN-21", "king_distance", MotifKind.COUNT),
    _pc("KIN-22", "king_file_open", MotifKind.BINARY, tier="extended"),
    _pc("KIN-23", "king_file_semi_open", MotifKind.BINARY, tier="extended"),
    _pc("KIN-24", "king_file_pawn", MotifKind.BINARY, tier="extended"),
    _pc("KIN-25", "rook_on_king_file", MotifKind.BINARY, tier="extended"),
    _pc("KIN-26", "enemy_heavy_on_king_file", MotifKind.BINARY, tier="extended"),
    _pc("KIN-27", "king_escape_squares", MotifKind.COUNT),
    _pc("KIN-28", "king_mobility", MotifKind.COUNT, tier="extended"),
    _pc("KIN-29", "queen_near_king", MotifKind.BINARY, tier="extended"),
    _pc("KIN-30", "back_rank_weak", MotifKind.BINARY, tier="extended", held_out=True),
    _pc("KIN-31", "luft", MotifKind.BINARY, tier="extended"),
    _pc("KIN-32", "smothered_king", MotifKind.BINARY, tier="extended"),
    # C. Pawn structure.
    _pc("PAW-01", "isolated_pawn_count", MotifKind.COUNT),
    _pc("PAW-02", "has_isolated_pawn", MotifKind.BINARY),
    _pc("PAW-03", "doubled_pawn_count", MotifKind.COUNT),
    _pc("PAW-04", "has_doubled_pawn", MotifKind.BINARY),
    _pc("PAW-05", "tripled_pawn", MotifKind.BINARY, tier="extended"),
    _pc(
        "PAW-06",
        "backward_pawn_count",
        MotifKind.COUNT,
        tier="extended",
        held_out=True,
    ),
    _pc("PAW-07", "passed_pawn_count", MotifKind.COUNT, held_out=True),
    _pc("PAW-08", "passed_pawn_rank", MotifKind.ORDINAL, cardinality=8),
    _pc("PAW-09", "passed_pawn_protected", MotifKind.COUNT, tier="extended"),
    _pc("PAW-10", "passed_pawn_blocked", MotifKind.COUNT, tier="extended"),
    _pc("PAW-11", "candidate_passed_count", MotifKind.COUNT, tier="extended"),
    _pc("PAW-12", "connected_pawn_count", MotifKind.COUNT, tier="extended"),
    _pc("PAW-13", "pawn_chain_count", MotifKind.COUNT, tier="extended"),
    _pc("PAW-14", "longest_pawn_chain", MotifKind.COUNT),
    _pc("PAW-15", "pawns_in_chains", MotifKind.COUNT, tier="extended"),
    _pc("PAW-16", "pawn_islands", MotifKind.COUNT),
    _pc("PAW-17", "queenside_pawn_majority", MotifKind.BINARY, tier="extended"),
    _pc("PAW-18", "kingside_pawn_majority", MotifKind.BINARY, tier="extended"),
    _pc("PAW-19", "central_pawns", MotifKind.COUNT),
    _pc("PAW-20", "central_pawn_duo", MotifKind.BINARY, tier="extended"),
    _pc("PAW-21", "pawns_in_centre", MotifKind.COUNT),
    _pc("PAW-22", "advanced_pawns", MotifKind.COUNT),
    _pc("PAW-23", "pawn_on_7th", MotifKind.COUNT),
    _pc("PAW-24", "pawn_on_6th", MotifKind.COUNT, tier="extended"),
    _pc("PAW-25", "edge_pawns", MotifKind.COUNT, tier="extended"),
    _pc("PAW-26", "pawn_tension", MotifKind.COUNT, tier="extended"),
    _pc("PAW-27", "hanging_pawn_duo", MotifKind.BINARY, tier="extended"),
    _pc("PAW-28", "pawn_weakness_count", MotifKind.COUNT),
    _pc("PAW-29", "hole_count", MotifKind.COUNT, tier="extended"),
    _pc("PAW-30", "outpost_pawn", MotifKind.BINARY, tier="extended"),
    _pc("PAW-31", "pawn_break", MotifKind.BINARY, tier="extended"),
    _pc("PAW-32", "pawn_storm", MotifKind.COUNT, tier="extended"),
    _pc(
        "PAW-33",
        "pawn_colour_majority",
        MotifKind.COUNT,
        cardinality=2,
        tier="extended",
    ),
    _pc("PAW-34", "doubled_isolated_pawn", MotifKind.COUNT, tier="extended"),
    _pc("PAW-35", "pawn_blocking_bishop", MotifKind.COUNT, tier="extended"),
    # D. Piece activity and development.
    _pc("ACT-01", "undeveloped_minors", MotifKind.COUNT),
    _pc("ACT-02", "undeveloped_knights", MotifKind.COUNT),
    _pc("ACT-03", "undeveloped_bishops", MotifKind.COUNT),
    _pc("ACT-04", "developed_minors", MotifKind.COUNT),
    _pc("ACT-05", "knight_on_edge", MotifKind.BINARY),
    _pc("ACT-06", "knight_on_rim", MotifKind.BINARY),
    _pc("ACT-07", "knight_own_third_rank", MotifKind.BINARY),
    _pc("ACT-08", "knight_centralised", MotifKind.BINARY),
    _pc("ACT-09", "knight_outpost", MotifKind.BINARY),
    _pc("ACT-10", "knight_outpost_enemy_half", MotifKind.BINARY, tier="extended"),
    _pc("ACT-11", "knight_attacks_two_plus", MotifKind.COUNT),
    _pc("ACT-12", "knight_attacks_two_valuable", MotifKind.COUNT, tier="extended"),
    _pc("ACT-13", "knight_attacked_value", MotifKind.NUMERIC, tier="extended"),
    _pc("ACT-14", "knight_fork", MotifKind.BINARY, tier="extended"),
    _pc("ACT-15", "piece_mobility", MotifKind.COUNT, cardinality=6),
    _pc("ACT-16", "total_mobility", MotifKind.COUNT),
    _pc("ACT-17", "rook_open_file", MotifKind.COUNT),
    _pc("ACT-18", "rook_semi_open_file", MotifKind.COUNT),
    _pc("ACT-19", "rook_controls_open_file", MotifKind.COUNT, tier="extended"),
    _pc("ACT-20", "rook_on_7th", MotifKind.COUNT),
    _pc("ACT-21", "rooks_doubled", MotifKind.COUNT, tier="extended"),
    _pc("ACT-22", "rooks_connected", MotifKind.BINARY, tier="extended"),
    _pc("ACT-23", "rook_behind_passed_pawn", MotifKind.BINARY, tier="extended"),
    _pc("ACT-24", "rook_opposite_king", MotifKind.BINARY, tier="extended"),
    _pc(
        "ACT-25",
        "bishop_long_diagonal",
        MotifKind.BINARY,
        tier="extended",
        held_out=True,
    ),
    _pc("ACT-26", "bishop_fianchetto", MotifKind.BINARY, tier="extended"),
    _pc("ACT-27", "bishop_outside_pawn_chain", MotifKind.BINARY, tier="extended"),
    _pc("ACT-28", "bishop_good", MotifKind.BINARY, tier="extended"),
    _pc("ACT-29", "bishop_bad", MotifKind.BINARY, tier="extended"),
    _pc("ACT-30", "piece_on_home_square", MotifKind.COUNT, tier="extended"),
    _pc("ACT-31", "queen_developed", MotifKind.BINARY, tier="extended"),
    _pc("ACT-32", "piece_trapped", MotifKind.COUNT, tier="extended"),
    _pc("ACT-33", "pieces_in_enemy_half", MotifKind.COUNT),
    _pc("ACT-34", "pieces_undefended", MotifKind.COUNT, tier="extended"),
    _pc("ACT-35", "defended_pieces", MotifKind.COUNT, tier="extended"),
    _pc("ACT-36", "battery", MotifKind.COUNT, tier="extended"),
    _pc("ACT-37", "avg_distance_to_enemy_king", MotifKind.NUMERIC, tier="extended"),
    # E. Lines, files and square control.
    _g("LIN-01", "open_files", MotifKind.COUNT),
    _pc("LIN-02", "half_open_files", MotifKind.COUNT),
    _g("LIN-03", "closed_files", MotifKind.COUNT, tier="extended"),
    _pc("LIN-04", "open_file_control", MotifKind.COUNT, tier="extended"),
    _pc("LIN-05", "heavy_on_open_file", MotifKind.COUNT, tier="extended"),
    _g("LIN-06", "open_diagonals", MotifKind.COUNT, tier="extended"),
    _pc("LIN-07", "bishop_diagonal_open", MotifKind.COUNT, tier="extended"),
    _pc(
        "LIN-08",
        "colour_complex_control",
        MotifKind.COUNT,
        cardinality=2,
        tier="extended",
    ),
    _pc("LIN-09", "weak_colour_complex", MotifKind.BINARY, tier="extended"),
    _pc("LIN-10", "outpost_squares", MotifKind.COUNT, tier="extended"),
    _pc("LIN-11", "max_attackers_on_square", MotifKind.COUNT),
    _pc("LIN-12", "max_defenders_on_square", MotifKind.COUNT, tier="extended"),
    _pc("LIN-13", "max_net_attackers", MotifKind.NUMERIC, tier="extended"),
    _pc("LIN-14", "squares_with_2plus_attackers", MotifKind.COUNT),
    _pc("LIN-15", "squares_with_3plus_attackers", MotifKind.COUNT, tier="extended"),
    _g("LIN-16", "contested_squares", MotifKind.COUNT, tier="extended"),
    _pc("LIN-17", "controlled_squares", MotifKind.COUNT),
    _pc("LIN-18", "pins", MotifKind.COUNT),
    _pc("LIN-19", "pins_to_king", MotifKind.COUNT),
    _pc("LIN-20", "pins_to_queen", MotifKind.COUNT, tier="extended"),
    _pc("LIN-21", "skewers", MotifKind.COUNT, tier="extended"),
    _pc("LIN-22", "xray_attacks", MotifKind.COUNT, tier="extended", held_out=True),
    _pc("LIN-23", "line_to_enemy_king", MotifKind.COUNT, tier="extended"),
    _pc("LIN-24", "discovered_check_potential", MotifKind.BINARY, tier="extended"),
    _pc("LIN-25", "back_rank_control", MotifKind.BINARY, tier="extended"),
    _pc("LIN-26", "seventh_rank_control", MotifKind.BINARY, tier="extended"),
    # F. Tactics and immediate threats.
    _g("TAC-01", "legal_moves", MotifKind.COUNT),
    _g("TAC-02", "captures", MotifKind.COUNT),
    _g("TAC-03", "checks", MotifKind.COUNT),
    _g("TAC-04", "mate_in_1", MotifKind.BINARY),
    _g("TAC-05", "best_capture_value", MotifKind.COUNT),
    _pc("TAC-06", "en_prise_pieces", MotifKind.COUNT),
    _pc("TAC-07", "hanging_pieces", MotifKind.COUNT),
    _pc("TAC-08", "attacked_pieces", MotifKind.COUNT),
    _pc("TAC-09", "attacked_queen", MotifKind.BINARY, tier="extended"),
    _pc("TAC-10", "attacked_rook", MotifKind.BINARY, tier="extended"),
    _pc("TAC-11", "attacked_minor", MotifKind.BINARY, tier="extended"),
    _pc("TAC-12", "attacked_pawns", MotifKind.COUNT, tier="extended"),
    _pc("TAC-13", "defended_under_attack", MotifKind.COUNT, tier="extended"),
    _pc("TAC-14", "forks", MotifKind.COUNT, tier="extended"),
    _pc("TAC-15", "double_attacks", MotifKind.COUNT, tier="extended"),
    _pc("TAC-16", "discovered_attacks", MotifKind.COUNT, tier="extended"),
    _pc(
        "TAC-17",
        "overloaded_defenders",
        MotifKind.COUNT,
        tier="extended",
        held_out=True,
    ),
    _pc("TAC-18", "threats", MotifKind.COUNT),
    _pc("TAC-19", "threat_balance", MotifKind.NUMERIC, tier="extended"),
    _g("TAC-21", "exchange_available", MotifKind.BINARY, tier="extended"),
    _g("TAC-22", "promotion_available", MotifKind.BINARY, tier="extended"),
    _g("TAC-23", "check_evasions", MotifKind.COUNT, tier="extended"),
    _g("TAC-24", "zugzwang_suspect", MotifKind.BINARY, tier="extended"),
    # G. Space, centre and geometry.
    _pc("SPA-01", "centre_control", MotifKind.COUNT),
    _pc("SPA-02", "centre_occupancy", MotifKind.COUNT, held_out=True),
    _pc("SPA-03", "centre_pawn_count", MotifKind.COUNT),
    _pc("SPA-04", "space", MotifKind.COUNT),
    _g("SPA-05", "space_advantage", MotifKind.NUMERIC, tier="extended"),
    _pc("SPA-06", "pieces_in_enemy_half", MotifKind.COUNT),
    _pc("SPA-07", "penetration", MotifKind.COUNT, tier="extended"),
    _pc("SPA-08", "kingside_pieces", MotifKind.COUNT, tier="extended"),
    _pc("SPA-09", "queenside_pieces", MotifKind.COUNT, tier="extended"),
    _pc("SPA-10", "kingside_attackers", MotifKind.COUNT, tier="extended"),
    _pc("SPA-11", "distance_king_to_centre", MotifKind.COUNT, tier="extended"),
    _pc(
        "SPA-12",
        "distance_queen_to_enemy_king",
        MotifKind.COUNT,
        tier="extended",
    ),
    _pc("SPA-13", "compactness", MotifKind.NUMERIC, tier="extended"),
    _pc(
        "SPA-14",
        "rank_distribution",
        MotifKind.COUNT,
        cardinality=8,
        tier="extended",
    ),
    # H. Game state.
    _g("STA-01", "turn", MotifKind.CATEGORICAL, cardinality=2),
    _g("STA-02", "castling_rights", MotifKind.CATEGORICAL, cardinality=16),
    _g("STA-03", "en_passant", MotifKind.CATEGORICAL, cardinality=17),
    _g("STA-04", "phase", MotifKind.CATEGORICAL, cardinality=3),
    _g("STA-05", "in_check", MotifKind.BINARY, held_out=True),
    _g("STA-06", "checkmate", MotifKind.BINARY, tier="extended"),
    _g("STA-07", "stalemate", MotifKind.BINARY, tier="extended"),
    _g("STA-08", "insufficient_material", MotifKind.BINARY, tier="extended"),
    _g("STA-09", "game_over", MotifKind.BINARY, tier="extended"),
    # I. Endgame-specific.
    _g(
        "END-01", "endgame_type", MotifKind.CATEGORICAL, cardinality=10, tier="extended"
    ),
    _g("END-02", "pawnless", MotifKind.BINARY, tier="extended"),
    _g("END-03", "only_kings", MotifKind.BINARY, tier="extended"),
    _g("END-04", "minor_endgame", MotifKind.BINARY, tier="extended"),
    _g("END-05", "rook_endgame", MotifKind.BINARY, tier="extended", held_out=True),
    _g("END-06", "queen_endgame", MotifKind.BINARY, tier="extended"),
    _g("END-07", "opposite_bishops_endgame", MotifKind.BINARY, tier="extended"),
    _g("END-08", "passed_pawn_race", MotifKind.BINARY, tier="extended"),
    _pc("END-09", "king_activity", MotifKind.COUNT, tier="extended"),
    _g("END-10", "pawn_race_tempo", MotifKind.BINARY, tier="extended"),
)


@dataclass(frozen=True)
class MotifSchema:
    """Versioned, hashable expansion of the motif catalogue."""

    version: int
    motifs: tuple[MotifSpec, ...]

    @classmethod
    def default(cls) -> MotifSchema:
        """Return the frozen v1 schema."""
        return cls(version=1, motifs=MOTIFS)

    @cached_property
    def motifs_by_id(self) -> dict[str, MotifSpec]:
        """Map motif id to its catalogue row."""
        return {motif.id: motif for motif in self.motifs}

    @cached_property
    def channels(self) -> tuple[MotifChannel, ...]:
        """All flat channels in deterministic order."""
        channels: list[MotifChannel] = []
        for motif in self.motifs:
            if motif.scope is MotifScope.PER_COLOUR:
                for colour, colour_name in (
                    (chess.WHITE, "white"),
                    (chess.BLACK, "black"),
                ):
                    for component in range(motif.n_components):
                        channels.append(
                            MotifChannel(
                                motif_id=motif.id,
                                name=(
                                    f"{motif.id}:{motif.name}:{colour_name}:{component}"
                                ),
                                kind=motif.kind,
                                scope=motif.scope,
                                colour=colour,
                                component=component,
                                cardinality=motif.cardinality,
                            )
                        )
            else:
                for component in range(motif.n_components):
                    channels.append(
                        MotifChannel(
                            motif_id=motif.id,
                            name=f"{motif.id}:{motif.name}:global:{component}",
                            kind=motif.kind,
                            scope=motif.scope,
                            colour=None,
                            component=component,
                            cardinality=motif.cardinality,
                        )
                    )
        return tuple(channels)

    @cached_property
    def n_features(self) -> int:
        """Total number of flat channels."""
        return sum(motif.channels for motif in self.motifs)

    @cached_property
    def feature_names(self) -> tuple[str, ...]:
        """Human-readable names aligned with the feature vector."""
        return tuple(channel.name for channel in self.channels)

    @cached_property
    def held_out_ids(self) -> frozenset[str]:
        """Motif ids reserved for the generalisation probe."""
        return frozenset(motif.id for motif in self.motifs if motif.held_out)

    def index(
        self,
        motif_id: str,
        colour: bool | None = None,
        component: int = 0,
    ) -> int:
        """Return the flat index for a motif, colour and component."""
        motif = self.motifs_by_id.get(motif_id)
        if motif is None:
            raise ValueError(f"Unknown motif id: {motif_id!r}")
        if motif.scope is MotifScope.PER_COLOUR:
            if colour not in (chess.WHITE, chess.BLACK):
                raise ValueError(
                    f"Motif {motif_id!r} is per-colour; pass chess.WHITE/BLACK"
                )
        elif colour is not None:
            raise ValueError(f"Motif {motif_id!r} is global; do not pass a colour")
        if not 0 <= component < motif.n_components:
            raise ValueError(
                f"Motif {motif_id!r} has {motif.n_components} components; "
                f"got {component}"
            )

        cursor = 0
        for candidate in self.motifs:
            if candidate.id == motif_id:
                if candidate.scope is MotifScope.PER_COLOUR:
                    if colour is chess.WHITE:
                        return cursor + component
                    return cursor + candidate.n_components + component
                return cursor + component
            cursor += candidate.channels
        raise AssertionError("motif id disappeared during indexing")

    def to_dict(self) -> dict[str, Any]:
        """Serialise the schema for checkpoints and hashing."""
        return {
            "version": self.version,
            "motifs": [
                {
                    "id": motif.id,
                    "name": motif.name,
                    "kind": motif.kind.value,
                    "scope": motif.scope.value,
                    "cardinality": motif.cardinality,
                    "tier": motif.tier,
                    "held_out": motif.held_out,
                }
                for motif in self.motifs
            ],
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> MotifSchema:
        """Rebuild a schema from its serialised form."""
        motifs = tuple(
            MotifSpec(
                id=str(item["id"]),
                name=str(item["name"]),
                kind=MotifKind(str(item["kind"])),
                scope=MotifScope(str(item["scope"])),
                cardinality=int(item["cardinality"]),
                tier=str(item["tier"]),
                held_out=bool(item["held_out"]),
            )
            for item in data["motifs"]
        )
        return cls(version=int(data["version"]), motifs=motifs)

    @property
    def hash(self) -> str:
        """Canonical SHA-256 of the serialised schema."""
        payload = json.dumps(
            self.to_dict(),
            sort_keys=True,
            separators=(",", ":"),
        ).encode("utf-8")
        return hashlib.sha256(payload).hexdigest()


_CENTRE_SQUARES = (chess.D4, chess.E4, chess.D5, chess.E5)
_ORTHOGONAL = ((1, 0), (-1, 0), (0, 1), (0, -1))
_DIAGONAL = ((1, 1), (1, -1), (-1, 1), (-1, -1))
_SLIDERS = (chess.BISHOP, chess.ROOK, chess.QUEEN)


def _square_colour(square: int) -> int:
    """Return ``SQUARE_COLOUR_LIGHT`` or ``SQUARE_COLOUR_DARK``."""
    if chess.BB_LIGHT_SQUARES & chess.BB_SQUARES[square]:
        return SQUARE_COLOUR_LIGHT
    return SQUARE_COLOUR_DARK


def _in_bounds(file: int, rank: int) -> bool:
    return 0 <= file < 8 and 0 <= rank < 8


def _slider_types(df: int, dr: int) -> tuple[int, ...]:
    if df == 0 or dr == 0:
        return (chess.ROOK, chess.QUEEN)
    return (chess.BISHOP, chess.QUEEN)


class _MotifComputer:
    """Reference implementation of the v1 motif catalogue."""

    def __init__(self, board: chess.Board) -> None:
        self.board = board
        piece_map = board.piece_map()
        self._piece_at: list[chess.Piece | None] = [None] * 64
        piece_types = np.zeros(64, dtype=np.int8)
        piece_colours = np.full(64, -1, dtype=np.int8)
        for square, piece in piece_map.items():
            self._piece_at[square] = piece
            piece_types[square] = piece.piece_type
            piece_colours[square] = 0 if piece.color == chess.WHITE else 1
        (
            self._attacks,
            self._attackers,
            self._attacked_union_bits,
            self._pawn_attack_bits,
            self._first_blocker,
            self._second_blocker,
            occupancy,
        ) = compute_tables(piece_types, piece_colours)
        self._occupancy = int(occupancy)
        self._occupied_sets = {
            colour: set(chess.SquareSet(board.occupied_co[colour]))
            for colour in (chess.WHITE, chess.BLACK)
        }

        self._pieces: dict[bool, tuple[int, ...]] = {}
        self._pawns: dict[bool, tuple[int, ...]] = {}
        self._counts: dict[bool, dict[int, int]] = {}
        self._pieces_by_type: dict[tuple[bool, int | None], tuple[int, ...]] = {}
        self._king_square: dict[bool, int] = {}
        for colour in (chess.WHITE, chess.BLACK):
            squares_list: list[int] = []
            for square in range(64):
                candidate = self.piece_at(square)
                if candidate is not None and candidate.color == colour:
                    squares_list.append(square)
            squares = tuple(squares_list)
            self._pieces[colour] = squares
            counts = {piece_type: 0 for piece_type in PIECE_ORDER}
            for square in squares:
                counts[self.piece(square).piece_type] += 1
            self._counts[colour] = counts
            self._pawns[colour] = tuple(
                square
                for square in squares
                if self.piece(square).piece_type == chess.PAWN
            )
            self._pieces_by_type[(colour, None)] = squares
            for piece_type in PIECE_ORDER:
                self._pieces_by_type[(colour, piece_type)] = tuple(
                    square
                    for square in squares
                    if self.piece(square).piece_type == piece_type
                )
            king = board.king(colour)
            if king is None:
                raise ValueError("Board has no king")
            self._king_square[colour] = king

        self._pseudo_cache: dict[int, frozenset[int]] = {}
        self._pseudo_type_cache: dict[bool, dict[int, int]] = {}
        self._attacked_cache: dict[bool, frozenset[int]] = {}
        self._pawn_attacks_cache: dict[bool, frozenset[int]] = {}
        self._attackers_cache: dict[bool, dict[int, tuple[int, ...]]] = {}
        self._material_cache: dict[bool, int] = {}
        self._ray_cache: list[list[tuple[int, chess.Piece]] | None] = [None] * (64 * 8)
        self._attack_square_cache: dict[int, tuple[int, ...]] = {}
        self._passed_cache: dict[tuple[int, bool], bool] = {}
        self._isolated_cache: dict[tuple[int, bool], bool] = {}
        self._connected_cache: dict[tuple[int, bool], bool] = {}
        self._backward_cache: dict[tuple[int, bool], bool] = {}
        self._outpost_cache: dict[tuple[int, bool], bool] = {}
        return

    # -- primitive helpers -------------------------------------------------

    def piece_at(self, square: int) -> chess.Piece | None:
        return self._piece_at[square]

    def attacks(self, square: int) -> int:
        return int(self._attacks[square])

    def attack_squares(self, square: int) -> tuple[int, ...]:
        cached = self._attack_square_cache.get(square)
        if cached is None:
            cached = bits_to_squares(self.attacks(square))
            self._attack_square_cache[square] = cached
        return cached

    def piece(self, square: int) -> chess.Piece:
        piece = self._piece_at[square]
        if piece is None:
            raise ValueError(f"No piece on {chess.square_name(square)}")
        return piece

    def pieces(self, colour: bool, piece_type: int | None = None) -> tuple[int, ...]:
        return self._pieces_by_type[(colour, piece_type)]

    def pawns(self, colour: bool) -> tuple[int, ...]:
        return self._pawns[colour]

    def king_square(self, colour: bool) -> int:
        return self._king_square[colour]

    def material_total(self, colour: bool) -> int:
        if colour not in self._material_cache:
            self._material_cache[colour] = sum(
                PIECE_VALUES[piece_type] * self._counts[colour][piece_type]
                for piece_type in PIECE_ORDER
            )
        return self._material_cache[colour]

    def pseudo(self, square: int) -> frozenset[int]:
        if square in self._pseudo_cache:
            return self._pseudo_cache[square]
        piece = self.piece(square)
        colour = piece.color
        if piece.piece_type == chess.PAWN:
            moves = set()
            direction = 1 if colour == chess.WHITE else -1
            rank = SQUARE_RANK[square]
            file = SQUARE_FILE[square]
            one_rank = rank + direction
            if 0 <= one_rank < 8:
                one = chess.square(file, one_rank)
                if self.piece_at(one) is None:
                    moves.add(one)
                    start_rank = 1 if colour == chess.WHITE else 6
                    two_rank = rank + 2 * direction
                    if rank == start_rank and 0 <= two_rank < 8:
                        two = chess.square(file, two_rank)
                        if self.piece_at(two) is None:
                            moves.add(two)
            for target in self.attack_squares(square):
                occupant = self.piece_at(target)
                if occupant is not None and occupant.color != colour:
                    moves.add(target)
                elif (
                    occupant is None
                    and target == self.board.ep_square
                    and self.board.has_legal_en_passant()
                ):
                    moves.add(target)
        else:
            own = set(chess.SquareSet(self.board.occupied_co[colour]))
            moves = set(self.attack_squares(square)) - own
        frozen = frozenset(moves)
        self._pseudo_cache[square] = frozen
        return frozen

    def pseudo_by_type(self, colour: bool) -> dict[int, int]:
        if colour not in self._pseudo_type_cache:
            counts = {piece_type: 0 for piece_type in PIECE_ORDER}
            for square in self._pieces[colour]:
                counts[self.piece(square).piece_type] += len(self.pseudo(square))
            self._pseudo_type_cache[colour] = counts
        return self._pseudo_type_cache[colour]

    def attacked_union(self, colour: bool) -> frozenset[int]:
        if colour not in self._attacked_cache:
            index = 0 if colour == chess.WHITE else 1
            self._attacked_cache[colour] = frozenset(
                bits_to_squares(int(self._attacked_union_bits[index]))
            )
        return self._attacked_cache[colour]

    def attacked(self, colour: bool, *, exclude_own: bool = False) -> set[int]:
        squares = set(self.attacked_union(colour))
        if exclude_own:
            squares -= self._occupied_sets[colour]
        return squares

    def attackers_by_square(self, colour: bool) -> dict[int, tuple[int, ...]]:
        if colour not in self._attackers_cache:
            index = 0 if colour == chess.WHITE else 1
            self._attackers_cache[colour] = {
                square: bits_to_squares(int(self._attackers[index, square]))
                for square in range(64)
            }
        return self._attackers_cache[colour]

    def attackers_of(self, square: int, colour: bool) -> tuple[int, ...]:
        return self.attackers_by_square(colour)[square]

    def pawn_attacks(self, colour: bool) -> frozenset[int]:
        if colour not in self._pawn_attacks_cache:
            index = 0 if colour == chess.WHITE else 1
            self._pawn_attacks_cache[colour] = frozenset(
                bits_to_squares(int(self._pawn_attack_bits[index]))
            )
        return self._pawn_attacks_cache[colour]

    def ray(self, square: int, df: int, dr: int) -> list[tuple[int, chess.Piece]]:
        direction = DIRECTION_INDEX[(df, dr)]
        key = square * 8 + direction
        cached = self._ray_cache[key]
        if cached is not None:
            return cached
        pieces: list[tuple[int, chess.Piece]] = []
        for offset in range(int(RAY_LENGTH[square, direction])):
            target = int(RAY_SQUARES[square, direction, offset])
            piece = self._piece_at[target]
            if piece is not None:
                pieces.append((target, piece))
        self._ray_cache[key] = pieces
        return pieces

    def first_blocker(self, square: int, df: int, dr: int) -> int:
        return int(self._first_blocker[square, DIRECTION_INDEX[(df, dr)]])

    def second_blocker(self, square: int, df: int, dr: int) -> int:
        return int(self._second_blocker[square, DIRECTION_INDEX[(df, dr)]])

    def rel_rank(self, square: int, colour: bool) -> int:
        return (
            REL_RANK_WHITE[square] if colour == chess.WHITE else REL_RANK_BLACK[square]
        )

    def advance(self, square: int, colour: bool) -> int | None:
        rank = SQUARE_RANK[square] + (1 if colour == chess.WHITE else -1)
        if not 0 <= rank < 8:
            return None
        return chess.square(SQUARE_FILE[square], rank)

    def is_pawn_defended(self, square: int, colour: bool) -> bool:
        return square in self.pawn_attacks(colour)

    def is_attacked_by_pawn(self, square: int, colour: bool) -> bool:
        return square in self.pawn_attacks(colour)

    def is_passed(self, square: int, colour: bool) -> bool:
        key = (square, colour)
        cached = self._passed_cache.get(key)
        if cached is not None:
            return cached
        file = SQUARE_FILE[square]
        rank = SQUARE_RANK[square]
        passed = True
        for pawn in self.pawns(not colour):
            pawn_file = SQUARE_FILE[pawn]
            pawn_rank = SQUARE_RANK[pawn]
            if abs(pawn_file - file) > 1:
                continue
            if colour == chess.WHITE and pawn_rank > rank:
                passed = False
                break
            if colour == chess.BLACK and pawn_rank < rank:
                passed = False
                break
        self._passed_cache[key] = passed
        return passed

    def is_isolated(self, square: int, colour: bool) -> bool:
        key = (square, colour)
        cached = self._isolated_cache.get(key)
        if cached is not None:
            return cached
        file = SQUARE_FILE[square]
        isolated = not any(
            abs(SQUARE_FILE[pawn] - file) == 1 for pawn in self.pawns(colour)
        )
        self._isolated_cache[key] = isolated
        return isolated

    def is_connected(self, square: int, colour: bool) -> bool:
        key = (square, colour)
        cached = self._connected_cache.get(key)
        if cached is not None:
            return cached
        file = SQUARE_FILE[square]
        rank = SQUARE_RANK[square]
        connected = False
        for pawn in self.pawns(colour):
            if pawn == square:
                continue
            if (
                abs(SQUARE_FILE[pawn] - file) == 1
                and abs(SQUARE_RANK[pawn] - rank) <= 1
            ):
                connected = True
                break
        self._connected_cache[key] = connected
        return connected

    def is_backward(self, square: int, colour: bool) -> bool:
        key = (square, colour)
        cached = self._backward_cache.get(key)
        if cached is not None:
            return cached
        file = SQUARE_FILE[square]
        rank = self.rel_rank(square, colour)
        neighbours = [
            pawn
            for pawn in self.pawns(colour)
            if pawn != square and abs(SQUARE_FILE[pawn] - file) == 1
        ]
        if not neighbours:
            self._backward_cache[key] = False
            return False
        if any(self.rel_rank(pawn, colour) <= rank for pawn in neighbours):
            self._backward_cache[key] = False
            return False
        if self.is_pawn_defended(square, colour):
            self._backward_cache[key] = False
            return False
        target = self.advance(square, colour)
        if target is None:
            self._backward_cache[key] = False
            return False
        backward = self.is_attacked_by_pawn(target, not colour)
        self._backward_cache[key] = backward
        return backward

    def pawn_components(self, colour: bool) -> list[int]:
        remaining = set(self.pawns(colour))
        sizes: list[int] = []
        while remaining:
            stack = [remaining.pop()]
            size = 0
            while stack:
                square = stack.pop()
                size += 1
                file = SQUARE_FILE[square]
                rank = SQUARE_RANK[square]
                for df in (-1, 1):
                    for dr in (-1, 1):
                        neighbour_file = file + df
                        neighbour_rank = rank + dr
                        if not _in_bounds(neighbour_file, neighbour_rank):
                            continue
                        neighbour = chess.square(neighbour_file, neighbour_rank)
                        if neighbour in remaining:
                            remaining.remove(neighbour)
                            stack.append(neighbour)
            sizes.append(size)
        return sizes

    def attacker_bits(self, square: int, colour: bool) -> int:
        index = 0 if colour == chess.WHITE else 1
        return int(self._attackers[index, square])

    def attacker_count(self, square: int, colour: bool) -> int:
        return self.attacker_bits(square, colour).bit_count()

    def is_attacked_by(self, square: int, colour: bool) -> bool:
        return self.attacker_bits(square, colour) != 0

    def is_outpost_square(self, square: int, colour: bool) -> bool:
        key = (square, colour)
        cached = self._outpost_cache.get(key)
        if cached is not None:
            return cached
        outpost = False
        if 4 <= self.rel_rank(square, colour) <= 6:
            outpost = self.is_pawn_defended(
                square, colour
            ) and not self.is_attacked_by_pawn(square, not colour)
        self._outpost_cache[key] = outpost
        return outpost

    def is_en_prise(self, square: int, colour: bool) -> bool:
        piece = self.piece(square)
        attackers = self.attacker_bits(square, not colour)
        if not attackers:
            return False
        defenders = self.attacker_bits(square, colour)
        if not defenders:
            return True
        cheapest = 10**9
        remaining = attackers
        while remaining:
            least = remaining & -remaining
            attacker = least.bit_length() - 1
            remaining ^= least
            value = PIECE_VALUES[self.piece(attacker).piece_type]
            if value < cheapest:
                cheapest = value
        return cheapest < PIECE_VALUES[piece.piece_type]

    def has_luft(self, colour: bool) -> bool:
        king_file = SQUARE_FILE[self.king_square(colour)]
        wing = range(4, 8) if king_file >= 4 else range(0, 4)
        return any(
            SQUARE_FILE[pawn] in wing and self.rel_rank(pawn, colour) >= 3
            for pawn in self.pawns(colour)
        )

    def back_rank_weak(self, colour: bool) -> bool:
        king = self.king_square(colour)
        home_rank = 0 if colour == chess.WHITE else 7
        if SQUARE_RANK[king] != home_rank:
            return False
        if self.has_luft(colour):
            return False
        for square in self.pieces(not colour):
            piece = self.piece(square)
            if piece.piece_type not in (chess.ROOK, chess.QUEEN):
                continue
            if SQUARE_RANK[square] != home_rank:
                continue
            if self.attacks(square) & (1 << king):
                return True
        return False

    def shield_squares(self, colour: bool) -> tuple[int, ...]:
        king = self.king_square(colour)
        file = SQUARE_FILE[king]
        rank = SQUARE_RANK[king] + (1 if colour == chess.WHITE else -1)
        squares = []
        for df in (-1, 0, 1):
            target_file = file + df
            if _in_bounds(target_file, rank):
                squares.append(chess.square(target_file, rank))
        return tuple(squares)

    def bishop_long_diagonal(self, square: int, colour: bool) -> bool:
        file = SQUARE_FILE[square]
        rank = SQUARE_RANK[square]
        on_a1_h8 = file == rank
        on_h1_a8 = file + rank == 7
        if not (on_a1_h8 or on_h1_a8):
            return False
        if on_a1_h8:
            df = dr = 1 if colour == chess.WHITE else -1
        else:
            df = -1 if colour == chess.WHITE else 1
            dr = 1 if colour == chess.WHITE else -1
        file += df
        rank += dr
        while _in_bounds(file, rank):
            piece = self.piece_at(chess.square(file, rank))
            if piece is not None:
                return piece.color != colour
            file += df
            rank += dr
        return True

    def pin_info(self, colour: bool) -> list[tuple[int, int]]:
        pins: list[tuple[int, int]] = []
        for square in self.pieces(colour):
            piece = self.piece(square)
            for df, dr in ((1, 0), (0, 1), (1, 1), (1, -1)):
                forward_square = self.first_blocker(square, df, dr)
                backward_square = self.first_blocker(square, -df, -dr)
                if forward_square < 0 or backward_square < 0:
                    continue
                forward = (forward_square, self.piece(forward_square))
                backward = (backward_square, self.piece(backward_square))
                possibilities = (
                    (forward, backward),
                    (backward, forward),
                )
                for (slider_square, slider), (target, protected) in possibilities:
                    if slider.color == colour:
                        continue
                    if slider.piece_type not in _slider_types(df, dr):
                        continue
                    if protected.color != colour:
                        continue
                    if PIN_VALUES[protected.piece_type] > PIN_VALUES[piece.piece_type]:
                        pins.append((square, target))
                        break
        return pins

    def through_attacks(self, colour: bool) -> list[tuple[int, int, int]]:
        attacks: list[tuple[int, int, int]] = []
        for square in self.pieces(colour):
            piece = self.piece(square)
            if piece.piece_type not in _SLIDERS:
                continue
            directions: tuple[tuple[int, int], ...] = ()
            if piece.piece_type in (chess.ROOK, chess.QUEEN):
                directions += _ORTHOGONAL
            if piece.piece_type in (chess.BISHOP, chess.QUEEN):
                directions += _DIAGONAL
            for df, dr in directions:
                first = self.first_blocker(square, df, dr)
                second = self.second_blocker(square, df, dr)
                if first < 0 or second < 0:
                    continue
                if (
                    self.piece(first).color != colour
                    and self.piece(second).color != colour
                ):
                    attacks.append((square, first, second))
        return attacks

    # -- family blocks -----------------------------------------------------

    def material_motifs(self, colour: bool) -> dict[str, Any]:
        own = self._counts[colour]
        enemy = self._counts[not colour]
        total = self.material_total(colour)
        enemy_total = self.material_total(not colour)
        denominator = total + enemy_total
        bishops = self.pieces(colour, chess.BISHOP)
        light = sum(1 for square in bishops if _square_colour(square) == 0)
        rook_diff = own[chess.ROOK] - enemy[chess.ROOK]
        minor_diff = (
            own[chess.KNIGHT]
            + own[chess.BISHOP]
            - enemy[chess.KNIGHT]
            - enemy[chess.BISHOP]
        )
        if rook_diff >= 1 and minor_diff <= -1:
            exchange = 1
        elif rook_diff <= -1 and minor_diff >= 1:
            exchange = 2
        else:
            exchange = 0
        kingside = sum(
            PIECE_VALUES[self.piece(square).piece_type]
            for square in self.pieces(colour)
            if SQUARE_FILE[square] >= 4
        )
        queenside = sum(
            PIECE_VALUES[self.piece(square).piece_type]
            for square in self.pieces(colour)
            if SQUARE_FILE[square] < 4
        )
        return {
            "MAT-01": total,
            "MAT-03": sum(
                own[piece_type]
                for piece_type in PIECE_ORDER
                if piece_type != chess.PAWN
            ),
            "MAT-04": own[chess.PAWN],
            "MAT-05": tuple(own[piece_type] for piece_type in PIECE_ORDER),
            "MAT-06": int(own[chess.BISHOP] >= 2),
            "MAT-07": own[chess.BISHOP],
            "MAT-08": (light, len(bishops) - light),
            "MAT-11": own[chess.KNIGHT],
            "MAT-12": own[chess.ROOK],
            "MAT-13": own[chess.QUEEN],
            "MAT-14": own[chess.ROOK] + own[chess.QUEEN],
            "MAT-15": own[chess.KNIGHT] + own[chess.BISHOP],
            "MAT-16": exchange,
            "MAT-17": int(own[chess.QUEEN] >= 1),
            "MAT-18": total / denominator if denominator else 0.5,
            "MAT-19": kingside,
            "MAT-20": queenside,
            "MAT-21": int(own[chess.QUEEN] >= 2),
        }

    def king_motifs(self, colour: bool) -> dict[str, Any]:
        king = self.king_square(colour)
        enemy = not colour
        ring = set(chess.SquareSet(chess.BB_KING_ATTACKS[king]))
        attackers = self.attackers_of(king, enemy)
        attacker_types = {piece_type: 0 for piece_type in PIECE_ORDER}
        for square in attackers:
            attacker_types[self.piece(square).piece_type] += 1
        attack_weight = sum(
            PIECE_VALUES[self.piece(square).piece_type] for square in attackers
        )
        near_own = sum(
            1
            for square in self.pieces(colour)
            if square != king and SQUARE_DISTANCE[square][king] <= 2
        )
        near_enemy = sum(
            1 for square in self.pieces(enemy) if SQUARE_DISTANCE[square][king] <= 2
        )
        ring_occupied = sum(1 for square in ring if square in self._pieces[colour])
        ring_attacked = len(ring & self.attacked(enemy))
        defended_ring: set[int] = set()
        for square in self.pieces(colour):
            if square == king:
                continue
            defended_ring.update(self.attack_squares(square))
        pawn_defended_ring = set()
        for pawn in self.pawns(colour):
            pawn_defended_ring.update(self.attack_squares(pawn))
        holes = ring - set(self._pieces[colour]) - defended_ring
        shield = self.shield_squares(colour)
        shield_pawns = sum(
            1
            for square in shield
            if self.piece_at(square) is not None
            and self.piece(square).piece_type == chess.PAWN
            and self.piece(square).color == colour
        )
        king_file = SQUARE_FILE[king]
        own_pawns_on_file = any(
            SQUARE_FILE[pawn] == king_file for pawn in self.pawns(colour)
        )
        enemy_pawns_on_file = any(
            SQUARE_FILE[pawn] == king_file for pawn in self.pawns(enemy)
        )
        front = self.advance(king, colour)
        front_pawn = (
            front is not None
            and self.piece_at(front) is not None
            and self.piece(front).piece_type == chess.PAWN
            and self.piece(front).color == colour
        )
        enemy_attacks = self.attacked(enemy)
        escape = sum(1 for square in self.pseudo(king) if square not in enemy_attacks)
        central = 2 <= SQUARE_FILE[king] <= 5 and 2 <= SQUARE_RANK[king] <= 5
        castled = (colour == chess.WHITE and king in (chess.G1, chess.C1)) or (
            colour == chess.BLACK and king in (chess.G8, chess.C8)
        )
        home = (colour == chess.WHITE and king in (chess.E1, chess.D1)) or (
            colour == chess.BLACK and king in (chess.E8, chess.D8)
        )
        on_edge = SQUARE_FILE[king] in (0, 7) or SQUARE_RANK[king] in (0, 7)
        side = KING_KINGSIDE if SQUARE_FILE[king] >= 4 else KING_QUEENSIDE
        queen_near = any(
            SQUARE_DISTANCE[queen][king] <= 2
            for queen in self.pieces(colour, chess.QUEEN)
        )
        smothered = all(
            self.piece_at(square) is not None and self.piece(square).color == colour
            for square in ring
        )
        return {
            "KIN-01": int(bool(attackers)),
            "KIN-02": len(attackers),
            "KIN-03": attack_weight,
            "KIN-04": tuple(
                attacker_types[piece_type]
                for piece_type in (
                    chess.PAWN,
                    chess.KNIGHT,
                    chess.BISHOP,
                    chess.ROOK,
                    chess.QUEEN,
                )
            ),
            "KIN-05": int(len(attackers) >= 2),
            "KIN-06": near_own,
            "KIN-07": near_enemy,
            "KIN-08": ring_occupied,
            "KIN-09": ring_attacked,
            "KIN-10": len(ring & defended_ring),
            "KIN-11": len(ring & pawn_defended_ring),
            "KIN-12": len(holes),
            "KIN-13": shield_pawns,
            "KIN-14": len(shield) - shield_pawns,
            "KIN-15": int(castled),
            "KIN-16": int(home),
            "KIN-17": int(central),
            "KIN-18": int(on_edge),
            "KIN-19": side,
            "KIN-22": int(not own_pawns_on_file),
            "KIN-23": int(not own_pawns_on_file and enemy_pawns_on_file),
            "KIN-24": int(front_pawn),
            "KIN-25": int(
                any(
                    SQUARE_FILE[rook] == king_file
                    for rook in self.pieces(colour, chess.ROOK)
                )
            ),
            "KIN-26": int(
                any(
                    SQUARE_FILE[piece] == king_file
                    for piece in self.pieces(enemy)
                    if self.piece(piece).piece_type in (chess.ROOK, chess.QUEEN)
                )
            ),
            "KIN-27": escape,
            "KIN-28": len(self.pseudo(king)),
            "KIN-29": int(queen_near),
            "KIN-30": int(self.back_rank_weak(colour)),
            "KIN-31": int(self.has_luft(colour)),
            "KIN-32": int(smothered),
        }

    def pawn_motifs(self, colour: bool) -> dict[str, Any]:
        pawns = self.pawns(colour)
        enemy_pawns = self.pawns(not colour)
        file_counts = {file: 0 for file in range(8)}
        for pawn in pawns:
            file_counts[SQUARE_FILE[pawn]] += 1
        doubled = sum(max(0, count - 1) for count in file_counts.values())
        isolated = sum(1 for pawn in pawns if self.is_isolated(pawn, colour))
        backward = sum(1 for pawn in pawns if self.is_backward(pawn, colour))
        passed = [pawn for pawn in pawns if self.is_passed(pawn, colour)]
        connected = sum(1 for pawn in pawns if self.is_connected(pawn, colour))
        components = self.pawn_components(colour)
        chains = sum(1 for size in components if size >= 2)
        longest = max((size for size in components if size >= 2), default=0)
        in_chains = sum(size for size in components if size >= 2)
        islands = 0
        files = sorted({SQUARE_FILE[pawn] for pawn in pawns})
        if files:
            islands = 1
            for previous, current in zip(files, files[1:]):
                if current - previous > 1:
                    islands += 1
        own_queenside = sum(1 for pawn in pawns if SQUARE_FILE[pawn] < 4)
        enemy_queenside = sum(1 for pawn in enemy_pawns if SQUARE_FILE[pawn] < 4)
        own_kingside = sum(1 for pawn in pawns if SQUARE_FILE[pawn] >= 4)
        enemy_kingside = sum(1 for pawn in enemy_pawns if SQUARE_FILE[pawn] >= 4)
        central = sum(
            1
            for pawn in pawns
            if SQUARE_FILE[pawn] in (3, 4) and self.rel_rank(pawn, colour) == 4
        )
        central_duo = (
            sum(
                1
                for pawn in pawns
                if SQUARE_FILE[pawn] in (3, 4) and self.rel_rank(pawn, colour) == 4
            )
            == 2
        )
        in_centre = sum(1 for pawn in pawns if pawn in _CENTRE_SQUARES)
        advanced = sum(1 for pawn in pawns if self.rel_rank(pawn, colour) >= 5)
        on_seventh = sum(1 for pawn in pawns if self.rel_rank(pawn, colour) == 7)
        on_sixth = sum(1 for pawn in pawns if self.rel_rank(pawn, colour) == 6)
        edge = sum(1 for pawn in pawns if SQUARE_FILE[pawn] in (0, 7))
        tension = 0
        for pawn in pawns:
            attacked = any(
                self.attacks(enemy_pawn) & (1 << pawn) for enemy_pawn in enemy_pawns
            )
            attacks_enemy = any(
                self.piece_at(target) is not None
                and self.piece(target).color != colour
                and self.piece(target).piece_type == chess.PAWN
                for target in self.attack_squares(pawn)
            )
            if attacked and attacks_enemy:
                tension += 1
        hanging_duo = 0
        rank_four = [pawn for pawn in pawns if self.rel_rank(pawn, colour) == 4]
        for first, second in combinations(rank_four, 2):
            if (
                SQUARE_RANK[first] == SQUARE_RANK[second]
                and abs(SQUARE_FILE[first] - SQUARE_FILE[second]) == 1
                and not self.is_pawn_defended(first, colour)
                and not self.is_pawn_defended(second, colour)
            ):
                hanging_duo = 1
                break
        holes = 0
        for square in chess.SQUARES:
            rel_rank = self.rel_rank(square, colour)
            if not 2 <= rel_rank <= 6:
                continue
            occupant = self.piece_at(square)
            if occupant is not None and occupant.color == colour:
                continue
            file = SQUARE_FILE[square]
            rank = SQUARE_RANK[square]
            can_defend = False
            for pawn in pawns:
                if abs(SQUARE_FILE[pawn] - file) != 1:
                    continue
                pawn_rank = SQUARE_RANK[pawn]
                if colour == chess.WHITE and pawn_rank < rank:
                    can_defend = True
                if colour == chess.BLACK and pawn_rank > rank:
                    can_defend = True
            if not can_defend:
                holes += 1
        outpost = any(self.is_outpost_square(pawn, colour) for pawn in pawns)
        pawn_break = 0
        for pawn in pawns:
            for target in self.attack_squares(pawn):
                occupant = self.piece_at(target)
                if (
                    occupant is not None
                    and occupant.color != colour
                    and occupant.piece_type == chess.PAWN
                ):
                    pawn_break = 1
                    break
            if pawn_break:
                break
            target = self.advance(pawn, colour)
            if target is None or self.piece_at(target) is not None:
                continue
            file = SQUARE_FILE[pawn]
            remaining = any(
                SQUARE_FILE[other] == file and other != pawn
                for other in self.pawns(colour) + self.pawns(not colour)
            )
            if not remaining:
                pawn_break = 1
                break
        enemy_king_file = SQUARE_FILE[self.king_square(not colour)]
        storm = sum(
            1
            for pawn in pawns
            if 4 <= self.rel_rank(pawn, colour) <= 6
            and abs(SQUARE_FILE[pawn] - enemy_king_file) <= 2
        )
        colour_counts = [0, 0]
        for pawn in pawns:
            colour_counts[_square_colour(pawn)] += 1
        doubled_isolated = sum(
            1
            for pawn in pawns
            if file_counts[SQUARE_FILE[pawn]] > 1 and self.is_isolated(pawn, colour)
        )
        blocking = set()
        for bishop in self.pieces(colour, chess.BISHOP):
            for pawn in pawns:
                if abs(SQUARE_FILE[bishop] - SQUARE_FILE[pawn]) == abs(
                    SQUARE_RANK[bishop] - SQUARE_RANK[pawn]
                ):
                    blocking.add(pawn)
        candidates = sum(1 for pawn in pawns if self.is_candidate_passed(pawn, colour))
        protected = sum(1 for pawn in passed if self.is_pawn_defended(pawn, colour))
        blocked = 0
        for pawn in passed:
            target = self.advance(pawn, colour)
            if target is None:
                continue
            occupant = self.piece_at(target)
            if occupant is not None and occupant.color != colour:
                blocked += 1
        passed_rank = (
            max(self.rel_rank(pawn, colour) for pawn in passed) if passed else 0
        )
        return {
            "PAW-01": isolated,
            "PAW-02": int(isolated > 0),
            "PAW-03": doubled,
            "PAW-04": int(doubled > 0),
            "PAW-05": int(any(count >= 3 for count in file_counts.values())),
            "PAW-06": backward,
            "PAW-07": len(passed),
            "PAW-08": passed_rank,
            "PAW-09": protected,
            "PAW-10": blocked,
            "PAW-11": candidates,
            "PAW-12": connected,
            "PAW-13": chains,
            "PAW-14": longest,
            "PAW-15": in_chains,
            "PAW-16": islands,
            "PAW-17": int(own_queenside > enemy_queenside),
            "PAW-18": int(own_kingside > enemy_kingside),
            "PAW-19": central,
            "PAW-20": int(central_duo),
            "PAW-21": in_centre,
            "PAW-22": advanced,
            "PAW-23": on_seventh,
            "PAW-24": on_sixth,
            "PAW-25": edge,
            "PAW-26": tension,
            "PAW-27": hanging_duo,
            "PAW-28": isolated + doubled + backward,
            "PAW-29": holes,
            "PAW-30": int(outpost),
            "PAW-31": pawn_break,
            "PAW-32": storm,
            "PAW-33": tuple(colour_counts),
            "PAW-34": doubled_isolated,
            "PAW-35": len(blocking),
        }

    def is_candidate_passed(self, square: int, colour: bool) -> bool:
        if self.is_passed(square, colour):
            return False
        file = SQUARE_FILE[square]
        rank = SQUARE_RANK[square]
        support = sum(
            1
            for pawn in self.pawns(colour)
            if pawn != square and abs(SQUARE_FILE[pawn] - file) <= 1
        )
        blockers = 0
        for pawn in self.pawns(not colour):
            if abs(SQUARE_FILE[pawn] - file) > 1:
                continue
            pawn_rank = SQUARE_RANK[pawn]
            ahead = pawn_rank > rank if colour == chess.WHITE else pawn_rank < rank
            if ahead:
                blockers += 1
        return support >= blockers

    def activity_motifs(self, colour: bool) -> dict[str, Any]:
        knights = self.pieces(colour, chess.KNIGHT)
        bishops = self.pieces(colour, chess.BISHOP)
        rooks = self.pieces(colour, chess.ROOK)
        queen = self.pieces(colour, chess.QUEEN)
        undeveloped_knights = sum(
            1 for square in knights if self.on_home_square(square, colour)
        )
        undeveloped_bishops = sum(
            1 for square in bishops if self.on_home_square(square, colour)
        )
        enemy = not colour
        knight_valuable: dict[int, int] = {}
        knight_attacked: dict[int, int] = {}
        knight_value = 0
        for knight in knights:
            attacked = [
                target
                for target in self.attack_squares(knight)
                if self.piece_at(target) is not None
                and self.piece(target).color == enemy
            ]
            valuable = [
                target
                for target in attacked
                if PIECE_VALUES[self.piece(target).piece_type] >= 3
            ]
            knight_attacked[knight] = len(attacked)
            knight_valuable[knight] = len(valuable)
            knight_value += sum(
                PIECE_VALUES[self.piece(target).piece_type] for target in attacked
            )
        knight_fork = 0
        for knight in knights:
            attacked = knight_attacked[knight]
            valuable = knight_valuable[knight]
            king_attacked = any(
                self.piece(target).piece_type == chess.KING
                for target in self.attack_squares(knight)
                if self.piece_at(target) is not None
                and self.piece(target).color == enemy
            )
            if valuable >= 2 or (king_attacked and attacked >= 2):
                knight_fork = 1
                break
        mobility = self.pseudo_by_type(colour)
        open_files = {
            file
            for file in range(8)
            if not any(
                SQUARE_FILE[pawn] == file
                for pawn in self.pawns(colour) + self.pawns(enemy)
            )
        }
        open_rooks = [rook for rook in rooks if SQUARE_FILE[rook] in open_files]
        semi_open = {
            file
            for file in range(8)
            if not any(SQUARE_FILE[pawn] == file for pawn in self.pawns(colour))
            and any(SQUARE_FILE[pawn] == file for pawn in self.pawns(enemy))
        }
        doubled_rooks = sum(
            1
            for rook in rooks
            if sum(1 for other in rooks if SQUARE_FILE[other] == SQUARE_FILE[rook]) >= 2
        )
        connected_rooks = 0
        for first, second in combinations(rooks, 2):
            if SQUARE_RANK[first] != SQUARE_RANK[second]:
                continue
            between = chess.SquareSet(chess.between(first, second))
            if not any(self.piece_at(square) is not None for square in between):
                connected_rooks = 1
                break
        passed = [pawn for pawn in self.pawns(colour) if self.is_passed(pawn, colour)]
        rook_behind = 0
        for rook in rooks:
            for pawn in passed:
                if SQUARE_FILE[rook] != SQUARE_FILE[pawn]:
                    continue
                behind = (
                    SQUARE_RANK[rook] < SQUARE_RANK[pawn]
                    if colour == chess.WHITE
                    else SQUARE_RANK[rook] > SQUARE_RANK[pawn]
                )
                if behind:
                    rook_behind = 1
                    break
            if rook_behind:
                break
        enemy_king = self.king_square(enemy)
        enemy_king_file = SQUARE_FILE[enemy_king]
        enemy_king_rank = SQUARE_RANK[enemy_king]
        rook_opposite = int(
            any(
                SQUARE_FILE[rook] == enemy_king_file
                or SQUARE_RANK[rook] == enemy_king_rank
                for rook in rooks
            )
        )
        long_diagonal = int(
            any(self.bishop_long_diagonal(bishop, colour) for bishop in bishops)
        )
        fianchetto = 0
        for bishop in bishops:
            if colour == chess.WHITE and (bishop in (chess.B2, chess.G2)):
                fianchetto = 1
            if colour == chess.BLACK and (bishop in (chess.B7, chess.G7)):
                fianchetto = 1
            if fianchetto:
                break
        outside_chain = 0
        for bishop in bishops:
            directions = (
                ((1, 1), (1, -1)) if colour == chess.WHITE else ((-1, 1), (-1, -1))
            )
            blocked = False
            for df, dr in directions:
                first = self.first_blocker(bishop, df, dr)
                if (
                    first >= 0
                    and self.piece(first).piece_type == chess.PAWN
                    and self.piece(first).color == colour
                ):
                    blocked = True
                    break
            if not blocked:
                outside_chain = 1
                break
        pawn_colours = [0, 0]
        for pawn in self.pawns(colour):
            pawn_colours[_square_colour(pawn)] += 1
        good_bishop = 0
        bad_bishop = 0
        for bishop in bishops:
            own_colour = _square_colour(bishop)
            opposite = 1 - own_colour
            if pawn_colours[opposite] > pawn_colours[own_colour]:
                good_bishop = 1
            if pawn_colours[own_colour] > pawn_colours[opposite]:
                bad_bishop = 1
        home_pieces = sum(
            1
            for square in self.pieces(colour)
            if self.piece(square).piece_type != chess.KING
            and self.on_home_square(square, colour)
        )
        queen_developed = int(bool(queen) and not self.on_home_square(queen[0], colour))
        trapped = sum(
            1
            for square in self.pieces(colour)
            if self.piece(square).piece_type not in (chess.PAWN, chess.KING)
            and len(self.pseudo(square)) <= 1
        )
        enemy_half = sum(
            1 for square in self.pieces(colour) if self.rel_rank(square, colour) >= 5
        )
        enemy_attacks = self.attacked(enemy)
        undefended = 0
        defended = 0
        for square in self.pieces(colour):
            if self.piece(square).piece_type == chess.KING:
                continue
            attacked = square in enemy_attacks
            supported = self.is_attacked_by(square, colour)
            if attacked and not supported:
                undefended += 1
            if supported:
                defended += 1
        batteries = 0
        sliders = [
            square
            for square in self.pieces(colour)
            if self.piece(square).piece_type in _SLIDERS
        ]
        for first, second in combinations(sliders, 2):
            aligned = (
                SQUARE_RANK[first] == SQUARE_RANK[second]
                or SQUARE_FILE[first] == SQUARE_FILE[second]
                or abs(SQUARE_FILE[first] - SQUARE_FILE[second])
                == abs(SQUARE_RANK[first] - SQUARE_RANK[second])
            )
            if not aligned:
                continue
            between = chess.SquareSet(chess.between(first, second))
            if not any(self.piece_at(square) is not None for square in between):
                batteries += 1
        distance_pieces = [
            square
            for square in self.pieces(colour)
            if self.piece(square).piece_type != chess.KING
        ]
        average_distance = (
            sum(SQUARE_DISTANCE[square][enemy_king] for square in distance_pieces)
            / len(distance_pieces)
            if distance_pieces
            else 0.0
        )
        return {
            "ACT-01": undeveloped_knights + undeveloped_bishops,
            "ACT-02": undeveloped_knights,
            "ACT-03": undeveloped_bishops,
            "ACT-04": len(knights)
            + len(bishops)
            - undeveloped_knights
            - undeveloped_bishops,
            "ACT-05": int(any(SQUARE_FILE[knight] in (0, 7) for knight in knights)),
            "ACT-06": int(
                any(
                    SQUARE_FILE[knight] in (0, 7) or SQUARE_RANK[knight] in (0, 7)
                    for knight in knights
                )
            ),
            "ACT-07": int(
                any(self.rel_rank(knight, colour) == 3 for knight in knights)
            ),
            "ACT-08": int(
                any(
                    2 <= SQUARE_FILE[knight] <= 5 and 2 <= SQUARE_RANK[knight] <= 5
                    for knight in knights
                )
            ),
            "ACT-09": int(
                any(self.is_outpost_square(knight, colour) for knight in knights)
            ),
            "ACT-10": int(
                any(
                    self.is_outpost_square(knight, colour)
                    and 5 <= self.rel_rank(knight, colour) <= 6
                    for knight in knights
                )
            ),
            "ACT-11": sum(1 for knight in knights if knight_attacked[knight] >= 2),
            "ACT-12": sum(1 for knight in knights if knight_valuable[knight] >= 2),
            "ACT-13": knight_value,
            "ACT-14": knight_fork,
            "ACT-15": tuple(mobility[piece_type] for piece_type in PIECE_ORDER),
            "ACT-16": sum(mobility.values()),
            "ACT-17": len(open_rooks),
            "ACT-18": sum(1 for rook in rooks if SQUARE_FILE[rook] in semi_open),
            "ACT-19": len(open_rooks),
            "ACT-20": sum(1 for rook in rooks if self.rel_rank(rook, colour) == 7),
            "ACT-21": doubled_rooks,
            "ACT-22": connected_rooks,
            "ACT-23": rook_behind,
            "ACT-24": rook_opposite,
            "ACT-25": long_diagonal,
            "ACT-26": fianchetto,
            "ACT-27": outside_chain,
            "ACT-28": good_bishop,
            "ACT-29": bad_bishop,
            "ACT-30": home_pieces,
            "ACT-31": queen_developed,
            "ACT-32": trapped,
            "ACT-33": enemy_half,
            "ACT-34": undefended,
            "ACT-35": defended,
            "ACT-36": batteries,
            "ACT-37": average_distance,
        }

    def on_home_square(self, square: int, colour: bool) -> bool:
        file = SQUARE_FILE[square]
        rank = SQUARE_RANK[square]
        piece_type = self.piece(square).piece_type
        home_rank = 0 if colour == chess.WHITE else 7
        if piece_type == chess.PAWN:
            return rank == (1 if colour == chess.WHITE else 6)
        if piece_type == chess.KNIGHT:
            return rank == home_rank and file in (1, 6)
        if piece_type == chess.BISHOP:
            return rank == home_rank and file in (2, 5)
        if piece_type == chess.ROOK:
            return rank == home_rank and file in (0, 7)
        if piece_type == chess.QUEEN:
            return rank == home_rank and file == 3
        if piece_type == chess.KING:
            return rank == home_rank and file == 4
        return False

    def line_motifs(self, colour: bool) -> dict[str, Any]:
        enemy = not colour
        own_pawn_files = {SQUARE_FILE[pawn] for pawn in self.pawns(colour)}
        enemy_pawn_files = {SQUARE_FILE[pawn] for pawn in self.pawns(enemy)}
        half_open = {
            file
            for file in range(8)
            if file not in own_pawn_files and file in enemy_pawn_files
        }
        open_files = {
            file for file in range(8) if file not in own_pawn_files | enemy_pawn_files
        }
        heavy = [
            square
            for square in self.pieces(colour)
            if self.piece(square).piece_type in (chess.ROOK, chess.QUEEN)
        ]
        heavy_open = [square for square in heavy if SQUARE_FILE[square] in open_files]
        bishops = self.pieces(colour, chess.BISHOP)
        bishop_open = 0
        for bishop in bishops:
            blocked = False
            for df, dr in _DIAGONAL:
                first = self.first_blocker(bishop, df, dr)
                if first >= 0 and self.piece(first).piece_type == chess.PAWN:
                    blocked = True
                    break
            if not blocked:
                bishop_open += 1
        attacked = self.attacked(colour)
        colour_control = [0, 0]
        for square in attacked:
            colour_control[_square_colour(square)] += 1
        pawn_colours = [0, 0]
        for pawn in self.pawns(colour):
            pawn_colours[_square_colour(pawn)] += 1
        weak_colour = 0
        if pawn_colours[0] > pawn_colours[1] and colour_control[1] < colour_control[0]:
            weak_colour = 1
        if pawn_colours[1] > pawn_colours[0] and colour_control[0] < colour_control[1]:
            weak_colour = 1
        outposts = sum(
            1
            for square in chess.SQUARES
            if self.is_outpost_square(square, colour) and self.piece_at(square) is None
        )
        attacker_counts = {
            square: len(attackers)
            for square, attackers in self.attackers_by_square(colour).items()
        }
        max_attackers = max(attacker_counts.values(), default=0)
        defender_counts = [attacker_counts[square] for square in self.pieces(colour)]
        max_defenders = max(defender_counts, default=0)
        enemy_attackers = self.attackers_by_square(enemy)
        max_net = max(
            attacker_counts[square] - len(enemy_attackers[square])
            for square in chess.SQUARES
        )
        two_plus = sum(1 for count in attacker_counts.values() if count >= 2)
        three_plus = sum(1 for count in attacker_counts.values() if count >= 3)
        controlled = len(self.attacked(colour, exclude_own=True))
        pins = self.pin_info(colour)
        pinned_squares = {square for square, _ in pins}
        pins_to_king = len(
            {
                square
                for square, target in pins
                if self.piece(target).piece_type == chess.KING
            }
        )
        pins_to_queen = len(
            {
                square
                for square, target in pins
                if self.piece(target).piece_type == chess.QUEEN
            }
        )
        through = self.through_attacks(colour)
        skewers = len(
            {
                square
                for square, front, back in through
                if PIECE_VALUES[self.piece(front).piece_type]
                >= PIECE_VALUES[self.piece(back).piece_type]
            }
        )
        xray = len({square for square, _, _ in through})
        enemy_king = self.king_square(enemy)
        line_to_king = 0
        for square in self.pieces(colour):
            piece = self.piece(square)
            if piece.piece_type not in _SLIDERS:
                continue
            directions: tuple[tuple[int, int], ...] = ()
            if piece.piece_type in (chess.ROOK, chess.QUEEN):
                directions += _ORTHOGONAL
            if piece.piece_type in (chess.BISHOP, chess.QUEEN):
                directions += _DIAGONAL
            for df, dr in directions:
                ray = self.ray(square, df, dr)
                for index, (target, _) in enumerate(ray):
                    if target == enemy_king and index <= 1:
                        line_to_king += 1
                        break
        discovered_check = 0
        for square in self.pieces(colour):
            piece = self.piece(square)
            if piece.piece_type not in _SLIDERS:
                continue
            directions = ()
            if piece.piece_type in (chess.ROOK, chess.QUEEN):
                directions += _ORTHOGONAL
            if piece.piece_type in (chess.BISHOP, chess.QUEEN):
                directions += _DIAGONAL
            for df, dr in directions:
                ray = self.ray(square, df, dr)
                if (
                    len(ray) >= 2
                    and ray[0][1].color == colour
                    and ray[1][0] == enemy_king
                ):
                    discovered_check = 1
                    break
            if discovered_check:
                break
        back_rank = 7 if colour == chess.WHITE else 0
        back_rank_control = 0
        for square in heavy:
            if any(
                SQUARE_RANK[target] == back_rank
                for target in self.attack_squares(square)
            ):
                back_rank_control = 1
                break
        seventh = 0
        for square in heavy:
            if self.rel_rank(square, colour) == 7 or any(
                self.rel_rank(target, colour) == 7
                for target in self.attack_squares(square)
            ):
                seventh = 1
                break
        return {
            "LIN-02": len(half_open),
            "LIN-04": len({SQUARE_FILE[square] for square in heavy_open}),
            "LIN-05": len(heavy_open),
            "LIN-07": bishop_open,
            "LIN-08": tuple(colour_control),
            "LIN-09": weak_colour,
            "LIN-10": outposts,
            "LIN-11": max_attackers,
            "LIN-12": max_defenders,
            "LIN-13": max_net,
            "LIN-14": two_plus,
            "LIN-15": three_plus,
            "LIN-17": controlled,
            "LIN-18": len(pinned_squares),
            "LIN-19": pins_to_king,
            "LIN-20": pins_to_queen,
            "LIN-21": skewers,
            "LIN-22": xray,
            "LIN-23": line_to_king,
            "LIN-24": discovered_check,
            "LIN-25": back_rank_control,
            "LIN-26": seventh,
        }

    def tactics_motifs(self, colour: bool) -> dict[str, Any]:
        enemy = not colour
        en_prise = sum(
            1
            for square in self.pieces(colour)
            if self.piece(square).piece_type != chess.KING
            and self.is_en_prise(square, colour)
        )
        hanging = 0
        attacked_pieces = 0
        defended_under_attack = 0
        for square in self.pieces(colour):
            attacked = self.is_attacked_by(square, enemy)
            defended = self.is_attacked_by(square, colour)
            if attacked:
                attacked_pieces += 1
            if (
                attacked
                and not defended
                and self.piece(square).piece_type != chess.KING
            ):
                hanging += 1
            if attacked and defended:
                defended_under_attack += 1
        attacked_queen = int(
            any(
                self.is_attacked_by(square, enemy)
                for square in self.pieces(colour, chess.QUEEN)
            )
        )
        attacked_rook = int(
            any(
                self.is_attacked_by(square, enemy)
                for square in self.pieces(colour, chess.ROOK)
            )
        )
        attacked_minor = int(
            any(
                self.is_attacked_by(square, enemy)
                for square in self.pieces(colour, chess.KNIGHT)
                + self.pieces(colour, chess.BISHOP)
            )
        )
        attacked_pawns = sum(
            1 for square in self.pawns(colour) if self.is_attacked_by(square, enemy)
        )
        forks = 0
        for square in self.pieces(colour):
            if self.piece(square).piece_type == chess.KING:
                continue
            target_squares = [
                target
                for target in self.attack_squares(square)
                if self.piece_at(target) is not None
                and self.piece(target).color == enemy
            ]
            valuable = [
                target
                for target in target_squares
                if PIECE_VALUES[self.piece(target).piece_type] >= 3
            ]
            king_attacked = any(
                self.piece(target).piece_type == chess.KING for target in target_squares
            )
            if len(valuable) >= 2 or (king_attacked and len(target_squares) >= 2):
                forks += 1
        double_attacks = 0
        for square in self.pieces(colour):
            targets = [
                target
                for target in self.attack_squares(square)
                if self.piece_at(target) is not None
                and self.piece(target).color == enemy
            ]
            if len(targets) >= 2:
                double_attacks += 1
        for target in self.pieces(enemy):
            if self.attacker_count(target, colour) >= 2:
                double_attacks += 1
        discovered = 0
        for square in self.pieces(colour):
            piece = self.piece(square)
            if piece.piece_type not in _SLIDERS:
                continue
            directions: tuple[tuple[int, int], ...] = ()
            if piece.piece_type in (chess.ROOK, chess.QUEEN):
                directions += _ORTHOGONAL
            if piece.piece_type in (chess.BISHOP, chess.QUEEN):
                directions += _DIAGONAL
            for df, dr in directions:
                ray = self.ray(square, df, dr)
                if (
                    len(ray) >= 2
                    and ray[0][1].color == colour
                    and ray[1][1].color == enemy
                ):
                    discovered += 1
        attacked_c = {
            square
            for square in self.pieces(colour)
            if self.is_attacked_by(square, enemy)
        }
        overloaded = 0
        for defender in self.pieces(colour):
            defended = sum(
                1
                for target in self.attack_squares(defender)
                if target in attacked_c
                and target != defender
                and self.piece_at(target) is not None
                and self.piece(target).color == colour
            )
            if defended >= 2:
                overloaded += 1
        threats = sum(
            1
            for square in self.pieces(enemy)
            if self.piece(square).piece_type != chess.KING
            and self.is_en_prise(square, enemy)
        )
        return {
            "TAC-06": en_prise,
            "TAC-07": hanging,
            "TAC-08": attacked_pieces,
            "TAC-09": attacked_queen,
            "TAC-10": attacked_rook,
            "TAC-11": attacked_minor,
            "TAC-12": attacked_pawns,
            "TAC-13": defended_under_attack,
            "TAC-14": forks,
            "TAC-15": double_attacks,
            "TAC-16": discovered,
            "TAC-17": overloaded,
            "TAC-18": threats,
            "TAC-19": threats - en_prise,
        }

    def space_motifs(self, colour: bool) -> dict[str, Any]:
        enemy = not colour
        attacked = self.attacked(colour)
        centre_control = sum(1 for square in _CENTRE_SQUARES if square in attacked)
        centre_occupancy = sum(
            1 for square in self.pieces(colour) if square in _CENTRE_SQUARES
        )
        centre_pawns = sum(1 for pawn in self.pawns(colour) if pawn in _CENTRE_SQUARES)
        space = sum(
            1
            for square in self.attacked(colour, exclude_own=True)
            if self.rel_rank(square, colour) >= 5
        )
        enemy_half = sum(
            1 for square in self.pieces(colour) if self.rel_rank(square, colour) >= 5
        )
        penetration = sum(
            1 for square in self.pieces(colour) if self.rel_rank(square, colour) >= 6
        )
        kingside = sum(1 for square in self.pieces(colour) if SQUARE_FILE[square] >= 4)
        queenside = sum(1 for square in self.pieces(colour) if SQUARE_FILE[square] < 4)
        enemy_king = self.king_square(enemy)
        enemy_ring = set(chess.SquareSet(chess.BB_KING_ATTACKS[enemy_king]))
        kingside_attackers = sum(
            1
            for square in self.pieces(colour)
            if set(self.attack_squares(square)) & enemy_ring
        )
        king = self.king_square(colour)
        distance_king = min(SQUARE_DISTANCE[king][square] for square in _CENTRE_SQUARES)
        queens = self.pieces(colour, chess.QUEEN)
        distance_queen = SQUARE_DISTANCE[queens[0]][enemy_king] if queens else 0
        pieces = self.pieces(colour)
        if len(pieces) >= 2:
            distances = [
                SQUARE_DISTANCE[first][second]
                for first, second in combinations(pieces, 2)
            ]
            compactness = sum(distances) / len(distances)
        else:
            compactness = 0.0
        ranks = [0] * 8
        for square in pieces:
            ranks[self.rel_rank(square, colour) - 1] += 1
        return {
            "SPA-01": centre_control,
            "SPA-02": centre_occupancy,
            "SPA-03": centre_pawns,
            "SPA-04": space,
            "SPA-06": enemy_half,
            "SPA-07": penetration,
            "SPA-08": kingside,
            "SPA-09": queenside,
            "SPA-10": kingside_attackers,
            "SPA-11": distance_king,
            "SPA-12": distance_queen,
            "SPA-13": compactness,
            "SPA-14": tuple(ranks),
        }

    def endgame_motifs(self, colour: bool) -> dict[str, Any]:
        king = self.king_square(colour)
        mobility = len(self.pseudo(king))
        distance = min(SQUARE_DISTANCE[king][square] for square in _CENTRE_SQUARES)
        activity = mobility + max(0, 4 - distance)
        return {"END-09": activity}

    # -- assembly ----------------------------------------------------------

    def per_colour(self, colour: bool) -> dict[str, Any]:
        values: dict[str, Any] = {}
        values.update(self.material_motifs(colour))
        values.update(self.king_motifs(colour))
        values.update(self.pawn_motifs(colour))
        values.update(self.activity_motifs(colour))
        values.update(self.line_motifs(colour))
        values.update(self.tactics_motifs(colour))
        values.update(self.space_motifs(colour))
        values.update(self.endgame_motifs(colour))
        return values

    def total_non_king(self) -> int:
        return sum(
            self._counts[colour][piece_type]
            for colour in (chess.WHITE, chess.BLACK)
            for piece_type in PIECE_ORDER
            if piece_type != chess.KING
        )

    def phase(self) -> int:
        total = self.total_non_king()
        if total >= _PHASE_OPENING_MIN_PIECES:
            return PHASE_OPENING
        if total >= _PHASE_MIDDLEGAME_MIN_PIECES:
            return PHASE_MIDDLEGAME
        return PHASE_ENDGAME

    def endgame_type(self) -> int:
        total = self.total_non_king()
        if total >= _PHASE_MIDDLEGAME_MIN_PIECES:
            return ENDGAME_NONE
        counts = {
            piece_type: self._counts[chess.WHITE][piece_type]
            + self._counts[chess.BLACK][piece_type]
            for piece_type in PIECE_ORDER
        }
        queens = counts[chess.QUEEN]
        rooks = counts[chess.ROOK]
        bishops = counts[chess.BISHOP]
        knights = counts[chess.KNIGHT]
        pawns = counts[chess.PAWN]
        minors = bishops + knights
        if queens == 1 and rooks == 0 and minors == 0 and pawns == 0:
            return ENDGAME_KQK
        if rooks == 1 and queens == 0 and minors == 0 and pawns == 0:
            return ENDGAME_KRK
        if pawns == 1 and queens == 0 and rooks == 0 and minors == 0:
            return ENDGAME_KPK
        if queens > 0:
            return ENDGAME_QUEEN
        if rooks > 0:
            return ENDGAME_ROOK
        if pawns > 0 and minors == 0:
            return ENDGAME_PAWN
        if minors == 1 and pawns == 0:
            return ENDGAME_MINOR_ONLY
        if minors > 0:
            return ENDGAME_MINOR
        return ENDGAME_OTHER

    def passed_pawn_race(self) -> bool:
        white = any(
            self.is_passed(pawn, chess.WHITE) for pawn in self.pawns(chess.WHITE)
        )
        black = any(
            self.is_passed(pawn, chess.BLACK) for pawn in self.pawns(chess.BLACK)
        )
        return white and black

    def pawn_race_tempo(self) -> int:
        colour = self.board.turn
        enemy = not colour
        own = [pawn for pawn in self.pawns(colour) if self.is_passed(pawn, colour)]
        other = [pawn for pawn in self.pawns(enemy) if self.is_passed(pawn, enemy)]
        if not own or not other:
            return 0
        own_steps = min(8 - self.rel_rank(pawn, colour) for pawn in own)
        other_steps = min(8 - self.rel_rank(pawn, enemy) for pawn in other)
        return int(own_steps < other_steps)

    def global_(self, per_colour: dict[bool, dict[str, Any]]) -> dict[str, Any]:
        white_counts = self._counts[chess.WHITE]
        black_counts = self._counts[chess.BLACK]
        total = self.total_non_king()
        white_bishops = self.pieces(chess.WHITE, chess.BISHOP)
        black_bishops = self.pieces(chess.BLACK, chess.BISHOP)
        opposite_bishops = 0
        same_bishops = 0
        if len(white_bishops) == 1 and len(black_bishops) == 1:
            if _square_colour(white_bishops[0]) != _square_colour(black_bishops[0]):
                opposite_bishops = 1
            else:
                same_bishops = 1
        white_king = self.king_square(chess.WHITE)
        black_king = self.king_square(chess.BLACK)
        file_gap = abs(SQUARE_FILE[white_king] - SQUARE_FILE[black_king])
        rank_gap = abs(SQUARE_RANK[white_king] - SQUARE_RANK[black_king])
        opposition = int(
            (file_gap == 0 and rank_gap == 2) or (rank_gap == 0 and file_gap == 2)
        )
        pawns = self.pawns(chess.WHITE) + self.pawns(chess.BLACK)
        pawn_files = {SQUARE_FILE[pawn] for pawn in pawns}
        open_files = sum(1 for file in range(8) if file not in pawn_files)
        white_pawn_files = {SQUARE_FILE[pawn] for pawn in self.pawns(chess.WHITE)}
        black_pawn_files = {SQUARE_FILE[pawn] for pawn in self.pawns(chess.BLACK)}
        closed_files = len(white_pawn_files & black_pawn_files)
        long_diagonals = (
            tuple(chess.square(index, index) for index in range(8)),
            tuple(chess.square(7 - index, index) for index in range(8)),
        )
        open_diagonals = sum(
            1
            for diagonal in long_diagonals
            if not any(
                self.piece_at(square) is not None
                and self.piece(square).piece_type == chess.PAWN
                for square in diagonal
            )
        )
        contested = len(self.attacked(chess.WHITE) & self.attacked(chess.BLACK))
        legal_moves = list(self.board.legal_moves)
        legal = len(legal_moves)
        captures = list(self.board.generate_legal_captures())
        checks = 0
        mate_in_one = 0
        for move in legal_moves:
            if not self.board.gives_check(move):
                continue
            checks += 1
            self.board.push(move)
            if self.board.is_checkmate():
                mate_in_one = 1
            self.board.pop()
        best_capture = 0
        exchange_available = 0
        for move in captures:
            captured = self.captured_value(move)
            best_capture = max(best_capture, captured)
            piece = self.piece_at(move.from_square)
            attacker_value = PIECE_VALUES[piece.piece_type] if piece is not None else 0
            if attacker_value <= captured:
                exchange_available = 1
        promotion_available = int(
            any(move.promotion is not None for move in legal_moves)
        )
        check_evasions = legal if self.board.is_check() else 0
        zugzwang = int(legal <= 3 and not self.board.is_check() and not captures)
        queens = white_counts[chess.QUEEN] + black_counts[chess.QUEEN]
        rooks = white_counts[chess.ROOK] + black_counts[chess.ROOK]
        knights = white_counts[chess.KNIGHT] + black_counts[chess.KNIGHT]
        bishops = white_counts[chess.BISHOP] + black_counts[chess.BISHOP]
        minors = knights + bishops
        pawns_count = white_counts[chess.PAWN] + black_counts[chess.PAWN]
        other_non_king = (
            white_counts[chess.PAWN]
            + white_counts[chess.KNIGHT]
            + white_counts[chess.BISHOP]
            + white_counts[chess.ROOK]
            + white_counts[chess.QUEEN]
            + black_counts[chess.PAWN]
            + black_counts[chess.KNIGHT]
            + black_counts[chess.BISHOP]
            + black_counts[chess.ROOK]
            + black_counts[chess.QUEEN]
        )
        return {
            "MAT-02": per_colour[chess.WHITE]["MAT-01"]
            - per_colour[chess.BLACK]["MAT-01"],
            "MAT-09": opposite_bishops,
            "MAT-10": same_bishops,
            "MAT-22": total,
            "KIN-20": opposition,
            "KIN-21": SQUARE_DISTANCE[white_king][black_king],
            "LIN-01": open_files,
            "LIN-03": closed_files,
            "LIN-06": open_diagonals,
            "LIN-16": contested,
            "TAC-01": legal,
            "TAC-02": len(captures),
            "TAC-03": checks,
            "TAC-04": mate_in_one,
            "TAC-05": best_capture,
            "TAC-21": exchange_available,
            "TAC-22": promotion_available,
            "TAC-23": check_evasions,
            "TAC-24": zugzwang,
            "SPA-05": per_colour[chess.WHITE]["SPA-04"]
            - per_colour[chess.BLACK]["SPA-04"],
            "STA-01": TURN_WHITE_CLASS if self.board.turn else TURN_BLACK_CLASS,
            "STA-02": castle_token(self.board) - CASTLE_BASE,
            "STA-03": ep_token(self.board) - EP_BASE,
            "STA-04": self.phase(),
            "STA-05": int(self.board.is_check()),
            "STA-06": int(self.board.is_checkmate()),
            "STA-07": int(self.board.is_stalemate()),
            "STA-08": int(self.board.is_insufficient_material()),
            "STA-09": int(
                self.board.is_checkmate()
                or self.board.is_stalemate()
                or self.board.is_insufficient_material()
            ),
            "END-01": self.endgame_type(),
            "END-02": int(pawns_count == 0),
            "END-03": int(total == 0),
            "END-04": int(queens == 0 and rooks == 0 and minors > 0),
            "END-05": int(rooks > 0 and queens == 0),
            "END-06": int(queens > 0 and total <= _REDUCED_MATERIAL_MAX_PIECES),
            "END-07": int(
                white_counts[chess.BISHOP] == 1
                and black_counts[chess.BISHOP] == 1
                and other_non_king == 2
                and _square_colour(white_bishops[0]) != _square_colour(black_bishops[0])
            ),
            "END-08": int(self.passed_pawn_race()),
            "END-10": self.pawn_race_tempo(),
        }

    def captured_value(self, move: chess.Move) -> int:
        if self.board.is_en_passant(move):
            return PIECE_VALUES[chess.PAWN]
        piece = self.piece_at(move.to_square)
        return PIECE_VALUES[piece.piece_type] if piece is not None else 0


def extract_features(
    board: chess.Board, schema: MotifSchema | None = None
) -> np.ndarray:
    """Compute the reference motif vector for one board."""
    if schema is None:
        schema = MotifSchema.default()
    computer = _MotifComputer(board)
    per_colour = {
        colour: computer.per_colour(colour) for colour in (chess.WHITE, chess.BLACK)
    }
    global_values = computer.global_(per_colour)
    values = np.empty(schema.n_features, dtype=np.float32)
    for index, channel in enumerate(schema.channels):
        if channel.scope is MotifScope.PER_COLOUR:
            if channel.colour is None:
                raise AssertionError("per-colour channel has no colour")
            source = per_colour[channel.colour]
        else:
            source = global_values
        raw = source[channel.motif_id]
        if channel.component and isinstance(raw, (list, tuple, np.ndarray)):
            value = raw[channel.component]
        elif isinstance(raw, (list, tuple, np.ndarray)):
            value = raw[0]
        else:
            value = raw
        values[index] = float(value)
    return values


_TOKEN_ENCODER = TokenStreamEncoder()


def extract_features_from_segment(
    segment: np.ndarray, schema: MotifSchema | None = None
) -> np.ndarray:
    """Compute the motif vector from one 67-token board segment."""
    board = _TOKEN_ENCODER.decode(np.asarray(segment, dtype=np.int16))
    return extract_features(board, schema)
