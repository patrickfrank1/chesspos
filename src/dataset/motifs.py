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
from typing import Any

import chess
import numpy as np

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
    def channels(self) -> int:
        """Number of flat channels contributed by this row."""
        colours = 2 if self.scope is MotifScope.PER_COLOUR else 1
        return colours * self.cardinality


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

    @property
    def motifs_by_id(self) -> dict[str, MotifSpec]:
        """Map motif id to its catalogue row."""
        return {motif.id: motif for motif in self.motifs}

    @property
    def channels(self) -> tuple[MotifChannel, ...]:
        """All flat channels in deterministic order."""
        channels: list[MotifChannel] = []
        for motif in self.motifs:
            if motif.scope is MotifScope.PER_COLOUR:
                for colour, colour_name in (
                    (chess.WHITE, "white"),
                    (chess.BLACK, "black"),
                ):
                    for component in range(motif.cardinality):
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
                for component in range(motif.cardinality):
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

    @property
    def n_features(self) -> int:
        """Total number of flat channels."""
        return sum(motif.channels for motif in self.motifs)

    @property
    def feature_names(self) -> tuple[str, ...]:
        """Human-readable names aligned with the feature vector."""
        return tuple(channel.name for channel in self.channels)

    @property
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
        if not 0 <= component < motif.cardinality:
            raise ValueError(
                f"Motif {motif_id!r} has {motif.cardinality} components; "
                f"got {component}"
            )

        cursor = 0
        for candidate in self.motifs:
            if candidate.id == motif_id:
                if candidate.scope is MotifScope.PER_COLOUR:
                    if colour is chess.WHITE:
                        return cursor + component
                    return cursor + candidate.cardinality + component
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


def extract_features(
    board: chess.Board, schema: MotifSchema | None = None
) -> np.ndarray:
    """Compute the reference motif vector for one board.

    Phase 1 placeholder: the schema is implemented first; the reference
    extractor lands in the next commit.
    """
    raise NotImplementedError("reference motif extractor is not implemented yet")
