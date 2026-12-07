"""Motif and piece-position reranking for semantic position search."""

from __future__ import annotations

import os
from collections import OrderedDict
from collections.abc import Mapping, Sequence
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass, field
from threading import Lock

import chess
import numpy as np

from src.dataset.motifs import (
    MotifKind,
    MotifSchema,
    extract_features,
    extract_features_from_segment,
)
from src.dataset.token_stream import piece_id
from src.search.codec import decode_position
from src.search.query import GameHit
from src.search.store import PositionHit

_EPSILON = 1e-9
_MAX_CACHE = 200_000

PIECE_TYPE_KEYS: dict[tuple[bool, int], str] = {
    (chess.WHITE, chess.PAWN): "white_pawn",
    (chess.WHITE, chess.KNIGHT): "white_knight",
    (chess.WHITE, chess.BISHOP): "white_bishop",
    (chess.WHITE, chess.ROOK): "white_rook",
    (chess.WHITE, chess.QUEEN): "white_queen",
    (chess.WHITE, chess.KING): "white_king",
    (chess.BLACK, chess.PAWN): "black_pawn",
    (chess.BLACK, chess.KNIGHT): "black_knight",
    (chess.BLACK, chess.BISHOP): "black_bishop",
    (chess.BLACK, chess.ROOK): "black_rook",
    (chess.BLACK, chess.QUEEN): "black_queen",
    (chess.BLACK, chess.KING): "black_king",
}

PIECE_TYPE_LABELS: dict[str, str] = {
    "white_pawn": "White pawn",
    "white_knight": "White knight",
    "white_bishop": "White bishop",
    "white_rook": "White rook",
    "white_queen": "White queen",
    "white_king": "White king",
    "black_pawn": "Black pawn",
    "black_knight": "Black knight",
    "black_bishop": "Black bishop",
    "black_rook": "Black rook",
    "black_queen": "Black queen",
    "black_king": "Black king",
}


def default_square_weights() -> np.ndarray:
    """Return neutral (1.0) importance for every square."""
    return np.ones(64, dtype=np.float64)


def default_piece_type_weights() -> dict[str, float]:
    """Return neutral (1.0) importance for every piece type."""
    return {key: 1.0 for key in PIECE_TYPE_LABELS}


def piece_key(piece: chess.Piece) -> str:
    """Return the API key for a piece, including its colour."""
    return PIECE_TYPE_KEYS[(piece.color, piece.piece_type)]


def channel_similarity(kind: MotifKind, query: float, candidate: float) -> float:
    """Compare one motif channel according to its encoded kind.

    Binary channels co-occur only when both are set. Counts use a min/max
    ratio. Numeric channels use relative closeness, and categorical/ordinal
    channels match exactly.
    """
    query_value = float(query)
    candidate_value = float(candidate)
    if kind is MotifKind.BINARY:
        return 1.0 if query_value >= 0.5 and candidate_value >= 0.5 else 0.0
    if kind is MotifKind.COUNT:
        if query_value <= 0.0 or candidate_value <= 0.0:
            return 0.0
        return min(query_value, candidate_value) / max(query_value, candidate_value)
    if kind is MotifKind.NUMERIC:
        if abs(query_value) <= _EPSILON:
            return 0.0
        scale = max(abs(query_value), abs(candidate_value), _EPSILON)
        return max(0.0, 1.0 - abs(query_value - candidate_value) / scale)
    if kind in (MotifKind.CATEGORICAL, MotifKind.ORDINAL):
        return 1.0 if round(query_value) == round(candidate_value) else 0.0
    raise ValueError(f"Unsupported motif kind: {kind!r}")


def _active_groups(
    features: np.ndarray,
    schema: MotifSchema,
) -> dict[str, list[int]]:
    """Return motif ids and channel indices active in the query."""
    groups: dict[str, list[int]] = {}
    for index, channel in enumerate(schema.channels):
        value = float(features[index])
        if channel.kind is MotifKind.BINARY:
            active = value >= 0.5
        elif channel.kind is MotifKind.COUNT:
            active = value > 0.0
        elif channel.kind is MotifKind.NUMERIC:
            active = abs(value) > _EPSILON
        else:
            active = True
        if active:
            groups.setdefault(channel.motif_id, []).append(index)
    return groups


def active_motifs(
    features: np.ndarray,
    schema: MotifSchema,
    weights: Mapping[str, float] | None = None,
) -> list[dict[str, object]]:
    """Describe the motifs present in a query for the UI."""
    weights = weights or {}
    groups = _active_groups(features, schema)
    rows: list[dict[str, object]] = []
    for motif_id, indices in groups.items():
        motif = schema.motifs_by_id[motif_id]
        rows.append(
            {
                "id": motif_id,
                "name": motif.name,
                "kind": motif.kind.value,
                "family": motif_id.split("-", 1)[0],
                "channels": len(indices),
                "weight": float(weights.get(motif_id, 1.0)),
            }
        )
    rows.sort(key=lambda row: (str(row["family"]), str(row["id"])))
    return rows


@dataclass(frozen=True)
class MotifQueryProfile:
    """Precomputed query-side structure for fast per-candidate scoring."""

    query_features: np.ndarray
    active_indices: np.ndarray
    group_codes: np.ndarray
    group_ids: tuple[str, ...]
    group_weights: np.ndarray
    group_counts: np.ndarray
    kind_masks: tuple[tuple[MotifKind, np.ndarray], ...]
    weights_sum: float

    @classmethod
    def build(
        cls,
        query_features: np.ndarray,
        schema: MotifSchema,
        weights: Mapping[str, float] | None = None,
    ) -> "MotifQueryProfile":
        weights = weights or {}
        groups = _active_groups(query_features, schema)
        group_ids: list[str] = []
        indices: list[int] = []
        group_weights: list[float] = []
        channels = schema.channels
        for motif_id, motif_indices in groups.items():
            weight = float(weights.get(motif_id, 1.0))
            if weight <= 0.0:
                continue
            group_ids.append(motif_id)
            indices.extend(motif_indices)
            group_weights.append(weight)
        if not indices:
            return cls(
                query_features=np.asarray(query_features, dtype=np.float32),
                active_indices=np.zeros(0, dtype=np.int64),
                group_codes=np.zeros(0, dtype=np.int64),
                group_ids=(),
                group_weights=np.zeros(0, dtype=np.float64),
                group_counts=np.zeros(0, dtype=np.float64),
                kind_masks=(),
                weights_sum=0.0,
            )
        active = np.asarray(indices, dtype=np.int64)
        codes = np.repeat(
            np.arange(len(group_ids), dtype=np.int64),
            [len(groups[motif_id]) for motif_id in group_ids],
        )
        counts = np.bincount(codes, minlength=len(group_ids)).astype(np.float64)
        kinds = np.asarray(
            [channels[index].kind.value for index in active], dtype=object
        )
        query_values = np.asarray(query_features, dtype=np.float64)[active]
        masks: list[tuple[MotifKind, np.ndarray]] = [
            (MotifKind.BINARY, kinds == MotifKind.BINARY.value),
            (MotifKind.COUNT, (kinds == MotifKind.COUNT.value) & (query_values > 0.0)),
            (
                MotifKind.NUMERIC,
                (kinds == MotifKind.NUMERIC.value) & (np.abs(query_values) > _EPSILON),
            ),
            (
                MotifKind.CATEGORICAL,
                kinds == MotifKind.CATEGORICAL.value,
            ),
            (MotifKind.ORDINAL, kinds == MotifKind.ORDINAL.value),
        ]
        return cls(
            query_features=np.asarray(query_features, dtype=np.float64),
            active_indices=active,
            group_codes=codes,
            group_ids=tuple(group_ids),
            group_weights=np.asarray(group_weights, dtype=np.float64),
            group_counts=counts,
            kind_masks=tuple((kind, mask) for kind, mask in masks if mask.any()),
            weights_sum=float(sum(group_weights)),
        )

    def score(
        self,
        candidate_features: np.ndarray,
    ) -> tuple[float, tuple[str, ...], dict[str, float]]:
        """Return weighted score, matched motif ids, and per-motif scores."""
        if self.active_indices.size == 0 or self.weights_sum <= 0.0:
            return 0.0, (), {}
        query = self.query_features[self.active_indices]
        candidate = np.asarray(candidate_features, dtype=np.float64)[
            self.active_indices
        ]
        similarities = np.zeros(query.shape, dtype=np.float64)
        for kind, mask in self.kind_masks:
            query_part = query[mask]
            candidate_part = candidate[mask]
            if kind is MotifKind.BINARY:
                similarities[mask] = (
                    (query_part >= 0.5) & (candidate_part >= 0.5)
                ).astype(np.float64)
            elif kind is MotifKind.COUNT:
                positive = candidate_part > 0.0
                values = np.zeros(query_part.shape, dtype=np.float64)
                values[positive] = np.minimum(
                    query_part[positive], candidate_part[positive]
                ) / np.maximum(query_part[positive], candidate_part[positive])
                similarities[mask] = values
            elif kind is MotifKind.NUMERIC:
                scale = np.maximum(
                    np.maximum(np.abs(query_part), np.abs(candidate_part)),
                    _EPSILON,
                )
                similarities[mask] = np.maximum(
                    0.0, 1.0 - np.abs(query_part - candidate_part) / scale
                )
            else:
                similarities[mask] = (
                    np.round(query_part) == np.round(candidate_part)
                ).astype(np.float64)
        sums = np.bincount(
            self.group_codes,
            weights=similarities,
            minlength=len(self.group_ids),
        )
        group_scores = sums / self.group_counts
        matched = tuple(
            motif_id
            for motif_id, value in zip(self.group_ids, group_scores)
            if value >= 0.5
        )
        score = float((self.group_weights * group_scores).sum() / self.weights_sum)
        return (
            score,
            matched,
            {
                motif_id: float(value)
                for motif_id, value in zip(self.group_ids, group_scores)
            },
        )


def motif_similarity(
    query_features: np.ndarray,
    candidate_features: np.ndarray,
    schema: MotifSchema,
    weights: Mapping[str, float] | None = None,
) -> tuple[float, tuple[str, ...], dict[str, float]]:
    """Score weighted motif co-occurrence between a query and a candidate."""
    profile = MotifQueryProfile.build(query_features, schema, weights)
    return profile.score(candidate_features)


def piece_position_score(
    query_board: chess.Board,
    candidate_board: chess.Board,
    square_weights: np.ndarray | None,
    piece_type_weights: Mapping[str, float] | None,
) -> float:
    """Score exact piece type + colour matches on weighted squares."""
    square_weights = (
        default_square_weights() if square_weights is None else square_weights
    )
    piece_type_weights = piece_type_weights or default_piece_type_weights()
    if square_weights.shape != (64,):
        raise ValueError("square_weights must contain 64 values")
    total = 0.0
    matched = 0.0
    for square, piece in query_board.piece_map().items():
        weight = float(square_weights[square]) * float(
            piece_type_weights.get(piece_key(piece), 1.0)
        )
        if weight <= 0.0:
            continue
        total += weight
        if candidate_board.piece_at(square) == piece:
            matched += weight
    return matched / total if total > 0.0 else 0.0


def _query_piece_weights(
    query_board: chess.Board,
    square_weights: np.ndarray,
    piece_type_weights: Mapping[str, float],
) -> tuple[list[tuple[int, int, float]], float]:
    """Precompute query piece tokens and their weights."""
    items: list[tuple[int, int, float]] = []
    total = 0.0
    for square, piece in query_board.piece_map().items():
        weight = float(square_weights[square]) * float(
            piece_type_weights.get(piece_key(piece), 1.0)
        )
        if weight <= 0.0:
            continue
        items.append((square, int(piece_id(piece)), weight))
        total += weight
    return items, total


def _piece_score_from_tokens(
    tokens: np.ndarray,
    items: Sequence[tuple[int, int, float]],
    total: float,
) -> float:
    """Score exact piece matches from a decoded 67-token position."""
    if total <= 0.0:
        return 0.0
    matched = 0.0
    values = np.asarray(tokens)
    for square, token, weight in items:
        if int(values[square]) == token:
            matched += weight
    return matched / total


def _packed_motif_features(packed_position: bytes) -> np.ndarray:
    """Worker entry point: decode a packed board and compute its motifs."""
    return extract_features_from_segment(decode_position(packed_position))


class _MotifCache:
    """Small LRU cache for candidate motif vectors."""

    def __init__(self, limit: int = _MAX_CACHE) -> None:
        self.limit = limit
        self.values: OrderedDict[bytes, np.ndarray] = OrderedDict()
        self.lock = Lock()

    def get(self, key: bytes) -> np.ndarray | None:
        with self.lock:
            value = self.values.get(key)
            if value is not None:
                self.values.move_to_end(key)
            return value

    def put(self, key: bytes, value: np.ndarray) -> None:
        with self.lock:
            self.values[key] = value
            self.values.move_to_end(key)
            while len(self.values) > self.limit:
                self.values.popitem(last=False)

    def clear(self) -> None:
        with self.lock:
            self.values.clear()


_MOTIF_CACHE = _MotifCache()


def candidate_motif_features(
    packed_positions: Sequence[bytes],
    *,
    workers: int = 1,
) -> list[np.ndarray]:
    """Compute motif vectors for candidate positions, reusing the cache."""
    results: list[np.ndarray | None] = [None] * len(packed_positions)
    missing: list[tuple[int, bytes]] = []
    for index, packed in enumerate(packed_positions):
        cached = _MOTIF_CACHE.get(packed)
        if cached is None:
            missing.append((index, packed))
        else:
            results[index] = cached

    if missing:
        keys = [packed for _, packed in missing]
        if workers <= 1:
            computed = [_packed_motif_features(packed) for packed in keys]
        else:
            with ProcessPoolExecutor(
                max_workers=max(1, min(workers, len(keys)))
            ) as executor:
                computed = list(
                    executor.map(
                        _packed_motif_features,
                        keys,
                        chunksize=max(1, len(keys) // (workers * 4)),
                    )
                )
        for (index, packed), vector in zip(missing, computed):
            results[index] = vector
            _MOTIF_CACHE.put(packed, vector)

    return [value if value is not None else np.zeros(0) for value in results]


@dataclass(frozen=True)
class RerankConfig:
    """User-controlled reranking weights."""

    schema: MotifSchema = field(default_factory=MotifSchema.default)
    motif_weights: Mapping[str, float] = field(default_factory=dict)
    motif_strength: float = 0.0
    square_weights: np.ndarray = field(default_factory=default_square_weights)
    piece_type_weights: Mapping[str, float] = field(
        default_factory=default_piece_type_weights
    )
    piece_strength: float = 0.0
    workers: int = 1


@dataclass(frozen=True)
class RankedHit:
    """One candidate position with its semantic and modifier scores."""

    hit: PositionHit
    semantic_score: float
    motif_score: float
    piece_score: float
    final_score: float
    matched_motifs: tuple[str, ...] = ()


def rerank_hits(
    hits: Sequence[PositionHit],
    query_board: chess.Board,
    config: RerankConfig,
) -> list[RankedHit]:
    """Rerank semantic hits by weighted motif and piece-position similarity."""
    if not hits:
        return []
    motif_enabled = config.motif_strength > 0.0
    piece_enabled = config.piece_strength > 0.0
    if not motif_enabled and not piece_enabled:
        return sorted(
            [
                RankedHit(
                    hit=hit,
                    semantic_score=hit.score,
                    motif_score=0.0,
                    piece_score=0.0,
                    final_score=hit.score,
                )
                for hit in hits
            ],
            key=lambda ranked: (
                -ranked.final_score,
                -ranked.semantic_score,
                ranked.hit.ply,
            ),
        )

    query_features = (
        extract_features(query_board, config.schema) if motif_enabled else None
    )
    motif_profile = (
        MotifQueryProfile.build(
            query_features,
            config.schema,
            config.motif_weights,
        )
        if query_features is not None
        else None
    )
    candidate_features = (
        candidate_motif_features(
            [hit.packed_position for hit in hits],
            workers=config.workers,
        )
        if motif_enabled
        else None
    )
    piece_items: list[tuple[int, int, float]] = []
    piece_total = 0.0
    if piece_enabled:
        square_weights = (
            default_square_weights()
            if config.square_weights is None
            else config.square_weights
        )
        if square_weights.shape != (64,):
            raise ValueError("square_weights must contain 64 values")
        piece_items, piece_total = _query_piece_weights(
            query_board,
            square_weights,
            config.piece_type_weights or default_piece_type_weights(),
        )

    ranked_hits: list[RankedHit] = []
    for index, hit in enumerate(hits):
        motif_score = 0.0
        matched: tuple[str, ...] = ()
        if query_features is not None and candidate_features is not None:
            assert motif_profile is not None
            motif_score, matched, _ = motif_profile.score(candidate_features[index])
        piece_score = 0.0
        if piece_enabled:
            piece_score = _piece_score_from_tokens(
                decode_position(hit.packed_position),
                piece_items,
                piece_total,
            )
        final_score = hit.score * (
            1.0
            + config.motif_strength * motif_score
            + config.piece_strength * piece_score
        )
        ranked_hits.append(
            RankedHit(
                hit=hit,
                semantic_score=hit.score,
                motif_score=motif_score,
                piece_score=piece_score,
                final_score=final_score,
                matched_motifs=matched,
            )
        )
    ranked_hits.sort(
        key=lambda ranked: (
            -ranked.final_score,
            -ranked.semantic_score,
            ranked.hit.ply,
        )
    )
    return ranked_hits


def group_ranked_hits(
    hits: Sequence[RankedHit],
    *,
    n_games: int = 10,
    exclude_game_id: int | None = None,
) -> list[GameHit]:
    """Collapse reranked position hits into one ranked entry per game."""
    if n_games <= 0:
        return []
    grouped: dict[int, list[RankedHit]] = {}
    for ranked in hits:
        if exclude_game_id is not None and ranked.hit.game_id == exclude_game_id:
            continue
        grouped.setdefault(ranked.hit.game_id, []).append(ranked)
    games: list[GameHit] = []
    for game_id, group in grouped.items():
        best = max(
            group,
            key=lambda ranked: (
                ranked.final_score,
                ranked.semantic_score,
                -ranked.hit.distance,
            ),
        )
        hit = best.hit
        games.append(
            GameHit(
                game_id=game_id,
                score=best.final_score,
                best_ply=hit.ply,
                best_position=hit.packed_position,
                match_count=len(group),
                white_elo=hit.white_elo,
                black_elo=hit.black_elo,
                utc_date=hit.utc_date,
                year=hit.year,
                result=hit.result,
                split=hit.split,
                n_pieces=hit.n_pieces,
                semantic_score=best.semantic_score,
                motif_score=best.motif_score,
                piece_score=best.piece_score,
                matched_motifs=best.matched_motifs,
            )
        )
    games.sort(key=lambda game: (-game.score, game.game_id))
    return games[:n_games]


def square_payload(board: chess.Board) -> list[dict[str, object]]:
    """Return the 64 squares and their piece symbols for the UI editor."""
    squares = []
    for square in range(64):
        piece = board.piece_at(square)
        squares.append(
            {
                "square": square,
                "piece": piece.symbol() if piece is not None else "",
                "weight": 1.0,
            }
        )
    return squares


def piece_type_payload() -> list[dict[str, object]]:
    """Return the 12 piece-type weight controls."""
    return [
        {"key": key, "label": label, "weight": 1.0}
        for key, label in PIECE_TYPE_LABELS.items()
    ]


def motif_workers_default() -> int:
    """Pick a conservative default worker count for motif extraction."""
    return max(1, min(8, os.cpu_count() or 1))
