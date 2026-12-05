"""Prototype nearest-neighbour utilities for puzzle-theme embeddings.

The module is deliberately small and numeric: it samples positive positions
per theme, builds mean or medoid prototypes, scores embeddings against those
prototypes, and reports neighbourhood, stability and rank statistics. The
heavy data/model plumbing lives in ``scripts/analysis``.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Sequence

import numpy as np

_EPS = 1e-12


@dataclass(frozen=True)
class ThemeSample:
    """Indices drawn for one theme's prototype."""

    indices: np.ndarray
    k_effective: int
    total_available: int


@dataclass(frozen=True)
class NeighbourStats:
    """Neighbourhood statistics for one prototype query."""

    precision_at_k: float
    lift: float
    jaccard: float
    purity: float


def _as_float_matrix(values: np.ndarray, name: str) -> np.ndarray:
    array = np.asarray(values, dtype=np.float64)
    if array.ndim != 2:
        raise ValueError(f"{name} must be a 2D array")
    if array.shape[0] == 0:
        raise ValueError(f"{name} cannot be empty")
    return array


def _as_indices(values: Sequence[int] | np.ndarray, name: str) -> np.ndarray:
    array = np.asarray(values)
    if array.ndim != 1:
        raise ValueError(f"{name} must be one-dimensional")
    if not np.issubdtype(array.dtype, np.integer):
        raise ValueError(f"{name} must contain integers")
    return array.astype(np.int64, copy=False)


def _normalise_rows(values: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(values, axis=1, keepdims=True)
    return values / np.clip(norms, _EPS, None)


def sample_theme_positives(
    theme_indices: Sequence[int] | np.ndarray,
    k: int,
    *,
    seed: int = 0,
) -> ThemeSample:
    """Sample ``k`` distinct positives without replacement.

    When ``k`` is at least the number of available positives, every index is
    returned in ascending order and ``k_effective`` is capped at the pool size.
    """
    indices = _as_indices(theme_indices, "theme_indices")
    if indices.size == 0:
        raise ValueError("theme_indices cannot be empty")
    if k <= 0:
        raise ValueError("k must be positive")
    if np.unique(indices).size != indices.size:
        raise ValueError("theme_indices must be unique")

    total = int(indices.size)
    if k >= total:
        return ThemeSample(
            indices=np.sort(indices).astype(np.int64, copy=False),
            k_effective=total,
            total_available=total,
        )

    rng = np.random.default_rng(seed)
    chosen = rng.choice(indices, size=k, replace=False)
    return ThemeSample(
        indices=chosen.astype(np.int64, copy=False),
        k_effective=k,
        total_available=total,
    )


def build_prototype(
    embeddings: np.ndarray,
    indices: Sequence[int] | np.ndarray,
    *,
    method: str = "mean",
) -> np.ndarray:
    """Build an L2-normalised prototype from selected embedding rows."""
    values = np.asarray(embeddings)
    if values.ndim != 2:
        raise ValueError("embeddings must be a 2D array")
    if values.shape[0] == 0:
        raise ValueError("embeddings cannot be empty")
    selected_indices = _as_indices(indices, "indices")
    if selected_indices.size == 0:
        raise ValueError("indices cannot be empty")
    if selected_indices.min() < 0 or selected_indices.max() >= values.shape[0]:
        raise ValueError("indices are out of bounds")
    if method not in ("mean", "medoid"):
        raise ValueError("method must be 'mean' or 'medoid'")

    selected = np.asarray(values[selected_indices], dtype=np.float64)
    if method == "mean":
        prototype = selected.mean(axis=0)
    else:
        centre = selected.mean(axis=0)
        centre = _normalise_rows(centre[None, :])[0]
        similarities = _normalise_rows(selected) @ centre
        prototype = selected[int(np.argmax(similarities))]

    norm = float(np.linalg.norm(prototype))
    if norm <= _EPS:
        return np.zeros_like(prototype, dtype=np.float64)
    return prototype / norm


def score_prototypes(
    embeddings: np.ndarray,
    prototypes: np.ndarray,
) -> np.ndarray:
    """Return cosine scores with shape ``[n_embeddings, n_prototypes]``."""
    values = _as_float_matrix(embeddings, "embeddings")
    prototype_values = _as_float_matrix(prototypes, "prototypes")
    if values.shape[1] != prototype_values.shape[1]:
        raise ValueError("embeddings and prototypes must share a dimension")
    return _normalise_rows(values) @ _normalise_rows(prototype_values).T


def top_k_neighbours(
    embeddings: np.ndarray,
    query: np.ndarray,
    k: int,
    *,
    exclude: Sequence[int] | np.ndarray | None = None,
) -> np.ndarray:
    """Return the top-``k`` cosine neighbours of ``query``.

    ``exclude`` removes prototype-member indices from the candidate pool, so a
    prototype cannot retrieve its own samples.
    """
    values = _as_float_matrix(embeddings, "embeddings")
    query_values = np.asarray(query, dtype=np.float64)
    if query_values.ndim != 1:
        raise ValueError("query must be one-dimensional")
    if query_values.shape[0] != values.shape[1]:
        raise ValueError("query and embeddings must share a dimension")
    if k <= 0:
        raise ValueError("k must be positive")

    available = np.ones(values.shape[0], dtype=bool)
    if exclude is not None:
        excluded = _as_indices(exclude, "exclude")
        if excluded.size:
            if excluded.min() < 0 or excluded.max() >= values.shape[0]:
                raise ValueError("exclude indices are out of bounds")
            available[excluded] = False
    if k > int(available.sum()):
        raise ValueError("k exceeds the number of available candidates")

    query_normalised = _normalise_rows(query_values[None, :])[0]
    scores = _normalise_rows(values) @ query_normalised
    scores = np.where(available, scores, -np.inf)
    order = np.argsort(-scores, kind="stable")[:k]
    return order.astype(np.int64, copy=False)


def jaccard_similarity(left: np.ndarray, right: np.ndarray) -> float:
    """Jaccard similarity of two binary theme vectors."""
    left_values = np.asarray(left).astype(bool)
    right_values = np.asarray(right).astype(bool)
    if left_values.shape != right_values.shape:
        raise ValueError("left and right must have the same shape")
    union = int(np.logical_or(left_values, right_values).sum())
    if union == 0:
        return 0.0
    intersection = int(np.logical_and(left_values, right_values).sum())
    return intersection / union


def neighbour_stats(
    labels: np.ndarray,
    neighbours: Sequence[int] | np.ndarray,
    query_labels: np.ndarray,
    theme_index: int,
) -> NeighbourStats:
    """Summarise the theme composition of a prototype's neighbours."""
    label_matrix = np.asarray(labels)
    if label_matrix.ndim != 2:
        raise ValueError("labels must be a 2D array")
    pool_size, n_themes = label_matrix.shape
    if pool_size == 0:
        raise ValueError("labels cannot be empty")

    neighbour_indices = _as_indices(neighbours, "neighbours")
    if neighbour_indices.size == 0:
        raise ValueError("neighbours cannot be empty")
    if neighbour_indices.min() < 0 or neighbour_indices.max() >= pool_size:
        raise ValueError("neighbours are out of bounds")

    query_values = np.asarray(query_labels).astype(bool)
    if query_values.shape != (n_themes,):
        raise ValueError("query_labels must match the label width")
    if not 0 <= theme_index < n_themes:
        raise ValueError("theme_index is out of bounds")

    rows = label_matrix[neighbour_indices].astype(np.int8)
    precision = float(rows[:, theme_index].mean())
    prevalence = float(label_matrix[:, theme_index].mean())
    lift = precision / prevalence if prevalence > 0 else 0.0
    purity = float(rows.mean(axis=0).max())
    jaccard = float(np.mean([jaccard_similarity(query_values, row) for row in rows]))
    return NeighbourStats(
        precision_at_k=precision,
        lift=lift,
        jaccard=jaccard,
        purity=purity,
    )


def bootstrap_ci(
    values: np.ndarray,
    *,
    statistic: Callable[[np.ndarray], float] | None = None,
    n_bootstrap: int = 1000,
    confidence: float = 0.95,
    seed: int = 0,
) -> tuple[float, float]:
    """Percentile bootstrap confidence interval for a scalar statistic."""
    data = np.asarray(values, dtype=np.float64)
    if data.ndim != 1:
        raise ValueError("values must be one-dimensional")
    if data.size == 0:
        raise ValueError("values cannot be empty")
    if n_bootstrap <= 0:
        raise ValueError("n_bootstrap must be positive")
    if not 0.0 < confidence < 1.0:
        raise ValueError("confidence must be between 0 and 1")

    reducer = statistic if statistic is not None else lambda x: float(np.mean(x))
    rng = np.random.default_rng(seed)
    estimates = np.empty(n_bootstrap, dtype=np.float64)
    for index in range(n_bootstrap):
        sample = rng.choice(data, size=data.size, replace=True)
        estimates[index] = reducer(sample)
    alpha = (1.0 - confidence) / 2.0
    lower, upper = np.quantile(estimates, [alpha, 1.0 - alpha])
    return float(lower), float(upper)


def prototype_stability(
    neighbour_sets: Sequence[Sequence[int] | np.ndarray],
) -> float:
    """Mean pairwise Jaccard of top-k neighbour sets across seeds."""
    if len(neighbour_sets) < 2:
        raise ValueError("at least two neighbour sets are required")
    sets = [
        set(np.asarray(values).astype(np.int64).tolist()) for values in neighbour_sets
    ]
    similarities: list[float] = []
    for left in range(len(sets)):
        for right in range(left + 1, len(sets)):
            union = sets[left] | sets[right]
            if not union:
                similarities.append(0.0)
            else:
                similarities.append(len(sets[left] & sets[right]) / len(union))
    return float(np.mean(similarities))


def prototype_rank_metrics(
    scores: np.ndarray,
    labels: np.ndarray,
) -> dict[str, float]:
    """Rank the true theme prototypes for every positive query.

    ``top1_match`` is query-level: the highest-scoring prototype must be one of
    the query's true themes. ``median_rank`` and ``mean_rank`` are over every
    query-theme pair, so a multi-label query contributes one rank per theme.
    Ties receive the average rank.
    """
    score_matrix = np.asarray(scores, dtype=np.float64)
    label_matrix = np.asarray(labels).astype(bool)
    if score_matrix.ndim != 2:
        raise ValueError("scores must be a 2D array")
    if label_matrix.shape != score_matrix.shape:
        raise ValueError("labels must match the score shape")

    ranks: list[float] = []
    top1_hits = 0
    n_queries = 0
    for row in range(score_matrix.shape[0]):
        true_themes = np.flatnonzero(label_matrix[row])
        if true_themes.size == 0:
            continue
        n_queries += 1
        best = int(np.argmax(score_matrix[row]))
        if label_matrix[row, best]:
            top1_hits += 1
        for theme in true_themes:
            value = score_matrix[row, theme]
            greater = float(np.sum(score_matrix[row] > value))
            tied = float(np.sum(score_matrix[row] == value)) - 1.0
            ranks.append(1.0 + greater + 0.5 * max(0.0, tied))

    if not ranks:
        return {
            "n_queries": 0,
            "n_pairs": 0,
            "top1_match": 0.0,
            "median_rank": 0.0,
            "mean_rank": 0.0,
        }
    return {
        "n_queries": n_queries,
        "n_pairs": len(ranks),
        "top1_match": top1_hits / n_queries,
        "median_rank": float(np.median(ranks)),
        "mean_rank": float(np.mean(ranks)),
    }
