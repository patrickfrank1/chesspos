"""Shared vector-index configuration for the production float16 path."""

from __future__ import annotations

from lancedb.index import IvfFlat, IvfHnswSq, IvfPq

DEFAULT_SUB_VECTORS = 16


def default_partitions(rows: int) -> int:
    """Return the ~sqrt(N) partition count, clamped to the table size."""
    if rows < 2:
        return 1
    return max(1, min(round(rows**0.5), rows // 2))


def default_sub_vectors(dim: int, requested: int | None = None) -> int:
    """Return a sub-vector count that divides ``dim`` (16 when possible)."""
    value = DEFAULT_SUB_VECTORS if requested is None else int(requested)
    value = min(value, dim)
    while value > 1 and dim % value:
        value -= 1
    if value <= 0 or dim % value:
        raise ValueError(f"dim {dim} is not divisible by {value} sub-vectors")
    return value


def vector_index_config(
    index_type: str,
    *,
    dim: int,
    rows: int,
    num_partitions: int | None = None,
    num_sub_vectors: int | None = None,
):
    """Build the LanceDB index config for the selected index type."""
    kind = index_type.lower()
    partitions = (
        default_partitions(rows)
        if num_partitions is None
        else max(1, min(int(num_partitions), max(1, rows // 2)))
    )
    if kind == "ivf_pq":
        return IvfPq(
            distance_type="cosine",
            num_partitions=partitions,
            num_sub_vectors=default_sub_vectors(dim, num_sub_vectors),
        )
    if kind == "ivf_hnsw_sq":
        return IvfHnswSq(distance_type="cosine", num_partitions=partitions)
    if kind == "ivf_flat":
        return IvfFlat(distance_type="cosine", num_partitions=partitions)
    raise ValueError(f"Unsupported index type {index_type!r}")
