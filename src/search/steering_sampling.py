"""Sampling and split helpers for steering-vector construction."""

from __future__ import annotations

import hashlib
from collections import Counter, defaultdict
from typing import Hashable, Sequence

import numpy as np


def sample_stratified(
    candidates: Sequence[int] | np.ndarray,
    strata: Sequence[Hashable] | np.ndarray,
    n: int,
    rng: np.random.Generator,
    *,
    target_counts: dict[Hashable, int] | None = None,
) -> np.ndarray:
    """Sample up to ``n`` unique candidates with balanced stratum coverage."""
    values = np.asarray(candidates, dtype=np.int64).ravel()
    labels = list(strata)
    if values.size != len(labels):
        raise ValueError("candidates and strata must have the same length")
    if n <= 0:
        return np.zeros(0, dtype=np.int64)
    buckets: dict[Hashable, list[int]] = defaultdict(list)
    for candidate, stratum in zip(values, labels):
        buckets[stratum].append(int(candidate))
    for bucket in buckets.values():
        rng.shuffle(bucket)
    selected: list[int] = []
    taken_per_stratum: Counter[Hashable] = Counter()
    if target_counts:
        for stratum in sorted(buckets, key=str):
            bucket = buckets[stratum]
            want = max(0, int(target_counts.get(stratum, 0)))
            take = min(want, len(bucket), n - len(selected))
            for candidate in bucket[:take]:
                selected.append(candidate)
            taken_per_stratum[stratum] = take
            if len(selected) >= n:
                break
    # Fill remaining slots round-robin across strata with capacity left.
    order = sorted(buckets, key=str)
    rng.shuffle(order)
    positions: dict[Hashable, int] = {
        stratum: taken_per_stratum.get(stratum, 0) for stratum in buckets
    }
    while len(selected) < n:
        progressed = False
        for stratum in order:
            index = positions[stratum]
            bucket = buckets[stratum]
            if index >= len(bucket):
                continue
            selected.append(bucket[index])
            positions[stratum] = index + 1
            progressed = True
            if len(selected) >= n:
                break
        if not progressed:
            break
    return np.asarray(selected, dtype=np.int64)


def sample_balanced_matched(
    positives: Sequence[int] | np.ndarray,
    negatives: Sequence[int] | np.ndarray,
    positive_strata: Sequence[Hashable] | np.ndarray,
    negative_strata: Sequence[Hashable] | np.ndarray,
    cap_per_class: int,
    rng: np.random.Generator,
) -> tuple[np.ndarray, np.ndarray]:
    """Sample balanced classes, matching negative strata to positives."""
    if cap_per_class <= 0:
        raise ValueError("cap_per_class must be positive")
    positive_indices = np.asarray(positives, dtype=np.int64).ravel()
    negative_indices = np.asarray(negatives, dtype=np.int64).ravel()
    pos_labels = list(positive_strata)
    neg_labels = list(negative_strata)
    if positive_indices.size != len(pos_labels):
        raise ValueError("positive candidates and strata length differ")
    if negative_indices.size != len(neg_labels):
        raise ValueError("negative candidates and strata length differ")
    selected_pos = sample_stratified(positive_indices, pos_labels, cap_per_class, rng)
    stratum_by_index = {
        int(candidate): stratum
        for candidate, stratum in zip(positive_indices, pos_labels)
    }
    target = Counter(stratum_by_index[int(i)] for i in selected_pos)
    selected_neg = sample_stratified(
        negative_indices,
        neg_labels,
        cap_per_class,
        rng,
        target_counts=dict(target),
    )
    return selected_pos, selected_neg


def deduplicate_indices(keys: Sequence[Hashable]) -> np.ndarray:
    """Return the indices of first occurrences of unique keys."""
    seen: set[Hashable] = set()
    keep: list[int] = []
    for index, key in enumerate(keys):
        if key in seen:
            continue
        seen.add(key)
        keep.append(index)
    return np.asarray(keep, dtype=np.int64)


def split_keys_deterministic(
    keys: Sequence[str | bytes],
    *,
    val_fraction: float = 0.2,
) -> np.ndarray:
    """Deterministic boolean validation mask keyed by unique identity.

    Returns ``True`` for validation rows. The same key always receives the same
    split, so unique keys cannot appear in both splits.
    """
    if not 0.0 < val_fraction < 1.0:
        raise ValueError("val_fraction must be between 0 and 1")
    mask = np.zeros(len(keys), dtype=bool)
    threshold = float(val_fraction) * float(1 << 64)
    for index, key in enumerate(keys):
        payload = key.encode("utf-8") if isinstance(key, str) else bytes(key)
        digest = hashlib.sha1(payload).digest()
        value = int.from_bytes(digest[:8], "big")
        mask[index] = value < threshold
    return mask
