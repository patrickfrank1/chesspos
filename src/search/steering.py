"""Resolve and apply steering vectors to query embeddings."""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

import numpy as np

from src.search.steering_vectors import (
    STEERING_TABLE,
    SteeringVectorRow,
    normalize_vector,
    read_steering_rows,
)

DEFAULT_THEME_REPRESENTATION = "single_position"
MAX_STEERING_STRENGTH = 8.0


@dataclass(frozen=True)
class SteeringChoice:
    """One user-selected steering vector and scalar strength."""

    key: str
    strength: float


def parse_steering_spec(spec: str) -> SteeringChoice:
    """Parse ``key=strength`` from a CLI flag."""
    if "=" not in spec:
        raise ValueError(f"invalid steering spec {spec!r}: expected key=strength")
    key, raw_strength = spec.rsplit("=", 1)
    key = key.strip()
    if not key:
        raise ValueError(f"invalid steering spec {spec!r}: key cannot be empty")
    try:
        strength = float(raw_strength)
    except ValueError as error:
        raise ValueError(
            f"invalid steering spec {spec!r}: strength must be a number"
        ) from error
    if not np.isfinite(strength):
        raise ValueError(f"invalid steering spec {spec!r}: strength must be finite")
    return SteeringChoice(key=key, strength=strength)


def parse_steering_specs(specs: Sequence[str]) -> list[SteeringChoice]:
    """Parse multiple ``key=strength`` specifications."""
    return [parse_steering_spec(spec) for spec in specs]


class SteeringCatalog:
    """Look up stored steering vectors and compose them onto queries."""

    def __init__(self, rows: Sequence[SteeringVectorRow] = ()) -> None:
        self.rows = tuple(rows)
        self._by_id = {row.vector_id: row for row in self.rows}
        by_code: dict[str, list[SteeringVectorRow]] = defaultdict(list)
        for row in self.rows:
            by_code[row.code].append(row)
        self._by_code = dict(by_code)
        return

    @classmethod
    def from_root(
        cls,
        root: str | Path,
        *,
        table_name: str = STEERING_TABLE,
    ) -> "SteeringCatalog":
        """Load a catalogue from a standalone or imported LanceDB root."""
        return cls(read_steering_rows(root, table_name=table_name))

    def __len__(self) -> int:
        return len(self.rows)

    def get(
        self,
        key: str,
        *,
        preferred_representation: str | None = None,
    ) -> SteeringVectorRow:
        """Resolve an exact ``vector_id`` or a canonical ``code``."""
        clean = key.strip()
        if not clean:
            raise ValueError("steering key cannot be empty")
        exact = self._by_id.get(clean)
        if exact is not None:
            return exact
        candidates = self._by_code.get(clean, [])
        if not candidates:
            raise ValueError(f"unknown steering key {clean!r}")
        if len(candidates) == 1:
            return candidates[0]
        preferred = preferred_representation or DEFAULT_THEME_REPRESENTATION
        for row in candidates:
            if row.representation == preferred:
                return row
        ids = ", ".join(row.vector_id for row in candidates)
        raise ValueError(
            f"steering key {clean!r} matches multiple rows; use one of: {ids}"
        )

    def payload(
        self,
        *,
        representations: Sequence[str] | None = None,
    ) -> list[dict[str, Any]]:
        """Return JSON-serialisable catalogue rows for a web UI."""
        allowed = set(representations) if representations is not None else None
        selected = [
            row for row in self.rows if allowed is None or row.representation in allowed
        ]
        selected.sort(
            key=lambda row: (
                0 if row.kind == "board_motif" else 1,
                row.code,
                row.representation,
            )
        )
        return [
            {
                "vector_id": row.vector_id,
                "code": row.code,
                "kind": row.kind,
                "name": row.name,
                "description": row.description,
                "family": row.family,
                "representation": row.representation,
                "method": row.method,
                "n_pos": int(row.n_pos),
                "n_neg": int(row.n_neg),
                "val_auroc": float(row.val_auroc),
                "val_ap": float(row.val_ap),
                "search_delta": float(row.search_delta),
                "dim": int(row.dim),
            }
            for row in selected
        ]

    def apply(
        self,
        query: np.ndarray,
        choices: Sequence[SteeringChoice],
        *,
        preferred_representation: str | None = None,
    ) -> tuple[np.ndarray, list[dict[str, Any]]]:
        """Apply ``normalize(q + sum_i lambda_i v_i)`` and return metadata."""
        query_values = np.asarray(query, dtype=np.float64).ravel()
        if query_values.size == 0 or not np.all(np.isfinite(query_values)):
            raise ValueError("query vector must be non-empty and finite")
        combined = normalize_vector(query_values)
        applied: list[dict[str, Any]] = []
        for choice in choices:
            strength = float(choice.strength)
            if not np.isfinite(strength):
                raise ValueError("steering strength must be finite")
            if abs(strength) > MAX_STEERING_STRENGTH:
                raise ValueError(
                    f"steering strength {strength} exceeds "
                    f"maximum {MAX_STEERING_STRENGTH}"
                )
            row = self.get(
                choice.key,
                preferred_representation=preferred_representation,
            )
            if row.dim != query_values.size:
                raise ValueError(
                    f"steering vector {row.vector_id} has dimension {row.dim}, "
                    f"query has {query_values.size}"
                )
            direction = normalize_vector(row.vector)
            combined = combined + strength * direction
            applied.append(
                {
                    "key": choice.key,
                    "vector_id": row.vector_id,
                    "code": row.code,
                    "name": row.name,
                    "kind": row.kind,
                    "representation": row.representation,
                    "strength": strength,
                    "description": row.description,
                }
            )
        if float(np.linalg.norm(combined)) <= 1e-12:
            raise ValueError("steering composition cancels the query vector")
        return normalize_vector(combined).astype(np.float32), applied


def load_optional_catalog(
    roots: Sequence[str | Path | None],
    *,
    table_name: str = STEERING_TABLE,
) -> SteeringCatalog:
    """Load the first available steering table from candidate roots."""
    for root in roots:
        if root is None:
            continue
        try:
            rows = read_steering_rows(Path(root), table_name=table_name)
        except Exception:  # noqa: BLE001 - optional demo table fallback
            continue
        if rows:
            return SteeringCatalog(rows)
    return SteeringCatalog()
