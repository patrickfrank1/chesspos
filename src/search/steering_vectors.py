"""Storage and math for motif/theme steering vectors."""

from __future__ import annotations

import datetime as dt
import json
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any, Sequence

import lancedb
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
from sklearn.linear_model import LogisticRegression

STEERING_TABLE = "steering_vectors"
SCHEMA_VERSION = 1
DEFAULT_DIM = 64
DEFAULT_SAMPLE_CAP = 2500
MANIFEST_NAME = "steering_vectors.manifest.json"
PARQUET_NAME = "steering_vectors.parquet"

_KINDS = {"board_motif", "lichess_theme", "property"}
_REPRESENTATIONS = {
    "position",
    "whole_sequence",
    "single_position",
}
_METHODS = {"logistic", "mean_difference"}


def normalize_rows(vectors: np.ndarray) -> np.ndarray:
    """Return row-wise L2-normalized float64 vectors."""
    values = np.asarray(vectors, dtype=np.float64)
    if values.ndim == 1:
        values = values[None, :]
    norms = np.linalg.norm(values, axis=1, keepdims=True)
    if np.any(norms <= 1e-12):
        raise ValueError("cannot normalize a zero vector")
    return values / norms


def normalize_vector(vector: np.ndarray) -> np.ndarray:
    """Return a unit float64 vector, rejecting zero or non-finite input."""
    values = np.asarray(vector, dtype=np.float64).ravel()
    if values.size == 0:
        raise ValueError("vector cannot be empty")
    if not np.all(np.isfinite(values)):
        raise ValueError("vector must be finite")
    norm = float(np.linalg.norm(values))
    if norm <= 1e-12:
        raise ValueError("cannot normalize a zero vector")
    return values / norm


def fit_logistic_steering_vector(
    embeddings: np.ndarray,
    labels: np.ndarray,
    *,
    c: float = 1.0,
    max_iter: int = 2000,
) -> tuple[np.ndarray, float]:
    """Fit a logistic direction on unit-normalized embeddings.

    Returns ``(unit_direction, intercept)`` where the direction points toward
    the positive (label 1) class.
    """
    values = np.asarray(embeddings, dtype=np.float64)
    target = np.asarray(labels)
    if values.ndim != 2 or values.shape[0] == 0:
        raise ValueError("embeddings must be a non-empty 2-D array")
    if target.shape != (values.shape[0],):
        raise ValueError("labels must have one entry per embedding row")
    if not np.issubdtype(target.dtype, np.integer):
        target = target.astype(np.int8)
    classes = np.unique(target)
    if classes.size != 2 or not set(classes.tolist()) <= {0, 1}:
        raise ValueError("labels must contain both 0 and 1")
    if c <= 0:
        raise ValueError("c must be positive")
    units = normalize_rows(values)
    model = LogisticRegression(C=float(c), max_iter=int(max_iter), solver="lbfgs")
    model.fit(units, target)
    coefficients = np.asarray(model.coef_[0], dtype=np.float64)
    if model.classes_[1] != 1:
        coefficients = -coefficients
    direction = normalize_vector(coefficients)
    intercept = float(model.intercept_[0])
    if model.classes_[1] != 1:
        intercept = -intercept
    return direction, intercept


def fit_mean_difference_steering_vector(
    embeddings: np.ndarray,
    labels: np.ndarray,
) -> tuple[np.ndarray, float]:
    """Fallback mean-difference direction for very small sample counts."""
    values = np.asarray(embeddings, dtype=np.float64)
    target = np.asarray(labels).astype(np.int8)
    if values.ndim != 2 or target.shape != (values.shape[0],):
        raise ValueError("embeddings/labels shape mismatch")
    if not np.any(target == 1) or not np.any(target == 0):
        raise ValueError("labels must contain both 0 and 1")
    units = normalize_rows(values)
    direction = units[target == 1].mean(axis=0) - units[target == 0].mean(axis=0)
    return normalize_vector(direction), 0.0


def steer_vector(
    query: np.ndarray,
    steering_vector: np.ndarray,
    strength: float = 1.0,
) -> np.ndarray:
    """Return ``normalize(normalize(query) + strength * normalize(v))``."""
    query_values = np.asarray(query, dtype=np.float64).ravel()
    vector_values = np.asarray(steering_vector, dtype=np.float64).ravel()
    if query_values.shape != vector_values.shape:
        raise ValueError("query and steering vector must have the same dimension")
    if not np.isfinite(float(strength)):
        raise ValueError("strength must be finite")
    query_unit = normalize_vector(query_values)
    vector_unit = normalize_vector(vector_values)
    steered = query_unit + float(strength) * vector_unit
    if float(np.linalg.norm(steered)) <= 1e-12:
        raise ValueError("steering strength cancels the query vector")
    return normalize_vector(steered)


def steer_vectors(
    queries: np.ndarray,
    steering_vector: np.ndarray,
    strength: float = 1.0,
) -> np.ndarray:
    """Apply :func:`steer_vector` to every row of a 2-D query matrix."""
    values = np.asarray(queries, dtype=np.float64)
    if values.ndim != 2:
        raise ValueError("queries must be a 2-D array")
    if values.shape[0] == 0:
        return np.zeros((0, values.shape[1]), dtype=np.float64)
    return np.stack(
        [steer_vector(row, steering_vector, strength) for row in values],
        axis=0,
    )


def score_direction(
    embeddings: np.ndarray,
    steering_vector: np.ndarray,
    intercept: float = 0.0,
) -> np.ndarray:
    """Score unit-normalized embeddings against a steering direction."""
    values = np.asarray(embeddings, dtype=np.float64)
    if values.ndim != 2:
        raise ValueError("embeddings must be a 2-D array")
    direction = normalize_vector(steering_vector)
    if values.shape[1] != direction.size:
        raise ValueError("embedding and steering dimensions differ")
    return normalize_rows(values) @ direction + float(intercept)


@dataclass(frozen=True)
class SteeringVectorRow:
    """One stored steering vector and its provenance."""

    vector_id: str
    code: str
    kind: str
    name: str
    description: str
    family: str
    representation: str
    method: str
    vector: np.ndarray
    intercept: float
    n_pos: int
    n_neg: int
    source: str
    sample_cap: int
    val_auroc: float
    val_ap: float
    search_delta: float
    decode_delta: float | None
    checkpoint: str
    dim: int = DEFAULT_DIM
    schema_version: int = SCHEMA_VERSION
    created_at: str = ""

    def normalized(self) -> "SteeringVectorRow":
        """Return a copy with a unit vector and filled timestamps."""
        values = np.asarray(self.vector, dtype=np.float32).ravel()
        if self.dim != values.size:
            raise ValueError(
                f"vector dimension {values.size} does not match dim {self.dim}"
            )
        if not np.all(np.isfinite(values)):
            raise ValueError("steering vector must be finite")
        unit = normalize_vector(values).astype(np.float32)
        created = self.created_at or dt.datetime.now(dt.timezone.utc).isoformat()
        return replace(self, vector=unit, created_at=created)


def _validate_row(row: SteeringVectorRow) -> SteeringVectorRow:
    if not row.vector_id or not row.code:
        raise ValueError("vector_id and code are required")
    if row.kind not in _KINDS:
        raise ValueError(f"unknown steering kind {row.kind!r}")
    if row.representation not in _REPRESENTATIONS:
        raise ValueError(f"unknown steering representation {row.representation!r}")
    if row.method not in _METHODS:
        raise ValueError(f"unknown steering method {row.method!r}")
    if row.n_pos <= 0 or row.n_neg <= 0:
        raise ValueError("n_pos and n_neg must be positive")
    if row.sample_cap <= 0:
        raise ValueError("sample_cap must be positive")
    if row.dim <= 0:
        raise ValueError("dim must be positive")
    values = np.asarray(row.vector, dtype=np.float32).ravel()
    if values.size != row.dim:
        raise ValueError(f"vector has {values.size} dimensions, expected {row.dim}")
    if not np.all(np.isfinite(values)):
        raise ValueError("steering vector must be finite")
    if not np.isfinite(float(row.intercept)):
        raise ValueError("intercept must be finite")
    for name in ("val_auroc", "val_ap", "search_delta"):
        if not np.isfinite(float(getattr(row, name))):
            raise ValueError(f"{name} must be finite")
    if row.decode_delta is not None and not np.isfinite(float(row.decode_delta)):
        raise ValueError("decode_delta must be finite or None")
    return row.normalized()


def steering_schema(dim: int = DEFAULT_DIM) -> pa.Schema:
    """Arrow schema for the steering-vector table."""
    if dim <= 0:
        raise ValueError("dim must be positive")
    return pa.schema(
        [
            pa.field("vector_id", pa.string(), nullable=False),
            pa.field("code", pa.string(), nullable=False),
            pa.field("kind", pa.string(), nullable=False),
            pa.field("name", pa.string(), nullable=False),
            pa.field("description", pa.string(), nullable=False),
            pa.field("family", pa.string(), nullable=False),
            pa.field("representation", pa.string(), nullable=False),
            pa.field("method", pa.string(), nullable=False),
            pa.field("vector", pa.list_(pa.float16(), dim), nullable=False),
            pa.field("vector_fp32", pa.list_(pa.float32(), dim), nullable=False),
            pa.field("intercept", pa.float32(), nullable=False),
            pa.field("n_pos", pa.uint32(), nullable=False),
            pa.field("n_neg", pa.uint32(), nullable=False),
            pa.field("source", pa.string(), nullable=False),
            pa.field("sample_cap", pa.uint16(), nullable=False),
            pa.field("val_auroc", pa.float32(), nullable=False),
            pa.field("val_ap", pa.float32(), nullable=False),
            pa.field("search_delta", pa.float32(), nullable=False),
            pa.field("decode_delta", pa.float32(), nullable=True),
            pa.field("checkpoint", pa.string(), nullable=False),
            pa.field("dim", pa.uint16(), nullable=False),
            pa.field("schema_version", pa.uint16(), nullable=False),
            pa.field("created_at", pa.string(), nullable=False),
        ]
    )


def rows_to_steering_table(
    rows: Sequence[SteeringVectorRow],
    *,
    dim: int = DEFAULT_DIM,
) -> pa.Table:
    """Convert validated steering rows into the Arrow table schema."""
    validated = [_validate_row(row) for row in rows]
    for row in validated:
        if row.dim != dim:
            raise ValueError(f"row {row.vector_id} has dim {row.dim}, expected {dim}")
        if row.schema_version != SCHEMA_VERSION:
            raise ValueError(
                f"row {row.vector_id} has unsupported schema_version "
                f"{row.schema_version}"
            )
    data: dict[str, Any] = {
        "vector_id": [row.vector_id for row in validated],
        "code": [row.code for row in validated],
        "kind": [row.kind for row in validated],
        "name": [row.name for row in validated],
        "description": [row.description for row in validated],
        "family": [row.family for row in validated],
        "representation": [row.representation for row in validated],
        "method": [row.method for row in validated],
        "vector": [
            np.asarray(row.vector, dtype=np.float16).tolist() for row in validated
        ],
        "vector_fp32": [
            np.asarray(row.vector, dtype=np.float32).tolist() for row in validated
        ],
        "intercept": [float(row.intercept) for row in validated],
        "n_pos": [int(row.n_pos) for row in validated],
        "n_neg": [int(row.n_neg) for row in validated],
        "source": [row.source for row in validated],
        "sample_cap": [int(row.sample_cap) for row in validated],
        "val_auroc": [float(row.val_auroc) for row in validated],
        "val_ap": [float(row.val_ap) for row in validated],
        "search_delta": [float(row.search_delta) for row in validated],
        "decode_delta": [
            None if row.decode_delta is None else float(row.decode_delta)
            for row in validated
        ],
        "checkpoint": [row.checkpoint for row in validated],
        "dim": [int(row.dim) for row in validated],
        "schema_version": [int(row.schema_version) for row in validated],
        "created_at": [row.created_at for row in validated],
    }
    schema = steering_schema(dim)
    return pa.table(
        {field.name: data[field.name] for field in schema},
        schema=schema,
    )


def write_steering_store(
    root: str | Path,
    rows: Sequence[SteeringVectorRow],
    *,
    dim: int = DEFAULT_DIM,
    manifest_extra: dict[str, Any] | None = None,
) -> Path:
    """Write the standalone LanceDB table, Parquet snapshot and manifest."""
    target = Path(root)
    target.mkdir(parents=True, exist_ok=True)
    table = rows_to_steering_table(rows, dim=dim)
    db = lancedb.connect(str(target))
    db.create_table(STEERING_TABLE, data=table, mode="overwrite")
    pq.write_table(table, target / PARQUET_NAME)
    manifest = {
        "schema_version": SCHEMA_VERSION,
        "table_name": STEERING_TABLE,
        "count": int(table.num_rows),
        "dim": int(dim),
        "dtype": "float16",
        "parquet": PARQUET_NAME,
        "columns": {field.name: str(field.type) for field in table.schema},
        "created_at": dt.datetime.now(dt.timezone.utc).isoformat(),
    }
    if manifest_extra:
        manifest.update(manifest_extra)
    (target / MANIFEST_NAME).write_text(
        json.dumps(manifest, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    return target


def read_steering_rows(
    root: str | Path,
    *,
    table_name: str = STEERING_TABLE,
) -> list[SteeringVectorRow]:
    """Read steering rows back from a standalone or imported Lance table."""
    db = lancedb.connect(str(root))
    table = db.open_table(table_name)
    arrow = table.to_arrow().to_pylist()
    rows: list[SteeringVectorRow] = []
    for item in arrow:
        vector = item.get("vector_fp32") or item["vector"]
        rows.append(
            SteeringVectorRow(
                vector_id=str(item["vector_id"]),
                code=str(item["code"]),
                kind=str(item["kind"]),
                name=str(item["name"]),
                description=str(item["description"]),
                family=str(item["family"]),
                representation=str(item["representation"]),
                method=str(item["method"]),
                vector=np.asarray(vector, dtype=np.float32),
                intercept=float(item["intercept"]),
                n_pos=int(item["n_pos"]),
                n_neg=int(item["n_neg"]),
                source=str(item["source"]),
                sample_cap=int(item["sample_cap"]),
                val_auroc=float(item["val_auroc"]),
                val_ap=float(item["val_ap"]),
                search_delta=float(item["search_delta"]),
                decode_delta=(
                    None
                    if item.get("decode_delta") is None
                    else float(item["decode_delta"])
                ),
                checkpoint=str(item["checkpoint"]),
                dim=int(item["dim"]),
                schema_version=int(item["schema_version"]),
                created_at=str(item["created_at"]),
            )
        )
    return rows


def import_steering_vectors(
    source_root: str | Path,
    target_db_root: str | Path,
    *,
    table_name: str = STEERING_TABLE,
) -> int:
    """Copy the steering table into an existing LanceDB root.

    Existing tables in the target DB (for example ``positions`` and
    ``games``) are not modified. Re-importing replaces only ``table_name``.
    """
    source = lancedb.connect(str(source_root))
    source_table = source.open_table(table_name).to_arrow()
    target = lancedb.connect(str(target_db_root))
    target.create_table(table_name, data=source_table, mode="overwrite")
    source_manifest = Path(source_root) / MANIFEST_NAME
    if source_manifest.exists():
        (Path(target_db_root) / MANIFEST_NAME).write_text(
            source_manifest.read_text(encoding="utf-8"),
            encoding="utf-8",
        )
    return int(source_table.num_rows)
