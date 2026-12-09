"""Per-dimension affine int8 quantisation for the 64-d position vectors."""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

_CODE_MAX = 255.0


def _as_matrix(values, dim: int, name: str) -> np.ndarray:
    array = np.asarray(values, dtype=np.float32)
    if array.ndim == 1:
        array = array.reshape(1, -1)
    if array.ndim != 2:
        raise ValueError(f"{name} must be a 1-D or 2-D array")
    if array.shape[1] != dim:
        raise ValueError(f"{name} has {array.shape[1]} dimensions, expected {dim}")
    return array


@dataclass(frozen=True)
class AffineCodec:
    """Frozen per-dimension min/max calibration.

    ``low`` is the minimum of each dimension and ``scale`` is
    ``(max - min) / 255``, so ``q = round((v - low) / scale)`` maps the
    calibration range to ``uint8``.
    """

    low: np.ndarray
    scale: np.ndarray

    def __post_init__(self) -> None:
        low = np.asarray(self.low, dtype=np.float32).ravel()
        scale = np.asarray(self.scale, dtype=np.float32).ravel()
        if low.size == 0 or low.size != scale.size:
            raise ValueError("low and scale must be non-empty and the same length")
        if not np.all(np.isfinite(low)) or not np.all(np.isfinite(scale)):
            raise ValueError("low and scale must be finite")
        if np.any(scale <= 0):
            raise ValueError("scale must be positive")
        object.__setattr__(self, "low", low)
        object.__setattr__(self, "scale", scale)
        return

    @property
    def dim(self) -> int:
        """Number of encoded dimensions."""
        return int(self.low.size)

    def quantize(self, vectors) -> np.ndarray:
        """Quantise float vectors into ``uint8`` codes."""
        array = _as_matrix(vectors, self.dim, "vectors")
        scaled = (array - self.low) / self.scale
        return np.rint(scaled).clip(0, _CODE_MAX).astype(np.uint8)

    def dequantize(self, codes) -> np.ndarray:
        """Decode ``uint8`` codes back into float32 vectors."""
        array = np.asarray(codes)
        if array.ndim == 1:
            array = array.reshape(1, -1)
        if array.ndim != 2 or array.shape[1] != self.dim:
            raise ValueError(f"codes must have shape (n, {self.dim})")
        return self.low + array.astype(np.float32) * self.scale

    def to_dict(self) -> dict:
        """Serialise the calibration for the index manifest."""
        return {
            "low": [float(value) for value in self.low],
            "scale": [float(value) for value in self.scale],
        }

    @classmethod
    def from_dict(cls, values: dict) -> "AffineCodec":
        """Restore a codec from its manifest representation."""
        return cls(
            low=np.asarray(values["low"], dtype=np.float32),
            scale=np.asarray(values["scale"], dtype=np.float32),
        )

    def sha256(self) -> str:
        """Hash the frozen calibration so a reader can detect a mismatch."""
        digest = hashlib.sha256()
        digest.update(self.low.tobytes())
        digest.update(self.scale.tobytes())
        return digest.hexdigest()


def fit_affine_codec(vectors) -> AffineCodec:
    """Fit a per-dimension affine codec on a calibration sample."""
    array = np.asarray(vectors, dtype=np.float32)
    if array.ndim != 2 or array.shape[0] == 0 or array.shape[1] == 0:
        raise ValueError("a non-empty 2-D calibration sample is required")
    low = array.min(axis=0)
    high = array.max(axis=0)
    scale = (high - low) / _CODE_MAX
    # A dimension that never varies carries no information; give it a unit
    # scale so decoding returns the constant value instead of dividing by zero.
    scale = np.where(scale > 0, scale, 1.0).astype(np.float32)
    return AffineCodec(low=low, scale=scale)


def exact_cosine(query, codes, codec: AffineCodec) -> np.ndarray:
    """Cosine similarity between a query and decoded candidate codes."""
    vector = np.asarray(query, dtype=np.float32).ravel()
    if vector.size != codec.dim:
        raise ValueError(f"query has {vector.size} dimensions, expected {codec.dim}")
    decoded = codec.dequantize(codes)
    norms = np.linalg.norm(decoded, axis=1, keepdims=True)
    decoded = decoded / np.maximum(norms, 1e-12)
    query_norm = float(np.linalg.norm(vector))
    if query_norm <= 0:
        raise ValueError("query vector must be non-zero")
    return decoded @ (vector / query_norm)


def save_affine_codec(path: str | Path, codec: AffineCodec) -> Path:
    """Write a frozen codec calibration to JSON."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(
        json.dumps(codec.to_dict(), indent=2, sort_keys=True),
        encoding="utf-8",
    )
    return target


def load_affine_codec(path: str | Path) -> AffineCodec:
    """Load a frozen codec calibration from JSON."""
    return AffineCodec.from_dict(json.loads(Path(path).read_text(encoding="utf-8")))
