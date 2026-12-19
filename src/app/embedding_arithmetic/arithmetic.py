"""Latent arithmetic helpers for the board add/subtract demo."""

from __future__ import annotations

from typing import Literal

import numpy as np

Operation = Literal["add", "subtract"]
OPERATIONS: tuple[str, ...] = ("add", "subtract")


def combine_latents(
    start: np.ndarray,
    end: np.ndarray,
    operation: str,
) -> np.ndarray:
    """Add or subtract two raw position latents element-wise."""
    if operation not in OPERATIONS:
        raise ValueError(f"operation must be one of {OPERATIONS}, got {operation!r}")
    start_values = np.asarray(start, dtype=np.float32).ravel()
    end_values = np.asarray(end, dtype=np.float32).ravel()
    if start_values.shape != end_values.shape:
        raise ValueError(
            f"latent dimension mismatch: {start_values.size} != {end_values.size}"
        )
    if operation == "add":
        result = start_values + end_values
    else:
        result = start_values - end_values
    return result.astype(np.float32)
