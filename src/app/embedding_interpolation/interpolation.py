"""Latent interpolation and decoder readout helpers."""

from __future__ import annotations

import numpy as np

from src.dataset.token_stream import (
    CASTLE_BASE,
    EMPTY,
    EP_BASE,
    N_SLOTS,
    SEGMENT_LEN,
    TURN_BLACK,
    TURN_WHITE,
    VOCAB_SIZE,
)


def interpolate_latents(
    start: np.ndarray,
    end: np.ndarray,
    *,
    nodes: int = 7,
) -> np.ndarray:
    """Return ``nodes`` equidistant linear blends between two raw latents."""
    start_values = np.asarray(start, dtype=np.float32).ravel()
    end_values = np.asarray(end, dtype=np.float32).ravel()
    if start_values.shape != end_values.shape:
        raise ValueError(
            f"latent dimension mismatch: {start_values.size} != {end_values.size}"
        )
    if nodes < 1:
        raise ValueError("nodes must be at least 1")
    alphas = np.linspace(0.0, 1.0, nodes, dtype=np.float32)
    blended = (1.0 - alphas)[:, None] * start_values[None, :] + alphas[
        :, None
    ] * end_values[None, :]
    return blended.astype(np.float32)


def normalize_rows(vectors: np.ndarray) -> np.ndarray:
    """L2-normalize every row of a 2-D vector array."""
    values = np.asarray(vectors, dtype=np.float32)
    norms = np.linalg.norm(values, axis=-1, keepdims=True)
    if np.any(norms <= 0.0):
        raise ValueError("cannot normalize a zero vector")
    return values / norms


def board_tokens_from_logits(logits: np.ndarray) -> np.ndarray:
    """Decode per-slot token logits into a 67-token board segment.

    Each slot restricts the argmax to the token range valid for that slot:
    square slots only allow ``EMPTY`` or a piece token, the three metadata
    slots only allow their own turn/castling/en-passant tokens. Special and
    padding tokens can therefore never leak into the decoded board.
    """
    values = np.asarray(logits, dtype=np.float32)
    if (
        values.ndim != 2
        or values.shape[0] != SEGMENT_LEN
        or values.shape[1] < VOCAB_SIZE
    ):
        raise ValueError(
            "expected logits of shape "
            f"({SEGMENT_LEN}, {VOCAB_SIZE}) or wider, got {values.shape}"
        )
    masked = np.full(values.shape, -np.inf, dtype=np.float32)
    masked[:N_SLOTS, EMPTY:TURN_WHITE] = values[:N_SLOTS, EMPTY:TURN_WHITE]
    masked[N_SLOTS, TURN_WHITE : TURN_BLACK + 1] = values[
        N_SLOTS, TURN_WHITE : TURN_BLACK + 1
    ]
    masked[N_SLOTS + 1, CASTLE_BASE : CASTLE_BASE + 16] = values[
        N_SLOTS + 1, CASTLE_BASE : CASTLE_BASE + 16
    ]
    masked[N_SLOTS + 2, EP_BASE : EP_BASE + 17] = values[
        N_SLOTS + 2, EP_BASE : EP_BASE + 17
    ]
    return masked.argmax(axis=-1).astype(np.int16)
