"""64-bit binary signatures for the Hamming candidate index.

The signature is a deterministic, frozen view of the affine int8 codes:
bit ``i`` is set when ``code[i] >= 128``. Sixty-four dimensions therefore pack
into 8 bytes, which LanceDB indexes with IVF_FLAT/Hamming. The signature is only
a candidate key; final ranking uses the decoded int8 codes.
"""

from __future__ import annotations

import math

import numpy as np

SIGNATURE_BITS = 64
SIGNATURE_THRESHOLD = 128


def signature_bytes(dim: int) -> int:
    """Number of packed bytes for a ``dim``-dimensional signature."""
    if dim <= 0:
        raise ValueError("dim must be positive")
    return max(1, math.ceil(dim / 8))


def binary_signature(codes) -> np.ndarray:
    """Pack each row of affine int8 codes into a binary signature.

    A 1-D input is treated as one row. The result has shape
    ``(n, signature_bytes(dim))`` and dtype ``uint8``.
    """
    array = np.asarray(codes)
    if array.ndim == 1:
        array = array.reshape(1, -1)
    if array.ndim != 2 or array.shape[1] == 0:
        raise ValueError("codes must be a non-empty 1-D or 2-D array")
    if array.dtype.kind not in "ui":
        raise ValueError("codes must be an integer array")
    bits = (array >= SIGNATURE_THRESHOLD).astype(np.uint8)
    return np.packbits(bits, axis=1, bitorder="little").astype(np.uint8)


def query_signature(codes) -> np.ndarray:
    """Return the 1-D packed signature for one query code row."""
    return binary_signature(codes)[0]
