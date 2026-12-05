"""Golden parity for the optimized motif extractor.

The corpus in ``test/data/motif_golden_v1.npz`` was generated from the
unoptimized reference extractor before caching/bitboards/Numba were added.
Every channel must stay bit-exact; the feature tree is keyed by schema hash,
so a silent label change would corrupt a mixed dataset.
"""

from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np
import pytest

from bdd import given, then, when
from src.dataset.motifs import MotifSchema, extract_features_from_segment

GOLDEN = Path(__file__).resolve().parents[1] / "data" / "motif_golden_v1.npz"
EXPECTED_SHA256 = "ab1d10dd244bc0e5d4e87c7fca153c29e9e49ba55aac60fe9423f04a531e242b"


@pytest.fixture(scope="module")
def golden():
    with np.load(GOLDEN) as data:
        return data["segments"], data["features"]


class TestGoldenParity:
    def test_feature_vectors_are_bit_exact(self, golden):
        with given("the frozen reference corpus of edge cases and real games"):
            segments, expected = golden
            schema = MotifSchema.default()

        with when("every segment is re-extracted with the optimized path"):
            actual = np.stack(
                [extract_features_from_segment(segment, schema) for segment in segments]
            ).astype(np.float32)

        with then("all 426 channels match exactly"):
            assert actual.shape == expected.shape
            assert np.array_equal(actual, expected)
            assert hashlib.sha256(actual.tobytes()).hexdigest() == EXPECTED_SHA256
        return
