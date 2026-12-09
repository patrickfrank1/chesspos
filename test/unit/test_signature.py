"""BDD tests for the 64-bit binary signature."""

from __future__ import annotations

import numpy as np
import pytest

from bdd import given, then, when
from src.search.signature import (
    SIGNATURE_BITS,
    SIGNATURE_THRESHOLD,
    binary_signature,
    query_signature,
    signature_bytes,
)


def test_signature_constants_match_the_frozen_spec():
    with given("the frozen candidate-index policy"):
        bits = SIGNATURE_BITS
        threshold = SIGNATURE_THRESHOLD

    with when("the constants are inspected"):
        values = (bits, threshold)

    with then("they are 64 bits at the affine midpoint"):
        assert values == (64, 128)
    return


def test_threshold_bit_is_set_at_128_and_above():
    with given("codes below, at, and above the threshold"):
        codes = np.array([[0, 127, 128, 255]], dtype=np.uint8)

    with when("the signature is derived"):
        signature = binary_signature(codes)

    with then("only the top two code values set their bits"):
        bits = np.unpackbits(signature, axis=1, bitorder="little")
        assert bits[0, :4].tolist() == [0, 0, 1, 1]
    return


def test_a_64_dimensional_signature_is_eight_bytes():
    with given("one 64-d code row"):
        codes = np.arange(64, dtype=np.uint8) * 4

    with when("the signature is packed"):
        signature = binary_signature(codes)

    with then("it has shape (1, 8) and dtype uint8"):
        assert signature.shape == (1, 8)
        assert signature.dtype == np.uint8
        assert signature_bytes(64) == 8
    return


def test_one_dimensional_input_is_treated_as_one_row():
    with given("a single 64-d code vector"):
        codes = np.zeros(64, dtype=np.uint8)
        codes[0] = 255

    with when("the signature is derived through both helpers"):
        first = binary_signature(codes)
        second = query_signature(codes)

    with then("both return the same single-row signature"):
        assert first.shape == (1, 8)
        assert np.array_equal(first[0], second)
    return


def test_signature_is_deterministic():
    with given("the same codes evaluated twice"):
        codes = np.array([[10, 200, 128, 129]], dtype=np.uint8)

    with when("the signature is computed twice"):
        first = binary_signature(codes)
        second = binary_signature(codes.copy())

    with then("the bytes are identical"):
        assert np.array_equal(first, second)
    return


def test_signature_is_independent_of_row_batching():
    with given("four code rows"):
        codes = np.array(
            [
                [0, 255, 0, 255],
                [255, 0, 255, 0],
                [128, 128, 127, 127],
                [1, 2, 3, 4],
            ],
            dtype=np.uint8,
        )

    with when("the rows are packed together and one by one"):
        together = binary_signature(codes)
        separately = np.vstack([query_signature(row) for row in codes])

    with then("the signatures agree"):
        assert np.array_equal(together, separately)
    return


def test_padding_bits_are_zero_for_non_byte_aligned_dimensions():
    with given("a 4-dimensional signature"):
        codes = np.array([[255, 255, 255, 255]], dtype=np.uint8)

    with when("the signature is packed"):
        signature = query_signature(codes)

    with then("one byte is produced and the unused high bits stay zero"):
        assert signature.tolist() == [0x0F]
        assert signature_bytes(4) == 1
    return


def test_float_codes_are_rejected():
    with given("a float array instead of integer codes"):
        codes = np.array([[0.0, 200.0]], dtype=np.float32)

    with when("the signature is derived"):
        with pytest.raises(ValueError):
            binary_signature(codes)

    with then("the non-integer input is rejected"):
        pass
    return
