"""BDD tests for the per-dimension affine int8 vector codec."""

from __future__ import annotations

import numpy as np
import pytest

from bdd import given, then, when
from src.search.embedder import QuantizingEmbedder
from src.search.vector_codec import (
    AffineCodec,
    exact_cosine,
    fit_affine_codec,
    load_affine_codec,
    save_affine_codec,
)
from position_support import FakeEmbedder


def test_fit_uses_per_dimension_min_and_max():
    with given("two vectors with distinct per-dimension ranges"):
        vectors = np.array(
            [
                [-1.0, 10.0, 0.0],
                [3.0, 20.0, 5.0],
            ],
            dtype=np.float32,
        )

    with when("the affine codec is fitted"):
        codec = fit_affine_codec(vectors)

    with then("low and scale follow each dimension"):
        assert codec.low.tolist() == pytest.approx([-1.0, 10.0, 0.0])
        assert codec.scale.tolist() == pytest.approx(
            [4.0 / 255.0, 10.0 / 255.0, 5.0 / 255.0]
        )
        assert codec.dim == 3
    return


def test_minimum_and_maximum_map_to_the_code_extremes():
    with given("a fitted codec and the calibration vectors"):
        vectors = np.array([[-1.0, 10.0], [3.0, 20.0]], dtype=np.float32)
        codec = fit_affine_codec(vectors)

    with when("the vectors are quantised"):
        codes = codec.quantize(vectors)

    with then("the extremes become 0 and 255"):
        assert codes.dtype == np.uint8
        assert codes[0].tolist() == [0, 0]
        assert codes[1].tolist() == [255, 255]
    return


def test_quantisation_clips_out_of_range_values():
    with given("a codec calibrated on [0, 1] and a vector outside that range"):
        codec = fit_affine_codec(np.array([[0.0], [1.0]], dtype=np.float32))
        vector = np.array([[-5.0], [7.0]], dtype=np.float32)

    with when("the vector is quantised"):
        codes = codec.quantize(vector)

    with then("the codes saturate instead of wrapping"):
        assert codes.tolist() == [[0], [255]]
    return


def test_constant_dimension_does_not_divide_by_zero():
    with given("a dimension that never changes"):
        vectors = np.array([[1.0, 2.0], [1.0, 4.0]], dtype=np.float32)

    with when("the codec is fitted"):
        codec = fit_affine_codec(vectors)

    with then("the dimension keeps a positive scale and decodes to the constant"):
        assert np.all(codec.scale > 0)
        decoded = codec.dequantize(codec.quantize(vectors))
        assert decoded[:, 0].tolist() == pytest.approx([1.0, 1.0])
    return


def test_dequantised_vectors_stay_within_one_step():
    with given("random vectors and a fitted codec"):
        rng = np.random.default_rng(7)
        vectors = rng.normal(size=(32, 16)).astype(np.float32)
        codec = fit_affine_codec(vectors)

    with when("the vectors are quantised and decoded"):
        decoded = codec.dequantize(codec.quantize(vectors))

    with then("every value is within one quantisation step of the original"):
        error = np.abs(decoded - vectors)
        assert np.all(error <= codec.scale + 1e-6)
    return


def test_exact_cosine_uses_the_decoded_vectors():
    with given("a query, candidates, and a fitted codec"):
        rng = np.random.default_rng(11)
        vectors = rng.normal(size=(8, 12)).astype(np.float32)
        codec = fit_affine_codec(vectors)
        query = vectors[0]
        codes = codec.quantize(vectors)

    with when("the candidates are ranked by exact cosine on decoded codes"):
        scores = exact_cosine(query, codes, codec)

    with then("the ranking matches a float32 cosine on the decoded vectors"):
        decoded = codec.dequantize(codes)
        decoded /= np.linalg.norm(decoded, axis=1, keepdims=True)
        expected = decoded @ (query / np.linalg.norm(query))
        assert scores == pytest.approx(expected, abs=1e-6)
    return


def test_codec_roundtrips_through_a_dict():
    with given("a fitted codec"):
        vectors = np.random.default_rng(3).normal(size=(4, 6)).astype(np.float32)
        codec = fit_affine_codec(vectors)

    with when("the codec is serialised and restored"):
        restored = AffineCodec.from_dict(codec.to_dict())

    with then("the arrays are preserved exactly"):
        assert restored.dim == codec.dim
        assert np.array_equal(restored.low, codec.low)
        assert np.array_equal(restored.scale, codec.scale)
        assert restored.sha256() == codec.sha256()
    return


def test_mismatched_vector_width_is_rejected():
    with given("a codec fitted for three dimensions"):
        codec = fit_affine_codec(np.zeros((2, 3), dtype=np.float32))

    with when("a two-dimensional vector is quantised"):
        with pytest.raises(ValueError):
            codec.quantize(np.zeros((1, 2), dtype=np.float32))

    with then("the codec rejects the input"):
        pass
    return


def test_codec_roundtrips_through_json(tmp_path):
    with given("a fitted codec and a JSON path"):
        vectors = np.random.default_rng(5).normal(size=(8, 8)).astype(np.float32)
        codec = fit_affine_codec(vectors)
        path = tmp_path / "codec.json"

    with when("the codec is saved and loaded"):
        saved = save_affine_codec(path, codec)
        restored = load_affine_codec(path)

    with then("the calibration is preserved exactly"):
        assert saved == path
        assert restored.dim == codec.dim
        assert np.array_equal(restored.low, codec.low)
        assert np.array_equal(restored.scale, codec.scale)
        assert restored.sha256() == codec.sha256()
    return


def test_quantizing_embedder_returns_int8_codes():
    with given("a base embedder and a codec fitted on its outputs"):
        base = FakeEmbedder(dim=8)
        codec = fit_affine_codec(base.embed([np.zeros(67, dtype=np.int16)] * 4))
        embedder = QuantizingEmbedder(base, codec)

    with when("a segment is embedded"):
        codes = embedder.embed([np.zeros(67, dtype=np.int16)])

    with then("the result is a uint8 code row"):
        assert codes.dtype == np.uint8
        assert codes.shape == (1, 8)
        assert embedder.quantized is True
        assert embedder.dim == base.dim
    return
