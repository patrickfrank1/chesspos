"""Phase 1 specification for the motif-feature and packed-token codecs.

These tests describe the on-disk record layout from
``docs/plan_motif_feature_etl.md`` (§4.1, §4.2). They are written before the
implementation and fail until ``src/dataset/motif_features.py`` exists.
"""

from __future__ import annotations

import numpy as np
import pytest

from bdd import given, then, when
from optimized_support import make_game_row
from src.dataset.motif_features import (
    BINARY_BYTES_PER_POSITION,
    CLASS_BYTES_PER_POSITION,
    COUNT_BYTES_PER_POSITION,
    NUMERIC_BYTES_PER_POSITION,
    RECORD_BYTES,
    MotifFeatureCodec,
    decode_tokens,
    encode_tokens,
    reconstruct_packed,
)
from src.dataset.motifs import MotifKind, MotifSchema, extract_features_from_segment
from src.dataset.token_stream import CLS, MASK, PAD, SEGMENT_LEN, SEP, VOCAB_SIZE


@pytest.fixture
def schema() -> MotifSchema:
    return MotifSchema.default()


@pytest.fixture
def codec(schema: MotifSchema) -> MotifFeatureCodec:
    return MotifFeatureCodec(schema)


@pytest.fixture
def vector(schema: MotifSchema) -> np.ndarray:
    return extract_features_from_segment(make_game_row(7)["segments"][1], schema)


class TestRecordLayout:
    def test_record_size_matches_the_plan(self, codec: MotifFeatureCodec):
        with given("the default motif schema"):
            pass

        with when("the codec derives its record layout"):
            sizes = (
                codec.binary_indices.size,
                codec.count_indices.size,
                codec.numeric_indices.size,
                codec.class_indices.size,
            )

        with then("120/273/22/11 channels fit in a 387-byte record"):
            assert sizes == (120, 273, 22, 11)
            assert codec.record_bytes == RECORD_BYTES == 387
            assert codec.binary_bytes == 15
            assert codec.count_bytes == 273
            assert codec.numeric_bytes == 88
            assert codec.class_bytes == 11
            assert (
                codec.binary_bytes
                + codec.count_bytes
                + codec.numeric_bytes
                + codec.class_bytes
                == codec.record_bytes
            )
        return

    def test_section_indices_partition_the_schema(
        self, schema: MotifSchema, codec: MotifFeatureCodec
    ):
        with given("the codec's section index arrays"):
            indices = np.concatenate(
                [
                    codec.binary_indices,
                    codec.count_indices,
                    codec.numeric_indices,
                    codec.class_indices,
                ]
            )
            by_kind = {
                MotifKind.BINARY: codec.binary_indices,
                MotifKind.COUNT: codec.count_indices,
                MotifKind.NUMERIC: codec.numeric_indices,
            }
            class_indices = [
                index
                for index, channel in enumerate(schema.channels)
                if channel.kind in (MotifKind.CATEGORICAL, MotifKind.ORDINAL)
            ]

        with when("the indices are inspected"):
            expected = {**by_kind, "class": np.array(class_indices)}

        with then("every channel appears exactly once in its kind's section"):
            assert indices.size == schema.n_features
            assert sorted(indices.tolist()) == list(range(schema.n_features))
            for kind, expected_indices in expected.items():
                if kind == "class":
                    assert np.array_equal(
                        np.sort(codec.class_indices), np.sort(expected_indices)
                    )
                    continue
                selected = np.array(
                    [channel.kind is kind for channel in schema.channels]
                )
                assert np.array_equal(
                    np.flatnonzero(selected),
                    expected_indices,
                )
            assert (
                codec.binary_indices.size
                + codec.count_indices.size
                + codec.numeric_indices.size
                + codec.class_indices.size
                == schema.n_features
            )
        return

    def test_schema_hash_matches_the_schema(self, schema, codec):
        with given("a codec over the default schema"):
            pass

        with when("the schema hash is read"):
            digest = codec.schema_hash

        with then("it equals MotifSchema.hash"):
            assert digest == schema.hash
            assert len(digest) == 64
        return

    def test_held_out_mask_matches_schema(self, schema, codec):
        with given("the held-out motif ids"):
            held_out = schema.held_out_ids

        with when("the codec builds its held-out mask"):
            mask = codec.held_out_mask

        with then("exactly the channels of held-out motifs are marked"):
            expected = np.array(
                [channel.motif_id in held_out for channel in schema.channels]
            )
            assert mask.dtype == np.bool_
            assert mask.shape == (schema.n_features,)
            assert np.array_equal(mask, expected)
            assert mask.sum() > 0
            assert mask.sum() < schema.n_features
        return


class TestFeatureRoundTrip:
    def test_encode_decode_is_exact(self, codec, vector):
        with given("a real position's 426-channel float32 vector"):
            pass

        with when("it is encoded and decoded"):
            blob = codec.encode(vector)
            decoded = codec.decode(blob, 1)

        with then("the record is 387 bytes and the vector is bit-exact"):
            assert len(blob) == codec.record_bytes
            assert decoded.shape == (1, codec.schema.n_features)
            assert decoded.dtype == np.float32
            assert np.array_equal(decoded[0], vector.astype(np.float32))
        return

    def test_sections_use_the_plan_layout(self, codec):
        with given("a vector with distinctive values per section"):
            vector = np.zeros(codec.schema.n_features, dtype=np.float32)
            vector[codec.count_indices[:3]] = [1.0, 2.0, 3.0]
            vector[codec.numeric_indices[:2]] = [0.25, -7.5]
            vector[codec.class_indices[:2]] = [2.0, 4.0]
            vector[codec.binary_indices[0]] = 1.0

        with when("the vector is encoded"):
            blob = codec.encode(vector)

        with then("binary, count, numeric and class sections are contiguous"):
            offset = 0
            binary = blob[offset : offset + codec.binary_bytes]
            offset += codec.binary_bytes
            counts = blob[offset : offset + codec.count_bytes]
            offset += codec.count_bytes
            numerics = blob[offset : offset + codec.numeric_bytes]
            offset += codec.numeric_bytes
            classes = blob[offset : offset + codec.class_bytes]
            assert len(binary) == BINARY_BYTES_PER_POSITION
            assert len(counts) == COUNT_BYTES_PER_POSITION
            assert len(numerics) == NUMERIC_BYTES_PER_POSITION
            assert len(classes) == CLASS_BYTES_PER_POSITION
            assert list(counts[:3]) == [1, 2, 3]
            assert np.frombuffer(numerics[:8], dtype="<f4").tolist() == [0.25, -7.5]
            assert list(classes[:2]) == [2, 4]
        return

    def test_binary_bits_are_msb_first(self, codec):
        with given("all-zero vectors with one binary channel set"):
            cases = {0: (0, 0x80), 7: (0, 0x01), 8: (1, 0x80)}

        with when("each vector is encoded"):
            encoded = {}
            for index, (byte_index, _) in cases.items():
                vector = np.zeros(codec.schema.n_features, dtype=np.float32)
                vector[codec.binary_indices[index]] = 1.0
                encoded[index] = (codec.encode(vector), byte_index)

        with then("channel i maps to byte i//8 with bit 7-(i%8)"):
            for index, (blob, byte_index) in encoded.items():
                assert blob[byte_index] & cases[index][1]
                # Only one bit is set in the whole binary section.
                assert sum(bin(byte).count("1") for byte in blob[:15]) == 1
        return

    def test_numeric_float32_is_bit_exact(self, codec):
        with given("numeric values that float32 can represent exactly"):
            values = np.array([0.0, 1.0, 0.5, -64.0, 39.0, 7.0], dtype=np.float32)
            vector = np.zeros(codec.schema.n_features, dtype=np.float32)
            vector[codec.numeric_indices[: len(values)]] = values

        with when("the record is encoded and decoded"):
            blob = codec.encode(vector)
            decoded = codec.decode(blob, 1)[0]

        with then("every numeric channel survives exactly"):
            assert np.array_equal(decoded[codec.numeric_indices[: len(values)]], values)
        return

    def test_decode_range_slices_records(self, codec):
        with given("three positions with distinct count values"):
            vectors = []
            for value in (10, 20, 30):
                vector = np.zeros(codec.schema.n_features, dtype=np.float32)
                vector[codec.count_indices[0]] = value
                vectors.append(vector)
            blob = b"".join(codec.encode(vector) for vector in vectors)

        with when("ranges at the boundaries are decoded"):
            first = codec.decode_range(blob, 0, 1)
            middle = codec.decode_range(blob, 1, 1)
            last = codec.decode_range(blob, 2, 1)
            empty = codec.decode_range(blob, 3, 0)
            whole = codec.decode_range(blob, 0, 3)

        with then("only the requested records are returned, in order"):
            assert first[0, codec.count_indices[0]] == 10
            assert middle[0, codec.count_indices[0]] == 20
            assert last[0, codec.count_indices[0]] == 30
            assert empty.shape == (0, codec.schema.n_features)
            assert whole.shape == (3, codec.schema.n_features)
            assert whole[:, codec.count_indices[0]].tolist() == [10, 20, 30]
        return

    def test_decode_range_rejects_out_of_bounds(self, codec, vector):
        with given("a one-record blob"):
            blob = codec.encode(vector)

        with when("out-of-range ranges are requested"):
            invalid_calls = [
                lambda: codec.decode_range(blob, -1, 1),
                lambda: codec.decode_range(blob, 1, 1),
                lambda: codec.decode_range(blob, 0, 2),
                lambda: codec.decode_range(blob, 0, -1),
            ]

        with then("each request raises ValueError"):
            for call in invalid_calls:
                with pytest.raises(ValueError):
                    call()
        return

    def test_decode_rejects_wrong_blob_length(self, codec, vector):
        with given("a valid record plus a truncated copy"):
            blob = codec.encode(vector)

        with when("the blob length does not match n_positions * record_bytes"):
            pass

        with then("decoding raises ValueError"):
            with pytest.raises(ValueError):
                codec.decode(blob[:-1], 1)
            with pytest.raises(ValueError):
                codec.decode(blob, 2)
            with pytest.raises(ValueError):
                codec.decode_range(blob + b"\x00", 0, 1)
        return

    def test_encode_rejects_out_of_range_values(self, codec):
        with given("vectors with values that do not fit their section"):
            count_overflow = np.zeros(codec.schema.n_features, dtype=np.float32)
            count_overflow[codec.count_indices[0]] = 256
            class_overflow = np.zeros(codec.schema.n_features, dtype=np.float32)
            class_overflow[codec.class_indices[0]] = 300
            bad_binary = np.zeros(codec.schema.n_features, dtype=np.float32)
            bad_binary[codec.binary_indices[0]] = 2

        with when("each vector is encoded"):
            pass

        with then("ValueError is raised"):
            with pytest.raises(ValueError):
                codec.encode(count_overflow)
            with pytest.raises(ValueError):
                codec.encode(class_overflow)
            with pytest.raises(ValueError):
                codec.encode(bad_binary)
        return

    def test_encode_rejects_wrong_shape(self, codec, vector):
        with given("a vector with the wrong channel count"):
            pass

        with when("it is encoded"):
            pass

        with then("ValueError is raised"):
            with pytest.raises(ValueError):
                codec.encode(vector[:-1])
            with pytest.raises(ValueError):
                codec.encode(np.stack([vector, vector]))
        return


class TestTokenCodec:
    def test_packed_stream_round_trip(self):
        with given("a source game packed as CLS + (segment + SEP) * n"):
            row = make_game_row(11, 3)
            packed = row["packed"]

        with when("the stream is encoded and decoded"):
            blob = encode_tokens(packed)
            decoded = decode_tokens(blob, row["n_positions"])
            rebuilt = reconstruct_packed(decoded)

        with then("the uint8 blob keeps the exact framing and round-trips"):
            assert len(blob) == 1 + row["n_positions"] * (SEGMENT_LEN + 1)
            assert decoded.dtype == np.uint8
            assert decoded.shape == (len(packed),)
            assert np.array_equal(decoded.astype(np.int16), packed)
            assert rebuilt.dtype == np.int16
            assert np.array_equal(rebuilt, packed)
            assert decoded[0] == CLS
            assert decoded[-1] == SEP
            assert int(decoded.max()) < VOCAB_SIZE
        return

    def test_decode_rejects_length_mismatch(self):
        with given("a packed three-position game"):
            row = make_game_row(12, 3)
            blob = encode_tokens(row["packed"])

        with when("it is decoded with wrong position counts"):
            pass

        with then("ValueError is raised"):
            with pytest.raises(ValueError):
                decode_tokens(blob, row["n_positions"] + 1)
            with pytest.raises(ValueError):
                decode_tokens(blob[:-1], row["n_positions"])
        return

    def test_encode_rejects_broken_framing(self):
        with given("packed streams missing CLS or a SEP"):
            row = make_game_row(13, 2)
            no_cls = row["packed"].copy()
            no_cls[0] = 4
            missing_sep = row["packed"].copy()
            missing_sep[SEGMENT_LEN + 1] = 4
            padded = np.concatenate([row["packed"], [PAD]])
            masked = row["packed"].copy()
            masked[5] = MASK
            out_of_vocab = row["packed"].copy()
            out_of_vocab[5] = VOCAB_SIZE

        with when("each broken stream is encoded"):
            pass

        with then("ValueError is raised for each"):
            for broken in (no_cls, missing_sep, padded, masked, out_of_vocab):
                with pytest.raises(ValueError):
                    encode_tokens(broken)
        return

    def test_encode_rejects_position_count_mismatch(self):
        with given("a packed stream and a disagreeing n_positions"):
            row = make_game_row(14, 2)

        with when("the stream is encoded"):
            pass

        with then("ValueError is raised"):
            with pytest.raises(ValueError):
                encode_tokens(row["packed"], n_positions=3)
        return
