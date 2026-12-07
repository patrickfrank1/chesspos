"""Compact on-disk codecs for motif features and packed token streams.

The feature record layout is defined in ``docs/plan_motif_feature_etl.md``
(§4.2): one fixed-size 387-byte record per position, split into a
bit-packed binary section, a ``uint8`` count section, a ``float32`` numeric
section and a ``uint8`` categorical/ordinal section.

The token layout (``uint8_packed_v1``) keeps the model-facing framing exactly
as before — ``CLS + (segment + SEP) * n_positions`` — but stores it as
``uint8`` binary instead of a ``list<int16>``. Reconstruction is a cast, so the
read path is byte-for-byte backward compatible with the old dataset.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import cached_property

import numpy as np

from src.dataset.motifs import MotifKind, MotifSchema
from src.dataset.token_stream import (
    CLS,
    MASK,
    PAD,
    SEGMENT_LEN,
    SEP,
    VOCAB_SIZE,
)

BINARY_BYTES_PER_POSITION = 15
COUNT_BYTES_PER_POSITION = 273
NUMERIC_BYTES_PER_POSITION = 88
CLASS_BYTES_PER_POSITION = 11
RECORD_BYTES = 387

TOKENS_PER_POSITION = SEGMENT_LEN + 1
TOKEN_LAYOUT = "uint8_packed_v1"


def _validated_stream(packed: np.ndarray, n_positions: int) -> np.ndarray:
    """Validate a packed stream and return it as a flat integer array."""
    values = np.asarray(packed)
    if values.ndim != 1:
        raise ValueError("packed token stream must be one-dimensional")
    if values.size != 1 + n_positions * TOKENS_PER_POSITION:
        raise ValueError(
            "packed length does not match n_positions: "
            f"{values.size} != 1 + {n_positions} * {TOKENS_PER_POSITION}"
        )
    values = values.astype(np.int16, copy=False)
    if values[0] != CLS:
        raise ValueError("packed token stream must start with CLS")
    if np.any(values == PAD) or np.any(values == MASK):
        raise ValueError("stored gold tokens must not contain PAD or MASK")
    if int(values.min()) < 0 or int(values.max()) >= VOCAB_SIZE:
        raise ValueError(f"token values must be in [0, {VOCAB_SIZE})")
    separators = values[TOKENS_PER_POSITION::TOKENS_PER_POSITION]
    if not np.all(separators == SEP):
        raise ValueError("every position must end with a SEP token")
    return values


def encode_tokens(packed, n_positions: int | None = None) -> bytes:
    """Encode a packed ``CLS + (segment + SEP) * n`` stream as ``uint8`` bytes."""
    values = np.asarray(packed)
    if values.ndim != 1:
        raise ValueError("packed token stream must be one-dimensional")
    if n_positions is None:
        if values.size < 1 or (values.size - 1) % TOKENS_PER_POSITION != 0:
            raise ValueError(
                f"packed length is not 1 + n * {TOKENS_PER_POSITION}: {values.size}"
            )
        n_positions = (values.size - 1) // TOKENS_PER_POSITION
    values = _validated_stream(values, n_positions)
    return values.astype(np.uint8).tobytes()


def decode_tokens(blob: bytes, n_positions: int) -> np.ndarray:
    """Decode a ``uint8_packed_v1`` blob into its flat ``uint8`` stream."""
    if n_positions < 0:
        raise ValueError("n_positions cannot be negative")
    expected = 1 + n_positions * TOKENS_PER_POSITION
    if len(blob) != expected:
        raise ValueError(
            f"token blob length {len(blob)} does not match {n_positions} "
            f"positions (expected {expected})"
        )
    values = np.frombuffer(blob, dtype=np.uint8)
    _validated_stream(values, n_positions)
    return values


def reconstruct_packed(tokens: np.ndarray) -> np.ndarray:
    """Return the ``int16`` packed stream the model expects."""
    values = np.asarray(tokens)
    if values.ndim != 1:
        raise ValueError("token stream must be one-dimensional")
    if values.size < 1 or (values.size - 1) % TOKENS_PER_POSITION != 0:
        raise ValueError(
            f"token stream length is not 1 + n * {TOKENS_PER_POSITION}: {values.size}"
        )
    n_positions = (values.size - 1) // TOKENS_PER_POSITION
    _validated_stream(values, n_positions)
    return values.astype(np.int16)


def split_content_positions(packed: np.ndarray) -> list[np.ndarray]:
    """Split a validated packed stream into its 67-token board segments."""
    values = np.asarray(packed)
    if values.size < 1 or (values.size - 1) % TOKENS_PER_POSITION != 0:
        raise ValueError("packed token stream has an invalid length")
    n_positions = (values.size - 1) // TOKENS_PER_POSITION
    values = _validated_stream(values, n_positions)
    return [
        values[
            1 + index * TOKENS_PER_POSITION : 1
            + index * TOKENS_PER_POSITION
            + SEGMENT_LEN
        ]
        for index in range(n_positions)
    ]


@dataclass(frozen=True)
class MotifFeatureCodec:
    """Schema-derived encoder/decoder for fixed-size feature records."""

    schema: MotifSchema

    @cached_property
    def binary_indices(self) -> np.ndarray:
        """Indices of the bit-packed binary channels."""
        return self._indices((MotifKind.BINARY,))

    @cached_property
    def count_indices(self) -> np.ndarray:
        """Indices of the ``uint8`` count channels."""
        return self._indices((MotifKind.COUNT,))

    @cached_property
    def numeric_indices(self) -> np.ndarray:
        """Indices of the ``float32`` numeric channels."""
        return self._indices((MotifKind.NUMERIC,))

    @cached_property
    def class_indices(self) -> np.ndarray:
        """Indices of the categorical and ordinal class-id channels."""
        return self._indices((MotifKind.CATEGORICAL, MotifKind.ORDINAL))

    def _indices(self, kinds: tuple[MotifKind, ...]) -> np.ndarray:
        return np.asarray(
            [
                index
                for index, channel in enumerate(self.schema.channels)
                if channel.kind in kinds
            ],
            dtype=np.int64,
        )

    @cached_property
    def binary_bytes(self) -> int:
        """Bytes used by the bit-packed binary section."""
        return (int(self.binary_indices.size) + 7) // 8

    @cached_property
    def count_bytes(self) -> int:
        """Bytes used by the count section."""
        return int(self.count_indices.size)

    @cached_property
    def numeric_bytes(self) -> int:
        """Bytes used by the ``float32`` numeric section."""
        return 4 * int(self.numeric_indices.size)

    @cached_property
    def class_bytes(self) -> int:
        """Bytes used by the class-id section."""
        return int(self.class_indices.size)

    @cached_property
    def record_bytes(self) -> int:
        """Total bytes per position."""
        return (
            self.binary_bytes + self.count_bytes + self.numeric_bytes + self.class_bytes
        )

    @cached_property
    def schema_hash(self) -> str:
        """Canonical schema hash used in the feature tree path."""
        return self.schema.hash

    @cached_property
    def held_out_mask(self) -> np.ndarray:
        """Boolean mask over channels reserved for the generalisation probe."""
        held_out = self.schema.held_out_ids
        return np.asarray(
            [channel.motif_id in held_out for channel in self.schema.channels],
            dtype=np.bool_,
        )

    def encode(self, vector: np.ndarray) -> bytes:
        """Encode one feature vector as a fixed-size record."""
        values = np.asarray(vector, dtype=np.float32)
        expected = self.schema.n_features
        if values.shape != (expected,):
            raise ValueError(
                f"feature vector must have shape ({expected},), got {values.shape}"
            )

        binary = values[self.binary_indices]
        if not np.all((binary == 0.0) | (binary == 1.0)):
            raise ValueError("binary channels must be 0 or 1")
        packed_binary = np.packbits(binary.astype(np.uint8), bitorder="big")

        counts = self._integer_section(values, self.count_indices, "count")
        numerics = values[self.numeric_indices].astype("<f4", copy=False)
        classes = self._integer_section(values, self.class_indices, "class")

        return b"".join(
            (
                packed_binary.tobytes(),
                counts.tobytes(),
                numerics.tobytes(),
                classes.tobytes(),
            )
        )

    @staticmethod
    def _integer_section(
        values: np.ndarray, indices: np.ndarray, name: str
    ) -> np.ndarray:
        if indices.size == 0:
            return np.empty(0, dtype=np.uint8)
        section = values[indices]
        if not np.all(np.isfinite(section)):
            raise ValueError(f"{name} channels must be finite")
        rounded = np.rint(section)
        if not np.array_equal(section, rounded):
            raise ValueError(f"{name} channels must be integers")
        if float(rounded.min()) < 0.0 or float(rounded.max()) > 255.0:
            raise ValueError(f"{name} channels must be in [0, 255]")
        return rounded.astype(np.uint8)

    def decode(self, blob: bytes, n_positions: int) -> np.ndarray:
        """Decode exactly ``n_positions`` records."""
        if n_positions < 0:
            raise ValueError("n_positions cannot be negative")
        expected = n_positions * self.record_bytes
        if len(blob) != expected:
            raise ValueError(
                f"feature blob length {len(blob)} does not match "
                f"{n_positions} positions (expected {expected})"
            )
        return self.decode_range(blob, 0, n_positions)

    def decode_range(self, blob: bytes, start: int, count: int) -> np.ndarray:
        """Decode ``count`` records starting at ``start`` without copying more."""
        if start < 0 or count < 0:
            raise ValueError("start and count must be non-negative")
        record = self.record_bytes
        if record <= 0 or len(blob) % record != 0:
            raise ValueError(
                f"feature blob length {len(blob)} is not a multiple of "
                f"the record size {record}"
            )
        total = len(blob) // record
        if start + count > total:
            raise ValueError(
                f"requested records [{start}, {start + count}) exceed "
                f"the {total} records in the blob"
            )
        output = np.zeros((count, self.schema.n_features), dtype=np.float32)
        if count == 0:
            return output
        raw = np.frombuffer(
            blob,
            dtype=np.uint8,
            count=count * record,
            offset=start * record,
        ).reshape(count, record)
        cursor = 0
        binary_bytes = self.binary_bytes
        binary = np.unpackbits(
            raw[:, cursor : cursor + binary_bytes],
            axis=1,
            bitorder="big",
            count=int(self.binary_indices.size),
        )
        output[:, self.binary_indices] = binary.astype(np.float32)
        cursor += binary_bytes
        output[:, self.count_indices] = raw[
            :, cursor : cursor + self.count_bytes
        ].astype(np.float32)
        cursor += self.count_bytes
        numerics = np.ascontiguousarray(
            raw[:, cursor : cursor + self.numeric_bytes]
        ).view("<f4")
        output[:, self.numeric_indices] = numerics.astype(np.float32)
        cursor += self.numeric_bytes
        output[:, self.class_indices] = raw[
            :, cursor : cursor + self.class_bytes
        ].astype(np.float32)
        return output
