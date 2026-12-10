"""Arrow schema and value objects for the position vector index."""

from __future__ import annotations

import datetime as dt
from dataclasses import dataclass
from typing import Sequence

import numpy as np
import pyarrow as pa

from src.search.codec import POSITION_BYTES
from src.search.signature import binary_signature, signature_bytes

RESULT_UNKNOWN = 0
RESULT_WHITE = 1
RESULT_BLACK = 2
RESULT_DRAW = 3

RESULT_TO_CODE = {
    "": RESULT_UNKNOWN,
    "*": RESULT_UNKNOWN,
    "1-0": RESULT_WHITE,
    "0-1": RESULT_BLACK,
    "1/2-1/2": RESULT_DRAW,
}
CODE_TO_RESULT = {
    RESULT_UNKNOWN: "*",
    RESULT_WHITE: "1-0",
    RESULT_BLACK: "0-1",
    RESULT_DRAW: "1/2-1/2",
}

SPLIT_TO_CODE = {"train": 0, "test": 1}
CODE_TO_SPLIT = {0: "train", 1: "test"}

OP_ECO_SOURCE_UNKNOWN = 0
OP_ECO_SOURCE_HEADER = 1
OP_ECO_SOURCE_DERIVED = 2
OP_ECO_SOURCE_BOOK = 3

GAME_CONTENT_HASH_BYTES = 16

UNKNOWN_DATE = dt.date(1970, 1, 1)


def result_to_code(value: str | None) -> int:
    """Map a PGN result to its compact code."""
    return RESULT_TO_CODE.get((value or "").strip(), RESULT_UNKNOWN)


def code_to_result(value: int) -> str:
    """Map a compact result code back to a PGN result."""
    try:
        return CODE_TO_RESULT[int(value)]
    except KeyError as error:
        raise ValueError(f"Unknown result code {value!r}") from error


def split_to_code(value: str | None) -> int:
    """Map a split name to its compact code."""
    return SPLIT_TO_CODE.get((value or "train").strip().lower(), 0)


def code_to_split(value: int) -> str:
    """Map a compact split code back to a split name."""
    try:
        return CODE_TO_SPLIT[int(value)]
    except KeyError as error:
        raise ValueError(f"Unknown split code {value!r}") from error


def game_id_to_int(value: str) -> int:
    """Convert a 16-hex-character game id to ``uint64``."""
    text = str(value).strip().lower()
    if len(text) != 16:
        raise ValueError("game_id must contain exactly 16 hexadecimal characters")
    try:
        return int(text, 16)
    except ValueError as error:
        raise ValueError(
            "game_id must contain exactly 16 hexadecimal characters"
        ) from error


def game_id_to_hex(value: int) -> str:
    """Format a ``uint64`` game id as 16 lowercase hexadecimal characters."""
    number = int(value)
    if number < 0 or number >= 2**64:
        raise ValueError("game_id must fit in an unsigned 64-bit integer")
    return f"{number:016x}"


def _uint(value: int, bits: int, name: str) -> int:
    number = int(value)
    limit = 2**bits
    if number < 0 or number >= limit:
        raise ValueError(f"{name} must fit in uint{bits}")
    return number


@dataclass(frozen=True)
class PositionRow:
    """One game-position row ready for the vector store."""

    vector: np.ndarray
    packed_position: bytes
    game_id: int
    ply: int
    white_elo: int
    black_elo: int
    utc_date: dt.date
    year: int
    result: str
    split: str
    n_pieces: int
    position_hash: int = 0
    vector_binary: np.ndarray | None = None

    def __post_init__(self) -> None:
        if len(bytes(self.packed_position)) != POSITION_BYTES:
            raise ValueError(f"packed_position must be {POSITION_BYTES} bytes")
        _uint(self.game_id, 64, "game_id")
        _uint(self.position_hash, 64, "position_hash")
        _uint(self.ply, 16, "ply")
        _uint(self.white_elo, 16, "white_elo")
        _uint(self.black_elo, 16, "black_elo")
        _uint(self.year, 16, "year")
        _uint(self.n_pieces, 8, "n_pieces")
        if self.result not in RESULT_TO_CODE:
            raise ValueError(f"Unknown result {self.result!r}")
        if self.split not in SPLIT_TO_CODE:
            raise ValueError(f"Unknown split {self.split!r}")
        if self.vector_binary is not None:
            signature = np.asarray(self.vector_binary, dtype=np.uint8).ravel()
            expected = signature_bytes(np.asarray(self.vector).size)
            if signature.size != expected:
                raise ValueError(
                    f"vector_binary must contain {expected} bytes, got {signature.size}"
                )
        return


def _vector_type(dim: int, dtype: str) -> pa.DataType:
    if dim <= 0:
        raise ValueError("dim must be positive")
    if dtype == "float16":
        return pa.list_(pa.float16(), dim)
    if dtype == "int8":
        return pa.list_(pa.uint8(), dim)
    raise ValueError(f"Unsupported vector dtype {dtype!r}")


def _signature_enabled(dtype: str, signature: bool | None) -> bool:
    """Return whether the legacy ``vector_binary`` column is stored."""
    if signature is not None:
        return bool(signature)
    if dtype == "int8":
        return True
    if dtype == "float16":
        return False
    raise ValueError(f"Unsupported vector dtype {dtype!r}")


def position_schema(
    dim: int, *, dtype: str = "float16", signature: bool | None = None
) -> pa.Schema:
    """Return the compact Arrow schema for a position index.

    The production float16 schema has no ``vector_binary``; the int8
    compatibility schema keeps the 64-bit signature.
    """
    include_signature = _signature_enabled(dtype, signature)
    fields = [
        pa.field("vector", _vector_type(dim, dtype), nullable=False),
    ]
    if include_signature:
        fields.append(
            pa.field(
                "vector_binary",
                pa.list_(pa.uint8(), signature_bytes(dim)),
                nullable=False,
            )
        )
    fields.extend(
        [
            pa.field("packed_position", pa.binary(POSITION_BYTES), nullable=False),
            pa.field("position_hash", pa.uint64(), nullable=False),
            pa.field("game_id", pa.uint64(), nullable=False),
            pa.field("ply", pa.uint16(), nullable=False),
            pa.field("white_elo", pa.uint16(), nullable=False),
            pa.field("black_elo", pa.uint16(), nullable=False),
            pa.field("utc_date", pa.date32(), nullable=False),
            pa.field("year", pa.uint16(), nullable=False),
            pa.field("result", pa.uint8(), nullable=False),
            pa.field("split", pa.uint8(), nullable=False),
            pa.field("n_pieces", pa.uint8(), nullable=False),
        ]
    )
    return pa.schema(fields)


def rows_to_table(
    rows: Sequence[PositionRow],
    dim: int,
    *,
    dtype: str = "float16",
    signature: bool | None = None,
) -> pa.Table:
    """Convert position rows into an Arrow table with the index schema."""
    include_signature = _signature_enabled(dtype, signature)
    dtype_value = np.float16 if dtype == "float16" else np.uint8
    vectors = []
    signatures = []
    for row in rows:
        vector = np.asarray(row.vector, dtype=dtype_value).ravel()
        if vector.size != dim:
            raise ValueError(f"vector has {vector.size} dimensions, expected {dim}")
        vectors.append(vector)
        if not include_signature:
            continue
        if row.vector_binary is not None:
            signature = np.asarray(row.vector_binary, dtype=np.uint8).ravel()
        elif dtype == "int8":
            signature = binary_signature(vector)[0]
        else:
            signature = np.zeros(signature_bytes(dim), dtype=np.uint8)
        if signature.size != signature_bytes(dim):
            raise ValueError(
                f"vector_binary has {signature.size} bytes, "
                f"expected {signature_bytes(dim)}"
            )
        signatures.append(signature)
    data = {
        "vector": pa.array(vectors, type=_vector_type(dim, dtype)),
        "packed_position": pa.array(
            [bytes(row.packed_position) for row in rows],
            type=pa.binary(POSITION_BYTES),
        ),
        "position_hash": pa.array(
            [row.position_hash for row in rows], type=pa.uint64()
        ),
        "game_id": pa.array([row.game_id for row in rows], type=pa.uint64()),
        "ply": pa.array([row.ply for row in rows], type=pa.uint16()),
        "white_elo": pa.array([row.white_elo for row in rows], type=pa.uint16()),
        "black_elo": pa.array([row.black_elo for row in rows], type=pa.uint16()),
        "utc_date": pa.array([row.utc_date for row in rows], type=pa.date32()),
        "year": pa.array([row.year for row in rows], type=pa.uint16()),
        "result": pa.array(
            [result_to_code(row.result) for row in rows], type=pa.uint8()
        ),
        "split": pa.array([split_to_code(row.split) for row in rows], type=pa.uint8()),
        "n_pieces": pa.array([row.n_pieces for row in rows], pa.uint8()),
    }
    if include_signature:
        data["vector_binary"] = pa.array(
            signatures, type=pa.list_(pa.uint8(), signature_bytes(dim))
        )
    return pa.table(
        data,
        schema=position_schema(dim, dtype=dtype, signature=include_signature),
    )


def _content_hash(value: bytes | bytearray | memoryview) -> bytes:
    payload = bytes(value)
    if len(payload) != GAME_CONTENT_HASH_BYTES:
        raise ValueError(f"content_hash must be {GAME_CONTENT_HASH_BYTES} bytes")
    return payload


@dataclass(frozen=True)
class GameRow:
    """One game row for display, metadata and dedup (§5.2)."""

    game_id: int
    header_id: int
    content_hash: bytes
    n_plies: int
    dedup_group_size: int
    white: str
    black: str
    white_elo: int
    black_elo: int
    result: str
    utc_date: dt.date
    year: int
    event: str
    site: str
    round: str
    eco: str
    eco_id: int
    eco_source: int
    book_end_ply: int
    start_fen: str | None
    moves: Sequence[int]
    split: str
    source_id: int = 0

    def __post_init__(self) -> None:
        object.__setattr__(self, "content_hash", _content_hash(self.content_hash))
        _uint(self.game_id, 64, "game_id")
        _uint(self.header_id, 64, "header_id")
        _uint(self.n_plies, 16, "n_plies")
        _uint(self.dedup_group_size, 32, "dedup_group_size")
        _uint(self.white_elo, 16, "white_elo")
        _uint(self.black_elo, 16, "black_elo")
        _uint(self.year, 16, "year")
        _uint(self.eco_id, 16, "eco_id")
        _uint(self.eco_source, 8, "eco_source")
        _uint(self.book_end_ply, 16, "book_end_ply")
        _uint(self.source_id, 16, "source_id")
        if self.eco_source not in (
            OP_ECO_SOURCE_UNKNOWN,
            OP_ECO_SOURCE_HEADER,
            OP_ECO_SOURCE_DERIVED,
            OP_ECO_SOURCE_BOOK,
        ):
            raise ValueError(f"Unknown eco_source {self.eco_source!r}")
        if self.result not in RESULT_TO_CODE:
            raise ValueError(f"Unknown result {self.result!r}")
        if self.split not in SPLIT_TO_CODE:
            raise ValueError(f"Unknown split {self.split!r}")
        for move in self.moves:
            _uint(int(move), 16, "move")
        return


def game_schema() -> pa.Schema:
    """Return the Arrow schema for the ``games`` table."""
    return pa.schema(
        [
            pa.field("game_id", pa.uint64(), nullable=False),
            pa.field("header_id", pa.uint64(), nullable=False),
            pa.field(
                "content_hash", pa.binary(GAME_CONTENT_HASH_BYTES), nullable=False
            ),
            pa.field("n_plies", pa.uint16(), nullable=False),
            pa.field("dedup_group_size", pa.uint32(), nullable=False),
            pa.field("white", pa.string(), nullable=False),
            pa.field("black", pa.string(), nullable=False),
            pa.field("white_elo", pa.uint16(), nullable=False),
            pa.field("black_elo", pa.uint16(), nullable=False),
            pa.field("result", pa.uint8(), nullable=False),
            pa.field("utc_date", pa.date32(), nullable=False),
            pa.field("year", pa.uint16(), nullable=False),
            pa.field("event", pa.string(), nullable=False),
            pa.field("site", pa.string(), nullable=False),
            pa.field("round", pa.string(), nullable=False),
            pa.field("eco", pa.string(), nullable=False),
            pa.field("eco_id", pa.uint16(), nullable=False),
            pa.field("eco_source", pa.uint8(), nullable=False),
            pa.field("book_end_ply", pa.uint16(), nullable=False),
            pa.field("start_fen", pa.string(), nullable=True),
            pa.field("moves", pa.list_(pa.uint16()), nullable=False),
            pa.field("split", pa.uint8(), nullable=False),
            pa.field("source_id", pa.uint16(), nullable=False),
        ]
    )


def game_rows_to_table(rows: Sequence[GameRow]) -> pa.Table:
    """Convert game rows into an Arrow table."""
    return pa.table(
        {
            "game_id": pa.array([row.game_id for row in rows], pa.uint64()),
            "header_id": pa.array([row.header_id for row in rows], pa.uint64()),
            "content_hash": pa.array(
                [bytes(row.content_hash) for row in rows],
                pa.binary(GAME_CONTENT_HASH_BYTES),
            ),
            "n_plies": pa.array([row.n_plies for row in rows], pa.uint16()),
            "dedup_group_size": pa.array(
                [row.dedup_group_size for row in rows], pa.uint32()
            ),
            "white": pa.array([row.white for row in rows], pa.string()),
            "black": pa.array([row.black for row in rows], pa.string()),
            "white_elo": pa.array([row.white_elo for row in rows], pa.uint16()),
            "black_elo": pa.array([row.black_elo for row in rows], pa.uint16()),
            "result": pa.array(
                [result_to_code(row.result) for row in rows], pa.uint8()
            ),
            "utc_date": pa.array([row.utc_date for row in rows], pa.date32()),
            "year": pa.array([row.year for row in rows], pa.uint16()),
            "event": pa.array([row.event for row in rows], pa.string()),
            "site": pa.array([row.site for row in rows], pa.string()),
            "round": pa.array([row.round for row in rows], pa.string()),
            "eco": pa.array([row.eco for row in rows], pa.string()),
            "eco_id": pa.array([row.eco_id for row in rows], pa.uint16()),
            "eco_source": pa.array([row.eco_source for row in rows], pa.uint8()),
            "book_end_ply": pa.array([row.book_end_ply for row in rows], pa.uint16()),
            "start_fen": pa.array([row.start_fen for row in rows], pa.string()),
            "moves": pa.array([list(row.moves) for row in rows], pa.list_(pa.uint16())),
            "split": pa.array([split_to_code(row.split) for row in rows], pa.uint8()),
            "source_id": pa.array([row.source_id for row in rows], pa.uint16()),
        },
        schema=game_schema(),
    )


@dataclass(frozen=True)
class GameWindowRow:
    """One non-empty game-window embedding (§5.5)."""

    game_id: int
    window_index: int
    start_ply: int
    end_ply: int
    n_positions: int
    vector: np.ndarray
    year: int
    utc_date: dt.date
    white_elo: int
    black_elo: int
    result: str
    split: str
    vector_binary: np.ndarray | None = None

    def __post_init__(self) -> None:
        _uint(self.game_id, 64, "game_id")
        _uint(self.window_index, 8, "window_index")
        _uint(self.start_ply, 16, "start_ply")
        _uint(self.end_ply, 16, "end_ply")
        _uint(self.n_positions, 8, "n_positions")
        _uint(self.year, 16, "year")
        _uint(self.white_elo, 16, "white_elo")
        _uint(self.black_elo, 16, "black_elo")
        if self.window_index > 3:
            raise ValueError("window_index must be 0–3")
        if not 0 < self.n_positions <= 30:
            raise ValueError("n_positions must be 1–30")
        if self.n_positions > self.end_ply - self.start_ply + 1:
            raise ValueError("n_positions exceeds the window's nominal range")
        if self.result not in RESULT_TO_CODE:
            raise ValueError(f"Unknown result {self.result!r}")
        if self.split not in SPLIT_TO_CODE:
            raise ValueError(f"Unknown split {self.split!r}")
        vector = np.asarray(self.vector).ravel()
        if vector.size == 0:
            raise ValueError("window vector must be non-empty")
        if self.vector_binary is not None:
            signature = np.asarray(self.vector_binary, dtype=np.uint8).ravel()
            expected = signature_bytes(vector.size)
            if signature.size != expected:
                raise ValueError(
                    f"vector_binary must contain {expected} bytes, got {signature.size}"
                )
        return


def game_window_schema(
    dim: int, *, dtype: str = "float16", signature: bool | None = None
) -> pa.Schema:
    """Return the Arrow schema for the ``game_windows`` table."""
    include_signature = _signature_enabled(dtype, signature)
    fields = [
        pa.field("game_id", pa.uint64(), nullable=False),
        pa.field("window_index", pa.uint8(), nullable=False),
        pa.field("start_ply", pa.uint16(), nullable=False),
        pa.field("end_ply", pa.uint16(), nullable=False),
        pa.field("n_positions", pa.uint8(), nullable=False),
        pa.field("vector", _vector_type(dim, dtype), nullable=False),
    ]
    if include_signature:
        fields.append(
            pa.field(
                "vector_binary",
                pa.list_(pa.uint8(), signature_bytes(dim)),
                nullable=False,
            )
        )
    fields.extend(
        [
            pa.field("year", pa.uint16(), nullable=False),
            pa.field("utc_date", pa.date32(), nullable=False),
            pa.field("white_elo", pa.uint16(), nullable=False),
            pa.field("black_elo", pa.uint16(), nullable=False),
            pa.field("result", pa.uint8(), nullable=False),
            pa.field("split", pa.uint8(), nullable=False),
        ]
    )
    return pa.schema(fields)


def game_window_rows_to_table(
    rows: Sequence[GameWindowRow],
    dim: int,
    *,
    dtype: str = "float16",
    signature: bool | None = None,
) -> pa.Table:
    """Convert game-window rows into an Arrow table."""
    include_signature = _signature_enabled(dtype, signature)
    dtype_value = np.float16 if dtype == "float16" else np.uint8
    vectors = []
    signatures = []
    for row in rows:
        vector = np.asarray(row.vector, dtype=dtype_value).ravel()
        if vector.size != dim:
            raise ValueError(f"vector has {vector.size} dimensions, expected {dim}")
        vectors.append(vector)
        if not include_signature:
            continue
        if row.vector_binary is not None:
            signature = np.asarray(row.vector_binary, dtype=np.uint8).ravel()
        elif dtype == "int8":
            signature = binary_signature(vector)[0]
        else:
            signature = np.zeros(signature_bytes(dim), dtype=np.uint8)
        if signature.size != signature_bytes(dim):
            raise ValueError(
                f"vector_binary has {signature.size} bytes, "
                f"expected {signature_bytes(dim)}"
            )
        signatures.append(signature)
    data = {
        "game_id": pa.array([row.game_id for row in rows], pa.uint64()),
        "window_index": pa.array([row.window_index for row in rows], pa.uint8()),
        "start_ply": pa.array([row.start_ply for row in rows], pa.uint16()),
        "end_ply": pa.array([row.end_ply for row in rows], pa.uint16()),
        "n_positions": pa.array([row.n_positions for row in rows], pa.uint8()),
        "vector": pa.array(vectors, type=_vector_type(dim, dtype)),
        "year": pa.array([row.year for row in rows], pa.uint16()),
        "utc_date": pa.array([row.utc_date for row in rows], pa.date32()),
        "white_elo": pa.array([row.white_elo for row in rows], pa.uint16()),
        "black_elo": pa.array([row.black_elo for row in rows], pa.uint16()),
        "result": pa.array([result_to_code(row.result) for row in rows], pa.uint8()),
        "split": pa.array([split_to_code(row.split) for row in rows], pa.uint8()),
    }
    if include_signature:
        data["vector_binary"] = pa.array(
            signatures, type=pa.list_(pa.uint8(), signature_bytes(dim))
        )
    return pa.table(
        data,
        schema=game_window_schema(dim, dtype=dtype, signature=include_signature),
    )


@dataclass(frozen=True)
class OpeningRow:
    """One row of the authoritative ECO/opening dimension (§5.3)."""

    eco_id: int
    eco: str
    name: str
    variation: str | None
    family_id: int
    parent_id: int | None
    pgn: str

    def __post_init__(self) -> None:
        _uint(self.eco_id, 16, "eco_id")
        _uint(self.family_id, 16, "family_id")
        if self.parent_id is not None:
            _uint(self.parent_id, 16, "parent_id")
        return


def opening_schema() -> pa.Schema:
    """Return the Arrow schema for the ``openings`` dimension."""
    return pa.schema(
        [
            pa.field("eco_id", pa.uint16(), nullable=False),
            pa.field("eco", pa.string(), nullable=False),
            pa.field("name", pa.string(), nullable=False),
            pa.field("variation", pa.string(), nullable=True),
            pa.field("family_id", pa.uint16(), nullable=False),
            pa.field("parent_id", pa.uint16(), nullable=True),
            pa.field("pgn", pa.string(), nullable=False),
        ]
    )


def opening_rows_to_table(rows: Sequence[OpeningRow]) -> pa.Table:
    """Convert opening rows into an Arrow table."""
    return pa.table(
        {
            "eco_id": pa.array([row.eco_id for row in rows], pa.uint16()),
            "eco": pa.array([row.eco for row in rows], pa.string()),
            "name": pa.array([row.name for row in rows], pa.string()),
            "variation": pa.array([row.variation for row in rows], pa.string()),
            "family_id": pa.array([row.family_id for row in rows], pa.uint16()),
            "parent_id": pa.array([row.parent_id for row in rows], pa.uint16()),
            "pgn": pa.array([row.pgn for row in rows], pa.string()),
        },
        schema=opening_schema(),
    )


@dataclass(frozen=True)
class OpeningPositionRow:
    """One book node (§5.6)."""

    position_hash: int
    packed_position: bytes
    book_depth: int
    in_book: int

    def __post_init__(self) -> None:
        _uint(self.position_hash, 64, "position_hash")
        _uint(self.book_depth, 16, "book_depth")
        _uint(self.in_book, 8, "in_book")
        if len(bytes(self.packed_position)) != POSITION_BYTES:
            raise ValueError(f"packed_position must be {POSITION_BYTES} bytes")
        return


def opening_position_schema() -> pa.Schema:
    """Return the Arrow schema for ``opening_positions``."""
    return pa.schema(
        [
            pa.field("position_hash", pa.uint64(), nullable=False),
            pa.field("packed_position", pa.binary(POSITION_BYTES), nullable=False),
            pa.field("book_depth", pa.uint16(), nullable=False),
            pa.field("in_book", pa.uint8(), nullable=False),
        ]
    )


@dataclass(frozen=True)
class OpeningStatsRow:
    """Aggregate statistics for one book node."""

    position_hash: int
    games: int
    white_wins: int
    black_wins: int
    draws: int
    score_white: float
    avg_white_elo: float
    avg_black_elo: float
    first_year: int
    last_year: int

    def __post_init__(self) -> None:
        _uint(self.position_hash, 64, "position_hash")
        _uint(self.games, 64, "games")
        _uint(self.white_wins, 64, "white_wins")
        _uint(self.black_wins, 64, "black_wins")
        _uint(self.draws, 64, "draws")
        _uint(self.first_year, 16, "first_year")
        _uint(self.last_year, 16, "last_year")
        return


def opening_stats_schema() -> pa.Schema:
    """Return the Arrow schema for ``opening_stats``."""
    return pa.schema(
        [
            pa.field("position_hash", pa.uint64(), nullable=False),
            pa.field("games", pa.uint64(), nullable=False),
            pa.field("white_wins", pa.uint64(), nullable=False),
            pa.field("black_wins", pa.uint64(), nullable=False),
            pa.field("draws", pa.uint64(), nullable=False),
            pa.field("score_white", pa.float32(), nullable=False),
            pa.field("avg_white_elo", pa.float32(), nullable=False),
            pa.field("avg_black_elo", pa.float32(), nullable=False),
            pa.field("first_year", pa.uint16(), nullable=False),
            pa.field("last_year", pa.uint16(), nullable=False),
        ]
    )


@dataclass(frozen=True)
class OpeningMoveRow:
    """One continuation from a book node."""

    position_hash: int
    move_uci: int
    child_hash: int
    games: int
    white_wins: int
    black_wins: int
    draws: int
    score_white: float
    is_book: int

    def __post_init__(self) -> None:
        _uint(self.position_hash, 64, "position_hash")
        _uint(self.move_uci, 16, "move_uci")
        _uint(self.child_hash, 64, "child_hash")
        _uint(self.games, 32, "games")
        _uint(self.white_wins, 32, "white_wins")
        _uint(self.black_wins, 32, "black_wins")
        _uint(self.draws, 32, "draws")
        _uint(self.is_book, 8, "is_book")
        return


def opening_move_schema() -> pa.Schema:
    """Return the Arrow schema for ``opening_moves``."""
    return pa.schema(
        [
            pa.field("position_hash", pa.uint64(), nullable=False),
            pa.field("move_uci", pa.uint16(), nullable=False),
            pa.field("child_hash", pa.uint64(), nullable=False),
            pa.field("games", pa.uint32(), nullable=False),
            pa.field("white_wins", pa.uint32(), nullable=False),
            pa.field("black_wins", pa.uint32(), nullable=False),
            pa.field("draws", pa.uint32(), nullable=False),
            pa.field("score_white", pa.float32(), nullable=False),
            pa.field("is_book", pa.uint8(), nullable=False),
        ]
    )


@dataclass(frozen=True)
class OpeningOccurrenceRow:
    """An exact opening-position occurrence in a game (§5.6)."""

    position_hash: int
    game_id: int
    ply: int

    def __post_init__(self) -> None:
        _uint(self.position_hash, 64, "position_hash")
        _uint(self.game_id, 64, "game_id")
        _uint(self.ply, 16, "ply")
        return


def opening_occurrence_schema() -> pa.Schema:
    """Return the Arrow schema for ``opening_occurrences``."""
    return pa.schema(
        [
            pa.field("position_hash", pa.uint64(), nullable=False),
            pa.field("game_id", pa.uint64(), nullable=False),
            pa.field("ply", pa.uint16(), nullable=False),
        ]
    )


@dataclass(frozen=True)
class OpeningPositionCodeRow:
    """A many-to-many book node → ECO code row."""

    position_hash: int
    eco_id: int
    source: int

    def __post_init__(self) -> None:
        _uint(self.position_hash, 64, "position_hash")
        _uint(self.eco_id, 16, "eco_id")
        _uint(self.source, 8, "source")
        return


def opening_position_code_schema() -> pa.Schema:
    """Return the Arrow schema for ``opening_position_codes``."""
    return pa.schema(
        [
            pa.field("position_hash", pa.uint64(), nullable=False),
            pa.field("eco_id", pa.uint16(), nullable=False),
            pa.field("source", pa.uint8(), nullable=False),
        ]
    )


@dataclass(frozen=True)
class OpeningStatsYearlyRow:
    """Per-year statistics for one book node."""

    position_hash: int
    year: int
    games: int
    white_wins: int
    black_wins: int
    draws: int
    score_white: float
    avg_white_elo: float
    avg_black_elo: float

    def __post_init__(self) -> None:
        _uint(self.position_hash, 64, "position_hash")
        _uint(self.year, 16, "year")
        _uint(self.games, 32, "games")
        _uint(self.white_wins, 32, "white_wins")
        _uint(self.black_wins, 32, "black_wins")
        _uint(self.draws, 32, "draws")
        return


def opening_stats_yearly_schema() -> pa.Schema:
    """Return the Arrow schema for ``opening_stats_yearly``."""
    return pa.schema(
        [
            pa.field("position_hash", pa.uint64(), nullable=False),
            pa.field("year", pa.uint16(), nullable=False),
            pa.field("games", pa.uint32(), nullable=False),
            pa.field("white_wins", pa.uint32(), nullable=False),
            pa.field("black_wins", pa.uint32(), nullable=False),
            pa.field("draws", pa.uint32(), nullable=False),
            pa.field("score_white", pa.float32(), nullable=False),
            pa.field("avg_white_elo", pa.float32(), nullable=False),
            pa.field("avg_black_elo", pa.float32(), nullable=False),
        ]
    )


@dataclass(frozen=True)
class GameContentRow:
    """The compact dedup projection of a canonical game (§5.7)."""

    content_hash: bytes
    canonical_game_id: int
    n_variants: int
    n_plies: int
    first_seen: dt.date
    last_seen: dt.date

    def __post_init__(self) -> None:
        object.__setattr__(self, "content_hash", _content_hash(self.content_hash))
        _uint(self.canonical_game_id, 64, "canonical_game_id")
        _uint(self.n_variants, 32, "n_variants")
        _uint(self.n_plies, 16, "n_plies")
        return


def game_content_schema() -> pa.Schema:
    """Return the Arrow schema for ``game_content``."""
    return pa.schema(
        [
            pa.field(
                "content_hash", pa.binary(GAME_CONTENT_HASH_BYTES), nullable=False
            ),
            pa.field("canonical_game_id", pa.uint64(), nullable=False),
            pa.field("n_variants", pa.uint32(), nullable=False),
            pa.field("n_plies", pa.uint16(), nullable=False),
            pa.field("first_seen", pa.date32(), nullable=False),
            pa.field("last_seen", pa.date32(), nullable=False),
        ]
    )


@dataclass(frozen=True)
class GameAliasRow:
    """A duplicate or legacy id resolving to a canonical game."""

    alias_game_id: int
    canonical_game_id: int
    content_hash: bytes
    source: str
    reason: int
    ingested_at: dt.date

    def __post_init__(self) -> None:
        _uint(self.alias_game_id, 64, "alias_game_id")
        _uint(self.canonical_game_id, 64, "canonical_game_id")
        object.__setattr__(self, "content_hash", _content_hash(self.content_hash))
        _uint(self.reason, 8, "reason")
        return


def game_alias_schema() -> pa.Schema:
    """Return the Arrow schema for ``game_aliases``."""
    return pa.schema(
        [
            pa.field("alias_game_id", pa.uint64(), nullable=False),
            pa.field("canonical_game_id", pa.uint64(), nullable=False),
            pa.field(
                "content_hash", pa.binary(GAME_CONTENT_HASH_BYTES), nullable=False
            ),
            pa.field("source", pa.string(), nullable=False),
            pa.field("reason", pa.uint8(), nullable=False),
            pa.field("ingested_at", pa.date32(), nullable=False),
        ]
    )


@dataclass(frozen=True)
class IngestBatchRow:
    """One row of the ingest commit log (§5.7)."""

    batch_id: int
    status: int
    source: str
    source_sha256: str
    games_seen: int
    empty_games: int
    parse_failures: int
    games_accepted: int
    same_content_candidates: int
    duplicates_exact: int
    duplicates_near: int
    duplicates_ambiguous: int
    positions: int
    game_windows: int
    started_at: dt.datetime
    finished_at: dt.datetime | None
    table_versions: str

    def __post_init__(self) -> None:
        _uint(self.batch_id, 32, "batch_id")
        _uint(self.status, 8, "status")
        for name in (
            "games_seen",
            "empty_games",
            "parse_failures",
            "games_accepted",
            "same_content_candidates",
            "duplicates_exact",
            "duplicates_near",
            "duplicates_ambiguous",
            "positions",
            "game_windows",
        ):
            _uint(getattr(self, name), 64, name)
        return


def ingest_batch_schema() -> pa.Schema:
    """Return the Arrow schema for ``ingest_batches``."""
    return pa.schema(
        [
            pa.field("batch_id", pa.uint32(), nullable=False),
            pa.field("status", pa.uint8(), nullable=False),
            pa.field("source", pa.string(), nullable=False),
            pa.field("source_sha256", pa.string(), nullable=False),
            pa.field("games_seen", pa.uint64(), nullable=False),
            pa.field("empty_games", pa.uint64(), nullable=False),
            pa.field("parse_failures", pa.uint64(), nullable=False),
            pa.field("games_accepted", pa.uint64(), nullable=False),
            pa.field("same_content_candidates", pa.uint64(), nullable=False),
            pa.field("duplicates_exact", pa.uint64(), nullable=False),
            pa.field("duplicates_near", pa.uint64(), nullable=False),
            pa.field("duplicates_ambiguous", pa.uint64(), nullable=False),
            pa.field("positions", pa.uint64(), nullable=False),
            pa.field("game_windows", pa.uint64(), nullable=False),
            pa.field("started_at", pa.timestamp("us"), nullable=False),
            pa.field("finished_at", pa.timestamp("us"), nullable=True),
            pa.field("table_versions", pa.string(), nullable=False),
        ]
    )


@dataclass(frozen=True)
class IndexManifest:
    """Provenance and coverage metadata stored next to an index."""

    index_version: int
    checkpoint: str
    checkpoint_sha256: str
    feature: str
    dim: int
    dtype: str
    schema_version: int
    rows: int
    games: int
    date_coverage: float
    lancedb_version: str
    created_at: str
    partitions: dict[str, int] | None = None
    codec_version: str | None = None
    scale: list[float] | None = None
    low: list[float] | None = None
    signature_bits: int = 64
    nprobes: int = 20
    rerank_candidates: int = 500

    def to_dict(self) -> dict:
        return {
            "index_version": self.index_version,
            "checkpoint": self.checkpoint,
            "checkpoint_sha256": self.checkpoint_sha256,
            "feature": self.feature,
            "dim": self.dim,
            "dtype": self.dtype,
            "schema_version": self.schema_version,
            "rows": self.rows,
            "games": self.games,
            "date_coverage": self.date_coverage,
            "lancedb_version": self.lancedb_version,
            "created_at": self.created_at,
            "partitions": self.partitions,
            "codec_version": self.codec_version,
            "scale": self.scale,
            "low": self.low,
            "signature_bits": self.signature_bits,
            "nprobes": self.nprobes,
            "rerank_candidates": self.rerank_candidates,
        }

    @classmethod
    def from_dict(cls, values: dict) -> IndexManifest:
        return cls(**values)
