"""Build the opening node set and code mapping from Polyglot books."""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Mapping, Protocol, Sequence

import chess
import chess.polyglot

from src.search.codec import encode_board
from src.search.opening_book_store import OpeningBookStore
from src.search.schema import OpeningPositionCodeRow, OpeningPositionRow


class BookReader(Protocol):
    """Minimal reader interface used by the tree builder."""

    def edges(self, board: chess.Board) -> Sequence[chess.Move]: ...


class PolyglotBookReader:
    """A python-chess Polyglot reader exposing legal outgoing moves."""

    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)
        self._reader = chess.polyglot.open_reader(str(self.path))

    def edges(self, board: chess.Board) -> list[chess.Move]:
        return [
            entry.move
            for entry in self._reader.find_all(board)
            if entry.move is not None
        ]

    def close(self) -> None:
        self._reader.close()
        return

    def __enter__(self) -> "PolyglotBookReader":
        return self

    def __exit__(self, exc_type, exc_value, traceback) -> bool:
        self.close()
        return False


@dataclass(frozen=True)
class BookTree:
    """The union of reachable book nodes and their ECO codes."""

    positions: dict[int, tuple[bytes, int]]
    codes: dict[int, set[str]]
    volumes: dict[int, set[str]]

    @property
    def hashes(self) -> set[int]:
        return set(self.positions)


@dataclass(frozen=True)
class BookBuildStats:
    """Counts produced by a book build."""

    books: int
    positions: int
    codes: int
    hashes: int


def _is_code_label(label: str) -> bool:
    return len(label) == 3 and label[0] in "ABCDE" and label[1:].isdigit()


def build_book_tree(readers: Mapping[str, BookReader]) -> BookTree:
    """Walk every book from the start position and union the reached nodes."""
    positions: dict[int, tuple[bytes, int]] = {}
    codes: dict[int, set[str]] = {}
    volumes: dict[int, set[str]] = {}
    for label, reader in readers.items():
        is_code = _is_code_label(label)
        queue: deque[tuple[chess.Board, int]] = deque([(chess.Board(), 0)])
        visited: set[int] = set()
        while queue:
            board, depth = queue.popleft()
            key = int(chess.polyglot.zobrist_hash(board))
            if key in visited:
                continue
            visited.add(key)
            packed = encode_board(board)
            current = positions.get(key)
            if current is None or depth < current[1]:
                positions[key] = (packed, depth)
            if is_code:
                codes.setdefault(key, set()).add(label)
            else:
                volumes.setdefault(key, set()).add(label)
            for move in reader.edges(board):
                child = board.copy()
                try:
                    child.push(move)
                except ValueError:
                    continue
                queue.append((child, depth + 1))
    return BookTree(positions=positions, codes=codes, volumes=volumes)


def write_book_tree(
    store: OpeningBookStore,
    tree: BookTree,
    *,
    code_ids: Mapping[str, int] | None = None,
    progress: Callable[[str], None] | None = None,
) -> BookBuildStats:
    """Write the union tree into the opening book store."""
    code_ids = code_ids or {}
    position_rows = [
        OpeningPositionRow(
            position_hash=key,
            packed_position=packed,
            book_depth=depth,
            in_book=1,
        )
        for key, (packed, depth) in sorted(tree.positions.items())
    ]
    code_rows = [
        OpeningPositionCodeRow(position_hash=key, eco_id=eco_id, source=2)
        for key, labels in sorted(tree.codes.items())
        for label in sorted(labels)
        if (eco_id := code_ids.get(label)) is not None
    ]
    store.add_positions(position_rows)
    if code_rows:
        store.add_codes(code_rows)
    if progress is not None:
        progress(f"wrote {len(position_rows)} positions and {len(code_rows)} code rows")
    return BookBuildStats(
        books=0,
        positions=len(position_rows),
        codes=len(code_rows),
        hashes=len(tree.positions),
    )


def build_opening_book(
    root: str | Path,
    store: OpeningBookStore,
    *,
    code_ids: Mapping[str, int] | None = None,
    progress: Callable[[str], None] | None = None,
) -> BookBuildStats:
    """Load every ``eco/*.bin`` and ``eco_groups/*.bin`` book and write the tree."""
    base = Path(root)
    readers: dict[str, BookReader] = {}
    try:
        for path in sorted((base / "eco").glob("*.bin")):
            readers[path.stem] = PolyglotBookReader(path)
        for path in sorted((base / "eco_groups").glob("*.bin")):
            readers[path.stem] = PolyglotBookReader(path)
        tree = build_book_tree(readers)
    finally:
        for reader in readers.values():
            close = getattr(reader, "close", None)
            if close is not None:
                close()
    stats = write_book_tree(store, tree, code_ids=code_ids, progress=progress)
    return BookBuildStats(
        books=len(readers),
        positions=stats.positions,
        codes=stats.codes,
        hashes=stats.hashes,
    )


def book_hashes_from_store(store: OpeningBookStore) -> set[int]:
    """Read the node hashes from an existing ``opening_positions`` table."""
    return store.position_hashes()
