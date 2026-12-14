"""Opening metadata: ECO headers, Polyglot books, and code derivation."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Mapping

import chess
import chess.pgn
import chess.polyglot


@dataclass(frozen=True)
class EcoHeader:
    """The opening fields carried by a PGN header block."""

    eco: str
    name: str = ""
    variation: str = ""


@dataclass(frozen=True)
class BookLookup:
    """The ECO codes and volume letters attached to one book node."""

    codes: frozenset[str] = frozenset()
    volumes: frozenset[str] = frozenset()

    @property
    def in_book(self) -> bool:
        """Whether the node appears in any book."""
        return bool(self.codes or self.volumes)


@dataclass(frozen=True)
class EcoDerivation:
    """The deepest book match found while replaying a game."""

    code: str
    codes: tuple[str, ...]
    volume: str
    depth: int
    in_book: bool


class PolyglotBookIndex:
    """A position-keyed view of the per-code and per-volume ECO books."""

    def __init__(
        self,
        codes: Mapping[int, set[str] | frozenset[str]] | None = None,
        volumes: Mapping[int, set[str] | frozenset[str]] | None = None,
    ) -> None:
        self.codes = {
            int(key): frozenset(value) for key, value in (codes or {}).items()
        }
        self.volumes = {
            int(key): frozenset(value) for key, value in (volumes or {}).items()
        }

    @classmethod
    def from_mapping(
        cls,
        codes: Mapping[int, set[str] | frozenset[str]],
        volumes: Mapping[int, set[str] | frozenset[str]] | None = None,
    ) -> "PolyglotBookIndex":
        """Build an index from explicit hash → labels mappings."""
        return cls(codes, volumes)

    @classmethod
    def from_directory(cls, root: str | Path) -> "PolyglotBookIndex":
        """Load ``eco/*.bin`` (codes) and ``eco_groups/*.bin`` (volumes)."""
        base = Path(root)
        codes: dict[int, set[str]] = {}
        volumes: dict[int, set[str]] = {}
        for path in sorted((base / "eco").glob("*.bin")):
            _load_book(path, codes, path.stem)
        for path in sorted((base / "eco_groups").glob("*.bin")):
            _load_book(path, volumes, path.stem)
        return cls(codes, volumes)

    def lookup(self, board: chess.Board) -> BookLookup:
        """Return the book labels for a live board."""
        key = int(chess.polyglot.zobrist_hash(board))
        return BookLookup(
            codes=self.codes.get(key, frozenset()),
            volumes=self.volumes.get(key, frozenset()),
        )

    def __contains__(self, key: object) -> bool:
        if not isinstance(key, int):
            return False
        return key in self.codes or key in self.volumes


def _load_book(path: Path, target: dict[int, set[str]], label: str) -> None:
    with chess.polyglot.open_reader(str(path)) as reader:
        for entry in reader:
            target.setdefault(int(entry.key), set()).add(label)
    return


def parse_eco_header(headers: Mapping[str, str]) -> EcoHeader | None:
    """Parse ``ECO``/``Opening``/``Variation`` from a PGN header block."""
    eco = (headers.get("ECO") or "").strip()
    if not eco:
        return None
    return EcoHeader(
        eco=eco,
        name=(headers.get("Opening") or "").strip(),
        variation=(headers.get("Variation") or "").strip(),
    )


def derive_eco(game: chess.pgn.Game, book: PolyglotBookIndex) -> EcoDerivation:
    """Walk the mainline and keep the deepest Polyglot book match."""
    start_fen = game.headers.get("FEN") or None
    board = chess.Board(start_fen) if start_fen else chess.Board()
    deepest = BookLookup()
    depth = 0
    for ply, move in enumerate(game.mainline_moves(), start=1):
        try:
            board.push(move)
        except ValueError:
            break
        lookup = book.lookup(board)
        if lookup.in_book:
            deepest = lookup
            depth = ply
    codes = tuple(sorted(deepest.codes))
    if codes:
        return EcoDerivation(
            code=codes[0],
            codes=codes,
            volume=codes[0][0],
            depth=depth,
            in_book=True,
        )
    if deepest.volumes:
        return EcoDerivation(
            code="",
            codes=(),
            volume=sorted(deepest.volumes)[0],
            depth=depth,
            in_book=True,
        )
    return EcoDerivation(code="", codes=(), volume="", depth=0, in_book=False)


def map_eco_to_id(
    eco: str,
    name: str,
    *,
    code_ids: Mapping[str, int],
    name_ids: Mapping[tuple[str, str], int],
) -> int:
    """Resolve an ECO header to a stable ``eco_id`` (0 when unknown)."""
    if name and (eco, name) in name_ids:
        return int(name_ids[(eco, name)])
    return int(code_ids.get(eco, 0))
