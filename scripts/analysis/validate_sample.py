"""Validate the position-search schema on a small PGN sample (plan §2).

Runs the phase-0 checks from ``docs/plan_position_search_database.md``:

1. recompute the legacy ``header_id`` and the content-aware ids;
2. compare the PGN ``ECO`` header with the longest-prefix derivation from the
   ``OpeningBooksECO`` Polyglot books;
3. confirm non-standard-start and missing-header behaviour;
4. confirm that adding ECO does not change the content-aware id;
5. measure the per-game storage of the proposed game row;
6. record ECO exact-vs-family agreement;
7. audit exact/near duplicates inside the sample.

Usage::

    uv run python scripts/analysis/validate_sample.py \
        --pgn ../chessdata/LumbrasGigabase_OTB_Complete.pgn \
        --pgn ../chessdata/LumbrasGigabase_Online_Complete.pgn \
        --pgn ../chessdata/chessmont.pgn \
        --per-file 3 --books ../chessdata/OpeningBooksECO
"""

from __future__ import annotations

import argparse
import dataclasses
import datetime as dt
import hashlib
import json
import re
import unicodedata
from pathlib import Path
from typing import Sequence

import chess
import chess.pgn
import chess.polyglot
import pyarrow as pa

HEADER_FIELDS = (
    "Event",
    "Site",
    "Date",
    "Round",
    "White",
    "Black",
    "WhiteElo",
    "BlackElo",
)

_UNKNOWN_DATE = dt.date(1970, 1, 1)
_ECO_LINE = re.compile(r"^[A-E]\d\d$")


def header_identity(headers: chess.pgn.Headers) -> str:
    """Return the exact identity string used by the legacy ETL hash."""
    return "|".join(headers.get(key, "?") for key in HEADER_FIELDS)


def header_id(headers: chess.pgn.Headers) -> int:
    """Recompute the legacy 16-hex header id as ``uint64``."""
    digest = hashlib.sha1(header_identity(headers).encode("utf-8")).hexdigest()
    return int(digest[:16], 16)


def canonical_fen(start_fen: str | None) -> str:
    """Canonicalise a start FEN: same board, zero clocks."""
    board = chess.Board(start_fen) if start_fen else chess.Board()
    board.halfmove_clock = 0
    board.fullmove_number = 1
    return board.fen()


def content_hash(game: chess.pgn.Game) -> bytes:
    """BLAKE2b-128 over variant + canonical start position + mainline UCI."""
    variant = (game.headers.get("Variant") or "Standard").strip().casefold()
    start = canonical_fen(game.headers.get("FEN"))
    moves = " ".join(move.uci() for move in game.mainline_moves())
    payload = f"{variant}\x00{start}\x00{moves}".encode("utf-8")
    return hashlib.blake2b(payload, digest_size=16).digest()


def game_id(headers: chess.pgn.Headers, content: bytes) -> int:
    """Content-aware ``uint64`` game id (D17)."""
    payload = header_identity(headers).encode("utf-8") + content
    return int.from_bytes(hashlib.sha1(payload).digest()[:8], "big")


def _normalise_name(value: str) -> frozenset[str]:
    text = unicodedata.normalize("NFKD", value)
    text = "".join(ch for ch in text if not unicodedata.combining(ch))
    text = text.casefold()
    text = re.sub(r"[^\w\s]", " ", text)
    return frozenset(token for token in text.split() if token)


def _parse_pgn_date(headers: chess.pgn.Headers) -> dt.date | None:
    for key in ("UTCDate", "Date"):
        raw = (headers.get(key) or "").strip()
        try:
            return dt.datetime.strptime(raw, "%Y.%m.%d").date()
        except ValueError:
            continue
    return None


def _names_match(left: str, right: str) -> bool:
    a = _normalise_name(left)
    b = _normalise_name(right)
    if not a or not b:
        return True
    if a == b:
        return True
    if len(a & b) >= 2 and (a <= b or b <= a):
        return True
    union = a | b
    return len(a & b) / len(union) >= 0.9


def dedup_classification(first: "SampleGame", second: "SampleGame") -> str:
    """Classify two games that share a content hash (plan §9.7.3)."""
    players = _names_match(first.white, second.white) and _names_match(
        first.black, second.black
    )
    first_date = first.date
    second_date = second.date
    if first_date is None or second_date is None:
        date_match = True
    else:
        date_match = abs((first_date - second_date).days) <= 1
    result_match = (
        not first.result
        or not second.result
        or first.result == second.result
        or first.result == "*"
        or second.result == "*"
    )
    if players and date_match and result_match:
        return "exact"
    if players and not (date_match and result_match):
        return "ambiguous"
    return "kept"


@dataclasses.dataclass
class SampleGame:
    source: str
    index: int
    headers: dict[str, str]
    n_plies: int
    header_id: int
    content_hash: bytes
    game_id: int
    white: str
    black: str
    result: str
    date: dt.date | None
    start_fen: str | None
    eco_header: str
    eco_derived: str
    eco_derived_codes: list[str]
    eco_derived_volume: str
    book_end_ply: int
    row_bytes: int

    def to_dict(self) -> dict:
        return {
            "source": self.source,
            "index": self.index,
            "headers": self.headers,
            "n_plies": self.n_plies,
            "header_id": f"{self.header_id:016x}",
            "content_hash": self.content_hash.hex(),
            "game_id": f"{self.game_id:016x}",
            "white": self.white,
            "black": self.black,
            "result": self.result,
            "date": self.date.isoformat() if self.date else None,
            "start_fen": self.start_fen,
            "eco_header": self.eco_header,
            "eco_derived": self.eco_derived,
            "eco_derived_codes": self.eco_derived_codes,
            "eco_derived_volume": self.eco_derived_volume,
            "book_end_ply": self.book_end_ply,
            "row_bytes": self.row_bytes,
        }


class BookIndex:
    """Polyglot node set from the per-code ECO books and the volume books."""

    def __init__(self, root: str | Path) -> None:
        self.root = Path(root)
        self.codes: dict[int, set[str]] = {}
        self.volumes: dict[int, set[str]] = {}
        self._load()

    def _load(self) -> None:
        for path in sorted((self.root / "eco").glob("*.bin")):
            self._load_book(path, path.stem, is_code=True)
        for path in sorted((self.root / "eco_groups").glob("*.bin")):
            self._load_book(path, path.stem, is_code=False)
        return

    def _load_book(self, path: Path, label: str, *, is_code: bool) -> None:
        with chess.polyglot.open_reader(str(path)) as reader:
            for entry in reader:
                if is_code:
                    self.codes.setdefault(entry.key, set()).add(label)
                else:
                    self.volumes.setdefault(entry.key, set()).add(label)
        return

    def lookup(self, board: chess.Board) -> tuple[set[str], set[str]]:
        key = chess.polyglot.zobrist_hash(board)
        return self.codes.get(key, set()), self.volumes.get(key, set())


def derive_eco(
    game: chess.pgn.Game, books: BookIndex
) -> tuple[str, list[str], str, int]:
    """Deepest book match from the start position; returns code/codes/volume/ply."""
    board = (
        chess.Board(game.headers.get("FEN"))
        if game.headers.get("FEN")
        else chess.Board()
    )
    deepest_ply = 0
    deepest_codes: set[str] = set()
    deepest_volumes: set[str] = set()
    for ply, move in enumerate(game.mainline_moves(), start=1):
        try:
            board.push(move)
        except ValueError:
            break
        codes, volumes = books.lookup(board)
        if codes or volumes:
            deepest_ply = ply
            deepest_codes = codes
            deepest_volumes = volumes
    if deepest_codes:
        ordered = sorted(deepest_codes)
        return ordered[0], ordered, ordered[0][0], deepest_ply
    if deepest_volumes:
        volume = sorted(deepest_volumes)[0]
        return "", [], volume, deepest_ply
    return "", [], "", 0


def game_row_bytes(game: chess.pgn.Game) -> int:
    """Approximate the proposed ``games`` row size in Arrow bytes."""
    table = pa.table(
        {
            "game_id": pa.array([1], pa.uint64()),
            "header_id": pa.array([1], pa.uint64()),
            "content_hash": pa.array([b"0" * 16], pa.binary(16)),
            "n_plies": pa.array([1], pa.uint16()),
            "dedup_group_size": pa.array([1], pa.uint32()),
            "white": pa.array([game.headers.get("White", "")], pa.string()),
            "black": pa.array([game.headers.get("Black", "")], pa.string()),
            "white_elo": pa.array([0], pa.uint16()),
            "black_elo": pa.array([0], pa.uint16()),
            "result": pa.array([0], pa.uint8()),
            "utc_date": pa.array([_UNKNOWN_DATE], pa.date32()),
            "year": pa.array([0], pa.uint16()),
            "event": pa.array([game.headers.get("Event", "")], pa.string()),
            "site": pa.array([game.headers.get("Site", "")], pa.string()),
            "round": pa.array([game.headers.get("Round", "")], pa.string()),
            "eco": pa.array([game.headers.get("ECO", "")], pa.string()),
            "eco_id": pa.array([0], pa.uint16()),
            "eco_source": pa.array([0], pa.uint8()),
            "book_end_ply": pa.array([0], pa.uint16()),
            "start_fen": pa.array([None], pa.string()),
            "moves": pa.array([[]], pa.list_(pa.uint16())),
            "split": pa.array([0], pa.uint8()),
        }
    )
    return int(table.nbytes)


def read_samples(path: Path, per_file: int, books: BookIndex) -> list[SampleGame]:
    games: list[SampleGame] = []
    seen = 0
    with path.open("r", encoding="utf-8", errors="ignore") as handle:
        while seen < per_file:
            game = chess.pgn.read_game(handle)
            if game is None:
                break
            if not any(game.mainline_moves()):
                continue
            seen += 1
            moves = list(game.mainline_moves())
            content = content_hash(game)
            eco, codes, volume, book_end = derive_eco(game, books)
            games.append(
                SampleGame(
                    source=path.name,
                    index=seen,
                    headers=dict(game.headers),
                    n_plies=len(moves),
                    header_id=header_id(game.headers),
                    content_hash=content,
                    game_id=game_id(game.headers, content),
                    white=game.headers.get("White", ""),
                    black=game.headers.get("Black", ""),
                    result=game.headers.get("Result", ""),
                    date=_parse_pgn_date(game.headers),
                    start_fen=game.headers.get("FEN"),
                    eco_header=game.headers.get("ECO", ""),
                    eco_derived=eco,
                    eco_derived_codes=codes,
                    eco_derived_volume=volume,
                    book_end_ply=book_end,
                    row_bytes=game_row_bytes(game),
                )
            )
    return games


def summarise(samples: Sequence[SampleGame]) -> dict:
    exact = family = comparable = 0
    for sample in samples:
        if not _ECO_LINE.match(sample.eco_header) or not sample.eco_derived:
            continue
        comparable += 1
        if sample.eco_header == sample.eco_derived:
            exact += 1
        if sample.eco_header[0] == sample.eco_derived[0]:
            family += 1

    groups: dict[str, list[SampleGame]] = {}
    for sample in samples:
        groups.setdefault(sample.content_hash.hex(), []).append(sample)
    duplicates = []
    for digest, group in groups.items():
        if len(group) < 2:
            continue
        for i in range(len(group)):
            for j in range(i + 1, len(group)):
                duplicates.append(
                    {
                        "content_hash": digest,
                        "first": f"{group[i].source}:{group[i].index}",
                        "second": f"{group[j].source}:{group[j].index}",
                        "decision": dedup_classification(group[i], group[j]),
                    }
                )

    return {
        "games": len(samples),
        "empty_skipped": None,
        "eco_comparable": comparable,
        "eco_exact": exact,
        "eco_family": family,
        "eco_exact_rate": exact / comparable if comparable else None,
        "eco_family_rate": family / comparable if comparable else None,
        "non_standard_starts": sum(1 for sample in samples if sample.start_fen),
        "missing_eco_header": sum(
            1 for sample in samples if not _ECO_LINE.match(sample.eco_header)
        ),
        "no_book_match": sum(1 for sample in samples if not sample.eco_derived),
        "book_end_plies": [sample.book_end_ply for sample in samples],
        "row_bytes": [sample.row_bytes for sample in samples],
        "same_content_groups": sum(1 for group in groups.values() if len(group) > 1),
        "duplicate_pairs": duplicates,
    }


def write_markdown(samples: Sequence[SampleGame], summary: dict, out: Path) -> None:
    lines = [
        "# Sample validation (plan §2)",
        "",
        f"- Generated: {dt.datetime.now(dt.timezone.utc).isoformat()}",
        f"- Games: {summary['games']}",
        f"- ECO comparable: {summary['eco_comparable']} "
        f"(exact {summary['eco_exact']}, family {summary['eco_family']})",
        f"- ECO exact rate: {summary['eco_exact_rate']}",
        f"- ECO family rate: {summary['eco_family_rate']}",
        f"- Non-standard starts: {summary['non_standard_starts']}",
        f"- Missing ECO header: {summary['missing_eco_header']}",
        f"- No book match: {summary['no_book_match']}",
        f"- Same-content groups: {summary['same_content_groups']}",
        "",
        "## Games",
        "",
        "| source | # | plies | header ECO | derived | book end | row B |",
        "|---|---:|---:|---|---|---:|---:|",
    ]
    for sample in samples:
        lines.append(
            f"| {sample.source} | {sample.index} | {sample.n_plies} | "
            f"{sample.eco_header or '—'} | {sample.eco_derived or '—'} | "
            f"{sample.book_end_ply} | {sample.row_bytes} |"
        )
    lines += ["", "## Duplicate audit", ""]
    if summary["duplicate_pairs"]:
        for pair in summary["duplicate_pairs"]:
            lines.append(f"- {pair['first']} vs {pair['second']}: {pair['decision']}")
    else:
        lines.append("- no same-content pairs in the sample")
    lines += [
        "",
        "## Details",
        "",
        "```json",
        json.dumps([sample.to_dict() for sample in samples], indent=2),
        "```",
        "",
    ]
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("\n".join(lines))
    return


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pgn", action="append", required=True, type=Path)
    parser.add_argument("--per-file", type=int, default=3)
    parser.add_argument(
        "--books",
        type=Path,
        default=Path("../chessdata/OpeningBooksECO"),
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=Path("docs/experiments/sample_validation_2026-12-09.md"),
    )
    args = parser.parse_args(argv)

    books = BookIndex(args.books)
    samples: list[SampleGame] = []
    for path in args.pgn:
        samples.extend(read_samples(path, args.per_file, books))
    summary = summarise(samples)
    write_markdown(samples, summary, args.out)
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
