"""Near-duplicate classification and canonical-row selection."""

from __future__ import annotations

import bisect
import datetime as dt
import enum
import re
import unicodedata
from dataclasses import dataclass
from typing import Iterable, Mapping, Sequence


_NON_WORD = re.compile(r"[^\w\s]")


class DuplicateDecision(enum.Enum):
    """Outcome of comparing a new game with a canonical candidate."""

    EXACT = "exact"
    AMBIGUOUS = "ambiguous"
    KEEP = "keep"


@dataclass(frozen=True)
class GameMetadata:
    """The metadata fields that decide whether two games are duplicates."""

    content_hash: bytes
    n_plies: int
    white: str
    black: str
    white_elo: int
    black_elo: int
    result: str
    date: dt.date | None
    event: str
    site: str
    has_pgn: bool = False

    def __post_init__(self) -> None:
        digest = bytes(self.content_hash)
        if len(digest) != 16:
            raise ValueError("content_hash must be 16 bytes")
        for name in ("n_plies", "white_elo", "black_elo"):
            value = int(getattr(self, name))
            if value < 0 or value >= 2**16:
                raise ValueError(f"{name} must fit in uint16")
        object.__setattr__(self, "content_hash", digest)
        return


def normalise_name(value: str) -> frozenset[str]:
    """Normalise a player name into a token set (accent/case/punctuation free)."""
    text = unicodedata.normalize("NFKD", str(value or ""))
    text = "".join(ch for ch in text if not unicodedata.combining(ch))
    text = _NON_WORD.sub(" ", text.casefold())
    return frozenset(token for token in text.split() if token)


def names_match(first: str, second: str) -> bool:
    """Apply the player-token rule from the dedup policy."""
    left = normalise_name(first)
    right = normalise_name(second)
    if not left or not right:
        return True
    if left == right:
        return True
    shared = left & right
    if len(shared) >= 2 and (left <= right or right <= left):
        return True
    union = left | right
    return len(shared) / len(union) >= 0.9


def parse_pgn_date(headers: Mapping[str, str]) -> dt.date | None:
    """Prefer ``UTCDate`` then ``Date``; return ``None`` for unknown dates."""
    for key in ("UTCDate", "Date"):
        raw = (headers.get(key) or "").strip()
        try:
            return dt.datetime.strptime(raw, "%Y.%m.%d").date()
        except ValueError:
            continue
    return None


def dates_match(first: dt.date | None, second: dt.date | None) -> bool:
    """Dates match within one day, or when either is unknown."""
    if first is None or second is None:
        return True
    return abs((first - second).days) <= 1


def results_match(first: str, second: str) -> bool:
    """Results match exactly, or when either is unknown."""
    left = (first or "").strip()
    right = (second or "").strip()
    if not left or not right or left == "*" or right == "*":
        return True
    return left == right


def classify_pair(first: GameMetadata, second: GameMetadata) -> DuplicateDecision:
    """Classify two games using the content hash plus the metadata gate."""
    if first.content_hash != second.content_hash:
        return DuplicateDecision.KEEP
    if first.n_plies != second.n_plies:
        return DuplicateDecision.KEEP
    players = names_match(first.white, second.white) and names_match(
        first.black, second.black
    )
    if not players:
        return DuplicateDecision.KEEP
    if not dates_match(first.date, second.date):
        # A rematch months later is a real repeated game, not a re-publication.
        return DuplicateDecision.KEEP
    if not results_match(first.result, second.result):
        return DuplicateDecision.AMBIGUOUS
    return DuplicateDecision.EXACT


def canonical_score(metadata: GameMetadata) -> int:
    """Score metadata completeness for canonical-row selection."""
    return (
        4 * (metadata.date is not None)
        + 2 * (metadata.white_elo > 0 and metadata.black_elo > 0)
        + 2 * (bool(metadata.event) and bool(metadata.site))
        + 1 * (metadata.result not in ("", "*"))
        + 1 * metadata.has_pgn
    )


def choose_canonical(metadatas: Sequence[GameMetadata], game_ids: Sequence[int]) -> int:
    """Return the index of the canonical row (best metadata, smaller id)."""
    if len(metadatas) != len(game_ids):
        raise ValueError("metadatas and game_ids must have the same length")
    if not metadatas:
        raise ValueError("at least one candidate is required")
    scores = [canonical_score(metadata) for metadata in metadatas]
    best = max(scores)
    tied = [index for index, score in enumerate(scores) if score == best]
    return min(tied, key=lambda index: int(game_ids[index]))


class SortedHashSet:
    """A sorted set of 16-byte content hashes with range lookup."""

    def __init__(self, hashes: Iterable[bytes]) -> None:
        values = []
        for value in hashes:
            digest = bytes(value)
            if len(digest) != 16:
                raise ValueError("content hashes must be 16 bytes")
            values.append(digest)
        self._values = sorted(values)

    @classmethod
    def from_hashes(cls, hashes: Iterable[bytes]) -> "SortedHashSet":
        """Build the set from an iterable of content hashes."""
        return cls(hashes)

    @property
    def values(self) -> list[bytes]:
        """The sorted content hashes."""
        return list(self._values)

    def __len__(self) -> int:
        return len(self._values)

    def __contains__(self, value: object) -> bool:
        if not isinstance(value, (bytes, bytearray, memoryview)):
            return False
        digest = bytes(value)
        index = bisect.bisect_left(self._values, digest)
        return index < len(self._values) and self._values[index] == digest

    def lookup_range(self, value: bytes) -> tuple[int, int]:
        """Return ``[start, stop)`` for all rows with this hash.

        An absent hash returns ``(0, 0)``. Because a hash may repeat, callers
        use the range to fetch every canonical game that shares the content.
        """
        digest = bytes(value)
        start = bisect.bisect_left(self._values, digest)
        stop = bisect.bisect_right(self._values, digest)
        if start == stop:
            return (0, 0)
        return (start, stop)
