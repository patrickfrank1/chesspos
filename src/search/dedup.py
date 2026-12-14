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

CONTENT_DUPLICATE_MIN_PLIES = 20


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
    """Apply the player-token rule from the dedup policy.

    Initials, abbreviations, and truncated first names are accepted when every
    token of the shorter name matches a token of the longer one, either
    literally or by one being a prefix of the other. This catches PGN variants
    such as ``Le Pen,S`` vs ``Le Pen, Steven`` and ``Varga,Zo`` vs
    ``Varga, Zoltan`` without matching genuinely different first names.
    """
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
    if len(shared) / len(union) >= 0.9:
        return True
    smaller, larger = (left, right) if len(left) <= len(right) else (right, left)
    return all(
        token in larger
        or any(token.startswith(other) or other.startswith(token) for other in larger)
        for token in smaller
    )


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
    """Classify two games using the content hash plus the metadata gate.

    A sufficiently long identical move sequence is treated as a duplicate
    regardless of metadata: real games of that length essentially never repeat
    move-for-move, and the metadata differences are almost always PGN
    re-publications, name variants, or OCR/date errors. Short identical games
    still go through the player/date/result gate.
    """
    if first.content_hash != second.content_hash:
        return DuplicateDecision.KEEP
    if first.n_plies != second.n_plies:
        return DuplicateDecision.KEEP
    if first.n_plies >= CONTENT_DUPLICATE_MIN_PLIES:
        return DuplicateDecision.EXACT
    players = names_match(first.white, second.white) and names_match(
        first.black, second.black
    )
    if not players:
        return DuplicateDecision.KEEP
    if not dates_match(first.date, second.date):
        # A short rematch months later is a real repeated game, not a re-publication.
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


@dataclass(frozen=True)
class DedupCandidate:
    """A candidate game for the dedup pass."""

    game_id: int
    metadata: GameMetadata
    source: str = ""


@dataclass(frozen=True)
class DedupAlias:
    """A duplicate/legacy id pointing at a canonical game."""

    alias_game_id: int
    canonical_game_id: int
    content_hash: bytes
    reason: int
    source: str = ""


@dataclass(frozen=True)
class DedupPlan:
    """Accepted canonical games, aliases and ingest counters."""

    accepted: tuple[DedupCandidate, ...]
    aliases: tuple[DedupAlias, ...]
    same_content_candidates: int
    duplicates_exact: int
    duplicates_near: int
    duplicates_ambiguous: int


def _is_exact_metadata(first: GameMetadata, second: GameMetadata) -> bool:
    return (
        normalise_name(first.white) == normalise_name(second.white)
        and normalise_name(first.black) == normalise_name(second.black)
        and first.date == second.date
        and (first.result or "").strip() == (second.result or "").strip()
    )


def plan_dedup(
    candidates: Sequence[DedupCandidate],
    existing: Mapping[bytes, Sequence[DedupCandidate]] | None = None,
) -> DedupPlan:
    """Resolve duplicates within a batch and against existing canonical games."""
    existing = existing or {}
    grouped: dict[bytes, list[DedupCandidate]] = {}
    for candidate in candidates:
        grouped.setdefault(candidate.metadata.content_hash, []).append(candidate)

    accepted: list[DedupCandidate] = []
    aliases: list[DedupAlias] = []
    same_content = exact = near = ambiguous = 0

    for content_hash, group in grouped.items():
        if len(group) > 1 or content_hash in existing:
            same_content += len(group)

        winner_index = choose_canonical(
            [candidate.metadata for candidate in group],
            [candidate.game_id for candidate in group],
        )
        winner = group[winner_index]
        survivors = [winner]
        kept_ids = {winner.game_id}
        for index, candidate in enumerate(group):
            if index == winner_index:
                continue
            decision = classify_pair(winner.metadata, candidate.metadata)
            if decision is DuplicateDecision.EXACT:
                if candidate.game_id == winner.game_id:
                    # Same header identity and content: no distinct alias id.
                    continue
                if _is_exact_metadata(winner.metadata, candidate.metadata):
                    exact += 1
                    reason = 0
                else:
                    near += 1
                    reason = 1
                aliases.append(
                    DedupAlias(
                        alias_game_id=candidate.game_id,
                        canonical_game_id=winner.game_id,
                        content_hash=content_hash,
                        reason=reason,
                        source=candidate.source,
                    )
                )
            elif decision is DuplicateDecision.AMBIGUOUS:
                ambiguous += 1
                aliases.append(
                    DedupAlias(
                        alias_game_id=candidate.game_id,
                        canonical_game_id=winner.game_id,
                        content_hash=content_hash,
                        reason=1,
                        source=candidate.source,
                    )
                )
            else:
                if candidate.game_id in kept_ids:
                    # The canonical row belongs to a different game that shares
                    # these moves, so this copy is not a duplicate of it. It is
                    # still the same game as an already-kept survivor, and two
                    # stored rows cannot share one game id.
                    continue
                survivors.append(candidate)
                kept_ids.add(candidate.game_id)

        for candidate in survivors:
            match: tuple[DedupCandidate, int] | None = None
            for existing_candidate in existing.get(content_hash, ()):
                decision = classify_pair(
                    existing_candidate.metadata, candidate.metadata
                )
                if decision is DuplicateDecision.EXACT:
                    if _is_exact_metadata(
                        existing_candidate.metadata, candidate.metadata
                    ):
                        exact += 1
                        match = (existing_candidate, 0)
                    else:
                        near += 1
                        match = (existing_candidate, 1)
                    break
                if decision is DuplicateDecision.AMBIGUOUS:
                    ambiguous += 1
                    match = (existing_candidate, 1)
                    break
            if match is None:
                accepted.append(candidate)
                continue
            if match[0].game_id == candidate.game_id:
                # The candidate is already the canonical game (idempotent re-run).
                continue
            aliases.append(
                DedupAlias(
                    alias_game_id=candidate.game_id,
                    canonical_game_id=match[0].game_id,
                    content_hash=content_hash,
                    reason=match[1],
                    source=candidate.source,
                )
            )

    accepted.sort(key=lambda candidate: candidate.game_id)
    aliases.sort(key=lambda alias: alias.alias_game_id)
    return DedupPlan(
        accepted=tuple(accepted),
        aliases=tuple(aliases),
        same_content_candidates=same_content,
        duplicates_exact=exact,
        duplicates_near=near,
        duplicates_ambiguous=ambiguous,
    )
