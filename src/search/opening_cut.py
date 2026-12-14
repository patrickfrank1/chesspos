"""The opening-prefix cut from D15/§9.6."""

from __future__ import annotations

from dataclasses import dataclass
from typing import AbstractSet, Sequence


@dataclass(frozen=True)
class OpeningCut:
    """The result of cutting the initial contiguous opening-book prefix.

    ``book_end_ply`` is the last ply of the prefix. ``retained_plies`` are the
    absolute 1-based plies written to the ``positions`` ANN table (all plies
    after the prefix), and ``occurrence_plies`` are the plies that belong to
    ``opening_occurrences`` when that table is enabled.
    """

    book_end_ply: int
    retained_plies: tuple[int, ...]
    occurrence_plies: tuple[int, ...]


def initial_book_prefix(
    position_hashes: Sequence[int], book_hashes: AbstractSet[int]
) -> int:
    """Count leading book positions; stop at the first non-book ply."""
    count = 0
    for value in position_hashes:
        if int(value) in book_hashes:
            count += 1
        else:
            break
    return count


def compute_opening_cut(
    position_hashes: Sequence[int],
    book_hashes: AbstractSet[int],
    *,
    keep_occurrences: bool = True,
) -> OpeningCut:
    """Cut the initial book prefix and return the retained absolute plies."""
    hashes = [int(value) for value in position_hashes]
    book_end = initial_book_prefix(hashes, book_hashes)
    retained = tuple(range(book_end + 1, len(hashes) + 1))
    occurrences = tuple(range(1, book_end + 1)) if keep_occurrences else ()
    return OpeningCut(
        book_end_ply=book_end,
        retained_plies=retained,
        occurrence_plies=occurrences,
    )
