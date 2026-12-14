"""Fixed 30-ply game-window boundaries (D12/§4.2)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence, TypeVar

WINDOW_RANGES: tuple[tuple[int, int], ...] = (
    (1, 30),
    (31, 60),
    (61, 90),
    (91, 120),
)
MAX_PLY = 120
WINDOW_SIZE = 30

_T = TypeVar("_T")


@dataclass(frozen=True)
class Window:
    """One non-empty game window."""

    index: int
    start_ply: int
    end_ply: int
    n_positions: int

    def __post_init__(self) -> None:
        if not 0 <= int(self.index) < len(WINDOW_RANGES):
            raise ValueError("window index must be 0–3")
        if not 1 <= int(self.start_ply) <= int(self.end_ply) <= MAX_PLY:
            raise ValueError("window plies must be inside 1–120")
        if not 0 < int(self.n_positions) <= WINDOW_SIZE:
            raise ValueError("a window holds 1–30 positions")
        if int(self.n_positions) > int(self.end_ply) - int(self.start_ply) + 1:
            raise ValueError("n_positions exceeds the window's nominal range")
        return

    @property
    def plies(self) -> range:
        """The absolute plies actually present in the window."""
        return range(
            int(self.start_ply),
            int(self.start_ply) + int(self.n_positions),
        )


def window_index_for_ply(ply: int) -> int | None:
    """Map a 1-based ply to window 0–3, or ``None`` after ply 120."""
    value = int(ply)
    if value < 1 or value > MAX_PLY:
        return None
    return (value - 1) // WINDOW_SIZE


def game_windows(n_plies: int) -> list[Window]:
    """Split a mainline into its non-empty fixed windows."""
    total = int(n_plies)
    if total <= 0:
        return []
    windows: list[Window] = []
    for index, (start, end) in enumerate(WINDOW_RANGES):
        if total < start:
            break
        count = min(end, total) - start + 1
        windows.append(
            Window(
                index=index,
                start_ply=start,
                end_ply=end,
                n_positions=count,
            )
        )
    return windows


def window_positions(positions: Sequence[_T], window: Window) -> list[_T]:
    """Slice a ply-indexed sequence for one window."""
    start = int(window.start_ply) - 1
    return list(positions[start : start + int(window.n_positions)])
