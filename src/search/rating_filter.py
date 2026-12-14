"""Inclusive rating eligibility filter shared by deletion and ingest."""

from __future__ import annotations

from dataclasses import dataclass

DEFAULT_MIN_PLAYER_ELO = 1800
DEFAULT_MIN_TOP_ELO = 2000


@dataclass(frozen=True)
class RatingFilter:
    """Keep games where both players clear the floor and one clears the top."""

    min_player_elo: int = DEFAULT_MIN_PLAYER_ELO
    min_top_elo: int = DEFAULT_MIN_TOP_ELO

    def accepts(self, white_elo: int, black_elo: int) -> bool:
        """Return whether a game satisfies the inclusive rating thresholds."""
        white = int(white_elo)
        black = int(black_elo)
        return min(white, black) >= int(self.min_player_elo) and max(
            white, black
        ) >= int(self.min_top_elo)

    def ineligible_sql(
        self,
        *,
        white_column: str = "white_elo",
        black_column: str = "black_elo",
    ) -> str:
        """Return the SQL predicate selecting games rejected by this filter."""
        return ineligible_rating_predicate(
            white_column=white_column,
            black_column=black_column,
            min_player_elo=self.min_player_elo,
            min_top_elo=self.min_top_elo,
        )


def ineligible_rating_predicate(
    *,
    white_column: str = "white_elo",
    black_column: str = "black_elo",
    min_player_elo: int = DEFAULT_MIN_PLAYER_ELO,
    min_top_elo: int = DEFAULT_MIN_TOP_ELO,
) -> str:
    """Return the SQL deletion predicate for the inclusive rating policy.

    Deleting ``both < top`` or ``either < floor`` is the exact negation of
    keeping ``both >= floor`` and ``at least one >= top``.
    """
    white = str(white_column)
    black = str(black_column)
    floor = int(min_player_elo)
    top = int(min_top_elo)
    return (
        f"({white} < {floor} OR {black} < {floor} "
        f"OR ({white} < {top} AND {black} < {top}))"
    )
