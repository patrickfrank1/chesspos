"""CLI: delete low-rated games from an existing position database."""

from __future__ import annotations

import argparse
import json
from typing import Sequence

from src.search.rating_filter import (
    DEFAULT_MIN_PLAYER_ELO,
    DEFAULT_MIN_TOP_ELO,
    RatingFilter,
)


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Delete games rejected by the inclusive rating policy"
    )
    parser.add_argument("--db", required=True)
    parser.add_argument("--book-db", default=None)
    parser.add_argument("--min-player-elo", type=int, default=DEFAULT_MIN_PLAYER_ELO)
    parser.add_argument("--min-top-elo", type=int, default=DEFAULT_MIN_TOP_ELO)
    parser.add_argument("--json", action="store_true")
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    from src.search.prune_ratings import prune_low_rated_games

    result = prune_low_rated_games(
        args.db,
        rating_filter=RatingFilter(
            min_player_elo=args.min_player_elo,
            min_top_elo=args.min_top_elo,
        ),
    )
    payload = result.to_dict()
    if args.book_db:
        payload["book_db"] = args.book_db
    if args.json:
        print(json.dumps(payload, indent=2, sort_keys=True))
    else:
        print(
            f"games {result.games_before:,} -> {result.games_after:,}; "
            f"positions {result.positions_before:,} -> {result.positions_after:,}; "
            f"windows {result.windows_before:,} -> {result.windows_after:,}; "
            f"content {result.content_before:,} -> {result.content_after:,}; "
            f"aliases {result.aliases_before:,} -> {result.aliases_after:,}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
