"""CLI: pass-1 PGN ingest (games sidecar + dedup projection)."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Sequence


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Import PGN games into the games/dedup tables (pass 1)"
    )
    parser.add_argument("--pgn", action="append", required=True)
    parser.add_argument("--db", required=True)
    parser.add_argument("--create", action="store_true")
    parser.add_argument("--limit-per-file", type=int, default=None)
    parser.add_argument("--json", action="store_true")
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    from src.search.dedup_store import DedupStore
    from src.search.games_store import GamesStore
    from src.search.ingest import ingest_pgns

    db = Path(args.db)
    games = GamesStore(db, create=args.create)
    dedup = DedupStore(db, create=args.create)
    try:
        stats = ingest_pgns(
            [Path(path) for path in args.pgn],
            games_store=games,
            dedup_store=dedup,
            limit_per_file=args.limit_per_file,
        )
    finally:
        games.close()
        dedup.close()
    if args.json:
        print(json.dumps(stats.to_dict(), indent=2, sort_keys=True))
    else:
        print(
            "games_seen={games_seen} empty={empty_games} "
            "accepted={games_accepted} exact={duplicates_exact} "
            "near={duplicates_near} ambiguous={duplicates_ambiguous}".format(
                **stats.to_dict()
            )
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
