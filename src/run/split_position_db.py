"""CLI: split a position database into elite and non-elite partitions."""

from __future__ import annotations

import argparse
import json
import sys
from typing import Sequence

from src.search.db_split import DEFAULT_MIN_ELO


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Split a combined position DB by elite rating threshold"
    )
    parser.add_argument("--source-db", required=True)
    parser.add_argument("--elite-db", required=True)
    parser.add_argument("--nonelite-db", required=True)
    parser.add_argument("--min-elo", type=int, default=DEFAULT_MIN_ELO)
    parser.add_argument("--batch-size", type=int, default=1_000_000)
    parser.add_argument("--json", action="store_true")
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    from src.search.db_split import split_position_database

    def progress(message: str) -> None:
        print(message, file=sys.stderr, flush=True)
        return

    result = split_position_database(
        args.source_db,
        args.elite_db,
        args.nonelite_db,
        min_elo=args.min_elo,
        batch_size=args.batch_size,
        progress=progress,
    )
    if args.json:
        print(json.dumps(result.to_dict(), indent=2, sort_keys=True))
    else:
        for name, counts in result.tables.items():
            print(
                f"{name}: source={counts.source:,} elite={counts.elite:,} "
                f"nonelite={counts.nonelite:,}"
            )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
