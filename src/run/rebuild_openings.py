"""CLI: rebuild opening occurrences and statistics from the final games."""

from __future__ import annotations

import argparse
import json
from typing import Sequence


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Rebuild opening tables from the final games table"
    )
    parser.add_argument("--db", required=True)
    parser.add_argument("--book-db", required=True)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--batch-size", type=int, default=50_000)
    parser.add_argument("--chunk-size", type=int, default=2_000)
    parser.add_argument("--occurrence-flush", type=int, default=500_000)
    parser.add_argument("--index", action="store_true")
    parser.add_argument("--optimize", action="store_true")
    parser.add_argument("--json", action="store_true")
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    from src.search.opening_book_store import OpeningBookStore
    from src.search.opening_rebuild import rebuild_opening_tables

    result = rebuild_opening_tables(
        args.db,
        args.book_db,
        workers=args.workers,
        batch_size=args.batch_size,
        chunk_size=args.chunk_size,
        occurrence_flush=args.occurrence_flush,
    )
    book = OpeningBookStore(args.book_db)
    if args.index:
        book.create_scalar_indexes()
    if args.optimize:
        book.optimize()
    payload = result.to_dict()
    if args.json:
        print(json.dumps(payload, indent=2, sort_keys=True))
    else:
        print(
            f"games={result.games:,} occurrences={result.occurrences:,} "
            f"stats={result.stats:,} yearly={result.yearly:,} "
            f"moves={result.moves:,}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
