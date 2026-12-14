"""CLI: build the opening node/code tables from the Polyglot book corpus."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Sequence


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Build opening_positions and opening_position_codes"
    )
    parser.add_argument("--books", required=True, help="OpeningBooksECO directory")
    parser.add_argument("--db", required=True, help="Target LanceDB directory")
    parser.add_argument("--openings-db", default=None)
    parser.add_argument("--create", action="store_true")
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--json", action="store_true")
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    from src.search.opening_book import build_opening_book
    from src.search.opening_book_store import OpeningBookStore
    from src.search.openings_store import OpeningsStore

    code_ids: dict[str, int] = {}
    if args.openings_db:
        openings = OpeningsStore(args.openings_db, create=False)
        for row in openings.all_rows():
            code_ids.setdefault(row.eco, row.eco_id)
        openings.close()
    store = OpeningBookStore(
        args.db,
        create=args.create or args.overwrite,
        overwrite=args.overwrite,
    )
    try:
        stats = build_opening_book(
            Path(args.books),
            store,
            code_ids=code_ids,
            progress=None if args.json else print,
        )
        store.create_scalar_indexes()
        store.optimize()
    finally:
        store.close()
    payload = {
        "books": stats.books,
        "positions": stats.positions,
        "codes": stats.codes,
        "hashes": stats.hashes,
    }
    if args.json:
        print(json.dumps(payload, indent=2, sort_keys=True))
    else:
        print(
            "books={books} positions={positions} codes={codes} hashes={hashes}".format(
                **payload
            )
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
