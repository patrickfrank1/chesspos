"""Verify that the bulk-written int8 table matches the standard row builder."""

from __future__ import annotations

import argparse
import sys

import lancedb
import numpy as np

from src.search.schema import (
    PositionRow,
    code_to_result,
    code_to_split,
    position_schema,
    rows_to_table,
)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--db", required=True)
    parser.add_argument("--limit", type=int, default=1000)
    parser.add_argument("--dim", type=int, default=64)
    args = parser.parse_args(argv)

    table = lancedb.connect(args.db).open_table("positions")
    arrow = table.to_arrow().slice(0, args.limit)
    rows = []
    for record in arrow.to_pylist():
        rows.append(
            PositionRow(
                vector=np.asarray(record["vector"], dtype=np.uint8),
                packed_position=bytes(record["packed_position"]),
                position_hash=int(record["position_hash"]),
                game_id=int(record["game_id"]),
                ply=int(record["ply"]),
                white_elo=int(record["white_elo"]),
                black_elo=int(record["black_elo"]),
                utc_date=record["utc_date"],
                year=int(record["year"]),
                result=code_to_result(int(record["result"])),
                split=code_to_split(int(record["split"])),
                n_pieces=int(record["n_pieces"]),
            )
        )
    standard = rows_to_table(rows, args.dim, dtype="int8")
    assert standard.schema == position_schema(args.dim, dtype="int8")
    mismatches = []
    for name in standard.column_names:
        left = arrow.column(name).to_pylist()
        right = standard.column(name).to_pylist()
        if left != right:
            mismatches.append(name)
    print(
        f"rows={len(rows)} columns={len(standard.column_names)} mismatches={mismatches}"
    )
    if mismatches:
        return 1
    print("bulk and standard writers are identical on the sampled rows")
    return 0


if __name__ == "__main__":
    sys.exit(main())
