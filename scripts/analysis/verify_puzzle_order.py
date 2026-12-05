"""Confirm where the setup and critical positions live in a puzzle row.

`PuzzleDataset.parse_puzzle` stores the FEN board in `previous_position` and
packs the boards *after* each move of `Moves`, in order. That means:

    previous_position        the setup (the opponent is to move)
    packed[0]                after Moves[0] -- the critical position, solver to move
    packed[1]                after Moves[1] -- the solution has already started

This script checks the claim against the raw Lichess CSV and a processed
parquet shard, and prints a few boards so the ordering is visible. It exits
non-zero if any checked row disagrees.

    PYTHONPATH=. python3 scripts/analysis/verify_puzzle_order.py \
        --parquet data/processed/puzzles/puzzles_0000.parquet \
        --csv data/raw/lichess_db_puzzle.csv
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import chess
import numpy as np
import pyarrow.parquet as pq

from src.dataset.puzzle_variants import split_stream
from src.dataset.token_stream import TokenStreamEncoder


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--parquet", required=True, help="One processed shard")
    parser.add_argument("--csv", required=True, help="The raw Lichess puzzle dump")
    parser.add_argument("--positives", type=int, default=4)
    parser.add_argument("--negatives", type=int, default=2)
    return parser.parse_args()


def load_parquet(path: Path) -> dict[str, dict]:
    table = pq.read_table(
        path,
        columns=[
            "puzzle_id",
            "previous_position",
            "packed",
            "n_positions",
            "sacrifice",
        ],
    )
    packed = table.column("packed").combine_chunks()
    offsets = np.asarray(packed.offsets)
    values = packed.flatten().to_numpy(zero_copy_only=False).astype(np.int16)
    rows: dict[str, dict] = {}
    for index, puzzle_id in enumerate(table.column("puzzle_id").to_pylist()):
        rows[str(puzzle_id)] = {
            "previous": np.asarray(
                table.column("previous_position")[index].as_py(), dtype=np.int16
            ),
            "stream": values[offsets[index] : offsets[index + 1]],
            "sacrifice": int(table.column("sacrifice")[index].as_py()),
        }
    return rows


def main() -> int:
    args = parse_args()
    rows = load_parquet(Path(args.parquet))
    encoder = TokenStreamEncoder()
    found: list[dict] = []

    with Path(args.csv).open(newline="") as handle:
        for row in csv.DictReader(handle):
            info = rows.get(row["PuzzleId"])
            if info is None:
                continue
            wanted = args.positives if info["sacrifice"] else args.negatives
            seen = sum(
                1 for example in found if example["sacrifice"] == info["sacrifice"]
            )
            if seen >= wanted:
                continue

            setup = chess.Board(row["FEN"])
            moves = row["Moves"].split()
            segments = split_stream(info["stream"])

            previous_ok = bool(np.array_equal(encoder.encode(setup), info["previous"]))
            matches = []
            cursor = setup.copy()
            for move, segment in zip(moves, segments):
                cursor.push_uci(move)
                matches.append(bool(np.array_equal(encoder.encode(cursor), segment)))

            board = setup.copy()
            san = []
            for move in moves[: len(segments)][:2]:
                san.append(board.san(chess.Move.from_uci(move)))
                board.push_uci(move)

            found.append(
                {
                    "puzzle_id": row["PuzzleId"],
                    "sacrifice": info["sacrifice"],
                    "rating": row["Rating"],
                    "fen": row["FEN"],
                    "san": san,
                    "critical_fen": encoder.decode(segments[0]).fen(),
                    "critical_turn": "white"
                    if encoder.decode(segments[0]).turn
                    else "black",
                    "previous_ok": previous_ok,
                    "matches": matches,
                    "boards": [encoder.decode(segments[0]).unicode()],
                }
            )
            if (
                sum(e["sacrifice"] for e in found) >= args.positives
                and sum(1 for e in found if not e["sacrifice"]) >= args.negatives
            ):
                break

    for example in found:
        print("=" * 70)
        print(
            f"puzzle {example['puzzle_id']}  sacrifice={example['sacrifice']}"
            f"  rating={example['rating']}"
        )
        print(f"FEN (setup): {example['fen']}")
        print(f"previous_position == encode(FEN): {example['previous_ok']}")
        print(f"packed[i] == encode(after Moves[i]): {example['matches']}")
        print(
            f"moves[0]={example['san'][0] if example['san'] else '-'}"
            f"  moves[1]={example['san'][1] if len(example['san']) > 1 else '-'}"
        )
        print(
            f"packed[0] critical ({example['critical_turn']} to move):"
            f" {example['critical_fen']}"
        )
        print(example["boards"][0])

    summary = {
        "examples": len(found),
        "previous_position_is_fen": all(e["previous_ok"] for e in found),
        "packed_segment_i_is_board_after_move_i": all(all(e["matches"]) for e in found),
    }
    print(json.dumps(summary))
    return (
        0
        if summary["previous_position_is_fen"]
        and summary["packed_segment_i_is_board_after_move_i"]
        else 1
    )


if __name__ == "__main__":
    raise SystemExit(main())
