"""CLI: serve the position-search web UI."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Sequence


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Serve a local web UI for searching a position index"
    )
    parser.add_argument("--index", required=True, help="Position index directory")
    parser.add_argument("--checkpoint", required=True, help="Frozen encoder checkpoint")
    parser.add_argument("--dtype", choices=("float16", "int8"), default="float16")
    parser.add_argument("--codec-json", default=None)
    parser.add_argument("--nprobes", type=int, default=20)
    parser.add_argument("--candidate-limit", type=int, default=4000)
    parser.add_argument("--opening-book-db", default=None)
    parser.add_argument("--openings-db", default=None)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--table", default="positions")
    parser.add_argument("--device", default=None)
    parser.add_argument(
        "--motif-workers",
        type=int,
        default=None,
        help="Processes used for candidate motif extraction (default: auto)",
    )
    return parser.parse_args(argv)


def build_app(args: argparse.Namespace):
    from src.search.embedder import CheckpointEmbedder
    from src.search.factory import open_position_store
    from src.search.vector_codec import load_affine_codec
    from src.app.position_search.app import create_app

    embedder = CheckpointEmbedder(args.checkpoint, device=args.device)
    codec = None
    if args.dtype == "int8":
        if not args.codec_json:
            raise SystemExit("--codec-json is required with --dtype int8")
        codec = load_affine_codec(args.codec_json)
    store = open_position_store(
        Path(args.index),
        dim=embedder.dim,
        dtype=args.dtype,
        codec=codec,
        table_name=args.table,
    )
    games_store = None
    try:
        from src.search.games_store import GamesStore

        games_store = GamesStore(Path(args.index))
    except (FileNotFoundError, OSError, ValueError):
        games_store = None
    opening_book = None
    openings_store = None
    if args.opening_book_db:
        from src.search.opening_book_store import OpeningBookStore

        opening_book = OpeningBookStore(args.opening_book_db)
    if args.openings_db:
        from src.search.openings_store import OpeningsStore

        openings_store = OpeningsStore(args.openings_db)
    return create_app(
        store=store,
        embedder=embedder,
        motif_workers=args.motif_workers,
        codec=codec,
        nprobes=args.nprobes,
        candidate_limit=args.candidate_limit,
        games_store=games_store,
        opening_book=opening_book,
        openings_store=openings_store,
    )


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    import uvicorn

    uvicorn.run(build_app(args), host=args.host, port=args.port)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
