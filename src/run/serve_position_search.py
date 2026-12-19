"""CLI: serve the position-search web UI."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Sequence

DEFAULT_DB_ROOT = Path("..") / "chessdata" / "position-db-otb"
DEFAULT_CHECKPOINT = Path("models") / "best_step16000.pt"


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Serve a local web UI for searching a position index"
    )
    parser.add_argument(
        "--db-root",
        default=str(DEFAULT_DB_ROOT),
        help=(
            "Production database root containing db/, book_db/, openings_db/ "
            "and models/ (default: %(default)s)"
        ),
    )
    parser.add_argument(
        "--index",
        default=None,
        help="Position index directory (default: <db-root>/db)",
    )
    parser.add_argument(
        "--checkpoint",
        default=None,
        help=f"Frozen encoder checkpoint (default: <db-root>/{DEFAULT_CHECKPOINT})",
    )
    parser.add_argument("--dtype", choices=("float16", "int8"), default="float16")
    parser.add_argument("--codec-json", default=None)
    parser.add_argument("--nprobes", type=int, default=20)
    parser.add_argument("--candidate-limit", type=int, default=4000)
    parser.add_argument(
        "--opening-book-db",
        default=None,
        help="Opening book/statistics directory (default: <db-root>/book_db)",
    )
    parser.add_argument(
        "--openings-db",
        default=None,
        help="ECO/opening dimension directory (default: <db-root>/openings_db)",
    )
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--table", default="positions")
    parser.add_argument(
        "--steering-db",
        default=None,
        help=(
            "LanceDB root containing steering_vectors "
            "(default: --index, then data/vector/steering-vectors)"
        ),
    )
    parser.add_argument("--device", default=None)
    parser.add_argument(
        "--compile-model",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="override the inference compiler (default: compile on CUDA)",
    )
    parser.add_argument(
        "--motif-workers",
        type=int,
        default=None,
        help="Processes used for candidate motif extraction (default: auto)",
    )
    args = parser.parse_args(argv)
    root = Path(args.db_root)
    if args.index is None:
        args.index = str(root / "db")
    if args.checkpoint is None:
        args.checkpoint = str(root / DEFAULT_CHECKPOINT)
    if args.opening_book_db is None:
        args.opening_book_db = str(root / "book_db")
    if args.openings_db is None:
        args.openings_db = str(root / "openings_db")
    return args


def build_app(args: argparse.Namespace):
    from src.search.embedder import CheckpointEmbedder
    from src.search.factory import open_position_store
    from src.search.vector_codec import load_affine_codec
    from src.app.position_search.app import create_app

    embedder = CheckpointEmbedder(
        args.checkpoint,
        device=args.device,
        compile_model=args.compile_model,
    )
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
    from src.search.steering import load_optional_catalog

    steering_roots = (
        [args.steering_db]
        if args.steering_db is not None
        else [args.index, "data/vector/steering-vectors"]
    )
    steering_catalog = load_optional_catalog(steering_roots)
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
        steering_rows=steering_catalog.rows,
    )


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    import uvicorn

    uvicorn.run(build_app(args), host=args.host, port=args.port)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
