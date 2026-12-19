"""CLI: serve the embedding-interpolation web UI."""

from __future__ import annotations

import argparse
import logging
from pathlib import Path
from typing import Sequence

DEFAULT_DB_ROOT = Path("..") / "chessdata" / "position-db-2025-100k"
DEFAULT_CHECKPOINT = Path("models") / "best_step16000.pt"

logger = logging.getLogger(__name__)


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Serve a web UI that interpolates between two position embeddings"
    )
    parser.add_argument(
        "--db-root",
        default=str(DEFAULT_DB_ROOT),
        help=("Database root containing db/ and models/ (default: %(default)s)"),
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
    parser.add_argument("--candidate-limit", type=int, default=500)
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
        "--no-db",
        action="store_true",
        help="Disable nearest-neighbour search and run decode-only",
    )
    args = parser.parse_args(argv)
    root = Path(args.db_root)
    if args.index is None:
        args.index = str(root / "db")
    if args.checkpoint is None:
        args.checkpoint = str(root / DEFAULT_CHECKPOINT)
    return args


def build_app(args: argparse.Namespace):
    from src.app.embedding_interpolation.app import create_app
    from src.app.embedding_interpolation.backend import (
        CheckpointInterpolationBackend,
    )
    from src.search.factory import open_position_store
    from src.search.vector_codec import load_affine_codec

    backend = CheckpointInterpolationBackend(args.checkpoint, device=args.device)
    store = None
    if not args.no_db:
        codec = None
        if args.dtype == "int8":
            if not args.codec_json:
                raise SystemExit("--codec-json is required with --dtype int8")
            codec = load_affine_codec(args.codec_json)
        try:
            store = open_position_store(
                Path(args.index),
                dim=backend.dim,
                dtype=args.dtype,
                codec=codec,
                table_name=args.table,
            )
        except Exception as error:  # noqa: BLE001 - decode-only fallback
            logger.warning(
                "position database unavailable; running decode-only: %s",
                error,
            )
            store = None
    games_store = None
    if store is not None:
        try:
            from src.search.games_store import GamesStore

            games_store = GamesStore(Path(args.index))
        except (FileNotFoundError, OSError, ValueError):
            games_store = None
    from src.search.steering import load_optional_catalog

    steering_roots = (
        [args.steering_db]
        if args.steering_db is not None
        else [args.index, "data/vector/steering-vectors"]
    )
    steering_catalog = load_optional_catalog(steering_roots)
    return create_app(
        backend=backend,
        store=store,
        games_store=games_store,
        nprobes=args.nprobes,
        candidate_limit=args.candidate_limit,
        steering_rows=steering_catalog.rows,
    )


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    import uvicorn

    uvicorn.run(build_app(args), host=args.host, port=args.port)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
