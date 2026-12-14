"""CLI: ingest PGNs into the vector database (pass 1 + optional pass 2)."""

from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import json
import pickle
from pathlib import Path
from typing import Sequence


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Import PGN games into the position-search database"
    )
    parser.add_argument("--pgn", action="append", default=[])
    parser.add_argument("--db", required=True)
    parser.add_argument(
        "--prepare-pass1",
        action="store_true",
        help="scan and plan pass 1 into --pass1-results-out without writing DB rows",
    )
    parser.add_argument("--pass1-results-out", default=None)
    parser.add_argument(
        "--prepared-pass1",
        default=None,
        help="load a prepared pass-1 pickle and commit it before pass 2",
    )
    parser.add_argument(
        "--pass1-marker",
        default=None,
        help="write this marker after prepared pass-1 rows are committed",
    )
    parser.add_argument("--create", action="store_true")
    parser.add_argument("--limit-per-file", type=int, default=None)
    parser.add_argument("--checkpoint", default=None)
    parser.add_argument("--device", default=None)
    parser.add_argument("--codec-json", default=None)
    parser.add_argument("--book-db", default=None)
    parser.add_argument("--openings-db", default=None)
    parser.add_argument("--no-windows", action="store_true")
    parser.add_argument(
        "--no-index",
        action="store_true",
        help="skip vector/scalar index creation (bulk append)",
    )
    parser.add_argument(
        "--no-optimize",
        action="store_true",
        help="skip per-batch compaction (bulk append)",
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=0,
        help="tokenizer worker processes (0 = in-process)",
    )
    parser.add_argument("--embed-batch", type=int, default=4096)
    parser.add_argument("--write-chunk", type=int, default=50_000)
    parser.add_argument(
        "--window-write-chunk",
        type=int,
        default=20_000,
        help="game windows per Lance append (large batches avoid per-file overhead)",
    )
    parser.add_argument("--window-embed-batch", type=int, default=256)
    parser.add_argument(
        "--scan-workers",
        type=int,
        default=0,
        help="parallel pass-1 PGN scan workers (0 = in-process)",
    )
    parser.add_argument("--batch-id", type=int, default=1)
    parser.add_argument("--checkpoint-step", type=int, default=16000)
    parser.add_argument("--openings-revision", default="unknown")
    parser.add_argument("--book-revision", default="unknown")
    parser.add_argument(
        "--min-player-elo",
        type=int,
        default=None,
        help="inclusive floor for both players (enables the rating filter)",
    )
    parser.add_argument(
        "--min-top-elo",
        type=int,
        default=None,
        help="inclusive floor for at least one player",
    )
    parser.add_argument(
        "--no-opening-writes",
        action="store_true",
        help="use the book for the prefix cut but skip opening table writes",
    )
    parser.add_argument(
        "--compile-model",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="override the inference compiler (default: compile on CUDA)",
    )
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args(argv)
    if args.prepare_pass1:
        if not args.pass1_results_out:
            parser.error("--prepare-pass1 requires --pass1-results-out")
        if not args.pgn:
            parser.error("--prepare-pass1 requires --pgn")
        if args.prepared_pass1:
            parser.error("--prepare-pass1 and --prepared-pass1 are exclusive")
    elif args.pass1_results_out:
        parser.error("--pass1-results-out requires --prepare-pass1")
    elif args.prepared_pass1:
        pass
    elif not args.pgn:
        parser.error("--pgn is required unless --prepared-pass1 is given")
    return args


def _combined_stats(pass1, pass2):
    from dataclasses import replace

    return replace(
        pass1,
        positions=pass2.positions,
        game_windows=pass2.game_windows,
        opening_occurrences=pass2.opening_occurrences,
    )


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    import lancedb

    from src.search.commit import commit_batch
    from src.search.dedup_store import DedupStore
    from src.search.embedder import CheckpointEmbedder, QuantizingEmbedder, file_sha256
    from src.search.game_windows_store import GameWindowsStore
    from src.search.games_store import GamesStore
    from src.search.ingest import (
        ingest_pass2,
        prepare_pass1,
        write_pass1,
    )
    from src.search.lancedb_store import LancePositionStore
    from src.search.manifest import BuildManifest
    from src.search.opening_book_store import OpeningBookStore
    from src.search.openings_store import OpeningsStore
    from src.search.rating_filter import (
        DEFAULT_MIN_PLAYER_ELO,
        DEFAULT_MIN_TOP_ELO,
        RatingFilter,
    )
    from src.search.vector_codec import load_affine_codec

    rating_filter = None
    if args.min_player_elo is not None or args.min_top_elo is not None:
        rating_filter = RatingFilter(
            min_player_elo=(
                args.min_player_elo
                if args.min_player_elo is not None
                else DEFAULT_MIN_PLAYER_ELO
            ),
            min_top_elo=(
                args.min_top_elo
                if args.min_top_elo is not None
                else DEFAULT_MIN_TOP_ELO
            ),
        )

    code_ids: dict[str, int] = {}
    name_ids: dict[tuple[str, str], int] = {}
    if args.openings_db:
        openings = OpeningsStore(args.openings_db, create=False)
        try:
            for row in openings.all_rows():
                code_ids.setdefault(row.eco, row.eco_id)
                if row.name:
                    name_ids[(row.eco, row.name)] = row.eco_id
        finally:
            openings.close()

    db_path = Path(args.db)
    db_path.mkdir(parents=True, exist_ok=True)
    existing = set(lancedb.connect(str(db_path)).list_tables().tables)
    games = GamesStore(
        db_path,
        create=args.create and "games" not in existing,
    )
    dedup = DedupStore(
        db_path,
        create=args.create and "game_content" not in existing,
    )
    positions = None
    windows = None
    committed = None
    book_store = None
    try:
        books: set[int] = set()
        if args.book_db:
            book_store = OpeningBookStore(args.book_db, create=False)
            books = book_store.position_hashes()
        if args.prepare_pass1:
            prepared = prepare_pass1(
                [Path(path) for path in args.pgn],
                games_store=games,
                dedup_store=dedup,
                limit_per_file=args.limit_per_file,
                scan_workers=args.scan_workers,
                rating_filter=rating_filter,
            )
            output = Path(args.pass1_results_out)
            output.parent.mkdir(parents=True, exist_ok=True)
            temporary = output.with_suffix(output.suffix + ".tmp")
            with temporary.open("wb") as handle:
                pickle.dump(prepared, handle, protocol=pickle.HIGHEST_PROTOCOL)
            temporary.replace(output)
            payload = {"stats": prepared.stats.to_dict()}
            if args.json:
                print(json.dumps(payload, indent=2, sort_keys=True))
            else:
                print(f"prepared games_accepted={len(prepared.accepted)}")
            return 0
        game_offset = games.count()
        if args.prepared_pass1:
            with Path(args.prepared_pass1).open("rb") as handle:
                pass1 = pickle.load(handle)
            write_pass1(
                pass1,
                games_store=games,
                dedup_store=dedup,
                code_ids=code_ids,
                name_ids=name_ids,
                book_hashes=books,
            )
            if args.pass1_marker:
                marker = Path(args.pass1_marker)
                marker.parent.mkdir(parents=True, exist_ok=True)
                temporary = marker.with_suffix(marker.suffix + ".tmp")
                temporary.write_text("ready\n", encoding="utf-8")
                temporary.replace(marker)
        else:
            pass1 = prepare_pass1(
                [Path(path) for path in args.pgn],
                games_store=games,
                dedup_store=dedup,
                limit_per_file=args.limit_per_file,
                scan_workers=args.scan_workers,
                rating_filter=rating_filter,
            )
            write_pass1(
                pass1,
                games_store=games,
                dedup_store=dedup,
                code_ids=code_ids,
                name_ids=name_ids,
                book_hashes=books,
            )
        prepared_mode = bool(args.prepared_pass1)
        stats = pass1.stats
        if args.checkpoint:
            embedder = CheckpointEmbedder(
                args.checkpoint,
                device=args.device,
                batch_size=args.embed_batch,
                compile_model=args.compile_model,
            )
            codec = None
            if args.codec_json:
                codec = load_affine_codec(args.codec_json)
                embedder = QuantizingEmbedder(embedder, codec)
            dtype = "int8" if codec is not None else "float16"
            positions = LancePositionStore(
                db_path,
                dim=embedder.dim,
                dtype=dtype,
                codec=codec,
                create=args.create and "positions" not in existing,
            )
            if not args.no_windows:
                windows = GameWindowsStore(
                    db_path,
                    dim=embedder.dim,
                    codec=codec,
                    create=args.create and "game_windows" not in existing,
                )
            pass2 = ingest_pass2(
                pass1.accepted,
                embedder=embedder,
                positions_store=positions,
                game_windows_store=windows,
                games_store=None if prepared_mode else games,
                book_hashes=books,
                codec=codec,
                window_codec=codec,
                opening_store=(None if args.no_opening_writes else book_store),
                workers=args.workers,
                embed_batch=args.embed_batch,
                write_chunk=args.write_chunk,
                window_write_chunk=args.window_write_chunk,
                window_embed_batch=args.window_embed_batch,
                game_offset=None if prepared_mode else game_offset,
            )
            if book_store is not None and not args.no_optimize:
                book_store.optimize()
            stats = _combined_stats(pass1.stats, pass2)
            if not args.no_index:
                if dtype == "int8":
                    positions.create_signature_index()
                else:
                    positions.create_index()
                positions.create_scalar_indexes()
                if windows is not None:
                    if dtype == "int8":
                        windows.create_signature_index()
                    else:
                        windows.create_index()
                    windows.create_scalar_indexes()
            if not args.no_optimize:
                positions.optimize()
                if windows is not None:
                    windows.optimize()
                games.optimize()
                dedup.optimize()

            created = dt.datetime.now(dt.timezone.utc).isoformat()
            table_names = ["games", "game_content", "game_aliases", "positions"]
            if windows is not None:
                table_names.append("game_windows")
            manifest = BuildManifest(
                build_id=created,
                batch_id=args.batch_id,
                created_at=created,
                status="staged",
                checkpoint=args.checkpoint,
                checkpoint_sha256=file_sha256(args.checkpoint),
                checkpoint_step=args.checkpoint_step,
                dim=embedder.dim,
                dtype=dtype,
                codec_version="affine-v1" if codec is not None else "none",
                scale_sha256=(
                    hashlib.sha256(codec.scale.tobytes()).hexdigest()
                    if codec is not None
                    else ""
                ),
                low_sha256=(
                    hashlib.sha256(codec.low.tobytes()).hexdigest()
                    if codec is not None
                    else ""
                ),
                embed_batch_size=getattr(embedder, "batch_size", 0),
                openings_revision=args.openings_revision,
                book_revision=args.book_revision,
                dedup_policy_version="v2",
                content_hash_algorithm="blake2b-128",
                source_pgns=[
                    {
                        "path": str(path),
                        "size": Path(path).stat().st_size,
                        "sha256": file_sha256(path),
                    }
                    for path in args.pgn
                ],
                games_seen=stats.games_seen,
                empty_games=stats.empty_games,
                games_accepted=stats.games_accepted,
                duplicates_exact=stats.duplicates_exact,
                duplicates_near=stats.duplicates_near,
                duplicates_ambiguous=stats.duplicates_ambiguous,
                positions=stats.positions,
                game_windows=stats.game_windows,
                table_versions={},
                tags={},
                lancedb_version=lancedb.__version__,
                candidate_index=("ivf_flat_hamming" if dtype == "int8" else "ivf_pq"),
                nprobes=20,
                rerank_candidates=4000 if dtype == "int8" else 500,
                signature_bits=64 if dtype == "int8" else 0,
                signature_threshold=128 if dtype == "int8" else 0,
            )
            committed = commit_batch(db_path, manifest, table_names)
    finally:
        if book_store is not None:
            book_store.close()
        games.close()
        dedup.close()
        if positions is not None:
            positions.close()
        if windows is not None:
            windows.close()

    payload = {"stats": stats.to_dict()}
    if committed is not None:
        payload["manifest"] = committed.to_dict()
    if args.json:
        print(json.dumps(payload, indent=2, sort_keys=True))
    else:
        print(
            "games_seen={games_seen} filtered={rating_filtered} empty={empty_games} "
            "accepted={games_accepted} exact={duplicates_exact} "
            "near={duplicates_near} ambiguous={duplicates_ambiguous} "
            "positions={positions} windows={game_windows}".format(**stats.to_dict())
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
