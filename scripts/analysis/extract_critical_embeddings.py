"""Extract critical-position bottleneck embeddings from the puzzle corpus.

The critical position is the first segment of each puzzle's packed token
stream (``segments[0]``). Every row is embedded with the shared 8:4
autoencoder bottleneck and written to a float16 memory map, alongside a
Parquet metadata table with the puzzle id, split and 73 theme labels.

Example:

    PYTHONPATH=. python3 scripts/analysis/extract_critical_embeddings.py \
        --checkpoint data/models/ae_8x4/best_step86000.pt \
        --output-dir data/models/theme_prototypes/embeddings
"""

from __future__ import annotations

import argparse
import json
import shutil
import time
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import torch

from src.dataset.puzzle_variants import split_for_puzzle, split_stream
from src.evaluation.core.embeddings import embed_tokens
from src.modeling.factory import build_model, model_config_from_dict

META_COLUMNS = {"puzzle_id", "previous_position", "packed", "n_positions", "rating"}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", default="data/processed/puzzles")
    parser.add_argument(
        "--checkpoint",
        default="data/models/ae_8x4/best_step86000.pt",
    )
    parser.add_argument(
        "--output-dir",
        default="data/models/theme_prototypes/embeddings",
    )
    parser.add_argument("--batch-size", type=int, default=1024)
    parser.add_argument("--val-ratio", type=float, default=0.1)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--max-shards", type=int, default=None)
    parser.add_argument("--device", default=None)
    parser.add_argument("--amp", choices=("none", "bf16"), default="bf16")
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Replace an existing embeddings directory",
    )
    return parser.parse_args()


def load_encoder(path: str, device: torch.device) -> torch.nn.Module:
    checkpoint = torch.load(path, map_location="cpu", weights_only=False)
    if "encoder_config" in checkpoint and "encoder_state" in checkpoint:
        config = model_config_from_dict(checkpoint["encoder_config"])
        state = checkpoint["encoder_state"]
    else:
        config = model_config_from_dict(checkpoint["model_config"])
        state = checkpoint["model_state"]
    model = build_model(config)
    model.load_state_dict(state)
    return model.to(device).eval()


def theme_names(schema: pa.Schema) -> list[str]:
    names = [name for name in schema.names if name not in META_COLUMNS]
    if not names:
        raise ValueError("no theme columns found in the puzzle schema")
    return names


def extract_segments(
    table: pa.Table,
    themes: list[str],
    val_ratio: float,
) -> tuple[list[np.ndarray], np.ndarray, np.ndarray, list[str], np.ndarray]:
    """Return critical segments and their metadata for one shard."""
    puzzle_ids = table.column("puzzle_id").to_pylist()
    packed = table.column("packed").combine_chunks()
    offsets = np.asarray(packed.offsets)
    values = packed.flatten().to_numpy(zero_copy_only=False).astype(np.int16)

    segments: list[np.ndarray] = []
    valid_positions: list[int] = []
    for row in range(table.num_rows):
        parts = split_stream(values[offsets[row] : offsets[row + 1]])
        if parts:
            segments.append(parts[0])
            valid_positions.append(row)

    splits = np.fromiter(
        (
            1 if split_for_puzzle(puzzle_id, val_ratio) == "val" else 0
            for puzzle_id in puzzle_ids
        ),
        dtype=np.int8,
        count=len(puzzle_ids),
    )
    labels = np.stack(
        [
            table.column(theme).to_numpy(zero_copy_only=False).astype(np.int8)
            for theme in themes
        ],
        axis=1,
    )
    return (
        segments,
        np.asarray(valid_positions, dtype=np.int64),
        splits,
        puzzle_ids,
        labels,
    )


def metadata_table(
    puzzle_ids: list[str],
    splits: np.ndarray,
    valid: np.ndarray,
    labels: np.ndarray,
    themes: list[str],
) -> pa.Table:
    data: dict[str, object] = {
        "puzzle_id": puzzle_ids,
        "split": splits,
        "valid": valid,
    }
    for index, theme in enumerate(themes):
        data[theme] = labels[:, index]
    return pa.table(data)


def main() -> int:
    args = parse_args()
    if args.limit is not None and args.limit <= 0:
        raise SystemExit("--limit must be positive")
    device = torch.device(
        args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    )
    data_dir = Path(args.data_dir)
    output_dir = Path(args.output_dir)
    if output_dir.exists():
        if not args.overwrite:
            raise SystemExit(f"{output_dir} exists; pass --overwrite to replace it")
        shutil.rmtree(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    paths = sorted(data_dir.rglob("*.parquet"))
    if not paths:
        raise SystemExit(f"no parquet shards found under {data_dir}")
    if args.max_shards is not None:
        paths = paths[: args.max_shards]
    shard_rows = [pq.ParquetFile(path).metadata.num_rows for path in paths]
    total_rows = int(sum(shard_rows))
    if args.limit is not None:
        total_rows = min(total_rows, args.limit)

    themes = theme_names(pq.read_schema(paths[0]))
    model = load_encoder(args.checkpoint, device)
    latent_dim = int(getattr(model.config, "latent_dim", model.config.d_model))

    embedding_path = output_dir / "critical_f16.npy"
    embeddings = np.lib.format.open_memmap(
        embedding_path,
        mode="w+",
        dtype=np.float16,
        shape=(total_rows, latent_dim),
    )
    metadata_path = output_dir / "metadata.parquet"
    writer: pq.ParquetWriter | None = None

    started = time.perf_counter()
    written = 0
    try:
        for path, rows in zip(paths, shard_rows):
            if written >= total_rows:
                break
            take = min(rows, total_rows - written)
            table = pq.read_table(path, columns=["puzzle_id", "packed", *themes])
            if take < table.num_rows:
                table = table.slice(0, take)

            segments, valid_positions, splits, puzzle_ids, labels = extract_segments(
                table, themes, args.val_ratio
            )
            valid_rows = np.zeros(take, dtype=np.int8)
            block = np.zeros((take, latent_dim), dtype=np.float16)
            if segments:
                vectors = embed_tokens(
                    model,
                    segments,
                    device,
                    batch_size=args.batch_size,
                    bf16=args.amp == "bf16" and device.type == "cuda",
                )
                block[valid_positions] = vectors.numpy().astype(np.float16, copy=False)
                valid_rows[valid_positions] = 1

            embeddings[written : written + take] = block
            table_meta = metadata_table(puzzle_ids, splits, valid_rows, labels, themes)
            if writer is None:
                writer = pq.ParquetWriter(
                    metadata_path,
                    table_meta.schema,
                    compression="zstd",
                )
            writer.write_table(table_meta)
            written += take
            elapsed = time.perf_counter() - started
            rate = written / elapsed if elapsed > 0 else 0.0
            print(
                f"{path.name}: {written}/{total_rows} rows "
                f"({rate:.0f} rows/s, {elapsed:.1f}s)",
                flush=True,
            )
    finally:
        if writer is not None:
            writer.close()

    embeddings.flush()
    del embeddings
    manifest = {
        "checkpoint": args.checkpoint,
        "data_dir": args.data_dir,
        "rows": written,
        "latent_dim": latent_dim,
        "dtype": "float16",
        "val_ratio": args.val_ratio,
        "themes": themes,
        "shards": [path.name for path in paths],
        "embedding_file": embedding_path.name,
        "metadata_file": metadata_path.name,
    }
    (output_dir / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    (output_dir / "themes.txt").write_text("\n".join(themes) + "\n")
    print(f"wrote {written} embeddings to {embedding_path}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
