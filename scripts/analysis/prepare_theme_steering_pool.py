"""Prepare the sampled supervised-theme embedding pool for steering vectors.

Selects up to ``--cap`` positive puzzles per Lichess theme from the processed
puzzle corpus (plus a shared diverse negative pool), encodes both the full
sequence and the second packed position (``packed[1]``) with the chosen 64-d
checkpoint, and caches the result for ``build_steering_vectors.py``.

The selection is deterministic and resumable via memory-mapped output arrays.

    PYTHONPATH=.:scripts/analysis uv run python \
        scripts/analysis/prepare_theme_steering_pool.py \
        --max-puzzles 20000 --cap 2500 --negative-pool 5000 \
        --output data/eval/steering_vectors/theme_pool.npz
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
import torch

from src.app.embedding_interpolation.backend import CheckpointInterpolationBackend
from src.dataset.puzzle_variants import split_for_puzzle, split_stream
from src.search.embed_batch import collate_windows

DEFAULT_DATA_DIR = Path("data/processed/puzzles")
DEFAULT_CHECKPOINT = "data/models/foundation_64d_allmotifs/best_step16000.pt"
DEFAULT_OUTPUT = Path("data/eval/steering_vectors/theme_pool.npz")
DEFAULT_REUSE_CACHE = Path("data/eval/theme_sequence_ablation/embeddings.npz")
META_COLUMNS = {"puzzle_id", "previous_position", "packed", "n_positions", "rating"}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", default=str(DEFAULT_DATA_DIR))
    parser.add_argument("--checkpoint", default=DEFAULT_CHECKPOINT)
    parser.add_argument("--output", default=str(DEFAULT_OUTPUT))
    parser.add_argument("--shards", type=int, default=62)
    parser.add_argument("--cap", type=int, default=2500)
    parser.add_argument("--negative-pool", type=int, default=5000)
    parser.add_argument(
        "--max-puzzles",
        type=int,
        default=0,
        help="Optional cap on selected unique puzzles (0 = full target)",
    )
    parser.add_argument("--reuse-cache", default=str(DEFAULT_REUSE_CACHE))
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--seed", type=int, default=17)
    parser.add_argument("--device", default=None)
    return parser.parse_args()


def _load_labels(
    paths: list[Path],
) -> tuple[list[str], np.ndarray, np.ndarray]:
    themes = [
        name for name in pq.read_schema(paths[0]).names if name not in META_COLUMNS
    ]
    mats = []
    offsets = [0]
    for path in paths:
        table = pq.read_table(path, columns=themes)
        matrix = np.stack(
            [table.column(theme).to_numpy(zero_copy_only=False) for theme in themes],
            axis=1,
        ).astype(np.uint8)
        mats.append(matrix)
        offsets.append(offsets[-1] + matrix.shape[0])
    return themes, np.concatenate(mats, axis=0), np.asarray(offsets, dtype=np.int64)


def _select_rows(
    labels: np.ndarray,
    themes: list[str],
    *,
    cap: int,
    negative_pool: int,
    max_puzzles: int,
    rng: np.random.Generator,
) -> np.ndarray:
    total_rows = labels.shape[0]
    counts = labels.sum(axis=0, dtype=np.int64)
    targets = np.minimum(int(cap), counts)
    if max_puzzles > 0:
        quotas = np.zeros(len(themes), dtype=np.int64)
        remaining = int(max_puzzles)
        active = set(range(len(themes)))
        while remaining > 0 and active:
            share = max(1, remaining // len(active))
            progressed = False
            for theme_index in sorted(active):
                room = int(targets[theme_index] - quotas[theme_index])
                add = min(room, share, remaining)
                if add > 0:
                    quotas[theme_index] += add
                    remaining -= add
                    progressed = True
                if remaining <= 0:
                    break
            active = {index for index in active if quotas[index] < targets[index]}
            if not progressed:
                break
    else:
        quotas = targets
    selected = np.zeros(total_rows, dtype=bool)
    for theme_index in np.argsort(counts):
        need = int(quotas[theme_index])
        if need <= 0:
            continue
        positive = np.flatnonzero((labels[:, theme_index] == 1) & (~selected))
        if positive.size == 0:
            continue
        if positive.size <= need:
            chosen = positive
        else:
            chosen = rng.choice(positive, size=need, replace=False)
        selected[chosen] = True
    if negative_pool > 0:
        available = np.flatnonzero(~selected)
        take = min(int(negative_pool), available.size)
        if take > 0:
            chosen = rng.choice(available, size=take, replace=False)
            selected[chosen] = True
    return np.flatnonzero(selected)


def _write_meta(
    path: Path,
    *,
    labels: np.ndarray,
    splits: np.ndarray,
    puzzle_ids: np.ndarray,
    themes: list[str],
) -> None:
    np.savez_compressed(
        path,
        labels=labels,
        splits=splits,
        puzzle_ids=puzzle_ids,
        themes=np.asarray(themes),
    )


def main() -> int:
    args = parse_args()
    started = time.perf_counter()
    data_dir = Path(args.data_dir)
    paths = sorted(data_dir.glob("*.parquet"))[: args.shards]
    themes, all_labels, offsets = _load_labels(paths)
    print(
        f"loaded {len(paths)} shards, {all_labels.shape[0]} puzzles, "
        f"{len(themes)} themes ({time.perf_counter() - started:.1f}s)",
        flush=True,
    )
    rng = np.random.default_rng(args.seed)
    selected = _select_rows(
        all_labels,
        themes,
        cap=args.cap,
        negative_pool=args.negative_pool,
        max_puzzles=args.max_puzzles,
        rng=rng,
    )
    print(
        f"selected {selected.size} unique puzzles "
        f"({time.perf_counter() - started:.1f}s)",
        flush=True,
    )
    labels = all_labels[selected]
    shard_of = np.searchsorted(offsets[1:], selected, side="right")
    local_rows = {
        int(shard): selected[(shard_of == shard) & (selected >= offsets[shard])]
        - offsets[shard]
        for shard in range(len(paths))
    }
    # selected rows are already in global ascending order
    del shard_of
    sequences: list[list[np.ndarray] | None] = [None] * selected.size
    puzzle_ids: list[str] = [""] * selected.size
    cursor = 0
    for shard_index, path in enumerate(paths):
        local = local_rows[shard_index]
        if local.size == 0:
            continue
        table = pq.read_table(path, columns=["puzzle_id", "packed"])
        packed = table.column("packed")
        ids = table.column("puzzle_id").to_pylist()
        for local_row in local.tolist():
            parts = split_stream(np.asarray(packed[local_row].as_py(), dtype=np.int16))
            if len(parts) >= 2:
                sequences[cursor] = parts[:30]
                puzzle_ids[cursor] = str(ids[local_row])
            cursor += 1
    keep = np.asarray([seq is not None for seq in sequences], dtype=bool)
    if not keep.all():
        labels = labels[keep]
        sequences = [seq for seq in sequences if seq is not None]
        puzzle_ids = np.asarray([puzzle_ids[i] for i in np.flatnonzero(keep)])
    else:
        puzzle_ids = np.asarray(puzzle_ids)
    n_rows = len(sequences)
    splits = np.fromiter(
        (
            1 if split_for_puzzle(puzzle_id, 0.2) == "val" else 0
            for puzzle_id in puzzle_ids
        ),
        dtype=np.int8,
        count=n_rows,
    )
    print(
        f"loaded {n_rows} sequences ({time.perf_counter() - started:.1f}s)",
        flush=True,
    )

    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    stem = output.with_suffix("")
    whole_path = Path(str(stem) + "_whole_f32.npy")
    second_path = Path(str(stem) + "_second_f32.npy")
    second_done_path = Path(str(stem) + "_second_done.npy")
    meta_path = Path(str(stem) + "_meta.npz")
    done_path = Path(str(stem) + "_done.npy")

    reuse: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    if args.reuse_cache and Path(args.reuse_cache).exists():
        cache = np.load(args.reuse_cache, allow_pickle=True)
        for idx, puzzle_id in enumerate(cache["puzzle_ids"].tolist()):
            reuse[str(puzzle_id)] = (
                np.asarray(cache["raw_whole"][idx], dtype=np.float32),
                np.asarray(cache["raw_second"][idx], dtype=np.float32),
            )

    if (
        whole_path.exists()
        and second_path.exists()
        and meta_path.exists()
        and done_path.exists()
        and np.load(done_path).shape == (n_rows,)
    ):
        raw_whole = np.load(whole_path, mmap_mode="r+")
        raw_second = np.load(second_path, mmap_mode="r+")
        done = np.load(done_path)
        if second_done_path.exists():
            second_done = np.load(second_done_path)
            if second_done.shape != (n_rows,):
                second_done = np.zeros(n_rows, dtype=bool)
        else:
            norms = np.linalg.norm(np.asarray(raw_second), axis=1)
            second_done = norms > 0.0
        print(f"resuming {output} ({int(done.sum())}/{n_rows} done)", flush=True)
    else:
        raw_whole = np.lib.format.open_memmap(
            whole_path, mode="w+", dtype=np.float32, shape=(n_rows, 64)
        )
        raw_second = np.lib.format.open_memmap(
            second_path, mode="w+", dtype=np.float32, shape=(n_rows, 64)
        )
        done = np.zeros(n_rows, dtype=bool)
        second_done = np.zeros(n_rows, dtype=bool)
        _write_meta(
            meta_path,
            labels=labels,
            splits=splits,
            puzzle_ids=puzzle_ids,
            themes=themes,
        )
        np.save(done_path, done)
        np.save(second_done_path, second_done)

    todo_indices: list[int] = []
    for index, puzzle_id in enumerate(puzzle_ids):
        if done[index]:
            continue
        cached = reuse.get(str(puzzle_id))
        if cached is not None:
            raw_whole[index] = cached[0]
            raw_second[index] = cached[1]
            done[index] = True
            second_done[index] = True
        else:
            todo_indices.append(index)
    np.save(done_path, done)
    np.save(second_done_path, second_done)
    whole_mem = raw_whole
    second_mem = raw_second
    print(
        f"reused {n_rows - len(todo_indices)} cached rows; embedding "
        f"{len(todo_indices)} new puzzles",
        flush=True,
    )
    backend = CheckpointInterpolationBackend(args.checkpoint, device=args.device)
    backend.model.eval()
    # Embed any missing second positions.
    missing_second = [index for index in todo_indices if not second_done[index]]
    for start in range(0, len(missing_second), 256):
        batch_indices = missing_second[start : start + 256]
        segments = [sequences[index][1] for index in batch_indices]
        vectors = backend.encode_raw(segments)
        for offset, index in enumerate(batch_indices):
            second_mem[index] = vectors[offset]
            second_done[index] = True
        np.save(second_done_path, second_done)
    print(
        f"embedded second positions ({time.perf_counter() - started:.1f}s)",
        flush=True,
    )
    # Embed whole sequences sorted by length.
    order = sorted(todo_indices, key=lambda index: len(sequences[index]))
    batch_size = args.batch_size
    with torch.inference_mode():
        for start in range(0, len(order), batch_size):
            batch_indices = order[start : start + batch_size]
            batch_sequences = [sequences[index] for index in batch_indices]
            batch = collate_windows(batch_sequences)
            tokens = batch["tokens"].to(backend.device)
            segment_ids = batch["segment_ids"].to(backend.device)
            padding_mask = batch["padding_mask"].to(backend.device)
            latent = backend.model.encode_latent(tokens, segment_ids, padding_mask)
            values = latent.float().cpu().numpy()
            for offset, index in enumerate(batch_indices):
                whole_mem[index] = values[offset]
                done[index] = True
            if (start // batch_size + 1) % 10 == 0:
                print(
                    f"embedded sequences {start + len(batch_indices)}/"
                    f"{len(order)} ({time.perf_counter() - started:.1f}s)",
                    flush=True,
                )
            if (start // batch_size + 1) % 20 == 0:
                np.save(done_path, done)
    np.save(done_path, done)
    whole_mem.flush()
    second_mem.flush()
    np.savez_compressed(
        output,
        raw_whole=np.asarray(whole_mem),
        raw_second=np.asarray(second_mem),
        labels=labels,
        splits=splits,
        puzzle_ids=puzzle_ids,
        themes=np.asarray(themes),
    )
    manifest = {
        "puzzles": int(n_rows),
        "themes": len(themes),
        "cap": int(args.cap),
        "negative_pool": int(args.negative_pool),
        "max_puzzles": int(args.max_puzzles),
        "seed": int(args.seed),
        "checkpoint": args.checkpoint,
        "elapsed_seconds": round(time.perf_counter() - started, 1),
    }
    output.with_suffix(".manifest.json").write_text(
        json.dumps(manifest, indent=2) + "\n", encoding="utf-8"
    )
    print(
        f"wrote {output} ({n_rows} puzzles) in {time.perf_counter() - started:.1f}s",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
