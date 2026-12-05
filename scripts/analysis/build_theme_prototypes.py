"""Build mean (or medoid) theme prototypes from critical-position embeddings.

For every theme, sample ``k`` train positives for each seed, average their
embeddings and L2-normalise the result. Outputs one prototype matrix per
``(k, seed)`` plus the sampled indices, which the evaluator uses to exclude
prototype members from neighbourhood queries.

    PYTHONPATH=. python3 scripts/analysis/build_theme_prototypes.py \
        --embeddings-dir data/models/theme_prototypes/embeddings \
        --output-dir data/models/theme_prototypes/prototypes
"""

from __future__ import annotations

import argparse
import csv
import json
import shutil
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq

from src.evaluation.prototype_nn import build_prototype, sample_theme_positives


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--embeddings-dir",
        default="data/models/theme_prototypes/embeddings",
    )
    parser.add_argument(
        "--output-dir",
        default="data/models/theme_prototypes/prototypes",
    )
    parser.add_argument("--ks", default="5,10,50,100,500")
    parser.add_argument("--seeds", type=int, default=5)
    parser.add_argument("--method", choices=("mean", "medoid"), default="mean")
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args()


def parse_ks(value: str) -> list[int]:
    ks = sorted({int(item) for item in value.split(",") if item.strip()})
    if not ks or any(k <= 0 for k in ks):
        raise ValueError("--ks must be a comma-separated list of positive ints")
    return ks


def load_metadata(path: Path) -> tuple[list[str], np.ndarray, np.ndarray]:
    table = pq.read_table(path)
    themes = [
        name
        for name in table.schema.names
        if name not in ("puzzle_id", "split", "valid")
    ]
    split = table.column("split").to_numpy(zero_copy_only=False).astype(np.int8)
    labels = np.stack(
        [
            table.column(theme).to_numpy(zero_copy_only=False).astype(np.uint8)
            for theme in themes
        ],
        axis=1,
    )
    return themes, split, labels


def main() -> int:
    args = parse_args()
    embeddings_dir = Path(args.embeddings_dir)
    output_dir = Path(args.output_dir)
    if output_dir.exists():
        if not args.overwrite:
            raise SystemExit(f"{output_dir} exists; pass --overwrite to replace it")
        shutil.rmtree(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    embeddings = np.load(embeddings_dir / "critical_f16.npy", mmap_mode="r")
    themes, split, labels = load_metadata(embeddings_dir / "metadata.parquet")
    if labels.shape[1] != len(themes):
        raise ValueError("metadata theme columns do not match the label matrix")
    if embeddings.shape[0] != labels.shape[0]:
        raise ValueError("embedding rows do not match metadata rows")

    train_rows = split == 0
    theme_positives = [
        np.flatnonzero(train_rows & (labels[:, index] == 1))
        for index in range(len(themes))
    ]
    empty = [
        themes[index] for index, rows in enumerate(theme_positives) if rows.size == 0
    ]
    if empty:
        raise ValueError(f"themes without train positives: {empty}")

    ks = parse_ks(args.ks)
    rows: list[dict[str, object]] = []
    for k in ks:
        for seed in range(args.seeds):
            run_dir = output_dir / f"k{k}" / f"seed{seed}"
            run_dir.mkdir(parents=True, exist_ok=True)
            prototypes = np.zeros((len(themes), embeddings.shape[1]), dtype=np.float16)
            sampled: dict[str, np.ndarray] = {}
            effective: dict[str, dict[str, int]] = {}
            for theme_index, theme in enumerate(themes):
                sample = sample_theme_positives(
                    theme_positives[theme_index],
                    k,
                    seed=seed * 1_000_003 + theme_index,
                )
                prototype = build_prototype(
                    embeddings, sample.indices, method=args.method
                )
                prototypes[theme_index] = prototype.astype(np.float16)
                sampled[theme] = sample.indices
                effective[theme] = {
                    "k_effective": sample.k_effective,
                    "total_available": sample.total_available,
                }
                rows.append(
                    {
                        "theme": theme,
                        "k": k,
                        "seed": seed,
                        "k_effective": sample.k_effective,
                        "total_available": sample.total_available,
                        "prototype_norm": float(np.linalg.norm(prototype)),
                    }
                )
            np.save(run_dir / "prototypes_f16.npy", prototypes)
            np.savez_compressed(run_dir / "sample_indices.npz", **sampled)
            (run_dir / "k_effective.json").write_text(
                json.dumps(effective, indent=2) + "\n"
            )
            print(f"built k={k} seed={seed} for {len(themes)} themes", flush=True)

    (output_dir / "themes.txt").write_text("\n".join(themes) + "\n")
    manifest = {
        "embeddings_dir": str(embeddings_dir),
        "rows": int(embeddings.shape[0]),
        "latent_dim": int(embeddings.shape[1]),
        "ks": ks,
        "seeds": args.seeds,
        "method": args.method,
        "themes": themes,
    }
    (output_dir / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    with (output_dir / "summary.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(f"wrote prototypes to {output_dir}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
