"""Cluster critical-position embeddings and overlay theme prototypes.

Runs MiniBatchKMeans on the full critical-position pool, measures how well the
clusters align with the 73 theme labels, and projects a bounded sample to 2D
(PCA by default, UMAP when installed) with the prototypes marked.

    PYTHONPATH=. python3 scripts/analysis/cluster_and_overlay.py \
        --embeddings-dir data/models/theme_prototypes/embeddings \
        --prototypes-dir data/models/theme_prototypes/prototypes \
        --output-dir data/models/theme_prototypes/clusters
"""

from __future__ import annotations

import argparse
import csv
import json
import shutil
from pathlib import Path

import matplotlib
import matplotlib.colors

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pyarrow.parquet as pq
from sklearn.cluster import MiniBatchKMeans
from sklearn.decomposition import PCA
from sklearn.metrics import adjusted_rand_score, normalized_mutual_info_score

BROAD_THEMES = ("endgame", "middlegame", "opening")
TACTICAL_THEMES = (
    "fork",
    "pin",
    "skewer",
    "discoveredAttack",
    "sacrifice",
    "hangingPiece",
)
MATE_THEMES = (
    "mateIn1",
    "mateIn2",
    "mateIn3",
    "backRankMate",
    "smotheredMate",
    "anastasiaMate",
    "arabianMate",
    "hookMate",
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--embeddings-dir",
        default="data/models/theme_prototypes/embeddings",
    )
    parser.add_argument(
        "--prototypes-dir",
        default="data/models/theme_prototypes/prototypes",
    )
    parser.add_argument(
        "--output-dir",
        default="data/models/theme_prototypes/clusters",
    )
    parser.add_argument("--clusters", default="73,256")
    parser.add_argument("--batch-size", type=int, default=8192)
    parser.add_argument("--n-init", type=int, default=3)
    parser.add_argument("--passes", type=int, default=5)
    parser.add_argument("--plot-sample", type=int, default=200_000)
    parser.add_argument(
        "--projection",
        choices=("pca", "umap"),
        default="pca",
    )
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument(
        "--max-rows",
        type=int,
        default=None,
        help="Optional random subset for a smoke test",
    )
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args()


def parse_clusters(value: str) -> list[int]:
    values = sorted({int(item) for item in value.split(",") if item.strip()})
    if not values or any(item <= 0 for item in values):
        raise ValueError("--clusters must be a comma-separated list of positive ints")
    return values


def load_metadata(
    path: Path,
) -> tuple[list[str], np.ndarray, np.ndarray]:
    table = pq.read_table(path)
    themes = [
        name
        for name in table.schema.names
        if name not in ("puzzle_id", "split", "valid")
    ]
    valid = table.column("valid").to_numpy(zero_copy_only=False).astype(bool)
    labels = np.stack(
        [
            table.column(theme).to_numpy(zero_copy_only=False).astype(np.uint8)
            for theme in themes
        ],
        axis=1,
    )
    return themes, labels, valid


def load_mean_prototypes(
    prototypes_dir: Path,
    themes: list[str],
) -> np.ndarray:
    manifest = json.loads((prototypes_dir / "manifest.json").read_text())
    if list(manifest["themes"]) != themes:
        raise ValueError("prototype themes do not match the metadata themes")
    ks = [int(value) for value in manifest["ks"]]
    n_seeds = int(manifest["seeds"])
    k = max(ks)
    prototypes = []
    for seed in range(n_seeds):
        path = prototypes_dir / f"k{k}" / f"seed{seed}" / "prototypes_f16.npy"
        prototypes.append(np.load(path).astype(np.float32))
    mean = np.mean(prototypes, axis=0)
    norms = np.linalg.norm(mean, axis=1, keepdims=True)
    return mean / np.clip(norms, 1e-12, None)


def theme_frequencies(
    cluster_labels: np.ndarray,
    labels: np.ndarray,
    n_clusters: int,
) -> tuple[np.ndarray, np.ndarray]:
    counts = np.bincount(cluster_labels, minlength=n_clusters).astype(np.float64)
    frequencies = np.zeros((n_clusters, labels.shape[1]), dtype=np.float64)
    for theme_index in range(labels.shape[1]):
        frequencies[:, theme_index] = np.bincount(
            cluster_labels,
            weights=labels[:, theme_index],
            minlength=n_clusters,
        )
    frequencies /= np.clip(counts[:, None], 1.0, None)
    return counts, frequencies


def cluster_metrics(
    cluster_labels: np.ndarray,
    labels: np.ndarray,
    themes: list[str],
    prototypes: np.ndarray,
    model: MiniBatchKMeans,
    seed: int,
) -> dict[str, object]:
    n_clusters = int(model.n_clusters)
    counts, frequencies = theme_frequencies(cluster_labels, labels, n_clusters)
    total = float(counts.sum())
    dominance = frequencies.max(axis=1)
    purity = float((counts * dominance).sum() / total) if total else 0.0

    sample_size = min(100_000, cluster_labels.size)
    rng = np.random.default_rng(seed)
    sample = rng.choice(cluster_labels.size, size=sample_size, replace=False)
    nmi = []
    ari = []
    for theme_index in range(len(themes)):
        truth = labels[sample, theme_index]
        pred = cluster_labels[sample]
        nmi.append(float(normalized_mutual_info_score(truth, pred)))
        ari.append(float(adjusted_rand_score(truth, pred)))

    prototype_clusters = model.predict(prototypes)
    global_prevalence = labels.mean(axis=0)
    prototype_rows = []
    for theme_index, theme in enumerate(themes):
        cluster = int(prototype_clusters[theme_index])
        frequency = float(frequencies[cluster, theme_index])
        prevalence = float(global_prevalence[theme_index])
        prototype_rows.append(
            {
                "theme": theme,
                "cluster": cluster,
                "cluster_frequency": frequency,
                "global_prevalence": prevalence,
                "enrichment": frequency / prevalence if prevalence > 0 else 0.0,
            }
        )

    return {
        "n_clusters": n_clusters,
        "n_positions": int(total),
        "purity": purity,
        "nmi_mean": float(np.mean(nmi)),
        "ari_mean": float(np.mean(ari)),
        "cluster_counts": counts.astype(int).tolist(),
        "prototype_rows": prototype_rows,
        "frequencies": frequencies,
    }


def write_cluster_theme(
    path: Path,
    frequencies: np.ndarray,
    counts: np.ndarray,
    themes: list[str],
) -> None:
    with path.open("w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["cluster", "count", "top_theme", "top_frequency", *themes])
        for cluster in range(frequencies.shape[0]):
            row = frequencies[cluster]
            top = int(np.argmax(row))
            writer.writerow(
                [
                    cluster,
                    int(counts[cluster]),
                    themes[top],
                    float(row[top]),
                    *[float(value) for value in row],
                ]
            )


def project(
    embeddings: np.ndarray,
    sample_rows: np.ndarray,
    prototypes: np.ndarray,
    method: str,
    seed: int,
) -> tuple[np.ndarray, np.ndarray, str]:
    sample = np.asarray(embeddings[sample_rows], dtype=np.float32)
    used = method
    if method == "umap":
        try:
            import umap

            reducer = umap.UMAP(
                n_neighbors=15,
                min_dist=0.1,
                random_state=seed,
                metric="cosine",
            )
            coordinates = reducer.fit_transform(sample)
            prototype_coordinates = reducer.transform(prototypes)
            return coordinates, prototype_coordinates, used
        except ImportError:
            print("umap-learn not installed; falling back to PCA", flush=True)
            used = "pca"
    reducer = PCA(n_components=2, random_state=seed)
    coordinates = reducer.fit_transform(sample)
    prototype_coordinates = reducer.transform(prototypes)
    return coordinates, prototype_coordinates, used


def plot_projection(
    path: Path,
    coordinates: np.ndarray,
    labels: np.ndarray,
    sample_rows: np.ndarray,
    themes: list[str],
    prototype_coordinates: np.ndarray,
) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(18, 6))
    panels = (
        ("mate", ("mate",), axes[0]),
        ("tactical", TACTICAL_THEMES, axes[1]),
        ("broad phase", BROAD_THEMES, axes[2]),
    )
    theme_index = {theme: index for index, theme in enumerate(themes)}
    for title, group, axis in panels:
        group_indices = [theme_index[theme] for theme in group if theme in theme_index]
        if len(group_indices) == 1:
            values = labels[sample_rows, group_indices[0]]
            axis.scatter(
                coordinates[:, 0],
                coordinates[:, 1],
                c=np.where(values > 0, "#b35f2f", "#d9d9d9"),
                s=1,
                alpha=0.35,
                linewidths=0,
            )
        else:
            group_labels = labels[sample_rows][:, group_indices]
            dominant = np.full(sample_rows.size, -1, dtype=np.int64)
            for position in range(sample_rows.size):
                present = np.flatnonzero(group_labels[position])
                if present.size:
                    dominant[position] = group_indices[present[0]]
            colours = np.full(sample_rows.size, "#d9d9d9", dtype=object)
            palette = plt.get_cmap("tab10")
            for color_index, theme_id in enumerate(group_indices):
                colours[dominant == theme_id] = matplotlib.colors.to_hex(
                    palette(color_index % 10)
                )
            axis.scatter(
                coordinates[:, 0],
                coordinates[:, 1],
                c=colours,
                s=1,
                alpha=0.35,
                linewidths=0,
            )
            for color_index, theme_id in enumerate(group_indices):
                axis.scatter(
                    [],
                    [],
                    color=palette(color_index % 10),
                    label=themes[theme_id],
                )
            axis.legend(fontsize=6, markerscale=4, loc="best")
        for theme_id in group_indices:
            axis.scatter(
                prototype_coordinates[theme_id, 0],
                prototype_coordinates[theme_id, 1],
                marker="x",
                s=60,
                linewidths=1.5,
                color="black",
            )
            axis.annotate(
                themes[theme_id],
                prototype_coordinates[theme_id],
                fontsize=5,
                xytext=(3, 3),
                textcoords="offset points",
            )
        axis.set_title(title)
        axis.set_xticks([])
        axis.set_yticks([])
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main() -> int:
    args = parse_args()
    embeddings_dir = Path(args.embeddings_dir)
    prototypes_dir = Path(args.prototypes_dir)
    output_dir = Path(args.output_dir)
    if output_dir.exists():
        if not args.overwrite:
            raise SystemExit(f"{output_dir} exists; pass --overwrite to replace it")
        shutil.rmtree(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    themes, labels, valid = load_metadata(embeddings_dir / "metadata.parquet")
    prototypes = load_mean_prototypes(prototypes_dir, themes)
    embeddings = np.load(embeddings_dir / "critical_f16.npy", mmap_mode="r")
    pool_rows = np.flatnonzero(valid)
    if args.max_rows is not None:
        rng = np.random.default_rng(args.seed)
        pool_rows = np.sort(
            rng.choice(
                pool_rows,
                size=min(args.max_rows, pool_rows.size),
                replace=False,
            )
        )
    values = np.asarray(embeddings[pool_rows], dtype=np.float32)
    labels_pool = labels[pool_rows]
    print(f"clustering {values.shape[0]} positions", flush=True)

    clusters = parse_clusters(args.clusters)
    for n_clusters in clusters:
        max_iter = max(
            100,
            int(np.ceil(args.passes * values.shape[0] / args.batch_size)),
        )
        model = MiniBatchKMeans(
            n_clusters=n_clusters,
            batch_size=args.batch_size,
            n_init=args.n_init,
            max_iter=max_iter,
            random_state=args.seed,
        )
        cluster_labels = model.fit_predict(values).astype(np.int32)
        np.save(output_dir / f"clusters_k{n_clusters}.npy", cluster_labels)
        metrics = cluster_metrics(
            cluster_labels,
            labels_pool,
            themes,
            prototypes,
            model,
            args.seed,
        )
        frequencies = metrics.pop("frequencies")
        write_cluster_theme(
            output_dir / f"cluster_theme_k{n_clusters}.csv",
            frequencies,
            np.asarray(metrics["cluster_counts"]),
            themes,
        )
        (output_dir / f"cluster_metrics_k{n_clusters}.json").write_text(
            json.dumps(metrics, indent=2) + "\n"
        )
        print(
            f"k={n_clusters}: purity={metrics['purity']:.4f}, "
            f"NMI={metrics['nmi_mean']:.4f}, ARI={metrics['ari_mean']:.4f}",
            flush=True,
        )

    rng = np.random.default_rng(args.seed)
    plot_rows = np.sort(
        rng.choice(
            pool_rows.size,
            size=min(args.plot_sample, pool_rows.size),
            replace=False,
        )
    )
    sample_global_rows = pool_rows[plot_rows]
    coordinates, prototype_coordinates, used_projection = project(
        values,
        plot_rows,
        prototypes,
        args.projection,
        args.seed,
    )
    plot_projection(
        output_dir / f"projection_{used_projection}.png",
        coordinates,
        labels,
        sample_global_rows,
        themes,
        prototype_coordinates,
    )
    np.savez_compressed(
        output_dir / "projection.npz",
        coordinates=coordinates,
        sample_rows=sample_global_rows,
        prototype_coordinates=prototype_coordinates,
    )
    np.save(
        output_dir / "prototype_mean_f16.npy",
        prototypes.astype(np.float16),
    )
    print(f"wrote clusters and projection to {output_dir}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
