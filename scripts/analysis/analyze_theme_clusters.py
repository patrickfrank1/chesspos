"""Cluster critical-position embeddings and test whether clusters classify themes.

Discovery uses a theme-stratified sample; cluster prevalence is estimated on a
separate natural-prevalence train sample and scored on the natural-prevalence
validation split. This keeps the cluster fit label-free while giving an honest
answer to "can the clusters classify the 73 themes?".

Example:

    PYTHONPATH=. python3 scripts/analysis/analyze_theme_clusters.py \
        --embeddings-dir data/models/theme_prototypes/embeddings \
        --output-dir data/eval/s20m_downstream/puzzles
"""

from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.cluster import HDBSCAN, MiniBatchKMeans
from sklearn.decomposition import PCA
from sklearn.metrics import (
    adjusted_mutual_info_score,
    adjusted_rand_score,
    average_precision_score,
    roc_auc_score,
)
from sklearn.neighbors import NearestNeighbors

SELECTED_THEMES = (
    "masterVsMaster",
    "superGM",
    "equality",
    "sacrifice",
    "opening",
    "pawnEndgame",
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--embeddings-dir", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--discovery-size", type=int, default=200000)
    parser.add_argument("--positives-per-theme", type=int, default=2000)
    parser.add_argument("--profile-size", type=int, default=200000)
    parser.add_argument("--eval-size", type=int, default=None)
    parser.add_argument("--pca-components", type=int, default=50)
    parser.add_argument("--min-cluster-size", type=int, default=300)
    parser.add_argument("--min-samples", type=int, default=30)
    parser.add_argument(
        "--hdbscan-sample",
        type=int,
        default=50000,
        help="Maximum discovery points used to fit HDBSCAN",
    )
    parser.add_argument("--kmeans-clusters", default="73,256")
    parser.add_argument("--umap-sample", type=int, default=100000)
    parser.add_argument("--umap-neighbors", type=int, default=30)
    parser.add_argument("--umap-min-dist", type=float, default=0.05)
    parser.add_argument("--umap-epochs", type=int, default=200)
    parser.add_argument("--seed", type=int, default=17)
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args()


def _jsonable(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(key): _jsonable(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(item) for item in value]
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    return value


def _stratified_discovery(
    train_rows: np.ndarray,
    labels: np.ndarray,
    size: int,
    positives_per_theme: int,
    rng: np.random.Generator,
) -> np.ndarray:
    chosen: set[int] = set()
    for theme in range(labels.shape[1]):
        positives = train_rows[labels[train_rows, theme] == 1]
        if positives.size == 0:
            continue
        take = min(positives_per_theme, positives.size)
        chosen.update(rng.choice(positives, size=take, replace=False).tolist())
    chosen_array = np.fromiter(chosen, dtype=np.int64)
    remaining = size - chosen_array.size
    if remaining > 0:
        pool = np.setdiff1d(train_rows, chosen_array, assume_unique=True)
        if pool.size:
            extra = rng.choice(pool, size=min(remaining, pool.size), replace=False)
            chosen_array = np.concatenate([chosen_array, extra])
    if chosen_array.size > size:
        chosen_array = rng.choice(chosen_array, size=size, replace=False)
    return np.sort(chosen_array.astype(np.int64))


def _assign_to_centroids(
    centroids: np.ndarray,
    values: np.ndarray,
) -> np.ndarray:
    neighbours = NearestNeighbors(n_neighbors=1, metric="euclidean").fit(centroids)
    _, indices = neighbours.kneighbors(values)
    return indices[:, 0].astype(np.int32)


def _cluster_centroids(
    values: np.ndarray, clusters: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    ids = sorted(int(value) for value in set(clusters.tolist()) if value >= 0)
    centroids = np.stack([values[clusters == cluster].mean(axis=0) for cluster in ids])
    return centroids, np.asarray(ids, dtype=np.int32)


def _theme_metrics(
    scores: np.ndarray,
    labels: np.ndarray,
    themes: list[str],
    prefix: str = "",
) -> pd.DataFrame:
    rows = []
    for index, theme in enumerate(themes):
        truth = labels[:, index]
        positives = int(truth.sum())
        if positives == 0 or positives == truth.size:
            rows.append(
                {
                    "theme": theme,
                    "positives": positives,
                    "prevalence": positives / max(1, truth.size),
                    f"{prefix}auroc": float("nan"),
                    f"{prefix}pr_auc": float("nan"),
                }
            )
            continue
        rows.append(
            {
                "theme": theme,
                "positives": positives,
                "prevalence": positives / truth.size,
                f"{prefix}auroc": float(roc_auc_score(truth, scores[:, index])),
                f"{prefix}pr_auc": float(
                    average_precision_score(truth, scores[:, index])
                ),
            }
        )
    frame = pd.DataFrame(rows)
    frame[f"{prefix}pr_lift"] = frame[f"{prefix}pr_auc"] / frame["prevalence"]
    return frame


def _cluster_profiles(
    assignment: np.ndarray,
    labels: np.ndarray,
    n_clusters: int,
) -> np.ndarray:
    prevalence = np.zeros((n_clusters, labels.shape[1]), dtype=np.float64)
    for cluster in range(n_clusters):
        mask = assignment == cluster
        if not mask.any():
            continue
        prevalence[cluster] = labels[mask].mean(axis=0)
    return prevalence


def _cluster_table(
    assignment: np.ndarray,
    labels: np.ndarray,
    themes: list[str],
) -> pd.DataFrame:
    rows = []
    global_prevalence = labels.mean(axis=0)
    for cluster in sorted(set(assignment.tolist())):
        mask = assignment == cluster
        if not mask.any():
            continue
        prevalence = labels[mask].mean(axis=0)
        lift = prevalence / np.maximum(1e-12, global_prevalence)
        order = np.argsort(-prevalence)[:5]
        top = "; ".join(
            f"{themes[index]}={prevalence[index]:.3f} (x{lift[index]:.1f})"
            for index in order
        )
        rows.append(
            {
                "cluster": int(cluster),
                "count": int(mask.sum()),
                "max_prevalence": float(prevalence.max()),
                "top_themes": top,
            }
        )
    return pd.DataFrame(rows)


def _project_umap(
    values: np.ndarray,
    neighbours: int,
    min_dist: float,
    seed: int,
    epochs: int,
) -> np.ndarray:
    import umap

    reducer = umap.UMAP(
        n_components=2,
        n_neighbors=neighbours,
        min_dist=min_dist,
        metric="euclidean",
        random_state=seed,
        n_jobs=1,
        n_epochs=epochs,
        compatibility_layout=True,
    )
    return reducer.fit_transform(values)


def _scatter_categorical(
    path: Path,
    coordinates: np.ndarray,
    colours: np.ndarray,
    title: str,
) -> None:
    fig, axis = plt.subplots(figsize=(9, 7))
    codes, uniques = pd.factorize(pd.Series(colours))
    scatter = axis.scatter(
        coordinates[:, 0],
        coordinates[:, 1],
        c=codes,
        s=2,
        cmap="tab20",
        alpha=0.6,
        linewidths=0,
    )
    handles, _ = scatter.legend_elements(num=min(20, len(uniques)))
    axis.legend(
        handles,
        [str(value) for value in uniques[: len(handles)]],
        markerscale=4,
        fontsize=7,
        loc="best",
        frameon=False,
    )
    axis.set_title(title)
    axis.set_xticks([])
    axis.set_yticks([])
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)


def main() -> int:
    args = parse_args()
    embeddings_dir = Path(args.embeddings_dir)
    output_dir = Path(args.output_dir)
    if output_dir.exists():
        if not args.overwrite:
            raise SystemExit(f"{output_dir} exists; pass --overwrite to replace it")
        shutil.rmtree(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    plots = output_dir / "plots"
    plots.mkdir()

    manifest = json.loads((embeddings_dir / "manifest.json").read_text())
    themes = list(manifest["themes"])
    values = np.load(
        embeddings_dir / manifest.get("embedding_file", "critical_f16.npy"),
        mmap_mode="r",
    )
    metadata = pd.read_parquet(
        embeddings_dir / manifest.get("metadata_file", "metadata.parquet")
    )
    valid = metadata["valid"].to_numpy() == 1
    split = metadata["split"].to_numpy()
    labels = metadata[themes].to_numpy(dtype=np.int8)
    rng = np.random.default_rng(args.seed)

    train_rows = np.flatnonzero(valid & (split == 0))
    val_rows = np.flatnonzero(valid & (split == 1))
    print(
        f"train={train_rows.size} val={val_rows.size} themes={len(themes)}",
        flush=True,
    )

    discovery = _stratified_discovery(
        train_rows,
        labels,
        args.discovery_size,
        args.positives_per_theme,
        rng,
    )
    discovery_mask = np.ones(valid.size, dtype=bool)
    discovery_mask[discovery] = False
    profile_pool = train_rows[discovery_mask[train_rows]]
    profile = rng.choice(
        profile_pool,
        size=min(args.profile_size, profile_pool.size),
        replace=False,
    )
    eval_rows = val_rows
    if args.eval_size is not None and eval_rows.size > args.eval_size:
        eval_rows = rng.choice(eval_rows, size=args.eval_size, replace=False)
    print(
        f"discovery={discovery.size} profile={profile.size} eval={eval_rows.size}",
        flush=True,
    )

    discovery_values = np.asarray(values[discovery], dtype=np.float32)
    profile_values = np.asarray(values[profile], dtype=np.float32)
    eval_values = np.asarray(values[eval_rows], dtype=np.float32)
    discovery_labels = labels[discovery]
    profile_labels = labels[profile]
    eval_labels = labels[eval_rows]

    pca = PCA(
        n_components=min(args.pca_components, discovery_values.shape[1]),
        random_state=args.seed,
    )
    discovery_reduced = pca.fit_transform(discovery_values)
    profile_reduced = pca.transform(profile_values)
    eval_reduced = pca.transform(eval_values)
    print(
        f"PCA: {args.pca_components} comps explain "
        f"{pca.explained_variance_ratio_.sum():.3f}",
        flush=True,
    )

    hdbscan_rows = np.arange(discovery.size)
    if hdbscan_rows.size > args.hdbscan_sample:
        hdbscan_rows = np.sort(
            rng.choice(hdbscan_rows, size=args.hdbscan_sample, replace=False)
        )
    hdbscan = HDBSCAN(
        min_cluster_size=args.min_cluster_size,
        min_samples=args.min_samples,
        cluster_selection_method="eom",
    )
    sample_clusters = hdbscan.fit_predict(discovery_reduced[hdbscan_rows]).astype(
        np.int32
    )
    ids = sorted(int(value) for value in set(sample_clusters.tolist()) if value >= 0)
    noise_fraction = float((sample_clusters == -1).mean())
    if ids:
        centroids, centroid_ids = _cluster_centroids(
            discovery_reduced[hdbscan_rows], sample_clusters
        )
        hdbscan_labels = centroid_ids[
            _assign_to_centroids(centroids, discovery_reduced)
        ]
        hdbscan_profile = centroid_ids[_assign_to_centroids(centroids, profile_reduced)]
        hdbscan_eval = centroid_ids[_assign_to_centroids(centroids, eval_reduced)]
    else:
        hdbscan_labels = np.full(discovery.size, -1, dtype=np.int32)
        hdbscan_profile = np.full(profile.size, -1, dtype=np.int32)
        hdbscan_eval = np.full(eval_rows.size, -1, dtype=np.int32)
    print(
        f"HDBSCAN: {len(ids)} clusters, noise={noise_fraction:.3f} "
        f"(fit on {hdbscan_rows.size} points)",
        flush=True,
    )

    results: dict[str, Any] = {
        "discovery_size": int(discovery.size),
        "profile_size": int(profile.size),
        "eval_size": int(eval_rows.size),
        "pca_explained": float(pca.explained_variance_ratio_.sum()),
        "hdbscan": {
            "clusters": len(ids),
            "noise_fraction": noise_fraction,
        },
        "kmeans": {},
    }
    if ids:
        hdbscan_prevalence = _cluster_prevalence(
            hdbscan_profile, profile_labels, centroid_ids.max() + 1
        )
        hdbscan_scores = hdbscan_prevalence[hdbscan_eval]
        hdbscan_metrics = _theme_metrics(
            hdbscan_scores, eval_labels, themes, "hdbscan_"
        )
        hdbscan_metrics.to_csv(output_dir / "theme_metrics_hdbscan.csv", index=False)
        _cluster_table(hdbscan_labels, discovery_labels, themes).to_csv(
            output_dir / "clusters_hdbscan.csv", index=False
        )
        results["hdbscan"].update(_summarise(hdbscan_metrics, "hdbscan_"))
        results["hdbscan"]["theme_nmi"] = _theme_nmi(
            hdbscan_labels, discovery_labels, themes
        )
        results["hdbscan"]["theme_ari"] = _theme_ari(
            hdbscan_labels, discovery_labels, themes
        )
        print(
            f"HDBSCAN macro AUROC={results['hdbscan']['macro_auroc']:.4f} "
            f"macro PR-AUC={results['hdbscan']['macro_pr_auc']:.4f}",
            flush=True,
        )
    else:
        results["hdbscan"]["note"] = "no density clusters; every sample point is noise"

    for n_clusters in [int(value) for value in args.kmeans_clusters.split(",")]:
        model = MiniBatchKMeans(
            n_clusters=n_clusters,
            batch_size=8192,
            n_init=3,
            max_iter=max(100, int(np.ceil(5 * discovery.size / 8192))),
            random_state=args.seed,
        )
        kmeans_labels = model.fit_predict(discovery_reduced).astype(np.int32)
        profile_assignment = model.predict(profile_reduced).astype(np.int32)
        eval_assignment = model.predict(eval_reduced).astype(np.int32)
        prevalence = _cluster_prevalence(profile_assignment, profile_labels, n_clusters)
        scores = prevalence[eval_assignment]
        metrics = _theme_metrics(scores, eval_labels, themes, "kmeans_")
        metrics.to_csv(
            output_dir / f"theme_metrics_kmeans{n_clusters}.csv", index=False
        )
        _cluster_table(kmeans_labels, discovery_labels, themes).to_csv(
            output_dir / f"clusters_kmeans{n_clusters}.csv", index=False
        )
        summary = _summarise(metrics, "kmeans_")
        summary["theme_nmi"] = _theme_nmi(kmeans_labels, discovery_labels, themes)
        summary["theme_ari"] = _theme_ari(kmeans_labels, discovery_labels, themes)
        results["kmeans"][str(n_clusters)] = summary
        print(
            f"KMeans k={n_clusters}: macro AUROC="
            f"{summary['macro_auroc']:.4f} macro PR-AUC="
            f"{summary['macro_pr_auc']:.4f}",
            flush=True,
        )

    sample_size = min(args.umap_sample, discovery.size)
    sample = rng.choice(discovery.size, size=sample_size, replace=False)
    umap_coords = _project_umap(
        discovery_reduced[sample],
        args.umap_neighbors,
        args.umap_min_dist,
        args.seed,
        args.umap_epochs,
    )
    dominant = [themes[int(np.argmax(row))] for row in discovery_labels[sample]]
    _scatter_categorical(
        plots / "umap_clusters.png",
        umap_coords,
        hdbscan_labels[sample],
        "UMAP · HDBSCAN clusters",
    )
    _scatter_categorical(
        plots / "umap_dominant_theme.png",
        umap_coords,
        dominant,
        "UMAP · dominant theme",
    )
    for theme in SELECTED_THEMES:
        if theme not in themes:
            continue
        index = themes.index(theme)
        colours = np.where(discovery_labels[sample, index] == 1, theme, "other")
        _scatter_categorical(
            plots / f"umap_{theme}.png",
            umap_coords,
            colours,
            f"UMAP · {theme}",
        )
    points = pd.DataFrame(
        {
            "row": discovery[sample],
            "umap0": umap_coords[:, 0],
            "umap1": umap_coords[:, 1],
            "cluster": hdbscan_labels[sample],
            "dominant": dominant,
        }
    )
    points.to_parquet(output_dir / "umap_points.parquet", index=False)

    (output_dir / "metrics.json").write_text(
        json.dumps(_jsonable(results), indent=2) + "\n"
    )
    print(json.dumps(_jsonable(results), indent=2), flush=True)
    return 0


def _cluster_prevalence(
    assignment: np.ndarray,
    labels: np.ndarray,
    n_clusters: int,
) -> np.ndarray:
    prevalence = np.zeros((n_clusters, labels.shape[1]), dtype=np.float64)
    counts = np.bincount(assignment, minlength=n_clusters)
    for cluster in range(n_clusters):
        if counts[cluster] == 0:
            continue
        prevalence[cluster] = labels[assignment == cluster].mean(axis=0)
    return prevalence


def _summarise(frame: pd.DataFrame, prefix: str) -> dict[str, float]:
    auroc = frame[f"{prefix}auroc"].dropna()
    pr_auc = frame[f"{prefix}pr_auc"].dropna()
    lift = frame[f"{prefix}pr_lift"].replace([np.inf, -np.inf], np.nan).dropna()
    return {
        "macro_auroc": float(auroc.mean()),
        "median_auroc": float(auroc.median()),
        "macro_pr_auc": float(pr_auc.mean()),
        "median_pr_auc": float(pr_auc.median()),
        "macro_pr_lift": float(lift.mean()),
        "median_pr_lift": float(lift.median()),
        "themes_scored": int(auroc.size),
    }


def _theme_nmi(
    clusters: np.ndarray,
    labels: np.ndarray,
    themes: list[str],
) -> dict[str, float]:
    mask = clusters >= 0
    values = {}
    for index, theme in enumerate(themes):
        truth = labels[mask, index]
        if truth.size == 0 or truth.min() == truth.max():
            continue
        values[theme] = float(adjusted_mutual_info_score(clusters[mask], truth))
    return values


def _theme_ari(
    clusters: np.ndarray,
    labels: np.ndarray,
    themes: list[str],
) -> dict[str, float]:
    mask = clusters >= 0
    values = {}
    for index, theme in enumerate(themes):
        truth = labels[mask, index]
        if truth.size == 0 or truth.min() == truth.max():
            continue
        values[theme] = float(adjusted_rand_score(clusters[mask], truth))
    return values


if __name__ == "__main__":
    raise SystemExit(main())
