"""Analyse the geometry of a game-shard embedding sample.

Runs PCA, UMAP and HDBSCAN, then measures how strongly the space groups
positions by game, opening signature, phase, and other derived structure.

Example:

    PYTHONPATH=. python3 scripts/analysis/analyze_game_embeddings.py \
        --embeddings-dir data/eval/s20m_downstream/games_2023-01 \
        --output-dir data/eval/s20m_downstream/games_2023-01/analysis
"""

from __future__ import annotations

import argparse
import json
import shutil
from collections import Counter
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.cluster import HDBSCAN
from sklearn.decomposition import PCA
from sklearn.metrics import (
    adjusted_mutual_info_score,
    adjusted_rand_score,
    silhouette_score,
)
from sklearn.neighbors import NearestNeighbors


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--embeddings-dir", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--pca-components", type=int, default=50)
    parser.add_argument("--min-cluster-size", type=int, default=200)
    parser.add_argument("--min-samples", type=int, default=20)
    parser.add_argument(
        "--hdbscan-sample",
        type=int,
        default=20000,
        help="Maximum points used to fit HDBSCAN; all points are assigned to centroids",
    )
    parser.add_argument("--umap-neighbors", type=int, default=30)
    parser.add_argument("--umap-min-dist", type=float, default=0.05)
    parser.add_argument(
        "--umap-sample",
        type=int,
        default=30000,
        help="Maximum points used for the 2-D UMAP projection",
    )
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


def _same_label_knn(
    values: np.ndarray,
    labels: np.ndarray,
    ks: tuple[int, ...],
) -> dict[str, float]:
    n = values.shape[0]
    if n < 3:
        return {f"k{k}": float("nan") for k in ks}
    nn = NearestNeighbors(n_neighbors=min(max(ks) + 1, n), metric="cosine").fit(values)
    _, indices = nn.kneighbors(values)
    indices = indices[:, 1:]
    labels = np.asarray(labels)
    counts = Counter(labels.tolist())
    chance = np.array(
        [(counts[label] - 1) / max(1, n - 1) for label in labels], dtype=np.float64
    )
    result: dict[str, float] = {}
    for k in ks:
        width = min(k, indices.shape[1])
        same = labels[indices[:, :width]] == labels[:, None]
        result[f"k{k}"] = float(same.mean())
    result["chance"] = float(chance.mean())
    return result


def _cluster_summary(
    frame: pd.DataFrame,
    values: np.ndarray,
    labels: np.ndarray,
) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    for cluster in sorted(set(labels.tolist())):
        if cluster == -1:
            continue
        mask = labels == cluster
        block = frame[mask]
        block_values = values[mask]
        centroid = block_values.mean(axis=0)
        centroid /= max(1e-12, np.linalg.norm(centroid))
        medoid_index = int(np.argmax(block_values @ centroid))
        top_openings = block["opening"].value_counts().head(3)
        rows.append(
            {
                "cluster": int(cluster),
                "count": int(mask.sum()),
                "median_ply": float(block["ply"].median()),
                "opening_share": float((block["phase"] == "opening").mean()),
                "middlegame_share": float((block["phase"] == "middlegame").mean()),
                "endgame_share": float((block["phase"] == "endgame").mean()),
                "mean_material": float(block["material"].mean()),
                "mean_pieces": float(block["pieces"].mean()),
                "white_win_share": float((block["result"] == 0).mean()),
                "draw_share": float((block["result"] == 2).mean()),
                "black_win_share": float((block["result"] == 1).mean()),
                "mean_elo": float(
                    (block["white_elo"].astype(float) + block["black_elo"]).mean() / 2
                ),
                "top_opening": top_openings.index[0] if len(top_openings) else "",
                "top_opening_share": float(top_openings.iloc[0] / len(block))
                if len(top_openings)
                else 0.0,
                "medoid_fen": block.iloc[medoid_index]["fen"],
                "medoid_ply": int(block.iloc[medoid_index]["ply"]),
            }
        )
    return pd.DataFrame(rows)


def _project_umap(
    values: np.ndarray,
    neighbors: int,
    min_dist: float,
    seed: int,
    epochs: int,
) -> np.ndarray:
    import umap

    reducer = umap.UMAP(
        n_components=2,
        n_neighbors=neighbors,
        min_dist=min_dist,
        metric="euclidean",
        random_state=seed,
        n_jobs=1,
        n_epochs=epochs,
        compatibility_layout=True,
    )
    return reducer.fit_transform(values)


def _scatter(
    path: Path,
    coordinates: np.ndarray,
    colours: np.ndarray,
    title: str,
    categorical: bool = True,
    colourbar_label: str | None = None,
) -> None:
    fig, axis = plt.subplots(figsize=(9, 7))
    if categorical:
        codes = pd.factorize(pd.Series(colours))[0]
        scatter = axis.scatter(
            coordinates[:, 0],
            coordinates[:, 1],
            c=codes,
            s=2,
            cmap="tab20",
            alpha=0.6,
            linewidths=0,
        )
        handles, _ = scatter.legend_elements(num=min(20, len(set(codes))))
        axis.legend(
            handles,
            [
                str(value)
                for value in pd.factorize(pd.Series(colours))[1][: len(handles)]
            ],
            markerscale=4,
            fontsize=7,
            loc="best",
            frameon=False,
        )
    else:
        scatter = axis.scatter(
            coordinates[:, 0],
            coordinates[:, 1],
            c=colours,
            s=2,
            cmap="viridis",
            alpha=0.6,
            linewidths=0,
        )
        if colourbar_label:
            fig.colorbar(scatter, ax=axis, label=colourbar_label, shrink=0.8)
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

    values = np.load(embeddings_dir / "embeddings_f16.npy").astype(np.float32)
    frame = pd.read_parquet(embeddings_dir / "metadata.parquet")
    if len(frame) != values.shape[0]:
        raise SystemExit("metadata and embedding row counts differ")
    print(f"loaded {values.shape[0]} positions ({values.shape[1]}-d)", flush=True)

    pca = PCA(
        n_components=min(args.pca_components, values.shape[1]), random_state=args.seed
    )
    reduced = pca.fit_transform(values)
    full_pca = PCA(
        n_components=min(values.shape[0], values.shape[1]), random_state=args.seed
    )
    full_pca.fit(values)
    eigenvalues = full_pca.explained_variance_
    participation = float(eigenvalues.sum() ** 2 / max(1e-12, (eigenvalues**2).sum()))
    print(
        f"PCA: {args.pca_components} comps explain "
        f"{pca.explained_variance_ratio_.sum():.3f}; PR={participation:.2f}",
        flush=True,
    )

    rng = np.random.default_rng(args.seed)
    cluster_rows = np.arange(values.shape[0])
    if cluster_rows.size > args.hdbscan_sample:
        cluster_rows = np.sort(
            rng.choice(cluster_rows, size=args.hdbscan_sample, replace=False)
        )
    clusterer = HDBSCAN(
        min_cluster_size=args.min_cluster_size,
        min_samples=args.min_samples,
        cluster_selection_method="eom",
    )
    sample_clusters = clusterer.fit_predict(reduced[cluster_rows]).astype(np.int32)
    noise_fraction = float((sample_clusters == -1).mean())
    cluster_ids = sorted(
        int(value) for value in set(sample_clusters.tolist()) if value >= 0
    )
    if cluster_ids:
        centroids = np.stack(
            [
                reduced[cluster_rows][sample_clusters == cluster].mean(axis=0)
                for cluster in cluster_ids
            ]
        )
        neighbours = NearestNeighbors(n_neighbors=1, metric="euclidean").fit(centroids)
        _, assignment = neighbours.kneighbors(reduced)
        clusters = np.asarray(cluster_ids, dtype=np.int32)[assignment[:, 0]]
    else:
        clusters = np.full(values.shape[0], -1, dtype=np.int32)
    print(
        f"HDBSCAN: {len(cluster_ids)} clusters, noise={noise_fraction:.3f} "
        f"(fit on {cluster_rows.size} points)",
        flush=True,
    )

    rng = np.random.default_rng(args.seed)
    umap_rows = np.arange(values.shape[0])
    if umap_rows.size > args.umap_sample:
        umap_rows = np.sort(rng.choice(umap_rows, size=args.umap_sample, replace=False))
    print(f"UMAP sample: {umap_rows.size} positions", flush=True)
    umap_coords = _project_umap(
        reduced[umap_rows],
        args.umap_neighbors,
        args.umap_min_dist,
        args.seed,
        args.umap_epochs,
    )
    umap_clusters = clusters[umap_rows]
    umap_phase = frame["phase"].to_numpy()[umap_rows]

    game_labels = frame["game_id"].to_numpy()
    opening_labels = frame["opening"].to_numpy()
    phase_labels = frame["phase"].to_numpy()

    game_rates = _same_label_knn(values, game_labels, (1, 10, 50))
    opening_mask = frame["ply"].to_numpy() <= 12
    opening_rates = _same_label_knn(
        values[opening_mask],
        opening_labels[opening_mask],
        (1, 10, 50),
    )

    game_counts = frame["game_id"].value_counts()
    rich_games = game_counts[game_counts >= 5].index.to_numpy()
    rich_mask = frame["game_id"].isin(rich_games).to_numpy()
    rich_indices = np.flatnonzero(rich_mask)
    if rich_indices.size > 20000:
        rich_indices = np.random.default_rng(args.seed).choice(
            rich_indices, size=20000, replace=False
        )
    if rich_indices.size > 2 and len(set(game_labels[rich_indices].tolist())) > 1:
        game_silhouette = float(
            silhouette_score(
                values[rich_indices],
                game_labels[rich_indices],
                metric="cosine",
            )
        )
    else:
        game_silhouette = float("nan")

    cluster_subset = clusters >= 0
    phase_nmi = float(
        adjusted_mutual_info_score(
            clusters[cluster_subset], phase_labels[cluster_subset]
        )
    )
    phase_ari = float(
        adjusted_rand_score(clusters[cluster_subset], phase_labels[cluster_subset])
    )
    top_openings = frame["opening"].value_counts().head(100).index
    opening_rich = opening_mask & frame["opening"].isin(top_openings).to_numpy()
    opening_rich &= cluster_subset
    opening_nmi = float(
        adjusted_mutual_info_score(clusters[opening_rich], opening_labels[opening_rich])
    )
    opening_ari = float(
        adjusted_rand_score(clusters[opening_rich], opening_labels[opening_rich])
    )

    summary = _cluster_summary(frame.assign(cluster=clusters), values, clusters)
    summary.to_csv(output_dir / "cluster_summary.csv", index=False)

    labelled = frame.copy()
    labelled["cluster"] = clusters
    labelled["pca0"] = reduced[:, 0]
    labelled["pca1"] = reduced[:, 1]
    labelled.to_parquet(output_dir / "points.parquet", index=False)
    pd.DataFrame(
        {
            "row": umap_rows,
            "cluster": umap_clusters,
            "umap0": umap_coords[:, 0],
            "umap1": umap_coords[:, 1],
            "phase": umap_phase,
            "ply": frame["ply"].to_numpy()[umap_rows],
            "material": frame["material"].to_numpy()[umap_rows],
            "game_id": frame["game_id"].to_numpy()[umap_rows],
            "opening": frame["opening"].to_numpy()[umap_rows],
        }
    ).to_parquet(output_dir / "umap_points.parquet", index=False)

    _scatter(
        plots / "umap_clusters.png",
        umap_coords,
        umap_clusters,
        "UMAP · HDBSCAN clusters",
    )
    _scatter(plots / "umap_phase.png", umap_coords, umap_phase, "UMAP · phase")
    umap_game_labels = game_labels[umap_rows]
    top_games = game_counts.head(20).index.to_numpy()
    game_colours = np.where(
        np.isin(umap_game_labels, top_games), umap_game_labels, -1
    ).astype(str)
    _scatter(plots / "umap_games.png", umap_coords, game_colours, "UMAP · 20 games")
    umap_openings = opening_labels[umap_rows]
    top_openings_12 = frame["opening"].value_counts().head(12).index
    opening_colours = np.where(
        np.isin(umap_openings, top_openings_12.to_numpy()),
        umap_openings,
        "other",
    )
    _scatter(
        plots / "umap_openings.png",
        umap_coords,
        opening_colours,
        "UMAP · top 12 opening signatures",
    )
    _scatter(
        plots / "umap_ply.png",
        umap_coords,
        frame["ply"].to_numpy()[umap_rows],
        "UMAP · ply",
        categorical=False,
        colourbar_label="ply",
    )
    _scatter(
        plots / "umap_material.png",
        umap_coords,
        frame["material"].to_numpy()[umap_rows],
        "UMAP · material balance (White POV)",
        categorical=False,
        colourbar_label="material",
    )
    fig, axis = plt.subplots(figsize=(7, 4))
    axis.plot(np.cumsum(pca.explained_variance_ratio_), marker="o", markersize=3)
    axis.set_xlabel("PCA component")
    axis.set_ylabel("cumulative explained variance")
    axis.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(plots / "pca_variance.png", dpi=160)
    plt.close(fig)

    metrics = {
        "positions": int(values.shape[0]),
        "games": int(frame["game_id"].nunique()),
        "latent_dim": int(values.shape[1]),
        "pca_components": int(args.pca_components),
        "pca_explained": float(pca.explained_variance_ratio_.sum()),
        "participation_ratio": participation,
        "hdbscan_clusters": int(
            len(set(clusters.tolist())) - (1 if -1 in clusters else 0)
        ),
        "hdbscan_noise_fraction": noise_fraction,
        "same_game_knn": game_rates,
        "same_opening_knn": opening_rates,
        "game_silhouette": game_silhouette,
        "phase_nmi": phase_nmi,
        "phase_ari": phase_ari,
        "opening_nmi_top100": opening_nmi,
        "opening_ari_top100": opening_ari,
        "cluster_sizes": {
            str(key): int(value) for key, value in Counter(clusters.tolist()).items()
        },
    }
    (output_dir / "metrics.json").write_text(
        json.dumps(_jsonable(metrics), indent=2) + "\n"
    )
    print(json.dumps(_jsonable(metrics), indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
