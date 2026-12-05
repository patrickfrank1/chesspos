"""Evaluate theme prototypes as a nearest-neighbour classifier.

Two evaluations share the same prototypes:

1. Classification: score every held-out validation position against all 73
   prototypes and report per-theme PR-AUC, AUROC and rank statistics.
2. Geometry: for each prototype, retrieve its top-N nearest critical positions
   in the corpus (excluding the prototype's own samples) and report theme
   precision, lift, multi-label Jaccard, purity and cross-seed stability.

    PYTHONPATH=. python3 scripts/analysis/evaluate_prototype_nn.py \
        --embeddings-dir data/models/theme_prototypes/embeddings \
        --prototypes-dir data/models/theme_prototypes/prototypes \
        --output-dir data/models/theme_prototypes/eval
"""

from __future__ import annotations

import argparse
import csv
import json
import shutil
from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pyarrow.parquet as pq

from src.evaluation.prototype_nn import (
    neighbour_stats,
    prototype_rank_metrics,
    prototype_stability,
    score_prototypes,
)
from src.training.puzzle_metrics import binary_metrics

EXCLUDED_BROAD = {"endgame", "middlegame"}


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
        default="data/models/theme_prototypes/eval",
    )
    parser.add_argument(
        "--flat-dir",
        default="data/models/theme_finetune_15ep_dropout01",
    )
    parser.add_argument("--ks", default=None)
    parser.add_argument("--seeds", type=int, default=None)
    parser.add_argument("--neighbour-ks", default="10,50,100")
    parser.add_argument("--val-chunk", type=int, default=100_000)
    parser.add_argument("--pool-chunk", type=int, default=100_000)
    parser.add_argument(
        "--rank-max-rows",
        type=int,
        default=100_000,
        help="Cap the validation rows used for the prototype rank metrics",
    )
    parser.add_argument(
        "--max-pool",
        type=int,
        default=None,
        help="Optional random corpus subset for a smoke test",
    )
    parser.add_argument("--skip-neighbours", action="store_true")
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args()


def parse_int_list(value: str) -> list[int]:
    values = sorted({int(item) for item in value.split(",") if item.strip()})
    if not values or any(item <= 0 for item in values):
        raise ValueError("expected a comma-separated list of positive ints")
    return values


def load_metadata(
    path: Path,
) -> tuple[list[str], np.ndarray, np.ndarray, np.ndarray]:
    table = pq.read_table(path)
    themes = [
        name
        for name in table.schema.names
        if name not in ("puzzle_id", "split", "valid")
    ]
    split = table.column("split").to_numpy(zero_copy_only=False).astype(np.int8)
    valid = table.column("valid").to_numpy(zero_copy_only=False).astype(np.int8)
    labels = np.stack(
        [
            table.column(theme).to_numpy(zero_copy_only=False).astype(np.uint8)
            for theme in themes
        ],
        axis=1,
    )
    return themes, split, labels, valid


def load_flat_metrics(flat_dir: Path, themes: list[str]) -> dict[str, dict[str, float]]:
    metrics: dict[str, dict[str, float]] = {}
    if not flat_dir.exists():
        return metrics
    for theme in themes:
        path = flat_dir / theme / "metrics.json"
        if not path.exists():
            continue
        payload = json.loads(path.read_text())
        values = payload.get("metrics", {})
        if "pr_auc" in values and "auroc" in values:
            metrics[theme] = {
                "pr_auc": float(values["pr_auc"]),
                "auroc": float(values["auroc"]),
            }
    return metrics


def chunk_scores(
    embeddings: np.ndarray,
    prototypes: np.ndarray,
    chunk: int,
) -> np.ndarray:
    scores = np.empty((embeddings.shape[0], prototypes.shape[0]), dtype=np.float32)
    for start in range(0, embeddings.shape[0], chunk):
        block = embeddings[start : start + chunk]
        scores[start : start + block.shape[0]] = score_prototypes(
            block, prototypes
        ).astype(np.float32)
    return scores


def classification_rows(
    scores: np.ndarray,
    labels: np.ndarray,
    themes: list[str],
    flat: dict[str, dict[str, float]],
    k: int,
    seed: int,
) -> list[dict[str, object]]:
    rows: list[dict[str, object]] = []
    n_positions = int(labels.shape[0])
    for theme_index, theme in enumerate(themes):
        theme_labels = labels[:, theme_index]
        metrics = binary_metrics(scores[:, theme_index], theme_labels)
        prevalence = float(theme_labels.mean())
        flat_metrics = flat.get(theme, {})
        pr_auc = float(metrics["pr_auc"])
        row: dict[str, object] = {
            "theme": theme,
            "k": k,
            "seed": seed,
            "positions": n_positions,
            "positives": int(theme_labels.sum()),
            "prevalence": prevalence,
            "pr_auc": pr_auc,
            "pr_auc_lift": pr_auc / prevalence if prevalence > 0 else 0.0,
            "auroc": float(metrics["auroc"]),
            "f1": float(metrics["f1"]),
            "precision": float(metrics["precision"]),
            "recall": float(metrics["recall"]),
            "accuracy": float(metrics["accuracy"]),
            "threshold": float(metrics["threshold"]),
            "flat_pr_auc": "",
            "flat_auroc": "",
            "pr_delta": "",
        }
        if flat_metrics:
            row["flat_pr_auc"] = flat_metrics["pr_auc"]
            row["flat_auroc"] = flat_metrics["auroc"]
            row["pr_delta"] = pr_auc - flat_metrics["pr_auc"]
        rows.append(row)
    return rows


def write_csv(path: Path, rows: list[dict[str, object]]) -> None:
    if not rows:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def aggregate_across_seeds(
    rows: list[dict[str, object]],
) -> list[dict[str, object]]:
    grouped: dict[tuple[str, int], list[dict[str, object]]] = defaultdict(list)
    for row in rows:
        grouped[(str(row["theme"]), int(row["k"]))].append(row)
    summary: list[dict[str, object]] = []
    for (theme, k), values in sorted(grouped.items()):
        pr = np.asarray([float(value["pr_auc"]) for value in values])
        auroc = np.asarray([float(value["auroc"]) for value in values])
        summary.append(
            {
                "theme": theme,
                "k": k,
                "seeds": len(values),
                "pr_auc_mean": float(pr.mean()),
                "pr_auc_std": float(pr.std(ddof=0)),
                "auroc_mean": float(auroc.mean()),
                "auroc_std": float(auroc.std(ddof=0)),
                "prevalence": float(values[0]["prevalence"]),
                "flat_pr_auc": values[0].get("flat_pr_auc", ""),
                "flat_auroc": values[0].get("flat_auroc", ""),
            }
        )
    return summary


def neighbour_rows(
    embeddings: np.ndarray,
    labels: np.ndarray,
    pool_rows: np.ndarray,
    global_to_local: np.ndarray,
    sample_indices: dict[str, np.ndarray],
    prototypes: np.ndarray,
    themes: list[str],
    k: int,
    seed: int,
    neighbour_ks: list[int],
    chunk: int,
) -> tuple[
    list[dict[str, object]],
    dict[tuple[int, int, str], list[np.ndarray]],
]:
    n_themes = len(themes)
    max_neighbours = max(neighbour_ks)
    if pool_rows.size <= max_neighbours:
        raise ValueError("the analysis pool must be larger than max(neighbour_ks)")

    top_scores = np.full((n_themes, max_neighbours), -np.inf, dtype=np.float32)
    top_indices = np.zeros((n_themes, max_neighbours), dtype=np.int64)
    for start in range(0, pool_rows.size, chunk):
        chunk_rows = pool_rows[start : start + chunk]
        block = np.asarray(embeddings[chunk_rows], dtype=np.float32)
        scores = block @ prototypes.T
        for theme_index, theme in enumerate(themes):
            excluded = sample_indices[theme]
            positions = np.searchsorted(chunk_rows, excluded)
            positions = np.clip(positions, 0, chunk_rows.size - 1)
            hits = chunk_rows[positions] == excluded
            if np.any(hits):
                scores[positions[hits], theme_index] = -np.inf

            if chunk_rows.size > max_neighbours:
                candidates = np.argpartition(-scores[:, theme_index], max_neighbours)[
                    :max_neighbours
                ]
            else:
                candidates = np.arange(chunk_rows.size)
            candidate_scores = scores[candidates, theme_index]
            candidate_indices = chunk_rows[candidates]
            merged_scores = np.concatenate([top_scores[theme_index], candidate_scores])
            merged_indices = np.concatenate(
                [top_indices[theme_index], candidate_indices]
            )
            order = np.argsort(-merged_scores, kind="stable")[:max_neighbours]
            top_scores[theme_index] = merged_scores[order]
            top_indices[theme_index] = merged_indices[order]

    labels_pool = labels[pool_rows]
    rows: list[dict[str, object]] = []
    stability_sets: dict[tuple[int, int, str], list[np.ndarray]] = defaultdict(list)
    for n_neighbours in neighbour_ks:
        neighbours_global = top_indices[:, :n_neighbours]
        neighbours_local = global_to_local[neighbours_global]
        for theme_index, theme in enumerate(themes):
            sample = sample_indices[theme]
            query_labels = (labels[sample].mean(axis=0) >= 0.5).astype(np.uint8)
            query_labels[theme_index] = 1
            stats = neighbour_stats(
                labels_pool,
                neighbours_local[theme_index],
                query_labels,
                theme_index,
            )
            rows.append(
                {
                    "theme": theme,
                    "k": k,
                    "seed": seed,
                    "n_neighbours": n_neighbours,
                    "precision_at_k": stats.precision_at_k,
                    "lift": stats.lift,
                    "jaccard": stats.jaccard,
                    "purity": stats.purity,
                }
            )
            stability_sets[(k, n_neighbours, theme)].append(
                neighbours_global[theme_index].copy()
            )
    return rows, stability_sets


def plot_results(
    output_dir: Path,
    summary_rows: list[dict[str, object]],
    purity_rows: list[dict[str, object]],
    themes: list[str],
) -> None:
    figures = output_dir / "figures"
    figures.mkdir(parents=True, exist_ok=True)
    ks = sorted({int(row["k"]) for row in summary_rows})

    def pr_values(exclude: set[str]) -> tuple[list[float], list[float]]:
        means = []
        medians = []
        for k in ks:
            values = [
                float(row["pr_auc_mean"])
                for row in summary_rows
                if int(row["k"]) == k and str(row["theme"]) not in exclude
            ]
            means.append(float(np.mean(values)) if values else 0.0)
            medians.append(float(np.median(values)) if values else 0.0)
        return means, medians

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2), sharey=True)
    for axis, exclude, title in (
        (axes[0], set(), "all themes"),
        (axes[1], EXCLUDED_BROAD, "excluding endgame/middlegame"),
    ):
        means, medians = pr_values(exclude)
        axis.plot(ks, means, marker="o", label="mean")
        axis.plot(ks, medians, marker="s", label="median")
        axis.set_xscale("log")
        axis.set_xlabel("prototype size k")
        axis.set_ylabel("PR-AUC")
        axis.set_title(title)
        axis.grid(alpha=0.25)
        axis.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(figures / "pr_auc_vs_k.png", dpi=150)
    plt.close(fig)

    if purity_rows:
        fig, axis = plt.subplots(figsize=(6.4, 4.2))
        for n_neighbours in sorted({int(row["n_neighbours"]) for row in purity_rows}):
            values = []
            for k in ks:
                points = [
                    float(row["precision_at_k"])
                    for row in purity_rows
                    if int(row["k"]) == k and int(row["n_neighbours"]) == n_neighbours
                ]
                values.append(float(np.mean(points)) if points else 0.0)
            axis.plot(ks, values, marker="o", label=f"precision@{n_neighbours}")
        axis.set_xscale("log")
        axis.set_xlabel("prototype size k")
        axis.set_ylabel("mean theme precision")
        axis.grid(alpha=0.25)
        axis.legend(fontsize=8)
        fig.tight_layout()
        fig.savefig(figures / "purity_vs_k.png", dpi=150)
        plt.close(fig)

    with_flat = [
        row
        for row in summary_rows
        if row.get("flat_pr_auc") not in (None, "") and int(row["k"]) == max(ks)
    ]
    if with_flat:
        fig, axis = plt.subplots(figsize=(5.6, 5.2))
        flat = np.asarray([float(row["flat_pr_auc"]) for row in with_flat])
        prototype = np.asarray([float(row["pr_auc_mean"]) for row in with_flat])
        axis.scatter(flat, prototype, s=18, alpha=0.7)
        axis.plot([0, 1], [0, 1], color="#9aa0a6", ls="--", lw=1)
        axis.set_xlabel("flat fine-tuned PR-AUC")
        axis.set_ylabel("prototype PR-AUC (max k, mean seed)")
        axis.grid(alpha=0.25)
        fig.tight_layout()
        fig.savefig(figures / "flat_vs_prototype.png", dpi=150)
        plt.close(fig)

    max_k = max(ks)
    heat = np.zeros((len(themes), len(ks)), dtype=np.float32)
    for row in summary_rows:
        if str(row["theme"]) in themes:
            heat[themes.index(str(row["theme"])), ks.index(int(row["k"]))] = float(
                row["pr_auc_mean"]
            )
    order = np.argsort(-heat[:, ks.index(max_k)])
    heat = heat[order]
    ordered_themes = [themes[index] for index in order]
    fig, axis = plt.subplots(figsize=(6.0, 12.0))
    image = axis.imshow(heat, aspect="auto", cmap="viridis", vmin=0.0, vmax=1.0)
    axis.set_xticks(range(len(ks)))
    axis.set_xticklabels([str(k) for k in ks])
    axis.set_yticks(range(len(ordered_themes)))
    axis.set_yticklabels(ordered_themes, fontsize=5)
    axis.set_xlabel("prototype size k")
    axis.set_title("Prototype PR-AUC by theme")
    fig.colorbar(image, ax=axis, fraction=0.03, pad=0.02)
    fig.tight_layout()
    fig.savefig(figures / "theme_heatmap.png", dpi=150)
    plt.close(fig)


def write_summary_markdown(
    path: Path,
    summary_rows: list[dict[str, object]],
    purity_rows: list[dict[str, object]],
    rank_rows: list[dict[str, object]],
    themes: list[str],
) -> None:
    ks = sorted({int(row["k"]) for row in summary_rows})
    lines = [
        "# Prototype nearest-neighbour evaluation",
        "",
        f"- themes: {len(themes)}",
        f"- prototype sizes: {', '.join(str(k) for k in ks)}",
        "",
        "## Classification",
        "",
        "| k | mean PR-AUC | median PR-AUC | mean AUROC | top-1 match |",
        "|---:|---:|---:|---:|---:|",
    ]
    for k in ks:
        rows = [row for row in summary_rows if int(row["k"]) == k]
        pr = np.asarray([float(row["pr_auc_mean"]) for row in rows])
        auroc = np.asarray([float(row["auroc_mean"]) for row in rows])
        ranks = [row for row in rank_rows if int(row["k"]) == k]
        top1 = (
            float(np.mean([float(row["top1_match"]) for row in ranks]))
            if ranks
            else 0.0
        )
        lines.append(
            f"| {k} | {pr.mean():.4f} | {np.median(pr):.4f} | "
            f"{auroc.mean():.4f} | {top1:.4f} |"
        )

    max_k = max(ks)
    max_rows = sorted(
        [row for row in summary_rows if int(row["k"]) == max_k],
        key=lambda row: float(row["pr_auc_mean"]),
        reverse=True,
    )
    lines.extend(
        [
            "",
            f"## Strongest themes at k={max_k}",
            "",
            "| theme | PR-AUC | AUROC | prevalence | flat PR-AUC |",
            "|---|---:|---:|---:|---:|",
        ]
    )
    for row in max_rows[:10]:
        lines.append(
            f"| {row['theme']} | {float(row['pr_auc_mean']):.4f} | "
            f"{float(row['auroc_mean']):.4f} | "
            f"{float(row['prevalence']) * 100:.3f}% | "
            f"{row.get('flat_pr_auc', '') or ''} |"
        )
    lines.extend(
        [
            "",
            f"## Weakest themes at k={max_k}",
            "",
            "| theme | PR-AUC | AUROC | prevalence | flat PR-AUC |",
            "|---|---:|---:|---:|---:|",
        ]
    )
    for row in max_rows[-10:]:
        lines.append(
            f"| {row['theme']} | {float(row['pr_auc_mean']):.4f} | "
            f"{float(row['auroc_mean']):.4f} | "
            f"{float(row['prevalence']) * 100:.3f}% | "
            f"{row.get('flat_pr_auc', '') or ''} |"
        )

    if purity_rows:
        lines.extend(
            [
                "",
                "## Neighbourhood purity",
                "",
                "| k | precision@10 | precision@50 | precision@100 |",
                "|---:|---:|---:|---:|",
            ]
        )
        for k in ks:
            values = []
            for n_neighbours in (10, 50, 100):
                points = [
                    float(row["precision_at_k"])
                    for row in purity_rows
                    if int(row["k"]) == k and int(row["n_neighbours"]) == n_neighbours
                ]
                values.append(float(np.mean(points)) if points else 0.0)
            lines.append(
                f"| {k} | {values[0]:.4f} | {values[1]:.4f} | {values[2]:.4f} |"
            )

    path.write_text("\n".join(lines) + "\n")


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

    manifest = json.loads((prototypes_dir / "manifest.json").read_text())
    ks = (
        parse_int_list(args.ks)
        if args.ks is not None
        else [int(value) for value in manifest["ks"]]
    )
    n_seeds = args.seeds if args.seeds is not None else int(manifest["seeds"])
    neighbour_ks = parse_int_list(args.neighbour_ks)

    embeddings = np.load(embeddings_dir / "critical_f16.npy", mmap_mode="r")
    themes, split, labels, valid = load_metadata(embeddings_dir / "metadata.parquet")
    if labels.shape[1] != len(themes):
        raise ValueError("metadata theme columns do not match the label matrix")
    if themes != list(manifest["themes"]):
        raise ValueError("prototype themes do not match the metadata themes")
    usable = valid == 1
    val_rows = np.flatnonzero((split == 1) & usable)
    val_embeddings = np.asarray(embeddings[val_rows], dtype=np.float32)
    val_labels = labels[val_rows]
    print(f"validation rows: {val_rows.size}", flush=True)

    pool_rows = np.flatnonzero(usable)
    if args.max_pool is not None:
        rng = np.random.default_rng(0)
        pool_rows = np.sort(
            rng.choice(
                pool_rows,
                size=min(args.max_pool, pool_rows.size),
                replace=False,
            )
        )
    global_to_local = np.full(embeddings.shape[0], -1, dtype=np.int64)
    global_to_local[pool_rows] = np.arange(pool_rows.size)
    print(f"analysis pool rows: {pool_rows.size}", flush=True)

    flat = load_flat_metrics(Path(args.flat_dir), themes)
    classification: list[dict[str, object]] = []
    rank_rows: list[dict[str, object]] = []
    purity: list[dict[str, object]] = []
    stability: dict[tuple[int, int, str], list[np.ndarray]] = defaultdict(list)

    for k in ks:
        for seed in range(n_seeds):
            run_dir = prototypes_dir / f"k{k}" / f"seed{seed}"
            prototypes = np.load(run_dir / "prototypes_f16.npy").astype(np.float32)
            sample_data = np.load(run_dir / "sample_indices.npz")
            sample_indices = {
                theme: sample_data[theme].astype(np.int64) for theme in themes
            }

            scores = chunk_scores(val_embeddings, prototypes, args.val_chunk)
            rows = classification_rows(scores, val_labels, themes, flat, k, seed)
            classification.extend(rows)
            write_csv(output_dir / f"metrics_k{k}_seed{seed}.csv", rows)
            if val_rows.size > args.rank_max_rows:
                rank_rng = np.random.default_rng(0)
                rank_indices = rank_rng.choice(
                    val_rows.size,
                    size=args.rank_max_rows,
                    replace=False,
                )
            else:
                rank_indices = np.arange(val_rows.size)
            rank = prototype_rank_metrics(
                scores[rank_indices], val_labels[rank_indices]
            )
            rank_rows.append({"k": k, "seed": seed, **rank})
            print(
                f"k={k} seed={seed}: mean PR-AUC "
                f"{np.mean([float(row['pr_auc']) for row in rows]):.4f}, "
                f"top1={rank['top1_match']:.4f}",
                flush=True,
            )

            if not args.skip_neighbours:
                neighbour_results, seed_stability = neighbour_rows(
                    embeddings,
                    labels,
                    pool_rows,
                    global_to_local,
                    sample_indices,
                    prototypes,
                    themes,
                    k,
                    seed,
                    neighbour_ks,
                    args.pool_chunk,
                )
                purity.extend(neighbour_results)
                for key, values in seed_stability.items():
                    stability[key].extend(values)
                print(
                    f"k={k} seed={seed}: neighbour purity computed",
                    flush=True,
                )

    write_csv(output_dir / "summary.csv", classification)
    summary_by_k = aggregate_across_seeds(classification)
    write_csv(output_dir / "summary_by_k.csv", summary_by_k)
    write_csv(output_dir / "rank_metrics.csv", rank_rows)
    write_csv(output_dir / "neighbour_purity.csv", purity)

    stability_rows: list[dict[str, object]] = []
    for (k, n_neighbours, theme), sets in sorted(stability.items()):
        stability_rows.append(
            {
                "theme": theme,
                "k": k,
                "n_neighbours": n_neighbours,
                "stability": (
                    prototype_stability(sets) if len(sets) >= 2 else float("nan")
                ),
            }
        )
    write_csv(output_dir / "stability.csv", stability_rows)

    plot_results(output_dir, summary_by_k, purity, themes)
    write_summary_markdown(
        output_dir / "summary.md",
        summary_by_k,
        purity,
        rank_rows,
        themes,
    )
    print(f"wrote prototype evaluation to {output_dir}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
