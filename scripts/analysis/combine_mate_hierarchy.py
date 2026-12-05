"""Evaluate the mate hierarchy end-to-end and compare it with flat classifiers.

Parent scores come from the flat `mate` classifier on the full validation set.
Child scores come from the hierarchy child on the full validation set; the
deployment score is ``P(mate) * P(subtype | mate)`` after prior correction.
Conditional metrics use the mate-only child evaluation.

    PYTHONPATH=. python3 scripts/analysis/combine_mate_hierarchy.py \
        --flat-dir data/models/theme_finetune_15ep_dropout01 \
        --hierarchy-dir data/models/mate_hierarchy \
        --full-eval-dir data/models/mate_hierarchy_full
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from src.training.calibration import calibration_bins, prior_correct
from src.training.puzzle_metrics import binary_metrics


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--flat-dir", required=True)
    parser.add_argument("--hierarchy-dir", required=True)
    parser.add_argument("--full-eval-dir", required=True)
    parser.add_argument("--output-dir", default="data/models/mate_hierarchy_comparison")
    parser.add_argument("--training-prevalence", type=float, default=0.5)
    parser.add_argument("--bins", type=int, default=10)
    return parser.parse_args()


def load_scores(path: Path) -> dict[str, np.ndarray]:
    data = np.load(path)
    return {
        "scores": data["scores"].astype(np.float64),
        "labels": data["labels"].astype(np.int64),
        "puzzle_ids": data["puzzle_ids"].astype(str),
    }


def align(target_ids: np.ndarray, source_ids: np.ndarray) -> np.ndarray:
    index = {str(pid): i for i, pid in enumerate(source_ids)}
    return np.asarray([index[str(pid)] for pid in target_ids], dtype=np.int64)


def calibration_metrics(scores: np.ndarray, labels: np.ndarray, bins: int) -> dict:
    result = calibration_bins(scores, labels, n_bins=bins)
    return {"ece": result["ece"], "brier": result["brier"]}


def corrected_metrics(
    scores: np.ndarray,
    labels: np.ndarray,
    target_prevalence: float,
    training_prevalence: float,
    bins: int,
) -> dict:
    corrected = prior_correct(
        scores,
        target_prevalence=target_prevalence,
        training_prevalence=training_prevalence,
    )
    metrics = binary_metrics(corrected, labels)
    metrics.update(calibration_metrics(corrected, labels, bins))
    return {"scores": corrected, "metrics": metrics}


def main() -> int:
    args = parse_args()
    flat_dir = Path(args.flat_dir)
    hierarchy_dir = Path(args.hierarchy_dir)
    full_eval_dir = Path(args.full_eval_dir)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    parent = load_scores(flat_dir / "mate" / "scores.npz")
    full_ids = parent["puzzle_ids"]
    parent_prevalence = float(parent["labels"].mean())
    parent_corrected = prior_correct(
        parent["scores"],
        target_prevalence=parent_prevalence,
        training_prevalence=args.training_prevalence,
    )
    parent_metrics = binary_metrics(parent_corrected, parent["labels"])

    children = sorted(
        path.name
        for path in full_eval_dir.iterdir()
        if path.is_dir() and (path / "scores.npz").exists()
    )
    rows: list[dict] = []
    for child in children:
        full_child = load_scores(full_eval_dir / child / "scores.npz")
        conditional = load_scores(hierarchy_dir / child / "scores.npz")
        flat = load_scores(flat_dir / child / "scores.npz")

        if np.array_equal(full_child["puzzle_ids"], full_ids):
            full_scores = full_child["scores"]
            full_labels = full_child["labels"]
        else:
            order = align(full_ids, full_child["puzzle_ids"])
            full_scores = full_child["scores"][order]
            full_labels = full_child["labels"][order]
        if np.array_equal(flat["puzzle_ids"], full_ids):
            flat_scores = flat["scores"]
        else:
            order = align(full_ids, flat["puzzle_ids"])
            flat_scores = flat["scores"][order]

        full_prevalence = float(full_labels.mean())
        child_corrected = prior_correct(
            full_scores,
            target_prevalence=full_prevalence,
            training_prevalence=args.training_prevalence,
        )
        flat_corrected = prior_correct(
            flat_scores,
            target_prevalence=float(flat["labels"].mean()),
            training_prevalence=args.training_prevalence,
        )
        end_to_end = parent_corrected * child_corrected

        e2e_metrics = binary_metrics(end_to_end, full_labels)
        e2e_metrics.update(calibration_metrics(end_to_end, full_labels, args.bins))
        flat_metrics = binary_metrics(flat_corrected, full_labels)
        flat_metrics.update(calibration_metrics(flat_corrected, full_labels, args.bins))

        cond_ids = conditional["puzzle_ids"]
        cond_labels = conditional["labels"]
        cond_prevalence = float(cond_labels.mean())
        cond_metrics = corrected_metrics(
            conditional["scores"],
            cond_labels,
            cond_prevalence,
            args.training_prevalence,
            args.bins,
        )["metrics"]
        flat_cond_scores = flat_scores[align(cond_ids, full_ids)]
        flat_cond = corrected_metrics(
            flat_cond_scores,
            cond_labels,
            cond_prevalence,
            args.training_prevalence,
            args.bins,
        )["metrics"]

        row = {
            "child": child,
            "full_prevalence": full_prevalence,
            "conditional_prevalence": cond_prevalence,
            "parent_pr_auc": parent_metrics["pr_auc"],
            "parent_auroc": parent_metrics["auroc"],
            "e2e_pr_auc": e2e_metrics["pr_auc"],
            "e2e_auroc": e2e_metrics["auroc"],
            "e2e_ece": e2e_metrics["ece"],
            "e2e_brier": e2e_metrics["brier"],
            "flat_pr_auc": flat_metrics["pr_auc"],
            "flat_auroc": flat_metrics["auroc"],
            "flat_ece": flat_metrics["ece"],
            "flat_brier": flat_metrics["brier"],
            "cond_hier_pr_auc": cond_metrics["pr_auc"],
            "cond_hier_auroc": cond_metrics["auroc"],
            "cond_hier_ece": cond_metrics["ece"],
            "cond_hier_brier": cond_metrics["brier"],
            "cond_flat_pr_auc": flat_cond["pr_auc"],
            "cond_flat_auroc": flat_cond["auroc"],
            "cond_flat_ece": flat_cond["ece"],
            "cond_flat_brier": flat_cond["brier"],
        }
        row["e2e_pr_delta"] = row["e2e_pr_auc"] - row["flat_pr_auc"]
        row["e2e_auroc_delta"] = row["e2e_auroc"] - row["flat_auroc"]
        row["cond_pr_delta"] = row["cond_hier_pr_auc"] - row["cond_flat_pr_auc"]
        row["cond_auroc_delta"] = row["cond_hier_auroc"] - row["cond_flat_auroc"]
        rows.append(row)
        child_dir = output_dir / child
        child_dir.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(
            child_dir / "end_to_end_scores.npz",
            scores=end_to_end.astype(np.float32),
            labels=full_labels.astype(np.int8),
            puzzle_ids=full_ids,
        )
        (child_dir / "comparison.json").write_text(
            json.dumps(
                {
                    "child": child,
                    "parent_prevalence": parent_prevalence,
                    "full_prevalence": full_prevalence,
                    "conditional_prevalence": cond_prevalence,
                    "end_to_end": e2e_metrics,
                    "flat": flat_metrics,
                    "conditional_hierarchy": cond_metrics,
                    "conditional_flat": flat_cond,
                },
                indent=2,
            )
            + "\n"
        )

    rows.sort(key=lambda row: row["conditional_prevalence"])
    columns = list(rows[0].keys())
    with (output_dir / "comparison.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)
    (output_dir / "comparison.json").write_text(json.dumps(rows, indent=2) + "\n")

    lines = [
        "# Mate hierarchy vs flat classifiers",
        "",
        f"Parent `mate` prevalence: {parent_prevalence:.4%}; "
        f"parent PR-AUC {parent_metrics['pr_auc']:.4f}, AUROC {parent_metrics['auroc']:.4f}.",
        "",
        "| child | cond prev | e2e PR-AUC | flat PR-AUC | Δ PR | e2e AUROC | flat AUROC | e2e ECE | flat ECE |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for row in rows:
        lines.append(
            f"| {row['child']} | {row['conditional_prevalence']:.4%} | "
            f"{row['e2e_pr_auc']:.4f} | {row['flat_pr_auc']:.4f} | "
            f"{row['e2e_pr_delta']:+.4f} | {row['e2e_auroc']:.4f} | "
            f"{row['flat_auroc']:.4f} | {row['e2e_ece']:.4f} | "
            f"{row['flat_ece']:.4f} |"
        )
    lines.extend(
        [
            "",
            "Conditional (mate-only) comparison:",
            "",
            "| child | hier PR-AUC | flat PR-AUC | Δ PR | hier AUROC | flat AUROC |",
            "|---|---:|---:|---:|---:|---:|",
        ]
    )
    for row in rows:
        lines.append(
            f"| {row['child']} | {row['cond_hier_pr_auc']:.4f} | "
            f"{row['cond_flat_pr_auc']:.4f} | {row['cond_pr_delta']:+.4f} | "
            f"{row['cond_hier_auroc']:.4f} | {row['cond_flat_auroc']:.4f} |"
        )
    (output_dir / "comparison.md").write_text("\n".join(lines) + "\n")

    fig, axes = plt.subplots(1, 2, figsize=(14, 6))
    positions = np.arange(len(rows))
    width = 0.4
    axes[0].barh(
        positions - width / 2,
        [row["e2e_pr_auc"] for row in rows],
        width,
        label="hierarchy",
        color="#2f6db3",
    )
    axes[0].barh(
        positions + width / 2,
        [row["flat_pr_auc"] for row in rows],
        width,
        label="flat",
        color="#b35f2f",
    )
    axes[0].set_yticks(positions)
    axes[0].set_yticklabels([row["child"] for row in rows], fontsize=7)
    axes[0].invert_yaxis()
    axes[0].set_xlabel("PR-AUC")
    axes[0].set_title("Full-validation PR-AUC")
    axes[0].legend(fontsize=8)
    axes[0].grid(axis="x", alpha=0.25)
    axes[1].barh(
        positions - width / 2,
        [row["cond_hier_pr_auc"] for row in rows],
        width,
        label="hierarchy",
        color="#2f6db3",
    )
    axes[1].barh(
        positions + width / 2,
        [row["cond_flat_pr_auc"] for row in rows],
        width,
        label="flat",
        color="#b35f2f",
    )
    axes[1].set_yticks(positions)
    axes[1].set_yticklabels([row["child"] for row in rows], fontsize=7)
    axes[1].invert_yaxis()
    axes[1].set_xlabel("PR-AUC")
    axes[1].set_title("Mate-only conditional PR-AUC")
    axes[1].legend(fontsize=8)
    axes[1].grid(axis="x", alpha=0.25)
    for axis in axes:
        axis.spines["top"].set_visible(False)
        axis.spines["right"].set_visible(False)
    fig.tight_layout()
    fig.savefig(output_dir / "comparison_pr_auc.png", dpi=150)
    plt.close(fig)
    print(f"wrote {output_dir / 'comparison.md'} for {len(rows)} children")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
