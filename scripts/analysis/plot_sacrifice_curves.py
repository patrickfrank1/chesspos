"""Plot precision-recall and ROC curves from saved sacrifice scores.

Reads one or more ``.npz`` files written by
``scripts/eval/eval_sacrifice_positions.py`` (keys: ``scores``, ``labels``) and
draws both curves with the same average-precision and AUROC definitions the
training loop reports (``src/training/puzzle_metrics.py``).

    PYTHONPATH=. python3 scripts/analysis/plot_sacrifice_curves.py \
        --series "critical position=data/.../sacrifice_position/scores.npz" \
        --series "window=.../sacrifice/scores.npz" \
        --output docs/experiments/figures/sacrifice_curves_ae8x4.png
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from src.training.puzzle_metrics import binary_metrics


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--series",
        action="append",
        required=True,
        help="name=path/to/scores.npz (repeatable)",
    )
    parser.add_argument("--output", required=True)
    parser.add_argument("--title", default="8:4 autoencoder - sacrifice")
    return parser.parse_args()


def pr_points(scores: np.ndarray, labels: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    order = np.argsort(-scores, kind="mergesort")
    ordered_scores = scores[order]
    ordered_labels = labels[order].astype(np.float64)
    true_positives = np.cumsum(ordered_labels)
    false_positives = np.cumsum(1.0 - ordered_labels)
    ends = np.r_[np.flatnonzero(np.diff(ordered_scores) != 0), scores.size - 1]
    precision = true_positives[ends] / (true_positives[ends] + false_positives[ends])
    recall = true_positives[ends] / ordered_labels.sum()
    return np.r_[0.0, recall], np.r_[1.0, precision]


def roc_points(scores: np.ndarray, labels: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    order = np.argsort(-scores, kind="mergesort")
    ordered_scores = scores[order]
    ordered_labels = labels[order].astype(np.float64)
    true_positives = np.cumsum(ordered_labels)
    false_positives = np.cumsum(1.0 - ordered_labels)
    ends = np.r_[np.flatnonzero(np.diff(ordered_scores) != 0), scores.size - 1]
    return (
        np.r_[0.0, false_positives[ends] / (labels.size - labels.sum())],
        np.r_[0.0, true_positives[ends] / labels.sum()],
    )


def main() -> int:
    args = parse_args()
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 5.2))
    prevalence = None

    for entry in args.series:
        name, _, path = entry.partition("=")
        data = np.load(Path(path))
        scores = data["scores"].astype(np.float64)
        labels = data["labels"].astype(np.int64)
        metrics = binary_metrics(scores, labels)
        prevalence = float(labels.mean())

        recall, precision = pr_points(scores, labels)
        axes[0].plot(
            recall,
            precision,
            lw=1.6,
            label=f"{name}  (AP {metrics['pr_auc']:.4f})",
        )
        fpr, tpr = roc_points(scores, labels)
        axes[1].plot(
            fpr,
            tpr,
            lw=1.6,
            label=f"{name}  (AUROC {metrics['auroc']:.4f})",
        )

    if prevalence is not None:
        axes[0].axhline(
            prevalence,
            color="#9aa0a6",
            ls="--",
            lw=1.0,
            label=f"prevalence {prevalence:.3f}",
        )
    axes[0].set_xlabel("recall")
    axes[0].set_ylabel("precision")
    axes[0].set_title("precision-recall")
    axes[0].set_xlim(0, 1)
    axes[0].set_ylim(0, 1.02)
    axes[0].grid(alpha=0.25)
    axes[0].legend(fontsize=8, loc="upper right")

    axes[1].plot([0, 1], [0, 1], color="#9aa0a6", ls="--", lw=1.0, label="chance")
    axes[1].set_xlabel("false positive rate")
    axes[1].set_ylabel("true positive rate")
    axes[1].set_title("ROC")
    axes[1].set_xlim(0, 1)
    axes[1].set_ylim(0, 1.02)
    axes[1].grid(alpha=0.25)
    axes[1].legend(fontsize=8, loc="lower right")

    fig.suptitle(args.title, fontsize=12)
    for ax in axes:
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
    fig.tight_layout(rect=(0, 0, 1, 0.94))

    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, dpi=150)
    print("wrote", output)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
