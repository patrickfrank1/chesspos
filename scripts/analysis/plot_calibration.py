"""Plot a reliability (calibration) curve from saved classifier scores.

Reads either the ``calibration.json`` written by
``scripts/eval/eval_sacrifice_positions.py`` or the raw ``scores.npz`` file.
Draws mean predicted probability against observed positive rate, with the
diagonal as the perfectly calibrated reference, and reports ECE and Brier.

    PYTHONPATH=. python3 scripts/analysis/plot_calibration.py \
        --calibration data/models/.../calibration.json \
        --output data/models/.../calibration.png
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from src.training.calibration import calibration_bins


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--calibration", default=None)
    source.add_argument("--scores", default=None)
    parser.add_argument("--output", required=True)
    parser.add_argument("--title", default="calibration")
    parser.add_argument("--bins", type=int, default=10)
    return parser.parse_args()


def load_calibration(args: argparse.Namespace) -> dict:
    if args.calibration is not None:
        return json.loads(Path(args.calibration).read_text())
    data = np.load(Path(args.scores))
    return calibration_bins(data["scores"], data["labels"], n_bins=args.bins)


def main() -> int:
    args = parse_args()
    calibration = load_calibration(args)
    bins = calibration["bins"]
    occupied = [row for row in bins if row["count"]]

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.8))
    mean_scores = [row["mean_score"] for row in occupied]
    positive_rates = [row["positive_rate"] for row in occupied]
    counts = [row["count"] for row in occupied]
    sizes = 20 + 180 * np.asarray(counts, dtype=np.float64) / max(counts)

    axes[0].plot([0, 1], [0, 1], color="#9aa0a6", ls="--", lw=1.0, label="perfect")
    axes[0].scatter(mean_scores, positive_rates, s=sizes, color="#2f6db3", zorder=3)
    axes[0].plot(mean_scores, positive_rates, color="#2f6db3", lw=1.4, alpha=0.8)
    axes[0].set_xlabel("mean predicted probability")
    axes[0].set_ylabel("observed positive rate")
    axes[0].set_xlim(0, 1)
    axes[0].set_ylim(0, 1)
    axes[0].set_title("reliability")
    axes[0].grid(alpha=0.25)
    axes[0].legend(fontsize=8, loc="upper left")
    axes[0].text(
        0.02,
        0.98,
        f"ECE {calibration['ece']:.4f}\nBrier {calibration['brier']:.4f}",
        transform=axes[0].transAxes,
        va="top",
        fontsize=9,
        bbox={"facecolor": "white", "alpha": 0.8, "edgecolor": "none"},
    )

    positions = np.arange(len(bins))
    axes[1].bar(positions, [row["count"] for row in bins], color="#b35f2f", alpha=0.8)
    axes[1].set_xlabel("probability bin")
    axes[1].set_ylabel("samples")
    axes[1].set_title("bin occupancy")
    axes[1].set_xticks(positions)
    axes[1].set_xticklabels(
        [f"{row['lower']:.1f}" for row in bins], rotation=45, fontsize=7
    )
    axes[1].grid(axis="y", alpha=0.25)

    for axis in axes:
        axis.spines["top"].set_visible(False)
        axis.spines["right"].set_visible(False)
    fig.suptitle(args.title, fontsize=12)
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, dpi=150)
    plt.close(fig)
    print("wrote", output)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
