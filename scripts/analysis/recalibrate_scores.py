"""Post-hoc prior correction for the balanced-training theme classifiers.

Reads ``scores.npz`` files from a sweep root, applies the 50/50-to-natural
prevalence logit shift, and writes corrected calibration artifacts next to the
raw ones. Ranking metrics are unchanged; only probabilities and thresholds are
rescaled.

    PYTHONPATH=. python3 scripts/analysis/recalibrate_scores.py \
        --root data/eval/theme_finetune_15ep_dropout01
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
    parser.add_argument("--root", required=True)
    parser.add_argument("--training-prevalence", type=float, default=0.5)
    parser.add_argument("--bins", type=int, default=10)
    parser.add_argument("--output-dir", default=None)
    return parser.parse_args()


def write_calibration_csv(path: Path, calibration: dict) -> None:
    columns = ["bin", "lower", "upper", "count", "mean_score", "positive_rate"]
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns)
        writer.writeheader()
        writer.writerows(calibration["bins"])
    return


def plot_reliability(axis, calibration: dict, label: str, color: str) -> None:
    occupied = [row for row in calibration["bins"] if row["count"]]
    mean_scores = [row["mean_score"] for row in occupied]
    rates = [row["positive_rate"] for row in occupied]
    counts = np.asarray([row["count"] for row in occupied], dtype=np.float64)
    sizes = 20 + 160 * counts / max(1.0, counts.max())
    axis.scatter(mean_scores, rates, s=sizes, color=color, zorder=3, label=label)
    axis.plot(mean_scores, rates, color=color, lw=1.3, alpha=0.8)
    return


def _calibration_panel(
    path: Path,
    title: str,
    calibration: dict,
    color: str,
) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.8))
    plot_reliability(axes[0], calibration, "prior-corrected", color)
    axes[0].plot([0, 1], [0, 1], color="#9aa0a6", ls="--", lw=1.0, label="perfect")
    axes[0].set_xlabel("mean predicted probability")
    axes[0].set_ylabel("observed positive rate")
    axes[0].set_xlim(0, 1)
    axes[0].set_ylim(0, 1)
    axes[0].set_title("reliability (prior-corrected)")
    axes[0].grid(alpha=0.25)
    axes[0].legend(fontsize=8, loc="upper left")
    axes[0].text(
        0.02,
        0.97,
        f"ECE {calibration['ece']:.4f}\nBrier {calibration['brier']:.4f}",
        transform=axes[0].transAxes,
        va="top",
        fontsize=9,
        bbox={"facecolor": "white", "alpha": 0.8, "edgecolor": "none"},
    )

    positions = np.arange(len(calibration["bins"]))
    axes[1].bar(
        positions,
        [row["count"] for row in calibration["bins"]],
        color="#b35f2f",
        alpha=0.8,
    )
    axes[1].set_xlabel("probability bin")
    axes[1].set_ylabel("samples")
    axes[1].set_title("bin occupancy")
    axes[1].set_xticks(positions)
    axes[1].set_xticklabels(
        [f"{row['lower']:.1f}" for row in calibration["bins"]],
        rotation=45,
        fontsize=7,
    )
    axes[1].grid(axis="y", alpha=0.25)
    for axis in axes:
        axis.spines["top"].set_visible(False)
        axis.spines["right"].set_visible(False)
    fig.suptitle(title, fontsize=12)
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return


def make_plots(
    theme_dir: Path,
    title: str,
    raw: dict,
    corrected: dict,
    corrected_quantile: dict,
) -> None:
    _calibration_panel(
        theme_dir / "calibration_prior.png",
        f"{title} (uniform bins)",
        corrected,
        "#2f6db3",
    )
    _calibration_panel(
        theme_dir / "calibration_prior_quantile.png",
        f"{title} (quantile bins)",
        corrected_quantile,
        "#2f6db3",
    )

    fig, axis = plt.subplots(figsize=(6.2, 5.0))
    plot_reliability(axis, raw, f"raw (ECE {raw['ece']:.4f})", "#9aa0a6")
    plot_reliability(
        axis, corrected, f"prior-corrected (ECE {corrected['ece']:.4f})", "#2f6db3"
    )
    axis.plot([0, 1], [0, 1], color="#9aa0a6", ls="--", lw=1.0, label="perfect")
    axis.set_xlabel("mean predicted probability")
    axis.set_ylabel("observed positive rate")
    axis.set_xlim(0, 1)
    axis.set_ylim(0, 1)
    axis.set_title("raw vs prior-corrected")
    axis.grid(alpha=0.25)
    axis.legend(fontsize=8, loc="upper left")
    for spine in ("top", "right"):
        axis.spines[spine].set_visible(False)
    fig.tight_layout()
    fig.savefig(theme_dir / "calibration_compare.png", dpi=150)
    plt.close(fig)
    return


def main() -> int:
    args = parse_args()
    root = Path(args.root)
    output_dir = Path(args.output_dir) if args.output_dir else root
    rows: list[dict] = []
    for theme_dir in sorted(path for path in root.iterdir() if path.is_dir()):
        scores_path = theme_dir / "scores.npz"
        if not scores_path.exists():
            continue
        data = np.load(scores_path)
        scores = data["scores"].astype(np.float64)
        labels = data["labels"].astype(np.int64)
        prevalence = float(labels.mean())
        corrected = prior_correct(
            scores,
            target_prevalence=prevalence,
            training_prevalence=args.training_prevalence,
        )
        raw = calibration_bins(scores, labels, n_bins=args.bins)
        corrected_cal = calibration_bins(corrected, labels, n_bins=args.bins)
        corrected_quantile = calibration_bins(
            corrected, labels, n_bins=args.bins, strategy="quantile"
        )
        raw_metrics = binary_metrics(scores, labels)
        corrected_metrics = binary_metrics(corrected, labels)

        write_calibration_csv(theme_dir / "calibration_prior.csv", corrected_cal)
        write_calibration_csv(
            theme_dir / "calibration_prior_quantile.csv", corrected_quantile
        )
        payload = {
            "theme": theme_dir.name,
            "prevalence": prevalence,
            "training_prevalence": args.training_prevalence,
            "raw": {"ece": raw["ece"], "brier": raw["brier"]},
            "corrected": {
                "ece": corrected_cal["ece"],
                "brier": corrected_cal["brier"],
            },
            "corrected_quantile": {
                "ece": corrected_quantile["ece"],
                "brier": corrected_quantile["brier"],
            },
            "metrics_raw": raw_metrics,
            "metrics_corrected": corrected_metrics,
        }
        (theme_dir / "calibration_prior.json").write_text(
            json.dumps(payload, indent=2) + "\n"
        )
        make_plots(
            theme_dir,
            f"prior-corrected calibration - {theme_dir.name}",
            raw,
            corrected_cal,
            corrected_quantile,
        )

        rows.append(
            {
                "theme": theme_dir.name,
                "prevalence": prevalence,
                "positions": int(scores.size),
                "positives": int(labels.sum()),
                "pr_auc": raw_metrics["pr_auc"],
                "auroc": raw_metrics["auroc"],
                "raw_ece": raw["ece"],
                "prior_ece": corrected_cal["ece"],
                "raw_brier": raw["brier"],
                "prior_brier": corrected_cal["brier"],
                "raw_threshold": raw_metrics["threshold"],
                "prior_threshold": corrected_metrics["threshold"],
                "f1": raw_metrics["f1"],
            }
        )

    rows.sort(key=lambda row: row["pr_auc"], reverse=True)
    manifest = output_dir / "calibration_prior_manifest.csv"
    with manifest.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    print(f"wrote {manifest} for {len(rows)} themes")
    for row in rows[:5]:
        print(
            f"{row['theme']:<20} raw ECE {row['raw_ece']:.4f} -> "
            f"corrected {row['prior_ece']:.4f}; "
            f"Brier {row['raw_brier']:.4f} -> {row['prior_brier']:.4f}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
