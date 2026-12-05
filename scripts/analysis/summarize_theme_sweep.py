"""Aggregate per-theme binary-classifier metrics into tables and figures.

Reads ``<root>/<theme>/metrics.json`` files written by
``scripts/eval/eval_sacrifice_positions.py --metrics-output`` and writes:

- ``summary.csv`` / ``summary.md`` / ``summary.json``
- ``summary_pr_auc.png`` (sorted PR-AUC bars, with prevalence)
- ``summary_auroc.png`` (sorted AUROC bars)
- ``summary_scatter.png`` (PR-AUC and AUROC versus prevalence)

    PYTHONPATH=. python3 scripts/analysis/summarize_theme_sweep.py \
        --root data/models/downstream_finetune/ae8x4_themes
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


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", required=True)
    parser.add_argument("--output-dir", default=None)
    parser.add_argument(
        "--min-positives",
        type=int,
        default=1,
        help="Drop themes with fewer validation positives from the figures",
    )
    return parser.parse_args()


def load_records(root: Path) -> list[dict]:
    records: list[dict] = []
    for path in sorted(root.glob("*/metrics.json")):
        payload = json.loads(path.read_text())
        metrics = payload.get("metrics", {})
        theme = payload.get("theme") or path.parent.name
        prevalence = float(payload.get("prevalence", 0.0))
        pr_auc = float(metrics.get("pr_auc", float("nan")))
        calibration = payload.get("calibration", {})
        errors = payload.get("error_analysis", {})
        records.append(
            {
                "theme": theme,
                "prevalence": prevalence,
                "positions": int(payload.get("positions", 0)),
                "positives": int(payload.get("positives", 0)),
                "pr_auc": pr_auc,
                "pr_auc_lift": pr_auc / prevalence if prevalence > 0 else float("nan"),
                "auroc": float(metrics.get("auroc", float("nan"))),
                "f1": float(metrics.get("f1", float("nan"))),
                "precision": float(metrics.get("precision", float("nan"))),
                "recall": float(metrics.get("recall", float("nan"))),
                "accuracy": float(metrics.get("accuracy", float("nan"))),
                "threshold": float(metrics.get("threshold", float("nan"))),
                "ece": float(calibration.get("ece", float("nan"))),
                "brier": float(calibration.get("brier", float("nan"))),
                "false_positives": int(errors.get("false_positive_count", 0)),
                "false_negatives": int(errors.get("false_negative_count", 0)),
                "hard_count": int(errors.get("hard_count", 0)),
                "checkpoint": payload.get("checkpoint", ""),
            }
        )
    return records


def sort_records(records: list[dict]) -> list[dict]:
    return sorted(records, key=lambda row: row["pr_auc"], reverse=True)


def write_tables(records: list[dict], output_dir: Path) -> None:
    columns = [
        "theme",
        "prevalence",
        "positives",
        "positions",
        "pr_auc",
        "pr_auc_lift",
        "auroc",
        "f1",
        "precision",
        "recall",
        "accuracy",
        "threshold",
        "ece",
        "brier",
        "false_positives",
        "false_negatives",
        "hard_count",
    ]
    output_dir.mkdir(parents=True, exist_ok=True)
    with (output_dir / "summary.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns, extrasaction="ignore")
        writer.writeheader()
        for row in records:
            writer.writerow(row)

    lines = [
        "# Puzzle-theme classifier sweep",
        "",
        "| theme | prevalence | val positives | PR-AUC | PR-AUC / prevalence | AUROC | F1 | ECE | Brier | FP | FN |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for row in records:
        lines.append(
            f"| {row['theme']} | {row['prevalence']:.4%} | {row['positives']} | "
            f"{row['pr_auc']:.4f} | {row['pr_auc_lift']:.2f}x | "
            f"{row['auroc']:.4f} | {row['f1']:.4f} | "
            f"{row['ece']:.4f} | {row['brier']:.4f} | "
            f"{row['false_positives']} | {row['false_negatives']} |"
        )
    (output_dir / "summary.md").write_text("\n".join(lines) + "\n")
    (output_dir / "summary.json").write_text(
        json.dumps(sort_records(records), indent=2) + "\n"
    )
    return


def _bar_panel(axis, records: list[dict], key: str, title: str, color: str) -> None:
    themes = [row["theme"] for row in records]
    values = np.asarray([row[key] for row in records], dtype=np.float64)
    positions = np.arange(len(records))
    axis.barh(positions, values, color=color, height=0.8)
    axis.set_yticks(positions)
    axis.set_yticklabels(themes, fontsize=5.5)
    axis.invert_yaxis()
    axis.set_xlim(0, max(1.0, float(np.nanmax(values)) * 1.05))
    axis.set_xlabel(key.replace("_", " ").upper())
    axis.set_title(title, fontsize=10)
    axis.grid(axis="x", alpha=0.25)
    axis.spines["top"].set_visible(False)
    axis.spines["right"].set_visible(False)
    for position, value in zip(positions, values):
        axis.text(value, position, f" {value:.3f}", va="center", fontsize=5)
    return


def write_figures(records: list[dict], output_dir: Path, min_positives: int) -> None:
    plotted = [row for row in records if row["positives"] >= min_positives]
    if not plotted:
        return

    height = max(8.0, 0.22 * len(plotted) + 2)
    fig, axis = plt.subplots(figsize=(10, height))
    _bar_panel(axis, plotted, "pr_auc", "PR-AUC by theme", "#2f6db3")
    fig.tight_layout()
    fig.savefig(output_dir / "summary_pr_auc.png", dpi=150)
    plt.close(fig)

    fig, axis = plt.subplots(figsize=(10, height))
    _bar_panel(axis, plotted, "auroc", "AUROC by theme", "#b35f2f")
    fig.tight_layout()
    fig.savefig(output_dir / "summary_auroc.png", dpi=150)
    plt.close(fig)

    prevalence = np.asarray([row["prevalence"] for row in plotted])
    pr_auc = np.asarray([row["pr_auc"] for row in plotted])
    auroc = np.asarray([row["auroc"] for row in plotted])
    fig, axes = plt.subplots(1, 2, figsize=(12, 5.2))
    axes[0].scatter(prevalence, pr_auc, s=30, alpha=0.8, color="#2f6db3")
    axes[0].set_xscale("log")
    axes[0].set_xlabel("validation prevalence (log scale)")
    axes[0].set_ylabel("PR-AUC")
    axes[0].set_title("PR-AUC versus prevalence")
    axes[0].grid(alpha=0.25)
    axes[1].scatter(prevalence, auroc, s=30, alpha=0.8, color="#b35f2f")
    axes[1].set_xscale("log")
    axes[1].set_xlabel("validation prevalence (log scale)")
    axes[1].set_ylabel("AUROC")
    axes[1].set_title("AUROC versus prevalence")
    axes[1].grid(alpha=0.25)
    for axis in axes:
        axis.spines["top"].set_visible(False)
        axis.spines["right"].set_visible(False)
    fig.tight_layout()
    fig.savefig(output_dir / "summary_scatter.png", dpi=150)
    plt.close(fig)
    return


def main() -> int:
    args = parse_args()
    root = Path(args.root)
    output_dir = Path(args.output_dir) if args.output_dir else root
    records = sort_records(load_records(root))
    if not records:
        raise SystemExit(f"no metrics.json files under {root}")
    write_tables(records, output_dir)
    write_figures(records, output_dir, args.min_positives)
    print(f"wrote summary for {len(records)} themes to {output_dir}")
    for row in records[:5]:
        print(
            f"top  {row['theme']:<20} PR-AUC {row['pr_auc']:.4f} "
            f"AUROC {row['auroc']:.4f} prevalence {row['prevalence']:.4%}"
        )
    for row in records[-5:]:
        print(
            f"low  {row['theme']:<20} PR-AUC {row['pr_auc']:.4f} "
            f"AUROC {row['auroc']:.4f} prevalence {row['prevalence']:.4%}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
