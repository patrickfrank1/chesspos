"""Choose a global training length from per-epoch validation histories.

Reads ``<root>/<theme>/history.json`` files written by
``train_puzzle_classifier.py`` during the 10-epoch study. For each theme it
finds the first epoch after which the marginal PR-AUC gain drops below a
threshold; the global recommendation adds one epoch to the aggregate knee.

    PYTHONPATH=. python3 scripts/analysis/choose_epochs.py \
        --root data/models/theme_epoch_study
"""

from __future__ import annotations

import argparse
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
        "--pr-threshold",
        type=float,
        default=0.005,
        help="Marginal PR-AUC below this counts as diminishing returns",
    )
    parser.add_argument(
        "--auroc-threshold",
        type=float,
        default=0.002,
        help="Marginal AUROC below this counts as diminishing returns",
    )
    return parser.parse_args()


def load_histories(root: Path) -> dict[str, list[dict]]:
    histories: dict[str, list[dict]] = {}
    for path in sorted(root.glob("*/history.json")):
        records = json.loads(path.read_text())
        records = sorted(records, key=lambda row: int(row["epoch"]))
        if records:
            histories[path.parent.name] = records
    return histories


def knee_epoch(
    history: list[dict],
    pr_threshold: float,
    auroc_threshold: float,
) -> int:
    pr = np.asarray([float(row["pr_auc"]) for row in history])
    auroc = np.asarray([float(row["auroc"]) for row in history])
    if pr.size < 2:
        return int(history[-1]["epoch"])
    for index in range(1, pr.size):
        pr_gain = pr[index] - pr[index - 1]
        auroc_gain = auroc[index] - auroc[index - 1]
        if pr_gain < pr_threshold and auroc_gain < auroc_threshold:
            return int(history[index - 1]["epoch"])
    return int(history[-1]["epoch"])


def summarise(
    histories: dict[str, list[dict]],
    pr_threshold: float,
    auroc_threshold: float,
) -> list[dict]:
    rows: list[dict] = []
    for theme, history in histories.items():
        pr = [float(row["pr_auc"]) for row in history]
        auroc = [float(row["auroc"]) for row in history]
        knee = knee_epoch(history, pr_threshold, auroc_threshold)
        best_index = int(np.argmax(pr))
        rows.append(
            {
                "theme": theme,
                "epochs": len(history),
                "knee_epoch": knee,
                "recommended_epochs": min(knee + 1, int(history[-1]["epoch"])),
                "best_epoch": int(history[best_index]["epoch"]),
                "best_pr_auc": pr[best_index],
                "best_auroc": auroc[best_index],
                "final_pr_auc": pr[-1],
                "final_auroc": auroc[-1],
                "pr_auc": pr,
                "auroc": auroc,
            }
        )
    return rows


def write_outputs(rows: list[dict], output_dir: Path) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "epoch_selection.json").write_text(json.dumps(rows, indent=2) + "\n")

    lines = [
        "# Epoch selection",
        "",
        "| theme | epochs run | knee | recommended | best epoch | best PR-AUC | best AUROC |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for row in rows:
        lines.append(
            f"| {row['theme']} | {row['epochs']} | {row['knee_epoch']} | "
            f"{row['recommended_epochs']} | {row['best_epoch']} | "
            f"{row['best_pr_auc']:.4f} | {row['best_auroc']:.4f} |"
        )
    recommendations = [row["recommended_epochs"] for row in rows]
    global_recommendation = int(round(float(np.percentile(recommendations, 75))))
    lines.extend(
        [
            "",
            f"75th-percentile recommendation: **{global_recommendation} epochs**",
            f"all recommendations: {sorted(recommendations)}",
        ]
    )
    (output_dir / "epoch_selection.md").write_text("\n".join(lines) + "\n")

    fig, axes = plt.subplots(1, 2, figsize=(12.5, 5.2))
    for row in rows:
        epochs = np.arange(1, len(row["pr_auc"]) + 1)
        axes[0].plot(epochs, row["pr_auc"], marker="o", lw=1.4, label=row["theme"])
        axes[1].plot(epochs, row["auroc"], marker="o", lw=1.4, label=row["theme"])
        axes[0].axvline(row["recommended_epochs"], color="0.7", lw=0.6, ls=":")
    axes[0].set_xlabel("epoch")
    axes[0].set_ylabel("validation PR-AUC")
    axes[0].set_title("PR-AUC by epoch")
    axes[1].set_xlabel("epoch")
    axes[1].set_ylabel("validation AUROC")
    axes[1].set_title("AUROC by epoch")
    for axis in axes:
        axis.grid(alpha=0.25)
        axis.spines["top"].set_visible(False)
        axis.spines["right"].set_visible(False)
    axes[0].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(output_dir / "epoch_curves.png", dpi=150)
    plt.close(fig)
    print(f"wrote epoch selection for {len(rows)} themes to {output_dir}")
    print(f"recommendation: {global_recommendation} epochs (75th percentile + 1)")
    return


def main() -> int:
    args = parse_args()
    root = Path(args.root)
    output_dir = Path(args.output_dir) if args.output_dir else root / "epoch_selection"
    histories = load_histories(root)
    if not histories:
        raise SystemExit(f"no history.json files under {root}")
    rows = summarise(histories, args.pr_threshold, args.auroc_threshold)
    rows.sort(key=lambda row: row["theme"])
    write_outputs(rows, output_dir)
    for row in rows:
        print(
            f"{row['theme']:<20} knee={row['knee_epoch']:2d} "
            f"recommended={row['recommended_epochs']:2d} "
            f"best={row['best_epoch']:2d} "
            f"PR-AUC {row['best_pr_auc']:.4f} AUROC {row['best_auroc']:.4f}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
