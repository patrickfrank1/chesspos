"""Choose a batch size from the low-data A/B histories.

Compares ``<root>/b<batch>/<theme>/history.json`` files. The selection metric is
the mean best-epoch PR-AUC across themes; ties inside ``--tie-tolerance`` go to
the preferred (faster) batch.

    PYTHONPATH=. python3 scripts/analysis/choose_batch.py \
        --root data/models/theme_batch_ab_lowdata/dropout01
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", required=True)
    parser.add_argument("--batches", nargs="+", default=["256", "64"])
    parser.add_argument("--tie-tolerance", type=float, default=0.005)
    parser.add_argument("--prefer", default="256")
    parser.add_argument("--output-dir", default=None)
    return parser.parse_args()


def load_arm(root: Path, batch: str) -> dict[str, list[dict]]:
    arm: dict[str, list[dict]] = {}
    for path in sorted((root / f"b{batch}").glob("*/history.json")):
        history = sorted(json.loads(path.read_text()), key=lambda row: row["epoch"])
        if history:
            arm[path.parent.name] = history
    return arm


def summarize_arm(arm: dict[str, list[dict]]) -> dict:
    per_theme = {}
    for theme, history in arm.items():
        pr = np.asarray([float(row["pr_auc"]) for row in history])
        auroc = np.asarray([float(row["auroc"]) for row in history])
        best = int(np.argmax(pr))
        per_theme[theme] = {
            "epochs": len(history),
            "best_epoch": int(history[best]["epoch"]),
            "best_pr_auc": float(pr[best]),
            "best_auroc": float(auroc[best]),
            "mean_pr_auc": float(pr.mean()),
            "mean_auroc": float(auroc.mean()),
        }
    return {
        "themes": per_theme,
        "mean_best_pr_auc": float(
            np.mean([row["best_pr_auc"] for row in per_theme.values()])
        )
        if per_theme
        else float("nan"),
        "mean_best_auroc": float(
            np.mean([row["best_auroc"] for row in per_theme.values()])
        )
        if per_theme
        else float("nan"),
    }


def choose(
    summaries: dict[str, dict], tie_tolerance: float, prefer: str
) -> tuple[str, str]:
    ranked = sorted(
        summaries.items(), key=lambda item: item[1]["mean_best_pr_auc"], reverse=True
    )
    best_batch, best_summary = ranked[0]
    for batch, summary in ranked[1:]:
        if (
            best_summary["mean_best_pr_auc"] - summary["mean_best_pr_auc"]
            <= tie_tolerance
        ):
            if prefer in summaries:
                return prefer, "tie inside tolerance; preferred batch"
            return best_batch, "tie inside tolerance"
        break
    return best_batch, "higher mean best-epoch PR-AUC"


def main() -> int:
    args = parse_args()
    root = Path(args.root)
    output_dir = Path(args.output_dir) if args.output_dir else root / "batch_selection"
    summaries = {batch: summarize_arm(load_arm(root, batch)) for batch in args.batches}
    for batch, summary in summaries.items():
        if not summary["themes"]:
            raise SystemExit(f"no histories for batch {batch} under {root}")
    chosen, reason = choose(summaries, args.tie_tolerance, args.prefer)

    output_dir.mkdir(parents=True, exist_ok=True)
    payload = {
        "root": str(root),
        "chosen_batch": chosen,
        "reason": reason,
        "ties_prefer": args.prefer,
        "tie_tolerance": args.tie_tolerance,
        "summaries": summaries,
    }
    (output_dir / "batch_selection.json").write_text(
        json.dumps(payload, indent=2) + "\n"
    )

    lines = [
        "# Batch-size A/B selection",
        "",
        f"Chosen batch: **{chosen}** ({reason})",
        "",
        "| batch | themes | mean best PR-AUC | mean best AUROC |",
        "|---|---:|---:|---:|",
    ]
    for batch, summary in sorted(summaries.items()):
        lines.append(
            f"| {batch} | {len(summary['themes'])} | "
            f"{summary['mean_best_pr_auc']:.4f} | {summary['mean_best_auroc']:.4f} |"
        )
    lines.extend(["", "## Per theme", ""])
    for batch, summary in sorted(summaries.items()):
        lines.append(f"### batch {batch}")
        lines.append("")
        lines.append("| theme | best epoch | best PR-AUC | best AUROC | mean PR-AUC |")
        lines.append("|---|---:|---:|---:|---:|")
        for theme, row in sorted(summary["themes"].items()):
            lines.append(
                f"| {theme} | {row['best_epoch']} | {row['best_pr_auc']:.4f} | "
                f"{row['best_auroc']:.4f} | {row['mean_pr_auc']:.4f} |"
            )
        lines.append("")
    (output_dir / "batch_selection.md").write_text("\n".join(lines) + "\n")
    print(f"chosen batch: {chosen} ({reason})")
    for batch, summary in sorted(summaries.items()):
        print(
            f"  batch {batch}: mean best PR-AUC {summary['mean_best_pr_auc']:.4f} "
            f"AUROC {summary['mean_best_auroc']:.4f}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
