"""Compare s20m frozen/fine-tuned theme runs with the 8:4 sweep reference.

Reads ``history.json`` from each run directory (best PR-AUC epoch) and the
8:4 ``metrics.json`` files, then writes CSV and a markdown table.

Example:

    PYTHONPATH=. python3 scripts/analysis/compare_s20m_themes.py \
        --themes-root data/s20m_downstream/themes \
        --output-dir data/s20m_downstream/theme_comparison
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Any

THEMES = (
    "masterVsMaster",
    "superGM",
    "equality",
    "sacrifice",
    "opening",
    "pawnEndgame",
)

# Fallback reference values from docs/experiments/theme_classifier_sweep_2026-12-01.md
# for themes whose local metrics.json is not present.
REFERENCE_FALLBACK = {
    "sacrifice": {"prevalence": 0.07496, "auroc": 0.9030, "pr_auc": 0.5845},
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--themes-root", default="data/s20m_downstream/themes")
    parser.add_argument(
        "--baseline-dir", default="data/eval/theme_finetune_15ep_dropout01"
    )
    parser.add_argument("--output-dir", default="data/s20m_downstream/theme_comparison")
    return parser.parse_args()


def _best_history(path: Path) -> dict[str, Any] | None:
    if not path.is_file():
        return None
    history = json.loads(path.read_text())
    if not history:
        return None
    return max(history, key=lambda row: row.get("pr_auc", float("-inf")))


def _reference(baseline_dir: Path, theme: str) -> dict[str, Any]:
    path = baseline_dir / theme / "metrics.json"
    if path.is_file():
        payload = json.loads(path.read_text())
        metrics = payload.get("metrics", {})
        return {
            "prevalence": float(payload.get("prevalence", float("nan"))),
            "auroc": float(metrics.get("auroc", float("nan"))),
            "pr_auc": float(metrics.get("pr_auc", float("nan"))),
        }
    return dict(REFERENCE_FALLBACK.get(theme, {}))


def main() -> int:
    args = parse_args()
    root = Path(args.themes_root)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    rows: list[dict[str, Any]] = []
    for theme in THEMES:
        reference = _reference(Path(args.baseline_dir), theme)
        frozen = _best_history(root / "frozen" / theme / "history.json")
        finetune = _best_history(root / "finetune" / theme / "history.json")
        rows.append(
            {
                "theme": theme,
                "prevalence": reference.get("prevalence", float("nan")),
                "frozen_auroc": frozen.get("auroc") if frozen else None,
                "frozen_pr_auc": frozen.get("pr_auc") if frozen else None,
                "frozen_f1": frozen.get("f1") if frozen else None,
                "finetune_auroc": finetune.get("auroc") if finetune else None,
                "finetune_pr_auc": finetune.get("pr_auc") if finetune else None,
                "finetune_f1": finetune.get("f1") if finetune else None,
                "reference_auroc": reference.get("auroc"),
                "reference_pr_auc": reference.get("pr_auc"),
            }
        )

    csv_path = output_dir / "comparison.csv"
    with csv_path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    lines = [
        "# s20m theme comparison",
        "",
        "| theme | prevalence | frozen AUROC | frozen PR-AUC | fine-tune AUROC | fine-tune PR-AUC | 8:4 AUROC | 8:4 PR-AUC |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for row in rows:

        def fmt(key: str, digits: int = 4) -> str:
            value = row.get(key)
            if value is None:
                return "—"
            return f"{value:.{digits}f}"

        lines.append(
            f"| {row['theme']} | {fmt('prevalence', 5)} | "
            f"{fmt('frozen_auroc')} | {fmt('frozen_pr_auc')} | "
            f"{fmt('finetune_auroc')} | {fmt('finetune_pr_auc')} | "
            f"{fmt('reference_auroc')} | {fmt('reference_pr_auc')} |"
        )
    markdown = "\n".join(lines) + "\n"
    (output_dir / "comparison.md").write_text(markdown)
    print(markdown, flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
