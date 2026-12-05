"""Score a sacrifice classifier on one position per held-out puzzle.

Saves per-sample probabilities so PR/ROC curves can be plotted without
re-training. The default position is `packed[0]`, the critical position where
the solver has to move.

    PYTHONPATH=. python3 scripts/eval/eval_sacrifice_positions.py \
        --checkpoint data/models/downstream_finetune/ae8x4/sacrifice_position/best.pt \
        --output data/models/downstream_finetune/ae8x4/sacrifice_position/scores.npz
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np
import torch

from src.dataset.puzzle_variants import (
    PuzzleVariantDataset,
    build_single_position_plan,
    load_puzzle_records,
    split_for_puzzle,
)
from src.run.classify_position import load_classifier
from src.run.train_puzzle_classifier import make_loader
from src.training.autocast import autocast_context
from src.training.calibration import calibration_bins, select_error_analysis
from src.training.puzzle_metrics import binary_metrics


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--data-dir", default="data/processed/puzzles")
    parser.add_argument("--theme", default="sacrifice")
    parser.add_argument(
        "--restrict-theme",
        default=None,
        help="Keep only rows where this parent theme column is 1",
    )
    parser.add_argument("--position-index", type=int, default=0)
    parser.add_argument("--val-ratio", type=float, default=0.1)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--num-workers", type=int, default=8)
    parser.add_argument("--amp", choices=("none", "bf16"), default="bf16")
    parser.add_argument("--output", required=True)
    parser.add_argument(
        "--metrics-output",
        default=None,
        help="Optional JSON path for the evaluation metrics",
    )
    parser.add_argument("--calibration-bins", type=int, default=10)
    parser.add_argument("--hard-fraction", type=float, default=0.10)
    parser.add_argument(
        "--threshold",
        type=float,
        default=None,
        help="Decision threshold for the error tables (default: validation-optimal F1)",
    )
    parser.add_argument("--device", default=None)
    return parser.parse_args()


@torch.no_grad()
def predict(model, loader, device: torch.device, amp: str) -> tuple[np.ndarray, ...]:
    scores: list[np.ndarray] = []
    labels: list[np.ndarray] = []
    puzzle_ids: list[str] = []
    for batch in loader:
        tokens = batch["tokens"].to(device, non_blocking=True)
        segment_ids = batch["segment_ids"].to(device, non_blocking=True)
        padding_mask = batch["padding_mask"].to(device, non_blocking=True)
        with autocast_context(device, amp):
            logits = model(tokens, segment_ids, padding_mask)
        scores.append(torch.sigmoid(logits).float().cpu().numpy())
        labels.append(batch["labels"].numpy())
        puzzle_ids.extend(batch["puzzle_ids"])
    return (
        np.concatenate(scores).astype(np.float32),
        np.concatenate(labels).astype(np.int8),
        np.asarray(puzzle_ids),
    )


ANALYSIS_COLUMNS = [
    "theme",
    "puzzle_id",
    "score",
    "label",
    "threshold",
    "distance_to_half",
    "kind",
    "is_false_positive",
    "is_false_negative",
    "is_hardest_10pct",
]


def write_csv(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=ANALYSIS_COLUMNS)
        writer.writeheader()
        writer.writerows(rows)
    return


def write_calibration(path: Path, calibration: dict) -> None:
    columns = ["bin", "lower", "upper", "count", "mean_score", "positive_rate"]
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns)
        writer.writeheader()
        writer.writerows(calibration["bins"])
    return


def main() -> int:
    args = parse_args()
    device = torch.device(
        args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    )
    records = load_puzzle_records(
        args.data_dir, args.theme, restrict_theme=args.restrict_theme
    )
    val = [
        record
        for record in records
        if split_for_puzzle(record.puzzle_id, args.val_ratio) == "val"
    ]
    del records
    plan = build_single_position_plan(val, args.position_index)
    loader = make_loader(
        PuzzleVariantDataset(val, plan),
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        device=device,
    )
    model = load_classifier(args.checkpoint, device)
    scores, labels, puzzle_ids = predict(model, loader, device, args.amp)
    metrics = binary_metrics(scores, labels)
    threshold = args.threshold if args.threshold is not None else metrics["threshold"]
    calibration = calibration_bins(scores, labels, n_bins=args.calibration_bins)
    analysis = select_error_analysis(
        scores,
        labels,
        puzzle_ids,
        threshold=threshold,
        hard_fraction=args.hard_fraction,
    )
    rows = analysis["rows"]
    for row in rows:
        row["theme"] = args.theme

    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(output, scores=scores, labels=labels, puzzle_ids=puzzle_ids)
    write_calibration(output.parent / "calibration.csv", calibration)
    (output.parent / "calibration.json").write_text(
        json.dumps(calibration, indent=2) + "\n"
    )
    write_csv(output.parent / "analysis.csv", rows)
    write_csv(
        output.parent / "false_positives.csv",
        sorted(
            [row for row in rows if row["is_false_positive"]],
            key=lambda row: row["score"],
            reverse=True,
        ),
    )
    write_csv(
        output.parent / "false_negatives.csv",
        sorted(
            [row for row in rows if row["is_false_negative"]],
            key=lambda row: row["score"],
        ),
    )
    write_csv(
        output.parent / "hardest_10pct.csv",
        sorted(
            [row for row in rows if row["is_hardest_10pct"]],
            key=lambda row: row["distance_to_half"],
        ),
    )
    payload = {
        "theme": args.theme,
        "restrict_theme": args.restrict_theme,
        "checkpoint": args.checkpoint,
        "position_index": args.position_index,
        "positions": int(scores.size),
        "positives": int(labels.sum()),
        "prevalence": float(labels.mean()) if labels.size else 0.0,
        "metrics": metrics,
        "calibration": calibration,
        "error_analysis": {
            "threshold": analysis["threshold"],
            "hard_fraction": analysis["hard_fraction"],
            "hard_count": analysis["hard_count"],
            "false_positive_count": analysis["false_positive_count"],
            "false_negative_count": analysis["false_negative_count"],
        },
    }
    if args.metrics_output is not None:
        metrics_path = Path(args.metrics_output)
        metrics_path.parent.mkdir(parents=True, exist_ok=True)
        metrics_path.write_text(json.dumps(payload, indent=2) + "\n")
    print(json.dumps(payload))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
