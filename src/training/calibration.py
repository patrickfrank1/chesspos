from __future__ import annotations

import numpy as np


def calibration_bins(
    scores: np.ndarray | list[float],
    labels: np.ndarray | list[int],
    n_bins: int = 10,
    strategy: str = "uniform",
) -> dict:
    """Reliability bins, expected calibration error and Brier score.

    ``strategy="uniform"`` uses equal-width probability bins (the default,
    comparable across themes). ``strategy="quantile"`` uses equal-count bins,
    which are more informative when the model is concentrated near zero.
    """
    scores = np.asarray(scores, dtype=np.float64)
    labels = np.asarray(labels, dtype=np.float64)
    if scores.shape != labels.shape:
        raise ValueError("scores and labels must have the same shape")
    if scores.size == 0:
        raise ValueError("cannot calibrate an empty set")
    if n_bins <= 0:
        raise ValueError("n_bins must be positive")
    if strategy not in ("uniform", "quantile"):
        raise ValueError("strategy must be 'uniform' or 'quantile'")

    if strategy == "uniform":
        edges = np.linspace(0.0, 1.0, n_bins + 1)
    else:
        edges = np.quantile(scores, np.linspace(0.0, 1.0, n_bins + 1))
    bin_ids = np.clip(np.digitize(scores, edges[1:-1]), 0, n_bins - 1)
    rows: list[dict] = []
    total = scores.size
    ece = 0.0
    for index in range(n_bins):
        mask = bin_ids == index
        count = int(mask.sum())
        row = {
            "bin": index,
            "lower": float(edges[index]),
            "upper": float(edges[index + 1]),
            "count": count,
            "mean_score": float(scores[mask].mean()) if count else 0.0,
            "positive_rate": float(labels[mask].mean()) if count else 0.0,
        }
        rows.append(row)
        if count:
            ece += count / total * abs(row["positive_rate"] - row["mean_score"])

    brier = float(np.mean((scores - labels) ** 2))
    return {
        "n_bins": n_bins,
        "bins": rows,
        "ece": float(ece),
        "brier": brier,
    }


def select_error_analysis(
    scores: np.ndarray | list[float],
    labels: np.ndarray | list[int],
    puzzle_ids: np.ndarray | list[str],
    threshold: float,
    hard_fraction: float = 0.10,
) -> dict:
    """Rows for false positives, false negatives and the hardest examples.

    ``hard_fraction`` selects the examples whose probability is closest to
    0.5, including correct classifications. The returned ``rows`` is the union
    of the three groups, with boolean flags so overlapping examples appear
    once.
    """
    scores = np.asarray(scores, dtype=np.float64)
    labels = np.asarray(labels, dtype=np.int64)
    puzzle_ids = np.asarray(puzzle_ids)
    if scores.shape != labels.shape or scores.shape != puzzle_ids.shape:
        raise ValueError("scores, labels and puzzle_ids must have the same shape")
    if scores.size == 0:
        raise ValueError("cannot analyse an empty set")
    if not 0 <= hard_fraction <= 1:
        raise ValueError("hard_fraction must be in [0, 1]")

    predictions = scores >= threshold
    false_positive = (labels == 0) & predictions
    false_negative = (labels == 1) & ~predictions
    distance = np.abs(scores - 0.5)
    hard_count = max(1, int(round(hard_fraction * scores.size)))
    hard_indices = np.argsort(distance, kind="stable")[:hard_count]
    hardest = np.zeros(scores.size, dtype=bool)
    hardest[hard_indices] = True

    rows: list[dict] = []
    for index in range(scores.size):
        is_fp = bool(false_positive[index])
        is_fn = bool(false_negative[index])
        is_hard = bool(hardest[index])
        if not (is_fp or is_fn or is_hard):
            continue
        if is_fp:
            kind = "false_positive"
        elif is_fn:
            kind = "false_negative"
        elif labels[index] == 1:
            kind = "true_positive"
        else:
            kind = "true_negative"
        rows.append(
            {
                "puzzle_id": str(puzzle_ids[index]),
                "score": float(scores[index]),
                "label": int(labels[index]),
                "threshold": float(threshold),
                "distance_to_half": float(distance[index]),
                "kind": kind,
                "is_false_positive": is_fp,
                "is_false_negative": is_fn,
                "is_hardest_10pct": is_hard,
            }
        )
    return {
        "threshold": float(threshold),
        "hard_fraction": float(hard_fraction),
        "hard_count": int(hard_count),
        "false_positive_count": int(false_positive.sum()),
        "false_negative_count": int(false_negative.sum()),
        "rows": rows,
    }


def prior_correct(
    scores: np.ndarray | list[float],
    target_prevalence: float,
    training_prevalence: float = 0.5,
) -> np.ndarray:
    """Shift balanced-training probabilities to a target prevalence.

    The classifier is trained on a 50/50 sample, so its sigmoid is a posterior
    for that training prior. Add the target-vs-training log-odds shift to
    recover probabilities for the natural (or deployment) prevalence. Ranking
    is unchanged.
    """
    if not 0 < target_prevalence < 1:
        raise ValueError("target_prevalence must be in (0, 1)")
    if not 0 < training_prevalence < 1:
        raise ValueError("training_prevalence must be in (0, 1)")
    scores = np.asarray(scores, dtype=np.float64)
    clipped = np.clip(scores, 1e-12, 1 - 1e-12)
    logits = np.log(clipped / (1.0 - clipped))
    shift = np.log(target_prevalence / (1.0 - target_prevalence)) - np.log(
        training_prevalence / (1.0 - training_prevalence)
    )
    return 1.0 / (1.0 + np.exp(-(logits + shift)))
