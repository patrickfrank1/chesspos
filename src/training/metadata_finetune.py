from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping, Sequence
from typing import Any, cast

import numpy as np
import torch
from sklearn.metrics import confusion_matrix, f1_score
from torch import nn

from src.modeling.masking import MaskingConfig
from src.training.score_metrics import regression_metrics
from src.training.window_dataset import WindowDatasetConfig

METADATA_TASKS: tuple[str, ...] = ("ratings", "length", "result")
METADATA_ARMS: tuple[str, ...] = ("frozen", "unfrozen")
METADATA_FEATURE_INPUTS: tuple[str, ...] = ("bottleneck", "bottleneck+motif")


def _as_float_array(values: Any) -> np.ndarray:
    return np.asarray(values, dtype=np.float32)


def _as_bool_array(values: Any) -> np.ndarray:
    return np.asarray(values, dtype=bool)


def ratings_targets(
    white_elo: Sequence[int] | np.ndarray,
    black_elo: Sequence[int] | np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Build normalised Elo targets and a per-side validity mask."""
    white = _as_float_array(white_elo).reshape(-1)
    black = _as_float_array(black_elo).reshape(-1)
    if white.shape != black.shape:
        raise ValueError("white_elo and black_elo must have the same shape")
    targets = np.stack(
        [(white - 1500.0) / 400.0, (black - 1500.0) / 400.0],
        axis=-1,
    ).astype(np.float32)
    mask = np.stack([white > 0.0, black > 0.0], axis=-1)
    return targets, mask


def length_targets(
    n_positions: Sequence[int] | np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Build log1p game-length targets in plies and an all-valid mask."""
    plies = _as_float_array(n_positions).reshape(-1, 1)
    if np.any(plies < 0):
        raise ValueError("n_positions must be non-negative")
    targets = np.log1p(plies).astype(np.float32)
    mask = np.ones_like(targets, dtype=bool)
    return targets, mask


def result_targets(
    result: Sequence[int] | np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Build integer result targets and mask the missing class (3)."""
    values = np.asarray(result, dtype=np.int64).reshape(-1)
    if np.any((values < 0) | (values > 3)):
        raise ValueError("result class must be in {0, 1, 2, 3}")
    return values, values != 3


def metadata_task_loss(
    task: str,
    prediction: torch.Tensor,
    target: torch.Tensor,
    mask: torch.Tensor,
) -> torch.Tensor:
    """Masked task loss using the loss conventions from the plan."""
    if task not in METADATA_TASKS:
        raise ValueError(
            f"unknown metadata task {task!r}; choose from {METADATA_TASKS}"
        )
    mask = mask.to(dtype=torch.bool)
    if task == "result":
        valid = mask.reshape(-1)
        if not bool(valid.any()):
            return prediction.sum() * 0.0
        logits = prediction.reshape(-1, prediction.shape[-1])[valid]
        labels = target.reshape(-1).to(device=prediction.device, dtype=torch.long)[
            valid
        ]
        return torch.nn.functional.cross_entropy(logits, labels)

    pred = prediction.to(dtype=torch.float32)
    gold = target.to(dtype=torch.float32, device=prediction.device)
    valid = mask.to(device=prediction.device)
    if pred.shape != gold.shape:
        raise ValueError("prediction and target shapes must match")
    if pred.shape != valid.shape:
        raise ValueError("mask shape must match prediction and target")
    squared = (pred - gold) ** 2
    masked = squared * valid.to(dtype=squared.dtype)
    return masked.sum() / valid.to(dtype=squared.dtype).sum().clamp_min(1.0)


def configure_metadata_arm(
    model: nn.Module,
    head: nn.Module,
    arm: str,
) -> None:
    """Configure trainable parameters and module modes for one screen arm."""
    if arm not in METADATA_ARMS:
        raise ValueError(f"unknown arm {arm!r}; choose from {METADATA_ARMS}")
    model.eval()
    for parameter in model.parameters():
        parameter.requires_grad = False
    for parameter in head.parameters():
        parameter.requires_grad = True

    if arm == "unfrozen":
        for module_name in ("encoder", "bottleneck"):
            module = cast(nn.Module, getattr(model, module_name))
            for parameter in module.parameters():
                parameter.requires_grad = True
            module.train()
    # The decoder is never used for metadata specialization and stays frozen.
    if hasattr(model, "decoder"):
        cast(nn.Module, getattr(model, "decoder")).eval()
    head.train()
    return


def combine_bottleneck_and_motifs(
    latent: torch.Tensor,
    motifs: torch.Tensor,
    mask: torch.Tensor,
) -> torch.Tensor:
    """Concatenate the window latent with mean-pooled per-position motifs."""
    if latent.ndim != 2:
        raise ValueError("latent must have shape [batch, dim]")
    if motifs.ndim != 3:
        raise ValueError("motifs must have shape [batch, positions, features]")
    if mask.ndim != 2:
        raise ValueError("mask must have shape [batch, positions]")
    if motifs.shape[0] != latent.shape[0] or mask.shape != motifs.shape[:2]:
        raise ValueError("batch/position dimensions must match")
    weights = mask.to(device=motifs.device, dtype=motifs.dtype).unsqueeze(-1)
    pooled = (motifs.to(torch.float32) * weights).sum(dim=1)
    pooled = pooled / weights.sum(dim=1).clamp_min(1.0)
    return torch.cat(
        [latent.to(device=pooled.device, dtype=torch.float32), pooled],
        dim=-1,
    )


def make_metadata_window_config(
    games: Sequence[Any],
    *,
    seed: int = 17,
    max_seq_len: int = 2048,
    max_segments: int = 30,
    p_single: float = 0.15,
    p_few: float = 0.09,
    motif_schema_hash: str | None = None,
) -> WindowDatasetConfig:
    """Build the deterministic clean-window config used for metadata models."""
    return WindowDatasetConfig(
        games=games,
        max_seq_len=max_seq_len,
        max_segments=max_segments,
        p_single=p_single,
        p_few=p_few,
        masking=MaskingConfig(),
        seed=seed,
        apply_masking=False,
        read_features=motif_schema_hash is not None,
        motif_schema_hash=motif_schema_hash,
    )


def _json_default(value: Any) -> Any:
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, np.ndarray):
        return value.tolist()
    raise TypeError(f"object of type {type(value).__name__} is not JSON serialisable")


def metadata_manifest_digest(entries: Sequence[Mapping[str, Any]]) -> str:
    """Return a stable SHA-256 digest of manifest entries, key-order free."""
    payload = json.dumps(
        list(entries),
        sort_keys=True,
        separators=(",", ":"),
        default=_json_default,
    )
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def _to_numpy(values: Any, dtype: Any | None = None) -> np.ndarray:
    if isinstance(values, torch.Tensor):
        array = values.detach().cpu().numpy()
    else:
        array = np.asarray(values)
    return array.astype(dtype, copy=False) if dtype is not None else array


def metadata_metrics(
    task: str,
    prediction: Any,
    target: Any,
    mask: Any,
) -> dict[str, float]:
    """Compute task metrics from normalised predictions/targets and masks."""
    if task not in METADATA_TASKS:
        raise ValueError(
            f"unknown metadata task {task!r}; choose from {METADATA_TASKS}"
        )
    mask_array = _to_numpy(mask, bool)

    if task == "result":
        logits = _to_numpy(prediction, np.float64).reshape(-1, 3)
        labels = _to_numpy(target, np.int64).reshape(-1)
        valid = mask_array.reshape(-1)
        if labels.shape[0] != logits.shape[0]:
            raise ValueError("prediction and target lengths must match")
        logits = logits[valid]
        labels = labels[valid]
        if labels.size == 0:
            return {
                "n": 0.0,
                "accuracy": float("nan"),
                "macro_f1": float("nan"),
                "draw_recall": float("nan"),
                "cross_entropy": float("nan"),
            }
        shifted = logits - logits.max(axis=1, keepdims=True)
        log_probs = shifted - np.log(np.exp(shifted).sum(axis=1, keepdims=True))
        probabilities = np.exp(log_probs)
        predicted = probabilities.argmax(axis=1)
        accuracy = float((predicted == labels).mean())
        macro_f1 = float(
            f1_score(
                labels,
                predicted,
                average="macro",
                labels=[0, 1, 2],
                zero_division=0,
            )
        )
        cross_entropy = float(-log_probs[np.arange(labels.size), labels].mean())
        matrix = confusion_matrix(labels, predicted, labels=[0, 1, 2])
        draw_actual = matrix[2].sum()
        draw_recall = float(matrix[2, 2] / draw_actual) if draw_actual else 0.0
        return {
            "n": float(labels.size),
            "accuracy": accuracy,
            "macro_f1": macro_f1,
            "draw_recall": draw_recall,
            "cross_entropy": cross_entropy,
        }

    if task == "ratings":
        values = _to_numpy(prediction, np.float64)
        gold = _to_numpy(target, np.float64)
        if values.ndim == 1:
            values = values.reshape(-1, 1)
        if gold.ndim == 1:
            gold = gold.reshape(-1, 1)
        if values.shape != gold.shape or values.shape[1] != 2:
            raise ValueError("ratings prediction and target must have shape [N, 2]")
        if mask_array.shape != values.shape:
            raise ValueError("mask must match ratings prediction shape")
        metrics: dict[str, float] = {}
        for index, colour in enumerate(("white", "black")):
            valid = mask_array[:, index]
            if not valid.any():
                for key in (
                    "mse",
                    "mae",
                    "rmse",
                    "r2",
                    "pearson",
                    "n",
                    "target_mean",
                    "prediction_mean",
                    "prediction_std",
                ):
                    metrics[f"{colour}_{key}"] = float("nan")
                metrics[f"{colour}_n"] = 0.0
                continue
            predicted_elo = values[valid, index] * 400.0 + 1500.0
            target_elo = gold[valid, index] * 400.0 + 1500.0
            colour_metrics = regression_metrics(predicted_elo, target_elo)
            for key, value in colour_metrics.items():
                metrics[f"{colour}_{key}"] = float(value)
        return metrics

    values = _to_numpy(prediction, np.float64).reshape(-1)
    gold = _to_numpy(target, np.float64).reshape(-1)
    valid = mask_array.reshape(-1)
    if values.shape != gold.shape or values.shape != valid.shape:
        raise ValueError("length prediction, target and mask shapes must match")
    if not valid.any():
        return {"n": 0.0, "plies_mae": float("nan"), "plies_r2": float("nan")}
    predicted_plies = np.expm1(values[valid])
    target_plies = np.expm1(gold[valid])
    length_metrics = regression_metrics(predicted_plies, target_plies)
    metrics = {"n": float(valid.sum())}
    for key, value in length_metrics.items():
        metrics[f"plies_{key}"] = float(value)
    return metrics


def build_metadata_checkpoint_manifest(
    *,
    task: str,
    arm: str,
    base_checkpoint: str,
    base_step: int,
    base_sha256: str,
    head_config: Mapping[str, Any],
    target_stats: Mapping[str, Any],
    window_protocol: Mapping[str, Any],
    metrics: Mapping[str, Any],
    feature_input: str = "bottleneck",
) -> dict[str, Any]:
    """Build the JSON-serialisable provenance manifest for a task checkpoint."""
    if task not in METADATA_TASKS:
        raise ValueError(
            f"unknown metadata task {task!r}; choose from {METADATA_TASKS}"
        )
    if arm not in METADATA_ARMS:
        raise ValueError(f"unknown arm {arm!r}; choose from {METADATA_ARMS}")
    if feature_input not in METADATA_FEATURE_INPUTS:
        raise ValueError(
            f"unknown feature input {feature_input!r}; "
            f"choose from {METADATA_FEATURE_INPUTS}"
        )
    return {
        "format_version": 1,
        "task": task,
        "arm": arm,
        "feature_input": feature_input,
        "base_checkpoint": base_checkpoint,
        "base_step": int(base_step),
        "base_sha256": base_sha256,
        "head_config": dict(head_config),
        "target_stats": dict(target_stats),
        "window_protocol": dict(window_protocol),
        "metrics": dict(metrics),
    }
