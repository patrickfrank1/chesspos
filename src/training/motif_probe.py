"""Held-out motif learning probe for Gate G1.

The gradient gate only shows that the auxiliary term carries signal into the
shared parameters; it does not show that the readout learns. This probe scores
the binary motif features with a rank-based AUC on a clean (gold-token) pass,
so masking cannot change the measurement and every position in the window is
scored. Supervised features and the ten held-out motifs are reported
separately, and per-family means show which motif groups learn.
"""

from __future__ import annotations

from collections.abc import Iterable, Sequence

import numpy as np
import torch
from torch import nn

from src.dataset.motifs import MotifKind
from src.modeling.autoencoder.model import restoration_targets
from src.modeling.autoencoder.motif_readout import MotifLayout
from src.training.objectives import unwrap_model
from src.training.puzzle_metrics import auroc


def summarize_channel_aucs(
    scores: np.ndarray,
    labels: np.ndarray,
    held_out: np.ndarray,
    names: Sequence[str],
    min_positives: int = 4,
) -> dict[str, float]:
    """Average per-channel AUCs, splitting supervised and held-out features.

    ``scores`` and ``labels`` are ``[positions, channels]``; ``held_out`` and
    ``names`` are per channel. Channels without both classes (or with fewer
    than ``min_positives`` of either) are skipped. Averages over an empty set
    are ``NaN``.
    """
    scores = np.asarray(scores, dtype=np.float64)
    labels = np.asarray(labels)
    held_out = np.asarray(held_out).astype(bool)
    if scores.ndim != 2:
        raise ValueError("scores must be two-dimensional")
    if labels.shape != scores.shape:
        raise ValueError("labels must match the scores shape")
    if held_out.shape != (scores.shape[1],):
        raise ValueError("held_out must have one entry per channel")
    if len(names) != scores.shape[1]:
        raise ValueError("names must have one entry per channel")

    supervised: list[float] = []
    heldout: list[float] = []
    families: dict[str, list[float]] = {}
    for index in range(scores.shape[1]):
        column = labels[:, index] >= 0.5
        positives = int(column.sum())
        negatives = int(column.size - positives)
        if positives < min_positives or negatives < min_positives:
            continue
        channel_auc = auroc(scores[:, index], column.astype(np.int64))
        if held_out[index]:
            heldout.append(channel_auc)
        else:
            supervised.append(channel_auc)
            family = str(names[index]).split("-", 1)[0]
            families.setdefault(family, []).append(channel_auc)

    summary: dict[str, float] = {
        "macro_auc": float(np.mean(supervised)) if supervised else float("nan"),
        "share_above_chance": (
            float(np.mean([value > 0.5 for value in supervised]))
            if supervised
            else float("nan")
        ),
        "n_features": float(len(supervised)),
        "heldout_macro_auc": (float(np.mean(heldout)) if heldout else float("nan")),
        "heldout_share_above_chance": (
            float(np.mean([value > 0.5 for value in heldout]))
            if heldout
            else float("nan")
        ),
        "heldout_n_features": float(len(heldout)),
    }
    for family, values in families.items():
        summary[f"family_{family}_auc"] = float(np.mean(values))
    return summary


def _binary_target_channels(layout: MotifLayout) -> torch.Tensor:
    """Schema channel ids of the binary scalar logits, in logit order.

    ``motif_targets`` is stored in schema channel order, while the readout
    logits are ordered by scalar position. Selecting targets with the scalar
    positions silently pairs every feature with another feature's label (the
    two agree for only 4 of the 120 binary channels).
    """
    positions, _ = _binary_channels(layout)
    return layout.scalar_channels[torch.tensor(positions, dtype=torch.long)].long()


def _binary_channels(layout: MotifLayout) -> tuple[list[int], list[str]]:
    """Return binary channel positions in the scalar logits, plus their names.

    The readout's logits are ordered by ``layout.scalar_channels`` (compacted),
    not by schema channel id. Selecting logits with schema ids silently
    misaligns predictions and targets; use the scalar positions here. Targets
    must be selected with :func:`_binary_target_channels`, not with these
    positions.
    """
    indices: list[int] = []
    names: list[str] = []
    for position, kind in enumerate(layout.scalar_kinds):
        if kind is not MotifKind.BINARY:
            continue
        indices.append(position)
        names.append(layout.schema.channels[int(layout.scalar_channels[position])].name)
    return indices, names


def motif_probe(
    model: nn.Module,
    batches: Iterable[dict[str, torch.Tensor]],
    device: torch.device,
    *,
    bf16: bool = False,
    min_positives: int = 4,
    supervise_held_out: bool = False,
) -> dict[str, float]:
    """Score binary motif features with AUC on a clean pass over ``batches``.

    When ``supervise_held_out`` is set every channel is part of the supervised
    macro: the schema still marks the ten formerly held-out motifs, but the
    probe no longer treats them as an untrained generalisation set.
    """
    encoder = unwrap_model(model)
    if encoder.motif is None:
        raise ValueError("model was built without a motif head")
    layout = encoder.motif.layout
    channel_list, names = _binary_channels(layout)
    binary = torch.tensor(channel_list, dtype=torch.long)
    target_channels = _binary_target_channels(layout)
    held_out = layout.scalar_held_out.cpu()[binary].numpy()
    if supervise_held_out:
        held_out = np.zeros_like(held_out)

    was_training = encoder.training
    encoder.eval()
    scores: list[torch.Tensor] = []
    labels: list[torch.Tensor] = []
    try:
        with (
            torch.no_grad(),
            torch.autocast(
                device_type=device.type,
                dtype=torch.bfloat16,
                enabled=bf16 and device.type == "cuda",
            ),
        ):
            for batch in batches:
                if "motif_targets" not in batch:
                    raise ValueError("motif probe requires feature targets")
                tokens = batch["tokens"].to(device)
                segment_ids = batch["segment_ids"].to(device)
                padding_mask = batch["padding_mask"].to(device)
                gold = restoration_targets(tokens, batch["targets"].to(device))
                if getattr(encoder.config, "motif_input", "latent") == "position":
                    features = encoder.encode_positions(gold, segment_ids, padding_mask)
                else:
                    features = encoder.encode_latent(gold, segment_ids, padding_mask)
                predictions = encoder.predict_motifs(features, segment_ids)
                channels = binary.to(device)
                logits = predictions.logits.index_select(-1, channels)
                slots = logits.shape[1]
                targets = (
                    batch["motif_targets"][:, :slots]
                    .to(device)
                    .index_select(-1, target_channels.to(device))
                )
                mask = batch["motif_mask"][:, :slots].to(device).bool()
                include = predictions.valid & mask
                scores.append(torch.sigmoid(logits)[include].float().cpu())
                labels.append((targets[include] >= 0.5).float().cpu())
    finally:
        encoder.train(was_training)

    if not scores:
        raise ValueError("motif probe needs at least one batch")
    stacked_scores = torch.cat(scores, dim=0).numpy()
    stacked_labels = torch.cat(labels, dim=0).numpy()
    return summarize_channel_aucs(
        stacked_scores,
        stacked_labels,
        held_out,
        names,
        min_positives=min_positives,
    )
