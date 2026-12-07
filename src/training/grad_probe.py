"""Gate G1 gradient-balance probe.

The motif objective adds a second loss term to a shared encoder. Equal loss
magnitude does not imply equal gradient signal, so the gate needs the two
terms' gradients measured separately at the shared parameters. The probe runs
on the raw (unwrapped, uncompiled) model, never accumulates into ``.grad`` and
restores the RNG state, so instrumenting a run cannot change its trajectory.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import torch
from torch import nn

from src.training.objectives import (
    AuxiliaryLossConfig,
    compute_training_loss_parts,
    unwrap_model,
)

PARAM_GROUPS = (
    "encoder",
    "bottleneck",
    "decoder",
    "head",
    "motif",
    "metadata_heads",
)


def _sum_squares(grads: Sequence[torch.Tensor | None]) -> torch.Tensor:
    total: torch.Tensor | None = None
    for grad in grads:
        if grad is None:
            continue
        term = grad.detach().float().pow(2).sum()
        total = term if total is None else total + term
    if total is None:
        return torch.zeros(())
    return total


def _sum_dot(
    left: Sequence[torch.Tensor | None],
    right: Sequence[torch.Tensor | None],
) -> torch.Tensor:
    total: torch.Tensor | None = None
    for a, b in zip(left, right, strict=True):
        if a is None or b is None:
            continue
        term = (a.detach().float() * b.detach().float()).sum()
        total = term if total is None else total + term
    if total is None:
        return torch.zeros(())
    return total


def summarize_gradients(
    reconstruction: Sequence[torch.Tensor | None],
    auxiliary: Sequence[torch.Tensor | None],
) -> dict[str, float]:
    """Norms, ratio and cosine of two per-parameter gradient lists.

    Entries correspond to the same parameter in both lists; ``None`` counts as
    a zero gradient for that parameter. A zero reconstruction gradient makes
    the ratio infinite (or zero when both vanish) and the cosine undefined,
    which is reported as zero.
    """
    if len(reconstruction) != len(auxiliary):
        raise ValueError("gradient lists must have the same length")
    recon_sq = _sum_squares(reconstruction)
    aux_sq = _sum_squares(auxiliary)
    recon_norm = float(recon_sq.sqrt())
    aux_norm = float(aux_sq.sqrt())
    if recon_norm == 0.0:
        ratio = float("inf") if aux_norm > 0.0 else 0.0
    else:
        ratio = aux_norm / recon_norm
    if recon_norm == 0.0 or aux_norm == 0.0:
        cosine = 0.0
    else:
        dot = float(_sum_dot(reconstruction, auxiliary))
        cosine = dot / (recon_norm * aux_norm)
    return {
        "recon_norm": recon_norm,
        "aux_norm": aux_norm,
        "ratio": ratio,
        "cosine": cosine,
    }


def slice_batch(batch: dict[str, Any], max_rows: int | None) -> dict[str, Any]:
    """Keep at most ``max_rows`` rows of a collated batch.

    The probe runs on a sub-batch so it never competes with the evaluation
    headroom on the primary GPU. Row-aligned tensors (including the nested
    metadata targets and ``start_index``) are sliced; everything else is kept.
    """
    if max_rows is None or max_rows <= 0:
        return batch
    tokens = batch.get("tokens")
    if not isinstance(tokens, torch.Tensor) or tokens.shape[0] <= max_rows:
        return batch
    rows = int(tokens.shape[0])
    sliced: dict[str, Any] = {}
    for key, value in batch.items():
        if (
            isinstance(value, torch.Tensor)
            and value.ndim >= 1
            and value.shape[0] == rows
        ):
            sliced[key] = value[:max_rows]
        elif isinstance(value, dict):
            sliced[key] = {
                name: (
                    item[:max_rows]
                    if isinstance(item, torch.Tensor)
                    and item.ndim >= 1
                    and item.shape[0] == rows
                    else item
                )
                for name, item in value.items()
            }
        else:
            sliced[key] = value
    return sliced


def _group_indices(named: Sequence[tuple[str, nn.Parameter]]) -> dict[str, list[int]]:
    groups: dict[str, list[int]] = {name: [] for name in PARAM_GROUPS}
    for index, (name, _) in enumerate(named):
        top = name.split(".", 1)[0]
        if top in groups:
            groups[top].append(index)
    return groups


def gradient_balance(
    model: nn.Module,
    batch: dict[str, Any],
    config: AuxiliaryLossConfig,
    step: int,
    *,
    max_rows: int | None = 8,
    bf16: bool = False,
    generator: torch.Generator | None = None,
) -> dict[str, float]:
    """Measure the reconstruction and auxiliary gradients at every group.

    Returns the global ``recon_norm``, ``aux_norm``, ``ratio`` and ``cosine``
    plus one ``*_<group>`` set per parameter group. ``ratio_normalized``
    removes alpha and the calibrated loss scales, so ramp steps are comparable
    with the final 50/50 share.
    """
    raw = unwrap_model(model)
    motif_config = config.motif
    if motif_config is None:
        raise ValueError("gradient probe requires a motif objective")
    alpha = motif_config.alpha_at(step)
    if alpha <= 0.0:
        raise ValueError("gradient probe requires alpha > 0")

    named = [(name, parameter) for name, parameter in raw.named_parameters()]
    params = [parameter for _, parameter in named if parameter.requires_grad]
    probe_batch = slice_batch(batch, max_rows)
    device = params[0].device if params else torch.device("cpu")

    cpu_state = torch.get_rng_state()
    cuda_states = torch.cuda.get_rng_state_all() if device.type == "cuda" else None
    try:
        with torch.autocast(
            device_type=device.type,
            dtype=torch.bfloat16,
            enabled=bf16 and device.type == "cuda",
        ):
            parts = compute_training_loss_parts(
                raw, probe_batch, config, step=step, generator=generator
            )
        if parts.reconstruction is None or parts.auxiliary is None:
            raise ValueError("gradient probe requires both objective terms")
        reconstruction_grads = torch.autograd.grad(
            parts.reconstruction, params, retain_graph=True, allow_unused=True
        )
        auxiliary_grads = torch.autograd.grad(
            parts.auxiliary, params, allow_unused=True
        )
    finally:
        torch.set_rng_state(cpu_state)
        if cuda_states is not None:
            torch.cuda.set_rng_state_all(cuda_states)

    metrics = summarize_gradients(reconstruction_grads, auxiliary_grads)
    metrics["ratio_normalized"] = (
        metrics["ratio"]
        * (1.0 - alpha)
        / motif_config.recon_scale
        * motif_config.aux_scale
        / alpha
    )
    groups = _group_indices(named)
    for group, indices in groups.items():
        if not indices:
            continue
        part = summarize_gradients(
            [reconstruction_grads[index] for index in indices],
            [auxiliary_grads[index] for index in indices],
        )
        for key, value in part.items():
            metrics[f"{key}_{group}"] = value
    return metrics
