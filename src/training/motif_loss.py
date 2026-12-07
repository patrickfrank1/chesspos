"""Per-position motif and game-metadata losses for the P1 readout."""

from __future__ import annotations

from dataclasses import dataclass, field

import torch
import torch.nn.functional as F

from src.dataset.motifs import MotifKind
from src.dataset.token_stream import CLS, SEP
from src.modeling.autoencoder.motif_readout import MotifLayout, MotifPredictions
from src.modeling.masking import IGNORE_INDEX


@dataclass(frozen=True)
class MotifLossConfig:
    """Weights and scale normalisers for the auxiliary motif objective."""

    motif_weight: float = 0.9
    metadata_weight: float = 0.1
    alpha: float = 0.5
    alpha_warmup: int = 2_000
    short_clean: bool = True
    min_segments: int = 8
    numeric_scale: float = 10.0
    min_ply_for_result: int = 10
    recon_scale: float = 1.0
    aux_scale: float = 1.0
    feature_weights: tuple[float, ...] | None = None
    supervise_held_out: bool = False

    def __post_init__(self) -> None:
        for name in ("motif_weight", "metadata_weight"):
            if getattr(self, name) < 0:
                raise ValueError(f"{name} must be non-negative")
        if not 0.0 <= self.alpha <= 1.0:
            raise ValueError("alpha must be between 0 and 1")
        if self.alpha_warmup < 0:
            raise ValueError("alpha_warmup must be non-negative")
        if self.min_segments < 1:
            raise ValueError("min_segments must be at least 1")
        if self.numeric_scale <= 0:
            raise ValueError("numeric_scale must be positive")
        if self.min_ply_for_result < 0:
            raise ValueError("min_ply_for_result must be non-negative")
        if self.recon_scale <= 0 or self.aux_scale <= 0:
            raise ValueError("loss scales must be positive")
        if self.feature_weights is not None and any(
            weight < 0 for weight in self.feature_weights
        ):
            raise ValueError("feature weights must be non-negative")
        return

    def alpha_at(self, step: int) -> float:
        if self.alpha_warmup <= 0:
            return self.alpha
        return self.alpha * min(1.0, max(0.0, step / self.alpha_warmup))


@dataclass(frozen=True)
class MotifLossResult:
    """A sum/count pair so long and short views can be combined exactly."""

    loss: torch.Tensor
    total_sum: torch.Tensor
    count: torch.Tensor
    components: dict[str, torch.Tensor] = field(default_factory=dict)
    component_counts: dict[str, torch.Tensor] = field(default_factory=dict)

    def combine(self, other: MotifLossResult) -> MotifLossResult:
        total_sum = self.total_sum + other.total_sum
        count = self.count + other.count
        loss = total_sum / count.clamp_min(1.0)
        keys = set(self.components) | set(other.components)
        components = {}
        component_counts = {}
        for key in keys:
            left_sum = self.components.get(key, self.loss.new_zeros(())) * (
                self.component_counts.get(key, self.loss.new_zeros(()))
            )
            right_sum = other.components.get(key, other.loss.new_zeros(())) * (
                other.component_counts.get(key, other.loss.new_zeros(()))
            )
            total = left_sum + right_sum
            weight = self.component_counts.get(key, self.loss.new_zeros(())) + (
                other.component_counts.get(key, other.loss.new_zeros(()))
            )
            components[key] = total / weight.clamp_min(1.0)
            component_counts[key] = weight
        return MotifLossResult(
            loss=loss,
            total_sum=total_sum,
            count=count,
            components=components,
            component_counts=component_counts,
        )


@dataclass(frozen=True)
class MetadataLossResult:
    loss: torch.Tensor
    components: dict[str, torch.Tensor] = field(default_factory=dict)


def _zero(reference: torch.Tensor) -> torch.Tensor:
    return reference.new_zeros(())


def _weighted_mean(
    values: torch.Tensor,
    mask: torch.Tensor,
    weights: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return ``(sum, count)`` over masked, weighted elements."""
    mask = mask.to(values.dtype)
    weighted = mask * weights
    return (values * weighted).sum(), weighted.sum()


def motif_loss(
    predictions: MotifPredictions,
    targets: torch.Tensor,
    position_mask: torch.Tensor,
    layout: MotifLayout,
    visible: torch.Tensor | None = None,
    config: MotifLossConfig | None = None,
) -> MotifLossResult:
    """Masked loss over binary/count/numeric/categorical/ordinal channels.

    Channels marked held out by the schema are skipped unless
    ``config.supervise_held_out`` is set, which trains on every motif.
    """
    config = config or MotifLossConfig()
    device = predictions.logits.device
    layout = MotifLayout(
        schema=layout.schema,
        scalar_channels=layout.scalar_channels.to(device),
        scalar_kinds=layout.scalar_kinds,
        class_channels=layout.class_channels,
        class_cardinalities=layout.class_cardinalities,
        class_slices=layout.class_slices,
        held_out=layout.held_out.to(device),
        n_scalar=layout.n_scalar,
        total_outputs=layout.total_outputs,
    )
    include = predictions.valid & position_mask.bool()
    if visible is not None:
        include = include & visible.bool()
    if not include.any():
        zero = _zero(predictions.logits)
        return MotifLossResult(
            loss=zero,
            total_sum=zero,
            count=zero,
            components={},
            component_counts={},
        )

    if config.feature_weights is None:
        feature_weights = torch.ones(layout.n_features, device=device)
    else:
        feature_weights = torch.as_tensor(
            config.feature_weights, dtype=predictions.logits.dtype, device=device
        )
        if feature_weights.numel() != layout.n_features:
            raise ValueError(
                f"feature_weights has {feature_weights.numel()} entries; "
                f"expected {layout.n_features}"
            )

    total_sum = _zero(predictions.logits)
    count = _zero(predictions.logits)
    kind_sums: dict[str, torch.Tensor] = {}
    kind_counts: dict[str, torch.Tensor] = {}

    # Scalar channels: binary BCE, count log1p-MSE, numeric scaled MSE.
    scalar_logits = predictions.logits[..., : layout.n_scalar]
    scalar_targets = targets.index_select(-1, layout.scalar_channels.to(device))
    scalar_weights = feature_weights[layout.scalar_channels]
    scalar_held = layout.held_out[layout.scalar_channels]
    scalar_include = include.unsqueeze(-1)
    if not config.supervise_held_out:
        scalar_include = scalar_include & ~scalar_held.view(1, 1, -1)
    if scalar_include.any():
        kinds = torch.tensor(
            [kind is MotifKind.BINARY for kind in layout.scalar_kinds],
            dtype=torch.bool,
            device=device,
        )
        binary_mask = scalar_include & kinds.view(1, 1, -1)
        if binary_mask.any():
            values = F.binary_cross_entropy_with_logits(
                scalar_logits, scalar_targets, reduction="none"
            )
            part_sum, part_count = _weighted_mean(
                values, binary_mask, scalar_weights.view(1, 1, -1)
            )
            total_sum = total_sum + part_sum
            count = count + part_count
            kind_sums["binary"] = part_sum
            kind_counts["binary"] = part_count

        regression_mask = scalar_include & ~kinds.view(1, 1, -1)
        if regression_mask.any():
            count_kinds = torch.tensor(
                [kind is MotifKind.COUNT for kind in layout.scalar_kinds],
                dtype=torch.bool,
                device=device,
            )
            regression_targets = torch.where(
                count_kinds.view(1, 1, -1),
                torch.log1p(scalar_targets.clamp_min(0.0)),
                scalar_targets / config.numeric_scale,
            )
            values = (scalar_logits - regression_targets) ** 2
            part_sum, part_count = _weighted_mean(
                values, regression_mask, scalar_weights.view(1, 1, -1)
            )
            total_sum = total_sum + part_sum
            count = count + part_count
            for name, selected in (
                ("count", count_kinds),
                ("numeric", ~count_kinds),
            ):
                mask = regression_mask & selected.view(1, 1, -1)
                if mask.any():
                    kind_sums[name], kind_counts[name] = _weighted_mean(
                        values, mask, scalar_weights.view(1, 1, -1)
                    )

    # Categorical / ordinal channels: cross entropy over class ids.
    for channel, cardinality, class_slice in zip(
        layout.class_channels,
        layout.class_cardinalities,
        layout.class_slices,
        strict=True,
    ):
        if bool(layout.held_out[channel]) and not config.supervise_held_out:
            continue
        target = targets[..., channel].round().long().clamp(0, cardinality - 1)
        logits = predictions.logits[
            ...,
            layout.n_scalar + class_slice.start : layout.n_scalar + class_slice.stop,
        ]
        valid = include
        if not valid.any():
            continue
        values = F.cross_entropy(
            logits.reshape(-1, cardinality),
            target.reshape(-1),
            reduction="none",
        ).view_as(valid)
        weight = feature_weights[channel]
        part_sum = (values * valid.to(values.dtype)).sum() * weight
        part_count = valid.sum().to(values.dtype) * weight
        total_sum = total_sum + part_sum
        count = count + part_count
        channel_kind = layout.schema.channels[channel].kind
        name = "categorical" if channel_kind is MotifKind.CATEGORICAL else "ordinal"
        kind_sums[name] = kind_sums.get(name, _zero(values)) + part_sum
        kind_counts[name] = kind_counts.get(name, _zero(values)) + part_count

    loss = total_sum / count.clamp_min(1.0)
    components = {
        name: kind_sums[name] / kind_counts[name].clamp_min(1.0)
        for name in kind_sums
        if kind_counts[name] > 0
    }
    return MotifLossResult(
        loss=loss,
        total_sum=total_sum,
        count=count,
        components=components,
        component_counts=kind_counts,
    )


def fully_visible_positions(
    tokens: torch.Tensor,
    targets: torch.Tensor,
    segment_ids: torch.Tensor,
    padding_mask: torch.Tensor,
    segment_len: int,
) -> torch.Tensor:
    """Return positions whose board and state tokens were all left unmasked.

    A position is fully visible only when every one of its 64 square tokens
    and three state tokens is *not* an MLM target. This is the exact
    identifiability condition for the motif objective, unlike a visible-square
    count.
    """
    n_positions = segment_ids.max(dim=1).values.long()
    n_max = max(1, int(n_positions.max().item()))
    content = (
        padding_mask.bool()
        & (tokens != CLS)
        & (tokens != SEP)
        & (targets == IGNORE_INDEX)
    )
    index = segment_ids.clamp(0, n_max - 1)
    counts = tokens.new_zeros((tokens.shape[0], n_max), dtype=torch.float32)
    counts.scatter_add_(1, index, content.to(counts.dtype))
    return counts >= float(segment_len)


def short_window_mask(segment_ids: torch.Tensor, min_segments: int) -> torch.Tensor:
    """Whether a window is below the clean-view segment threshold."""
    if min_segments < 1:
        raise ValueError("min_segments must be at least 1")
    return segment_ids.max(dim=1).values < min_segments


def metadata_loss(
    result_logits: torch.Tensor,
    elo_logits: torch.Tensor,
    plies_logits: torch.Tensor,
    metadata_targets: dict[str, torch.Tensor],
    start_index: torch.Tensor | None,
    config: MotifLossConfig | None = None,
) -> MetadataLossResult:
    """Game-level result/Elo/plies loss from the window latent."""
    config = config or MotifLossConfig()
    total = _zero(result_logits)
    count = _zero(result_logits)
    components: dict[str, torch.Tensor] = {}

    result_target = metadata_targets.get("result")
    if result_target is not None:
        result_target = result_target.to(result_logits.device).long()
        mask = result_target.ne(3)
        if start_index is not None:
            mask = mask & (
                start_index.to(result_logits.device) >= config.min_ply_for_result
            )
        if mask.any():
            values = F.cross_entropy(
                result_logits,
                result_target,
                reduction="none",
                ignore_index=3,
            )
            part_sum = (values * mask.to(values.dtype)).sum()
            part_count = mask.sum().to(values.dtype)
            total = total + part_sum
            count = count + part_count
            components["result"] = part_sum / part_count.clamp_min(1.0)

    white = metadata_targets.get("white_elo")
    black = metadata_targets.get("black_elo")
    if white is not None and black is not None:
        white = white.to(elo_logits.device).float()
        black = black.to(elo_logits.device).float()
        target = torch.stack(
            ((white - 1500.0) / 400.0, (black - 1500.0) / 400.0), dim=-1
        )
        mask = torch.stack((white.ne(0), black.ne(0)), dim=-1)
        values = (elo_logits - target) ** 2
        part_sum = (values * mask.to(values.dtype)).sum()
        part_count = mask.sum().to(values.dtype)
        total = total + part_sum
        count = count + part_count
        components["elo"] = part_sum / part_count.clamp_min(1.0)

    plies = metadata_targets.get("n_positions")
    if plies is not None:
        target = torch.log1p(plies.to(plies_logits.device).float()).unsqueeze(-1)
        values = (plies_logits - target) ** 2
        part_sum = values.sum()
        part_count = values.new_tensor(float(values.numel()))
        total = total + part_sum
        count = count + part_count
        components["plies"] = part_sum / part_count.clamp_min(1.0)

    loss = total / count.clamp_min(1.0)
    return MetadataLossResult(
        loss=loss,
        components={key: value for key, value in components.items()},
    )
