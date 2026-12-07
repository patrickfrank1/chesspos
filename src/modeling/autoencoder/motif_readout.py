"""Position-conditioned motif readout (P1).

The readout is deliberately a pure function of the window bottleneck and the
position slot. It gives every position its own FiLM modulation of a shared MLP
trunk, then applies grouped per-feature heads. No decoder state or token
identity is visible here, so the head is a direct test of how much per-position
information the bottleneck retained.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import nn

from src.dataset.motifs import MotifKind, MotifSchema


@dataclass(frozen=True)
class MotifLayout:
    """How the 426 schema channels map onto the readout's logits."""

    schema: MotifSchema
    scalar_channels: torch.Tensor
    scalar_kinds: tuple[MotifKind, ...]
    class_channels: tuple[int, ...]
    class_cardinalities: tuple[int, ...]
    class_slices: tuple[slice, ...]
    held_out: torch.Tensor
    n_scalar: int
    total_outputs: int

    @property
    def n_features(self) -> int:
        return len(self.schema.channels)

    @property
    def scalar_held_out(self) -> torch.Tensor:
        return self.held_out[self.scalar_channels]

    @property
    def class_held_out(self) -> tuple[bool, ...]:
        return tuple(bool(self.held_out[index]) for index in self.class_channels)


def build_motif_layout(schema: MotifSchema | None = None) -> MotifLayout:
    """Group the schema channels into scalar and categorical/ordinal heads."""
    schema = schema or MotifSchema.default()
    scalar_channels: list[int] = []
    scalar_kinds: list[MotifKind] = []
    class_channels: list[int] = []
    class_cardinalities: list[int] = []
    held_out: list[bool] = []
    class_slices: list[slice] = []
    cursor = 0
    for index, channel in enumerate(schema.channels):
        held_out.append(channel.motif_id in schema.held_out_ids)
        if channel.kind in (MotifKind.BINARY, MotifKind.COUNT, MotifKind.NUMERIC):
            scalar_channels.append(index)
            scalar_kinds.append(channel.kind)
        elif channel.kind in (MotifKind.CATEGORICAL, MotifKind.ORDINAL):
            class_channels.append(index)
            class_cardinalities.append(channel.cardinality)
            class_slices.append(slice(cursor, cursor + channel.cardinality))
            cursor += channel.cardinality
        else:  # pragma: no cover - exhaustive guard for future kinds
            raise ValueError(f"unsupported motif kind: {channel.kind!r}")
    return MotifLayout(
        schema=schema,
        scalar_channels=torch.tensor(scalar_channels, dtype=torch.long),
        scalar_kinds=tuple(scalar_kinds),
        class_channels=tuple(class_channels),
        class_cardinalities=tuple(class_cardinalities),
        class_slices=tuple(class_slices),
        held_out=torch.tensor(held_out, dtype=torch.bool),
        n_scalar=len(scalar_channels),
        total_outputs=len(scalar_channels) + cursor,
    )


@dataclass(frozen=True)
class MotifPredictions:
    """Raw head outputs plus the slots they describe."""

    logits: torch.Tensor
    valid: torch.Tensor
    n_positions: torch.Tensor

    @property
    def n_slots(self) -> int:
        return int(self.logits.shape[1])


class MotifReadout(nn.Module):
    """P1: MLP(z) + per-slot FiLM + grouped per-feature heads."""

    def __init__(
        self,
        latent_dim: int,
        hidden_dim: int,
        n_slots: int,
        schema: MotifSchema | None = None,
        dropout: float = 0.0,
    ) -> None:
        super().__init__()
        if n_slots < 1:
            raise ValueError("n_slots must be positive")
        self.layout = build_motif_layout(schema)
        self.n_slots = n_slots
        self.trunk = nn.Sequential(
            nn.Linear(latent_dim, hidden_dim),
            nn.GELU(),
            nn.LayerNorm(hidden_dim),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim),
            nn.GELU(),
            nn.LayerNorm(hidden_dim),
        )
        self.film = nn.Embedding(n_slots, 2 * hidden_dim)
        nn.init.zeros_(self.film.weight)
        self.head = nn.Linear(hidden_dim, self.layout.total_outputs)
        return

    @property
    def schema(self) -> MotifSchema:
        return self.layout.schema

    def forward_positions(
        self,
        positions: torch.Tensor,
        slot_index: torch.Tensor,
        valid: torch.Tensor | None = None,
    ) -> MotifPredictions:
        """Predict motifs from one feature vector per position.

        ``positions`` is ``[batch, slots, d]``; the shared trunk runs on every
        slot and the FiLM modulation is still indexed by position slot.
        """
        if positions.ndim != 3:
            raise ValueError("positions must be [batch, slots, d]")
        if int(slot_index.max().item()) >= self.n_slots:
            raise ValueError(
                f"slot {int(slot_index.max().item())} exceeds n_slots={self.n_slots}"
            )
        hidden = self.trunk(positions)
        film = self.film(slot_index)
        gamma, beta = film.chunk(2, dim=-1)
        modulated = hidden * (1.0 + gamma.unsqueeze(0)) + beta.unsqueeze(0)
        logits = self.head(modulated)
        if valid is None:
            valid = torch.ones(
                (positions.shape[0], positions.shape[1]),
                dtype=torch.bool,
                device=positions.device,
            )
        return MotifPredictions(
            logits=logits,
            valid=valid.bool(),
            n_positions=valid.sum(dim=1),
        )

    def forward(
        self,
        latent: torch.Tensor,
        slot_index: torch.Tensor,
        valid: torch.Tensor | None = None,
    ) -> MotifPredictions:
        """Predict motifs for ``slot_index`` positions.

        ``latent`` is ``[batch, latent_dim]`` and ``slot_index`` is ``[slots]``.
        The result is ``[batch, slots, total_outputs]``; ``valid`` marks which
        slots are real positions rather than padding.
        """
        if slot_index.ndim != 1:
            raise ValueError("slot_index must be one-dimensional")
        if int(slot_index.max().item()) >= self.n_slots:
            raise ValueError(
                f"slot {int(slot_index.max().item())} exceeds n_slots={self.n_slots}"
            )
        hidden = self.trunk(latent)
        film = self.film(slot_index)
        gamma, beta = film.chunk(2, dim=-1)
        modulated = hidden.unsqueeze(1) * (1.0 + gamma.unsqueeze(0)) + beta.unsqueeze(0)
        logits = self.head(modulated)
        if valid is None:
            valid = torch.ones(
                (latent.shape[0], slot_index.shape[0]),
                dtype=torch.bool,
                device=latent.device,
            )
        return MotifPredictions(
            logits=logits,
            valid=valid.bool(),
            n_positions=valid.sum(dim=1),
        )


class MetadataHeads(nn.Module):
    """Game-level result/Elo/plies probes attached to the bottleneck."""

    def __init__(self, latent_dim: int) -> None:
        super().__init__()
        self.result = nn.Linear(latent_dim, 3)
        self.elo = nn.Linear(latent_dim, 2)
        self.plies = nn.Linear(latent_dim, 1)
        return

    def forward(self, latent: torch.Tensor) -> dict[str, torch.Tensor]:
        return {
            "result": self.result(latent),
            "elo": self.elo(latent),
            "plies": self.plies(latent),
        }


def predict_motifs(
    readout: MotifReadout,
    features: torch.Tensor,
    segment_ids: torch.Tensor,
) -> MotifPredictions:
    """Run the readout over every position present in each packed window.

    ``features`` is either ``[batch, latent]`` (the window bottleneck) or
    ``[batch, positions, d]`` (per-position encoder features).
    """
    n_positions = segment_ids.max(dim=1).values.long()
    if int(n_positions.max().item()) > readout.n_slots:
        raise ValueError(
            f"window has {int(n_positions.max().item())} positions but "
            f"readout n_slots={readout.n_slots}"
        )
    n_max = max(1, int(n_positions.max().item()))
    slot_index = torch.arange(n_max, device=features.device)
    valid = slot_index.unsqueeze(0) < n_positions.unsqueeze(1)
    if features.ndim == 3:
        if features.shape[1] < n_max:
            raise ValueError(f"feature slots {features.shape[1]} < positions {n_max}")
        return readout.forward_positions(features[:, :n_max], slot_index[:n_max], valid)
    return readout(features, slot_index, valid)
