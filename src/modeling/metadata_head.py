from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import nn

METADATA_TASK_OUTPUT_DIMS: dict[str, int] = {
    "ratings": 2,
    "length": 1,
    "result": 3,
}


@dataclass(frozen=True)
class MetadataHeadConfig:
    """Configuration for a specialized game-metadata MLP head."""

    task: str
    input_dim: int = 64
    hidden_dim: int = 256
    dropout: float = 0.1
    output_dim: int = 1

    def __post_init__(self) -> None:
        if self.task not in METADATA_TASK_OUTPUT_DIMS:
            raise ValueError(
                f"unknown metadata task {self.task!r}; "
                f"choose from {sorted(METADATA_TASK_OUTPUT_DIMS)}"
            )
        expected = METADATA_TASK_OUTPUT_DIMS[self.task]
        if self.output_dim != expected:
            raise ValueError(
                f"task {self.task!r} requires output_dim={expected}, "
                f"got {self.output_dim}"
            )
        if self.input_dim <= 0:
            raise ValueError("input_dim must be positive")
        if self.hidden_dim <= 0:
            raise ValueError("hidden_dim must be positive")
        if not 0.0 <= self.dropout < 1.0:
            raise ValueError("dropout must be in [0, 1)")
        return


class MetadataTaskHead(nn.Module):
    """Two-layer MLP mapping the 64-d window latent to a task prediction."""

    def __init__(self, config: MetadataHeadConfig) -> None:
        super().__init__()
        self.config = config
        self.dropout = nn.Dropout(config.dropout)
        self.projection = nn.Linear(config.input_dim, config.hidden_dim)
        self.activation = nn.GELU()
        self.classifier = nn.Linear(config.hidden_dim, config.output_dim)
        return

    def forward(self, latent: torch.Tensor) -> torch.Tensor:
        hidden = self.dropout(latent)
        hidden = self.activation(self.projection(hidden))
        return self.classifier(hidden)


def build_metadata_head(
    task: str,
    *,
    input_dim: int = 64,
    hidden_dim: int = 256,
    dropout: float = 0.1,
) -> MetadataTaskHead:
    """Build the standard task head shared by the frozen and unfrozen arms."""
    if task not in METADATA_TASK_OUTPUT_DIMS:
        raise ValueError(
            f"unknown metadata task {task!r}; "
            f"choose from {sorted(METADATA_TASK_OUTPUT_DIMS)}"
        )
    config = MetadataHeadConfig(
        task=task,
        input_dim=input_dim,
        hidden_dim=hidden_dim,
        dropout=dropout,
        output_dim=METADATA_TASK_OUTPUT_DIMS[task],
    )
    return MetadataTaskHead(config)
