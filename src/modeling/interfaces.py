"""Structural types for the duck-typed interfaces every model exposes.

The transformer, Perceiver IO and attention autoencoder checkpoints are
consumed through a shared attribute surface (``embed``/``encode``/``head``)
rather than a common base class. These protocols name that surface so callers
that only hold an ``nn.Module`` can be narrowed with a single ``cast``.
"""

from __future__ import annotations

from collections.abc import Iterable
from typing import Any, Protocol

import torch


class EmbeddingEncoder(Protocol):
    """Encoder surface used by frozen probes and embedding evaluation."""

    config: Any

    def embed(
        self,
        tokens: torch.Tensor,
        segment_ids: torch.Tensor,
        padding_mask: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]: ...

    def encode(
        self,
        tokens: torch.Tensor,
        segment_ids: torch.Tensor,
        padding_mask: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]: ...

    def encode_content(
        self,
        tokens: torch.Tensor,
        segment_ids: torch.Tensor,
        padding_mask: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]: ...

    def encode_decoder(
        self,
        tokens: torch.Tensor,
        segment_ids: torch.Tensor,
        padding_mask: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]: ...

    def encode_views(
        self,
        tokens: torch.Tensor,
        segment_ids: torch.Tensor,
        padding_mask: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]: ...


class TrainableModel(Protocol):
    """Architecture-agnostic attribute surface used by the training loop."""

    config: Any
    head: Any

    def __call__(self, *args: Any, **kwargs: Any) -> Any: ...

    def eval(self) -> Any: ...

    def train(self, mode: bool = True) -> Any: ...

    def parameters(self) -> Iterable[torch.nn.Parameter]: ...

    def state_dict(self) -> dict[str, Any]: ...
