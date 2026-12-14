"""Optimized inference wrapper for the frozen attention autoencoder."""

from __future__ import annotations

import logging
from typing import Any, Callable, cast

import torch
from torch import nn

from src.modeling.interfaces import EmbeddingEncoder

logger = logging.getLogger(__name__)

EncodeFn = Callable[
    [torch.Tensor, torch.Tensor, torch.Tensor],
    tuple[torch.Tensor, torch.Tensor],
]


class EncoderBottleneckEmbed(nn.Module):
    """Inference-only encoder + attention bottleneck with the ``embed`` shape.

    ``AttentionAutoencoderModel.embed`` only runs the encoder and bottleneck;
    omitting the unused decoder/motif heads lets ``torch.compile`` focus on
    the actual embedding graph.
    """

    def __init__(self, model: nn.Module) -> None:
        super().__init__()
        self.encoder = cast(Any, model).encoder
        self.bottleneck = cast(Any, model).bottleneck
        return

    def forward(
        self,
        tokens: torch.Tensor,
        segment_ids: torch.Tensor,
        padding_mask: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        hidden = self.encoder(tokens, segment_ids, padding_mask)
        latent = self.bottleneck(hidden, padding_mask)
        mask = torch.ones((tokens.shape[0], 1), dtype=torch.bool, device=tokens.device)
        return latent.unsqueeze(1), mask


class _SafeCompiledEncode:
    """Fall back to eager embedding if the compiled path fails at runtime."""

    def __init__(self, eager: EncodeFn, compiled: EncodeFn) -> None:
        self._eager = eager
        self._compiled = compiled
        self._failed = False
        return

    def __call__(
        self,
        tokens: torch.Tensor,
        segment_ids: torch.Tensor,
        padding_mask: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if self._failed:
            return self._eager(tokens, segment_ids, padding_mask)
        try:
            return self._compiled(tokens, segment_ids, padding_mask)
        except Exception as error:  # noqa: BLE001 - runtime fallback
            self._failed = True
            logger.warning(
                "compiled embedding failed; falling back to eager: %s", error
            )
            return self._eager(tokens, segment_ids, padding_mask)


def build_inference_encode_fn(
    model: nn.Module,
    *,
    compile_model: bool = False,
    dynamic: bool = True,
) -> EncodeFn:
    """Return the function used by ``embed_tokens``/``embed_windows``.

    For the attention autoencoder the encoder + bottleneck wrapper is compiled;
    legacy architectures keep their native ``embed`` method. A runtime failure
    inside the compiled graph falls back to eager execution for the rest of the
    process so a build never dies on a compiler/runtime incompatibility.
    """
    encoder = cast(EmbeddingEncoder, model)
    eager: EncodeFn = cast(EncodeFn, encoder.embed)
    if not compile_model:
        return eager
    if hasattr(model, "encoder") and hasattr(model, "bottleneck"):
        module: nn.Module = EncoderBottleneckEmbed(model).eval()
        compiled = cast(EncodeFn, torch.compile(module, dynamic=dynamic))
        return _SafeCompiledEncode(eager, compiled)
    compiled = cast(EncodeFn, torch.compile(encoder.embed, dynamic=dynamic))
    return _SafeCompiledEncode(eager, compiled)
