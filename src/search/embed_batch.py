"""Batch encoding for 30-ply game windows (CLS + segment/SEP × n)."""

from __future__ import annotations

from typing import Callable, Sequence, cast

import numpy as np
import torch

from src.modeling.interfaces import EmbeddingEncoder
from src.training.window_dataset import CLS, PAD, SEP

EncodeFn = Callable[
    [torch.Tensor, torch.Tensor, torch.Tensor],
    tuple[torch.Tensor, torch.Tensor],
]


def collate_windows(
    windows: Sequence[Sequence[np.ndarray]],
) -> dict[str, torch.Tensor]:
    """Collate a batch of windows into one padded token batch.

    Each window is ``CLS + (segment + SEP) × n``; ``segment_ids`` increments at
    every SEP so the encoder can distinguish positions within the window.
    """
    if not windows:
        raise ValueError("windows cannot be empty")
    lengths = [1 + sum(len(segment) + 1 for segment in window) for window in windows]
    max_len = max(lengths)
    tokens = np.full((len(windows), max_len), PAD, dtype=np.int64)
    for row, window in enumerate(windows):
        position = 0
        tokens[row, position] = CLS
        position += 1
        for segment in window:
            values = np.asarray(segment, dtype=np.int64)
            tokens[row, position : position + len(values)] = values
            position += len(values)
            tokens[row, position] = SEP
            position += 1
    segment_ids = np.cumsum(tokens == SEP, axis=1)
    return {
        "tokens": torch.from_numpy(tokens),
        "segment_ids": torch.from_numpy(segment_ids),
        "padding_mask": torch.from_numpy(tokens != PAD),
    }


@torch.inference_mode()
def embed_windows(
    model: torch.nn.Module,
    windows: Sequence[Sequence[np.ndarray]],
    device: torch.device | str,
    *,
    batch_size: int = 256,
    bf16: bool | None = None,
    encode_fn: EncodeFn | None = None,
) -> torch.Tensor:
    """Embed each game window into one L2-normalized float32 vector."""
    device = torch.device(device) if isinstance(device, str) else device
    encoder = cast(EmbeddingEncoder, model)
    embed_call = encode_fn if encode_fn is not None else encoder.embed
    windows = list(windows)
    if not windows:
        return torch.zeros((0, 0), dtype=torch.float32)
    enabled = (device.type == "cuda") if bf16 is None else bf16
    was_training = model.training
    model.eval()
    vectors = []
    try:
        for start in range(0, len(windows), batch_size):
            batch = {
                key: value.to(device)
                for key, value in collate_windows(
                    windows[start : start + batch_size]
                ).items()
            }
            with torch.autocast(
                device_type=device.type, dtype=torch.bfloat16, enabled=enabled
            ):
                pooled, _ = embed_call(
                    batch["tokens"],
                    batch["segment_ids"],
                    batch["padding_mask"],
                )
            vectors.append(pooled[:, 0, :].float().cpu())
    finally:
        model.train(was_training)
    return torch.nn.functional.normalize(torch.cat(vectors), dim=-1)
