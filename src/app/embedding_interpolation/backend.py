"""Raw-latent encoding and board decoding for the interpolation demo."""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
from typing import Protocol

import chess
import numpy as np
import torch

from src.app.embedding_interpolation.interpolation import board_tokens_from_logits
from src.dataset.token_stream import EMPTY, TokenStreamEncoder
from src.evaluation.core.embeddings import collate_segments
from src.modeling.autoencoder.config import AttentionAutoencoderConfig
from src.modeling.autoencoder.model import AttentionAutoencoderModel
from src.modeling.factory import model_config_from_dict


class InterpolationBackend(Protocol):
    """Minimal backend surface used by the interpolation web app."""

    dim: int

    def encode_raw(self, segments: Sequence[np.ndarray]) -> np.ndarray: ...

    def decode_latents(self, latents: np.ndarray) -> list[chess.Board]: ...


class CheckpointInterpolationBackend:
    """Encode positions to raw bottleneck latents and decode them back.

    Unlike :class:`src.search.embedder.CheckpointEmbedder`, encoding here does
    not L2-normalize: the decoder is trained on the unnormalized bottleneck
    vector, so interpolation and decoding operate in that raw latent space.
    """

    def __init__(
        self,
        checkpoint: str | Path,
        *,
        device: str | None = None,
        batch_size: int = 256,
        bf16: bool | None = None,
    ) -> None:
        self.checkpoint = str(checkpoint)
        self.device = torch.device(
            device or ("cuda" if torch.cuda.is_available() else "cpu")
        )
        self.batch_size = batch_size
        self.bf16 = bf16
        checkpoint_data = torch.load(
            self.checkpoint, map_location="cpu", weights_only=False
        )
        config = model_config_from_dict(checkpoint_data["model_config"])
        if not isinstance(config, AttentionAutoencoderConfig):
            raise ValueError(
                "embedding interpolation requires an attention autoencoder "
                f"checkpoint, got {type(config).__name__}"
            )
        self.config = config
        self.dim = int(config.latent_dim)
        self.segment_len = int(config.segment_len)
        self.model = AttentionAutoencoderModel(config)
        self.model.load_state_dict(checkpoint_data["model_state"])
        self.model.to(self.device).eval()
        self._tokenizer = TokenStreamEncoder()
        return

    def _autocast_enabled(self) -> bool:
        return self.device.type == "cuda" if self.bf16 is None else bool(self.bf16)

    def encode_raw(self, segments: Sequence[np.ndarray]) -> np.ndarray:
        """Encode segments into ``[batch, latent_dim]`` raw float32 latents."""
        values = list(segments)
        if not values:
            return np.zeros((0, self.dim), dtype=np.float32)
        vectors: list[np.ndarray] = []
        self.model.eval()
        with torch.inference_mode():
            for start in range(0, len(values), self.batch_size):
                batch = {
                    key: tensor.to(self.device)
                    for key, tensor in collate_segments(
                        values[start : start + self.batch_size]
                    ).items()
                }
                with torch.autocast(
                    device_type=self.device.type,
                    dtype=torch.bfloat16,
                    enabled=self._autocast_enabled(),
                ):
                    latent = self.model.encode_latent(
                        batch["tokens"],
                        batch["segment_ids"],
                        batch["padding_mask"],
                    )
                vectors.append(latent.float().cpu().numpy())
        return np.concatenate(vectors, axis=0).astype(np.float32)

    def decode_latents(self, latents: np.ndarray) -> list[chess.Board]:
        """Decode raw latents into boards using the autoencoder decoder."""
        values = np.asarray(latents, dtype=np.float32)
        if values.ndim == 1:
            values = values[None, :]
        if values.shape[0] == 0:
            return []
        if values.shape[1] != self.dim:
            raise ValueError(
                f"latent dimension {values.shape[1]} does not match model "
                f"dimension {self.dim}"
            )
        count = values.shape[0]
        template = np.full(self.segment_len, EMPTY, dtype=np.int16)
        batch = collate_segments([template])
        tokens = batch["tokens"].repeat(count, 1).to(self.device)
        segment_ids = batch["segment_ids"].repeat(count, 1).to(self.device)
        padding_mask = batch["padding_mask"].repeat(count, 1).to(self.device)
        latent_tensor = torch.from_numpy(values).to(self.device)
        self.model.eval()
        with torch.inference_mode():
            with torch.autocast(
                device_type=self.device.type,
                dtype=torch.bfloat16,
                enabled=self._autocast_enabled(),
            ):
                hidden = self.model.decode(
                    latent_tensor,
                    tokens,
                    segment_ids,
                    padding_mask,
                )
                logits = self.model.head(hidden)
        body_logits = logits[:, 1 : 1 + self.segment_len, :].float().cpu().numpy()
        boards: list[chess.Board] = []
        for row in body_logits:
            tokens_out = board_tokens_from_logits(row)
            boards.append(self._tokenizer.decode(tokens_out))
        return boards
