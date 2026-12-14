"""Checkpoint-backed position embedder."""

from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Protocol, Sequence

import numpy as np
import torch

from src.evaluation.core.embeddings import embed_tokens
from src.modeling.frozen import embedding_dim
from src.run.train_puzzle_classifier import load_frozen_encoder
from src.search.embed_batch import embed_windows as _embed_windows
from src.search.inference import build_inference_encode_fn
from src.search.vector_codec import AffineCodec

FEATURE = "native_positions"


class SegmentEmbedder(Protocol):
    """Minimal embedder interface used by the quantising wrapper."""

    dim: int

    def embed(self, segments: Sequence[np.ndarray]) -> np.ndarray: ...


def file_sha256(path: str | Path, chunk_size: int = 1 << 20) -> str:
    """Return the hexadecimal SHA-256 digest of a file."""
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(chunk_size), b""):
            digest.update(chunk)
    return digest.hexdigest()


class CheckpointEmbedder:
    """Embed positions with a frozen checkpoint and normalize the vectors."""

    def __init__(
        self,
        checkpoint: str | Path,
        *,
        device: str | None = None,
        batch_size: int = 256,
        bf16: bool | None = None,
        compile_model: bool | None = None,
    ) -> None:
        self.checkpoint = str(checkpoint)
        self.device = torch.device(
            device or ("cuda" if torch.cuda.is_available() else "cpu")
        )
        self.batch_size = batch_size
        self.bf16 = bf16
        if compile_model is None:
            compile_model = self.device.type == "cuda"
        self.compile_model = bool(compile_model)
        self.model = load_frozen_encoder(self.checkpoint, self.device)
        self.encode_fn = build_inference_encode_fn(
            self.model, compile_model=self.compile_model
        )
        self.dim = embedding_dim(self.model, FEATURE)
        self.vocab_size = int(getattr(self.model.config, "vocab_size", 0)) or None
        return

    def embed(self, segments: Sequence[np.ndarray]) -> np.ndarray:
        segments = list(segments)
        if not segments:
            return np.zeros((0, self.dim), dtype=np.float32)
        vectors = embed_tokens(
            self.model,
            segments,
            self.device,
            batch_size=self.batch_size,
            bf16=self.bf16,
            encode_fn=self.encode_fn,
        )
        return vectors.numpy().astype(np.float32)

    def embed_windows(
        self,
        windows: Sequence[Sequence[np.ndarray]],
        *,
        batch_size: int = 256,
    ) -> np.ndarray:
        windows = list(windows)
        if not windows:
            return np.zeros((0, self.dim), dtype=np.float32)
        vectors = _embed_windows(
            self.model,
            windows,
            self.device,
            batch_size=batch_size,
            bf16=self.bf16,
            encode_fn=self.encode_fn,
        )
        return vectors.numpy().astype(np.float32)


class QuantizingEmbedder:
    """Wrap an embedder with a frozen affine codec, returning int8 codes."""

    quantized = True

    def __init__(self, base: SegmentEmbedder, codec: AffineCodec) -> None:
        if codec.dim != base.dim:
            raise ValueError(
                f"codec dimension {codec.dim} does not match embedder "
                f"dimension {base.dim}"
            )
        self.base = base
        self.codec = codec
        self.dim = base.dim
        self.vocab_size = getattr(base, "vocab_size", None)
        self.model = getattr(base, "model", None)
        self.device = getattr(base, "device", "cpu")
        self.batch_size = getattr(base, "batch_size", 256)
        self.bf16 = getattr(base, "bf16", None)
        self.encode_fn = getattr(base, "encode_fn", None)
        return

    def embed_windows(
        self,
        windows: Sequence[Sequence[np.ndarray]],
        *,
        batch_size: int = 256,
    ) -> np.ndarray:
        windows = list(windows)
        if not windows:
            return np.zeros((0, self.dim), dtype=np.float32)
        vectors = _embed_windows(
            self.model,
            windows,
            self.device,
            batch_size=batch_size,
            bf16=self.bf16,
            encode_fn=self.encode_fn,
        )
        return vectors.numpy().astype(np.float32)

    def embed(self, segments: Sequence[np.ndarray]) -> np.ndarray:
        vectors = self.base.embed(segments)
        return self.codec.quantize(vectors)
