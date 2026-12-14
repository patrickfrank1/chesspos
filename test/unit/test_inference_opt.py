"""BDD tests for the optimized inference embedding path."""

from __future__ import annotations

import numpy as np
import torch
from torch import nn

from bdd import given, then, when
from src.search.embed_batch import embed_windows
from src.search.embedder import CheckpointEmbedder
from src.search.inference import (
    EncoderBottleneckEmbed,
    build_inference_encode_fn,
)
from src.evaluation.core.embeddings import embed_tokens


class FakeEncoder(nn.Module):
    def forward(self, tokens, segment_ids, padding_mask):
        base = tokens.float().unsqueeze(-1)
        hidden = torch.cat([base, base + 1, base + 2, base + 3], dim=-1)
        return hidden * padding_mask.unsqueeze(-1).float()


class FakeBottleneck(nn.Module):
    def forward(self, hidden, padding_mask):
        weights = padding_mask.float().unsqueeze(-1)
        return (hidden * weights).sum(dim=1) / weights.sum(dim=1).clamp_min(1.0)


class FakeAutoencoder(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.config = type(
            "Config", (), {"content_pooling": True, "latent_dim": 4, "d_model": 4}
        )()
        self.encoder = FakeEncoder()
        self.bottleneck = FakeBottleneck()

    def embed(self, tokens, segment_ids, padding_mask=None):
        if padding_mask is None:
            padding_mask = tokens.ne(0)
        hidden = self.encoder(tokens, segment_ids, padding_mask)
        latent = self.bottleneck(hidden, padding_mask)
        return latent.unsqueeze(1), torch.ones(
            (tokens.shape[0], 1), dtype=torch.bool, device=tokens.device
        )


def _batch():
    tokens = torch.tensor([[3, 4, 5, 2], [3, 6, 0, 0]], dtype=torch.long)
    segment_ids = torch.tensor([[0, 0, 0, 1], [0, 0, 1, 1]], dtype=torch.long)
    padding_mask = tokens.ne(0)
    return tokens, segment_ids, padding_mask


def test_encoder_bottleneck_wrapper_matches_model_embed():
    with given("a fake autoencoder and a padded token batch"):
        model = FakeAutoencoder().eval()
        tokens, segment_ids, padding_mask = _batch()

    with when("the wrapper and the native embed method run"):
        wrapped_pooled, wrapped_mask = EncoderBottleneckEmbed(model)(
            tokens, segment_ids, padding_mask
        )
        native_pooled, native_mask = model.embed(tokens, segment_ids, padding_mask)

    with then("both return the same latent and mask"):
        assert torch.allclose(wrapped_pooled, native_pooled)
        assert torch.equal(wrapped_mask, native_mask)
    return


def test_build_inference_encode_fn_without_compile_uses_eager_embed():
    with given("a fake autoencoder without compilation"):
        model = FakeAutoencoder().eval()
        tokens, segment_ids, padding_mask = _batch()

    with when("the encode function is built"):
        encode_fn = build_inference_encode_fn(model, compile_model=False)
        pooled, mask = encode_fn(tokens, segment_ids, padding_mask)

    with then("it returns the native embedding"):
        native_pooled, native_mask = model.embed(tokens, segment_ids, padding_mask)
        assert torch.allclose(pooled, native_pooled)
        assert torch.equal(mask, native_mask)
    return


def test_build_inference_encode_fn_compiles_the_encoder_bottleneck(monkeypatch):
    with given("a fake autoencoder and a recording torch.compile"):
        model = FakeAutoencoder().eval()
        tokens, segment_ids, padding_mask = _batch()
        calls: list[dict] = []

        def fake_compile(module, **kwargs):
            calls.append({"module": module, **kwargs})
            return module

    with when("the compiled encode function is built"):
        monkeypatch.setattr("src.search.inference.torch.compile", fake_compile)
        encode_fn = build_inference_encode_fn(model, compile_model=True)
        pooled, _ = encode_fn(tokens, segment_ids, padding_mask)

    with then("the wrapper is compiled with dynamic shapes"):
        assert len(calls) == 1
        assert isinstance(calls[0]["module"], EncoderBottleneckEmbed)
        assert calls[0]["dynamic"] is True
        native_pooled, _ = model.embed(tokens, segment_ids, padding_mask)
        assert torch.allclose(pooled, native_pooled)
    return


def test_compiled_encode_falls_back_to_eager_on_failure(monkeypatch):
    with given("a compiled module that raises on its first call"):
        model = FakeAutoencoder().eval()
        tokens, segment_ids, padding_mask = _batch()
        state = {"calls": 0}

        class BrokenCompiled:
            def __call__(self, *args, **kwargs):
                state["calls"] += 1
                raise RuntimeError("compile failure")

        def fake_compile(module, **kwargs):
            return BrokenCompiled()

    with when("the encode function is called twice"):
        monkeypatch.setattr("src.search.inference.torch.compile", fake_compile)
        encode_fn = build_inference_encode_fn(model, compile_model=True)
        first, _ = encode_fn(tokens, segment_ids, padding_mask)
        second, _ = encode_fn(tokens, segment_ids, padding_mask)

    with then("both calls fall back to eager and the compiled path is not retried"):
        native, _ = model.embed(tokens, segment_ids, padding_mask)
        assert torch.allclose(first, native)
        assert torch.allclose(second, native)
        assert state["calls"] == 1
    return


def test_embed_tokens_uses_the_supplied_encode_fn():
    with given("a model whose native embed fails and a custom encode function"):
        model = FakeAutoencoder().eval()
        segments = [np.array([4, 5, 6], dtype=np.int16)]

        def broken_embed(*args, **kwargs):
            raise AssertionError("native embed should not be called")

        model.embed = broken_embed  # type: ignore[method-assign]
        calls: list[tuple[int, ...]] = []

        def encode_fn(tokens, segment_ids, padding_mask):
            calls.append(tuple(tokens.shape))
            pooled = torch.zeros((tokens.shape[0], 1, 4), dtype=torch.float32)
            pooled[:, 0, 0] = 1.0
            return pooled, torch.ones((tokens.shape[0], 1), dtype=torch.bool)

    with when("embed_tokens runs with the custom function"):
        vectors = embed_tokens(model, segments, "cpu", encode_fn=encode_fn)

    with then("the custom encoder is used and the vectors are normalized"):
        assert calls == [(1, 5)]
        assert torch.allclose(vectors[:, 0], torch.ones(1))
    return


def test_embed_windows_uses_the_supplied_encode_fn():
    with given("a model whose native embed fails and a custom encode function"):
        model = FakeAutoencoder().eval()
        windows = [[np.array([4, 5, 6], dtype=np.int16)]]

        def broken_embed(*args, **kwargs):
            raise AssertionError("native embed should not be called")

        model.embed = broken_embed  # type: ignore[method-assign]
        calls: list[tuple[int, ...]] = []

        def encode_fn(tokens, segment_ids, padding_mask):
            calls.append(tuple(tokens.shape))
            pooled = torch.zeros((tokens.shape[0], 1, 4), dtype=torch.float32)
            pooled[:, 0, 1] = 1.0
            return pooled, torch.ones((tokens.shape[0], 1), dtype=torch.bool)

    with when("embed_windows runs with the custom function"):
        vectors = embed_windows(model, windows, "cpu", encode_fn=encode_fn)

    with then("the custom encoder is used and the vectors are normalized"):
        assert calls == [(1, 5)]
        assert torch.allclose(vectors[:, 1], torch.ones(1))
    return


def test_checkpoint_embedder_builds_and_uses_the_optimized_encoder(monkeypatch):
    with given("a patched checkpoint loader and inference function builder"):
        fake_model = FakeAutoencoder().eval()
        built: list[bool] = []

        def fake_load(path, device):
            return fake_model

        def fake_builder(model, *, compile_model=False, dynamic=True):
            built.append(bool(compile_model))
            return model.embed

        monkeypatch.setattr("src.search.embedder.load_frozen_encoder", fake_load)
        monkeypatch.setattr(
            "src.search.embedder.build_inference_encode_fn", fake_builder
        )

    with when("a CheckpointEmbedder is created with compile_model enabled"):
        embedder = CheckpointEmbedder(
            "unused.pt", device="cpu", batch_size=4, compile_model=True
        )
        vectors = embedder.embed([np.array([4, 5, 6], dtype=np.int16)])
        window_vectors = embedder.embed_windows([[np.array([4, 5, 6], dtype=np.int16)]])

    with then("the builder receives the compiled flag and embedding works"):
        assert built == [True]
        assert embedder.encode_fn is not None
        assert vectors.shape[1] == 4
        assert window_vectors.shape[1] == 4
    return


def test_optimized_inference_flags_are_exposed_by_the_clis():
    with given("the ingest, serve and search CLIs"):
        from src.run.ingest_pgn import parse_args as parse_ingest
        from src.run.search_positions import parse_args as parse_search
        from src.run.serve_position_search import parse_args as parse_serve

    with when("their compile flags are parsed"):
        ingest_args = parse_ingest(["--pgn", "a.pgn", "--db", "db", "--compile-model"])
        serve_args = parse_serve(["--compile-model"])
        no_compile = parse_serve(["--no-compile-model"])
        search_args = parse_search(
            [
                "--index",
                "index",
                "--checkpoint",
                "model.pt",
                "--fen",
                "8/8/8/8/8/8/8/8 w - - 0 1",
                "--compile-model",
            ]
        )

    with then("the flags are available on all entry points"):
        assert ingest_args.compile_model is True
        assert serve_args.compile_model is True
        assert no_compile.compile_model is False
        assert search_args.compile_model is True
    return
