"""BDD tests for game-window collation and batch embedding."""

from __future__ import annotations

import numpy as np
import pytest
import torch

from bdd import given, then, when
from src.search.embed_batch import collate_windows, embed_windows
from src.training.window_dataset import CLS, PAD, SEP


class FakeEncoder(torch.nn.Module):
    """Fake encoder that pools a fixed CLS vector."""

    def embed(self, tokens, segment_ids, padding_mask=None):
        pooled = torch.zeros((tokens.shape[0], tokens.shape[1], 4))
        pooled[:, 0, 0] = 1.0
        return pooled, None


def test_collation_builds_cls_sep_and_padding():
    with given("two windows with different numbers of positions"):
        windows = [
            [np.array([10, 11, 12]), np.array([13, 14])],
            [np.array([15, 16])],
        ]

    with when("the windows are collated"):
        batch = collate_windows(windows)

    with then("the token, segment and padding layouts are correct"):
        tokens = batch["tokens"]
        assert tokens.shape == (2, 8)
        assert tokens[0].tolist() == [CLS, 10, 11, 12, SEP, 13, 14, SEP]
        assert tokens[1].tolist() == [CLS, 15, 16, SEP, PAD, PAD, PAD, PAD]
        assert batch["padding_mask"][1].tolist() == [
            True,
            True,
            True,
            True,
            False,
            False,
            False,
            False,
        ]
        assert batch["segment_ids"][0].tolist() == [0, 0, 0, 0, 1, 1, 1, 2]
        assert batch["segment_ids"][1].tolist() == [0, 0, 0, 1, 1, 1, 1, 1]
    return


def test_collation_rejects_an_empty_batch():
    with given("no windows"):
        windows: list[list[np.ndarray]] = []

    with when("the batch is collated"):
        with pytest.raises(ValueError):
            collate_windows(windows)

    with then("the empty batch is rejected"):
        pass
    return


def test_embed_windows_returns_one_normalized_vector_per_window():
    with given("a fake encoder and two windows"):
        model = FakeEncoder()
        windows = [
            [np.array([1, 2])],
            [np.array([3, 4]), np.array([5, 6])],
        ]

    with when("the windows are embedded"):
        vectors = embed_windows(model, windows, "cpu")

    with then("the result is normalized and has one row per window"):
        assert vectors.shape == (2, 4)
        assert torch.allclose(vectors[:, 0], torch.ones(2))
        assert torch.allclose(vectors.norm(dim=1), torch.ones(2))
    return


def test_embed_windows_honours_the_batch_size():
    with given("a fake encoder and two windows"):
        model = FakeEncoder()
        windows = [[np.array([1, 2])], [np.array([3, 4])]]

    with when("the windows are embedded one at a time"):
        vectors = embed_windows(model, windows, "cpu", batch_size=1)

    with then("both windows are still returned"):
        assert vectors.shape == (2, 4)
    return


def test_embed_windows_handles_an_empty_batch():
    with given("no windows"):
        model = FakeEncoder()
        windows: list[list[np.ndarray]] = []

    with when("the empty batch is embedded"):
        vectors = embed_windows(model, windows, "cpu")

    with then("the result is empty"):
        assert vectors.shape == (0, 0)
    return
