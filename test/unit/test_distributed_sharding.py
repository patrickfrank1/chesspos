from __future__ import annotations

import pytest
import torch.utils.data as tud

from bdd import then, when
from src.training.window_dataset import (
    StreamingWindowDataset,
    WindowDataset,
    WindowDatasetConfig,
    rank_worker_shard_indices,
)


class WorkerInfo:
    """Minimal stand-in for the DataLoader worker info object."""

    def __init__(self, worker_id: int, num_workers: int) -> None:
        self.id = worker_id
        self.num_workers = num_workers
        return


def test_rank_worker_shard_indices_partitions_shards():
    # Given six shards split over two ranks and two workers per rank
    all_indices = list(range(6))
    assignments = {
        (rank, worker): rank_worker_shard_indices(
            all_indices, rank=rank, world_size=2, worker_id=worker, num_workers=2
        )
        for rank in range(2)
        for worker in range(2)
    }

    # When the assignments are inspected
    # Then each shard belongs to exactly one rank/worker pair
    with then("the shard partition is complete and disjoint"):
        assert assignments[(0, 0)] == [0, 4]
        assert assignments[(0, 1)] == [2]
        assert assignments[(1, 0)] == [1, 5]
        assert assignments[(1, 1)] == [3]
        everything = sorted(sum(assignments.values(), []))
        assert everything == all_indices


def test_window_dataset_config_rejects_out_of_range_rank():
    # Given a single-process dataset config
    # When a rank outside the world size is requested
    # Then the config refuses to build
    with then("an impossible rank raises"):
        with pytest.raises(ValueError):
            WindowDatasetConfig(rank=2, world_size=2)
    return


def test_eager_window_dataset_keeps_only_the_rank_games():
    # Given six preloaded games
    games = [object() for _ in range(6)]
    config = WindowDatasetConfig(games=games, rank=1, world_size=2)

    # When the dataset is built on rank 1
    dataset = WindowDataset(config)

    # Then the other rank's games are excluded
    with then("rank 1 owns the odd-indexed games"):
        assert len(dataset) == 3
        assert all(game is not None for game in dataset.games)
    return


def test_streaming_worker_shards_start_from_the_rank_slice(monkeypatch):
    # Given a streaming dataset with six shards and rank 1 of 2
    dataset = object.__new__(StreamingWindowDataset)
    dataset.shards = [f"s{index}" for index in range(6)]
    dataset.config = WindowDatasetConfig(rank=1, world_size=2, num_workers=2)

    # When the worker shard assignment is computed without a DataLoader worker
    with when("no worker id is available"):
        no_worker = dataset._worker_shard_indices()

    # Then the rank slice is used
    with then("rank 1 sees the odd shards"):
        assert no_worker == [1, 3, 5]

    # When worker 1 of 2 asks for its share
    monkeypatch.setattr(tud, "get_worker_info", lambda: WorkerInfo(1, 2))
    with when("worker 1 of 2 claims its share"):
        worker_one = dataset._worker_shard_indices()

    # Then the worker gets every second shard of the rank slice
    with then("workers partition the rank slice"):
        assert worker_one == [3]
    return
