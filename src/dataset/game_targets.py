"""Game-level targets and window plans for downstream probes.

The autoencoder consumes a packed window of positions and returns one
bottleneck vector. This module builds fixed-size windows from a game and maps
the game-level labels (score, Elo pair, game length) to regression targets.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence, TypedDict

import numpy as np
import torch
from torch.utils.data import Dataset

from src.dataset.game_outcomes import GameOutcome
from src.dataset.puzzle_variants import pack_segments

GAME_TARGETS = ("score", "elo", "length")


@dataclass(frozen=True)
class GameTargetPlan:
    """One row per sampled (game, window start)."""

    game_index: np.ndarray
    start: np.ndarray
    window: int

    def __post_init__(self) -> None:
        if self.game_index.shape != self.start.shape:
            raise ValueError("game_index and start must have the same shape")
        if self.window < 1:
            raise ValueError("window must be positive")
        if self.start.size and int(self.start.min()) < 0:
            raise ValueError("start indices must be non-negative")
        return

    def __len__(self) -> int:
        return int(self.game_index.size)


def build_game_target_plan(
    records: Sequence[GameOutcome],
    positions_per_game: int = 4,
    window: int = 1,
    max_start: int | None = None,
    seed: int = 0,
    fixed_start: int | None = None,
) -> GameTargetPlan:
    """Sample window starts uniformly across the whole game.

    ``max_start`` optionally caps the earliest window start; ``None`` uses the
    full game. ``fixed_start`` switches to one deterministic window per game.
    """
    if window < 1:
        raise ValueError("window must be positive")
    if max_start is not None and max_start < 0:
        raise ValueError("max_start must be non-negative or None")
    if fixed_start is None and positions_per_game < 1:
        raise ValueError("positions_per_game must be positive")

    rng = np.random.default_rng(seed)
    game_index: list[np.ndarray] = []
    starts: list[np.ndarray] = []
    for index, record in enumerate(records):
        last_start = max(0, len(record.segments) - window)
        if max_start is not None:
            last_start = min(last_start, max_start)
        if fixed_start is not None:
            chosen = np.array([min(max(0, fixed_start), last_start)], dtype=np.int16)
        else:
            candidates = np.arange(last_start + 1, dtype=np.int16)
            if positions_per_game >= candidates.size:
                chosen = candidates
            else:
                chosen = np.sort(
                    rng.choice(
                        candidates,
                        size=positions_per_game,
                        replace=False,
                    )
                ).astype(np.int16)
        game_index.append(np.full(chosen.size, index, dtype=np.int32))
        starts.append(chosen)

    if not game_index:
        empty_int = np.empty(0, dtype=np.int32)
        empty_short = np.empty(0, dtype=np.int16)
        return GameTargetPlan(empty_int, empty_short, window)
    return GameTargetPlan(
        game_index=np.concatenate(game_index),
        start=np.concatenate(starts),
        window=window,
    )


def game_target_vector(record: GameOutcome, target: str) -> np.ndarray:
    """Return the raw regression target for one game."""
    if target == "score":
        return np.array([record.score], dtype=np.float32)
    if target == "elo":
        if record.white_elo <= 0 or record.black_elo <= 0:
            raise ValueError(f"game {record.game_id!r} has missing Elo values")
        return np.array([record.white_elo, record.black_elo], dtype=np.float32)
    if target == "length":
        return np.array([len(record.segments)], dtype=np.float32)
    raise ValueError(f"unknown target {target!r}; choose from {GAME_TARGETS}")


def target_statistics(
    records: Sequence[GameOutcome],
    target: str,
) -> tuple[np.ndarray, np.ndarray]:
    """Mean and standard deviation used to normalise regression targets."""
    if target == "score":
        return np.zeros(1, dtype=np.float32), np.ones(1, dtype=np.float32)
    values = np.stack(
        [game_target_vector(record, target) for record in records]
    ).astype(np.float64)
    mean = values.mean(axis=0)
    std = values.std(axis=0)
    std = np.where(std < 1e-6, 1.0, std)
    return mean.astype(np.float32), std.astype(np.float32)


def normalise_targets(
    values: np.ndarray,
    mean: np.ndarray,
    std: np.ndarray,
) -> np.ndarray:
    return ((values - mean) / std).astype(np.float32)


def denormalise_targets(
    values: np.ndarray,
    mean: np.ndarray,
    std: np.ndarray,
) -> np.ndarray:
    return (values * std + mean).astype(np.float32)


class GameTargetSample(TypedDict):
    """One window with its normalised and raw regression targets."""

    tokens: np.ndarray
    segment_ids: np.ndarray
    padding_mask: np.ndarray
    target: np.ndarray
    raw_target: np.ndarray
    ply: np.int16
    game_id: str
    source: str
    length: np.int32
    white_elo: np.int32
    black_elo: np.int32
    result: str


class GameTargetBatch(TypedDict):
    """A padded batch of game target windows."""

    tokens: torch.Tensor
    segment_ids: torch.Tensor
    padding_mask: torch.Tensor
    targets: torch.Tensor
    raw_targets: torch.Tensor
    plies: torch.Tensor
    lengths: torch.Tensor
    white_elo: torch.Tensor
    black_elo: torch.Tensor
    game_ids: list[str]
    sources: list[str]
    results: list[str]


class GameTargetDataset(Dataset):
    """Window samples with a normalised game-level regression target."""

    def __init__(
        self,
        records: Sequence[GameOutcome],
        plan: GameTargetPlan,
        target: str,
        mean: np.ndarray,
        std: np.ndarray,
    ):
        if target not in GAME_TARGETS:
            raise ValueError(f"unknown target {target!r}")
        self.records = list(records)
        self.plan = plan
        self.target = target
        self.mean = np.asarray(mean, dtype=np.float32)
        self.std = np.asarray(std, dtype=np.float32)
        if self.mean.shape != self.std.shape:
            raise ValueError("mean and std must have the same shape")
        return

    def __len__(self) -> int:
        return len(self.plan)

    def __getitem__(self, index: int) -> GameTargetSample:
        record = self.records[int(self.plan.game_index[index])]
        start = int(self.plan.start[index])
        segments = record.segments[start : start + self.plan.window]
        if not segments:
            raise IndexError(f"empty window for game {record.game_id!r}")
        tokens, segment_ids = pack_segments(segments)
        raw = game_target_vector(record, self.target)
        normalised = normalise_targets(raw, self.mean, self.std)
        return {
            "tokens": tokens,
            "segment_ids": segment_ids,
            "padding_mask": np.ones(tokens.shape[0], dtype=bool),
            "target": normalised,
            "raw_target": raw,
            "ply": np.int16(start + 1),
            "game_id": record.game_id,
            "source": record.source,
            "length": np.int32(len(record.segments)),
            "white_elo": np.int32(record.white_elo),
            "black_elo": np.int32(record.black_elo),
            "result": record.result,
        }


def collate_game_targets(batch: list[GameTargetSample]) -> GameTargetBatch:
    """Pad a batch of game windows and stack targets and metadata."""
    lengths = [len(sample["tokens"]) for sample in batch]
    max_len = max(lengths)
    tokens = np.full((len(batch), max_len), 0, dtype=np.int64)
    segment_ids = np.zeros((len(batch), max_len), dtype=np.int64)
    padding_mask = np.zeros((len(batch), max_len), dtype=bool)
    for row, sample in enumerate(batch):
        length = lengths[row]
        tokens[row, :length] = np.asarray(sample["tokens"], dtype=np.int64)
        segment_ids[row, :length] = np.asarray(sample["segment_ids"], dtype=np.int64)
        padding_mask[row, :length] = True

    return {
        "tokens": torch.from_numpy(tokens),
        "segment_ids": torch.from_numpy(segment_ids),
        "padding_mask": torch.from_numpy(padding_mask),
        "targets": torch.from_numpy(
            np.stack([sample["target"] for sample in batch]).astype(np.float32)
        ),
        "raw_targets": torch.from_numpy(
            np.stack([sample["raw_target"] for sample in batch]).astype(np.float32)
        ),
        "plies": torch.tensor(
            [int(sample["ply"]) for sample in batch], dtype=torch.long
        ),
        "lengths": torch.tensor(
            [int(sample["length"]) for sample in batch], dtype=torch.long
        ),
        "white_elo": torch.tensor(
            [int(sample["white_elo"]) for sample in batch], dtype=torch.long
        ),
        "black_elo": torch.tensor(
            [int(sample["black_elo"]) for sample in batch], dtype=torch.long
        ),
        "game_ids": [str(sample["game_id"]) for sample in batch],
        "sources": [str(sample["source"]) for sample in batch],
        "results": [str(sample["result"]) for sample in batch],
    }
