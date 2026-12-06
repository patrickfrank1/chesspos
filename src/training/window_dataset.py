from __future__ import annotations

import json
import os
from collections import deque
from collections.abc import Iterator, Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path
from queue import Queue
from threading import Thread
from typing import Any, NotRequired, TypedDict

import numpy as np
import pyarrow.parquet as pq
import torch
from torch.utils.data import Dataset, IterableDataset

from src.dataset.motif_features import (
    MotifFeatureCodec,
    decode_tokens,
)
from src.dataset.motifs import MotifSchema
from src.training.optimized_data import (
    OptimizedLayout,
    list_optimized_shards,
    read_local_optimized_shards,
)
from src.dataset.token_stream import (
    CASTLE_BASE,
    CLS,
    EMPTY,
    EP_BASE,
    PAD,
    PIECE_BASE,
    SEP,
    TURN_WHITE,
    VOCAB_SIZE,
    resolve_max_segments,
)
from src.modeling.masking import IGNORE_INDEX, MaskingConfig, mask_stream


@dataclass
class WindowDatasetConfig:
    data_dir: str = ""
    games: Sequence[Any] | None = None
    max_seq_len: int = 2048
    max_segments: int | None = None
    p_single: float = 0.15
    p_few: float = 0.09
    few_min: int = 2
    few_max: int = 12
    masking: MaskingConfig = field(default_factory=MaskingConfig)
    seed: int | None = None
    apply_masking: bool = True
    force_mode: str | None = None
    balanced_modes: bool = True
    unigram_weights: np.ndarray | None = None
    full_reconstruction_weights: bool = False
    shuffle_buffer: int = 0
    prefetch_shards: int = 0
    resume_step: int = 0
    batch_size: int = 1
    accum_steps: int = 1
    num_workers: int = 1
    remote_repo: str | None = None
    remote_split: str = "train"
    remote_revision: str | None = None
    remote_cache_dir: str = "data/hf-shards"
    remote_delete: bool = True
    optimized_repo: str | None = None
    optimized_dir: str = ""
    optimized_cache_dir: str = "data/hf-optimized"
    optimized_repo_revision: str | None = None
    optimized_delete: bool = True
    optimized_batch_size: int = 2048
    source_revision: str | None = None
    motif_schema_hash: str | None = None
    read_features: bool = True
    rank: int = 0
    world_size: int = 1

    def __post_init__(self) -> None:
        self.max_segments = resolve_max_segments(self.max_seq_len, self.max_segments)
        if self.world_size < 1:
            raise ValueError("world_size must be at least 1")
        if not 0 <= self.rank < self.world_size:
            raise ValueError(
                f"rank={self.rank} is outside world_size={self.world_size}"
            )
        if self.optimized_dir and self.optimized_repo is not None:
            raise ValueError("optimized_dir and optimized_repo are mutually exclusive")
        if self.optimized_dir or self.optimized_repo is not None:
            if self.remote_repo is not None:
                raise ValueError(
                    "optimized mode is mutually exclusive with remote_repo"
                )
            if self.data_dir:
                raise ValueError("optimized mode is mutually exclusive with data_dir")
            if not self.source_revision:
                raise ValueError(
                    "optimized mode requires source_revision for the token tree"
                )
            if self.read_features and not self.motif_schema_hash:
                raise ValueError(
                    "reading features requires motif_schema_hash for the feature tree"
                )
        if self.optimized_batch_size <= 0:
            raise ValueError("optimized_batch_size must be positive")
        return

    @property
    def n_segments(self) -> int:
        """Segment capacity, resolved from ``max_seq_len`` in ``__post_init__``."""
        if self.max_segments is None:
            raise ValueError("max_segments was not resolved")
        return self.max_segments

    @property
    def effective_batch_size(self) -> int:
        """Windows consumed per optimizer step (micro-batch x accumulation)."""
        return self.batch_size * self.accum_steps


class WindowSample(TypedDict):
    """One packed training window: token arrays plus optional provenance."""

    tokens: np.ndarray
    targets: np.ndarray
    weights: NotRequired[np.ndarray]
    game_id: NotRequired[int]
    start_index: NotRequired[int]
    motifs: NotRequired[np.ndarray]
    metadata: NotRequired[dict[str, int]]


@dataclass
class OptimizedGame:
    """One game decoded from the optimized token + feature trees."""

    segments: list[np.ndarray]
    feature_blob: bytes
    metadata: dict[str, int]


def optimized_mode(config: WindowDatasetConfig) -> bool:
    """True when the config reads the optimized dataset."""
    return bool(config.optimized_dir) or config.optimized_repo is not None


def optimized_codec(config: WindowDatasetConfig) -> MotifFeatureCodec | None:
    """Resolve and validate the motif codec for an optimized config."""
    if not config.read_features:
        return None
    codec = MotifFeatureCodec(MotifSchema.default())
    if config.motif_schema_hash != codec.schema_hash:
        raise ValueError(
            "motif_schema_hash does not match MotifSchema.default(): "
            f"{config.motif_schema_hash} != {codec.schema_hash}"
        )
    return codec


def game_segments(game: Any) -> Sequence[np.ndarray]:
    """Return the token segments of an optimized game or a plain segment list."""
    if isinstance(game, OptimizedGame):
        return game.segments
    return game


def rank_worker_shard_indices(
    all_indices: Sequence[int],
    rank: int,
    world_size: int,
    worker_id: int,
    num_workers: int,
) -> list[int]:
    """Partition shard indices across ranks first, then across workers.

    Rank ``rank`` takes the strided slice ``all_indices[rank::world_size]``;
    the DataLoader workers of that rank then take round-robin subsets of the
    slice. The combined assignment is disjoint and complete, and depends only
    on the rank/world size, so a resumed run reconstructs it exactly.
    """
    if world_size < 1 or not 0 <= rank < world_size:
        raise ValueError(f"invalid rank={rank} for world_size={world_size}")
    if num_workers < 1 or not 0 <= worker_id < num_workers:
        raise ValueError(f"invalid worker_id={worker_id} for {num_workers} workers")
    rank_indices = list(all_indices)[rank::world_size]
    return rank_indices[worker_id::num_workers]


def worker_skip_windows(
    resume_step: int, batch_size: int, num_workers: int, worker_id: int
) -> int:
    """Windows this worker already consumed within the first ``resume_step`` steps.

    A DataLoader with ``num_workers`` serves batches round-robin: batch ``i``
    comes from worker ``i % num_workers``. After ``resume_step`` steps the
    worker has produced ``ceil((resume_step - worker_id) / num_workers)``
    batches, i.e. that many times ``batch_size`` windows. With a single
    process (``num_workers <= 1``) the skip covers every window consumed so
    far. An exact stream position further requires the same ``num_workers``
    as the original run. The resumed loader restarts its round-robin at
    worker 0, so batch order may rotate within one worker cycle; the window
    multiset is preserved exactly.
    """
    if resume_step <= 0 or worker_id >= resume_step:
        return 0
    if num_workers <= 1:
        return resume_step * batch_size
    batches = (resume_step - worker_id - 1) // num_workers + 1
    return batches * batch_size


def build_mode_pattern(masking: MaskingConfig, period: int = 50) -> list[str]:
    """Deterministic per-index mode pattern matching the mode probabilities.

    Modes are interleaved with a largest-deficit schedule instead of being
    grouped in blocks. The period is a multiple of the 0.3/0.7 default
    mixture, so the default pattern contains exactly 15 rectangle and 35
    skip-gram slots while every short prefix stays close to the mixture.
    """
    probs = {
        "random": masking.p_random,
        "board": masking.p_board,
        "span": masking.p_span,
        "rect": masking.p_rect,
        "skip_gram": masking.p_skip_gram,
    }
    total = sum(probs.values())
    if total <= 0:
        return ["random"] * period
    probabilities = {mode: value / total for mode, value in probs.items()}
    taken = {mode: 0 for mode in probs}
    pattern: list[str] = []
    for index in range(period):
        mode = max(
            probs,
            key=lambda candidate: (
                (index + 1) * probabilities[candidate] - taken[candidate]
            ),
        )
        pattern.append(mode)
        taken[mode] += 1
    return pattern


def unigram_counts(games: Sequence[Any]) -> np.ndarray:
    counts = np.zeros(VOCAB_SIZE, dtype=np.int64)
    for game in games:
        segments = game.segments if isinstance(game, OptimizedGame) else game
        for segment in segments:
            counts += np.bincount(segment, minlength=VOCAB_SIZE)
    return counts


def inverse_frequency_weights(
    counts: np.ndarray, alpha: float = 1.0, cap: float = 100.0
) -> np.ndarray:
    counts = np.asarray(counts, dtype=np.float64)
    p = (counts + alpha) / (counts.sum() + alpha * counts.size)
    w = 1.0 / p
    w /= w.min()
    return np.minimum(w, cap).astype(np.float32)


TOKEN_WEIGHT_PRESETS = ("invfreq", "balanced-v1")

# Per-colour piece order follows the token stream: pawn, knight, bishop, rook,
# queen, king. Empty squares stay at 1.0; pieces remain above it so rare pieces
# keep signal; the solved structural tokens are down-weighted and CLS/SEP are
# dropped from the loss entirely.
_BALANCED_V1_PIECE_WEIGHTS = (2.0, 3.0, 3.0, 3.5, 4.0, 3.0)


def balanced_v1_weights() -> np.ndarray:
    """Return the fixed per-token table proposed after the 6M run."""
    weights = np.zeros(VOCAB_SIZE, dtype=np.float32)
    weights[EMPTY] = 1.0
    for offset, value in enumerate(_BALANCED_V1_PIECE_WEIGHTS):
        weights[PIECE_BASE + offset] = value
        weights[PIECE_BASE + 6 + offset] = value
    weights[TURN_WHITE : TURN_WHITE + 2] = 2.0
    weights[CASTLE_BASE:EP_BASE] = 2.0
    weights[EP_BASE:VOCAB_SIZE] = 2.0
    return weights


def token_weights(
    preset: str, counts: np.ndarray | None = None, cap: float = 100.0
) -> np.ndarray:
    """Resolve a per-token loss-weight table by preset name.

    ``invfreq`` reproduces the historical unigram scheme; ``balanced-v1`` is a
    fixed table that needs no corpus statistics. ``PAD``, ``MASK``, ``CLS`` and
    ``SEP`` are zero in the fixed table so structural tokens carry no loss.
    """
    if preset == "balanced-v1":
        return balanced_v1_weights()
    if preset == "invfreq":
        if counts is None:
            raise ValueError("invfreq token weights require unigram counts")
        return inverse_frequency_weights(counts, cap=cap)
    raise ValueError(f"unknown token-weight preset: {preset!r}")


class WindowDataset(Dataset):
    def __init__(self, config: WindowDatasetConfig):
        self.config = config
        self.mode_pattern = build_mode_pattern(config.masking)
        has_feature_games = (
            config.games is not None and config.motif_schema_hash is not None
        )
        self.codec = (
            optimized_codec(config)
            if optimized_mode(config) or has_feature_games
            else None
        )
        self.games: Sequence[Any]
        if config.games is not None:
            self.games = list(config.games)[config.rank :: config.world_size]
            return
        if optimized_mode(config):
            self.games = _load_optimized_games(config)
        else:
            loaded: list[Any] = []
            for path in sorted(Path(config.data_dir).rglob("*.parquet")):
                loaded.extend(_load_game_segments(path))
            self.games = loaded
        self.games = list(self.games)[config.rank :: config.world_size]
        return

    def __len__(self) -> int:
        return len(self.games)

    def __getitem__(self, index: int) -> WindowSample:
        config = self.config
        seed = None if config.seed is None else config.seed + index
        rng = np.random.default_rng(seed)
        mode = config.force_mode
        if mode is None and config.balanced_modes:
            mode = self.mode_pattern[index % len(self.mode_pattern)]
        return _build_window_for_game(
            self.games[index],
            config,
            rng,
            mode,
            game_id=index,
            codec=self.codec,
        )


def _sample_segments(
    segments: list[np.ndarray],
    rng: np.random.Generator,
    config: WindowDatasetConfig,
) -> tuple[list[np.ndarray], int]:
    n = len(segments)
    u = rng.random()
    if u < config.p_single or n < config.few_min:
        start = int(rng.integers(n))
        return [segments[start]], start
    if u < config.p_single + config.p_few:
        k = int(rng.integers(config.few_min, min(config.few_max, n) + 1))
        return _sample_few(segments, rng, config, k)
    return _sample_full(segments, rng, config)


def _sample_few(
    segments: list[np.ndarray],
    rng: np.random.Generator,
    config: WindowDatasetConfig,
    k: int,
) -> tuple[list[np.ndarray], int]:
    """Sample up to k consecutive segments without exceeding the token budget."""
    budget = config.max_seq_len - 1
    start = int(rng.integers(len(segments) - k + 1))
    chosen: list[np.ndarray] = []
    used = 0
    for i in range(start, min(start + k, len(segments))):
        cost = int(len(segments[i])) + 1
        if chosen and used + cost > budget:
            break
        chosen.append(segments[i])
        used += cost
    if not chosen:
        chosen = [segments[start][: budget - 1]]
    return chosen, start


def _sample_full(
    segments: list[np.ndarray],
    rng: np.random.Generator,
    config: WindowDatasetConfig,
) -> tuple[list[np.ndarray], int]:
    budget = config.max_seq_len - 1
    lengths = np.fromiter((len(s) for s in segments), dtype=np.int64)
    total = int(lengths.sum() + len(segments))
    if total <= budget and len(segments) <= config.n_segments:
        return list(segments), 0
    start = int(rng.integers(len(segments)))
    chosen: list[np.ndarray] = []
    used = 0
    for i in range(start, len(segments)):
        cost = int(lengths[i]) + 1
        if used + cost > budget or len(chosen) >= config.n_segments:
            break
        chosen.append(segments[i])
        used += cost
    if not chosen:
        chosen = [segments[start][: budget - 1]]
    return chosen, start


def _sample_long(
    segments: list[np.ndarray],
    rng: np.random.Generator,
    config: WindowDatasetConfig,
    min_segments: int,
) -> tuple[list[np.ndarray], int]:
    """Sample a full-budget window guaranteed to hold at least min_segments."""
    budget = config.max_seq_len - 1
    lengths = np.fromiter((len(s) for s in segments), dtype=np.int64)
    total = int(lengths.sum() + len(segments))
    if total <= budget and len(segments) <= config.n_segments:
        return list(segments), 0
    max_start = len(segments) - min_segments
    if max_start < 0:
        return list(segments), 0
    start = int(rng.integers(max_start + 1))
    chosen: list[np.ndarray] = []
    used = 0
    for i in range(start, len(segments)):
        cost = int(lengths[i]) + 1
        if used + cost > budget or len(chosen) >= config.n_segments:
            break
        chosen.append(segments[i])
        used += cost
    return chosen, start


def _full_reconstruction_weights(
    tokens: np.ndarray,
    gold: np.ndarray,
    unigram_weights: np.ndarray | None,
) -> np.ndarray:
    """Weight every non-padding position by the gold token's frequency.

    Reconstruction objectives supervise visible tokens too, unlike masked
    language modelling where only the masked positions carry a target.
    """
    weights = np.ones(tokens.shape, dtype=np.float32)
    if unigram_weights is not None:
        weights *= unigram_weights[gold.astype(np.int64)]
    weights[tokens == PAD] = 0.0
    return weights


def _build_window(
    segments: list[np.ndarray],
    config: WindowDatasetConfig,
    rng: np.random.Generator,
    mode: str | None,
    game_id: int = 0,
    *,
    feature_blob: bytes | None = None,
    metadata: Mapping[str, int] | None = None,
    codec: MotifFeatureCodec | None = None,
) -> WindowSample:
    """Sample, pack, and mask one window from a game's segments."""
    if mode in ("board", "span", "skip_gram"):
        if len(segments) >= config.masking.min_context_segments:
            segments, start = _sample_long(
                segments, rng, config, config.masking.min_context_segments
            )
        else:
            mode = "random"
            segments, start = _sample_segments(segments, rng, config)
    else:
        segments, start = _sample_segments(segments, rng, config)
    tokens = _pack(segments)
    if config.apply_masking:
        masked, targets, weights = mask_stream(tokens, config.masking, rng, mode)
        if config.full_reconstruction_weights:
            gold = np.where(targets != IGNORE_INDEX, targets, tokens)
            weights = _full_reconstruction_weights(tokens, gold, config.unigram_weights)
        elif config.unigram_weights is not None:
            hit = targets != IGNORE_INDEX
            weights[hit] *= config.unigram_weights[targets[hit]]
    else:
        masked = tokens
        targets = np.full(tokens.shape, IGNORE_INDEX, dtype=np.int16)
        weights = np.zeros(tokens.shape, dtype=np.float32)
        if config.full_reconstruction_weights:
            weights = _full_reconstruction_weights(
                tokens, tokens, config.unigram_weights
            )
    sample: WindowSample = {
        "tokens": masked,
        "targets": targets,
        "weights": weights,
        "game_id": game_id,
        "start_index": start,
    }
    if feature_blob is not None and codec is not None:
        sample["motifs"] = codec.decode_range(feature_blob, start, len(segments))
    if metadata is not None:
        sample["metadata"] = dict(metadata)
    return sample


def _build_window_for_game(
    game: OptimizedGame | list[np.ndarray],
    config: WindowDatasetConfig,
    rng: np.random.Generator,
    mode: str | None,
    game_id: int = 0,
    *,
    codec: MotifFeatureCodec | None = None,
) -> WindowSample:
    """Build a window from either an optimized record or plain segments."""
    if isinstance(game, OptimizedGame):
        return _build_window(
            game.segments,
            config,
            rng,
            mode,
            game_id=game_id,
            feature_blob=game.feature_blob,
            metadata=game.metadata,
            codec=codec,
        )
    return _build_window(game, config, rng, mode, game_id=game_id)


@dataclass
class ShardGames:
    """Iterate a shard's games from one packed token array.

    Splitting each game's segment slices lazily keeps steady-state memory at
    roughly the packed ``int16`` array instead of a Python list of millions of
    small NumPy objects (which costs ~4–5x more).
    """

    values: np.ndarray
    offsets: np.ndarray

    def __len__(self) -> int:
        return max(0, len(self.offsets) - 1)

    def __iter__(self):
        for index in range(len(self.offsets) - 1):
            stream = self.values[self.offsets[index] : self.offsets[index + 1]]
            segments = _split_segments(stream)
            if segments:
                yield segments
        return


def _load_shard_games(path: Path) -> ShardGames:
    """Read one shard into a single packed array plus per-game offsets."""
    table = pq.read_table(path, columns=["packed"])
    column = table.column("packed").combine_chunks()
    if len(column) == 0:
        return ShardGames(np.empty(0, dtype=np.int16), np.zeros(1, dtype=np.int64))
    offsets = np.asarray(column.offsets)
    values = (
        column.flatten().to_numpy(zero_copy_only=False).astype(np.int16, copy=False)
    )
    return ShardGames(values, offsets)


TOKEN_COLUMNS = [
    "game_id",
    "n_positions",
    "tokens",
    "white_elo",
    "black_elo",
    "result",
    "row_index",
]
FEATURE_COLUMNS = [
    "game_id",
    "n_positions",
    "features",
    "row_index",
    "white_elo",
    "black_elo",
    "result",
]


def _local_optimized_pairs(
    config: WindowDatasetConfig,
) -> list[tuple[Path, Path | None]]:
    """List local token shards and their matching feature shards."""
    root = Path(config.optimized_dir)
    shards = read_local_optimized_shards(
        root,
        str(config.source_revision),
        config.remote_split,
        motif_schema_hash=config.motif_schema_hash,
        read_features=config.read_features,
    )
    if not shards:
        raise ValueError(
            "no complete optimized shards under "
            f"{root}/tokens/{config.source_revision}/{config.remote_split}"
        )
    return [
        (
            root / shard.token_path,
            root / shard.feature_path if shard.feature_path is not None else None,
        )
        for shard in shards
    ]


def _remote_optimized_paths(
    config: WindowDatasetConfig,
) -> list[tuple[str, str | None]]:
    """List remote token shards and derive their feature-tree paths."""
    if config.optimized_repo is None:
        raise ValueError("optimized_repo is required for remote optimized mode")
    shards = list_optimized_shards(
        config.optimized_repo,
        str(config.source_revision),
        config.remote_split,
        motif_schema_hash=(config.motif_schema_hash if config.read_features else None),
        repo_revision=config.optimized_repo_revision,
    )
    if not shards:
        raise ValueError(
            "no complete optimized shards under "
            f"{config.optimized_repo}/tokens/{config.source_revision}/"
            f"{config.remote_split}"
        )
    return [(shard.token_path, shard.feature_path) for shard in shards]


def _iter_optimized_shard(
    token_path: Path,
    feature_path: Path | None,
    codec: MotifFeatureCodec | None,
    batch_size: int,
) -> Iterator[OptimizedGame]:
    """Stream one optimized shard, validating token/feature row alignment.

    With ``feature_path`` omitted only the token tree is read and the yielded
    games carry an empty feature blob; the caller then runs token-only.
    """
    token_file = pq.ParquetFile(token_path)
    expected_rows = token_file.metadata.num_rows
    rows = 0
    if feature_path is None:
        for token_batch in token_file.iter_batches(
            batch_size=batch_size, columns=TOKEN_COLUMNS
        ):
            tokens = token_batch.to_pydict()
            for index in range(token_batch.num_rows):
                n_positions = int(tokens["n_positions"][index])
                stream = decode_tokens(tokens["tokens"][index], n_positions)
                segments = _split_segments(stream.astype(np.int16))
                if len(segments) != n_positions:
                    raise ValueError(
                        f"token framing/segment mismatch in {token_path}: "
                        f"{len(segments)} != {n_positions}"
                    )
                rows += 1
                yield OptimizedGame(
                    segments=segments,
                    feature_blob=b"",
                    metadata={
                        "result": int(tokens["result"][index]),
                        "white_elo": int(tokens["white_elo"][index]),
                        "black_elo": int(tokens["black_elo"][index]),
                        "n_positions": n_positions,
                    },
                )
        if rows != expected_rows:
            raise ValueError(
                f"optimized shard {token_path} yielded {rows} rows, "
                f"expected {expected_rows}"
            )
        return

    if codec is None:
        raise ValueError("reading features requires a motif codec")
    feature_file = pq.ParquetFile(feature_path)
    if token_file.metadata.num_rows != feature_file.metadata.num_rows:
        raise ValueError(
            "optimized token/feature row counts differ for "
            f"{token_path}: {token_file.metadata.num_rows} != "
            f"{feature_file.metadata.num_rows}"
        )
    token_batches = token_file.iter_batches(
        batch_size=batch_size, columns=TOKEN_COLUMNS
    )
    feature_batches = feature_file.iter_batches(
        batch_size=batch_size, columns=FEATURE_COLUMNS
    )
    for token_batch, feature_batch in zip(token_batches, feature_batches):
        if token_batch.num_rows != feature_batch.num_rows:
            raise ValueError(
                f"optimized token/feature batch lengths differ for {token_path}"
            )
        tokens = token_batch.to_pydict()
        features = feature_batch.to_pydict()
        for index in range(token_batch.num_rows):
            game_id = int(tokens["game_id"][index])
            n_positions = int(tokens["n_positions"][index])
            if int(features["game_id"][index]) != game_id:
                raise ValueError(f"game_id mismatch in optimized shard {token_path}")
            if int(features["n_positions"][index]) != n_positions:
                raise ValueError(
                    f"n_positions mismatch in optimized shard {token_path}"
                )
            if int(features["row_index"][index]) != int(tokens["row_index"][index]):
                raise ValueError(f"row_index mismatch in optimized shard {token_path}")
            feature_blob = features["features"][index]
            if len(feature_blob) != n_positions * codec.record_bytes:
                raise ValueError(
                    "feature blob length does not match n_positions in "
                    f"{token_path}: {len(feature_blob)} != "
                    f"{n_positions} * {codec.record_bytes}"
                )
            stream = decode_tokens(tokens["tokens"][index], n_positions)
            segments = _split_segments(stream.astype(np.int16))
            if len(segments) != n_positions:
                raise ValueError(
                    f"token framing/segment mismatch in {token_path}: "
                    f"{len(segments)} != {n_positions}"
                )
            for key in (
                "white_elo",
                "black_elo",
                "result",
            ):
                if int(tokens[key][index]) != int(features[key][index]):
                    raise ValueError(
                        f"{key} mismatch between optimized trees in {token_path}"
                    )
            metadata = {
                "result": int(tokens["result"][index]),
                "white_elo": int(tokens["white_elo"][index]),
                "black_elo": int(tokens["black_elo"][index]),
                "n_positions": n_positions,
            }
            rows += 1
            yield OptimizedGame(
                segments=segments,
                feature_blob=feature_blob,
                metadata=metadata,
            )
    if rows != expected_rows:
        raise ValueError(
            f"optimized shard {token_path} yielded {rows} rows, "
            f"expected {expected_rows}"
        )
    return


@dataclass
class OptimizedShard:
    """Lazily iterate one optimized token/feature shard pair."""

    token_path: Path | str
    feature_path: Path | str | None
    batch_size: int = 2048
    delete: bool = False

    def iter_games(self, codec: MotifFeatureCodec | None) -> Iterator[OptimizedGame]:
        yield from _iter_optimized_shard(
            Path(self.token_path),
            Path(self.feature_path) if self.feature_path is not None else None,
            codec,
            self.batch_size,
        )

    def close(self) -> None:
        """Delete fetched shards when configured to do so."""
        if not self.delete:
            return
        from src.training.hf_data import delete_shard

        delete_shard(self.token_path)
        if self.feature_path is not None:
            delete_shard(self.feature_path)
        return


def _load_optimized_games(config: WindowDatasetConfig) -> list[OptimizedGame]:
    """Load every game from the optimized dataset (eager mode)."""
    codec = optimized_codec(config)
    games: list[OptimizedGame] = []
    if config.optimized_dir:
        for token, feature in _local_optimized_pairs(config):
            games.extend(
                _iter_optimized_shard(
                    token, feature, codec, config.optimized_batch_size
                )
            )
        return games

    from src.training.hf_data import delete_shard, fetch_shard

    if config.optimized_repo is None:
        raise ValueError("optimized_repo is required for remote optimized mode")
    for token, feature in _remote_optimized_paths(config):
        local_token = fetch_shard(
            config.optimized_repo,
            token,
            cache_dir=config.optimized_cache_dir,
            revision=config.optimized_repo_revision,
        )
        local_feature = (
            fetch_shard(
                config.optimized_repo,
                feature,
                cache_dir=config.optimized_cache_dir,
                revision=config.optimized_repo_revision,
            )
            if feature is not None
            else None
        )
        try:
            games.extend(
                _iter_optimized_shard(
                    local_token,
                    local_feature,
                    codec,
                    config.optimized_batch_size,
                )
            )
        finally:
            if config.optimized_delete:
                delete_shard(local_token)
                if local_feature is not None:
                    delete_shard(local_feature)
    return games


def _load_game_segments(
    path: Path, max_workers: int | None = None
) -> list[list[np.ndarray]]:
    """Load games from a parquet file, or recursively from a directory.

    Directories (e.g. a hub snapshot's ``{split}/{archive_id}/`` layout) are
    searched recursively for ``*.parquet`` shards; other files such as
    ``.meta.json`` sidecars are ignored. Shards are loaded in parallel with a
    thread pool (parquet decoding releases the GIL); ``max_workers=None``
    uses all CPUs, and results keep shard order so loading stays
    deterministic.
    """
    if path.is_dir():
        shards = sorted(path.rglob("*.parquet"))
        if not shards:
            return []
        workers = min(len(shards), max_workers or os.cpu_count() or 1)
        games: list[list[np.ndarray]] = []
        with ThreadPoolExecutor(max_workers=workers) as pool:
            for shard_games in pool.map(_load_game_segments, shards):
                games.extend(shard_games)
        return games
    return list(_load_shard_games(path))


def _iter_shard_games(shards: list[Path], prefetch_shards: int):
    """Yield shard game lists in order, decoding ahead in a bounded window."""
    if prefetch_shards <= 0:
        for shard in shards:
            yield _load_game_segments(shard)
        return
    with ThreadPoolExecutor(max_workers=prefetch_shards) as pool:
        pending = deque()
        shard_iter = iter(shards)
        for _ in range(prefetch_shards):
            try:
                shard = next(shard_iter)
            except StopIteration:
                break
            pending.append(pool.submit(_load_game_segments, shard))
        while pending:
            games = pending.popleft().result()
            try:
                shard = next(shard_iter)
            except StopIteration:
                pass
            else:
                pending.append(pool.submit(_load_game_segments, shard))
            yield games
    return


def load_game_pool(
    data_dir: str | Path,
    max_games: int,
    prefetch_shards: int = 2,
) -> list[list[np.ndarray]]:
    """Load a bounded validation pool by streaming shards with prefetch.

    Only ``max_games`` are retained; at most ``prefetch_shards`` decoded
    shards are in flight at once. Use this instead of
    :func:`_load_game_segments` on a full validation directory so validation
    never materializes the whole split.
    """
    if max_games <= 0:
        raise ValueError("max_games must be positive")
    shards = sorted(Path(data_dir).rglob("*.parquet"))
    games: list[list[np.ndarray]] = []
    for shard_games in _iter_shard_games(shards, prefetch_shards):
        games.extend(shard_games)
        if len(games) >= max_games:
            break
    return games[:max_games]


def load_optimized_game_pool(
    layout: OptimizedLayout,
    max_games: int,
    *,
    prefetch_shards: int = 2,
    batch_size: int = 2048,
) -> list[OptimizedGame]:
    """Load a bounded validation pool from an optimized local snapshot.

    Only ``max_games`` games are retained; the token and feature trees are
    streamed shard by shard so a full validation split is never materialized.
    ``prefetch_shards`` is accepted for parity with :func:`load_game_pool`; the
    optimized stream is decoded lazily and stops as soon as the cap is reached,
    so it never materializes a whole shard.
    """
    if max_games <= 0:
        raise ValueError("max_games must be positive")
    if not layout.root.is_dir():
        raise ValueError(f"optimized validation root does not exist: {layout.root}")
    codec = None
    if layout.read_features:
        codec = MotifFeatureCodec(MotifSchema.default())
        if layout.motif_schema_hash != codec.schema_hash:
            raise ValueError(
                "motif_schema_hash does not match MotifSchema.default(): "
                f"{layout.motif_schema_hash} != {codec.schema_hash}"
            )
    shards = read_local_optimized_shards(
        layout.root,
        layout.source_revision,
        layout.split,
        motif_schema_hash=layout.motif_schema_hash,
        read_features=layout.read_features,
    )
    games: list[OptimizedGame] = []
    for shard in shards:
        token = layout.root / shard.token_path
        feature = (
            layout.root / shard.feature_path if shard.feature_path is not None else None
        )
        for game in _iter_optimized_shard(token, feature, codec, batch_size):
            games.append(game)
            if len(games) >= max_games:
                return games
    return games


def _split_segments(stream: np.ndarray) -> list[np.ndarray]:
    sep_positions = np.flatnonzero(stream == SEP)
    segments = []
    start = 1 if stream.size and stream[0] == CLS else 0
    for sep in sep_positions:
        if start < sep:
            segments.append(stream[start:sep])
        start = sep + 1
    if start < stream.size:
        segments.append(stream[start:])
    return segments


def _shard_counts(shard: Path, batch_size: int = 4096) -> np.ndarray:
    """Per-shard token histogram with SEP and leading-CLS framing removed.

    Row groups are processed in batches so peak memory stays bounded by
    ``batch_size`` games rather than the whole shard.
    """
    counts = np.zeros(VOCAB_SIZE, dtype=np.int64)
    parquet = pq.ParquetFile(shard)
    for batch in parquet.iter_batches(columns=["packed"], batch_size=batch_size):
        column = batch.column(0)
        if len(column) == 0:
            continue
        offsets = np.asarray(column.offsets)
        values = (
            column.flatten().to_numpy(zero_copy_only=False).astype(np.int16, copy=False)
        )
        counts += np.bincount(values, minlength=VOCAB_SIZE)
        counts[SEP] -= int((values == SEP).sum())
        counts[CLS] -= int((values[offsets[:-1]] == CLS).sum())
    return counts


def streaming_unigram_counts(
    data_dir: str | Path,
    log=None,
    log_every: int = 25,
    max_workers: int | None = None,
) -> np.ndarray:
    """Compute token counts over a split without materializing games.

    Shards whose ``.meta.json`` sidecar carries a ``unigram_counts``
    histogram (recorded at ETL time) are summed directly without touching
    the parquet files. Remaining shards are counted with a parallel parquet
    pass (mirroring :func:`unigram_counts` semantics: SEP framing tokens and
    each stream's leading CLS excluded). ``log`` is an optional callable
    receiving human-readable progress messages.
    """
    log = log or (lambda message: None)
    shards = sorted(Path(data_dir).rglob("*.parquet"))
    log(f"unigram pass: {len(shards)} shards in {data_dir}")
    counts = np.zeros(VOCAB_SIZE, dtype=np.int64)
    missing: list[Path] = []
    for shard in shards:
        sidecar = _sidecar_counts(shard)
        if sidecar is None:
            missing.append(shard)
        else:
            counts += sidecar
    if not missing:
        log(f"unigram pass: done, {int(counts.sum())} tokens counted (from sidecars)")
        return counts
    log(f"unigram pass: {len(missing)} shards without sidecar histograms")
    workers = max_workers or min(len(missing), os.cpu_count() or 1)
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for index, shard_count in enumerate(pool.map(_shard_counts, missing), start=1):
            counts += shard_count
            if index == 1 or index % log_every == 0 or index == len(missing):
                log(f"unigram pass: shard {index}/{len(missing)} done")
    log(f"unigram pass: done, {int(counts.sum())} tokens counted")
    return counts


def remote_unigram_counts(
    repo_id: str,
    split: str = "train",
    revision: str | None = None,
    cache_dir: str | None = "data/hf-shards",
    log=None,
    log_every: int = 25,
    max_workers: int = 4,
    cache_path: str | Path | None = None,
) -> np.ndarray:
    """Count tokens across a remote split, fetching and deleting each shard.

    Mirrors :func:`streaming_unigram_counts` so frequency-aware loss weighting
    works in lazy shard mode without keeping the corpus on disk. Up to
    ``max_workers`` shards are downloaded concurrently; each is removed again
    as soon as its histogram has been computed.

    When ``cache_path`` is given the histogram is stored there and reused on
    later calls whose shard inventory matches exactly, so watchdog restarts
    do not re-download the corpus.
    """
    from src.training.hf_data import delete_shard, fetch_shard, list_split_shards

    log = log or (lambda message: None)
    entries = list_split_shards(repo_id, split, revision=revision)
    shards = [path for path, _ in entries]
    log(f"remote unigram pass: {len(shards)} shards in {repo_id}/{split}")
    key = json.dumps(
        {"repo": repo_id, "split": split, "revision": revision, "shards": entries},
        sort_keys=True,
    )
    if cache_path is not None:
        cached = _load_cached_unigram(cache_path, key)
        if cached is not None:
            log(f"remote unigram pass: reused cached counts from {cache_path}")
            return cached
    counts = np.zeros(VOCAB_SIZE, dtype=np.int64)
    if not shards:
        return counts

    def count_shard(filename: str) -> np.ndarray:
        local = fetch_shard(repo_id, filename, cache_dir=cache_dir, revision=revision)
        try:
            return _shard_counts(local)
        finally:
            delete_shard(local)

    workers = max(1, min(max_workers, len(shards)))
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for index, shard_count in enumerate(pool.map(count_shard, shards), start=1):
            counts += shard_count
            if index == 1 or index % log_every == 0 or index == len(shards):
                log(f"remote unigram pass: shard {index}/{len(shards)} done")
    if cache_path is not None:
        _save_cached_unigram(cache_path, key, counts)
    log(f"remote unigram pass: done, {int(counts.sum())} tokens counted")
    return counts


def _optimized_token_counts(shard: Path, batch_size: int = 4096) -> np.ndarray:
    """Token histogram from a ``uint8_packed_v1`` token shard.

    Framing is removed exactly like the legacy ``packed`` path: the leading
    ``CLS`` and every ``SEP`` are excluded.
    """
    counts = np.zeros(VOCAB_SIZE, dtype=np.int64)
    parquet = pq.ParquetFile(shard)
    for batch in parquet.iter_batches(columns=["tokens"], batch_size=batch_size):
        for blob in batch.column(0).to_pylist():
            values = np.frombuffer(blob, dtype=np.uint8)
            if values.size <= 1:
                continue
            body = values[1:]
            counts += np.bincount(body, minlength=VOCAB_SIZE)
            counts[SEP] -= int((body == SEP).sum())
    return counts


def optimized_unigram_counts(
    root: str | Path,
    source_revision: str,
    split: str = "train",
    *,
    motif_schema_hash: str | None = None,
    read_features: bool = False,
    log=None,
    log_every: int = 25,
    max_workers: int | None = None,
) -> np.ndarray:
    """Count tokens from the optimized token tree without loading games."""
    log = log or (lambda message: None)
    shards = read_local_optimized_shards(
        Path(root),
        source_revision,
        split,
        motif_schema_hash=motif_schema_hash,
        read_features=read_features,
    )
    token_shards = [Path(root) / shard.token_path for shard in shards]
    log(f"optimized unigram pass: {len(token_shards)} token shards")
    counts = np.zeros(VOCAB_SIZE, dtype=np.int64)
    if not token_shards:
        return counts
    workers = max_workers or min(len(token_shards), os.cpu_count() or 1)
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for index, shard_count in enumerate(
            pool.map(_optimized_token_counts, token_shards), start=1
        ):
            counts += shard_count
            if index == 1 or index % log_every == 0 or index == len(token_shards):
                log(f"optimized unigram pass: shard {index}/{len(token_shards)} done")
    log(f"optimized unigram pass: done, {int(counts.sum())} tokens counted")
    return counts


def remote_optimized_unigram_counts(
    repo_id: str,
    source_revision: str,
    split: str = "train",
    *,
    motif_schema_hash: str | None = None,
    repo_revision: str | None = None,
    read_features: bool = False,
    cache_dir: str | None = "data/hf-optimized",
    log=None,
    log_every: int = 25,
    max_workers: int = 4,
    cache_path: str | Path | None = None,
) -> np.ndarray:
    """Count tokens across a remote optimized split, fetching token shards only."""
    from src.training.hf_data import delete_shard, fetch_shard

    log = log or (lambda message: None)
    shards = list_optimized_shards(
        repo_id,
        source_revision,
        split,
        motif_schema_hash=motif_schema_hash if read_features else None,
        repo_revision=repo_revision,
    )
    entries = [(shard.token_path, shard.token_bytes) for shard in shards]
    log(f"remote optimized unigram pass: {len(entries)} token shards")
    key = json.dumps(
        {
            "repo": repo_id,
            "source_revision": source_revision,
            "repo_revision": repo_revision,
            "split": split,
            "motif_schema_hash": motif_schema_hash if read_features else None,
            "shards": entries,
        },
        sort_keys=True,
    )
    if cache_path is not None:
        cached = _load_cached_unigram(cache_path, key)
        if cached is not None:
            log(f"remote optimized unigram pass: reused {cache_path}")
            return cached
    counts = np.zeros(VOCAB_SIZE, dtype=np.int64)
    if not entries:
        return counts

    def count_shard(filename: str) -> np.ndarray:
        local = fetch_shard(
            repo_id, filename, cache_dir=cache_dir, revision=repo_revision
        )
        try:
            return _optimized_token_counts(local)
        finally:
            delete_shard(local)

    workers = max(1, min(max_workers, len(entries)))
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for index, shard_count in enumerate(
            pool.map(count_shard, [path for path, _ in entries]), start=1
        ):
            counts += shard_count
            if index == 1 or index % log_every == 0 or index == len(entries):
                log(f"remote optimized unigram pass: shard {index}/{len(entries)} done")
    if cache_path is not None:
        _save_cached_unigram(cache_path, key, counts)
    log(f"remote optimized unigram pass: done, {int(counts.sum())} tokens counted")
    return counts


def _load_cached_unigram(cache_path: str | Path, key: str) -> np.ndarray | None:
    """Load a cached histogram if it matches the current shard inventory."""
    try:
        with np.load(cache_path, allow_pickle=False) as data:
            if str(data["key"].item()) != key:
                return None
            counts = np.asarray(data["counts"])
    except (OSError, KeyError, ValueError):
        return None
    if counts.shape != (VOCAB_SIZE,):
        return None
    return counts.astype(np.int64, copy=False)


def _save_cached_unigram(cache_path: str | Path, key: str, counts: np.ndarray) -> None:
    """Persist a histogram together with the shard-inventory key."""
    path = Path(cache_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(path, counts=counts, key=np.asarray(key))
    return


def _sidecar_counts(shard: Path) -> np.ndarray | None:
    """Per-shard histogram from the ``.meta.json`` sidecar, if it has one."""
    sidecar = shard.with_suffix(".meta.json")
    if not sidecar.exists():
        return None
    try:
        payload = json.loads(sidecar.read_text(encoding="utf-8"))
        counts = payload["stats"]["unigram_counts"]
    except (OSError, ValueError, KeyError, TypeError):
        return None
    if not isinstance(counts, list) or len(counts) != VOCAB_SIZE:
        return None
    return np.asarray(counts, dtype=np.int64)


class StreamingWindowDataset(IterableDataset):
    """Stream training windows shard by shard without preloading the corpus.

    Each epoch shuffles the shard order, loads one shard at a time, and yields
    windows sampled with the same logic as :class:`WindowDataset`. An optional
    shuffle buffer decorrelates consecutive games across shard boundaries.
    With ``num_workers > 0`` each DataLoader worker claims a disjoint round-
    robin subset of the shards, so workers never yield the same game.
    """

    def __init__(self, config: WindowDatasetConfig):
        self.config = config
        self.mode_pattern = build_mode_pattern(config.masking)
        if config.games is not None:
            raise ValueError("streaming dataset requires data_dir, not preloaded games")
        self.optimized = optimized_mode(config)
        self.codec = optimized_codec(config) if self.optimized else None
        self.remote = config.remote_repo is not None
        if self.optimized:
            if config.optimized_dir:
                pairs = _local_optimized_pairs(config)
                self.optimized_pairs: list[tuple[Path | str, Path | str | None]] = [
                    (token, feature) for token, feature in pairs
                ]
                self.shards = [token for token, _ in pairs]
                self.shard_sizes = [
                    pq.ParquetFile(token).metadata.num_rows for token in self.shards
                ]
            else:
                self.optimized_pairs = [
                    (token, feature)
                    for token, feature in _remote_optimized_paths(config)
                ]
                self.shards = [token for token, _ in self.optimized_pairs]
                self.shard_sizes = []
            self.remote_shards: list[tuple[str, int]] = []
            return
        self.shards: list[str | Path]
        if self.remote:
            from src.training.hf_data import list_split_shards

            if config.remote_repo is None:
                raise ValueError("remote_repo is required for streaming")
            self.remote_shards = sorted(
                list_split_shards(
                    config.remote_repo,
                    config.remote_split,
                    revision=config.remote_revision,
                )
            )
            self.shards = [path for path, _ in self.remote_shards]
            self.shard_sizes: list[int] = []
            return
        if not config.data_dir:
            raise ValueError("streaming dataset requires data_dir")
        self.remote_shards = []
        self.shards = sorted(Path(config.data_dir).rglob("*.parquet"))
        self.shard_sizes = [
            pq.ParquetFile(shard).metadata.num_rows for shard in self.shards
        ]
        return

    def __len__(self) -> int:
        return int(sum(self.shard_sizes))

    def _load_shard(self, index: int) -> ShardGames | OptimizedShard:
        """Decode one shard, fetching and deleting it when running remote.

        Remote shards are downloaded into ``remote_cache_dir`` and removed
        again as soon as their packed stream has been read into memory, so
        disk usage stays bounded by the number of shards in flight rather
        than the size of the corpus. Games are split out lazily by
        :class:`ShardGames`, keeping per-worker memory near the packed array.
        Optimized shards stay lazy: the returned :class:`OptimizedShard`
        streams token/feature batches when iterated.
        """
        if self.optimized:
            token, feature = self.optimized_pairs[index]
            if self.config.optimized_repo is not None and not self.config.optimized_dir:
                from src.training.hf_data import fetch_shard

                local_token = fetch_shard(
                    self.config.optimized_repo,
                    str(token),
                    cache_dir=self.config.optimized_cache_dir,
                    revision=self.config.optimized_repo_revision,
                )
                local_feature = (
                    fetch_shard(
                        self.config.optimized_repo,
                        str(feature),
                        cache_dir=self.config.optimized_cache_dir,
                        revision=self.config.optimized_repo_revision,
                    )
                    if feature is not None
                    else None
                )
                return OptimizedShard(
                    local_token,
                    local_feature,
                    batch_size=self.config.optimized_batch_size,
                    delete=self.config.optimized_delete,
                )
            return OptimizedShard(
                token,
                feature,
                batch_size=self.config.optimized_batch_size,
            )
        if not self.remote:
            return _load_shard_games(Path(self.shards[index]))
        from src.training.hf_data import delete_shard, fetch_shard

        if self.config.remote_repo is None:
            raise ValueError("remote_repo is required for streaming")
        path = fetch_shard(
            self.config.remote_repo,
            str(self.shards[index]),
            cache_dir=self.config.remote_cache_dir,
            revision=self.config.remote_revision,
        )
        try:
            return _load_shard_games(path)
        finally:
            if self.config.remote_delete:
                delete_shard(path)

    def _worker_shard_indices(self) -> list[int]:
        """Return this rank's and worker's disjoint round-robin shard subset."""
        info = torch.utils.data.get_worker_info()
        worker_id = 0 if info is None else info.id
        num_workers = 1 if info is None else info.num_workers
        return rank_worker_shard_indices(
            list(range(len(self.shards))),
            rank=self.config.rank,
            world_size=self.config.world_size,
            worker_id=worker_id,
            num_workers=num_workers,
        )

    def __iter__(self):
        info = torch.utils.data.get_worker_info()
        worker_id = 0 if info is None else info.id
        skip = worker_skip_windows(
            self.config.resume_step,
            self.config.effective_batch_size,
            self.config.num_workers,
            worker_id,
        )
        stream = self._iter_windows(worker_id, self._worker_shard_indices())
        for _ in range(skip):
            next(stream, None)
        yield from stream
        return

    def _iter_windows(self, worker_id: int, worker_indices: list[int]):
        if not worker_indices:
            # Workers beyond the shard count have nothing to do; returning
            # (instead of looping) stops them from busy-spinning a CPU.
            return
        rng = np.random.default_rng(
            None if self.config.seed is None else self.config.seed + worker_id
        )
        mode_counter = 0
        game_counter = 0
        buffer: list[tuple[OptimizedGame | list[np.ndarray], int]] = []
        epoch = 0
        while True:
            order = rng.permutation(worker_indices)
            shard_iter = (
                self._prefetched_shards(order)
                if self.config.prefetch_shards > 0
                else ((index, self._load_shard(index)) for index in order)
            )
            for _, games in shard_iter:
                optimized = isinstance(games, OptimizedShard)
                iterator: Iterator[OptimizedGame | list[np.ndarray]]
                if optimized:
                    if self.codec is None and self.config.read_features:
                        raise ValueError("optimized streaming requires a codec")
                    iterator = games.iter_games(self.codec)
                else:
                    iterator = iter(games)
                try:
                    for game in iterator:
                        game_id = worker_id * 1_000_000_000 + game_counter
                        game_counter += 1
                        if self.config.shuffle_buffer > 1:
                            if len(buffer) >= self.config.shuffle_buffer:
                                buffered, buffered_id = buffer.pop(
                                    int(rng.integers(len(buffer)))
                                )
                                yield self._window(
                                    buffered, rng, mode_counter, buffered_id
                                )
                                mode_counter += 1
                            buffer.append((game, game_id))
                        else:
                            yield self._window(game, rng, mode_counter, game_id)
                            mode_counter += 1
                finally:
                    if optimized:
                        games.close()
            while buffer:
                game, buffered_id = buffer.pop(int(rng.integers(len(buffer))))
                yield self._window(game, rng, mode_counter, buffered_id)
                mode_counter += 1
            epoch += 1
        return

    def _prefetched_shards(self, order: np.ndarray):
        """Yield ``(shard_index, games)`` while preloading ahead in a thread pool.

        A bounded queue holds up to ``prefetch_shards`` decoded shards per
        worker, decoupling parquet IO + decode from window building so the
        consumer never waits on the next shard load. The bound caps the
        cache's memory footprint.
        """
        queue: Queue = Queue(maxsize=self.config.prefetch_shards)
        end = object()

        def producer() -> None:
            try:
                for index in order:
                    queue.put((index, self._load_shard(index)))
                queue.put(end)
            except Exception as error:  # surface producer failures to consumer
                queue.put(error)
            return

        thread = Thread(target=producer, daemon=True)
        thread.start()
        while True:
            item = queue.get()
            if item is end:
                break
            if isinstance(item, Exception):
                raise item
            yield item
        thread.join()
        return

    def _window(
        self,
        game: OptimizedGame | list[np.ndarray],
        rng: np.random.Generator,
        mode_counter: int,
        game_id: int,
    ) -> WindowSample:
        config = self.config
        mode = config.force_mode
        if mode is None and config.balanced_modes:
            mode = self.mode_pattern[mode_counter % len(self.mode_pattern)]
        return _build_window_for_game(
            game, config, rng, mode, game_id=game_id, codec=self.codec
        )


def _pack(segments: list[np.ndarray]) -> np.ndarray:
    total = 1 + sum(len(s) + 1 for s in segments)
    tokens = np.empty(total, dtype=np.int16)
    tokens[0] = CLS
    position = 1
    for segment in segments:
        tokens[position : position + len(segment)] = segment
        position += len(segment)
        tokens[position] = SEP
        position += 1
    return tokens


def move_batch_to_device(
    batch: Any, device: torch.device | str, *, non_blocking: bool = False
) -> Any:
    """Move tensors in a batch (including nested metadata dicts) to a device."""
    if isinstance(batch, Mapping):
        return {
            key: move_batch_to_device(value, device, non_blocking=non_blocking)
            for key, value in batch.items()
        }
    if isinstance(batch, torch.Tensor):
        return batch.to(device, non_blocking=non_blocking)
    return batch


def collate_windows(batch: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    lengths = [len(sample["tokens"]) for sample in batch]
    max_len = max(lengths)
    n = len(batch)
    tokens = np.full((n, max_len), PAD, dtype=np.int16)
    targets = np.full((n, max_len), IGNORE_INDEX, dtype=np.int16)
    weights = np.zeros((n, max_len), dtype=np.float32)
    for i, sample in enumerate(batch):
        tokens[i, : len(sample["tokens"])] = sample["tokens"]
        targets[i, : len(sample["targets"])] = sample["targets"]
        sample_weights = sample.get("weights")
        if sample_weights is not None:
            weights[i, : len(sample_weights)] = sample_weights
    segment_ids = np.cumsum(tokens == SEP, axis=1, dtype=np.int64)
    game_id = np.array(
        [int(sample.get("game_id", -1)) for sample in batch], dtype=np.int64
    )
    start_index = np.array(
        [int(sample.get("start_index", -1)) for sample in batch], dtype=np.int64
    )
    collated: dict[str, Any] = {
        "tokens": torch.from_numpy(tokens.astype(np.int64)),
        "targets": torch.from_numpy(targets.astype(np.int64)),
        "weights": torch.from_numpy(weights),
        "segment_ids": torch.from_numpy(segment_ids),
        "padding_mask": torch.from_numpy(tokens != PAD),
        "game_id": torch.from_numpy(game_id),
        "start_index": torch.from_numpy(start_index),
    }
    motif_samples = [sample for sample in batch if "motifs" in sample]
    if motif_samples:
        n_features = int(motif_samples[0]["motifs"].shape[1])
        n_max = max(len(sample.get("motifs", ())) for sample in batch)
        motif_targets = np.zeros((n, n_max, n_features), dtype=np.float32)
        motif_mask = np.zeros((n, n_max), dtype=np.bool_)
        for i, sample in enumerate(batch):
            motifs = sample.get("motifs")
            if motifs is None:
                continue
            motif_targets[i, : len(motifs)] = motifs
            motif_mask[i, : len(motifs)] = True
        metadata_targets = {
            key: torch.tensor(
                [int(sample.get("metadata", {}).get(key, 0)) for sample in batch],
                dtype=torch.int64,
            )
            for key in ("result", "white_elo", "black_elo", "n_positions")
        }
        collated["motif_targets"] = torch.from_numpy(motif_targets)
        collated["motif_mask"] = torch.from_numpy(motif_mask)
        collated["metadata_targets"] = metadata_targets
    return collated
