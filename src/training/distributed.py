"""Multi-GPU helpers built on ``torch.distributed``.

The training entry point is normally launched directly and runs on one device.
Under ``torchrun`` it exports ``RANK``/``WORLD_SIZE``/``LOCAL_RANK`` in the
environment, which :func:`context_from_env` turns into a
:class:`DistributedContext`; :func:`init_distributed` then joins the NCCL
(gloo on CPU) process group.

The batch contract is deliberately *global*: ``--batch-size`` counts windows
per optimizer step across all ranks, and :func:`per_rank_batch_size` splits
that batch evenly. Adding a GPU therefore divides the work instead of
silently doubling the effective batch (and changing the learning dynamics).
"""

from __future__ import annotations

import os
import sys
from collections.abc import Mapping, Sequence
from contextlib import AbstractContextManager, nullcontext
from dataclasses import dataclass
from datetime import timedelta
from typing import TypeVar

import torch
import torch.distributed as dist
from torch import nn

TRAIN_MODULE = "src.run.train_masked_transformer"
LAUNCH_ENV = "CHESSPOS_DDP_LAUNCHED"

T = TypeVar("T")


@dataclass(frozen=True)
class DistributedContext:
    """Rank identity of one training process."""

    rank: int = 0
    world_size: int = 1
    local_rank: int = 0

    @property
    def enabled(self) -> bool:
        """Whether more than one process participates in the run."""
        return self.world_size > 1

    @property
    def is_primary(self) -> bool:
        """Whether this process owns logging, evaluation and checkpoints."""
        return self.rank == 0


def context_from_env(env: Mapping[str, str] | None = None) -> DistributedContext:
    """Read the torchrun rank variables, defaulting to a single process."""
    values = os.environ if env is None else env
    world_size = int(values.get("WORLD_SIZE", "1"))
    rank = int(values.get("RANK", "0"))
    local_rank = int(values.get("LOCAL_RANK", "0"))
    if world_size < 1:
        raise ValueError("WORLD_SIZE must be at least 1")
    if not 0 <= rank < world_size:
        raise ValueError(f"RANK={rank} is outside WORLD_SIZE={world_size}")
    return DistributedContext(rank=rank, world_size=world_size, local_rank=local_rank)


def init_distributed(
    env: Mapping[str, str] | None = None,
    backend: str | None = None,
    timeout_minutes: int = 60,
) -> DistributedContext:
    """Join the process group when launched with more than one rank.

    The backend defaults to NCCL on CUDA hosts and gloo elsewhere, which keeps
    the CPU two-process tests working without a GPU.
    """
    context = context_from_env(env)
    if not context.enabled:
        return context
    if dist.is_initialized():
        return context
    if backend is None:
        backend = "nccl" if torch.cuda.is_available() else "gloo"
    dist.init_process_group(
        backend=backend,
        rank=context.rank,
        world_size=context.world_size,
        timeout=timedelta(minutes=timeout_minutes),
    )
    return context


def rank_shard(items: Sequence[T], rank: int, world_size: int) -> list[T]:
    """Return the strided slice owned by ``rank``.

    Every rank gets a disjoint subset and the union of all slices is the
    input, so sharding never drops or duplicates work.
    """
    return list(items)[rank::world_size]


def per_rank_batch_size(batch_size: int, world_size: int) -> int:
    """Split the global optimizer-step batch evenly over the ranks."""
    if world_size < 1:
        raise ValueError("world_size must be at least 1")
    if batch_size < 1:
        raise ValueError("batch_size must be at least 1")
    if batch_size % world_size != 0:
        raise ValueError(
            f"batch_size={batch_size} does not divide evenly over "
            f"world_size={world_size}"
        )
    return batch_size // world_size


def global_batch_size(batch_size: int, accum_steps: int) -> int:
    """Windows consumed per optimizer step, independently of the world size."""
    if accum_steps < 1:
        raise ValueError("accum_steps must be at least 1")
    return batch_size * accum_steps


def average_scalars(
    values: Mapping[str, float],
    context: DistributedContext,
    device: torch.device,
) -> dict[str, float]:
    """All-reduce a group of scalars and return their mean on every rank."""
    if not context.enabled:
        return dict(values)
    keys = sorted(values)
    tensor = torch.tensor(
        [values[key] for key in keys], dtype=torch.float64, device=device
    )
    dist.all_reduce(tensor, op=dist.ReduceOp.SUM)
    tensor /= context.world_size
    means = tensor.tolist()
    return {key: float(value) for key, value in zip(keys, means)}


def barrier(context: DistributedContext) -> None:
    """Synchronize all ranks when distributed execution is active."""
    if context.enabled and dist.is_initialized():
        dist.barrier()
    return


def gradient_sync_context(model: nn.Module, accumulate: bool) -> AbstractContextManager:
    """Suppress DDP's gradient all-reduce for an accumulation micro-batch.

    Plain modules have no ``no_sync``; the context is then a no-op, which keeps
    single-GPU training on the exact same code path.
    """
    no_sync = getattr(model, "no_sync", None)
    if not accumulate or no_sync is None:
        return nullcontext()
    return no_sync()


def wrap_ddp(
    model: nn.Module,
    context: DistributedContext,
    device: torch.device | None = None,
    find_unused_parameters: bool = False,
) -> nn.Module:
    """Wrap the (already compiled) model for data-parallel gradient sync."""
    if not context.enabled:
        return model
    device_ids = None
    output_device = None
    if device is not None and device.type == "cuda":
        index = device.index if device.index is not None else context.local_rank
        device_ids = [index]
        output_device = index
    return nn.parallel.DistributedDataParallel(
        model,
        device_ids=device_ids,
        output_device=output_device,
        find_unused_parameters=find_unused_parameters,
    )


def torchrun_argv(
    nproc: int,
    module: str = TRAIN_MODULE,
    passthrough: Sequence[str] = (),
) -> list[str]:
    """Build the standalone torchrun command for ``nproc`` training ranks."""
    if nproc < 2:
        raise ValueError("torchrun_argv requires at least two processes")
    return [
        sys.executable,
        "-m",
        "torch.distributed.run",
        "--standalone",
        f"--nproc_per_node={nproc}",
        "-m",
        module,
        *passthrough,
    ]


def launched_by_torchrun(env: Mapping[str, str] | None = None) -> bool:
    """Whether this process was spawned by :func:`torchrun_argv`."""
    values = os.environ if env is None else env
    return values.get(LAUNCH_ENV) == "1"


def resolve_device_count(value: str | int) -> int:
    """Resolve ``--devices`` (``auto`` or an integer) to a process count."""
    if isinstance(value, int):
        count = value
    elif str(value).lower() == "auto":
        count = max(1, torch.cuda.device_count())
    else:
        count = int(value)
    if count < 1:
        raise ValueError(f"device count must be at least 1, got {count}")
    return count


def strip_devices_flag(argv: Sequence[str]) -> list[str]:
    """Drop ``--devices ...`` from an argv before re-launching under torchrun."""
    kept: list[str] = []
    skip_next = False
    for item in argv:
        if skip_next:
            skip_next = False
            continue
        if item == "--devices":
            skip_next = True
            continue
        if item.startswith("--devices="):
            continue
        kept.append(item)
    return kept
