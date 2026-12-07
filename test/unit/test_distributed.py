from __future__ import annotations

import os
import socket

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
from torch import nn

from bdd import then, when
from src.training.distributed import (
    average_scalars,
    context_from_env,
    global_batch_size,
    init_distributed,
    per_rank_batch_size,
    rank_shard,
    resolve_device_count,
    strip_devices_flag,
    torchrun_argv,
    wrap_ddp,
)


def free_port() -> int:
    """Return a currently unused TCP port for the gloo rendezvous."""
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


def set_rank_env(rank: int, world_size: int, port: int) -> None:
    os.environ["MASTER_ADDR"] = "127.0.0.1"
    os.environ["MASTER_PORT"] = str(port)
    os.environ["RANK"] = str(rank)
    os.environ["WORLD_SIZE"] = str(world_size)
    os.environ["LOCAL_RANK"] = str(rank)
    return


def average_worker(rank: int, port: int, queue) -> None:
    set_rank_env(rank, 2, port)
    context = init_distributed()
    values = average_scalars({"value": float(rank)}, context, torch.device("cpu"))
    queue.put(values["value"])
    dist.destroy_process_group()
    return


def ddp_worker(rank: int, port: int, queue) -> None:
    set_rank_env(rank, 2, port)
    context = init_distributed()
    torch.manual_seed(0)
    inner = nn.Linear(4, 4, bias=False)
    model = wrap_ddp(inner, context)
    optimizer = torch.optim.SGD(model.parameters(), lr=0.1)
    inputs = torch.full((2, 4), float(rank + 1))
    loss = model(inputs).pow(2).mean()
    loss.backward()
    optimizer.step()
    queue.put(inner.weight.detach().flatten().tolist())
    dist.destroy_process_group()
    return


def test_context_from_env_is_disabled_without_torchrun():
    # Given a process launched directly (no torchrun environment)
    env: dict[str, str] = {}

    # When the distributed context is resolved
    context = context_from_env(env)

    # Then it is a single-process context
    with then("the run is a plain single-GPU run"):
        assert context.rank == 0
        assert context.world_size == 1
        assert context.local_rank == 0
        assert context.enabled is False
        assert context.is_primary is True
    return


def test_context_from_env_reads_torchrun_variables():
    # Given the environment torchrun exports to rank 1 of 2
    env = {"RANK": "1", "WORLD_SIZE": "2", "LOCAL_RANK": "1"}

    # When the context is resolved
    context = context_from_env(env)

    # Then the rank, world size and local device are visible
    with then("rank 1 of 2 is a non-primary worker"):
        assert context.rank == 1
        assert context.world_size == 2
        assert context.local_rank == 1
        assert context.enabled is True
        assert context.is_primary is False
    return


def test_rank_shard_assigns_every_item_exactly_once():
    # Given seven round-robin items and three ranks
    items = list(range(7))

    # When every rank takes its strided slice
    shards = [rank_shard(items, rank, 3) for rank in range(3)]

    # Then the slices are disjoint and cover the input
    with then("no item is dropped or duplicated"):
        assert shards == [[0, 3, 6], [1, 4], [2, 5]]
        assert sorted(sum(shards, [])) == items
    return


def test_per_rank_batch_size_splits_the_global_batch():
    # Given a global batch of 16 windows per optimizer step
    # When it is distributed over one and two GPUs
    single = per_rank_batch_size(16, 1)
    dual = per_rank_batch_size(16, 2)

    # Then each GPU takes half the work instead of doubling the batch
    with then("the total work per optimizer step is unchanged"):
        assert single == 16
        assert dual == 8
    return


def test_per_rank_batch_size_rejects_an_indivisible_batch():
    # Given a global batch that does not divide evenly over two GPUs
    # When the split is requested
    with then("an uneven split is refused instead of silently misweighted"):
        with pytest.raises(ValueError):
            per_rank_batch_size(15, 2)
    return


def test_global_batch_size_does_not_depend_on_world_size():
    # Given a global batch of 16 and two accumulation steps
    # When the optimizer-step batch is computed
    total = global_batch_size(16, 2)

    # Then it is 32 windows regardless of how many GPUs split them
    with then("world size never changes the effective batch"):
        assert total == 32
    return


def test_torchrun_argv_targets_the_training_module():
    # Given a request for two training processes
    argv = torchrun_argv(2)

    # When the launcher command is inspected
    # Then it runs the torch distributed launcher on the training module
    with then("the command is standalone torchrun over the training entry point"):
        assert argv[1:3] == ["-m", "torch.distributed.run"]
        assert "--standalone" in argv
        assert "--nproc_per_node=2" in argv
        assert argv[-2:] == ["-m", "src.run.train_masked_transformer"]
    return


def test_strip_devices_flag_removes_the_launcher_argument():
    # Given a CLI that selects two GPUs
    argv = ["--devices", "2", "--steps", "30", "--devices=2", "--batch-size", "16"]

    # When the re-launch argv is built
    stripped = strip_devices_flag(argv)

    # Then the child processes do not see the launcher flag
    with then("only the training arguments survive"):
        assert stripped == ["--steps", "30", "--batch-size", "16"]
    return


def test_resolve_device_count_reads_auto_and_integers():
    # Given explicit and automatic device selections
    # When the count is resolved
    with then("integers pass through and auto falls back to one GPU"):
        assert resolve_device_count("2") == 2
        assert resolve_device_count("1") == 1
        assert resolve_device_count("auto") >= 1
    return


@pytest.mark.integration
def test_average_scalars_all_reduces_across_two_gloo_ranks():
    # Given two spawned ranks that each publish a different value
    context = mp.get_context("spawn")
    queue = context.Queue()

    # When the scalars are averaged over the process group
    with when("two gloo ranks average their values"):
        mp.spawn(average_worker, args=(free_port(), queue), nprocs=2, join=True)
        values = sorted([queue.get(timeout=120), queue.get(timeout=120)])

    # Then every rank sees the same mean
    with then("both ranks report 0.5"):
        assert values == [0.5, 0.5]
    return


@pytest.mark.integration
def test_wrap_ddp_synchronizes_parameters_across_two_gloo_ranks():
    # Given two ranks with different inputs for the same model
    context = mp.get_context("spawn")
    queue = context.Queue()

    # When both take one optimizer step
    with when("two gloo ranks run a synchronized DDP step"):
        mp.spawn(ddp_worker, args=(free_port(), queue), nprocs=2, join=True)
        weights = [queue.get(timeout=120), queue.get(timeout=120)]

    # Then the averaged gradient leaves identical parameters on both ranks
    with then("both replicas hold the same weights"):
        assert torch.allclose(torch.tensor(weights[0]), torch.tensor(weights[1]))
    return
