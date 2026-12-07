"""CLI and Ray driver for the optimized motif-feature dataset ETL.

Run the pilot locally::

    uv run python -m src.run.build_optimized_dataset \
        --config configs/motif_feature_etl_pilot.yaml --local

Submit a split to the Ray cluster per ``docs/plan_motif_feature_etl.md``.
"""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Mapping, Protocol, Sequence

import yaml

from src.dataset.optimized_dataset import (
    TREES,
    MotifEtlConfig,
    ShardPlan,
    chunk_is_complete,
    commit_hub_files,
    load_staging_manifest,
    plan_shards,
    process_source_chunk,
    process_source_shard,
    staged_output_paths,
    staging_manifest_path,
    update_manifest,
    write_staging_manifest,
)


def load_yaml_config(path: str | Path) -> dict[str, Any]:
    """Load a YAML config file into a plain mapping."""
    with open(path, encoding="utf-8") as handle:
        payload = yaml.safe_load(handle)
    if payload is None:
        return {}
    if not isinstance(payload, dict):
        raise ValueError(f"expected a mapping in {path}")
    return payload


def config_from_dict(data: Mapping[str, Any]) -> MotifEtlConfig:
    """Build an ETL config from a YAML/JSON mapping (strict on unknown keys)."""
    return MotifEtlConfig.from_dict(data)


def _marker_is_valid(
    marker: Mapping[str, Any] | None,
    tree: str,
    config: MotifEtlConfig,
) -> bool:
    if marker is None:
        return False
    if marker.get("tree") != tree:
        return False
    if marker.get("source_revision") != config.source_revision:
        return False
    if marker.get("max_positions") != config.max_positions:
        return False
    if tree == "tokens":
        return marker.get("token_layout") == config.token_layout
    return marker.get("schema_hash") == config.schema_hash


def completed_trees(
    plan: ShardPlan,
    marker_loader: Callable[[str], Mapping[str, Any] | None],
    config: MotifEtlConfig,
) -> tuple[str, ...]:
    """Return the trees that still need to be built for a shard."""
    completed = set()
    for tree, path in (
        ("tokens", plan.token_marker),
        ("features", plan.feature_marker),
    ):
        if _marker_is_valid(marker_loader(path), tree, config):
            completed.add(tree)
    return tuple(tree for tree in TREES if tree not in completed)


@dataclass
class PlanOutcome:
    """Summary of one driver invocation."""

    processed: list[dict[str, Any]] = field(default_factory=list)
    skipped: list[str] = field(default_factory=list)
    failed: dict[str, str] = field(default_factory=dict)
    upload_error: str | None = None


@dataclass(frozen=True)
class WorkItem:
    """One unit the driver submits: a shard finalize or one of its chunks."""

    plan: ShardPlan
    trees: tuple[str, ...]
    chunk_index: int | None = None
    chunk_count: int = 1
    attempt: int = 0


class ShardExecutor(Protocol):
    """Minimal asynchronous executor used by :func:`run_plan`."""

    def submit(self, item: WorkItem) -> Any: ...

    def wait(
        self, handles: Sequence[Any], num_returns: int = 1, timeout=None
    ) -> tuple[list[Any], list[Any]]: ...

    def result(self, handle: Any) -> dict[str, Any]: ...


class LocalExecutor:
    """Sequential in-process executor (used by the pilot and tests)."""

    def __init__(self, config: MotifEtlConfig) -> None:
        self.config = config
        self.pending: list[WorkItem] = []
        return

    def submit(self, item: WorkItem) -> Any:
        self.pending.append(item)
        return item

    def wait(self, handles, num_returns: int = 1, timeout=None):
        ready = self.pending[:num_returns]
        self.pending = self.pending[num_returns:]
        return ready, list(self.pending)

    def result(self, handle) -> dict[str, Any]:
        item: WorkItem = handle
        if item.chunk_index is not None:
            return process_source_chunk(
                self.config,
                item.plan.path,
                item.chunk_index,
                item.chunk_count,
                trees=tuple(item.trees),
            )
        return process_source_shard(
            self.config, item.plan.path, trees=tuple(item.trees)
        )


class RayExecutor:
    """Executor backed by ``ray.remote`` shard/chunk tasks."""

    def __init__(self, config: MotifEtlConfig) -> None:
        import ray

        self._config = config
        self._ray = ray
        self._chunk_task: Any = ray.remote(
            num_cpus=1,
            memory=config.task_memory_bytes,
            max_retries=config.max_retries,
        )(process_source_chunk)
        self._final_task: Any = ray.remote(
            num_cpus=1,
            memory=config.task_memory_bytes,
            max_retries=config.max_retries,
        )(process_source_shard)
        return

    def submit(self, item: WorkItem) -> Any:
        if item.chunk_index is not None:
            return self._chunk_task.remote(
                self._config,
                item.plan.path,
                item.chunk_index,
                item.chunk_count,
                trees=tuple(item.trees),
            )
        return self._final_task.remote(
            self._config, item.plan.path, trees=tuple(item.trees)
        )

    def wait(self, handles, num_returns: int = 1, timeout=None):
        return self._ray.wait(list(handles), num_returns=num_returns, timeout=timeout)

    def result(self, handle) -> dict[str, Any]:
        return self._ray.get(handle)


def _default_commit(
    config: MotifEtlConfig,
    items: Sequence[tuple[Path, str]],
) -> None:
    """Upload every staged file in a single Hub commit."""
    commit_hub_files(config, items)
    return


def run_plan(
    plans: Sequence[ShardPlan],
    *,
    executor: ShardExecutor,
    marker_loader: Callable[[str], Mapping[str, Any] | None],
    config: MotifEtlConfig,
    log: Callable[[str], None] | None = None,
    commit_files: Callable[[MotifEtlConfig, Sequence[tuple[Path, str]]], None]
    | None = None,
) -> PlanOutcome:
    """Run every plan with a bounded in-flight window and retries."""
    log = log or (lambda message: None)
    outcome = PlanOutcome()
    per_run = config.upload and config.upload_mode == "per_run"
    staged: dict[str, Path] = load_staging_manifest(config) if per_run else {}
    hub_marker_loader = marker_loader

    def marker_lookup(path: str) -> Mapping[str, Any] | None:
        local = staged.get(path)
        if local is not None and local.exists():
            with open(local, encoding="utf-8") as handle:
                payload = json.load(handle)
            return payload if isinstance(payload, dict) else None
        return hub_marker_loader(path)

    chunked = config.chunks_per_shard > 1 and config.max_positions is None
    pending: list[WorkItem] = []
    chunk_remaining: dict[str, int] = {}
    finalize_items: dict[str, WorkItem] = {}
    failed_shards: set[str] = set()
    for plan in plans:
        trees = completed_trees(plan, marker_lookup, config)
        if not trees:
            outcome.skipped.append(plan.path)
            log(f"skip complete shard: {plan.path}")
            continue
        if not chunked:
            pending.append(WorkItem(plan, trees))
            continue
        missing = [
            index
            for index in range(config.chunks_per_shard)
            if not chunk_is_complete(
                config, plan.path, index, config.chunks_per_shard, trees
            )
        ]
        finalize_items[plan.path] = WorkItem(plan, trees)
        chunk_remaining[plan.path] = len(missing)
        if not missing:
            pending.append(finalize_items.pop(plan.path))
            continue
        for index in missing:
            pending.append(
                WorkItem(
                    plan,
                    trees,
                    chunk_index=index,
                    chunk_count=config.chunks_per_shard,
                )
            )
        log(
            f"plan {plan.path}: {len(missing)}/{config.chunks_per_shard} "
            f"chunk(s) to process"
        )

    in_flight: list[Any] = []
    handles: dict[Any, WorkItem] = {}
    while pending or in_flight:
        while pending and len(in_flight) < config.concurrency:
            item = pending.pop(0)
            handle = executor.submit(item)
            handles[handle] = item
            in_flight.append(handle)
        if not in_flight:
            continue
        ready, in_flight = executor.wait(in_flight, num_returns=1)
        for handle in ready:
            item = handles.pop(handle)
            plan = item.plan
            try:
                result = executor.result(handle)
            except Exception as error:  # noqa: BLE001 - surfaced in the summary
                message = f"{type(error).__name__}: {error}"
                if item.chunk_index is not None:
                    if item.attempt < config.max_retries:
                        log(
                            f"retry {plan.path} chunk {item.chunk_index}/"
                            f"{item.chunk_count} (attempt {item.attempt + 2}/"
                            f"{config.max_retries + 1}) after {message}"
                        )
                        pending.append(
                            WorkItem(
                                plan,
                                item.trees,
                                item.chunk_index,
                                item.chunk_count,
                                item.attempt + 1,
                            )
                        )
                        continue
                    failed_shards.add(plan.path)
                    outcome.failed[plan.path] = message
                    update_manifest(
                        config.manifest_path,
                        config,
                        plan.path,
                        {"status": "failed", "error": message},
                    )
                    log(f"failed {plan.path} chunk {item.chunk_index}: {message}")
                    continue
                remaining = completed_trees(plan, marker_lookup, config)
                if remaining and item.attempt < config.max_retries:
                    log(
                        f"retry {plan.path} (attempt {item.attempt + 2}/"
                        f"{config.max_retries + 1}) after {message}"
                    )
                    pending.append(
                        WorkItem(
                            plan,
                            tuple(remaining),
                            attempt=item.attempt + 1,
                        )
                    )
                    continue
                outcome.failed[plan.path] = message
                update_manifest(
                    config.manifest_path,
                    config,
                    plan.path,
                    {"status": "failed", "error": message},
                )
                log(f"failed {plan.path}: {message}")
                continue
            if item.chunk_index is not None:
                remaining = chunk_remaining.get(plan.path, 0) - 1
                chunk_remaining[plan.path] = remaining
                if remaining <= 0 and plan.path not in failed_shards:
                    finalize = finalize_items.pop(plan.path, None)
                    if finalize is not None:
                        # Run the merge/upload before more chunk work; otherwise
                        # a large chunk queue starves completed shards.
                        pending.insert(0, finalize)
                continue
            entry = dict(result)
            entry["status"] = "complete"
            update_manifest(config.manifest_path, config, plan.path, entry)
            outcome.processed.append(result)
            if per_run:
                for local, repo_path in staged_output_paths(
                    config, plan.path, item.trees
                ):
                    staged[repo_path] = local
                write_staging_manifest(
                    config,
                    {repo_path: local for repo_path, local in staged.items()},
                )
            log(
                f"done {plan.path}: {result['rows']} games, "
                f"{result['positions']} positions, "
                f"{result.get('ms_per_position', 0.0):.3f} ms/position"
            )

    if per_run and staged:
        items = [(staged[repo_path], repo_path) for repo_path in sorted(staged)]
        commit = commit_files or _default_commit
        try:
            commit(config, items)
        except Exception as error:  # noqa: BLE001 - surfaced in the summary
            outcome.upload_error = f"{type(error).__name__}: {error}"
            log(f"batch commit failed: {outcome.upload_error}")
        else:
            for local, _ in items:
                local.unlink(missing_ok=True)
            staging_manifest_path(config).unlink(missing_ok=True)
            log(f"committed {len(items)} files in one Hub commit")
    return outcome


def _make_marker_loader(
    config: MotifEtlConfig,
) -> Callable[[str], Mapping[str, Any] | None]:
    if not config.upload:
        root = Path(config.output_dir)

        def load_local(path: str) -> Mapping[str, Any] | None:
            try:
                with open(root / path, encoding="utf-8") as handle:
                    return json.load(handle)
            except FileNotFoundError:
                return None

        return load_local

    from huggingface_hub import hf_hub_download
    from huggingface_hub.utils import EntryNotFoundError, RepositoryNotFoundError

    def load_remote(path: str) -> Mapping[str, Any] | None:
        try:
            local = hf_hub_download(
                config.optimized_repo,
                path,
                repo_type="dataset",
            )
        except (EntryNotFoundError, RepositoryNotFoundError):
            return None
        with open(local, encoding="utf-8") as handle:
            return json.load(handle)

    return load_remote


def _list_source_shards(config: MotifEtlConfig) -> list[tuple[str, int]]:
    from src.training.hf_data import list_split_shards

    shards: list[tuple[str, int]] = []
    for split in config.splits:
        shards.extend(
            list_split_shards(
                config.source_repo, split, revision=config.source_revision
            )
        )
    return sorted(shards, key=lambda shard: shard[0])


def _select_shards(
    shards: list[tuple[str, int]], config: MotifEtlConfig
) -> list[tuple[str, int]]:
    selected = shards
    if config.shard_prefixes:
        selected = [
            shard
            for shard in selected
            if any(shard[0].startswith(prefix) for prefix in config.shard_prefixes)
        ]
        if not selected:
            raise ValueError(
                f"no source shards match shard_prefixes {config.shard_prefixes}"
            )
    if config.pilot_shard is not None:
        selected = [shard for shard in selected if shard[0] == config.pilot_shard]
        if not selected:
            raise ValueError(
                f"pilot shard not found in the source listing: {config.pilot_shard}"
            )
    if config.max_shards is not None:
        selected = selected[: config.max_shards]
    return selected


def _refresh_dataset_card(config: MotifEtlConfig, log: Callable[[str], None]) -> None:
    """Best-effort refresh of the repository README."""
    if not config.upload:
        return
    try:
        from huggingface_hub import HfApi

        from src.dataset.optimized_card import publish_dataset_card

        publish_dataset_card(
            HfApi(),
            config.optimized_repo,
            source_repo=config.source_repo,
            source_revision=config.source_revision,
        )
        log("dataset card refreshed")
    except Exception as error:  # noqa: BLE001 - never fail the ETL for a card
        log(f"dataset card refresh failed: {type(error).__name__}: {error}")
    return


def run(
    config: MotifEtlConfig,
    *,
    local: bool = False,
    log: Callable[[str], None] = print,
    commit_files: Callable[[MotifEtlConfig, Sequence[tuple[Path, str]]], None]
    | None = None,
) -> PlanOutcome:
    """Plan, execute and summarise one ETL invocation."""
    shards = _select_shards(_list_source_shards(config), config)
    plans = plan_shards(shards, config)
    log(
        f"planned {len(plans)} shard(s) from {config.source_repo}@"
        f"{config.source_revision[:12]} into {config.optimized_repo}"
    )
    _refresh_dataset_card(config, log)
    executor: ShardExecutor
    if local or not config.use_ray:
        executor = LocalExecutor(config)
    else:
        executor = RayExecutor(config)
    outcome = run_plan(
        plans,
        executor=executor,
        marker_loader=_make_marker_loader(config),
        config=config,
        log=log,
        commit_files=commit_files,
    )
    log(
        f"summary: {len(outcome.processed)} processed, "
        f"{len(outcome.skipped)} skipped, {len(outcome.failed)} failed"
    )
    if outcome.upload_error:
        log(f"upload failed: {outcome.upload_error}")
    _refresh_dataset_card(config, log)
    for shard, message in outcome.failed.items():
        log(f"failed: {shard}: {message}")
    return outcome


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Build the optimized token + motif-feature dataset from "
            "patrickfrank1/chess-positions"
        )
    )
    parser.add_argument(
        "--config",
        required=True,
        help="Path to the YAML ETL config",
    )
    parser.add_argument(
        "--local",
        action="store_true",
        help="Run the shard tasks in-process instead of submitting to Ray",
    )
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    config_path = Path(args.config)
    if not config_path.exists():
        print(f"Config file not found: {args.config}", file=sys.stderr)
        return 1
    config = config_from_dict(load_yaml_config(config_path))
    outcome = run(config, local=args.local)
    return 1 if outcome.failed or outcome.upload_error else 0


if __name__ == "__main__":
    sys.exit(main())
