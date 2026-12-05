import argparse
import sys
from pathlib import Path
from typing import Any

import yaml

from src.dataset.archive_pipeline import ArchivePipeline
from src.dataset.config import (
    DatasetConfig,
    GameSubsampling,
    PreprocessingConfig,
    SourceConfig,
    TimeControlFilter,
)
from src.dataset.etl import ChessPositionDataset


def load_yaml_config(path: str) -> dict[str, Any]:
    with open(path) as f:
        return yaml.safe_load(f)


def _get_nested(data: dict[str, Any], key: str) -> Any:
    flat_fields = {
        "batch_size",
        "train_ratio",
        "repo_name",
        "data_path",
        "archive_urls",
        "chunk_target_mb",
        "output_dir",
        "pipeline",
    }
    runtime_fields = {"num_batches", "dry_run", "resume", "create_card"}
    preprocessing_fields = {"worker_count", "memory_limit_mb", "debug"}
    sampling_fields = {"tiers", "min_time_control_seconds"}

    if key in flat_fields:
        return data.get(key)
    if key in runtime_fields:
        return data.get(key)
    if key in preprocessing_fields:
        pre = data.get("preprocessing", {})
        if isinstance(pre, dict):
            return pre.get(key)
        return None
    if key in sampling_fields:
        sampling = data.get("sampling", {})
        if isinstance(sampling, dict):
            return sampling.get(key)
        return None

    return data.get(key)


def _yaml_val(yaml_cfg: dict[str, Any], key: str) -> Any:
    """Retrieve a value from a YAML config dict using the nested key mapping."""
    yaml_key = {"batches": "num_batches"}.get(key, key)
    return _get_nested(yaml_cfg, yaml_key)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Generate chess position datasets and push to HuggingFace Hub"
    )

    parser.add_argument(
        "--config",
        type=str,
        default=None,
        help="Path to YAML configuration file (CLI args override file values)",
    )
    parser.add_argument(
        "--repo",
        type=str,
        default=None,
        help="HuggingFace Hub repository name (e.g., username/chesspos-positions)",
    )
    parser.add_argument(
        "--batches",
        type=int,
        default=None,
        help="Number of batches to generate",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=None,
        help="Number of games per batch",
    )
    parser.add_argument(
        "--train-ratio",
        type=float,
        default=None,
        help="Train/test split ratio",
    )
    parser.add_argument(
        "--data-path",
        type=str,
        default=None,
        help="Path to directory containing PGN files",
    )
    parser.add_argument(
        "--archive-urls",
        type=str,
        nargs="+",
        default=None,
        help=(
            "Remote PGN archive URLs to process (e.g. lichess database "
            "monthly .pgn.zst dumps). Mutually exclusive with --data-path; "
            "uses the scaled archive pipeline"
        ),
    )
    parser.add_argument(
        "--chunk-target-mb",
        type=int,
        default=None,
        help="Approximate size of decompressed chunks cut from archives (MB)",
    )
    parser.add_argument(
        "--pipeline",
        type=str,
        choices=["batch", "archive"],
        default=None,
        help=(
            "Pipeline to use: 'batch' processes data_path with the flat "
            "batch pipeline, 'archive' treats each .pgn/.pgn.zst file in "
            "data_path as its own archive (grouped shards, resume/skip). "
            "Defaults to 'archive' when --archive-urls is given, else 'batch'"
        ),
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        default=None,
        help="Generate locally without pushing to HuggingFace Hub",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default=None,
        help="Directory to write parquet shards to in dry-run mode",
    )
    parser.add_argument(
        "--resume",
        action="store_true",
        default=None,
        help="Continue from last batch number on HuggingFace Hub",
    )
    parser.add_argument(
        "--checkpoint-dir",
        type=str,
        default=str(Path.home() / ".cache" / "chesspos" / "archive_state"),
        help="Directory for per-archive resume checkpoints",
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=None,
        help="Number of Ray workers for parallel processing",
    )
    parser.add_argument(
        "--memory",
        type=int,
        default=None,
        help="Memory limit per worker in MB",
    )
    parser.add_argument(
        "--create-card",
        action="store_true",
        default=None,
        help="Create and push a dataset card to HuggingFace Hub",
    )
    parser.add_argument(
        "--debug",
        action="store_true",
        default=None,
        help="Run in debug mode (local, single-threaded, breakpoints work)",
    )

    return parser.parse_args()


def _resolve(
    cli_val: Any,
    yaml_val: Any,
    default: Any,
) -> Any:
    if cli_val is not None:
        return cli_val
    if yaml_val is not None:
        return yaml_val
    return default


def main() -> int:
    args = parse_args()

    yaml_cfg: dict[str, Any] = {}
    if args.config:
        yaml_path = Path(args.config)
        if not yaml_path.exists():
            print(f"Config file not found: {args.config}", file=sys.stderr)
            return 1
        yaml_cfg = load_yaml_config(args.config)

    repo_name: str = _resolve(args.repo, _yaml_val(yaml_cfg, "repo_name"), None)
    if not repo_name:
        print(
            "Error: --repo is required (or set repo_name in YAML config)",
            file=sys.stderr,
        )
        return 1

    data_path: str = _resolve(
        args.data_path, _yaml_val(yaml_cfg, "data_path"), "./data/raw"
    )
    batch_size: int = _resolve(
        args.batch_size, _yaml_val(yaml_cfg, "batch_size"), 100_000
    )
    train_ratio: float = _resolve(
        args.train_ratio, _yaml_val(yaml_cfg, "train_ratio"), 0.95
    )
    num_batches: int = _resolve(args.batches, _yaml_val(yaml_cfg, "batches"), 3)
    worker_count: int = _resolve(args.workers, _yaml_val(yaml_cfg, "worker_count"), 4)
    memory_limit_mb: int = _resolve(
        args.memory, _yaml_val(yaml_cfg, "memory_limit_mb"), 4096
    )
    dry_run: bool = _resolve(args.dry_run, _yaml_val(yaml_cfg, "dry_run"), False)
    output_dir: str | None = _resolve(
        args.output_dir, _yaml_val(yaml_cfg, "output_dir"), None
    )
    resume: bool = _resolve(args.resume, _yaml_val(yaml_cfg, "resume"), False)
    create_card: bool = _resolve(
        args.create_card, _yaml_val(yaml_cfg, "create_card"), False
    )
    debug: bool = _resolve(args.debug, _yaml_val(yaml_cfg, "debug"), False)

    checkpoint_dir: str = args.checkpoint_dir or str(
        Path.home() / ".cache" / "chesspos" / "archive_state"
    )

    archive_urls: list[str] | None = _resolve(
        args.archive_urls, _yaml_val(yaml_cfg, "archive_urls"), None
    )
    chunk_target_mb: int = _resolve(
        args.chunk_target_mb, _yaml_val(yaml_cfg, "chunk_target_mb"), 256
    )
    pipeline: str = _resolve(
        args.pipeline,
        _yaml_val(yaml_cfg, "pipeline"),
        "archive" if archive_urls else "batch",
    )

    tiers_yaml = _yaml_val(yaml_cfg, "tiers")
    if tiers_yaml is not None:
        subsampling = GameSubsampling.from_dict({"tiers": tiers_yaml})
    else:
        subsampling = GameSubsampling()

    min_tc_yaml = _yaml_val(yaml_cfg, "min_time_control_seconds")
    if min_tc_yaml is not None:
        time_control_filter = TimeControlFilter(min_seconds=int(min_tc_yaml))
    else:
        time_control_filter = TimeControlFilter()

    preprocessing_config = PreprocessingConfig(
        worker_count=worker_count,
        memory_limit_mb=memory_limit_mb,
        subsampling=subsampling,
        time_control_filter=time_control_filter,
        debug=debug,
    )

    dataset_config = DatasetConfig(
        repo_name=repo_name,
        batch_size=batch_size,
        train_ratio=train_ratio,
        data_path=data_path,
    )

    if pipeline == "archive":
        if not output_dir:
            output_dir = "data/processed"
        source_config = SourceConfig(
            data_path=None if archive_urls else data_path,
            archive_urls=archive_urls,
            chunk_target_mb=chunk_target_mb,
        )
        archive_pipeline = ArchivePipeline(
            dataset_config=dataset_config,
            preprocessing_config=preprocessing_config,
            source_config=source_config,
            checkpoint_dir=Path(checkpoint_dir),
        )
        if archive_urls:
            print(f"Processing {len(archive_urls)} archive(s) for {repo_name}")
        else:
            print(f"Processing archives in {data_path} for {repo_name}")
        print(f"Chunk target: {chunk_target_mb}MB")
        print(f"Workers: {worker_count}, Memory: {memory_limit_mb}MB")
        print(
            "Game subsampling tiers: "
            + ", ".join(f">={t.min_elo}: {t.rate:.0%}" for t in subsampling.tiers)
        )
        min_tc = time_control_filter.min_seconds
        if min_tc is None:
            print("Time control filter: disabled")
        else:
            print(f"Time control filter: excluding games with base time < {min_tc}s")

        if dry_run:
            print("DRY RUN: Data will not be pushed to HuggingFace Hub")
            if output_dir:
                print(f"Writing parquet shards to: {output_dir}")

        result = archive_pipeline.run(dry_run=dry_run, output_dir=output_dir)
        for archive_id in result.processed:
            print(f"Processed archive: {archive_id}")
        for archive_id in result.skipped:
            print(f"Skipped complete archive: {archive_id}")
        print(
            f"\nComplete! Processed {len(result.processed)} archive(s), "
            f"skipped {len(result.skipped)}"
        )
        return 0

    dataset = ChessPositionDataset(
        dataset_config=dataset_config,
        preprocessing_config=preprocessing_config,
    )

    print(f"Generating {num_batches} batches for {repo_name}")
    print(f"Data path: {data_path}")
    print(f"Batch size: {batch_size}")
    print(f"Workers: {worker_count}, Memory: {memory_limit_mb}MB")
    print(
        "Game subsampling tiers: "
        + ", ".join(f">={t.min_elo}: {t.rate:.0%}" for t in subsampling.tiers)
    )
    min_tc = time_control_filter.min_seconds
    if min_tc is None:
        print("Time control filter: disabled")
    else:
        print(f"Time control filter: excluding games with base time < {min_tc}s")

    if dry_run:
        print("DRY RUN: Data will not be pushed to HuggingFace Hub")
        if output_dir:
            print(f"Writing parquet shards to: {output_dir}")

    batches_completed = 0
    total_positions = 0

    for train_data, test_data in dataset.generate(
        num_batches=num_batches,
        resume=resume,
        dry_run=dry_run,
        output_dir=output_dir,
    ):
        batches_completed += 1
        train_count = train_data.count()
        test_count = test_data.count()
        total_positions += train_count + test_count
        print(
            f"Batch {batches_completed}/{num_batches}: "
            f"train={train_count}, test={test_count}"
        )

    if create_card and not dry_run:
        card = dataset.create_dataset_card()
        if dataset.hf_client is None:
            raise RuntimeError("HuggingFace client is not initialised")
        dataset.hf_client.push_dataset_card(card)
        print("Dataset card pushed to HuggingFace Hub")

    print(
        f"\nComplete! Generated {total_positions} games in {batches_completed} batches"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
