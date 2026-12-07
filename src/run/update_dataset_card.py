"""Refresh the dataset card of the optimized HuggingFace repository.

Example:
    uv run python -m src.run.update_dataset_card \
        --config configs/motif_feature_etl.yaml
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from huggingface_hub import HfApi

from src.dataset.optimized_card import publish_dataset_card
from src.run.build_optimized_dataset import config_from_dict, load_yaml_config


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--config",
        default="configs/motif_feature_etl.yaml",
        help="ETL config providing the repo and pinned source revision",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    path = Path(args.config)
    if not path.exists():
        print(f"Config file not found: {args.config}", file=sys.stderr)
        return 1
    config = config_from_dict(load_yaml_config(path))
    publish_dataset_card(
        HfApi(),
        config.optimized_repo,
        source_repo=config.source_repo,
        source_revision=config.source_revision,
    )
    print(f"Updated README.md in {config.optimized_repo}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
