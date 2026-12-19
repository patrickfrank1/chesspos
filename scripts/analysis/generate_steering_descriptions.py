"""Generate draft steering descriptions and print review samples.

    PYTHONPATH=. uv run python scripts/analysis/generate_steering_descriptions.py \
        --output data/eval/steering_vectors/descriptions_draft.json
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from src.search.steering_descriptions import all_descriptions, review_samples

DEFAULT_OUTPUT = Path("data/eval/steering_vectors/descriptions_draft.json")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", default=str(DEFAULT_OUTPUT))
    parser.add_argument("--review-count", type=int, default=10)
    parser.add_argument("--seed", type=int, default=20261219)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    rows = all_descriptions()
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(rows, indent=2) + "\n", encoding="utf-8")
    print(f"wrote {len(rows)} draft descriptions to {output}")
    samples = review_samples(rows, count=args.review_count, seed=args.seed)
    for index, row in enumerate(samples, start=1):
        print(f"{index:2d}. [{row['code']}] {row['name']}: {row['description']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
