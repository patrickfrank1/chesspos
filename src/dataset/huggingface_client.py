from __future__ import annotations

import io
from dataclasses import dataclass
from typing import Any

from datasets import Dataset
from huggingface_hub import HfApi
from huggingface_hub.utils import RepositoryNotFoundError

import numpy as np


@dataclass
class HuggingFaceClient:
    repo_name: str
    local_path: str = "./hf_dataset_cache"
    token: str | None = None

    def __post_init__(self):
        self._api = HfApi()
        self._check_authentication()
        return

    def _check_authentication(self) -> None:
        try:
            self._api.whoami()
        except Exception as e:
            raise RuntimeError(
                "Not authenticated with HuggingFace Hub. "
                "Run 'huggingface-cli login' first."
            ) from e
        return

    def push_batch(
        self,
        data: dict[str, np.ndarray],
        split: str,
        batch_number: int,
        commit_message: str | None = None,
    ) -> str:
        dataset = Dataset.from_dict(data)
        path_in_repo = f"{split}/batch_{batch_number:04d}.parquet"

        if commit_message is None:
            commit_message = f"Add {split} batch {batch_number}"

        # ``datasets`` no longer accepts ``path_in_repo``/``repo_type`` on
        # ``push_to_hub`` (it names shards itself), so upload the parquet
        # ourselves to keep the ``{split}/batch_{NNNN}.parquet`` layout the
        # shard reader expects.
        buffer = io.BytesIO()
        dataset.to_parquet(buffer)
        self._api.upload_file(
            path_or_fileobj=buffer.getvalue(),
            path_in_repo=path_in_repo,
            repo_id=self.repo_name,
            repo_type="dataset",
            commit_message=commit_message,
            token=self.token,
        )
        return (
            f"https://huggingface.co/datasets/{self.repo_name}/blob/main/{path_in_repo}"
        )

    def create_version_tag(self, tag: str, tag_message: str | None = None) -> str:
        if tag_message is None:
            tag_message = f"Dataset version {tag}"

        self._api.create_tag(
            repo_id=self.repo_name,
            tag=tag,
            repo_type="dataset",
            tag_message=tag_message,
            exist_ok=True,
        )
        return f"https://huggingface.co/datasets/{self.repo_name}/tree/{tag}"

    def get_existing_batches(self, split: str = "train") -> list[int]:
        try:
            files = self._api.list_repo_files(
                repo_id=self.repo_name,
                repo_type="dataset",
            )
            batch_numbers = []
            for f in files:
                if f.startswith(f"{split}/batch_") and f.endswith(".parquet"):
                    try:
                        batch_str = f.split("batch_")[1].split(".")[0]
                        batch_numbers.append(int(batch_str))
                    except (IndexError, ValueError):
                        continue
            return sorted(batch_numbers)
        except RepositoryNotFoundError:
            return []

    def get_next_batch_number(self, split: str = "train") -> int:
        existing = self.get_existing_batches(split)
        if not existing:
            return 1
        return max(existing) + 1

    def create_dataset_card(
        self,
        description: str,
        features: dict[str, Any],
        usage_example: str | None = None,
    ) -> str:
        card_content = f"""---
license: mit
---

# {self.repo_name.split("/")[-1]}

{description}

## Dataset Schema

| Feature | Shape | Type | Description |
|---------|-------|------|-------------|
"""
        for name, info in features.items():
            shape = info.get("shape", "scalar")
            dtype = info.get("dtype", "unknown")
            desc = info.get("description", "")
            card_content += f"| {name} | {shape} | {dtype} | {desc} |\n"

        if usage_example:
            card_content += f"\n## Usage\n\n```python\n{usage_example}\n```\n"

        return card_content

    def push_dataset_card(self, content: str) -> None:
        self._api.upload_file(
            path_or_fileobj=content.encode(),
            path_in_repo="README.md",
            repo_id=self.repo_name,
            repo_type="dataset",
            commit_message="Update dataset card",
        )
        return
