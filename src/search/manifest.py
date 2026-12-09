"""Build manifest: provenance, calibration and the atomic commit point."""

from __future__ import annotations

import json
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Mapping, Sequence

MANIFEST_VERSION = 1
_STATUSES = {"staged", "committed", "failed"}


class ManifestMismatch(ValueError):
    """Raised when a manifest cannot be mixed with the live database."""


@dataclass(frozen=True)
class BuildManifest:
    """The minimum manifest described in plan §9.7.10."""

    build_id: str
    batch_id: int
    created_at: str
    status: str
    checkpoint: str
    checkpoint_sha256: str
    checkpoint_step: int
    dim: int
    dtype: str
    codec_version: str
    scale_sha256: str
    low_sha256: str
    embed_batch_size: int
    openings_revision: str
    book_revision: str
    dedup_policy_version: str
    content_hash_algorithm: str
    source_pgns: Sequence[Mapping[str, object]]
    games_seen: int
    empty_games: int
    games_accepted: int
    duplicates_exact: int
    duplicates_near: int
    duplicates_ambiguous: int
    positions: int
    game_windows: int
    table_versions: Mapping[str, int]
    tags: Mapping[str, str]
    lancedb_version: str
    signature_bits: int = 64
    signature_threshold: int = 128
    candidate_index: str = "ivf_flat_hamming"
    nprobes: int = 20
    rerank_candidates: int = 4000
    manifest_version: int = MANIFEST_VERSION

    def __post_init__(self) -> None:
        if int(self.manifest_version) != MANIFEST_VERSION:
            raise ValueError(
                f"manifest_version {self.manifest_version} is not supported"
            )
        if self.status not in _STATUSES:
            raise ValueError(f"Unknown manifest status {self.status!r}")
        if int(self.dim) <= 0:
            raise ValueError("dim must be positive")
        if int(self.checkpoint_step) < 0:
            raise ValueError("checkpoint_step must be non-negative")
        if int(self.signature_bits) not in (64, 128, 256):
            raise ValueError("signature_bits must be 64, 128 or 256")
        if not 0 <= int(self.signature_threshold) <= 255:
            raise ValueError("signature_threshold must be in 0–255")
        if not self.candidate_index:
            raise ValueError("candidate_index must be non-empty")
        if int(self.nprobes) <= 0:
            raise ValueError("nprobes must be positive")
        if int(self.rerank_candidates) <= 0:
            raise ValueError("rerank_candidates must be positive")
        object.__setattr__(
            self, "source_pgns", tuple(dict(item) for item in self.source_pgns)
        )
        object.__setattr__(self, "table_versions", dict(self.table_versions))
        object.__setattr__(self, "tags", dict(self.tags))
        return

    def tag_name(self) -> str:
        """Return the LanceDB tag for this batch."""
        return f"batch-{int(self.batch_id)}"

    def to_dict(self) -> dict:
        """Serialise the manifest to JSON-compatible values."""
        return {
            "build_id": self.build_id,
            "batch_id": int(self.batch_id),
            "created_at": self.created_at,
            "status": self.status,
            "checkpoint": self.checkpoint,
            "checkpoint_sha256": self.checkpoint_sha256,
            "checkpoint_step": int(self.checkpoint_step),
            "dim": int(self.dim),
            "dtype": self.dtype,
            "codec_version": self.codec_version,
            "scale_sha256": self.scale_sha256,
            "low_sha256": self.low_sha256,
            "embed_batch_size": int(self.embed_batch_size),
            "openings_revision": self.openings_revision,
            "book_revision": self.book_revision,
            "dedup_policy_version": self.dedup_policy_version,
            "content_hash_algorithm": self.content_hash_algorithm,
            "source_pgns": [dict(item) for item in self.source_pgns],
            "games_seen": int(self.games_seen),
            "empty_games": int(self.empty_games),
            "games_accepted": int(self.games_accepted),
            "duplicates_exact": int(self.duplicates_exact),
            "duplicates_near": int(self.duplicates_near),
            "duplicates_ambiguous": int(self.duplicates_ambiguous),
            "positions": int(self.positions),
            "game_windows": int(self.game_windows),
            "table_versions": {
                key: int(value) for key, value in self.table_versions.items()
            },
            "tags": dict(self.tags),
            "lancedb_version": self.lancedb_version,
            "signature_bits": int(self.signature_bits),
            "signature_threshold": int(self.signature_threshold),
            "candidate_index": self.candidate_index,
            "nprobes": int(self.nprobes),
            "rerank_candidates": int(self.rerank_candidates),
            "manifest_version": int(self.manifest_version),
        }

    @classmethod
    def from_dict(cls, values: Mapping[str, object]) -> "BuildManifest":
        """Parse a manifest, rejecting malformed payloads."""
        return cls(**dict(values))


def write_manifest(path: str | Path, manifest: BuildManifest) -> Path:
    """Write a manifest atomically via fsync + ``os.replace``."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    temporary = target.with_suffix(target.suffix + ".tmp")
    payload = json.dumps(manifest.to_dict(), indent=2, sort_keys=True)
    with temporary.open("w", encoding="utf-8") as handle:
        handle.write(payload)
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(temporary, target)
    return target


def read_manifest(path: str | Path) -> BuildManifest:
    """Read a manifest from disk."""
    return BuildManifest.from_dict(json.loads(Path(path).read_text(encoding="utf-8")))


def validate_manifest(
    manifest: BuildManifest,
    *,
    checkpoint_step: int | None = None,
    dim: int | None = None,
    dtype: str | None = None,
    codec_version: str | None = None,
    openings_revision: str | None = None,
    book_revision: str | None = None,
    signature_bits: int | None = None,
    candidate_index: str | None = None,
    nprobes: int | None = None,
    rerank_candidates: int | None = None,
) -> None:
    """Reject mixing a manifest with an incompatible live database."""
    if checkpoint_step is not None and int(manifest.checkpoint_step) != int(
        checkpoint_step
    ):
        raise ManifestMismatch(
            "checkpoint step mismatch: manifest "
            f"{manifest.checkpoint_step} != expected {checkpoint_step}"
        )
    if dim is not None and int(manifest.dim) != int(dim):
        raise ManifestMismatch(
            f"dimension mismatch: manifest {manifest.dim} != expected {dim}"
        )
    if dtype is not None and manifest.dtype != dtype:
        raise ManifestMismatch(
            f"dtype mismatch: manifest {manifest.dtype!r} != expected {dtype!r}"
        )
    if codec_version is not None and manifest.codec_version != codec_version:
        raise ManifestMismatch(
            "codec version mismatch: manifest "
            f"{manifest.codec_version!r} != expected {codec_version!r}"
        )
    if signature_bits is not None and int(manifest.signature_bits) != int(
        signature_bits
    ):
        raise ManifestMismatch(
            "signature bits mismatch: manifest "
            f"{manifest.signature_bits} != expected {signature_bits}"
        )
    if candidate_index is not None and manifest.candidate_index != candidate_index:
        raise ManifestMismatch(
            "candidate index mismatch: manifest "
            f"{manifest.candidate_index!r} != expected {candidate_index!r}"
        )
    if nprobes is not None and int(manifest.nprobes) != int(nprobes):
        raise ManifestMismatch(
            f"nprobes mismatch: manifest {manifest.nprobes} != expected {nprobes}"
        )
    if rerank_candidates is not None and int(manifest.rerank_candidates) != int(
        rerank_candidates
    ):
        raise ManifestMismatch(
            "rerank candidate mismatch: manifest "
            f"{manifest.rerank_candidates} != expected {rerank_candidates}"
        )
    if openings_revision is not None and manifest.openings_revision != (
        openings_revision
    ):
        raise ManifestMismatch(
            "openings revision mismatch: manifest "
            f"{manifest.openings_revision!r} != expected {openings_revision!r}"
        )
    if book_revision is not None and manifest.book_revision != book_revision:
        raise ManifestMismatch(
            "book revision mismatch: manifest "
            f"{manifest.book_revision!r} != expected {book_revision!r}"
        )
    return
