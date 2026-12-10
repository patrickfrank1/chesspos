"""Lightweight worker: tokenise one PGN record for the benchmark pool."""

from __future__ import annotations

from src.search.ingest import record_segments


def tokenize_record(record):
    """Replay one game with the production segment/hash helper."""
    return record_segments(record)
