"""End-to-end tiny position database: ingest -> Hamming search -> replay."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from src.search.dedup_store import DedupStore
from src.search.games_store import GamesStore
from src.search.ingest import ingest_pass1, ingest_pass2, record_segments
from src.search.lancedb_store import LancePositionStore
from src.search.pgn import scan_pgn
from src.search.query import assemble_game, fetch_games, group_position_hits
from src.search.vector_codec import fit_affine_codec


class FakeEmbedder:
    """Deterministic embedder keyed by the token segment."""

    dim = 8

    def embed(self, segments):
        vectors = []
        for segment in segments:
            values = np.asarray(segment, dtype=np.int64)
            seed = int(np.sum(values * (np.arange(values.size) + 1))) % (2**32)
            vector = np.random.default_rng(seed).normal(size=self.dim)
            vectors.append(vector / np.linalg.norm(vector))
        return np.stack(vectors)


def _pgn(moves: str) -> str:
    return (
        '[Event "Test"]\n[Site "Test"]\n[Date "2026.12.09"]\n'
        '[Round "1"]\n[White "Alice"]\n[Black "Bob"]\n'
        '[Result "1-0"]\n[WhiteElo "2500"]\n[BlackElo "2400"]\n\n'
        f"{moves}\n"
    )


def test_tiny_build_searches_the_matching_game_and_replays_it(tmp_path: Path):
    pgn = tmp_path / "sample.pgn"
    pgn.write_text(_pgn("1. e4 e5 2. Nf3"), encoding="utf-8")
    record = scan_pgn(pgn).records[0]
    games = GamesStore(tmp_path / "db", create=True, overwrite=True)
    dedup = DedupStore(tmp_path / "db", create=True, overwrite=True)
    result = ingest_pass1([pgn], games_store=games, dedup_store=dedup)
    assert result.accepted == (record,)

    segments, _ = record_segments(record)
    embedder = FakeEmbedder()
    codec = fit_affine_codec(embedder.embed(segments))
    positions = LancePositionStore(
        tmp_path / "db",
        dim=embedder.dim,
        dtype="int8",
        codec=codec,
        create=True,
    )
    stats = ingest_pass2(
        [record],
        embedder=embedder,
        positions_store=positions,
        games_store=games,
        codec=codec,
    )
    assert stats.positions == 3
    positions.create_signature_index(num_partitions=2)

    query_code = codec.quantize(embedder.embed([segments[0]]))[0]
    hits = positions.search_codes(query_code, limit=10)
    grouped = group_position_hits(hits, n_games=1)
    assert grouped
    assert grouped[0].game_id == record.game_id

    fetched = fetch_games(games, [grouped[0].game_id])
    payload = assemble_game(
        fetched[grouped[0].game_id],
        hit_ply=grouped[0].best_ply,
    )
    assert payload["game_id"] == f"{record.game_id:016x}"
    assert [move["uci"] for move in payload["moves"]] == ["e2e4", "e7e5", "g1f3"]
    assert payload["match_ply"] == grouped[0].best_ply
