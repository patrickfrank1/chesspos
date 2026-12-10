"""BDD tests for the expanded search-database Arrow schemas."""

from __future__ import annotations

from typing import Any

import datetime as dt

import numpy as np
import pyarrow as pa
import pytest

from bdd import given, then, when
from src.search.schema import (
    OP_ECO_SOURCE_BOOK,
    GameAliasRow,
    GameContentRow,
    GameRow,
    GameWindowRow,
    IngestBatchRow,
    OpeningMoveRow,
    OpeningPositionRow,
    OpeningRow,
    OpeningStatsRow,
    PositionRow,
    game_alias_schema,
    game_content_schema,
    game_rows_to_table,
    game_schema,
    game_window_rows_to_table,
    game_window_schema,
    ingest_batch_schema,
    opening_move_schema,
    opening_position_schema,
    opening_rows_to_table,
    opening_schema,
    opening_stats_schema,
    position_schema,
    rows_to_table,
)
from position_support import make_position_row


def _game_row(**overrides) -> GameRow:
    values: dict[str, Any] = dict(
        game_id=0x0123456789ABCDEF,
        header_id=0x0FEDCBA987654321,
        content_hash=b"\x01" * 16,
        n_plies=40,
        dedup_group_size=1,
        white="Carlsen, Magnus",
        black="Nakamura, Hikaru",
        white_elo=2850,
        black_elo=2800,
        result="1-0",
        utc_date=dt.date(2020, 7, 12),
        year=2020,
        event="Test",
        site="Test",
        round="1",
        eco="B90",
        eco_id=4,
        eco_source=OP_ECO_SOURCE_BOOK,
        book_end_ply=12,
        start_fen=None,
        moves=(0x1234, 0x5678),
        split="train",
        source_id=3,
    )
    values.update(overrides)
    return GameRow(**values)


def _window_row(**overrides) -> GameWindowRow:
    values: dict[str, Any] = dict(
        game_id=0x0123456789ABCDEF,
        window_index=1,
        start_ply=31,
        end_ply=60,
        n_positions=15,
        vector=np.arange(64, dtype=np.uint8),
        year=2020,
        utc_date=dt.date(2020, 7, 12),
        white_elo=2850,
        black_elo=2800,
        result="1-0",
        split="train",
    )
    values.update(overrides)
    return GameWindowRow(**values)


def _opening_row(**overrides) -> OpeningRow:
    values: dict[str, Any] = dict(
        eco_id=17,
        eco="B90",
        name="Sicilian Defense",
        variation="Najdorf Variation",
        family_id=9,
        parent_id=4,
        pgn="1. e4 c5 2. Nf3 d6 3. d4 cxd4 4. Nxd4 Nf6 5. Nc3 a6",
    )
    values.update(overrides)
    return OpeningRow(**values)


def test_int8_position_schema_uses_a_fixed_size_uint8_vector():
    with given("a 64-dimensional int8 position schema"):
        schema = position_schema(64, dtype="int8")

    with when("the vector and hash fields are inspected"):
        vector = schema.field("vector")
        signature = schema.field("vector_binary")
        position_hash = schema.field("position_hash")

    with then("the vector is 64 bytes, the signature 8 bytes, and the hash uint64"):
        assert vector.type == pa.list_(pa.uint8(), 64)
        assert signature.type == pa.list_(pa.uint8(), 8)
        assert position_hash.type == pa.uint64()
        assert not vector.nullable
        assert not signature.nullable
        assert not position_hash.nullable
    return


def test_position_rows_carry_the_position_hash():
    with given("a position row with a Polyglot hash"):
        row = make_position_row(ply=3)
        row = PositionRow(
            vector=row.vector,
            packed_position=row.packed_position,
            position_hash=0x0123456789ABCDEF,
            game_id=row.game_id,
            ply=row.ply,
            white_elo=row.white_elo,
            black_elo=row.black_elo,
            utc_date=row.utc_date,
            year=row.year,
            result=row.result,
            split=row.split,
            n_pieces=row.n_pieces,
        )

    with when("the row is converted to an int8 Arrow table"):
        table = rows_to_table([row], 8, dtype="int8")

    with then("the hash survives and the vector stays uint8"):
        assert table.column("position_hash").to_pylist() == [0x0123456789ABCDEF]
        assert table.column("vector").type == pa.list_(pa.uint8(), 8)
        assert table.column("vector_binary").type == pa.list_(pa.uint8(), 1)
        assert table.schema == position_schema(8, dtype="int8")
    return


def test_position_hash_must_fit_uint64():
    with given("a position hash larger than uint64"):
        row = make_position_row()

    with when("the row is rebuilt with the invalid hash"):
        with pytest.raises(ValueError):
            PositionRow(
                vector=row.vector,
                packed_position=row.packed_position,
                position_hash=2**64,
                game_id=row.game_id,
                ply=row.ply,
                white_elo=row.white_elo,
                black_elo=row.black_elo,
                utc_date=row.utc_date,
                year=row.year,
                result=row.result,
                split=row.split,
                n_pieces=row.n_pieces,
            )

    with then("the row is rejected"):
        pass
    return


def test_game_schema_uses_compact_types_for_every_column():
    with given("the games schema"):
        schema = game_schema()

    with when("the fields are inspected"):
        fields = {field.name: field for field in schema}

    with then("ids, hashes, moves and nullable start FEN use the planned types"):
        assert fields["game_id"].type == pa.uint64()
        assert fields["header_id"].type == pa.uint64()
        assert fields["content_hash"].type == pa.binary(16)
        assert fields["n_plies"].type == pa.uint16()
        assert fields["dedup_group_size"].type == pa.uint32()
        assert fields["result"].type == pa.uint8()
        assert fields["utc_date"].type == pa.date32()
        assert fields["eco_id"].type == pa.uint16()
        assert fields["eco_source"].type == pa.uint8()
        assert fields["book_end_ply"].type == pa.uint16()
        assert fields["start_fen"].type == pa.string()
        assert fields["start_fen"].nullable is True
        assert fields["moves"].type == pa.list_(pa.uint16())
        assert fields["split"].type == pa.uint8()
    return


def test_game_row_roundtrips_through_arrow():
    with given("a fully populated game row"):
        row = _game_row()

    with when("the row is converted to an Arrow table"):
        table = game_rows_to_table([row])

    with then("every value survives the conversion"):
        assert table.schema == game_schema()
        assert table.column("game_id").to_pylist() == [0x0123456789ABCDEF]
        assert table.column("header_id").to_pylist() == [0x0FEDCBA987654321]
        assert table.column("content_hash").to_pylist() == [b"\x01" * 16]
        assert table.column("n_plies").to_pylist() == [40]
        assert table.column("moves").to_pylist() == [[0x1234, 0x5678]]
        assert table.column("start_fen").to_pylist() == [None]
        assert table.column("eco_source").to_pylist() == [OP_ECO_SOURCE_BOOK]
        assert table.column("utc_date").to_pylist() == [dt.date(2020, 7, 12)]
    return


def test_game_row_rejects_a_malformed_content_hash():
    with given("a content hash that is not 16 bytes"):
        values = dict(content_hash=b"short")

    with when("the game row is constructed"):
        with pytest.raises(ValueError):
            _game_row(**values)

    with then("the invalid hash is rejected"):
        pass
    return


def test_game_row_rejects_unknown_eco_source():
    with given("an out-of-range ECO source code"):
        values = dict(eco_source=9)

    with when("the game row is constructed"):
        with pytest.raises(ValueError):
            _game_row(**values)

    with then("the row is rejected"):
        pass
    return


def test_game_window_schema_and_row_roundtrip():
    with given("a game-window row for a partial window"):
        row = _window_row()

    with when("the row is converted with the int8 schema"):
        table = game_window_rows_to_table([row], 64, dtype="int8")

    with then("the row carries its window metadata and uint8 vector"):
        schema = game_window_schema(64, dtype="int8")
        assert table.schema == schema
        assert table.column("window_index").to_pylist() == [1]
        assert table.column("start_ply").to_pylist() == [31]
        assert table.column("end_ply").to_pylist() == [60]
        assert table.column("n_positions").to_pylist() == [15]
        assert table.column("vector").type == pa.list_(pa.uint8(), 64)
        assert table.column("vector_binary").type == pa.list_(pa.uint8(), 8)
        assert schema.field("vector").nullable is False
        assert schema.field("vector_binary").nullable is False
    return


def test_game_window_rejects_an_out_of_range_window_index():
    with given("a window index outside 0–3"):
        values = dict(window_index=4)

    with when("the window row is constructed"):
        with pytest.raises(ValueError):
            _window_row(**values)

    with then("the window is rejected"):
        pass
    return


def test_game_window_rejects_too_many_positions():
    with given("a window with more than 30 positions"):
        values = dict(n_positions=31)

    with when("the window row is constructed"):
        with pytest.raises(ValueError):
            _window_row(**values)

    with then("the window is rejected"):
        pass
    return


def test_opening_schema_and_row_roundtrip():
    with given("an opening dimension row"):
        row = _opening_row()

    with when("the row is converted to Arrow"):
        table = opening_rows_to_table([row])

    with then("the dimension values survive"):
        assert table.schema == opening_schema()
        assert table.column("eco_id").to_pylist() == [17]
        assert table.column("eco").to_pylist() == ["B90"]
        assert table.column("name").to_pylist() == ["Sicilian Defense"]
        assert table.column("variation").to_pylist() == ["Najdorf Variation"]
        assert table.column("family_id").to_pylist() == [9]
    return


def test_opening_book_schemas_expose_the_lookup_keys():
    with given("the book-node, stats and continuation schemas"):
        position = opening_position_schema()
        stats = opening_stats_schema()
        moves = opening_move_schema()

    with when("the primary-key fields are inspected"):
        position_hash = position.field("position_hash")
        stats_hash = stats.field("position_hash")
        move_hash = moves.field("position_hash")

    with then("all book tables are keyed by the 64-bit position hash"):
        assert position_hash.type == pa.uint64()
        assert stats_hash.type == pa.uint64()
        assert move_hash.type == pa.uint64()
        assert moves.field("move_uci").type == pa.uint16()
        assert stats.field("games").type == pa.uint64()
    return


def test_book_node_roundtrip_keeps_the_packed_board():
    with given("a book node row"):
        row = OpeningPositionRow(
            position_hash=0x0123456789ABCDEF,
            packed_position=b"\x00" * 34,
            book_depth=8,
            in_book=1,
        )

    with when("the row is converted to Arrow"):
        table = pa.table(
            {
                "position_hash": pa.array([row.position_hash], pa.uint64()),
                "packed_position": pa.array([row.packed_position], pa.binary(34)),
                "book_depth": pa.array([row.book_depth], pa.uint16()),
                "in_book": pa.array([row.in_book], pa.uint8()),
            },
            schema=opening_position_schema(),
        )

    with then("the node is representable"):
        assert table.num_rows == 1
        assert table.column("packed_position").to_pylist() == [b"\x00" * 34]
    return


def test_opening_stats_and_move_rows_are_representable():
    with given("an aggregate stats row and a continuation row"):
        stats = OpeningStatsRow(
            position_hash=0x0123456789ABCDEF,
            games=100,
            white_wins=40,
            black_wins=35,
            draws=25,
            score_white=0.525,
            avg_white_elo=2500.0,
            avg_black_elo=2480.0,
            first_year=1990,
            last_year=2026,
        )
        move = OpeningMoveRow(
            position_hash=0x0123456789ABCDEF,
            move_uci=0x1234,
            child_hash=0x0FEDCBA987654321,
            games=60,
            white_wins=25,
            black_wins=20,
            draws=15,
            score_white=0.5417,
            is_book=1,
        )

    with when("both rows are converted to Arrow"):
        stats_table = pa.table(
            {
                "position_hash": pa.array([stats.position_hash], pa.uint64()),
                "games": pa.array([stats.games], pa.uint64()),
                "white_wins": pa.array([stats.white_wins], pa.uint64()),
                "black_wins": pa.array([stats.black_wins], pa.uint64()),
                "draws": pa.array([stats.draws], pa.uint64()),
                "score_white": pa.array([stats.score_white], pa.float32()),
                "avg_white_elo": pa.array([stats.avg_white_elo], pa.float32()),
                "avg_black_elo": pa.array([stats.avg_black_elo], pa.float32()),
                "first_year": pa.array([stats.first_year], pa.uint16()),
                "last_year": pa.array([stats.last_year], pa.uint16()),
            },
            schema=opening_stats_schema(),
        )
        move_table = pa.table(
            {
                "position_hash": pa.array([move.position_hash], pa.uint64()),
                "move_uci": pa.array([move.move_uci], pa.uint16()),
                "child_hash": pa.array([move.child_hash], pa.uint64()),
                "games": pa.array([move.games], pa.uint32()),
                "white_wins": pa.array([move.white_wins], pa.uint32()),
                "black_wins": pa.array([move.black_wins], pa.uint32()),
                "draws": pa.array([move.draws], pa.uint32()),
                "score_white": pa.array([move.score_white], pa.float32()),
                "is_book": pa.array([move.is_book], pa.uint8()),
            },
            schema=opening_move_schema(),
        )

    with then("the aggregate and continuation values are stored"):
        assert stats_table.column("games").to_pylist() == [100]
        assert move_table.column("move_uci").to_pylist() == [0x1234]
    return


def test_dedup_schemas_key_content_and_aliases():
    with given("the game_content, alias and ingest-batch schemas"):
        content = game_content_schema()
        aliases = game_alias_schema()
        batches = ingest_batch_schema()

    with when("the identity fields are inspected"):
        content_hash = content.field("content_hash")
        alias_id = aliases.field("alias_game_id")
        batch_id = batches.field("batch_id")

    with then("content is a 16-byte key and ids are compact integers"):
        assert content_hash.type == pa.binary(16)
        assert content.field("canonical_game_id").type == pa.uint64()
        assert alias_id.type == pa.uint64()
        assert aliases.field("reason").type == pa.uint8()
        assert batch_id.type == pa.uint32()
        assert batches.field("status").type == pa.uint8()
    return


def test_dedup_rows_roundtrip():
    with given("one row for each dedup table"):
        content = GameContentRow(
            content_hash=b"\x02" * 16,
            canonical_game_id=7,
            n_variants=2,
            n_plies=40,
            first_seen=dt.date(2026, 12, 9),
            last_seen=dt.date(2026, 12, 10),
        )
        alias = GameAliasRow(
            alias_game_id=8,
            canonical_game_id=7,
            content_hash=b"\x02" * 16,
            source="data/raw/test.pgn",
            reason=1,
            ingested_at=dt.date(2026, 12, 9),
        )
        batch = IngestBatchRow(
            batch_id=3,
            status=1,
            source="data/raw/test.pgn",
            source_sha256="abc",
            games_seen=10,
            empty_games=1,
            parse_failures=0,
            games_accepted=8,
            same_content_candidates=1,
            duplicates_exact=0,
            duplicates_near=1,
            duplicates_ambiguous=0,
            positions=320,
            game_windows=16,
            started_at=dt.datetime(2026, 12, 9, 10, 0),
            finished_at=dt.datetime(2026, 12, 9, 10, 5),
            table_versions="{}",
        )

    with when("the rows are converted to Arrow"):
        content_table = pa.table(
            {
                "content_hash": pa.array([content.content_hash], pa.binary(16)),
                "canonical_game_id": pa.array([content.canonical_game_id], pa.uint64()),
                "n_variants": pa.array([content.n_variants], pa.uint32()),
                "n_plies": pa.array([content.n_plies], pa.uint16()),
                "first_seen": pa.array([content.first_seen], pa.date32()),
                "last_seen": pa.array([content.last_seen], pa.date32()),
            },
            schema=game_content_schema(),
        )
        alias_table = pa.table(
            {
                "alias_game_id": pa.array([alias.alias_game_id], pa.uint64()),
                "canonical_game_id": pa.array([alias.canonical_game_id], pa.uint64()),
                "content_hash": pa.array([alias.content_hash], pa.binary(16)),
                "source": pa.array([alias.source], pa.string()),
                "reason": pa.array([alias.reason], pa.uint8()),
                "ingested_at": pa.array([alias.ingested_at], pa.date32()),
            },
            schema=game_alias_schema(),
        )
        batch_table = pa.table(
            {
                "batch_id": pa.array([batch.batch_id], pa.uint32()),
                "status": pa.array([batch.status], pa.uint8()),
                "source": pa.array([batch.source], pa.string()),
                "source_sha256": pa.array([batch.source_sha256], pa.string()),
                "games_seen": pa.array([batch.games_seen], pa.uint64()),
                "empty_games": pa.array([batch.empty_games], pa.uint64()),
                "parse_failures": pa.array([batch.parse_failures], pa.uint64()),
                "games_accepted": pa.array([batch.games_accepted], pa.uint64()),
                "same_content_candidates": pa.array(
                    [batch.same_content_candidates], pa.uint64()
                ),
                "duplicates_exact": pa.array([batch.duplicates_exact], pa.uint64()),
                "duplicates_near": pa.array([batch.duplicates_near], pa.uint64()),
                "duplicates_ambiguous": pa.array(
                    [batch.duplicates_ambiguous], pa.uint64()
                ),
                "positions": pa.array([batch.positions], pa.uint64()),
                "game_windows": pa.array([batch.game_windows], pa.uint64()),
                "started_at": pa.array([batch.started_at], pa.timestamp("us")),
                "finished_at": pa.array([batch.finished_at], pa.timestamp("us")),
                "table_versions": pa.array([batch.table_versions], pa.string()),
            },
            schema=ingest_batch_schema(),
        )

    with then("the dedup values are stored"):
        assert content_table.column("n_variants").to_pylist() == [2]
        assert alias_table.column("reason").to_pylist() == [1]
        assert batch_table.column("games_accepted").to_pylist() == [8]
    return
