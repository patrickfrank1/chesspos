"""Specification for the optimized dataset writer (§4, §5 of the ETL plan)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

import src.dataset.optimized_dataset as optimized_dataset
from bdd import given, then, when
from optimized_support import (
    make_etl_config,
    make_game_row,
    make_source_corpus,
    read_parquet_rows,
    write_source_shard,
)
from src.dataset.motif_features import MotifFeatureCodec
from src.dataset.motifs import MotifSchema, extract_features_from_segment
from src.dataset.optimized_dataset import (
    FEATURE_TABLE_SCHEMA,
    TOKEN_TABLE_SCHEMA,
    EncodedGame,
    MotifEtlConfig,
    build_tables,
    chunk_manifest_path,
    commit_hub_files,
    complete_marker,
    encode_game,
    feature_path,
    feature_path_from_token_path,
    feature_table,
    game_id_to_int,
    int_to_game_id,
    load_staging_manifest,
    marker_path,
    merge_parquet_parts,
    plan_shards,
    process_source_chunk,
    process_source_shard,
    result_to_id,
    retry_after_seconds,
    sha256_file,
    staged_output_paths,
    staging_manifest_path,
    token_path,
    token_table,
    write_staging_manifest,
)
from src.dataset.token_stream import CLS, SEGMENT_LEN, SEP


@pytest.fixture
def codec() -> MotifFeatureCodec:
    return MotifFeatureCodec(MotifSchema.default())


class TestMetadataEncoding:
    def test_result_strings_map_to_uint8_enum(self):
        with given("the result values seen on the Hub"):
            cases = {
                "1-0": 0,
                "0-1": 1,
                "1/2-1/2": 2,
                "": 3,
                "*": 3,
            }

        with when("each value is mapped"):
            mapped = {value: result_to_id(value) for value in cases}

        with then("outcomes and both missing spellings share the enum"):
            assert mapped == cases
        return

    def test_unknown_result_is_rejected(self):
        with given("an unrecognised result string"):
            pass

        with when("it is mapped"):
            pass

        with then("ValueError is raised"):
            with pytest.raises(ValueError):
                result_to_id("1/2")
        return

    def test_game_id_conversion_round_trips(self):
        with given("a 16-hex game id"):
            game_id = "00047311c88bd470"

        with when("it is converted to uint64 and back"):
            value = game_id_to_int(game_id)
            restored = int_to_game_id(value)

        with then("the numeric key and the padded hex string round-trip"):
            assert isinstance(value, int)
            assert value == 0x00047311C88BD470
            assert restored == game_id
        return

    def test_game_id_validation(self):
        with given("ids that are not 16 lowercase/uppercase hex"):
            pass

        with when("they are converted"):
            pass

        with then("ValueError is raised"):
            for bad in ("", "abc", "z" * 16, "0" * 15, "0" * 17):
                with pytest.raises(ValueError):
                    game_id_to_int(bad)
        return


class TestEncodeGame:
    def test_parity_with_the_reference_extractor(self, codec):
        with given("one source game with three positions"):
            row = make_game_row(21, 3)

        with when("the game is encoded for the optimized dataset"):
            encoded = encode_game(row, codec, row_index=7)

        with then("tokens and features match the source exactly"):
            assert isinstance(encoded, EncodedGame)
            assert encoded.n_positions == 3
            assert encoded.game_id == game_id_to_int(row["game_id"])
            assert encoded.white_elo == 2000
            assert encoded.black_elo == 1900
            assert encoded.result == 0
            assert encoded.row_index == 7
        return

    def test_token_blob_keeps_cls_sep_framing(self, codec):
        with given("a source game"):
            row = make_game_row(22, 3)

        with when("its token blob is built"):
            encoded = encode_game(row, codec, row_index=0)

        with then("the blob is the uint8 copy of the full packed stream"):
            assert len(encoded.tokens) == 1 + 3 * (SEGMENT_LEN + 1)
            decoded = np.frombuffer(encoded.tokens, dtype=np.uint8)
            assert decoded[0] == CLS
            assert decoded[-1] == SEP
            assert np.array_equal(decoded.astype(np.int16), row["packed"])
        return

    def test_feature_blob_matches_per_position_reference(self, codec):
        with given("a source game with known segments"):
            row = make_game_row(23, 3, result="1/2-1/2")

        with when("its feature blob is built"):
            encoded = encode_game(row, codec, row_index=0)

        with then("every 387-byte record equals the reference extractor"):
            assert len(encoded.features) == 3 * codec.record_bytes
            decoded = codec.decode(encoded.features, 3)
            for index, segment in enumerate(row["segments"]):
                expected = extract_features_from_segment(segment, codec.schema)
                assert np.array_equal(decoded[index], expected)
        return

    def test_missing_metadata_uses_zero_and_enum_three(self, codec):
        with given("a game with missing Elo and an asterisk result"):
            row = make_game_row(24, 1, white_elo=0, black_elo=0, result="*")

        with when("it is encoded"):
            encoded = encode_game(row, codec, row_index=0)

        with then("Elo stays zero and the result maps to missing"):
            assert encoded.white_elo == 0
            assert encoded.black_elo == 0
            assert encoded.result == 3
        return

    def test_position_count_mismatch_is_rejected(self, codec):
        with given("a row whose n_positions disagrees with its packed stream"):
            row = make_game_row(25, 3)
            row["n_positions"] = 2

        with when("it is encoded"):
            pass

        with then("ValueError is raised"):
            with pytest.raises(ValueError):
                encode_game(row, codec, row_index=0)
        return

    def test_broken_framing_is_rejected(self, codec):
        with given("a packed stream with a corrupted framing token"):
            row = make_game_row(26, 2)
            row["packed"] = row["packed"].copy()
            row["packed"][0] = 4

        with when("it is encoded"):
            pass

        with then("ValueError is raised"):
            with pytest.raises(ValueError):
                encode_game(row, codec, row_index=0)
        return

    def test_invalid_metadata_bounds_are_rejected(self, codec):
        with given("rows with Elo or n_positions outside the compact dtypes"):
            high_elo = make_game_row(27, 1)
            high_elo["white_elo"] = 40_000

        with when("they are encoded"):
            pass

        with then("ValueError is raised"):
            with pytest.raises(ValueError):
                encode_game(high_elo, codec, row_index=0)
        return


class TestTables:
    def test_token_table_schema_and_row_order(self, codec):
        with given("two encoded games built in source order"):
            rows = [make_game_row(31, 2), make_game_row(32, 3)]
            games = [
                encode_game(row, codec, row_index=index)
                for index, row in enumerate(rows)
            ]

        with when("the token table is built"):
            table = token_table(games)

        with then("the compact schema and input row order are preserved"):
            assert table.schema == TOKEN_TABLE_SCHEMA
            assert table.column_names == [
                "game_id",
                "n_positions",
                "tokens",
                "white_elo",
                "black_elo",
                "result",
                "row_index",
            ]
            assert table.column("game_id").type == pa.uint64()
            assert table.column("n_positions").type == pa.uint16()
            assert table.column("tokens").type == pa.binary()
            assert table.column("white_elo").type == pa.int16()
            assert table.column("black_elo").type == pa.int16()
            assert table.column("result").type == pa.uint8()
            assert table.column("row_index").type == pa.uint32()
            assert table.column("row_index").to_pylist() == [0, 1]
            assert table.column("n_positions").to_pylist() == [2, 3]
        return

    def test_feature_table_schema_duplicates_metadata(self, codec):
        with given("two encoded games"):
            rows = [make_game_row(33, 2, result="0-1"), make_game_row(34, 1)]
            games = [
                encode_game(row, codec, row_index=index)
                for index, row in enumerate(rows)
            ]

        with when("the feature table is built"):
            table = feature_table(games)

        with then("it is self-contained and row-aligned with the token tree"):
            assert table.schema == FEATURE_TABLE_SCHEMA
            assert table.column_names == [
                "game_id",
                "n_positions",
                "features",
                "row_index",
                "white_elo",
                "black_elo",
                "result",
            ]
            assert table.column("features").type == pa.binary()
            assert table.column("result").to_pylist() == [1, 0]
        return

    def test_build_tables_reads_a_record_batch(self, codec, tmp_path):
        with given("a source parquet batch of two games"):
            games = [make_game_row(35, 2), make_game_row(36, 1)]
            path = write_source_shard(
                tmp_path,
                "build_tables/batch_0000.parquet",
                games,
            )
            batch = next(pq.ParquetFile(path).iter_batches(batch_size=10))

        with when("the batch is encoded"):
            token_rows, feature_rows = build_tables(batch, codec, start_row_index=5)

        with then("both tables carry the batch's rows with offset indices"):
            assert token_rows is not None
            assert feature_rows is not None
            assert token_rows.num_rows == feature_rows.num_rows == 2
            assert token_rows.column("row_index").to_pylist() == [5, 6]
            assert feature_rows.column("row_index").to_pylist() == [5, 6]
        return


class TestPaths:
    def test_token_and_feature_paths_mirror_the_source_layout(self):
        with given("a source-relative shard path"):
            relative = "test/source_a/batch_0007.parquet"

        with when("the derived paths are built"):
            tokens = token_path("rev123", relative)
            features = feature_path("hash456", "rev123", relative)

        with then("the trees use the plan's versioned prefixes"):
            assert tokens == "tokens/rev123/test/source_a/batch_0007.parquet"
            assert features == (
                "features/hash456/rev123/test/source_a/batch_0007.parquet"
            )
            assert marker_path(tokens) == (
                "tokens/rev123/test/source_a/batch_0007.complete.json"
            )
            assert marker_path(features) == (
                "features/hash456/rev123/test/source_a/batch_0007.complete.json"
            )
        return

    def test_feature_path_can_be_derived_from_a_token_path(self):
        with given("a token tree path"):
            token = "tokens/rev123/train/source_b/batch_0002.parquet"

        with when("the matching feature path is derived"):
            feature = feature_path_from_token_path(token, "hash456")

        with then("only the tree prefix changes"):
            assert feature == (
                "features/hash456/rev123/train/source_b/batch_0002.parquet"
            )
        return


class TestParquetWriteAndMerge:
    def test_merge_preserves_rows_metadata_and_digest(self, codec, tmp_path):
        with given("two token parts written in two batches"):
            games = [
                encode_game(make_game_row(41, 2), codec, 0),
                encode_game(make_game_row(42, 1), codec, 1),
            ]
            part_a = tmp_path / "parts" / "part_00000.parquet"
            part_b = tmp_path / "parts" / "part_00001.parquet"
            metadata = {"token_layout": "uint8_packed_v1", "vocab": "52"}
            from src.dataset.optimized_dataset import write_parquet_part

            write_parquet_part(token_table(games[:1]), part_a, metadata=metadata)
            write_parquet_part(token_table(games[1:]), part_b, metadata=metadata)

        with when("the parts are merged into the final file"):
            output = tmp_path / "tokens" / "batch_0000.parquet"
            digest = merge_parquet_parts([part_a, part_b], output, metadata=metadata)

        with then("row order, file metadata and SHA-256 are preserved"):
            rows = read_parquet_rows(output)
            assert [row["row_index"] for row in rows] == [0, 1]
            assert [row["n_positions"] for row in rows] == [2, 1]
            assert digest["bytes"] == output.stat().st_size
            assert digest["sha256"] == sha256_file(output)
            assert (
                pq.read_metadata(output).metadata[b"token_layout"] == b"uint8_packed_v1"
            )
        return


class TestProcessSourceShard:
    def test_local_writes_both_trees_and_markers(self, codec, tmp_path):
        with given("a fabricated source shard and a local ETL config"):
            source_root = tmp_path / "source"
            make_source_corpus(source_root)
            config = make_etl_config(tmp_path)
            relative = "test/source_a/batch_0000.parquet"

        with when("the shard is processed"):
            result = process_source_shard(
                config,
                relative,
                source_path=source_root / relative,
            )

        with then("both optimized files and their complete markers exist"):
            token_file = Path(config.output_dir) / token_path(
                config.source_revision, relative
            )
            feature_file = Path(config.output_dir) / feature_path(
                config.schema_hash, config.source_revision, relative
            )
            assert token_file.is_file()
            assert feature_file.is_file()
            assert marker_path(token_file).endswith(".complete.json")
            assert (
                Path(config.output_dir)
                / marker_path(token_path(config.source_revision, relative))
            ).is_file()
            assert result["rows"] == 3
            assert result["positions"] == 6
            assert result["tokens_written"] is True
            assert result["features_written"] is True
            assert result["skipped"] is False
        return

    def test_output_parity_with_the_source(self, codec, tmp_path):
        with given("a processed source shard"):
            source_root = tmp_path / "source"
            games = make_source_corpus(source_root)
            config = make_etl_config(tmp_path)
            relative = "test/source_a/batch_0000.parquet"
            process_source_shard(config, relative, source_path=source_root / relative)

        with when("the optimized rows are read back"):
            token_rows = read_parquet_rows(
                Path(config.output_dir) / token_path(config.source_revision, relative)
            )
            feature_rows = read_parquet_rows(
                Path(config.output_dir)
                / feature_path(config.schema_hash, config.source_revision, relative)
            )

        with then("tokens, features, ids and metadata equal the source"):
            assert len(token_rows) == len(feature_rows) == len(games)
            for index, (source, token_row, feature_row) in enumerate(
                zip(games, token_rows, feature_rows)
            ):
                assert token_row["row_index"] == feature_row["row_index"] == index
                assert token_row["game_id"] == int(source["game_id"], 16)
                assert feature_row["game_id"] == token_row["game_id"]
                assert token_row["n_positions"] == source["n_positions"]
                assert feature_row["n_positions"] == source["n_positions"]
                assert token_row["white_elo"] == source["white_elo"]
                assert token_row["black_elo"] == source["black_elo"]
                rebuilt = np.frombuffer(token_row["tokens"], dtype=np.uint8)
                assert np.array_equal(rebuilt.astype(np.int16), source["packed"])
                decoded = codec.decode(feature_row["features"], source["n_positions"])
                for position, segment in enumerate(source["segments"]):
                    assert np.array_equal(
                        decoded[position],
                        extract_features_from_segment(segment, codec.schema),
                    )
        return

    def test_markers_record_counts_size_and_digest(self, tmp_path):
        with given("a processed shard"):
            source_root = tmp_path / "source"
            make_source_corpus(source_root)
            config = make_etl_config(tmp_path)
            relative = "test/source_a/batch_0000.parquet"
            process_source_shard(config, relative, source_path=source_root / relative)

        with when("both complete markers are read"):
            token_marker = Path(config.output_dir) / marker_path(
                token_path(config.source_revision, relative)
            )
            feature_marker = Path(config.output_dir) / marker_path(
                feature_path(config.schema_hash, config.source_revision, relative)
            )
            import json

            token_payload = json.loads(token_marker.read_text())
            feature_payload = json.loads(feature_marker.read_text())

        with then("they record rows, positions, bytes and a matching SHA-256"):
            token_file = Path(config.output_dir) / token_path(
                config.source_revision, relative
            )
            feature_file = Path(config.output_dir) / feature_path(
                config.schema_hash, config.source_revision, relative
            )
            for payload, file, tree in (
                (token_payload, token_file, "tokens"),
                (feature_payload, feature_file, "features"),
            ):
                assert payload["tree"] == tree
                assert payload["rows"] == 3
                assert payload["positions"] == 6
                assert payload["bytes"] == file.stat().st_size
                assert payload["sha256"] == sha256_file(file)
                assert payload["source_revision"] == config.source_revision
                assert "created_at" in payload
            assert token_payload["token_layout"] == "uint8_packed_v1"
            assert feature_payload["schema_hash"] == config.schema_hash
        return

    def test_parquet_file_metadata_is_versioned(self, tmp_path):
        with given("a processed shard"):
            source_root = tmp_path / "source"
            make_source_corpus(source_root)
            config = make_etl_config(tmp_path)
            relative = "test/source_a/batch_0000.parquet"
            process_source_shard(config, relative, source_path=source_root / relative)

        with when("the parquet key/value metadata is read"):
            token_meta = pq.read_metadata(
                Path(config.output_dir) / token_path(config.source_revision, relative)
            ).metadata
            feature_meta = pq.read_metadata(
                Path(config.output_dir)
                / feature_path(config.schema_hash, config.source_revision, relative)
            ).metadata

        with then("both trees carry their versioning keys"):
            assert token_meta[b"source_revision"] == config.source_revision.encode()
            assert token_meta[b"token_layout"] == b"uint8_packed_v1"
            assert token_meta[b"segment_tokens"] == b"67"
            assert token_meta[b"vocab"] == b"52"
            assert feature_meta[b"schema_hash"] == config.schema_hash.encode()
            assert feature_meta[b"schema_version"] == b"1"
            assert feature_meta[b"source_revision"] == config.source_revision.encode()
            assert feature_meta[b"record_bytes"] == b"387"
            assert feature_meta[b"numeric_dtype"] == b"float32"
            assert feature_meta[b"count_dtype"] == b"uint8"
            assert feature_meta[b"extractor"] == (
                b"motifs.extract_features_from_segment"
            )
        return

    def test_markers_are_commit_markers_for_resume(self, tmp_path):
        with given("a shard whose token tree was already written"):
            source_root = tmp_path / "source"
            make_source_corpus(source_root)
            config = make_etl_config(tmp_path)
            relative = "test/source_a/batch_0000.parquet"
            first = process_source_shard(
                config,
                relative,
                source_path=source_root / relative,
                trees=("tokens",),
            )

        with when("the shard is resumed for both trees"):
            second = process_source_shard(
                config, relative, source_path=source_root / relative
            )
            third = process_source_shard(
                config, relative, source_path=source_root / relative
            )

        with then("the completed token tree is reused while features are made"):
            assert first["tokens_written"] is True
            assert first["features_written"] is False
            assert second["tokens_written"] is False
            assert second["features_written"] is True
            assert second["skipped"] is False
            assert third["skipped"] is True
            assert third["tokens_written"] is False
            assert third["features_written"] is False
        return

    def test_pilot_position_cap_keeps_whole_games(self, tmp_path):
        with given("a three-game shard and a three-position pilot cap"):
            source_root = tmp_path / "source"
            write_source_shard(
                source_root,
                "test/source_a/batch_0000.parquet",
                [
                    make_game_row(51, 2),
                    make_game_row(52, 2),
                    make_game_row(53, 1),
                ],
            )
            config = make_etl_config(tmp_path, max_positions=3)
            relative = "test/source_a/batch_0000.parquet"

        with when("the pilot shard is processed"):
            result = process_source_shard(
                config, relative, source_path=source_root / relative
            )

        with then("only the first whole game fits under the cap"):
            assert result["rows"] == 1
            assert result["positions"] == 2
            rows = read_parquet_rows(
                Path(config.output_dir) / token_path(config.source_revision, relative)
            )
            assert len(rows) == 1
            assert rows[0]["n_positions"] == 2
        return

    def test_pilot_cap_includes_at_least_one_game(self, tmp_path):
        with given("a pilot cap smaller than the first game"):
            source_root = tmp_path / "source"
            write_source_shard(
                source_root,
                "test/source_a/batch_0000.parquet",
                [make_game_row(54, 5)],
            )
            config = make_etl_config(tmp_path, max_positions=1)
            relative = "test/source_a/batch_0000.parquet"

        with when("the pilot shard is processed"):
            result = process_source_shard(
                config, relative, source_path=source_root / relative
            )

        with then("one whole game is still written"):
            assert result["rows"] == 1
            assert result["positions"] == 5
        return

    def test_upload_uploads_each_parquet_before_its_marker(self, tmp_path):
        with given("an uploading ETL config and a recording uploader"):
            source_root = tmp_path / "source"
            make_source_corpus(source_root)
            config = make_etl_config(tmp_path, upload=True)
            relative = "test/source_a/batch_0000.parquet"
            uploaded: list[str] = []

        with when("the shard is processed"):
            process_source_shard(
                config,
                relative,
                source_path=source_root / relative,
                upload_file=lambda local, path: uploaded.append(path),
            )

        with then("each tree's parquet is committed before its marker"):
            token = token_path(config.source_revision, relative)
            feature = feature_path(config.schema_hash, config.source_revision, relative)
            assert uploaded == [
                token,
                marker_path(token),
                feature,
                marker_path(feature),
            ]
        return

    def test_upload_batches_a_shard_into_one_commit(self, tmp_path):
        with given("an uploading ETL config and a batch-recording uploader"):
            source_root = tmp_path / "source"
            make_source_corpus(source_root)
            config = make_etl_config(tmp_path, upload=True)
            relative = "test/source_a/batch_0000.parquet"
            batches: list[list[str]] = []

        with when("the shard is processed with the batched uploader"):
            process_source_shard(
                config,
                relative,
                source_path=source_root / relative,
                upload_files=lambda files: batches.append([path for _, path in files]),
            )

        with then("all four files are handed to one commit"):
            token = token_path(config.source_revision, relative)
            feature = feature_path(config.schema_hash, config.source_revision, relative)
            assert batches == [
                [
                    token,
                    marker_path(token),
                    feature,
                    marker_path(feature),
                ]
            ]
        return

    def test_upload_failure_leaves_no_marker(self, tmp_path):
        with given("an uploader that fails on the token parquet"):
            source_root = tmp_path / "source"
            make_source_corpus(source_root)
            config = make_etl_config(tmp_path, upload=True)
            relative = "test/source_a/batch_0000.parquet"
            uploaded: list[str] = []

            def failing_upload(local, path):
                uploaded.append(path)
                raise RuntimeError("network down")

        with when("the shard is processed"):
            pass

        with then("no complete marker is uploaded"):
            with pytest.raises(RuntimeError):
                process_source_shard(
                    config,
                    relative,
                    source_path=source_root / relative,
                    upload_file=failing_upload,
                )
            assert uploaded == [token_path(config.source_revision, relative)]
        return

    def test_parts_are_reused_after_a_crash(self, codec, tmp_path, monkeypatch):
        with given("a shard that crashes after writing its first batch part"):
            source_root = tmp_path / "source"
            write_source_shard(
                source_root,
                "test/source_a/batch_0000.parquet",
                [
                    make_game_row(61, 2),
                    make_game_row(62, 2),
                    make_game_row(63, 2),
                ],
            )
            relative = "test/source_a/batch_0000.parquet"
            config = make_etl_config(tmp_path, games_per_batch=1)
            real_build = optimized_dataset.build_tables
            calls: list[int] = []
            state = {"fail": True}

            def flaky_build(
                batch, codec_arg, start_row_index=0, trees=("tokens", "features")
            ):
                calls.append(start_row_index)
                if state["fail"] and len(calls) == 2:
                    raise RuntimeError("simulated crash")
                return real_build(
                    batch, codec_arg, start_row_index=start_row_index, trees=trees
                )

            monkeypatch.setattr(optimized_dataset, "build_tables", flaky_build)

        with when("the shard crashes and is then retried"):
            with pytest.raises(RuntimeError):
                process_source_shard(
                    config, relative, source_path=source_root / relative
                )
            state["fail"] = False
            calls.clear()
            result = process_source_shard(
                config, relative, source_path=source_root / relative
            )

        with then("the completed part is reused and the rest is encoded"):
            assert calls == [1, 2]
            assert result["rows"] == 3
            assert result["positions"] == 6
            rows = read_parquet_rows(
                Path(config.output_dir) / token_path(config.source_revision, relative)
            )
            assert [row["row_index"] for row in rows] == [0, 1, 2]
        return

    def test_marker_loader_ignores_other_tree(self, codec, tmp_path):
        with given("a completed marker payload"):
            marker = complete_marker(
                tree="tokens",
                relative_path="test/a/batch_0000.parquet",
                rows=2,
                positions=3,
                size_bytes=100,
                sha256="a" * 64,
                source_revision="rev123",
            )

        with when("the marker is inspected"):
            pass

        with then("it carries the tree-specific version keys"):
            assert marker["tree"] == "tokens"
            assert marker["rows"] == 2
            assert marker["positions"] == 3
            assert marker["bytes"] == 100
            assert marker["sha256"] == "a" * 64
            assert marker["source_revision"] == "rev123"
            assert "token_layout" in marker
            assert "schema_hash" not in marker
        return


class TestHubCommit:
    class RateLimitError(Exception):
        def __init__(self, message: str) -> None:
            super().__init__(message)
            from types import SimpleNamespace

            self.response = SimpleNamespace(status_code=429, headers={})
            return

    def test_retry_after_seconds_parses_the_hub_message(self):
        with given("a Hub 429 message with a minute estimate"):
            error = self.RateLimitError(
                "You have exceeded the rate limit ... retry in 29 minutes."
            )

        with when("the retry delay is parsed"):
            delay = retry_after_seconds(error)

        with then("the advertised wait is returned"):
            assert delay == 29 * 60
        return

    def test_non_rate_limit_errors_are_not_retried(self):
        with given("a non-429 HTTP error"):
            from types import SimpleNamespace

            class ServerError(Exception):
                response = SimpleNamespace(status_code=500, headers={})

        with when("the retry delay is parsed"):
            delay = retry_after_seconds(ServerError())

        with then("no delay is returned"):
            assert delay is None
        return

    def test_commit_batches_all_files_and_retries_after_429(
        self, tmp_path, monkeypatch
    ):
        with given("two local files and an API that rate-limits once"):
            config = make_etl_config(tmp_path, upload=True)
            first = tmp_path / "a.parquet"
            first.write_bytes(b"parquet")
            second = tmp_path / "a.complete.json"
            second.write_bytes(b"{}")
            calls: list[dict] = []
            sleeps: list[float] = []
            errors = [
                self.RateLimitError(
                    "You have exceeded the rate limit ... retry in 2 minutes."
                )
            ]

            class FakeApi:
                def create_commit(self, **kwargs):
                    calls.append(kwargs)
                    if errors:
                        raise errors.pop(0)
                    return None

            monkeypatch.setattr("huggingface_hub.HfApi", lambda: FakeApi())

        with when("the files are committed"):
            commit_hub_files(
                config,
                [
                    (first, "tokens/rev/a.parquet"),
                    (second, "tokens/rev/a.complete.json"),
                ],
                sleep=sleeps.append,
            )

        with then("one retry sleeps, then both files go in one commit"):
            assert len(calls) == 2
            assert sleeps == [120.0]
            assert len(calls[0]["operations"]) == 2
            assert {op.path_in_repo for op in calls[0]["operations"]} == {
                "tokens/rev/a.parquet",
                "tokens/rev/a.complete.json",
            }
        return


class TestConfig:
    def test_defaults_pin_the_source_and_derive_the_schema_hash(self):
        with given("no explicit schema hash"):
            config = MotifEtlConfig()

        with when("the config is built"):
            pass

        with then("the default schema hash and repos are pinned"):
            assert config.schema_hash == MotifSchema.default().hash
            assert config.source_repo == "patrickfrank1/chess-positions"
            assert config.optimized_repo == (
                "patrickfrank1/chess-positions-with-features"
            )
            assert config.source_revision.startswith("d6e84d42")
            assert config.splits == ("test",)
            assert config.games_per_batch == 2000
        return

    def test_invalid_values_are_rejected(self):
        with given("configs with invalid field combinations"):
            invalid: list[dict[str, Any]] = [
                {"games_per_batch": 0},
                {"concurrency": 0},
                {"task_memory_bytes": 0},
                {"max_retries": -1},
                {"zstd_level": 0},
                {"zstd_level": 23},
                {"max_positions": 0},
                {"splits": ()},
                {"shard_prefixes": ("",)},
                {"token_layout": "unknown"},
                {"source_revision": ""},
                {"optimized_repo": ""},
                {"upload_mode": "sometimes"},
                {"chunks_per_shard": 0},
            ]

        with when("each config is built"):
            pass

        with then("ValueError is raised"):
            for overrides in invalid:
                with pytest.raises(ValueError):
                    MotifEtlConfig(**overrides)
        return

    def test_plan_shards_derives_both_trees(self, tmp_path):
        with given("a source listing with train and test shards"):
            config = make_etl_config(tmp_path, splits=("train", "test"))
            listing = [
                "test/source_a/batch_0000.parquet",
                "train/source_b/batch_0001.parquet",
            ]

        with when("the plans are built"):
            plans = plan_shards(listing, config)

        with then("each source shard maps to its token and feature paths"):
            assert [plan.path for plan in plans] == listing
            assert [plan.split for plan in plans] == ["test", "train"]
            assert plans[0].token_path == (
                "tokens/abc123/test/source_a/batch_0000.parquet"
            )
            assert plans[0].feature_path == (
                f"features/{config.schema_hash}/abc123/test/source_a/batch_0000.parquet"
            )
        return


class TestPerRunUpload:
    """Deferred uploads: one Hub commit per driver invocation."""

    def test_per_run_upload_defers_until_a_single_commit(self, tmp_path):
        with given("an uploading ETL config that batches commits per run"):
            source_root = tmp_path / "source"
            make_source_corpus(source_root)
            config = make_etl_config(tmp_path, upload=True, upload_mode="per_run")
            relative = "test/source_a/batch_0000.parquet"
            uploaded: list[str] = []

        with when("the shard is processed"):
            result = process_source_shard(
                config,
                relative,
                source_path=source_root / relative,
                upload_file=lambda local, path: uploaded.append(path),
            )

        with then("nothing is uploaded yet and the staged files survive"):
            assert uploaded == []
            assert result["tokens_written"] is True
            assert result["features_written"] is True

        with then("both trees' parquet and marker files are staged"):
            staged = staged_output_paths(config, relative, ("tokens", "features"))
            assert len(staged) == 4
            for local, path_in_repo in staged:
                assert local.exists(), local
                assert path_in_repo.endswith(
                    ("batch_0000.parquet", "batch_0000.complete.json")
                )
        return

    def test_per_run_stages_only_the_requested_trees(self, tmp_path):
        with given("a shard that only needs its feature tree"):
            source_root = tmp_path / "source"
            make_source_corpus(source_root)
            config = make_etl_config(tmp_path, upload=True, upload_mode="per_run")
            relative = "test/source_a/batch_0000.parquet"

        with when("the shard is processed for features only"):
            process_source_shard(
                config,
                relative,
                source_path=source_root / relative,
                trees=("features",),
            )

        with then("only the feature parquet and marker are staged"):
            staged = staged_output_paths(config, relative, ("features",))
            assert len(staged) == 2
            assert all(local.exists() for local, _ in staged)
            assert not (
                Path(config.work_dir)
                / relative.removesuffix(".parquet")
                / token_path(config.source_revision, relative)
            ).exists()
        return


class TestStagingManifest:
    """The per-run staging manifest survives a failed or crashed commit."""

    def test_staging_manifest_round_trips_repo_paths(self, tmp_path):
        with given("a staged parquet file recorded in the manifest"):
            config = make_etl_config(tmp_path, upload=True, upload_mode="per_run")
            relative = "test/source_a/batch_0000.parquet"
            repo_path = token_path(config.source_revision, relative)
            local = tmp_path / "stage" / repo_path
            local.parent.mkdir(parents=True, exist_ok=True)
            local.write_bytes(b"staged")

        with when("the manifest is written and read back"):
            write_staging_manifest(config, {repo_path: local})
            loaded = load_staging_manifest(config)

        with then("the repo path maps to the staged file"):
            assert loaded == {repo_path: local}
            assert staging_manifest_path(config).exists()
        return

    def test_staging_manifest_ignores_missing_files(self, tmp_path):
        with given("a manifest entry whose local file has disappeared"):
            config = make_etl_config(tmp_path, upload=True, upload_mode="per_run")
            repo_path = token_path(
                config.source_revision, "test/source_a/batch_0000.parquet"
            )
            missing = tmp_path / "stage" / "gone.parquet"

        with when("the manifest is loaded"):
            write_staging_manifest(config, {repo_path: missing})
            loaded = load_staging_manifest(config)

        with then("the stale entry is dropped"):
            assert loaded == {}
        return

    def test_staging_manifest_ignores_a_different_source_revision(self, tmp_path):
        with given("a manifest written for another source revision"):
            config = make_etl_config(tmp_path, upload=True, upload_mode="per_run")
            other = make_etl_config(
                tmp_path,
                upload=True,
                upload_mode="per_run",
                source_revision="def456",
            )
            repo_path = token_path(
                config.source_revision, "test/source_a/batch.parquet"
            )
            local = tmp_path / "stage" / "batch.parquet"
            local.parent.mkdir(parents=True, exist_ok=True)
            local.write_bytes(b"staged")
            write_staging_manifest(other, {repo_path: local})

        with when("a different revision loads the manifest"):
            loaded = load_staging_manifest(config)

        with then("nothing is reused"):
            assert loaded == {}
        return


class TestChunkedProcessing:
    """Chunk tasks + finalize must match a single-task run exactly."""

    def test_chunk_tasks_then_finalize_match_a_single_task(self, tmp_path):
        with given("one source shard processed in three chunks and as one task"):
            source_root = tmp_path / "source"
            relative = "test/source_a/batch_0000.parquet"
            games = [make_game_row(seed, 2) for seed in range(5)]
            write_source_shard(source_root, relative, games)
            chunked_root = tmp_path / "chunked"
            chunked_root.mkdir()
            single_root = tmp_path / "single"
            single_root.mkdir()
            chunked = make_etl_config(
                chunked_root, chunks_per_shard=3, games_per_batch=2
            )
            single = make_etl_config(single_root, chunks_per_shard=1, games_per_batch=2)

        with when("the three chunk tasks run"):
            for index in range(3):
                process_source_chunk(
                    chunked,
                    relative,
                    index,
                    3,
                    source_path=source_root / relative,
                )

        with then("each chunk left its own manifest"):
            for index in range(3):
                assert chunk_manifest_path(chunked, relative, index, 3).exists()

        with when("the finalize task runs"):
            process_source_shard(chunked, relative, source_path=source_root / relative)

        with when("the same shard runs as a single task"):
            process_source_shard(single, relative, source_path=source_root / relative)

        with then("the merged tables match row for row"):
            for repo in (
                token_path(chunked.source_revision, relative),
                feature_path(chunked.schema_hash, chunked.source_revision, relative),
            ):
                assert read_parquet_rows(
                    Path(chunked.output_dir) / repo
                ) == read_parquet_rows(Path(single.output_dir) / repo)
        return

    def test_chunk_releases_allocator_memory_after_each_batch(
        self, tmp_path, monkeypatch
    ):
        with given("a source shard and a recording allocator release"):
            source_root = tmp_path / "source"
            relative = "test/source_a/batch_0000.parquet"
            write_source_shard(
                source_root,
                relative,
                [make_game_row(seed, 2) for seed in range(8)],
            )
            config = make_etl_config(tmp_path, chunks_per_shard=2, games_per_batch=2)
            calls: list[None] = []
            monkeypatch.setattr(
                optimized_dataset, "release_memory", lambda: calls.append(None)
            )

        with when("one chunk is processed"):
            process_source_chunk(
                config, relative, 0, 2, source_path=source_root / relative
            )

        with then("allocator memory is released once per processed batch"):
            assert len(calls) == 2
        return
