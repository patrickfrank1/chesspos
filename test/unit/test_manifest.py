"""BDD tests for the build manifest and its validation gates."""

from __future__ import annotations

from typing import Any

import json

import pytest

from bdd import given, then, when
from src.search.manifest import (
    MANIFEST_VERSION,
    BuildManifest,
    ManifestMismatch,
    read_manifest,
    validate_manifest,
    write_manifest,
)


def _manifest(**overrides) -> BuildManifest:
    values: dict[str, Any] = dict(
        build_id="2026-12-09T00:00:00Z",
        batch_id=3,
        created_at="2026-12-09T00:00:00Z",
        status="committed",
        checkpoint="models/foundation_64d_allmotifs/best_step16000.pt",
        checkpoint_sha256="abc123",
        checkpoint_step=16000,
        dim=64,
        dtype="int8-affine",
        codec_version="affine-v1",
        scale_sha256="scale123",
        low_sha256="low123",
        embed_batch_size=2048,
        openings_revision="chess-openings@2024",
        book_revision="OpeningBooksECO@1",
        dedup_policy_version="v1",
        content_hash_algorithm="blake2b-128",
        source_pgns=({"path": "data/raw/a.pgn", "size": 10, "sha256": "s"},),
        games_seen=10,
        empty_games=1,
        games_accepted=8,
        duplicates_exact=0,
        duplicates_near=1,
        duplicates_ambiguous=0,
        positions=320,
        game_windows=16,
        table_versions={"positions_2020": 12, "games": 4},
        tags={"positions_2020": "batch-3", "games": "batch-3"},
        lancedb_version="0.41.0",
        manifest_version=MANIFEST_VERSION,
    )
    values.update(overrides)
    return BuildManifest(**values)


def test_manifest_roundtrips_through_json():
    with given("a complete committed manifest"):
        manifest = _manifest()

    with when("it is serialised to a dict and parsed back"):
        restored = BuildManifest.from_dict(manifest.to_dict())

    with then("every field is preserved"):
        assert restored == manifest
        assert restored.table_versions == {"positions_2020": 12, "games": 4}
        assert restored.tags["games"] == "batch-3"
        assert restored.signature_bits == 64
        assert restored.signature_threshold == 128
        assert restored.candidate_index == "ivf_pq"
        assert restored.nprobes == 20
        assert restored.rerank_candidates == 500
    return


def test_manifest_is_written_atomically_and_read_back(tmp_path):
    with given("a manifest and a target path"):
        manifest = _manifest()
        path = tmp_path / "manifest.json"

    with when("the manifest is written"):
        written = write_manifest(path, manifest)
        restored = read_manifest(path)

    with then("the file is valid JSON and no temp file is left behind"):
        assert written == path
        assert restored == manifest
        assert json.loads(path.read_text())["build_id"] == manifest.build_id
        assert not (tmp_path / "manifest.json.tmp").exists()
    return


def test_matching_manifest_passes_validation():
    with given("a manifest built with the frozen checkpoint and codec"):
        manifest = _manifest()

    with when("it is validated against the current database settings"):
        validate_manifest(
            manifest,
            checkpoint_step=16000,
            dim=64,
            dtype="int8-affine",
            codec_version="affine-v1",
            openings_revision="chess-openings@2024",
            book_revision="OpeningBooksECO@1",
        )

    with then("no error is raised"):
        pass
    return


def test_a_regressed_checkpoint_step_is_rejected():
    with given("a manifest built from the 63.6k checkpoint"):
        manifest = _manifest(checkpoint_step=63600)

    with when("it is validated against the selected step"):
        with pytest.raises(ManifestMismatch, match="checkpoint step"):
            validate_manifest(manifest, checkpoint_step=16000)

    with then("the build is refused"):
        pass
    return


def test_a_dimension_or_dtype_mismatch_is_rejected():
    with given("manifests with the wrong dimension and dtype"):
        wrong_dim = _manifest(dim=128)
        wrong_dtype = _manifest(dtype="float16")

    with when("each is validated"):
        with pytest.raises(ManifestMismatch, match="dimension"):
            validate_manifest(wrong_dim, dim=64, dtype="int8-affine")
        with pytest.raises(ManifestMismatch, match="dtype"):
            validate_manifest(wrong_dtype, dim=64, dtype="int8-affine")

    with then("neither can be mixed into the live database"):
        pass
    return


def test_a_codec_version_mismatch_is_rejected():
    with given("a manifest written with a different codec"):
        manifest = _manifest(codec_version="affine-v2")

    with when("it is validated"):
        with pytest.raises(ManifestMismatch, match="codec"):
            validate_manifest(manifest, codec_version="affine-v1")

    with then("the append is refused"):
        pass
    return


def test_candidate_index_settings_are_validated():
    with given("manifests with stale candidate-index settings"):
        stale_signature = _manifest(signature_bits=128)
        stale_pool = _manifest(rerank_candidates=2000)

    with when("they are validated against the frozen C 64-bit policy"):
        with pytest.raises(ManifestMismatch, match="signature bits"):
            validate_manifest(
                stale_signature,
                signature_bits=64,
                candidate_index="ivf_pq",
                nprobes=20,
                rerank_candidates=500,
            )
        with pytest.raises(ManifestMismatch, match="rerank candidate"):
            validate_manifest(
                stale_pool,
                signature_bits=64,
                candidate_index="ivf_pq",
                nprobes=20,
                rerank_candidates=500,
            )

    with then("the append is refused"):
        pass
    return


def test_an_openings_or_book_revision_mismatch_is_rejected():
    with given("manifests with stale opening sources"):
        stale_openings = _manifest(openings_revision="old")
        stale_book = _manifest(book_revision="old")

    with when("the revisions are validated"):
        with pytest.raises(ManifestMismatch, match="openings"):
            validate_manifest(stale_openings, openings_revision="new")
        with pytest.raises(ManifestMismatch, match="book"):
            validate_manifest(stale_book, book_revision="new")

    with then("both revisions are treated as hard boundaries"):
        pass
    return


def test_validation_reports_the_first_mismatch_clearly():
    with given("a manifest with several mismatches"):
        manifest = _manifest(checkpoint_step=1000, dim=128)

    with when("it is validated"):
        with pytest.raises(ManifestMismatch) as error:
            validate_manifest(manifest, checkpoint_step=16000, dim=64)

    with then("the message names the checkpoint step first"):
        assert "checkpoint step" in str(error.value)
    return


def test_missing_required_field_is_rejected_on_parse():
    with given("a serialised manifest without the codec version"):
        payload = _manifest().to_dict()
        del payload["codec_version"]

    with when("the payload is parsed"):
        with pytest.raises((KeyError, TypeError, ValueError)):
            BuildManifest.from_dict(payload)

    with then("the malformed manifest is rejected"):
        pass
    return


def test_batch_tag_name_is_derived_from_the_batch_id():
    with given("a batch id"):
        manifest = _manifest(batch_id=7)

    with when("the tag name is derived"):
        tag = manifest.tag_name()

    with then("it is the documented batch tag"):
        assert tag == "batch-7"
    return


def test_a_float16_manifest_can_declare_no_signature():
    with given("a float16 manifest without a binary signature"):
        manifest = _manifest(
            dtype="float16",
            codec_version="none",
            scale_sha256="",
            low_sha256="",
            signature_bits=0,
            signature_threshold=0,
            candidate_index="ivf_pq",
        )

    with when("it is serialised, parsed back and validated"):
        restored = BuildManifest.from_dict(manifest.to_dict())
        validate_manifest(
            restored,
            dtype="float16",
            signature_bits=0,
            candidate_index="ivf_pq",
            nprobes=20,
            rerank_candidates=500,
        )

    with then("the zero-signature policy is preserved"):
        assert restored.signature_bits == 0
        assert restored.signature_threshold == 0
    return


def test_an_unsupported_signature_width_is_rejected():
    with given("a manifest with a 32-bit signature"):
        values = {"signature_bits": 32}

    with when("the manifest is constructed"):
        with pytest.raises(ValueError, match="signature_bits"):
            _manifest(**values)

    with then("the invalid width is refused"):
        pass
    return
