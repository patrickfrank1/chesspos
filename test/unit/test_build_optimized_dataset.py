"""Specification for the Ray driver's planning, resume and manifest logic."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from bdd import given, then, when
from optimized_support import make_etl_config
from src.dataset.optimized_dataset import (
    MotifEtlConfig,
    feature_path,
    load_staging_manifest,
    marker_path,
    plan_shards,
    staged_output_paths,
    staging_manifest_path,
    token_path,
    write_staging_manifest,
)
from src.run.build_optimized_dataset import (
    PlanOutcome,
    WorkItem,
    config_from_dict,
    load_yaml_config,
    run_plan,
)


def complete(path: str, tree: str, config: MotifEtlConfig) -> dict:
    """Fabricate the marker payload the loader would return."""
    payload = {
        "tree": tree,
        "shard": path,
        "rows": 10,
        "positions": 100,
        "bytes": 1000,
        "sha256": "a" * 64,
        "source_revision": config.source_revision,
        "created_at": "2026-12-05T00:00:00+00:00",
        "token_layout": config.token_layout,
    }
    if tree == "features":
        payload["schema_hash"] = config.schema_hash
    return payload


class FakeHandle:
    def __init__(self, item: WorkItem) -> None:
        self.item = item
        self.attempt = 0
        return


class FakeExecutor:
    """Minimal stand-in for the Ray executor used by ``run_plan``."""

    def __init__(
        self,
        failures: dict[str, int] | None = None,
        chunk_failures: dict[tuple[str, int], int] | None = None,
    ) -> None:
        self.failures = dict(failures or {})
        self.chunk_failures = dict(chunk_failures or {})
        self.submitted: list[tuple[str, tuple[str, ...]]] = []
        self.chunk_order: list[int | None] = []
        self.pending: list[FakeHandle] = []
        self.in_flight = 0
        self.max_in_flight = 0
        return

    def submit(self, item: WorkItem):
        self.submitted.append((item.plan.path, tuple(item.trees)))
        self.chunk_order.append(item.chunk_index)
        handle = FakeHandle(item)
        handle.attempt = sum(1 for path, _ in self.submitted if path == item.plan.path)
        self.pending.append(handle)
        self.in_flight += 1
        self.max_in_flight = max(self.max_in_flight, self.in_flight)
        return handle

    def wait(self, handles, num_returns=1, timeout=None):
        ready = self.pending[:num_returns]
        self.pending = self.pending[num_returns:]
        return ready, list(self.pending)

    def result(self, handle):
        self.in_flight -= 1
        item = handle.item
        path = item.plan.path
        if item.chunk_index is not None:
            key = (path, item.chunk_index)
            remaining = self.chunk_failures.get(key, 0)
            if remaining > 0:
                self.chunk_failures[key] = remaining - 1
                raise RuntimeError(f"boom {path} chunk {item.chunk_index}")
            return {
                "shard": path,
                "chunk_index": item.chunk_index,
                "chunk_count": item.chunk_count,
                "rows": 10,
                "positions": 100,
            }
        remaining = self.failures.get(path, 0)
        if remaining > 0:
            self.failures[path] = remaining - 1
            raise RuntimeError(f"boom {path}")
        return {
            "shard": path,
            "rows": 10,
            "positions": 100,
            "token_bytes": 600,
            "feature_bytes": 400,
            "tokens_written": True,
            "features_written": True,
            "skipped": False,
        }


class TestConfigLoading:
    def test_yaml_values_override_defaults(self, tmp_path):
        with given("a YAML config with a subset of fields"):
            path = tmp_path / "etl.yaml"
            path.write_text(
                "splits: [test]\n"
                "games_per_batch: 10\n"
                "concurrency: 3\n"
                "upload: false\n"
                "max_positions: 500\n"
            )

        with when("the config is loaded"):
            raw = load_yaml_config(str(path))
            config = config_from_dict(raw)

        with then("the overrides are applied and defaults fill the rest"):
            assert config.games_per_batch == 10
            assert config.concurrency == 3
            assert config.upload is False
            assert config.max_positions == 500
            assert config.schema_hash
            assert config.upload_mode == "per_shard"
        return

    def test_list_fields_become_tuples(self):
        with given("a config dict with a split list"):
            data = {"splits": ["test", "train"]}

        with when("the config is built"):
            config = config_from_dict(data)

        with then("splits are immutable"):
            assert config.splits == ("test", "train")
            assert isinstance(config.splits, tuple)
        return

    def test_unknown_fields_fail_loudly(self):
        with given("a config dict with a typo"):
            data = {"concurreny": 4}

        with when("the config is built"):
            pass

        with then("TypeError is raised"):
            with pytest.raises(TypeError):
                config_from_dict(data)
        return

    def test_shard_prefixes_select_a_year(self, tmp_path):
        with given("a config restricted to the 2023 source prefixes"):
            from src.run.build_optimized_dataset import _select_shards

            config = make_etl_config(
                tmp_path,
                splits=("train", "test"),
                shard_prefixes=(
                    "train/lichess_db_standard_rated_2023-",
                    "test/lichess_db_standard_rated_2023-",
                ),
            )
            listing = [
                ("train/lichess_db_standard_rated_2022-12/batch_0000.parquet", 1),
                ("train/lichess_db_standard_rated_2023-01/batch_0000.parquet", 1),
                ("train/lichess_db_standard_rated_2023-01/batch_0001.parquet", 1),
                ("test/lichess_db_standard_rated_2023-01/batch_0000.parquet", 1),
                ("train/lichess_elite_2019-01/batch_0000.parquet", 1),
            ]

        with when("the listing is filtered"):
            selected = _select_shards(listing, config)

        with then("only the 2023 shards remain, in input order"):
            assert selected == listing[1:4]
        return


class TestCompletedTrees:
    def test_both_markers_skip_the_shard(self, tmp_path):
        with given("a plan with both complete markers"):
            config = make_etl_config(tmp_path)
            plan = plan_shards(["test/source_a/batch_0000.parquet"], config)[0]
            markers = {
                plan.token_marker: complete(plan.path, "tokens", config),
                plan.feature_marker: complete(plan.path, "features", config),
            }

        with when("the completed trees are resolved"):
            from src.run.build_optimized_dataset import completed_trees

            trees = completed_trees(plan, markers.get, config)

        with then("no tree is pending"):
            assert trees == ()
        return

    def test_one_marker_resumes_only_the_missing_tree(self, tmp_path):
        with given("a plan with a complete token marker only"):
            config = make_etl_config(tmp_path)
            plan = plan_shards(["test/source_a/batch_0000.parquet"], config)[0]
            markers = {
                plan.token_marker: complete(plan.path, "tokens", config),
            }

        with when("the completed trees are resolved"):
            from src.run.build_optimized_dataset import completed_trees

            trees = completed_trees(plan, markers.get, config)

        with then("only features are pending"):
            assert trees == ("features",)
        return

    def test_wrong_schema_hash_is_not_trusted(self, tmp_path):
        with given("a feature marker from a different motif schema"):
            config = make_etl_config(tmp_path)
            plan = plan_shards(["test/source_a/batch_0000.parquet"], config)[0]
            stale = complete(plan.path, "features", config)
            stale["schema_hash"] = "deadbeef"
            markers = {
                plan.token_marker: complete(plan.path, "tokens", config),
                plan.feature_marker: stale,
            }

        with when("the completed trees are resolved"):
            from src.run.build_optimized_dataset import completed_trees

            trees = completed_trees(plan, markers.get, config)

        with then("the stale feature tree is rebuilt"):
            assert trees == ("features",)
        return

    def test_partial_pilot_markers_do_not_block_a_full_run(self, tmp_path):
        with given("markers produced by a capped pilot run"):
            config = make_etl_config(tmp_path)
            plan = plan_shards(["test/source_a/batch_0000.parquet"], config)[0]
            token = complete(plan.path, "tokens", config)
            feature = complete(plan.path, "features", config)
            token["max_positions"] = 100_000
            feature["max_positions"] = 100_000
            markers = {
                plan.token_marker: token,
                plan.feature_marker: feature,
            }
            from src.run.build_optimized_dataset import completed_trees

        with when("a full (uncapped) run resolves the completed trees"):
            full = completed_trees(plan, markers.get, config)

        with then("the partial markers are rebuilt"):
            assert full == ("tokens", "features")

        with when("the same capped pilot resolves its own markers"):
            pilot_config = make_etl_config(tmp_path, max_positions=100_000)
            reused = completed_trees(plan, markers.get, pilot_config)

        with then("the pilot can still resume"):
            assert reused == ()
        return

    def test_wrong_token_layout_is_not_trusted(self, tmp_path):
        with given("a token marker from a different layout"):
            config = make_etl_config(tmp_path)
            plan = plan_shards(["test/source_a/batch_0000.parquet"], config)[0]
            stale = complete(plan.path, "tokens", config)
            stale["token_layout"] = "uint8_segments_v1"
            markers = {
                plan.token_marker: stale,
                plan.feature_marker: complete(plan.path, "features", config),
            }

        with when("the completed trees are resolved"):
            from src.run.build_optimized_dataset import completed_trees

            trees = completed_trees(plan, markers.get, config)

        with then("the stale token tree is rebuilt"):
            assert trees == ("tokens",)
        return


class TestRunPlan:
    def test_completed_shards_are_skipped(self, tmp_path):
        with given("two plans where one has both markers"):
            config = make_etl_config(tmp_path)
            plans = plan_shards(
                [
                    "test/source_a/batch_0000.parquet",
                    "test/source_a/batch_0001.parquet",
                ],
                config,
            )
            executor = FakeExecutor()
            markers = {
                plans[0].token_marker: complete(plans[0].path, "tokens", config),
                plans[0].feature_marker: complete(plans[0].path, "features", config),
            }

        with when("the plan is run"):
            outcome = run_plan(
                plans,
                executor=executor,
                marker_loader=markers.get,
                config=config,
            )

        with then("only the incomplete shard is submitted"):
            assert isinstance(outcome, PlanOutcome)
            assert outcome.skipped == [plans[0].path]
            assert [result["shard"] for result in outcome.processed] == [plans[1].path]
            assert executor.submitted == [(plans[1].path, ("tokens", "features"))]
        return

    def test_missing_tree_is_resumed(self, tmp_path):
        with given("a shard with only its token marker"):
            config = make_etl_config(tmp_path)
            plan = plan_shards(["test/source_a/batch_0000.parquet"], config)[0]
            executor = FakeExecutor()
            markers = {
                plan.token_marker: complete(plan.path, "tokens", config),
            }

        with when("the plan is run"):
            run_plan(
                [plan],
                executor=executor,
                marker_loader=markers.get,
                config=config,
            )

        with then("the task is submitted for the feature tree only"):
            assert executor.submitted == [(plan.path, ("features",))]
        return

    def test_failed_shards_are_retried_then_reported(self, tmp_path):
        with given("a shard that always fails and one that succeeds"):
            config = make_etl_config(tmp_path, max_retries=2)
            plans = plan_shards(
                [
                    "test/source_a/batch_0000.parquet",
                    "test/source_a/batch_0001.parquet",
                ],
                config,
            )
            failing = plans[0].path
            executor = FakeExecutor(failures={failing: 99})

        with when("the plan is run"):
            outcome = run_plan(
                plans,
                executor=executor,
                marker_loader=lambda path: None,
                config=config,
            )

        with then("the failing shard is attempted max_retries+1 times"):
            attempts = [path for path, _ in executor.submitted if path == failing]
            assert len(attempts) == 3
            assert failing in outcome.failed
            assert [result["shard"] for result in outcome.processed] == [plans[1].path]
        return

    def test_transient_failure_recovers(self, tmp_path):
        with given("a shard that fails once"):
            config = make_etl_config(tmp_path, max_retries=2)
            plan = plan_shards(["test/source_a/batch_0000.parquet"], config)[0]
            executor = FakeExecutor(failures={plan.path: 1})

        with when("the plan is run"):
            outcome = run_plan(
                [plan],
                executor=executor,
                marker_loader=lambda path: None,
                config=config,
            )

        with then("the retry succeeds and nothing is reported failed"):
            assert outcome.failed == {}
            assert [result["shard"] for result in outcome.processed] == [plan.path]
            assert len(executor.submitted) == 2
        return

    def test_in_flight_window_is_bounded(self, tmp_path):
        with given("many shards and a concurrency of two"):
            config = make_etl_config(tmp_path, concurrency=2, max_retries=0)
            plans = plan_shards(
                [f"test/source_a/batch_{index:04d}.parquet" for index in range(6)],
                config,
            )
            executor = FakeExecutor()

        with when("the plan is run"):
            outcome = run_plan(
                plans,
                executor=executor,
                marker_loader=lambda path: None,
                config=config,
            )

        with then("no more than two tasks are ever in flight"):
            assert executor.max_in_flight <= 2
            assert len(outcome.processed) == 6
        return

    def test_manifest_is_written_after_each_result(self, tmp_path):
        with given("a plan that processes two shards"):
            config = make_etl_config(tmp_path)
            plans = plan_shards(
                [
                    "test/source_a/batch_0000.parquet",
                    "test/source_a/batch_0001.parquet",
                ],
                config,
            )
            executor = FakeExecutor()

        with when("the plan is run"):
            run_plan(
                plans,
                executor=executor,
                marker_loader=lambda path: None,
                config=config,
            )
            manifest = json.loads(Path(config.manifest_path).read_text())

        with then("the manifest pins revisions and records every shard"):
            assert manifest["source_revision"] == config.source_revision
            assert manifest["schema_hash"] == config.schema_hash
            assert set(manifest["shards"]) == {plan.path for plan in plans}
            for entry in manifest["shards"].values():
                assert entry["status"] == "complete"
                assert entry["rows"] == 10
                assert entry["positions"] == 100
        return

    def test_failure_is_recorded_in_the_manifest(self, tmp_path):
        with given("a plan with a permanently failing shard"):
            config = make_etl_config(tmp_path, max_retries=0)
            plan = plan_shards(["test/source_a/batch_0000.parquet"], config)[0]
            executor = FakeExecutor(failures={plan.path: 99})

        with when("the plan is run"):
            run_plan(
                [plan],
                executor=executor,
                marker_loader=lambda path: None,
                config=config,
            )
            manifest = json.loads(Path(config.manifest_path).read_text())

        with then("the manifest marks the shard failed"):
            assert manifest["shards"][plan.path]["status"] == "failed"
        return


class TestPerRunCommit:
    """Opt-in one-commit-per-run uploads (rare, one-off recoveries)."""

    def expected_repo_paths(self, config: MotifEtlConfig, plans) -> set[str]:
        paths: set[str] = set()
        for plan in plans:
            token = token_path(config.source_revision, plan.path)
            feature = feature_path(
                config.schema_hash, config.source_revision, plan.path
            )
            paths.update({token, marker_path(token), feature, marker_path(feature)})
        return paths

    def test_all_shards_are_committed_once(self, tmp_path):
        with given("two shards and an opt-in per-run uploading config"):
            config = make_etl_config(tmp_path, upload=True, upload_mode="per_run")
            plans = plan_shards(
                [
                    "test/source_a/batch_0000.parquet",
                    "test/source_a/batch_0001.parquet",
                ],
                config,
            )
            executor = FakeExecutor()
            commits: list[list[tuple[Path, str]]] = []

            def commit(cfg, items):
                commits.append(list(items))
                return

        with when("the plan is run"):
            outcome = run_plan(
                plans,
                executor=executor,
                marker_loader=lambda path: None,
                config=config,
                commit_files=commit,
            )

        with then("one commit carries every shard's parquet and marker"):
            assert outcome.upload_error is None
            assert len(commits) == 1
            assert {path for _, path in commits[0]} == self.expected_repo_paths(
                config, plans
            )
            assert len(commits[0]) == 8
        return

    def test_commit_failure_is_reported_and_keeps_results(self, tmp_path):
        with given("a per-run config whose single commit fails"):
            config = make_etl_config(tmp_path, upload=True, upload_mode="per_run")
            plan = plan_shards(["test/source_a/batch_0000.parquet"], config)[0]
            executor = FakeExecutor()

            def commit(cfg, items):
                raise RuntimeError("429 Too Many Requests")
                return

        with when("the plan is run"):
            outcome = run_plan(
                [plan],
                executor=executor,
                marker_loader=lambda path: None,
                config=config,
                commit_files=commit,
            )

        with then("the shard result survives and the upload error is recorded"):
            assert [result["shard"] for result in outcome.processed] == [plan.path]
            assert outcome.upload_error is not None
            assert "429" in outcome.upload_error
        return

    def test_per_shard_mode_does_not_use_the_run_commit(self, tmp_path):
        with given("an uploading config using the default per-shard mode"):
            config = make_etl_config(tmp_path, upload=True)
            plan = plan_shards(["test/source_a/batch_0000.parquet"], config)[0]
            executor = FakeExecutor()
            commits: list[object] = []

        with when("the plan is run"):
            run_plan(
                [plan],
                executor=executor,
                marker_loader=lambda path: None,
                config=config,
                commit_files=lambda cfg, items: commits.append(items),
            )

        with then("the batch commit is never invoked"):
            assert commits == []
        return

    def test_staged_files_are_removed_after_a_successful_commit(self, tmp_path):
        with given("staged parquet and marker files written to disk"):
            from src.dataset.optimized_dataset import staged_output_paths

            config = make_etl_config(tmp_path, upload=True, upload_mode="per_run")
            plan = plan_shards(["test/source_a/batch_0000.parquet"], config)[0]
            executor = FakeExecutor()
            staged = staged_output_paths(config, plan.path, ("tokens", "features"))
            for local, _ in staged:
                local.parent.mkdir(parents=True, exist_ok=True)
                local.write_bytes(b"staged")

        with when("the plan is run and the single commit succeeds"):
            run_plan(
                [plan],
                executor=executor,
                marker_loader=lambda path: None,
                config=config,
                commit_files=lambda cfg, items: None,
            )

        with then("the staged files are cleaned up"):
            assert all(not local.exists() for local, _ in staged)
        return


def repo_paths_for(config: MotifEtlConfig, plans) -> set[str]:
    paths: set[str] = set()
    for plan in plans:
        token = token_path(config.source_revision, plan.path)
        feature = feature_path(config.schema_hash, config.source_revision, plan.path)
        paths.update({token, marker_path(token), feature, marker_path(feature)})
    return paths


class TestPerRunRecovery:
    """A failed commit must not discard staged extraction work."""

    def stage_shard(self, config, plan, trees=("tokens", "features")):
        staged = staged_output_paths(config, plan.path, trees)
        for local, repo_path in staged:
            local.parent.mkdir(parents=True, exist_ok=True)
            if repo_path.endswith(".complete.json"):
                tree = "tokens" if repo_path.startswith("tokens/") else "features"
                local.write_text(json.dumps(complete(plan.path, tree, config)))
            else:
                local.write_bytes(b"staged")
        write_staging_manifest(
            config, {repo_path: local for local, repo_path in staged}
        )
        return staged

    def test_failed_commit_keeps_files_and_manifest(self, tmp_path):
        with given("a staged shard and a commit that fails"):
            config = make_etl_config(tmp_path, upload=True, upload_mode="per_run")
            plan = plan_shards(["test/source_a/batch_0000.parquet"], config)[0]
            staged = self.stage_shard(config, plan)
            executor = FakeExecutor()

            def commit(cfg, items):
                raise RuntimeError("429 Too Many Requests")
                return

        with when("the plan is run"):
            outcome = run_plan(
                [plan],
                executor=executor,
                marker_loader=lambda path: None,
                config=config,
                commit_files=commit,
            )

        with then("the staged files and manifest survive for a later retry"):
            assert outcome.upload_error is not None
            assert all(local.exists() for local, _ in staged)
            assert set(load_staging_manifest(config)) == {
                repo_path for _, repo_path in staged
            }
        return

    def test_rerun_commits_staged_shards_without_re_extracting(self, tmp_path):
        with given("one shard already staged and one still missing"):
            config = make_etl_config(tmp_path, upload=True, upload_mode="per_run")
            plans = plan_shards(
                [
                    "test/source_a/batch_0000.parquet",
                    "test/source_a/batch_0001.parquet",
                ],
                config,
            )
            staged = self.stage_shard(config, plans[0])
            executor = FakeExecutor()
            commits: list[list[tuple[Path, str]]] = []

            def commit(cfg, items):
                commits.append(list(items))
                return

        with when("the plan is run again"):
            outcome = run_plan(
                plans,
                executor=executor,
                marker_loader=lambda path: None,
                config=config,
                commit_files=commit,
            )

        with then("only the missing shard is extracted"):
            assert executor.submitted == [(plans[1].path, ("tokens", "features"))]

        with then("one commit carries the staged and new files"):
            assert outcome.upload_error is None
            assert len(commits) == 1
            assert {repo_path for _, repo_path in commits[0]} == repo_paths_for(
                config, plans
            )

        with then("the staged files and manifest are cleaned up"):
            assert all(not local.exists() for local, _ in staged)
            assert not staging_manifest_path(config).exists()
        return


class TestChunkedRunPlan:
    """One shard is split into chunk tasks followed by a finalize task."""

    def test_chunks_are_submitted_before_the_finalize(self, tmp_path):
        with given("a config that splits each shard into two chunks"):
            config = make_etl_config(tmp_path, chunks_per_shard=2)
            plan = plan_shards(["test/source_a/batch_0000.parquet"], config)[0]
            executor = FakeExecutor()

        with when("the plan is run"):
            outcome = run_plan(
                [plan],
                executor=executor,
                marker_loader=lambda path: None,
                config=config,
            )

        with then("both chunks run, then one finalize"):
            assert executor.chunk_order == [0, 1, None]
            assert [result["shard"] for result in outcome.processed] == [plan.path]
            assert outcome.failed == {}
        return

    def test_a_completed_shard_finalizes_before_later_chunks(self, tmp_path):
        with given("two chunked shards and a single worker"):
            config = make_etl_config(tmp_path, chunks_per_shard=2, concurrency=1)
            plans = plan_shards(
                [
                    "test/source_a/batch_0000.parquet",
                    "test/source_a/batch_0001.parquet",
                ],
                config,
            )
            executor = FakeExecutor()

        with when("the plans are run"):
            outcome = run_plan(
                plans,
                executor=executor,
                marker_loader=lambda path: None,
                config=config,
            )

        with then("the first shard finalizes before the second shard's chunks"):
            assert executor.chunk_order == [0, 1, None, 0, 1, None]
            assert [result["shard"] for result in outcome.processed] == [
                plan.path for plan in plans
            ]
            assert outcome.failed == {}
        return

    def test_a_permanently_failed_chunk_skips_the_finalize(self, tmp_path):
        with given("a chunk that always fails"):
            config = make_etl_config(tmp_path, chunks_per_shard=2, max_retries=0)
            plan = plan_shards(["test/source_a/batch_0000.parquet"], config)[0]
            executor = FakeExecutor(chunk_failures={(plan.path, 0): 99})

        with when("the plan is run"):
            outcome = run_plan(
                [plan],
                executor=executor,
                marker_loader=lambda path: None,
                config=config,
            )

        with then("the shard fails and no finalize is submitted"):
            assert plan.path in outcome.failed
            assert None not in executor.chunk_order
        return

    def test_completed_chunks_are_not_resubmitted(self, tmp_path):
        with given("chunk manifests for both chunks of a shard"):
            from src.dataset.optimized_dataset import chunk_manifest_path

            config = make_etl_config(tmp_path, chunks_per_shard=2)
            plan = plan_shards(["test/source_a/batch_0000.parquet"], config)[0]
            for index in range(2):
                path = chunk_manifest_path(config, plan.path, index, 2)
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_text(
                    json.dumps(
                        {
                            "chunk_index": index,
                            "chunk_count": 2,
                            "source_revision": config.source_revision,
                            "schema_hash": config.schema_hash,
                            "trees": ["tokens", "features"],
                            "parts": {},
                        }
                    )
                )
            executor = FakeExecutor()

        with when("the plan is run"):
            outcome = run_plan(
                [plan],
                executor=executor,
                marker_loader=lambda path: None,
                config=config,
            )

        with then("only the finalize task is submitted"):
            assert executor.chunk_order == [None]
            assert [result["shard"] for result in outcome.processed] == [plan.path]
        return
