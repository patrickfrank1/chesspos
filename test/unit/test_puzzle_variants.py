from __future__ import annotations

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from bdd import given, then, when
from src.dataset.puzzle_variants import (
    BalancedSinglePositionPlanner,
    EpochPlan,
    PuzzleRecord,
    PuzzleVariantDataset,
    RollingVariantPlanner,
    SinglePositionPlanner,
    build_epoch_plan,
    build_single_position_plan,
    collate_variants,
    iter_variants,
    load_puzzle_records,
    pack_segments,
    split_for_puzzle,
    split_stream,
    subsample_plan,
    variant_count,
)
from src.dataset.token_stream import CLS, PAD, SEP

SEGMENT_LEN = 3


def make_record(puzzle_id: str, n_positions: int, label: int) -> PuzzleRecord:
    segments = [
        np.full(SEGMENT_LEN, 10 + index, dtype=np.int16) for index in range(n_positions)
    ]
    return PuzzleRecord(puzzle_id=puzzle_id, segments=segments, label=label)


def make_records() -> list[PuzzleRecord]:
    return [
        make_record("p0", 3, 1),
        make_record("p1", 2, 1),
        make_record("p2", 4, 1),
        make_record("n0", 1, 0),
        make_record("n1", 3, 0),
        make_record("n2", 2, 0),
        make_record("n3", 1, 0),
    ]


class TestVariantSpace:
    def test_variant_count_and_iteration_cover_every_contiguous_subsequence(self):
        with given("a puzzle with three positions"):
            n_positions = 3

        with when("the variants are enumerated"):
            variants = list(iter_variants(n_positions))

        with then("all contiguous subsequences appear exactly once"):
            assert variant_count(n_positions) == 6
            assert len(variants) == 6
            assert len(set(variants)) == 6
            assert (0, 0) in variants
            assert (0, 2) in variants
            assert (2, 2) in variants
            assert all(0 <= start <= end < n_positions for start, end in variants)
        return


class TestEpochPlan:
    def test_plan_is_balanced_unique_and_in_bounds(self):
        with given("seven records with four negatives and three positives"):
            records = make_records()

        with when("a 50/50 epoch plan is built"):
            plan = build_epoch_plan(records, positive_fraction=0.5, seed=7)

        with then("the plan uses each negative once and unique positive variants"):
            assert len(plan.label) == 8
            assert int(plan.label.sum()) == 4

            triples = set(
                zip(
                    plan.puzzle_index.tolist(),
                    plan.start.tolist(),
                    plan.end.tolist(),
                )
            )
            assert len(triples) == len(plan.label)

            for index, start, end, label in zip(
                plan.puzzle_index,
                plan.start,
                plan.end,
                plan.label,
            ):
                record = records[int(index)]
                assert record.label == int(label)
                assert 0 <= start <= end < len(record.segments)

            negative_indices = {
                index for index, record in enumerate(records) if record.label == 0
            }
            used_negatives = set(plan.puzzle_index[plan.label == 0].tolist())
            assert used_negatives == negative_indices
        return

    def test_plan_is_deterministic_for_a_seed(self):
        with given("the same records and epoch seed"):
            records = make_records()

        with when("the plan is built twice"):
            first = build_epoch_plan(records, positive_fraction=0.5, seed=11)
            second = build_epoch_plan(records, positive_fraction=0.5, seed=11)

        with then("the configurations match exactly"):
            np.testing.assert_array_equal(first.puzzle_index, second.puzzle_index)
            np.testing.assert_array_equal(first.start, second.start)
            np.testing.assert_array_equal(first.end, second.end)
            np.testing.assert_array_equal(first.label, second.label)
        return

    def test_plan_uses_a_fresh_sample_for_a_different_seed(self):
        with given("the same records and two different epoch seeds"):
            records = make_records()

        with when("the plans are built"):
            first = build_epoch_plan(records, positive_fraction=0.5, seed=1)
            second = build_epoch_plan(records, positive_fraction=0.5, seed=2)

        with then("the sampled configurations differ"):
            first_triples = set(zip(first.puzzle_index, first.start, first.end))
            second_triples = set(zip(second.puzzle_index, second.start, second.end))
            assert first_triples != second_triples
        return

    def test_invalid_positive_fraction_is_rejected(self):
        with given("an invalid positive fraction"):
            records = make_records()

        with when("the plan is built"):
            try:
                build_epoch_plan(records, positive_fraction=0.0, seed=1)
            except ValueError:
                raised = True
            else:
                raised = False

        with then("the invalid fraction is rejected"):
            assert raised
        return


class TestRollingVariantPlanner:
    def test_positive_variants_do_not_repeat_until_the_space_is_exhausted(self):
        with given("two positives with 3 and 6 variants and two negatives"):
            records = [
                make_record("p0", 2, 1),
                make_record("p1", 3, 1),
                make_record("n0", 2, 0),
                make_record("n1", 2, 0),
            ]
            planner = RollingVariantPlanner(records, positive_fraction=0.5, seed=5)
            seen: set[tuple[int, int, int]] = set()

        with when("four epochs are drawn (8 of 9 positive variants)"):
            for _ in range(4):
                plan = planner.next_epoch()
                for index, start, end, label in zip(
                    plan.puzzle_index, plan.start, plan.end, plan.label
                ):
                    if label == 1:
                        key = (int(index), int(start), int(end))
                        assert key not in seen
                        seen.add(key)

        with then("no positive configuration repeats before exhaustion"):
            assert len(seen) == 8
        return

    def test_positive_variants_repeat_only_after_exhaustion(self):
        with given("the same planner and nine total positive variants"):
            records = [
                make_record("p0", 2, 1),
                make_record("p1", 3, 1),
                make_record("n0", 2, 0),
                make_record("n1", 2, 0),
            ]
            planner = RollingVariantPlanner(records, positive_fraction=0.5, seed=5)
            seen: set[tuple[int, int, int]] = set()

        with when("five epochs are drawn (10 positive draws)"):
            for _ in range(5):
                plan = planner.next_epoch()
                for index, start, end, label in zip(
                    plan.puzzle_index, plan.start, plan.end, plan.label
                ):
                    if label == 1:
                        seen.add((int(index), int(start), int(end)))

        with then("every variant is used and the extra draw is a repeat"):
            assert len(seen) == 9
        return

    def test_negative_variants_roll_before_repeating(self):
        with given("one positive and two negatives with three variants each"):
            records = [
                make_record("p0", 2, 1),
                make_record("n0", 2, 0),
                make_record("n1", 2, 0),
            ]
            planner = RollingVariantPlanner(records, positive_fraction=0.5, seed=5)
            seen: set[tuple[int, int, int]] = set()

        with when("three epochs are drawn"):
            for _ in range(3):
                plan = planner.next_epoch()
                for index, start, end, label in zip(
                    plan.puzzle_index, plan.start, plan.end, plan.label
                ):
                    if label == 0:
                        key = (int(index), int(start), int(end))
                        assert key not in seen
                        seen.add(key)

        with then("all six negative configurations are used exactly once"):
            assert len(seen) == 6
        return

    def test_state_dict_roundtrip_continues_the_same_cycle(self):
        with given("a planner advanced by one epoch"):
            records = [
                make_record("p0", 2, 1),
                make_record("p1", 3, 1),
                make_record("n0", 2, 0),
                make_record("n1", 2, 0),
            ]
            first = RollingVariantPlanner(records, positive_fraction=0.5, seed=5)
            first.next_epoch()
            state = first.state_dict()

        with when("the state is restored into a fresh planner"):
            second = RollingVariantPlanner(records, positive_fraction=0.5, seed=5)
            second.load_state_dict(state)
            expected = first.next_epoch()
            actual = second.next_epoch()

        with then("both planners produce the same next epoch"):
            np.testing.assert_array_equal(actual.puzzle_index, expected.puzzle_index)
            np.testing.assert_array_equal(actual.start, expected.start)
            np.testing.assert_array_equal(actual.end, expected.end)
            np.testing.assert_array_equal(actual.label, expected.label)
        return


class TestPackSegments:
    def test_pack_adds_cls_and_sep_and_computes_segment_ids(self):
        with given("two position segments"):
            segments = [
                np.array([10, 11, 12], dtype=np.int16),
                np.array([13, 14, 15], dtype=np.int16),
            ]

        with when("the segments are packed"):
            tokens, segment_ids = pack_segments(segments)

        with then("the stream is CLS-prefixed and SEP-separated"):
            np.testing.assert_array_equal(
                tokens,
                np.array([CLS, 10, 11, 12, SEP, 13, 14, 15, SEP], dtype=np.int16),
            )
            np.testing.assert_array_equal(
                segment_ids,
                np.array([0, 0, 0, 0, 1, 1, 1, 1, 2], dtype=np.int64),
            )
        return


class TestSplitStream:
    def test_splits_cls_prefixed_stream_into_segments(self):
        with given("a packed stream of two segments"):
            segments = [
                np.array([10, 11, 12], dtype=np.int16),
                np.array([13, 14, 15], dtype=np.int16),
            ]
            tokens, _ = pack_segments(segments)

        with when("the stream is split"):
            decoded = split_stream(tokens)

        with then("the structural tokens are removed and segments are preserved"):
            assert len(decoded) == 2
            np.testing.assert_array_equal(decoded[0], segments[0])
            np.testing.assert_array_equal(decoded[1], segments[1])
        return

    def test_returns_no_segments_for_an_empty_stream(self):
        with given("an empty token stream"):
            tokens = np.array([], dtype=np.int16)

        with when("the stream is split"):
            decoded = split_stream(tokens)

        with then("the result is empty"):
            assert decoded == []
        return


class TestPuzzleVariantDataset:
    def test_item_is_a_contiguous_subsequence_with_the_sequence_label(self):
        with given("a positive record and a plan selecting its last two positions"):
            record = make_record("puzzle", 3, 1)
            plan = EpochPlan(
                puzzle_index=np.array([0], dtype=np.int32),
                start=np.array([1], dtype=np.int16),
                end=np.array([2], dtype=np.int16),
                label=np.array([1], dtype=np.int8),
            )
            dataset = PuzzleVariantDataset([record], plan)

        with when("the item is read"):
            item = dataset[0]

        with then("the tokens contain only the selected subsequence"):
            np.testing.assert_array_equal(
                item["tokens"],
                np.array([CLS, 11, 11, 11, SEP, 12, 12, 12, SEP], dtype=np.int16),
            )
            np.testing.assert_array_equal(
                item["segment_ids"],
                np.array([0, 0, 0, 0, 1, 1, 1, 1, 2], dtype=np.int64),
            )
            assert item["label"] == 1
            assert item["puzzle_id"] == "puzzle"
        return


class TestCollateVariants:
    def test_collate_pads_tokens_and_preserves_labels(self):
        with given("two samples with different sequence lengths"):
            batch = [
                {
                    "tokens": np.array([CLS, 1, 1, 1, SEP], dtype=np.int16),
                    "segment_ids": np.array([0, 0, 0, 0, 1], dtype=np.int64),
                    "label": 1,
                    "puzzle_id": "a",
                },
                {
                    "tokens": np.array(
                        [CLS, 2, 2, 2, SEP, 3, 3, 3, SEP], dtype=np.int16
                    ),
                    "segment_ids": np.array(
                        [0, 0, 0, 0, 1, 1, 1, 1, 2], dtype=np.int64
                    ),
                    "label": 0,
                    "puzzle_id": "b",
                },
            ]

        with when("the samples are collated"):
            collated = collate_variants(batch)

        with then("tokens are padded and labels stay aligned"):
            assert collated["tokens"].shape == (2, 9)
            assert collated["padding_mask"].tolist() == [
                [True, True, True, True, True, False, False, False, False],
                [True, True, True, True, True, True, True, True, True],
            ]
            assert collated["tokens"][0, 5].item() == PAD
            assert collated["labels"].tolist() == [1.0, 0.0]
            assert collated["puzzle_ids"] == ["a", "b"]
        return


class TestSplit:
    def test_split_is_deterministic(self):
        with given("the same puzzle id"):
            puzzle_id = "abc123"

        with when("the split is computed twice"):
            first = split_for_puzzle(puzzle_id, val_ratio=0.1)
            second = split_for_puzzle(puzzle_id, val_ratio=0.1)

        with then("the split is stable"):
            assert first == second
        return

    def test_split_ratio_is_close_to_the_requested_fraction(self):
        with given("many puzzle ids and a 20% validation ratio"):
            ids = [f"puzzle-{index}" for index in range(20_000)]

        with when("the splits are computed"):
            splits = [split_for_puzzle(puzzle_id, val_ratio=0.2) for puzzle_id in ids]

        with then("roughly 20% land in validation"):
            ratio = splits.count("val") / len(splits)
            assert 0.18 < ratio < 0.22
        return


class TestSinglePositionPlan:
    def test_validation_plan_uses_one_position_per_puzzle(self):
        with given("records with different sequence lengths"):
            records = make_records()

        with when("the single-position validation plan is built"):
            plan = build_single_position_plan(records, position_index=0)

        with then("every usable puzzle contributes exactly one sample"):
            assert len(plan) == len(records)
            assert np.all(plan.start == 0)
            assert np.all(plan.end == 0)
            assert list(plan.puzzle_index) == list(range(len(records)))
            assert list(plan.label) == [record.label for record in records]
        return

    def test_validation_plan_skips_puzzles_shorter_than_the_index(self):
        with given("records whose first two puzzles have at most two positions"):
            records = make_records()

        with when("the plan asks for the third position"):
            plan = build_single_position_plan(records, position_index=2)

        with then("only puzzles with at least three positions are kept"):
            kept = {records[int(index)].puzzle_id for index in plan.puzzle_index}
            assert kept == {"p0", "p2", "n1"}
            assert np.all(plan.start == 2)
        return

    def test_planner_balances_and_uses_each_negative_once(self):
        with given("three positives and four negatives"):
            records = make_records()
            planner = SinglePositionPlanner(records, position_index=0, seed=17)

        with when("one epoch plan is built"):
            plan = planner.next_epoch()

        with then("classes are balanced and no negative repeats"):
            assert int(plan.label.sum()) == len(plan) - int(plan.label.sum())
            negatives = plan.puzzle_index[plan.label == 0]
            assert sorted(negatives.tolist()) == [3, 4, 5, 6]
            positives = set(plan.puzzle_index[plan.label == 1].tolist())
            assert positives <= {0, 1, 2}
            assert np.all(plan.start == 0) and np.all(plan.end == 0)
        return

    def test_planner_is_deterministic_and_advances_its_state(self):
        with given("two planners with the same seed"):
            records = make_records()
            first = SinglePositionPlanner(records, seed=17)
            second = SinglePositionPlanner(records, seed=17)

        with when("the first planner runs two epochs and the second resumes it"):
            plan_a1 = first.next_epoch()
            plan_a2 = first.next_epoch()
            state = first.state_dict()
            second.load_state_dict({"epoch": 1})
            plan_b2 = second.next_epoch()

        with then("epochs differ but a restored planner reproduces the next one"):
            assert not np.array_equal(plan_a1.puzzle_index, plan_a2.puzzle_index)
            assert np.array_equal(plan_a2.puzzle_index, plan_b2.puzzle_index)
            assert state == {"epoch": 2}
        return

    def test_planner_rejects_a_missing_class_or_bad_index(self):
        with given("records without positives"):
            records = [make_record("n0", 2, 0), make_record("n1", 2, 0)]

        with when("a planner is requested"):
            errors = []
            try:
                SinglePositionPlanner(records, position_index=0)
            except ValueError as error:
                errors.append(error)
            try:
                SinglePositionPlanner(make_records(), position_index=-1)
            except ValueError as error:
                errors.append(error)

        with then("both invalid configurations raise"):
            assert len(errors) == 2
        return

    def test_dataset_item_packs_the_requested_single_position(self):
        with given("a plan over the second position of a three-position puzzle"):
            records = make_records()
            plan = build_single_position_plan(records, position_index=1)
            dataset = PuzzleVariantDataset(records, plan)

        with when("one sample is built"):
            sample = dataset[0]
            expected = pack_segments([records[0].segments[1]])

        with then("the row contains that position alone"):
            assert np.array_equal(sample["tokens"], expected[0])
            assert sample["label"] == records[0].label
            assert sample["tokens"][0] == CLS
            assert sample["tokens"][-1] == SEP
        return


class TestBalancedSinglePositionPlanner:
    def test_uses_every_positive_once_and_draws_an_equal_number_of_negatives(self):
        with given("three positives and four negatives"):
            records = make_records()
            planner = BalancedSinglePositionPlanner(records, position_index=0, seed=17)

        with when("one epoch plan is built"):
            plan = planner.next_epoch()

        with then("all positives appear once and the classes are balanced"):
            positives = sorted(plan.puzzle_index[plan.label == 1].tolist())
            negatives = plan.puzzle_index[plan.label == 0].tolist()
            assert positives == [0, 1, 2]
            assert len(negatives) == 3
            assert len(set(negatives)) == 3
            assert set(negatives) <= {3, 4, 5, 6}
            assert np.all(plan.start == 0) and np.all(plan.end == 0)
        return

    def test_rolls_negatives_without_repeating_until_the_pool_is_exhausted(self):
        with given("two positives and eight negatives"):
            records = [make_record(f"p{index}", 1, 1) for index in range(2)] + [
                make_record(f"n{index}", 1, 0) for index in range(8)
            ]
            planner = BalancedSinglePositionPlanner(records, seed=17)

        with when("four epochs are planned"):
            negative_seen = []
            positive_seen = []
            for _ in range(4):
                plan = planner.next_epoch()
                positive_seen.append(
                    sorted(plan.puzzle_index[plan.label == 1].tolist())
                )
                negative_seen.extend(plan.puzzle_index[plan.label == 0].tolist())

        with then("each positive appears every epoch and all negatives are used once"):
            assert positive_seen == [[0, 1]] * 4
            assert sorted(negative_seen) == list(range(2, 10))
        return

    def test_repeats_negatives_when_positives_outnumber_them(self):
        with given("four positives and two negatives"):
            records = [make_record(f"p{index}", 1, 1) for index in range(4)] + [
                make_record(f"n{index}", 1, 0) for index in range(2)
            ]
            planner = BalancedSinglePositionPlanner(records, seed=17)

        with when("one epoch plan is built"):
            plan = planner.next_epoch()

        with then("the plan is balanced and every negative is still used"):
            assert int(plan.label.sum()) == 4
            negatives = plan.puzzle_index[plan.label == 0].tolist()
            assert len(negatives) == 4
            assert set(negatives) == {4, 5}
        return

    def test_is_deterministic_and_resumes_from_its_state(self):
        with given("two planners with the same seed"):
            records = make_records()
            first = BalancedSinglePositionPlanner(records, seed=17)
            second = BalancedSinglePositionPlanner(records, seed=17)

        with when("the first planner saves state and advances, the second resumes"):
            first.next_epoch()
            state = first.state_dict()
            expected = first.next_epoch()
            second.load_state_dict(state)
            restored = second.next_epoch()

        with then("the restored planner reproduces the next epoch"):
            assert np.array_equal(expected.puzzle_index, restored.puzzle_index)
            assert np.array_equal(expected.label, restored.label)
            assert state["epoch"] == 1
        return

    def test_skips_puzzles_shorter_than_the_requested_position(self):
        with given("records whose first two positives have one position"):
            records = [
                make_record("short", 1, 1),
                make_record("long", 3, 1),
                make_record("neg", 3, 0),
            ]
            planner = BalancedSinglePositionPlanner(records, position_index=2, seed=17)

        with when("one epoch plan is built"):
            plan = planner.next_epoch()

        with then("only the long positive is usable"):
            assert list(plan.puzzle_index[plan.label == 1]) == [1]
            assert np.all(plan.start == 2)
        return

    def test_rejects_missing_class_or_bad_index(self):
        with given("records without positives and a negative position index"):
            records = [make_record("n0", 2, 0), make_record("n1", 2, 0)]

        with when("a planner is requested"):
            errors = []
            try:
                BalancedSinglePositionPlanner(records, position_index=0)
            except ValueError as error:
                errors.append(error)
            try:
                BalancedSinglePositionPlanner(make_records(), position_index=-1)
            except ValueError as error:
                errors.append(error)

        with then("both invalid configurations raise"):
            assert len(errors) == 2
        return


class TestSubsamplePlan:
    def test_keeps_the_class_ratio_and_is_deterministic(self):
        with given("a balanced plan over one hundred puzzles"):
            records = [make_record(f"p{index}", 1, 1) for index in range(50)] + [
                make_record(f"n{index}", 1, 0) for index in range(50)
            ]
            plan = build_epoch_plan(records, positive_fraction=0.5, seed=3)

        with when("a twenty-sample stratified subset is drawn twice"):
            first = subsample_plan(plan, limit=20, seed=17)
            second = subsample_plan(plan, limit=20, seed=17)

        with then("the subset is balanced, in bounds and reproducible"):
            assert len(first) == 20
            assert 8 <= int(first.label.sum()) <= 12
            assert np.array_equal(first.puzzle_index, second.puzzle_index)
            assert np.all(first.puzzle_index >= 0)
            assert np.all(first.puzzle_index < len(records))
        return

    def test_returns_the_original_plan_when_the_limit_is_large(self):
        with given("a small plan and a limit above its size"):
            records = make_records()
            plan = build_epoch_plan(records, seed=3)

        with when("the plan is subsampled"):
            result = subsample_plan(plan, limit=len(plan) + 10, seed=17)

        with then("the original plan is returned unchanged"):
            assert result is plan
        return


class TestRestrictedRecordLoading:
    def test_restrict_theme_keeps_only_parent_positive_rows(self, tmp_path):
        with given("a tiny shard with mate and smotheredMate labels"):
            segment = np.array([10, 11, 12], dtype=np.int16)
            packed = pack_segments([segment])[0].tolist()
            table = pa.table(
                {
                    "puzzle_id": pa.array(["m1", "m2", "n1"], type=pa.string()),
                    "packed": pa.array([packed] * 3, type=pa.list_(pa.int16())),
                    "mate": pa.array([1, 1, 0], type=pa.int8()),
                    "smotheredMate": pa.array([1, 0, 0], type=pa.int8()),
                }
            )
            pq.write_table(table, tmp_path / "part.parquet")

        with when("the child records are loaded with the mate restriction"):
            records = load_puzzle_records(
                tmp_path, "smotheredMate", restrict_theme="mate"
            )

        with then("only mate puzzles remain and the child label is preserved"):
            assert [record.puzzle_id for record in records] == ["m1", "m2"]
            assert [record.label for record in records] == [1, 0]
        return
