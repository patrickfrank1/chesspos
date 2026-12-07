import math
from typing import cast

import pytest
import torch
from torch import nn
from torch.optim.lr_scheduler import LambdaLR
from torch.utils.data import DataLoader

from bdd import given, then, when
from src.dataset.token_stream import CLS, EMPTY, MASK, PIECE_BASE, SEP
from src.modeling.masking import IGNORE_INDEX
from src.modeling.shared.heads import chunked_argmax
from src.modeling.transformer import MaskedStreamTransformer
from src.training.loop import (
    NceCollapseGuard,
    apply_compile,
    effective_rank_from_hidden,
    evaluate,
    latent_swap_delta,
    limit_gpu_memory,
    lr_lambda,
    periodic_checkpoint_plan,
    reconstruction_breakdown,
    scheduler_start_epoch,
    use_fused_adamw,
)

VOCAB_SIZE = 8


class FakeModel(nn.Module):
    """Stub with an identity head so argmax predictions are hand-crafted.

    The returned loss is a sentinel: full-reconstruction evaluation must derive
    its own loss from the hidden states instead of trusting the training loss.
    """

    def __init__(self, hidden: torch.Tensor):
        super().__init__()
        self.hidden = hidden
        self.head = nn.Identity()

    def forward(
        self,
        tokens: torch.Tensor,
        segment_ids: torch.Tensor,
        padding_mask: torch.Tensor | None = None,
        targets: torch.Tensor | None = None,
        weights: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        return {"loss": torch.tensor(999.0), "hidden_states": self.hidden}


def make_batch(
    tokens: list[int],
    targets: list[int],
    padding_mask: list[bool] | None = None,
) -> dict[str, torch.Tensor]:
    """Build a collated batch for evaluation helpers."""
    token_tensor = torch.tensor([tokens], dtype=torch.long)
    target_tensor = torch.tensor([targets], dtype=torch.long)
    if padding_mask is None:
        padding_mask = [token != 0 for token in tokens]
    return {
        "tokens": token_tensor,
        "segment_ids": torch.zeros_like(token_tensor),
        "padding_mask": torch.tensor([padding_mask]),
        "targets": target_tensor,
    }


def one_hot_hidden(predictions: list[int], vocab: int = VOCAB_SIZE) -> torch.Tensor:
    """Hidden states whose identity-head logits predict ``predictions``."""
    hidden = torch.full((1, len(predictions), vocab), -10.0)
    for position, token in enumerate(predictions):
        hidden[0, position, token] = 10.0
    return hidden


def evaluate_batches(
    model: FakeModel,
    batches: list[dict[str, torch.Tensor]],
    *,
    max_batches: int,
    bf16: bool,
    full_reconstruction: bool = False,
) -> tuple[float, float]:
    """Run ``evaluate`` on the stub model over an in-memory list of batches.

    ``evaluate`` is typed for the production ``MaskedStreamTransformer`` and a
    ``DataLoader``; the test double and plain list are intentional substitutes.
    """
    return evaluate(
        cast(MaskedStreamTransformer, model),
        cast(DataLoader, batches),
        torch.device("cpu"),
        max_batches=max_batches,
        bf16=bf16,
        full_reconstruction=full_reconstruction,
    )


class TestEvaluate:
    def test_accuracy_counts_masked_positions_only(self):
        with given("two masked positions, one predicted correctly and one not"):
            hidden = one_hot_hidden([EMPTY, EMPTY, EMPTY])
            model = FakeModel(hidden)
            batch = make_batch(
                [MASK, CLS, MASK],
                [EMPTY, IGNORE_INDEX, PIECE_BASE],
            )

        with when("evaluate runs over a single batch"):
            _, accuracy = evaluate_batches(
                model,
                [batch],
                max_batches=1,
                bf16=False,
                full_reconstruction=True,
            )

        with then("accuracy counts only the masked targets"):
            assert accuracy == 0.5
        return

    def test_masked_loss_uses_the_model_reported_loss_by_default(self):
        with given("a masked-token model that reports its own loss"):
            hidden = one_hot_hidden([EMPTY, EMPTY, EMPTY])
            model = FakeModel(hidden)
            batch = make_batch(
                [MASK, CLS, MASK],
                [EMPTY, IGNORE_INDEX, PIECE_BASE],
            )

        with when("evaluate runs without full reconstruction"):
            loss, _ = evaluate_batches(model, [batch], max_batches=1, bf16=False)

        with then("the model's own masked-token loss is returned"):
            assert loss == 999.0
        return


class TestEvaluateContentLoss:
    def test_loss_excludes_structural_tokens(self):
        with given("a model that is confidently wrong on CLS and SEP"):
            hidden = one_hot_hidden([EMPTY, EMPTY, EMPTY, EMPTY])
            model = FakeModel(hidden)
            batch = make_batch(
                [MASK, CLS, SEP, EMPTY],
                [EMPTY, IGNORE_INDEX, IGNORE_INDEX, IGNORE_INDEX],
            )

        with when("evaluate computes the unweighted reconstruction loss"):
            loss, _ = evaluate_batches(
                model,
                [batch],
                max_batches=1,
                bf16=False,
                full_reconstruction=True,
            )

        with then("only the content tokens contribute to the loss"):
            assert loss < 0.01
        return

    def test_loss_is_the_mean_cross_entropy_over_content_tokens(self):
        with given("a uniform distribution over the vocabulary for one content token"):
            hidden = torch.zeros(1, 3, VOCAB_SIZE)
            model = FakeModel(hidden)
            batch = make_batch(
                [MASK, CLS, SEP],
                [EMPTY, IGNORE_INDEX, IGNORE_INDEX],
            )

        with when("evaluate computes the unweighted reconstruction loss"):
            loss, _ = evaluate_batches(
                model,
                [batch],
                max_batches=1,
                bf16=False,
                full_reconstruction=True,
            )

        with then("the loss is the cross entropy of the single content token"):
            assert loss == pytest.approx(math.log(VOCAB_SIZE), rel=1e-5)
        return


class TestApplyCompile:
    def test_disabled_returns_model_unchanged(self):
        with given("a model and compile disabled"):
            model = nn.Linear(2, 2)

        with when("compile is applied"):
            result = apply_compile(model, False)

        with then("the exact model object is returned"):
            assert result is model
        return

    def test_enabled_wraps_with_dynamic_shapes(self, monkeypatch):
        with given("a model, compile enabled, and torch.compile recorded"):
            model = nn.Linear(2, 2)
            calls: dict = {}

            def fake_compile(module, **kwargs):
                calls.update(kwargs)
                return ("compiled", module)

            monkeypatch.setattr(torch, "compile", fake_compile)

        with when("compile is applied"):
            result = apply_compile(model, True)

        with then("torch.compile wraps the model with dynamic shapes enabled"):
            assert result == ("compiled", model)
            assert calls.get("dynamic") is True
        return


class TestNceCollapseGuard:
    def test_high_initial_nce_does_not_trip_before_arming(self):
        with given("a guard that requires NCE to be healthy before it arms"):
            guard = NceCollapseGuard(threshold=1.5, patience=2, arm_below=1.0)

        with when("NCE is above threshold from initialization"):
            tripped = [guard.update(6.0) for _ in range(5)]

        with then("the guard never trips"):
            assert not any(tripped)
        return

    def test_sustained_nce_above_threshold_trips_after_patience(self):
        with given("an armed guard with patience two"):
            guard = NceCollapseGuard(threshold=1.5, patience=2, arm_below=1.0)
            guard.update(0.8)

        with when("NCE stays above threshold for two logged intervals"):
            first = guard.update(1.6)
            second = guard.update(1.6)

        with then("only the second interval trips the guard"):
            assert first is False
            assert second is True
        return

    def test_healthy_interval_resets_patience(self):
        with given("an armed guard that has seen one high-NCE interval"):
            guard = NceCollapseGuard(threshold=1.5, patience=2, arm_below=1.0)
            guard.update(0.8)
            guard.update(1.6)

        with when("a healthy interval is followed by another high interval"):
            guard.update(0.9)
            tripped = guard.update(1.6)

        with then("the high interval count restarted"):
            assert tripped is False
        return


class TestSchedulerStartEpoch:
    def test_resume_without_scheduler_state_starts_at_checkpoint_step(self):
        with given("a resume from step twenty thousand with no scheduler state"):
            start_step = 20_000
            has_scheduler_state = False

        with when("the LambdaLR start epoch is computed"):
            last_epoch = scheduler_start_epoch(start_step, has_scheduler_state)

        with then("the scheduler is initialized one step before the checkpoint"):
            assert last_epoch == 19_999
        return

    def test_resume_with_scheduler_state_uses_default(self):
        with given("a resume with saved scheduler state"):
            start_step = 20_000
            has_scheduler_state = True

        with when("the LambdaLR start epoch is computed"):
            last_epoch = scheduler_start_epoch(start_step, has_scheduler_state)

        with then("the saved scheduler state is allowed to take over"):
            assert last_epoch == -1
        return

    def test_fresh_run_uses_default(self):
        with given("a fresh run at step zero"):
            start_step = 0
            has_scheduler_state = False

        with when("the LambdaLR start epoch is computed"):
            last_epoch = scheduler_start_epoch(start_step, has_scheduler_state)

        with then("the scheduler starts normally"):
            assert last_epoch == -1
        return

    def test_scheduler_resumes_at_checkpoint_learning_rate(self):
        with given("an optimizer resuming at step twenty thousand"):
            parameter = nn.Parameter(torch.zeros(1))
            optimizer = torch.optim.AdamW([parameter], lr=2e-4)
            for group in optimizer.param_groups:
                group.setdefault("initial_lr", 2e-4)

        with when("a two-hundred-thousand-step cosine scheduler is constructed"):
            scheduler = LambdaLR(
                optimizer,
                lambda step: lr_lambda(step, 500, 200_000),
                last_epoch=scheduler_start_epoch(20_000, False),
            )
            learning_rate = scheduler.get_last_lr()[0]

        with then("the schedule continues near the peak instead of restarting warmup"):
            assert scheduler.last_epoch == 20_000
            assert 1.9e-4 < learning_rate < 2e-4
        return


class TestFusedAdamW:
    def test_disabled_without_cuda(self):
        with given("a CPU device"):
            device = torch.device("cpu")

        with when("fused AdamW support is queried"):
            fused = use_fused_adamw(device)

        with then("fused is disabled"):
            assert fused is False
        return

    def test_enabled_on_available_cuda(self, monkeypatch):
        with given("a CUDA device with CUDA reported available"):
            monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
            device = torch.device("cuda")

        with when("fused AdamW support is queried"):
            fused = use_fused_adamw(device)

        with then("fused is enabled"):
            assert fused is True
        return

    def test_disabled_when_cuda_unavailable(self, monkeypatch):
        with given("a CUDA device with CUDA reported unavailable"):
            monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
            device = torch.device("cuda")

        with when("fused AdamW support is queried"):
            fused = use_fused_adamw(device)

        with then("fused is disabled"):
            assert fused is False
        return


class TestTokenRank:
    def test_collapsed_states_have_rank_one(self):
        with given("identical token states"):
            hidden = torch.ones(64, 16)
            valid = torch.ones(64, dtype=torch.bool)

        with when("the token effective rank is computed"):
            rank = effective_rank_from_hidden(hidden, valid)

        with then("the rank is one"):
            assert rank == pytest.approx(1.0)
        return

    def test_random_states_have_a_high_rank(self):
        with given("random token states"):
            torch.manual_seed(0)
            hidden = torch.randn(512, 32)
            valid = torch.ones(512, dtype=torch.bool)

        with when("the token effective rank is computed"):
            rank = effective_rank_from_hidden(hidden, valid)

        with then("many dimensions are used"):
            assert rank > 10
        return

    def test_invalid_tokens_are_excluded(self):
        with given("random states followed by collapsed masked states"):
            torch.manual_seed(0)
            hidden = torch.cat([torch.randn(64, 16), torch.ones(64, 16)], dim=0)
            valid = torch.tensor([True] * 64 + [False] * 64)

        with when("the token effective rank is computed"):
            rank = effective_rank_from_hidden(hidden, valid)

        with then("only the valid states influence the rank"):
            assert rank > 10
        return

    def test_subsamples_to_the_token_budget(self):
        with given("more token states than the budget"):
            torch.manual_seed(0)
            hidden = torch.randn(1000, 16)
            valid = torch.ones(1000, dtype=torch.bool)

        with when("the rank is computed with a 100-token budget"):
            rank = effective_rank_from_hidden(hidden, valid, max_tokens=100)

        with then("the result is still a valid rank"):
            assert rank > 1
        return


class TestPeriodicCheckpointPlan:
    def test_eval_step_saves_before_evaluating(self):
        with given("a step where evaluation and saving are both due"):
            step = 2000
            steps = 100_000
            save_every = 2000
            eval_every = 2000

        with when("the periodic checkpoint plan is computed"):
            plan = periodic_checkpoint_plan(
                step,
                steps=steps,
                save_every=save_every,
                eval_every=eval_every,
            )

        with then("the checkpoint is saved before evaluation"):
            assert plan.save_before_eval is True
            assert plan.evaluate is True
            assert plan.save_after_eval is False
        return

    def test_eval_without_a_scheduled_save_still_saves_first(self):
        with given("an evaluation step that is not a scheduled save step"):
            step = 1000
            steps = 100_000
            save_every = 5000
            eval_every = 1000

        with when("the periodic checkpoint plan is computed"):
            plan = periodic_checkpoint_plan(
                step,
                steps=steps,
                save_every=save_every,
                eval_every=eval_every,
            )

        with then("a checkpoint is still written before evaluation"):
            assert plan.save_before_eval is True
            assert plan.evaluate is True
            assert plan.save_after_eval is False
        return

    def test_final_step_saves_again_after_evaluating(self):
        with given("the final training step, which is also an eval step"):
            step = 5000
            steps = 5000
            save_every = 2000
            eval_every = 2000

        with when("the periodic checkpoint plan is computed"):
            plan = periodic_checkpoint_plan(
                step,
                steps=steps,
                save_every=save_every,
                eval_every=eval_every,
            )

        with then("the checkpoint is refreshed with the final eval metrics"):
            assert plan.save_before_eval is True
            assert plan.evaluate is True
            assert plan.save_after_eval is True
        return

    def test_save_only_step_does_not_evaluate(self):
        with given("a scheduled save step that is not an eval step"):
            step = 4000
            steps = 100_000
            save_every = 2000
            eval_every = 3000

        with when("the periodic checkpoint plan is computed"):
            plan = periodic_checkpoint_plan(
                step,
                steps=steps,
                save_every=save_every,
                eval_every=eval_every,
            )

        with then("only the checkpoint save runs"):
            assert plan.save_before_eval is True
            assert plan.evaluate is False
            assert plan.save_after_eval is False
        return

    def test_regular_step_runs_no_periodic_work(self):
        with given("a step that is neither a save nor an eval step"):
            step = 1500
            steps = 100_000
            save_every = 2000
            eval_every = 2000

        with when("the periodic checkpoint plan is computed"):
            plan = periodic_checkpoint_plan(
                step,
                steps=steps,
                save_every=save_every,
                eval_every=eval_every,
            )

        with then("nothing periodic runs"):
            assert plan.save_before_eval is False
            assert plan.evaluate is False
            assert plan.save_after_eval is False
        return


class TestReconstructionBreakdown:
    def _batch(self, gold: list[int], logits: torch.Tensor) -> dict:
        from src.dataset.token_stream import CLS, SEP

        tokens = torch.tensor([gold], dtype=torch.long)
        tokens[0, 0] = CLS
        tokens[0, -1] = SEP
        return {
            "tokens": tokens,
            "segment_ids": torch.zeros_like(tokens),
            "padding_mask": torch.ones_like(tokens, dtype=torch.bool),
            "targets": torch.full_like(tokens, IGNORE_INDEX),
            "hidden_states": logits,
        }

    def test_unweighted_equals_weighted_for_unit_weights(self):
        from src.dataset.token_stream import (
            CLS,
            EMPTY,
            PIECE_BASE,
            SEP,
            TURN_WHITE,
            VOCAB_SIZE,
        )

        with given("a batch in which every prediction is correct"):
            gold = [CLS, EMPTY, PIECE_BASE, TURN_WHITE, SEP]
            logits = torch.full((1, 5, VOCAB_SIZE), -5.0)
            for position, token in enumerate(gold):
                logits[0, position, token] = 5.0
            model = FakeModel(logits)
            weights = torch.ones(VOCAB_SIZE)

        with when("the breakdown is computed with unit weights"):
            metrics = reconstruction_breakdown(
                model,
                [self._batch(gold, logits)],
                torch.device("cpu"),
                max_batches=1,
                bf16=False,
                token_weights=weights,
            )

        with then("the weighted and unweighted losses agree"):
            assert metrics["reconstruction_loss_unweighted"] == pytest.approx(
                metrics["reconstruction_loss_weighted"], rel=1e-6
            )
            assert metrics["reconstruction_accuracy"] == 1.0
            assert metrics["reconstruction_accuracy_calibrated"] == 1.0
            assert metrics["reconstruction_occupancy_auc"] == 1.0
        return

    def test_calibration_restores_the_prior_at_tied_logits(self):
        from src.dataset.token_stream import (
            CLS,
            EMPTY,
            PIECE_BASE,
            SEP,
            VOCAB_SIZE,
        )

        with given("a piece logit only marginally above the empty logit"):
            gold = [CLS, PIECE_BASE, SEP]
            logits = torch.full((1, 3, VOCAB_SIZE), -5.0)
            logits[0, 0, CLS] = 5.0
            logits[0, 1, PIECE_BASE] = 2.0
            logits[0, 1, EMPTY] = 1.5
            logits[0, 2, SEP] = 5.0
            model = FakeModel(logits)
            weights = torch.ones(VOCAB_SIZE)
            weights[PIECE_BASE] = 4.0

        with when("a high piece weight is applied for calibration"):
            metrics = reconstruction_breakdown(
                model,
                [self._batch(gold, logits)],
                torch.device("cpu"),
                max_batches=1,
                bf16=False,
                token_weights=weights,
            )

        with then("the raw argmax is right but the calibrated one is not"):
            assert metrics["reconstruction_accuracy"] == 1.0
            assert metrics["reconstruction_accuracy_calibrated"] == pytest.approx(2 / 3)
        return

    def test_weighted_loss_downweights_excluded_classes(self):
        from src.dataset.token_stream import (
            CLS,
            EMPTY,
            PIECE_BASE,
            SEP,
            VOCAB_SIZE,
        )

        with given("an empty token scored badly and a piece scored well"):
            gold = [CLS, EMPTY, PIECE_BASE, SEP]
            logits = torch.full((1, 4, VOCAB_SIZE), -5.0)
            logits[0, 0, CLS] = 5.0
            logits[0, 1, PIECE_BASE] = 5.0  # empty predicted as piece: high CE
            logits[0, 2, PIECE_BASE] = 5.0
            logits[0, 3, SEP] = 5.0
            model = FakeModel(logits)
            weights = torch.ones(VOCAB_SIZE)
            weights[EMPTY] = 0.0

        with when("the empty class is excluded from the weighted loss"):
            metrics = reconstruction_breakdown(
                model,
                [self._batch(gold, logits)],
                torch.device("cpu"),
                max_batches=1,
                bf16=False,
                token_weights=weights,
            )

        with then("the weighted loss is lower than the unweighted one"):
            assert (
                metrics["reconstruction_loss_weighted"]
                < metrics["reconstruction_loss_unweighted"]
            )
        return


class TestLatentSwapDelta:
    def test_a_single_window_is_its_own_swap(self):
        from src.dataset.token_stream import CLS, SEP
        from src.modeling.autoencoder.config import AttentionAutoencoderConfig
        from src.modeling.autoencoder.model import AttentionAutoencoderModel

        with given("a batch with one window"):
            model = AttentionAutoencoderModel(
                AttentionAutoencoderConfig(
                    d_model=2,
                    n_heads=1,
                    n_layers=1,
                    d_ff=4,
                    dropout=0.0,
                    max_seq_len=256,
                    max_segments=8,
                    latent_dim=4,
                    n_decoder_layers=1,
                )
            ).eval()
            tokens = torch.randint(4, 50, (1, 69))
            tokens[0, 0] = CLS
            tokens[0, -1] = SEP
            batch = {
                "tokens": tokens,
                "segment_ids": torch.zeros_like(tokens),
                "padding_mask": torch.ones_like(tokens, dtype=torch.bool),
                "targets": torch.full_like(tokens, IGNORE_INDEX),
            }

        with when("the latent swap is measured"):
            metrics = latent_swap_delta(
                model, [batch], torch.device("cpu"), max_batches=1, bf16=False
            )

        with then("the swapped loss equals the own loss"):
            assert metrics["latent_swap_delta"] == pytest.approx(0.0, abs=1e-6)
            assert metrics["latent_swap_own"] > 0.0
        return


class TestMemoryFractionGuard:
    def test_cuda_guard_caps_the_process(self, monkeypatch):
        with given("CUDA available and a spy on the allocator cap"):
            calls: list[tuple[float, int | None]] = []
            monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
            monkeypatch.setattr(
                torch.cuda,
                "set_per_process_memory_fraction",
                lambda fraction, index=None: calls.append((fraction, index)),
            )

        with when("the guard is applied to gpu 0"):
            applied = limit_gpu_memory(0.95, torch.device("cuda", 0))

        with then("the process is capped on that device"):
            assert applied is True
            assert calls == [(0.95, 0)]
        return

    def test_zero_fraction_disables_the_guard(self, monkeypatch):
        with given("CUDA available and a spy on the allocator cap"):
            calls: list[float] = []
            monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
            monkeypatch.setattr(
                torch.cuda,
                "set_per_process_memory_fraction",
                lambda fraction, index=None: calls.append(fraction),
            )

        with when("the guard is called with zero"):
            applied = limit_gpu_memory(0.0, torch.device("cuda", 0))

        with then("nothing is capped"):
            assert applied is False
            assert calls == []
        return

    def test_cpu_guard_is_a_no_op(self, monkeypatch):
        with given("a CPU device"):
            calls: list[float] = []
            monkeypatch.setattr(
                torch.cuda,
                "set_per_process_memory_fraction",
                lambda fraction, index=None: calls.append(fraction),
            )

        with when("the guard is applied"):
            applied = limit_gpu_memory(0.95, torch.device("cpu"))

        with then("no CUDA call happens"):
            assert applied is False
            assert calls == []
        return


class TestChunkedArgmax:
    def test_chunked_argmax_matches_the_one_shot_head(self):
        with given("a vocab head and random hidden states"):
            torch.manual_seed(0)
            head = nn.Linear(16, 32)
            hidden = torch.randn(100, 16)

        with when("the predictions are computed one-shot and in chunks"):
            whole = head(hidden).argmax(-1)
            pieces = chunked_argmax(head, hidden, chunks=7)

        with then("the chunked predictions are identical"):
            assert torch.equal(pieces, whole)
        return

    def test_head_never_scores_more_than_one_chunk(self):
        with given("a spy on the head's input rows"):
            head = nn.Linear(16, 32)
            hidden = torch.randn(64, 16)
            rows: list[int] = []

            def record(_module, inputs, _output):
                rows.append(inputs[0].shape[0])
                return

            handle = head.register_forward_hook(record)

        with when("argmax runs with four chunks"):
            try:
                chunked_argmax(head, hidden, chunks=4)
            finally:
                handle.remove()

        with then("every call sees at most a quarter of the rows"):
            assert len(rows) == 4
            assert sum(rows) == 64
            assert max(rows) == 16
        return

    def test_empty_input_returns_no_predictions(self):
        with given("an empty hidden tensor"):
            head = nn.Linear(16, 32)

        with when("argmax runs"):
            predictions = chunked_argmax(head, torch.zeros(0, 16))

        with then("the result is empty and typed as indices"):
            assert predictions.shape == (0,)
            assert predictions.dtype == torch.long
        return


def test_apply_compile_captures_scalar_outputs(monkeypatch):
    # Given a compile request with scalar capture disabled
    original = torch._dynamo.config.capture_scalar_outputs
    torch._dynamo.config.capture_scalar_outputs = False
    monkeypatch.setattr(torch, "compile", lambda model, dynamic: model)

    try:
        # When the model is wrapped for compilation
        apply_compile(nn.Linear(2, 2), enabled=True)

        # Then the autoencoder's .item() count stays in the graph
        with then("scalar outputs are captured instead of breaking the graph"):
            assert torch._dynamo.config.capture_scalar_outputs is True
    finally:
        torch._dynamo.config.capture_scalar_outputs = original
    return
