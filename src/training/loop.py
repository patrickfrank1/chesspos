"""Shared building blocks for the masked transformer training loop.

Both the standalone training script (``src/run/train_masked_transformer.py``)
and the Ray Train loop (``src/training/ray_train.py``) use these helpers so
the two entry points train identical models with identical evaluation.
"""

from __future__ import annotations

import json
import math
import os
import subprocess
from dataclasses import asdict
from pathlib import Path
from typing import NamedTuple, cast

import torch
from torch import nn
from torch.utils.data import DataLoader

from src.dataset.token_stream import CLS, MASK, PAD, SEP
from src.evaluation.retrieval import effective_rank
from src.modeling.factory import ModelConfig
from src.modeling.interfaces import TrainableModel
from src.modeling.masking import IGNORE_INDEX
from src.training.window_dataset import move_batch_to_device


def use_fused_adamw(device: torch.device) -> bool:
    """Whether the fused CUDA AdamW kernel can be used on ``device``."""
    return device.type == "cuda" and torch.cuda.is_available()


def apply_compile(model: torch.nn.Module, enabled: bool) -> torch.nn.Module:
    """Wrap ``model`` with torch.compile when enabled.

    ``dynamic=True`` lets the varlen valid-token count vary across batches
    without triggering a recompilation for every new shape.
    ``capture_scalar_outputs`` keeps the autoencoder's ``n_supervised``
    ``.item()`` inside the graph; without it Dynamo breaks the graph and
    synchronizes with the host on every forward.
    """
    if not enabled:
        return model
    torch._dynamo.config.capture_scalar_outputs = True
    # torch.compile returns an OptimizedModule; the stubs only model a Callable.
    return cast(nn.Module, torch.compile(model, dynamic=True))


def limit_gpu_memory(fraction: float, device: torch.device) -> bool:
    """Cap this process's share of ``device`` so an OOM raises instead of
    taking the machine down with it.

    ``fraction <= 0`` disables the cap, and non-CUDA devices are untouched.
    Returns whether the cap was applied.
    """
    if fraction <= 0 or device.type != "cuda" or not torch.cuda.is_available():
        return False
    torch.cuda.set_per_process_memory_fraction(fraction, device.index)
    return True


def make_logger(path: str | None):
    file = open(path, "a", encoding="utf-8") if path else None

    def log(message: str) -> None:
        print(message, flush=True)
        if file is not None:
            file.write(f"{message}\n")
            file.flush()
        return

    return log


def rss_gigabytes() -> float:
    """Return this process's resident set size in GiB."""
    try:
        with open("/proc/self/status", encoding="utf-8") as status:
            for line in status:
                if line.startswith("VmRSS:"):
                    return int(line.split()[1]) / 1024**2
    except OSError:
        pass
    import resource

    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024**2


def cpu_load_average() -> float:
    """Return the one-minute load average, or 0.0 when unavailable."""
    try:
        return os.getloadavg()[0]
    except (AttributeError, OSError):
        return 0.0


def _nvidia_smi_utilization() -> float | None:
    """Read GPU utilization via the nvidia-smi CLI (fallback for missing pynvml)."""
    try:
        result = subprocess.run(
            [
                "nvidia-smi",
                "--query-gpu=utilization.gpu",
                "--format=csv,noheader,nounits",
            ],
            capture_output=True,
            text=True,
            timeout=5,
            check=True,
        )
        return float(result.stdout.strip().splitlines()[0])
    except Exception:
        return None


def gpu_snapshot() -> dict[str, float] | None:
    """Return VRAM usage and GPU utilization, or None without CUDA."""
    if not torch.cuda.is_available():
        return None
    free, total = torch.cuda.mem_get_info()
    snapshot = {
        "vram_alloc_gb": torch.cuda.memory_allocated() / 1024**3,
        "vram_used_gb": (total - free) / 1024**3,
        "vram_total_gb": total / 1024**3,
    }
    try:
        snapshot["gpu_util_pct"] = float(torch.cuda.utilization())
    except Exception:
        util = _nvidia_smi_utilization()
        if util is not None:
            snapshot["gpu_util_pct"] = util
    return snapshot


def system_snapshot() -> dict[str, float]:
    """Collect CPU-side and (when present) GPU-side resource metrics."""
    snapshot: dict[str, float] = {
        "rss_gb": rss_gigabytes(),
        "cpu_load": cpu_load_average(),
        "n_cpus": float(os.cpu_count() or 1),
    }
    gpu = gpu_snapshot()
    if gpu is not None:
        snapshot.update(gpu)
    return snapshot


def format_system_snapshot(snapshot: dict[str, float]) -> str:
    return " ".join(f"{key}={value:.2f}" for key, value in snapshot.items())


def get_git_commit() -> str | None:
    """Return the current git commit, or None outside a git repo."""
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "HEAD"],
            stderr=subprocess.DEVNULL,
            text=True,
        ).strip()
    except Exception:
        return None


def lr_lambda(step: int, warmup: int, total: int):
    if step < warmup:
        return step / max(1, warmup)
    progress = (step - warmup) / max(1, total - warmup)
    return 0.5 * (1.0 + math.cos(math.pi * min(progress, 1.0)))


def scheduler_start_epoch(start_step: int, has_scheduler_state: bool) -> int:
    """Return the LambdaLR ``last_epoch`` argument for a resumed run.

    LambdaLR increments ``last_epoch`` once during construction, so a resume
    without scheduler state must start one step early to evaluate the schedule
    at ``start_step``.
    """
    if start_step > 0 and not has_scheduler_state:
        return start_step - 1
    return -1


class NceCollapseGuard:
    """Detect a sustained NCE increase after NCE has been healthy.

    The guard only arms once NCE falls below ``arm_below``. Early training has
    high NCE by construction, so this prevents false trips during warmup.
    """

    def __init__(
        self,
        *,
        threshold: float,
        patience: int = 2,
        arm_below: float = 1.0,
    ) -> None:
        if patience < 1:
            raise ValueError("patience must be at least 1")
        if arm_below >= threshold:
            raise ValueError("arm_below must be less than threshold")
        self.threshold = threshold
        self.patience = patience
        self.arm_below = arm_below
        self.armed = False
        self.bad_intervals = 0
        self.tripped = False

    def update(self, nce_loss: float) -> bool:
        if self.tripped:
            return True
        if not self.armed:
            if nce_loss < self.arm_below:
                self.armed = True
            return False
        if nce_loss > self.threshold:
            self.bad_intervals += 1
        else:
            self.bad_intervals = 0
        if self.bad_intervals >= self.patience:
            self.tripped = True
        return self.tripped


class PeriodicCheckpointPlan(NamedTuple):
    """Which periodic checkpoint/evaluation hooks run at a training step."""

    save_before_eval: bool
    evaluate: bool
    save_after_eval: bool


def periodic_checkpoint_plan(
    step: int,
    *,
    steps: int,
    save_every: int,
    eval_every: int,
) -> PeriodicCheckpointPlan:
    """Decide which periodic hooks run at ``step``.

    A resumable checkpoint is written before evaluation so an evaluation
    failure cannot discard the step that just finished. At the final step the
    checkpoint is saved again after evaluation so it carries the final
    evaluation metrics.
    """
    evaluate = step % eval_every == 0 or step == steps
    save = step % save_every == 0 or step == steps
    return PeriodicCheckpointPlan(
        save_before_eval=save or evaluate,
        evaluate=evaluate,
        save_after_eval=evaluate and step == steps,
    )


def save_checkpoint(
    path: Path,
    model: nn.Module,
    model_config: ModelConfig,
    step: int,
    extra: dict,
) -> None:
    checkpoint = {
        "step": step,
        "model_state": model.state_dict(),
        "model_config": asdict(model_config),
        **extra,
    }
    tmp = path.with_suffix(".pt.tmp")
    torch.save(checkpoint, tmp)
    tmp.replace(path)
    return


def content_token_mask(gold: torch.Tensor, valid: torch.Tensor) -> torch.Tensor:
    """Select board/state tokens, excluding PAD, CLS and SEP.

    The evaluation loss must match the information the objective can act on.
    ``CLS`` and ``SEP`` are structural and either carry zero training weight
    (``balanced-v1``) or are trivial for the model; including them inflates the
    reported loss with tokens that are not reconstruction targets.
    """
    return valid & gold.ne(PAD) & gold.ne(CLS) & gold.ne(SEP)


@torch.no_grad()
def evaluate(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
    max_batches: int,
    bf16: bool,
    full_reconstruction: bool = False,
) -> tuple[float, float]:
    """Return validation loss and masked-token accuracy.

    ``full_reconstruction`` selects the autoencoder objective: an unweighted
    cross entropy over every content token (board and state), excluding the
    structural ``CLS``/``SEP`` tokens. Without it the model's own masked-token
    loss is used, which is the transformer objective.
    """
    model.eval()
    loss_total = 0.0
    loss_count = 0
    loss_tokens = 0
    correct = 0
    total = 0
    for i, batch in enumerate(loader):
        if i >= max_batches:
            break
        batch = move_batch_to_device(batch, device)
        with torch.autocast(
            device_type=device.type, dtype=torch.bfloat16, enabled=bf16
        ):
            if full_reconstruction:
                output = model(
                    batch["tokens"],
                    batch["segment_ids"],
                    padding_mask=batch["padding_mask"],
                )
            else:
                output = model(
                    batch["tokens"],
                    batch["segment_ids"],
                    padding_mask=batch["padding_mask"],
                    targets=batch["targets"],
                )
        gold = torch.where(
            batch["targets"].ne(IGNORE_INDEX), batch["targets"], batch["tokens"]
        )
        content = content_token_mask(gold, batch["padding_mask"].bool())
        masked = batch["targets"].ne(IGNORE_INDEX) & content
        if full_reconstruction:
            logits = output.get("logits")
            if logits is None:
                logits = cast(TrainableModel, model).head(output["hidden_states"])
            if content.any():
                loss_total += torch.nn.functional.cross_entropy(
                    logits[content].float(), gold[content], reduction="sum"
                ).item()
                loss_tokens += int(content.sum().item())
            predictions = logits[masked].argmax(-1)
        else:
            loss_total += output["loss"].item()
            loss_count += 1
            head = cast(TrainableModel, model).head
            predictions = head(output["hidden_states"][masked]).argmax(-1)
        correct += (predictions == batch["targets"][masked]).sum().item()
        total += int(masked.sum().item())
    model.train()
    denominator = loss_tokens if full_reconstruction else max(1, loss_count)
    loss = loss_total / max(1, denominator)
    accuracy = correct / max(1, total)
    return loss, accuracy


@torch.no_grad()
def reconstruction_breakdown(
    model,
    loader,
    device: torch.device,
    max_batches: int,
    bf16: bool,
    token_weights: torch.Tensor | list[float] | None = None,
    occupancy_max: int = 8192,
) -> dict[str, float]:
    """Diagnose the full-reconstruction objective beyond the weighted loss.

    Reports the unweighted and weighted cross entropy, raw and
    prior-calibrated accuracy, per-class accuracy for empty / piece / state
    tokens, and the occupancy AUC that separates empty from piece squares.
    ``token_weights`` is the resolved per-token-id weight vector; when it is
    omitted the weighted loss falls back to the unweighted one.
    """
    from src.dataset.token_stream import EMPTY, PAD, PIECE_BASE, TURN_WHITE
    from src.modeling.autoencoder.model import restoration_targets
    from src.training.puzzle_metrics import auroc

    model.eval()
    weight_tensor = None
    if token_weights is not None:
        weight_tensor = torch.as_tensor(
            token_weights, dtype=torch.float32, device=device
        )
    unweighted_total = 0.0
    weighted_total = 0.0
    weight_sum = 0.0
    tokens_seen = 0
    correct = 0
    calibrated_correct = 0
    class_correct = {"empty": 0, "piece": 0, "state": 0}
    class_total = {"empty": 0, "piece": 0, "state": 0}
    occupancy_scores: list[torch.Tensor] = []
    occupancy_labels: list[torch.Tensor] = []

    for index, batch in enumerate(loader):
        if index >= max_batches:
            break
        batch = move_batch_to_device(batch, device)
        with torch.autocast(
            device_type=device.type, dtype=torch.bfloat16, enabled=bf16
        ):
            output = model(
                batch["tokens"],
                batch["segment_ids"],
                padding_mask=batch["padding_mask"],
                targets=batch["targets"],
                weights=None,
            )
        hidden = output["hidden_states"]
        gold = restoration_targets(batch["tokens"], batch["targets"])
        valid = batch["padding_mask"].bool() & gold.ne(PAD)
        if not valid.any():
            continue
        logits = model.head(hidden[valid]).float()
        flat_gold = gold[valid]
        per_token = torch.nn.functional.cross_entropy(
            logits, flat_gold, reduction="none"
        )
        unweighted_total += per_token.sum().item()
        tokens_seen += per_token.numel()

        if weight_tensor is None:
            weighted_total += per_token.sum().item()
            weight_sum += per_token.numel()
        else:
            flat_weights = weight_tensor[flat_gold]
            weighted_total += (per_token * flat_weights).sum().item()
            weight_sum += flat_weights.sum().item()
            adjusted = logits - torch.log(weight_tensor.clamp_min(1e-8)).unsqueeze(0)
            calibrated_correct += (adjusted.argmax(dim=-1) == flat_gold).sum().item()

        predictions = logits.argmax(dim=-1)
        correct += (predictions == flat_gold).sum().item()
        empty = flat_gold == EMPTY
        piece = (flat_gold >= PIECE_BASE) & (flat_gold < TURN_WHITE)
        state = flat_gold >= TURN_WHITE
        for name, mask in (("empty", empty), ("piece", piece), ("state", state)):
            class_total[name] += int(mask.sum().item())
            class_correct[name] += int((predictions[mask] == flat_gold[mask]).sum())

        occupancy = empty | piece
        if occupancy.any() and len(occupancy_labels) < occupancy_max:
            remaining = occupancy_max - sum(len(item) for item in occupancy_labels)
            probabilities = torch.softmax(logits[occupancy], dim=-1)[:, EMPTY]
            occupancy_scores.append(probabilities[:remaining].cpu())
            occupancy_labels.append(empty[occupancy][:remaining].cpu())

    model.train()
    weights_count = max(1, int(weight_sum))
    metrics = {
        "reconstruction_loss_unweighted": unweighted_total / max(1, tokens_seen),
        "reconstruction_loss_weighted": weighted_total / weights_count,
        "reconstruction_accuracy": correct / max(1, tokens_seen),
        "reconstruction_accuracy_calibrated": (
            calibrated_correct / max(1, tokens_seen)
            if weight_tensor is not None
            else correct / max(1, tokens_seen)
        ),
        "reconstruction_occupancy_auc": 0.5,
    }
    for name in class_total:
        metrics[f"reconstruction_acc_{name}"] = class_correct[name] / max(
            1, class_total[name]
        )
    if occupancy_labels:
        scores = torch.cat(occupancy_scores).numpy()
        labels = torch.cat(occupancy_labels).numpy().astype(int)
        if labels.min() != labels.max():
            metrics["reconstruction_occupancy_auc"] = auroc(scores, labels)
    return metrics


@torch.no_grad()
def latent_swap_delta(
    model,
    loader,
    device: torch.device,
    max_batches: int,
    bf16: bool,
) -> dict[str, float]:
    """Compare reconstruction from the own latent with a swapped latent."""
    from src.dataset.token_stream import PAD
    from src.modeling.autoencoder.model import restoration_targets

    model.eval()
    own_total = 0.0
    swapped_total = 0.0
    batches = 0
    for index, batch in enumerate(loader):
        if index >= max_batches:
            break
        batch = move_batch_to_device(batch, device)
        with torch.autocast(
            device_type=device.type, dtype=torch.bfloat16, enabled=bf16
        ):
            latent = model.encode_latent(
                batch["tokens"], batch["segment_ids"], batch["padding_mask"]
            )
            own_hidden = model.decode(
                latent,
                batch["tokens"],
                batch["segment_ids"],
                batch["padding_mask"],
            )
            permutation = torch.roll(
                torch.arange(latent.shape[0], device=device), shifts=1
            )
            swapped_hidden = model.decode(
                latent[permutation],
                batch["tokens"],
                batch["segment_ids"],
                batch["padding_mask"],
            )
        gold = restoration_targets(batch["tokens"], batch["targets"])
        valid = batch["padding_mask"].bool() & gold.ne(PAD)
        if not valid.any():
            continue
        own_loss = torch.nn.functional.cross_entropy(
            model.head(own_hidden[valid]).float(), gold[valid]
        )
        swapped_loss = torch.nn.functional.cross_entropy(
            model.head(swapped_hidden[valid]).float(), gold[valid]
        )
        own_total += own_loss.item()
        swapped_total += swapped_loss.item()
        batches += 1
    model.train()
    own = own_total / max(1, batches)
    swapped = swapped_total / max(1, batches)
    return {
        "latent_swap_own": own,
        "latent_swap_swapped": swapped,
        "latent_swap_delta": swapped - own,
    }


def effective_rank_from_hidden(
    hidden: torch.Tensor,
    valid: torch.Tensor,
    max_tokens: int = 4096,
    seed: int = 0,
) -> float:
    """Effective rank of the valid token states, optionally subsampled."""
    vectors = hidden[valid].detach().float().cpu()
    if vectors.numel() == 0:
        return 1.0
    if max_tokens > 0 and vectors.shape[0] > max_tokens:
        generator = torch.Generator().manual_seed(seed)
        indices = torch.randperm(vectors.shape[0], generator=generator)[:max_tokens]
        vectors = vectors[indices]
    return effective_rank(vectors.numpy())


@torch.no_grad()
def token_effective_rank(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
    max_batches: int,
    bf16: bool,
    max_tokens: int = 4096,
    seed: int = 0,
) -> float:
    """Measure token-level rank on a few validation batches."""
    model.eval()
    vectors: list[torch.Tensor] = []
    for i, batch in enumerate(loader):
        if i >= max_batches:
            break
        batch = move_batch_to_device(batch, device)
        with torch.autocast(
            device_type=device.type, dtype=torch.bfloat16, enabled=bf16
        ):
            output = model(
                batch["tokens"],
                batch["segment_ids"],
                padding_mask=batch["padding_mask"],
            )
        tokens = batch["tokens"]
        valid = batch["padding_mask"]
        for special in (CLS, SEP, MASK):
            valid = valid & tokens.ne(special)
        vectors.append(output["hidden_states"][valid])
    model.train()
    if not vectors:
        return 1.0
    return effective_rank_from_hidden(
        torch.cat(vectors, dim=0),
        torch.ones(sum(v.shape[0] for v in vectors), dtype=torch.bool),
        max_tokens=max_tokens,
        seed=seed,
    )


def write_eval_artifacts(checkpoint_dir: Path, payload: dict) -> None:
    (checkpoint_dir / "eval_metrics.json").write_text(
        json.dumps(payload, indent=2, sort_keys=True)
    )
    with (checkpoint_dir / "eval_history.jsonl").open("a") as file:
        file.write(json.dumps(payload, sort_keys=True) + "\n")
    return
