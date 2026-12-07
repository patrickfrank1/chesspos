from __future__ import annotations

import argparse
import json
from collections import Counter
from dataclasses import asdict
from pathlib import Path
from typing import Any, cast

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader

from src.dataset.puzzle_variants import (
    BalancedSinglePositionPlanner,
    EpochPlan,
    PuzzleRecord,
    PuzzleVariantDataset,
    RollingVariantPlanner,
    SinglePositionPlanner,
    build_single_position_plan,
    collate_variants,
    load_puzzle_records,
    split_for_puzzle,
    subsample_plan,
)
from src.modeling.factory import build_model, model_config_from_dict
from src.modeling.frozen import FEATURE_RECIPES, embedding_dim
from src.modeling.puzzle_classifier import (
    FrozenEncoderClassifier,
    PoolingClassifier,
    PoolingClassifierConfig,
)
from src.modeling.transformer import MaskedStreamTransformer
from src.training.losses import (
    FocalLossConfig,
    focal_loss_with_logits,
    resolve_focal_loss,
)
from src.evaluation.retrieval import evaluate_retrieval, load_benchmark
from src.training.autocast import autocast_context
from src.training.early_stop import is_at_chance
from src.training.puzzle_metrics import binary_metrics


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Train a binary puzzle-theme classifier on a foundation encoder"
    )
    parser.add_argument("--data-dir", default="data/processed/puzzles")
    parser.add_argument("--theme", default="sacrifice")
    parser.add_argument(
        "--restrict-theme",
        default=None,
        help="Keep only rows where this parent theme column is 1",
    )
    parser.add_argument(
        "--checkpoint",
        default="data/models/run_d512l8_20261021_streaming/best_step40000.pt",
    )
    parser.add_argument(
        "--parent-checkpoint",
        default=None,
        help="Classifier checkpoint whose encoder initializes this run",
    )
    parser.add_argument("--output-dir", default="data/models/puzzle_classifier")
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument(
        "--encoder-lr",
        type=float,
        default=1e-5,
        help="Learning rate for unfrozen encoder blocks",
    )
    parser.add_argument("--weight-decay", type=float, default=0.01)
    parser.add_argument("--positive-fraction", type=float, default=0.5)
    parser.add_argument("--val-ratio", type=float, default=0.1)
    parser.add_argument("--dropout", type=float, default=0.0)
    parser.add_argument("--head-hidden-dim", type=int, default=256)
    parser.add_argument("--pooling", choices=("mean", "attention"), default="attention")
    parser.add_argument(
        "--feature",
        choices=FEATURE_RECIPES,
        default="native",
        help="Encoder embedding: native embed() or full-trunk encode()",
    )
    unfreeze = parser.add_mutually_exclusive_group()
    unfreeze.add_argument(
        "--unfreeze-last-block",
        action="store_true",
        help="Fine-tune the last transformer block and final norm",
    )
    unfreeze.add_argument(
        "--unfreeze-all",
        action="store_true",
        help="Fine-tune every encoder parameter (requires --feature full)",
    )
    parser.add_argument("--pos-weight", type=float, default=None)
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--log-every", type=int, default=100)
    parser.add_argument(
        "--compile",
        action="store_true",
        help="Wrap the classifier in torch.compile (flash-attn remains enabled)",
    )
    parser.add_argument("--retrieval-benchmark", default=None)
    parser.add_argument("--retrieval-benchmark-revision", default=None)
    parser.add_argument("--retrieval-batch-size", type=int, default=128)
    parser.add_argument("--loss", choices=("bce", "focal"), default="bce")
    parser.add_argument("--amp", choices=("none", "bf16"), default="none")
    parser.add_argument(
        "--abort-if-chance",
        action="store_true",
        help="Stop after an epoch whose AUROC is not above chance",
    )
    parser.add_argument("--chance-margin-z", type=float, default=1.645)
    parser.add_argument(
        "--focal-gamma",
        type=float,
        default=None,
        help="Focal modulating exponent; calibrated from train labels when omitted",
    )
    parser.add_argument(
        "--focal-alpha",
        type=float,
        default=None,
        help="Positive-class weight; calibrated from train labels when omitted",
    )
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument(
        "--val-limit",
        type=int,
        default=None,
        help="Optional class-stratified cap on the per-epoch validation plan",
    )
    parser.add_argument(
        "--early-stop-patience",
        type=int,
        default=None,
        help="Stop after this many epochs without a validation PR-AUC improvement",
    )
    input_mode = parser.add_mutually_exclusive_group()
    input_mode.add_argument(
        "--single-position",
        action="store_true",
        help="Train and validate on one position per puzzle instead of windows",
    )
    input_mode.add_argument(
        "--balanced-single-position",
        action="store_true",
        help=(
            "Train on one position per puzzle using every positive once per "
            "epoch plus an equal number of rolling negatives"
        ),
    )
    parser.add_argument(
        "--position-index",
        type=int,
        default=0,
        help="Position used by the single-position modes (0 is critical)",
    )
    parser.add_argument(
        "--resume",
        default=None,
        help="Resume from a checkpoint written by this script (same flags)",
    )
    parser.add_argument("--device", default=None)
    parser.add_argument("--seed", type=int, default=17)
    return parser.parse_args()


def _input_label(args: argparse.Namespace) -> str:
    position = f"position#{args.position_index}"
    if args.balanced_single_position:
        return f"balanced_{position}"
    if args.single_position:
        return position
    return "window"


def load_frozen_encoder(path: str, device: torch.device) -> MaskedStreamTransformer:
    checkpoint = torch.load(path, map_location="cpu", weights_only=False)
    config = model_config_from_dict(checkpoint["model_config"])
    encoder = build_model(config)
    encoder.load_state_dict(checkpoint["model_state"])
    encoder.to(device).eval()
    for parameter in encoder.parameters():
        parameter.requires_grad = False
    return cast(MaskedStreamTransformer, encoder)


def load_parent_encoder(path: str, device: torch.device) -> nn.Module:
    """Load the encoder from a classifier checkpoint (hierarchy children)."""
    checkpoint = torch.load(path, map_location="cpu", weights_only=False)
    if "encoder_config" not in checkpoint or "encoder_state" not in checkpoint:
        raise ValueError(f"{path} is not a classifier checkpoint")
    config = model_config_from_dict(checkpoint["encoder_config"])
    encoder = build_model(config)
    encoder.load_state_dict(checkpoint["encoder_state"])
    encoder.to(device).eval()
    for parameter in encoder.parameters():
        parameter.requires_grad = False
    return encoder


def _trainable_encoder_parameters(encoder: nn.Module):
    """Yield the parameters that form the downstream encoder path.

    Transformer checkpoints expose the trunk directly. The attention
    autoencoder keeps its sequence encoder and its bottleneck in sibling
    modules, and its decoder/motif readouts are not on the classification path,
    so only the encoder and bottleneck are returned.
    """
    trunk = getattr(encoder, "encoder", None)
    bottleneck = getattr(encoder, "bottleneck", None)
    if isinstance(trunk, nn.Module) and isinstance(bottleneck, nn.Module):
        yield from trunk.parameters()
        yield from bottleneck.parameters()
        return
    yield from encoder.parameters()
    return


def build_optimizer(
    model: FrozenEncoderClassifier,
    lr: float,
    encoder_lr: float,
    weight_decay: float,
) -> torch.optim.Optimizer:
    """Separate parameter groups: unfrozen encoder blocks train slowly."""
    encoder_params = [
        parameter
        for parameter in _trainable_encoder_parameters(model.encoder)
        if parameter.requires_grad
    ]
    head_params = [
        parameter for parameter in model.head.parameters() if parameter.requires_grad
    ]
    groups: list[dict] = []
    if encoder_params:
        groups.append({"params": encoder_params, "lr": encoder_lr})
    if head_params:
        groups.append({"params": head_params, "lr": lr})
    return torch.optim.AdamW(groups, lr=lr, weight_decay=weight_decay)


def build_validation_plan(records: list[PuzzleRecord]) -> EpochPlan:
    """Use every single position once, preserving the natural class prevalence."""
    puzzle_index: list[int] = []
    start: list[int] = []
    end: list[int] = []
    label: list[int] = []
    for index, record in enumerate(records):
        for position in range(len(record.segments)):
            puzzle_index.append(index)
            start.append(position)
            end.append(position)
            label.append(record.label)
    return EpochPlan(
        puzzle_index=np.asarray(puzzle_index, dtype=np.int32),
        start=np.asarray(start, dtype=np.int16),
        end=np.asarray(end, dtype=np.int16),
        label=np.asarray(label, dtype=np.int8),
    )


def make_loader(
    dataset: PuzzleVariantDataset,
    batch_size: int,
    num_workers: int,
    device: torch.device,
) -> DataLoader:
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        collate_fn=collate_variants,
        pin_memory=device.type == "cuda",
        persistent_workers=False,
    )


def train_epoch(
    model: nn.Module,
    loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
    pos_weight: torch.Tensor | None,
    epoch: int = 1,
    log_every: int = 0,
    focal: FocalLossConfig | None = None,
    amp: str = "none",
) -> float:
    model.train()
    total_loss = 0.0
    total_examples = 0
    total_batches = len(loader)
    trainable = [
        parameter for parameter in model.parameters() if parameter.requires_grad
    ]
    for step, batch in enumerate(loader, start=1):
        tokens = batch["tokens"].to(device, non_blocking=True)
        segment_ids = batch["segment_ids"].to(device, non_blocking=True)
        padding_mask = batch["padding_mask"].to(device, non_blocking=True)
        labels = batch["labels"].to(device, non_blocking=True)

        with autocast_context(device, amp):
            logits = model(tokens, segment_ids, padding_mask)
            if focal is None:
                loss = nn.functional.binary_cross_entropy_with_logits(
                    logits, labels, pos_weight=pos_weight
                )
            else:
                loss = focal_loss_with_logits(
                    logits, labels, gamma=focal.gamma, alpha=focal.alpha
                )
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(trainable, 1.0)
        optimizer.step()

        total_loss += float(loss.item()) * labels.shape[0]
        total_examples += labels.shape[0]
        if log_every > 0 and step % log_every == 0:
            print(
                f"epoch={epoch} step={step}/{total_batches} "
                f"loss={total_loss / total_examples:.4f} "
                f"lr={optimizer.param_groups[0]['lr']:.2e}",
                flush=True,
            )
    return total_loss / max(1, total_examples)


@torch.no_grad()
def evaluate(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
    amp: str = "none",
) -> tuple[dict[str, float], float]:
    model.eval()
    scores: list[np.ndarray] = []
    labels: list[np.ndarray] = []
    total_loss = 0.0
    total_examples = 0
    for batch in loader:
        tokens = batch["tokens"].to(device, non_blocking=True)
        segment_ids = batch["segment_ids"].to(device, non_blocking=True)
        padding_mask = batch["padding_mask"].to(device, non_blocking=True)
        batch_labels = batch["labels"].to(device, non_blocking=True)

        with autocast_context(device, amp):
            logits = model(tokens, segment_ids, padding_mask)
            loss = nn.functional.binary_cross_entropy_with_logits(logits, batch_labels)
        total_loss += float(loss.item()) * batch_labels.shape[0]
        total_examples += batch_labels.shape[0]

        scores.append(torch.sigmoid(logits).float().cpu().numpy())
        labels.append(batch_labels.cpu().numpy())

    metrics = binary_metrics(np.concatenate(scores), np.concatenate(labels))
    return metrics, total_loss / max(1, total_examples)


def save_checkpoint(
    path: Path,
    model: FrozenEncoderClassifier,
    planner: (
        RollingVariantPlanner | SinglePositionPlanner | BalancedSinglePositionPlanner
    ),
    epoch: int,
    metrics: dict[str, float],
    feature: str = "native",
    encoder_lr: float = 1e-5,
    single_position: bool = False,
    balanced_single_position: bool = False,
    position_index: int = 0,
    restrict_theme: str | None = None,
    parent_checkpoint: str | None = None,
) -> None:
    torch.save(
        {
            "encoder_config": asdict(cast(Any, model.encoder).config),
            "encoder_state": model.encoder.state_dict(),
            "head_config": asdict(model.head.config),
            "head_state": model.head.state_dict(),
            "feature": feature,
            "unfreeze_last_block": model.unfreeze_last_block,
            "unfreeze_all": model.unfreeze_all,
            "encoder_lr": encoder_lr,
            "planner_state": planner.state_dict(),
            "single_position": single_position,
            "balanced_single_position": balanced_single_position,
            "position_index": position_index,
            "restrict_theme": restrict_theme,
            "parent_checkpoint": parent_checkpoint,
            "epoch": epoch,
            "metrics": metrics,
        },
        path,
    )
    return


def main() -> int:
    args = parse_args()
    torch.manual_seed(args.seed)
    device = torch.device(
        args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    )

    records = load_puzzle_records(
        args.data_dir,
        args.theme,
        limit=args.limit,
        restrict_theme=args.restrict_theme,
    )
    train_records = [
        record
        for record in records
        if split_for_puzzle(record.puzzle_id, args.val_ratio) == "train"
    ]
    val_records = [
        record
        for record in records
        if split_for_puzzle(record.puzzle_id, args.val_ratio) == "val"
    ]
    if not train_records:
        raise ValueError("training split is empty; increase --limit")
    if not val_records:
        raise ValueError("validation split is empty; increase --limit")

    if args.parent_checkpoint is not None:
        encoder = load_parent_encoder(args.parent_checkpoint, device)
    else:
        encoder = load_frozen_encoder(args.checkpoint, device)
    head = PoolingClassifier(
        PoolingClassifierConfig(
            d_model=embedding_dim(encoder, args.feature),
            dropout=args.dropout,
            hidden_dim=args.head_hidden_dim,
            pooling=args.pooling,
        )
    ).to(device)
    model = FrozenEncoderClassifier(
        cast(MaskedStreamTransformer, encoder),
        head,
        feature=args.feature,
        unfreeze_last_block=args.unfreeze_last_block,
        unfreeze_all=args.unfreeze_all,
    ).to(device)

    single_position_mode = args.single_position or args.balanced_single_position
    if args.balanced_single_position:
        planner = BalancedSinglePositionPlanner(
            train_records,
            position_index=args.position_index,
            positive_fraction=args.positive_fraction,
            seed=args.seed,
        )
    elif args.single_position:
        planner = SinglePositionPlanner(
            train_records,
            position_index=args.position_index,
            positive_fraction=args.positive_fraction,
            seed=args.seed,
        )
    else:
        planner = RollingVariantPlanner(
            train_records,
            positive_fraction=args.positive_fraction,
            seed=args.seed,
        )
    val_plan = (
        build_single_position_plan(val_records, args.position_index)
        if single_position_mode
        else build_validation_plan(val_records)
    )
    if args.val_limit is not None:
        val_plan = subsample_plan(val_plan, args.val_limit, seed=args.seed)
    val_loader = make_loader(
        PuzzleVariantDataset(val_records, val_plan),
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        device=device,
    )
    retrieval = (
        load_benchmark(
            args.retrieval_benchmark,
            revision=args.retrieval_benchmark_revision,
        )
        if args.retrieval_benchmark is not None
        else None
    )

    optimizer = build_optimizer(
        model,
        lr=args.lr,
        encoder_lr=args.encoder_lr,
        weight_decay=args.weight_decay,
    )
    pos_weight = (
        torch.tensor(args.pos_weight, device=device)
        if args.pos_weight is not None
        else None
    )
    class_counts = Counter(record.label for record in train_records)
    focal = resolve_focal_loss(
        args.loss, class_counts, args.focal_gamma, args.focal_alpha
    )

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    history_path = output_dir / "history.json"
    history: list[dict] = []
    if history_path.exists():
        history = json.loads(history_path.read_text())
    best_pr_auc = -1.0
    epochs_without_improvement = 0
    start_epoch = 1
    if args.resume is not None:
        resume = torch.load(args.resume, map_location="cpu", weights_only=False)
        if (
            bool(resume.get("unfreeze_all", False)) != args.unfreeze_all
            or bool(resume.get("unfreeze_last_block", False))
            != args.unfreeze_last_block
        ):
            raise ValueError(
                "resume checkpoint was written with a different fine-tuning level"
            )
        if resume.get("feature", "native") != args.feature:
            raise ValueError(
                "resume checkpoint was written with a different feature recipe"
            )
        if resume.get("restrict_theme") != args.restrict_theme:
            raise ValueError(
                "resume checkpoint was written with a different restrict-theme"
            )
        if (
            bool(resume.get("single_position", False)) != single_position_mode
            or bool(resume.get("balanced_single_position", False))
            != args.balanced_single_position
            or int(resume.get("position_index", 0)) != args.position_index
        ):
            raise ValueError(
                "resume checkpoint was written with a different input mode"
            )
        model.encoder.load_state_dict(resume["encoder_state"])
        model.head.load_state_dict(resume["head_state"])
        planner.load_state_dict(resume["planner_state"])
        start_epoch = int(resume["epoch"]) + 1
        best_pr_auc = float(resume.get("metrics", {}).get("pr_auc", -1.0))
        best_path = output_dir / "best.pt"
        if best_path.exists():
            previous_best = torch.load(
                best_path, map_location="cpu", weights_only=False
            )
            best_pr_auc = max(
                best_pr_auc,
                float(previous_best.get("metrics", {}).get("pr_auc", -1.0)),
            )
        best_history = -1.0
        for record in history:
            if float(record["pr_auc"]) > best_history:
                best_history = float(record["pr_auc"])
                epochs_without_improvement = 0
            else:
                epochs_without_improvement += 1
        print(f"resumed from {args.resume} at epoch {start_epoch - 1}", flush=True)
    val_positives = int((val_plan.label == 1).sum())
    val_negatives = int((val_plan.label == 0).sum())

    print(
        f"records={len(records)} train={len(train_records)} val={len(val_records)} "
        f"theme={args.theme} restrict_theme={args.restrict_theme} "
        f"parent_checkpoint={args.parent_checkpoint} device={device} loss={args.loss} "
        f"pooling={args.pooling} feature={args.feature} "
        f"unfreeze_last_block={args.unfreeze_last_block} "
        f"unfreeze_all={args.unfreeze_all} "
        f"input={_input_label(args)}"
    )
    if focal is not None:
        print(f"focal_gamma={focal.gamma:.4f} focal_alpha={focal.alpha:.4f}")
    train_model: nn.Module = model
    if args.compile:
        train_model = cast(nn.Module, torch.compile(model, dynamic=True))
        print("torch.compile enabled (dynamic=True)", flush=True)
    for epoch in range(start_epoch, args.epochs + 1):
        plan = planner.next_epoch()
        train_loader = make_loader(
            PuzzleVariantDataset(train_records, plan),
            batch_size=args.batch_size,
            num_workers=args.num_workers,
            device=device,
        )
        train_loss = train_epoch(
            train_model,
            train_loader,
            optimizer,
            device,
            pos_weight,
            epoch=epoch,
            log_every=args.log_every,
            focal=focal,
            amp=args.amp,
        )
        metrics, val_loss = evaluate(train_model, val_loader, device, amp=args.amp)
        print(
            f"epoch={epoch} train_loss={train_loss:.4f} val_loss={val_loss:.4f} "
            f"auroc={metrics['auroc']:.4f} pr_auc={metrics['pr_auc']:.4f} "
            f"f1={metrics['f1']:.4f} threshold={metrics['threshold']:.4f}"
        )
        history.append(
            {
                "epoch": epoch,
                "train_loss": train_loss,
                "val_loss": val_loss,
                **metrics,
            }
        )
        history_path.write_text(json.dumps(history, indent=2) + "\n")
        if retrieval is not None:
            retrieval_metrics = evaluate_retrieval(
                encoder,
                retrieval,
                device,
                batch_size=args.retrieval_batch_size,
            )
            print(
                " ".join(
                    f"retrieval_{key}={value:.4f}"
                    for key, value in sorted(retrieval_metrics.items())
                ),
                flush=True,
            )
            metrics.update(
                {f"retrieval_{key}": value for key, value in retrieval_metrics.items()}
            )
        save_checkpoint(
            output_dir / "last.pt",
            model,
            planner,
            epoch,
            metrics,
            feature=args.feature,
            encoder_lr=args.encoder_lr,
            single_position=single_position_mode,
            balanced_single_position=args.balanced_single_position,
            position_index=args.position_index,
            restrict_theme=args.restrict_theme,
            parent_checkpoint=args.parent_checkpoint,
        )
        if metrics["pr_auc"] > best_pr_auc:
            best_pr_auc = metrics["pr_auc"]
            epochs_without_improvement = 0
            save_checkpoint(
                output_dir / "best.pt",
                model,
                planner,
                epoch,
                metrics,
                feature=args.feature,
                encoder_lr=args.encoder_lr,
                single_position=single_position_mode,
                balanced_single_position=args.balanced_single_position,
                position_index=args.position_index,
                restrict_theme=args.restrict_theme,
                parent_checkpoint=args.parent_checkpoint,
            )
            print(f"saved best checkpoint to {output_dir / 'best.pt'}")
        else:
            epochs_without_improvement += 1
        if (
            args.early_stop_patience is not None
            and epochs_without_improvement >= args.early_stop_patience
            and epoch < args.epochs
        ):
            print(
                f"early stop after epoch {epoch}: no PR-AUC improvement for "
                f"{epochs_without_improvement} epoch(s)"
            )
            break
        if args.abort_if_chance and epoch < args.epochs:
            if is_at_chance(
                metrics["auroc"],
                val_positives,
                val_negatives,
                args.chance_margin_z,
            ):
                print(
                    f"aborted after epoch {epoch}: AUROC "
                    f"{metrics['auroc']:.4f} is not above chance "
                    f"(n_pos={val_positives}, n_neg={val_negatives})"
                )
                break
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
