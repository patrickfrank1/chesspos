"""Fine-tune the 8:4 autoencoder on game-level downstream targets.

Targets: ``score`` (White-POV -1/0/+1), ``elo`` (White and Black Elo) and
``length`` (number of plies). Inputs are either one position or a fixed-size
window of positions, compressed by the autoencoder bottleneck.

    PYTHONPATH=. python3 src/run/train_game_probe.py \
        --target score --input sequence \
        --output-dir data/models/game_probes/score_sequence
"""

from __future__ import annotations

import argparse
import json
from dataclasses import asdict
from pathlib import Path
from typing import Any, Sequence, cast

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader

from src.dataset.game_outcomes import (
    GameOutcome,
    split_for_game,
)
from src.dataset.game_targets import (
    GAME_TARGETS,
    GameTargetBatch,
    GameTargetDataset,
    build_game_target_plan,
    collate_game_targets,
    denormalise_targets,
    target_statistics,
)
from src.modeling.factory import build_model, model_config_from_dict
from src.modeling.frozen import embedding_dim
from src.modeling.score_head import (
    FrozenEncoderScore,
    ScoreHead,
    ScoreHeadConfig,
)
from src.run.train_score_probe import (
    build_optimizer,
    load_remote_game_records,
)
from src.training.autocast import autocast_context
from src.training.score_metrics import (
    regression_metrics,
    score_metrics,
)


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--target", choices=GAME_TARGETS, required=True)
    parser.add_argument(
        "--input",
        choices=("position", "sequence"),
        default="position",
    )
    parser.add_argument(
        "--window",
        type=int,
        default=None,
        help="Positions per sample (default: 1 for position, 16 for sequence)",
    )
    parser.add_argument(
        "--eval-start",
        type=int,
        default=None,
        help="Optional fixed 0-based start; default samples random positions",
    )
    parser.add_argument(
        "--train-max-start",
        type=int,
        default=None,
        help="Optional cap on the random start; default uses the whole game",
    )
    parser.add_argument("--positions-per-game", type=int, default=4)
    parser.add_argument(
        "--eval-positions-per-game",
        type=int,
        default=4,
        help="Random validation/test positions sampled per game",
    )
    parser.add_argument("--max-steps", type=int, default=20_000)
    parser.add_argument("--eval-every", type=int, default=1_000)
    parser.add_argument(
        "--early-stop-patience",
        type=int,
        default=5,
        help="Stop after this many evaluations without improvement; 0 disables",
    )
    parser.add_argument(
        "--early-stop-min-delta",
        type=float,
        default=1e-4,
        help="Minimum validation-loss improvement to reset the patience",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=None,
        help="Default: 256 for positions, 64 for sequences",
    )
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--encoder-lr", type=float, default=1e-5)
    parser.add_argument("--weight-decay", type=float, default=0.01)
    parser.add_argument("--dropout", type=float, default=0.1)
    parser.add_argument("--head-hidden-dim", type=int, default=256)
    parser.add_argument("--pooling", choices=("mean", "attention"), default="mean")
    parser.add_argument("--loss", choices=("mse", "huber"), default="mse")
    parser.add_argument("--amp", choices=("none", "bf16"), default="bf16")
    parser.add_argument("--compile", action="store_true")
    parser.add_argument(
        "--checkpoint",
        default="data/models/ae_8x4/best_step86000.pt",
    )
    parser.add_argument("--output-dir", required=True)
    parser.add_argument(
        "--remote-repo",
        default="patrickfrank1/chess-positions",
    )
    parser.add_argument("--remote-split", default="train")
    parser.add_argument("--test-split", default="test")
    parser.add_argument("--remote-cache-dir", default="data/hf-shards")
    parser.add_argument("--limit", type=int, default=200_000)
    parser.add_argument("--test-limit", type=int, default=20_000)
    parser.add_argument("--val-ratio", type=float, default=0.1)
    parser.add_argument("--num-workers", type=int, default=12)
    parser.add_argument("--log-every", type=int, default=100)
    parser.add_argument("--seed", type=int, default=17)
    parser.add_argument("--device", default=None)
    parser.add_argument("--resume", default=None)
    return parser.parse_args(argv)


def load_frozen_encoder(path: str, device: torch.device) -> nn.Module:
    checkpoint = torch.load(path, map_location="cpu", weights_only=False)
    config = model_config_from_dict(checkpoint["model_config"])
    encoder = build_model(config)
    encoder.load_state_dict(checkpoint["model_state"])
    encoder.to(device).eval()
    for parameter in encoder.parameters():
        parameter.requires_grad = False
    return encoder


def filter_for_target(records: Sequence[GameOutcome], target: str) -> list[GameOutcome]:
    if target == "elo":
        return [
            record
            for record in records
            if record.white_elo > 0 and record.black_elo > 0
        ]
    return list(records)


def default_window(args: argparse.Namespace) -> int:
    if args.window is not None:
        return args.window
    return 1 if args.input == "position" else 16


def default_eval_start(args: argparse.Namespace, window: int) -> int | None:
    del window
    return args.eval_start


def default_batch_size(args: argparse.Namespace, window: int) -> int:
    if args.batch_size is not None:
        return args.batch_size
    return 256 if window == 1 else 64


def build_loader(
    records: Sequence[GameOutcome],
    plan,
    target: str,
    mean: np.ndarray,
    std: np.ndarray,
    batch_size: int,
    num_workers: int,
    device: torch.device,
    shuffle: bool,
) -> DataLoader:
    return DataLoader(
        GameTargetDataset(records, plan, target, mean, std),
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        collate_fn=collate_game_targets,
        pin_memory=device.type == "cuda",
        persistent_workers=False,
    )


def loss_fn(predictions: torch.Tensor, targets: torch.Tensor, kind: str):
    if kind == "mse":
        return nn.functional.mse_loss(predictions, targets)
    if kind == "huber":
        return nn.functional.smooth_l1_loss(predictions, targets)
    raise ValueError(f"unknown loss {kind!r}")


def update_early_stop(
    best_val_loss: float,
    evals_without_improvement: int,
    val_loss: float,
    min_delta: float,
    patience: int,
) -> tuple[bool, float, int]:
    """Return ``(should_stop, best_val_loss, evals_without_improvement)``."""
    if val_loss < best_val_loss - min_delta:
        return False, val_loss, 0
    evals_without_improvement += 1
    should_stop = patience > 0 and evals_without_improvement >= patience
    return should_stop, best_val_loss, evals_without_improvement


def train_step(
    model: nn.Module,
    batch: GameTargetBatch,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
    loss_kind: str,
    amp: str,
) -> float:
    tokens = batch["tokens"].to(device, non_blocking=True)
    segment_ids = batch["segment_ids"].to(device, non_blocking=True)
    padding_mask = batch["padding_mask"].to(device, non_blocking=True)
    targets = batch["targets"].to(device, non_blocking=True)
    with autocast_context(device, amp):
        predictions = model(tokens, segment_ids, padding_mask)
        if predictions.ndim == 1:
            predictions = predictions.unsqueeze(-1)
        loss = loss_fn(predictions, targets, loss_kind)
    optimizer.zero_grad(set_to_none=True)
    loss.backward()
    trainable = [p for p in model.parameters() if p.requires_grad]
    torch.nn.utils.clip_grad_norm_(trainable, 1.0)
    optimizer.step()
    return float(loss.item())


@torch.no_grad()
def predict(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
    amp: str,
) -> dict[str, np.ndarray]:
    model.eval()
    predictions: list[np.ndarray] = []
    targets: list[np.ndarray] = []
    raw_targets: list[np.ndarray] = []
    lengths: list[np.ndarray] = []
    white_elo: list[np.ndarray] = []
    black_elo: list[np.ndarray] = []
    game_ids: list[str] = []
    results: list[str] = []
    for batch in loader:
        tokens = batch["tokens"].to(device, non_blocking=True)
        segment_ids = batch["segment_ids"].to(device, non_blocking=True)
        padding_mask = batch["padding_mask"].to(device, non_blocking=True)
        with autocast_context(device, amp):
            output = model(tokens, segment_ids, padding_mask)
        predictions.append(output.float().cpu().numpy())
        targets.append(batch["targets"].numpy())
        raw_targets.append(batch["raw_targets"].numpy())
        lengths.append(batch["lengths"].numpy())
        white_elo.append(batch["white_elo"].numpy())
        black_elo.append(batch["black_elo"].numpy())
        game_ids.extend(batch["game_ids"])
        results.extend(batch["results"])
    prediction = np.concatenate(predictions)
    if prediction.ndim == 1:
        prediction = prediction[:, None]
    return {
        "predictions": prediction.astype(np.float32),
        "targets": np.concatenate(targets).astype(np.float32),
        "raw_targets": np.concatenate(raw_targets).astype(np.float32),
        "lengths": np.concatenate(lengths).astype(np.int32),
        "white_elo": np.concatenate(white_elo).astype(np.int32),
        "black_elo": np.concatenate(black_elo).astype(np.int32),
        "game_ids": np.asarray(game_ids),
        "results": np.asarray(results),
    }


def evaluate_outputs(
    outputs: dict[str, np.ndarray],
    target: str,
    mean: np.ndarray,
    std: np.ndarray,
) -> dict[str, float]:
    raw = outputs["raw_targets"]
    predictions = outputs["predictions"]
    if target == "score":
        values = predictions[:, 0]
        metrics = score_metrics(values, raw[:, 0])
        predicted_class = np.where(values < -0.5, -1, np.where(values > 0.5, 1, 0))
        true_class = np.where(raw[:, 0] < -0.5, -1, np.where(raw[:, 0] > 0.5, 1, 0))
        metrics["three_class_accuracy"] = float((predicted_class == true_class).mean())
        return metrics

    values = denormalise_targets(predictions, mean, std)
    metrics: dict[str, float] = {}
    if target == "elo":
        for index, colour in enumerate(("white", "black")):
            colour_metrics = regression_metrics(values[:, index], raw[:, index])
            for key, value in colour_metrics.items():
                metrics[f"{colour}_{key}"] = value
        baseline = np.broadcast_to(mean, raw.shape)
        metrics["mean_baseline_mae"] = float(np.abs(raw - baseline).mean())
        metrics["mean_baseline_rmse"] = float(np.sqrt(np.mean((raw - baseline) ** 2)))
        return metrics

    if target == "length":
        length_metrics = regression_metrics(values[:, 0], raw[:, 0])
        for key, value in length_metrics.items():
            metrics[f"plies_{key}"] = value
        metrics["moves_mae"] = float(length_metrics["mae"] / 2.0)
        metrics["moves_rmse"] = float(length_metrics["rmse"] / 2.0)
        baseline = np.full(raw.shape[0], mean[0], dtype=np.float32)
        metrics["mean_baseline_mae"] = float(np.abs(raw[:, 0] - baseline).mean())
        metrics["mean_baseline_rmse"] = float(
            np.sqrt(np.mean((raw[:, 0] - baseline) ** 2))
        )
        return metrics

    raise ValueError(f"unknown target {target!r}")


def save_checkpoint(
    path: Path,
    model: FrozenEncoderScore,
    target: str,
    input_mode: str,
    window: int,
    eval_start: int | None,
    mean: np.ndarray,
    std: np.ndarray,
    step: int,
    epoch: int,
    metrics: dict[str, float],
    best_val_loss: float,
    evals_without_improvement: int,
    optimizer: torch.optim.Optimizer | None = None,
) -> None:
    payload: dict[str, object] = {
        "encoder_config": asdict(cast(Any, model.encoder).config),
        "encoder_state": model.encoder.state_dict(),
        "head_config": asdict(model.head.config),
        "head_state": model.head.state_dict(),
        "feature": model.feature,
        "unfreeze_all": model.unfreeze_all,
        "target": target,
        "input_mode": input_mode,
        "window": window,
        "eval_start": eval_start,
        "target_mean": mean.tolist(),
        "target_std": std.tolist(),
        "step": step,
        "epoch": epoch,
        "metrics": metrics,
        "best_val_loss": best_val_loss,
        "evals_without_improvement": evals_without_improvement,
    }
    if optimizer is not None:
        payload["optimizer_state"] = optimizer.state_dict()
    torch.save(payload, path)


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    torch.manual_seed(args.seed)
    device = torch.device(
        args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    )
    window = default_window(args)
    eval_start = default_eval_start(args, window)
    batch_size = default_batch_size(args, window)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    records = load_remote_game_records(
        args.remote_repo,
        args.remote_split,
        limit=args.limit,
        seed=args.seed,
        cache_dir=args.remote_cache_dir,
    )
    records = filter_for_target(records, args.target)
    train_records = [
        record
        for record in records
        if split_for_game(record.game_id, args.val_ratio) == "train"
    ]
    val_records = [
        record
        for record in records
        if split_for_game(record.game_id, args.val_ratio) == "val"
    ]
    if not train_records or not val_records:
        raise ValueError("train or validation split is empty; increase --limit")
    mean, std = target_statistics(train_records, args.target)

    encoder = load_frozen_encoder(args.checkpoint, device)
    output_dim = 2 if args.target == "elo" else 1
    activation = "tanh" if args.target == "score" else "linear"
    head = ScoreHead(
        ScoreHeadConfig(
            d_model=embedding_dim(encoder, "full"),
            hidden_dim=args.head_hidden_dim,
            dropout=args.dropout,
            pooling=args.pooling,
            output_dim=output_dim,
            output_activation=activation,
        )
    ).to(device)
    model = FrozenEncoderScore(encoder, head, feature="full", unfreeze_all=True).to(
        device
    )
    optimizer = build_optimizer(model, args.lr, args.encoder_lr, args.weight_decay)
    train_model: nn.Module = model
    if args.compile:
        train_model = cast(nn.Module, torch.compile(model, dynamic=True))

    val_plan = build_game_target_plan(
        val_records,
        positions_per_game=args.eval_positions_per_game,
        window=window,
        max_start=args.train_max_start,
        seed=args.seed,
        fixed_start=eval_start,
    )
    val_loader = build_loader(
        val_records,
        val_plan,
        args.target,
        mean,
        std,
        batch_size,
        args.num_workers,
        device,
        shuffle=False,
    )

    step = 0
    epoch = 0
    best_val_loss = float("inf")
    evals_without_improvement = 0
    history: list[dict[str, Any]] = []
    history_path = output_dir / "history.json"
    if history_path.exists():
        history = json.loads(history_path.read_text())
        if history:
            values = [float(entry["val_loss"]) for entry in history]
            best_history = min(values)
            last_best = max(
                index
                for index, value in enumerate(values)
                if value <= best_history + 1e-12
            )
            evals_without_improvement = len(values) - 1 - last_best
    if args.resume is not None:
        resume = torch.load(args.resume, map_location="cpu", weights_only=False)
        if resume.get("target") != args.target or resume.get("window") != window:
            raise ValueError("resume checkpoint has a different target or window")
        model.encoder.load_state_dict(resume["encoder_state"])
        model.head.load_state_dict(resume["head_state"])
        if "optimizer_state" in resume:
            optimizer.load_state_dict(resume["optimizer_state"])
        step = int(resume.get("step", 0))
        epoch = int(resume.get("epoch", 0))
        best_val_loss = float(resume.get("best_val_loss", float("inf")))
        if history:
            best_val_loss = min(
                best_val_loss, min(float(entry["val_loss"]) for entry in history)
            )
        if "evals_without_improvement" in resume:
            evals_without_improvement = int(resume["evals_without_improvement"])
        print(f"resumed from step {step}", flush=True)

    print(
        f"target={args.target} input={args.input} window={window} "
        f"eval_start={eval_start if eval_start is not None else 'random'} "
        f"train={len(train_records)} "
        f"val={len(val_records)} batch={batch_size} steps={args.max_steps}",
        flush=True,
    )
    train_loss = 0.0
    train_steps = 0
    stopped_early = (
        args.early_stop_patience > 0
        and evals_without_improvement >= args.early_stop_patience
    )
    if stopped_early:
        print(
            "early stopping already satisfied by the saved history",
            flush=True,
        )
    while step < args.max_steps and not stopped_early:
        epoch += 1
        plan = build_game_target_plan(
            train_records,
            positions_per_game=args.positions_per_game,
            window=window,
            max_start=args.train_max_start,
            seed=args.seed + epoch,
        )
        train_loader = build_loader(
            train_records,
            plan,
            args.target,
            mean,
            std,
            batch_size,
            args.num_workers,
            device,
            shuffle=True,
        )
        train_model.train()
        for batch in train_loader:
            step += 1
            train_steps += 1
            train_loss += train_step(
                train_model,
                batch,
                optimizer,
                device,
                args.loss,
                args.amp,
            )
            if args.log_every > 0 and step % args.log_every == 0:
                print(
                    f"step={step}/{args.max_steps} loss={train_loss / train_steps:.4f}",
                    flush=True,
                )
            if step % args.eval_every == 0 or step >= args.max_steps:
                outputs = predict(model, val_loader, device, args.amp)
                metrics = evaluate_outputs(outputs, args.target, mean, std)
                if args.target == "score":
                    val_loss = metrics["mse"]
                elif args.target == "elo":
                    val_loss = 0.5 * (metrics["white_mse"] + metrics["black_mse"])
                else:
                    val_loss = metrics["plies_mse"]
                improved = val_loss < best_val_loss - args.early_stop_min_delta
                should_stop, best_val_loss, evals_without_improvement = (
                    update_early_stop(
                        best_val_loss,
                        evals_without_improvement,
                        val_loss,
                        args.early_stop_min_delta,
                        args.early_stop_patience,
                    )
                )
                entry = {
                    "step": step,
                    "epoch": epoch,
                    "train_loss": train_loss / max(1, train_steps),
                    "val_loss": val_loss,
                    "evals_without_improvement": evals_without_improvement,
                    "metrics": metrics,
                }
                history.append(entry)
                history_path.write_text(json.dumps(history, indent=2) + "\n")
                save_checkpoint(
                    output_dir / "last.pt",
                    model,
                    args.target,
                    args.input,
                    window,
                    eval_start,
                    mean,
                    std,
                    step,
                    epoch,
                    metrics,
                    best_val_loss,
                    evals_without_improvement,
                    optimizer,
                )
                if improved:
                    save_checkpoint(
                        output_dir / "best.pt",
                        model,
                        args.target,
                        args.input,
                        window,
                        eval_start,
                        mean,
                        std,
                        step,
                        epoch,
                        metrics,
                        best_val_loss,
                        0,
                    )
                    np.savez_compressed(
                        output_dir / "val_predictions.npz",
                        **cast(dict[str, Any], outputs),
                    )
                print(
                    f"step={step} val_loss={val_loss:.4f} "
                    f"best={best_val_loss:.4f} "
                    f"patience={evals_without_improvement}/"
                    f"{args.early_stop_patience} "
                    + " ".join(
                        f"{key}={value:.4f}"
                        for key, value in metrics.items()
                        if key
                        in (
                            "mae",
                            "r2",
                            "auroc_decisive",
                            "white_mae",
                            "black_mae",
                            "plies_mae",
                            "three_class_accuracy",
                        )
                    ),
                    flush=True,
                )
                train_loss = 0.0
                train_steps = 0
                if should_stop:
                    stopped_early = True
                    print(
                        f"early stop at step {step}: no improvement for "
                        f"{evals_without_improvement} evaluations",
                        flush=True,
                    )
                    break
            if step >= args.max_steps:
                break
        if stopped_early:
            break

    payload = {
        "target": args.target,
        "input": args.input,
        "window": window,
        "eval_start": eval_start,
        "batch_size": batch_size,
        "max_steps": args.max_steps,
        "train_games": len(train_records),
        "val_games": len(val_records),
        "target_mean": mean.tolist(),
        "target_std": std.tolist(),
        "history": history,
        "best_val_loss": best_val_loss,
        "early_stopped": stopped_early,
        "final_step": step,
        "evals_without_improvement": evals_without_improvement,
    }
    (output_dir / "metrics.json").write_text(json.dumps(payload, indent=2) + "\n")

    test_records = load_remote_game_records(
        args.remote_repo,
        args.test_split,
        limit=args.test_limit,
        seed=args.seed,
        cache_dir=args.remote_cache_dir,
    )
    test_records = filter_for_target(test_records, args.target)
    if test_records:
        best = torch.load(
            output_dir / "best.pt", map_location="cpu", weights_only=False
        )
        model.encoder.load_state_dict(best["encoder_state"])
        model.head.load_state_dict(best["head_state"])
        test_plan = build_game_target_plan(
            test_records,
            positions_per_game=args.eval_positions_per_game,
            window=window,
            max_start=args.train_max_start,
            seed=args.seed,
            fixed_start=eval_start,
        )
        test_loader = build_loader(
            test_records,
            test_plan,
            args.target,
            mean,
            std,
            batch_size,
            args.num_workers,
            device,
            shuffle=False,
        )
        test_outputs = predict(model, test_loader, device, args.amp)
        test_metrics = evaluate_outputs(test_outputs, args.target, mean, std)
        (output_dir / "test_metrics.json").write_text(
            json.dumps(test_metrics, indent=2) + "\n"
        )
        np.savez_compressed(
            output_dir / "test_predictions.npz",
            **cast(dict[str, Any], test_outputs),
        )
        print(
            f"test metrics: {json.dumps(test_metrics, sort_keys=True)}",
            flush=True,
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
