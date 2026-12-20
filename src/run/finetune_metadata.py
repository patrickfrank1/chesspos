"""Fine-tune a specialized metadata model from the 64-d foundation latent.

Supports one task at a time (``ratings``, ``length`` or ``result``) and two
arms for the small screen:

* ``frozen``: encoder and bottleneck are frozen; only the task MLP trains.
* ``unfrozen``: encoder and bottleneck train at a low LR; the decoder is
  frozen and never executed.

The data manifest is a JSON mapping with ``train``, ``val`` and optional
``test`` entries. Each entry names a local optimized dataset root, split and
maximum game count, for example::

    {
      "train": {
        "optimized_dir": "data/hf-optimized",
        "source_revision": "d6e84d428b85aa4fdb0d7febb8d006aeb5993cc6",
        "split": "train",
        "max_games": 50000
      },
      "val": { ... },
      "test": { ... }
    }
"""

from __future__ import annotations

import argparse
import dataclasses
import hashlib
import json
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any, cast

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader

from src.dataset.motifs import MotifSchema
from src.dataset.optimized_dataset import DEFAULT_SOURCE_REVISION
from src.modeling.factory import build_model, model_config_from_dict
from src.modeling.metadata_head import MetadataTaskHead, build_metadata_head
from src.training.autocast import autocast_context
from src.training.metadata_finetune import (
    METADATA_ARMS,
    METADATA_FEATURE_INPUTS,
    METADATA_TASKS,
    build_metadata_checkpoint_manifest,
    combine_bottleneck_and_motifs,
    configure_metadata_arm,
    length_targets,
    make_metadata_window_config,
    metadata_metrics,
    metadata_task_loss,
    ratings_targets,
    result_targets,
)
from src.training.optimized_data import OptimizedLayout
from src.training.window_dataset import (
    WindowDataset,
    collate_windows,
    load_optimized_game_pool,
)


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--task", choices=METADATA_TASKS, required=True)
    parser.add_argument("--arm", choices=METADATA_ARMS, required=True)
    parser.add_argument(
        "--feature-input",
        choices=METADATA_FEATURE_INPUTS,
        default="bottleneck",
    )
    parser.add_argument(
        "--checkpoint",
        default="data/models/foundation_64d_allmotifs/best_step16000.pt",
    )
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--head-lr", type=float, default=1e-3)
    parser.add_argument("--encoder-lr", type=float, default=1e-5)
    parser.add_argument("--weight-decay", type=float, default=0.01)
    parser.add_argument("--dropout", type=float, default=0.1)
    parser.add_argument("--hidden-dim", type=int, default=256)
    parser.add_argument("--eval-every", type=int, default=250)
    parser.add_argument("--early-stop-patience", type=int, default=2)
    parser.add_argument("--seed", type=int, default=17)
    parser.add_argument("--device", default=None)
    return parser.parse_args(argv)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def _load_manifest(path: str | Path) -> dict[str, Any]:
    payload = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise ValueError("manifest must be a JSON object")
    for split in ("train", "val"):
        if split not in payload:
            raise ValueError(f"manifest is missing {split!r}")
    return payload


def _load_split(spec: Mapping[str, Any], feature_input: str) -> list[Any]:
    optimized_dir = str(spec.get("optimized_dir", "data/hf-optimized"))
    source_revision = str(spec.get("source_revision", DEFAULT_SOURCE_REVISION))
    split = str(spec.get("split", "train"))
    max_games = int(spec.get("max_games", 50_000))
    read_features = feature_input == "bottleneck+motif"
    layout = OptimizedLayout(
        root=Path(optimized_dir),
        split=split,
        source_revision=source_revision,
        motif_schema_hash=(MotifSchema.default().hash if read_features else None),
        read_features=read_features,
    )
    return load_optimized_game_pool(layout, max_games, prefetch_shards=1)


def _task_targets(
    task: str,
    metadata: Sequence[Mapping[str, int]],
) -> tuple[np.ndarray, np.ndarray]:
    if task == "ratings":
        return ratings_targets(
            [int(item.get("white_elo", 0)) for item in metadata],
            [int(item.get("black_elo", 0)) for item in metadata],
        )
    if task == "length":
        return length_targets([int(item.get("n_positions", 0)) for item in metadata])
    if task == "result":
        return result_targets([int(item.get("result", 3)) for item in metadata])
    raise ValueError(f"unknown metadata task {task!r}")


def collate_metadata_batch(
    samples: Sequence[Mapping[str, Any]],
    task: str,
) -> dict[str, Any]:
    """Collate clean windows with task targets and masks."""
    batch = collate_windows(samples)
    metadata = [sample["metadata"] for sample in samples]
    targets, mask = _task_targets(task, metadata)
    batch["task_targets"] = torch.from_numpy(np.asarray(targets))
    batch["task_mask"] = torch.from_numpy(np.asarray(mask))
    return batch


def _load_base_model(
    checkpoint_path: str | Path,
    device: torch.device,
) -> tuple[nn.Module, dict[str, Any], int]:
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    config = model_config_from_dict(checkpoint["model_config"])
    model = build_model(config)
    model.load_state_dict(checkpoint["model_state"])
    model.to(device)
    return model, checkpoint, int(checkpoint.get("step", 0))


def _build_loader(
    games: Sequence[Any],
    task: str,
    seed: int,
    batch_size: int,
    shuffle: bool,
    feature_input: str,
) -> DataLoader:
    motif_schema_hash = (
        MotifSchema.default().hash if feature_input == "bottleneck+motif" else None
    )
    dataset = WindowDataset(
        make_metadata_window_config(
            games,
            seed=seed,
            motif_schema_hash=motif_schema_hash,
        )
    )
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=0,
        collate_fn=lambda samples: collate_metadata_batch(samples, task),
    )


def _optimizer(
    model: nn.Module,
    head: nn.Module,
    args: argparse.Namespace,
) -> torch.optim.Optimizer:
    groups: list[dict[str, Any]] = []
    if args.arm == "unfrozen":
        encoder_parameters = [
            parameter
            for module_name in ("encoder", "bottleneck")
            for parameter in getattr(model, module_name).parameters()
            if parameter.requires_grad
        ]
        if encoder_parameters:
            groups.append({"params": encoder_parameters, "lr": args.encoder_lr})
    head_parameters = [
        parameter for parameter in head.parameters() if parameter.requires_grad
    ]
    groups.append({"params": head_parameters, "lr": args.head_lr})
    return torch.optim.AdamW(groups, weight_decay=args.weight_decay)


def _forward_features(
    model: nn.Module,
    batch: Mapping[str, Any],
    arm: str,
    feature_input: str,
    device: torch.device,
) -> torch.Tensor:
    tokens = batch["tokens"].to(device, non_blocking=True)
    segment_ids = batch["segment_ids"].to(device, non_blocking=True)
    padding_mask = batch["padding_mask"].to(device, non_blocking=True)
    encoder = cast(Any, model)
    if arm == "frozen":
        with torch.no_grad():
            latent = encoder.encode_latent(tokens, segment_ids, padding_mask)
        latent = latent.detach()
    else:
        latent = encoder.encode_latent(tokens, segment_ids, padding_mask)
    if feature_input == "bottleneck+motif":
        motifs = batch["motif_targets"].to(device, non_blocking=True)
        motif_mask = batch["motif_mask"].to(device, non_blocking=True)
        return combine_bottleneck_and_motifs(latent, motifs, motif_mask)
    return latent


@torch.no_grad()
def _evaluate(
    model: nn.Module,
    head: MetadataTaskHead,
    loader: DataLoader,
    task: str,
    arm: str,
    feature_input: str,
    device: torch.device,
) -> tuple[float, dict[str, float]]:
    model.eval()
    head.eval()
    predictions: list[np.ndarray] = []
    targets: list[np.ndarray] = []
    masks: list[np.ndarray] = []
    losses: list[float] = []
    for batch in loader:
        task_targets = batch["task_targets"].to(device, non_blocking=True)
        task_mask = batch["task_mask"].to(device, non_blocking=True)
        with autocast_context(device, "bf16"):
            features = _forward_features(model, batch, arm, feature_input, device)
            prediction = head(features)
            loss = metadata_task_loss(task, prediction, task_targets, task_mask)
        losses.append(float(loss.item()))
        predictions.append(prediction.float().cpu().numpy())
        targets.append(task_targets.float().cpu().numpy())
        masks.append(task_mask.cpu().numpy())
    if not predictions:
        raise ValueError("evaluation loader produced no batches")
    output = np.concatenate(predictions, axis=0)
    gold = np.concatenate(targets, axis=0)
    mask = np.concatenate(masks, axis=0)
    metrics = metadata_metrics(task, output, gold, mask)
    return float(np.mean(losses)), metrics


def _save_checkpoint(
    path: Path,
    model: nn.Module,
    head: MetadataTaskHead,
    args: argparse.Namespace,
    base_checkpoint: str,
    base_step: int,
    base_sha256: str,
    step: int,
    epoch: int,
    metrics: dict[str, float],
    best_val_loss: float,
) -> None:
    payload: dict[str, Any] = {
        "task": args.task,
        "arm": args.arm,
        "step": step,
        "epoch": epoch,
        "best_val_loss": best_val_loss,
        "metrics": metrics,
        "head_config": dataclasses.asdict(head.config),
        "head_state": head.state_dict(),
        "base_checkpoint": base_checkpoint,
        "base_step": base_step,
        "base_sha256": base_sha256,
    }
    if args.arm == "unfrozen":
        payload["model_config"] = dataclasses.asdict(cast(Any, model).config)
        payload["model_state"] = model.state_dict()
    torch.save(payload, path)


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    device = torch.device(
        args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    )
    manifest_path = Path(args.manifest)
    manifest = _load_manifest(manifest_path)
    train_games = _load_split(manifest["train"], args.feature_input)
    val_games = _load_split(manifest["val"], args.feature_input)
    if not train_games or not val_games:
        raise ValueError("train and validation splits must be non-empty")
    print(
        f"loaded train={len(train_games)} val={len(val_games)} "
        f"task={args.task} arm={args.arm} feature_input={args.feature_input}",
        flush=True,
    )

    base_path = Path(args.checkpoint)
    model, _checkpoint, base_step = _load_base_model(base_path, device)
    base_sha256 = _sha256(base_path)
    latent_dim = int(cast(Any, model).config.latent_dim)
    motif_dim = (
        MotifSchema.default().n_features
        if args.feature_input == "bottleneck+motif"
        else 0
    )
    head = build_metadata_head(
        args.task,
        input_dim=latent_dim + motif_dim,
        hidden_dim=args.hidden_dim,
        dropout=args.dropout,
    ).to(device)
    configure_metadata_arm(model, head, args.arm)
    optimizer = _optimizer(model, head, args)

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    val_loader = _build_loader(
        val_games,
        task=args.task,
        seed=args.seed,
        batch_size=args.batch_size,
        shuffle=False,
        feature_input=args.feature_input,
    )
    history: list[dict[str, Any]] = []
    best_val_loss = float("inf")
    stale = 0
    step = 0
    last_eval_step = -1
    stopped = False

    for epoch in range(1, args.epochs + 1):
        if stopped:
            break
        configure_metadata_arm(model, head, args.arm)
        train_loader = _build_loader(
            train_games,
            task=args.task,
            seed=args.seed + epoch,
            batch_size=args.batch_size,
            shuffle=True,
            feature_input=args.feature_input,
        )
        # Evaluate midway by step count inside an epoch.
        train_loss_sum = 0.0
        train_batches = 0
        for batch in train_loader:
            targets = batch["task_targets"].to(device, non_blocking=True)
            mask = batch["task_mask"].to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            with autocast_context(device, "bf16"):
                features = _forward_features(
                    model, batch, args.arm, args.feature_input, device
                )
                prediction = head(features)
                loss = metadata_task_loss(args.task, prediction, targets, mask)
            loss.backward()
            trainable = [p for p in model.parameters() if p.requires_grad] + list(
                head.parameters()
            )
            torch.nn.utils.clip_grad_norm_(trainable, 1.0)
            optimizer.step()
            step += 1
            train_loss_sum += float(loss.detach().item())
            train_batches += 1
            if step % args.eval_every == 0:
                val_loss, metrics = _evaluate(
                    model,
                    head,
                    val_loader,
                    args.task,
                    args.arm,
                    args.feature_input,
                    device,
                )
                entry = {
                    "step": step,
                    "epoch": epoch,
                    "train_loss": train_loss_sum / max(1, train_batches),
                    "val_loss": val_loss,
                    "metrics": metrics,
                }
                history.append(entry)
                print(
                    f"step={step} val_loss={val_loss:.4f} "
                    + " ".join(
                        f"{key}={value:.4f}"
                        for key, value in metrics.items()
                        if key
                        in (
                            "accuracy",
                            "macro_f1",
                            "draw_recall",
                            "white_mae",
                            "black_mae",
                            "plies_mae",
                            "plies_r2",
                        )
                    ),
                    flush=True,
                )
                improved = val_loss < best_val_loss - 1e-4
                if improved:
                    best_val_loss = val_loss
                    stale = 0
                    _save_checkpoint(
                        output_dir / "best.pt",
                        model,
                        head,
                        args,
                        str(base_path),
                        base_step,
                        base_sha256,
                        step,
                        epoch,
                        metrics,
                        best_val_loss,
                    )
                else:
                    stale += 1
                _save_checkpoint(
                    output_dir / "last.pt",
                    model,
                    head,
                    args,
                    str(base_path),
                    base_step,
                    base_sha256,
                    step,
                    epoch,
                    metrics,
                    best_val_loss,
                )
                train_loss_sum = 0.0
                train_batches = 0
                last_eval_step = step
                configure_metadata_arm(model, head, args.arm)
                if args.early_stop_patience > 0 and stale >= args.early_stop_patience:
                    stopped = True
                    break
        if not stopped and step != last_eval_step:
            val_loss, metrics = _evaluate(
                model,
                head,
                val_loader,
                args.task,
                args.arm,
                args.feature_input,
                device,
            )
            history.append(
                {
                    "step": step,
                    "epoch": epoch,
                    "train_loss": train_loss_sum / max(1, train_batches),
                    "val_loss": val_loss,
                    "metrics": metrics,
                }
            )
            if val_loss < best_val_loss - 1e-4:
                best_val_loss = val_loss
                stale = 0
                _save_checkpoint(
                    output_dir / "best.pt",
                    model,
                    head,
                    args,
                    str(base_path),
                    base_step,
                    base_sha256,
                    step,
                    epoch,
                    metrics,
                    best_val_loss,
                )
            else:
                stale += 1
            _save_checkpoint(
                output_dir / "last.pt",
                model,
                head,
                args,
                str(base_path),
                base_step,
                base_sha256,
                step,
                epoch,
                metrics,
                best_val_loss,
            )
            last_eval_step = step
            if args.early_stop_patience > 0 and stale >= args.early_stop_patience:
                stopped = True

    (output_dir / "history.json").write_text(
        json.dumps(history, indent=2) + "\n", encoding="utf-8"
    )
    window_protocol = {
        "max_seq_len": 2048,
        "max_segments": 30,
        "p_single": 0.15,
        "p_few": 0.09,
        "seed": args.seed,
        "masking": False,
    }
    checkpoint_manifest = build_metadata_checkpoint_manifest(
        task=args.task,
        arm=args.arm,
        base_checkpoint=str(base_path),
        base_step=base_step,
        base_sha256=base_sha256,
        head_config=dataclasses.asdict(head.config),
        target_stats={"scale": 400.0, "offset": 1500.0},
        window_protocol=window_protocol,
        metrics=history[-1]["metrics"] if history else {},
        feature_input=args.feature_input,
    )
    (output_dir / "checkpoint.meta.json").write_text(
        json.dumps(checkpoint_manifest, indent=2) + "\n", encoding="utf-8"
    )
    if "test" in manifest and (output_dir / "best.pt").exists():
        test_games = _load_split(manifest["test"], args.feature_input)
        if test_games:
            best = torch.load(
                output_dir / "best.pt", map_location="cpu", weights_only=False
            )
            head.load_state_dict(best["head_state"])
            if args.arm == "unfrozen":
                model.load_state_dict(best["model_state"])
            test_loader = _build_loader(
                test_games,
                task=args.task,
                seed=args.seed,
                batch_size=args.batch_size,
                shuffle=False,
                feature_input=args.feature_input,
            )
            _test_loss, test_metrics = _evaluate(
                model,
                head,
                test_loader,
                args.task,
                args.arm,
                args.feature_input,
                device,
            )
            (output_dir / "test_metrics.json").write_text(
                json.dumps(test_metrics, indent=2) + "\n", encoding="utf-8"
            )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
