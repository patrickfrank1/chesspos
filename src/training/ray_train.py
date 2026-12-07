"""Ray Train implementation of the masked transformer training job.

The training loop runs on a Ray cluster via
:class:`ray.train.torch.TorchTrainer` so data extraction (Ray Data ETL) and
model training can share one cluster. The training data is always
snapshot-downloaded from the HuggingFace hub inside each worker
(``resolve_data_dirs``); local ``train_dir``/``val_dir`` paths exist only as
an offline/test fallback and are not exposed on the CLI.

This supersedes the earlier decision recorded in
``docs/plan_gpu_training_vastai.md`` to keep Ray ETL-only.
"""

from __future__ import annotations

import os
import tempfile
import time
from dataclasses import asdict, dataclass, fields
from pathlib import Path
from typing import cast

import ray.train as train
import ray.train.torch  # noqa: F401 - registers train.torch
import torch
import yaml
from ray.train import Checkpoint
from ray.train.torch import TorchTrainer
from ray.train.v2.api.config import CheckpointConfig, RunConfig, ScalingConfig
from torch import nn
from torch.utils.data import DataLoader

from src.dataset.token_stream import resolve_max_segments
from src.evaluation.eval_suite import full_eval
from src.evaluation.retrieval import evaluate_retrieval, load_benchmark
from src.modeling.factory import build_model
from src.modeling.masking import MaskingConfig
from src.modeling.perceiver.config import PerceiverIOConfig
from src.modeling.transformer import TransformerConfig
from src.training.checkpoint_hub import (
    build_metadata,
    collect_data_provenance,
    collect_optimized_provenance,
    summarize_optimized_shards,
    upload_checkpoint,
)
from src.training.hf_data import download_split
from src.training.optimized_data import (
    OptimizedLayout,
    list_optimized_shards,
    resolve_optimized_source,
)
from src.training.loop import (
    evaluate,
    get_git_commit,
    lr_lambda,
    make_logger,
    save_checkpoint,
    token_effective_rank,
    write_eval_artifacts,
)
from src.training.mlflow_tracker import MLflowTracker, resolve_tracking_uri
from src.training.objectives import AuxiliaryLossConfig, compute_training_loss
from src.training.window_dataset import (
    StreamingWindowDataset,
    WindowDataset,
    WindowDatasetConfig,
    _load_game_segments,
    collate_windows,
    inverse_frequency_weights,
    load_optimized_game_pool,
    move_batch_to_device,
    optimized_unigram_counts,
    remote_optimized_unigram_counts,
    unigram_counts,
)


@dataclass
class RayTrainingConfig:
    """Configuration for the Ray training job.

    Field names double as YAML keys (under a ``training:`` section) and CLI
    destination names. CLI values take precedence over YAML values, which
    take precedence over the defaults below.
    """

    data_repo: str | None = None
    data_cache: str | None = None
    data_limit_gb: float | None = None
    optimized_repo: str | None = None
    optimized_dir: str | None = None
    optimized_cache_dir: str = "data/hf-optimized"
    optimized_repo_revision: str | None = None
    source_revision: str | None = None
    motif_schema_hash: str | None = None
    read_features: bool = True
    eval_pool_games: int = 8192
    train_dir: str | None = None
    val_dir: str | None = None
    upload_bucket: str | None = None
    upload_prefix: str = "checkpoints"
    mlflow_uri: str | None = None
    mlflow_experiment: str = "chesspos"
    run_name: str | None = None
    checkpoint_dir: str = "data/models"
    steps: int = 10_000
    batch_size: int = 8
    lr: float = 3e-4
    weight_decay: float = 0.01
    warmup: int = 500
    grad_clip: float = 1.0
    d_model: int = 512
    n_layers: int = 8
    n_heads: int = 16
    d_ff: int = 2048
    dropout: float = 0.1
    max_seq_len: int = 2048
    max_segments: int | None = None
    model_arch: str = "transformer"
    n_content_latents: int = 16
    n_state_latents: int = 1
    n_local_latent_layers: int = 2
    n_cross_segment_layers: int = 2
    n_decoder_layers: int = 2
    content_readout: str = "attention"
    decoder_reconstruction_weight: float = 0.0
    content_pooling: bool = True
    p_single: float = 0.15
    p_few: float = 0.09
    p_random: float = 0.0
    p_board: float = 0.0
    p_span: float = 0.0
    p_rect: float = 0.3
    p_skip_gram: float = 0.7
    skip_gram_unmask_rate: float | None = None
    skip_gram_min_visible: float = 0.10
    skip_gram_max_visible: float = 0.50
    rect_min_rate: float = 0.30
    rect_max_rate: float = 0.70
    rect_min_side: int = 2
    rect_max_side: int = 4
    rect_synchronize: bool = True
    mlm_weight: float = 1.0
    inv_weight: float = 0.5
    var_weight: float = 1.0
    cov_weight: float = 0.1
    nce_weight: float = 0.1
    nce_temperature: float = 0.1
    alone_var_weight: float = 1.0
    alone_cov_weight: float = 0.1
    alone_targets_per_window: int = 4
    vicreg_gamma: float = 1.0
    vicreg_eps: float = 1e-4
    aux_warmup: int = 200
    retrieval_benchmark: str | None = None
    retrieval_benchmark_revision: str | None = None
    retrieval_batch_size: int = 128
    token_rank_tokens: int = 4096
    dataloader_workers: int = 4
    log_every: int = 20
    eval_every: int = 1_000
    eval_batches: int = 20
    save_every: int = 2_000
    full_eval: bool = True
    eval_pool_size: int = 1024
    eval_counterfactual: int = 256
    freq_weighting: bool = True
    freq_cap: float = 100.0
    bf16: bool = False
    compile: bool = False
    seed: int = 17
    num_training_workers: int = 1
    use_gpu: bool = False
    storage_path: str | None = None
    checkpoints_to_keep: int = 1

    def __post_init__(self) -> None:
        self.max_segments = resolve_max_segments(self.max_seq_len, self.max_segments)
        return

    @property
    def n_segments(self) -> int:
        """Segment capacity, resolved from ``max_seq_len`` in ``__post_init__``."""
        if self.max_segments is None:
            raise ValueError("max_segments was not resolved")
        return self.max_segments

    @classmethod
    def from_dict(cls, values: dict) -> RayTrainingConfig:
        """Build a config from a mapping, ignoring unknown keys."""
        known = {field.name for field in fields(cls)}
        return cls(**{key: value for key, value in values.items() if key in known})

    def to_dict(self) -> dict:
        """Return the config as a plain dict (e.g. for ``train_loop_config``)."""
        return asdict(self)

    def masking_config(self) -> MaskingConfig:
        """Build the masking config for train and validation windows."""
        return MaskingConfig(
            p_random=self.p_random,
            p_board=self.p_board,
            p_span=self.p_span,
            p_rect=self.p_rect,
            p_skip_gram=self.p_skip_gram,
            rect_min_rate=self.rect_min_rate,
            rect_max_rate=self.rect_max_rate,
            rect_min_side=self.rect_min_side,
            rect_max_side=self.rect_max_side,
            rect_synchronize=self.rect_synchronize,
            skip_gram_unmask_rate=self.skip_gram_unmask_rate,
            skip_gram_min_visible=self.skip_gram_min_visible,
            skip_gram_max_visible=self.skip_gram_max_visible,
        )

    def auxiliary_config(self) -> AuxiliaryLossConfig:
        """Build the weighted MLM/geometry loss configuration."""
        return AuxiliaryLossConfig(
            mlm_weight=self.mlm_weight,
            inv_weight=self.inv_weight,
            var_weight=self.var_weight,
            cov_weight=self.cov_weight,
            nce_weight=self.nce_weight,
            nce_temperature=self.nce_temperature,
            alone_var_weight=self.alone_var_weight,
            alone_cov_weight=self.alone_cov_weight,
            alone_targets_per_window=self.alone_targets_per_window,
            vicreg_gamma=self.vicreg_gamma,
            vicreg_eps=self.vicreg_eps,
            warmup_steps=self.aux_warmup,
            content_pooling=self.content_pooling,
        )

    @property
    def model_config(self) -> TransformerConfig | PerceiverIOConfig:
        """Build the model architecture config from the hyperparameters."""
        if self.model_arch == "perceiver_io":
            return PerceiverIOConfig(
                d_model=self.d_model,
                n_layers=self.n_layers,
                n_heads=self.n_heads,
                d_ff=self.d_ff,
                dropout=self.dropout,
                max_seq_len=self.max_seq_len,
                max_segments=self.max_segments,
                n_content_latents=self.n_content_latents,
                n_state_latents=self.n_state_latents,
                n_local_latent_layers=self.n_local_latent_layers,
                n_cross_segment_layers=self.n_cross_segment_layers,
                n_decoder_layers=self.n_decoder_layers,
                content_readout=self.content_readout,
                decoder_reconstruction_weight=self.decoder_reconstruction_weight,
                content_pooling=self.content_pooling,
            )
        return TransformerConfig(
            d_model=self.d_model,
            n_layers=self.n_layers,
            n_heads=self.n_heads,
            d_ff=self.d_ff,
            dropout=self.dropout,
            max_seq_len=self.max_seq_len,
            max_segments=self.max_segments,
            content_pooling=self.content_pooling,
        )


def load_yaml_overrides(path: str | Path) -> dict:
    """Load the ``training`` section of a YAML config file."""
    document = yaml.safe_load(Path(path).read_text()) or {}
    if "training" not in document:
        raise ValueError(f"{path} must contain a 'training' section")
    overrides = document["training"] or {}
    if not isinstance(overrides, dict):
        raise ValueError(f"'training' section in {path} must be a mapping")
    return overrides


def resolve_config(args) -> RayTrainingConfig:
    """Resolve the training config with CLI > YAML > defaults precedence.

    Unset CLI options are ``None`` and fall through to the YAML config, then
    to the dataclass defaults. ``use_gpu`` auto-detects CUDA when unset;
    ``bf16`` defaults to ``use_gpu``.
    """
    values: dict = {}
    if getattr(args, "config", None):
        values.update(load_yaml_overrides(args.config))
    for field in fields(RayTrainingConfig):
        cli_value = getattr(args, field.name, None)
        if cli_value is not None:
            values[field.name] = cli_value
    if values.get("use_gpu") is None:
        values["use_gpu"] = bool(torch.cuda.is_available())
    if values.get("bf16") is None:
        values["bf16"] = values["use_gpu"]
    if values.get("full_eval") is None:
        values["full_eval"] = True
    if values.get("compile") is None:
        values["compile"] = False
    legacy = any(values.get(name, 0.0) for name in ("p_random", "p_board", "p_span"))
    explicit_rect = "p_rect" in values
    explicit_skip = "p_skip_gram" in values
    if not explicit_rect and (legacy or explicit_skip):
        values["p_rect"] = 0.0
    if not explicit_skip and (legacy or explicit_rect):
        values["p_skip_gram"] = 0.0
    return RayTrainingConfig.from_dict(values)


def resolve_data_dirs(config: RayTrainingConfig) -> tuple[Path, Path]:
    """Resolve the train/val data directories for a training worker.

    With ``data_repo`` set, both splits are snapshot-downloaded from the
    HuggingFace hub (train bounded by ``data_limit_gb``, test in full).
    Otherwise the local ``train_dir``/``val_dir`` fallback is used.
    """
    if config.data_repo:
        max_bytes = (
            None
            if config.data_limit_gb is None
            else int(config.data_limit_gb * 1024**3)
        )
        train_dir = download_split(
            config.data_repo,
            "train",
            cache_dir=config.data_cache,
            max_bytes=max_bytes,
        )
        val_dir = download_split(config.data_repo, "test", cache_dir=config.data_cache)
        return train_dir, val_dir
    if config.train_dir and config.val_dir:
        train_dir = Path(config.train_dir)
        val_dir = Path(config.val_dir)
        if train_dir.is_dir() and val_dir.is_dir():
            return train_dir, val_dir
    raise ValueError(
        "training data source required: set data_repo (HuggingFace dataset) "
        "or existing train_dir/val_dir directories"
    )


def optimized_requested(config: RayTrainingConfig) -> bool:
    """True when the config selects the optimized token+feature dataset."""
    return bool(config.optimized_repo or config.optimized_dir)


def resolve_optimized_data(
    config: RayTrainingConfig,
) -> tuple[OptimizedLayout, OptimizedLayout, bool]:
    """Resolve optimized train/val layouts for one training worker.

    Training always streams the optimized tree; only the validation split is
    snapshot-downloaded.
    """
    max_bytes = (
        None if config.data_limit_gb is None else int(config.data_limit_gb * 1024**3)
    )
    source = resolve_optimized_source(
        optimized_repo=config.optimized_repo,
        optimized_dir=config.optimized_dir,
        source_revision=config.source_revision,
        motif_schema_hash=config.motif_schema_hash,
        read_features=config.read_features,
        repo_revision=config.optimized_repo_revision,
        cache_dir=config.optimized_cache_dir,
        streaming=True,
        max_bytes=max_bytes,
    )
    return source.train, source.val, source.remote


def build_scaling_config(config: RayTrainingConfig) -> ScalingConfig:
    """Build the Ray Train scaling config from the training config."""
    return ScalingConfig(
        num_workers=config.num_training_workers, use_gpu=config.use_gpu
    )


_PASSTHROUGH_ENV_VARS = (
    "HF_TOKEN",
    "HUGGING_FACE_HUB_TOKEN",
    "HF_HOME",
    "HF_HUB_CACHE",
    "HUGGING_FACE_HUB_CACHE",
    "HF_HUB_OFFLINE",
)


def build_worker_runtime_env() -> dict[str, dict[str, str]] | None:
    """Build a worker runtime env forwarding HuggingFace auth/cache variables.

    Ray Train workers inherit the environment of the cluster head, not of the
    driver, so credentials like ``HF_TOKEN`` must be forwarded explicitly when
    the head was started without them. Only an explicit allowlist is
    forwarded; nothing is logged.
    """
    env_vars = {
        name: os.environ[name] for name in _PASSTHROUGH_ENV_VARS if name in os.environ
    }
    return {"env_vars": env_vars} if env_vars else None


def build_run_config(config: RayTrainingConfig) -> RunConfig:
    """Build the Ray Train run config (naming, storage, checkpoints).

    The storage path must be a URI with a scheme (or an absolute path) for
    Ray's storage API, so relative paths are resolved against the current
    working directory.
    """
    storage_path = Path(config.storage_path or "ray_results").expanduser()
    if not storage_path.is_absolute():
        storage_path = Path.cwd() / storage_path
    return RunConfig(
        name=config.run_name or "chesspos-ray",
        storage_path=str(storage_path),
        checkpoint_config=CheckpointConfig(num_to_keep=config.checkpoints_to_keep),
        worker_runtime_env=build_worker_runtime_env(),
    )


def build_trainer(config: RayTrainingConfig) -> TorchTrainer:
    """Build a TorchTrainer wired to the training loop and config."""
    return TorchTrainer(
        train_loop_per_worker=train_loop_per_worker,
        train_loop_config=config.to_dict(),
        scaling_config=build_scaling_config(config),
        run_config=build_run_config(config),
    )


def train_loop_per_worker(config: dict) -> None:
    """Training loop executed on each Ray Train worker."""
    cfg = RayTrainingConfig.from_dict(config)
    log = make_logger(None)
    torch.manual_seed(cfg.seed)
    if torch.cuda.is_available():
        torch.set_float32_matmul_precision("high")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    bf16 = cfg.bf16 and device.type == "cuda"
    world_rank = train.get_context().get_world_rank()
    world_size = train.get_context().get_world_size()

    optimized_active = optimized_requested(cfg)
    train_layout: OptimizedLayout | None = None
    val_layout: OptimizedLayout | None = None
    optimized_remote = False
    if optimized_active:
        train_layout, val_layout, optimized_remote = resolve_optimized_data(cfg)
        train_dataset = StreamingWindowDataset(
            WindowDatasetConfig(
                optimized_repo=train_layout.repo,
                optimized_dir="" if optimized_remote else str(train_layout.root),
                optimized_repo_revision=train_layout.repo_revision,
                optimized_cache_dir=(
                    train_layout.root.as_posix()
                    if optimized_remote
                    else (cfg.optimized_cache_dir or "data/hf-optimized")
                ),
                remote_split="train",
                source_revision=train_layout.source_revision,
                motif_schema_hash=train_layout.motif_schema_hash,
                read_features=train_layout.read_features,
                max_seq_len=cfg.max_seq_len,
                max_segments=cfg.max_segments,
                p_single=cfg.p_single,
                p_few=cfg.p_few,
                masking=cfg.masking_config(),
                seed=cfg.seed,
                num_workers=cfg.dataloader_workers,
            )
        )
        if cfg.freq_weighting:
            if optimized_remote:
                assert train_layout.repo is not None
                repo_id = train_layout.repo
                counts = remote_optimized_unigram_counts(
                    repo_id,
                    train_layout.source_revision,
                    split="train",
                    motif_schema_hash=train_layout.motif_schema_hash,
                    repo_revision=train_layout.repo_revision,
                    read_features=train_layout.read_features,
                    cache_dir=train_layout.root.as_posix(),
                    cache_path=train_layout.root / "unigram_counts.npz",
                )
            else:
                counts = optimized_unigram_counts(
                    train_layout.root,
                    train_layout.source_revision,
                    split="train",
                    motif_schema_hash=train_layout.motif_schema_hash,
                    read_features=train_layout.read_features,
                )
            train_dataset.config.unigram_weights = inverse_frequency_weights(
                counts, cap=cfg.freq_cap
            )
            log("frequency-aware loss weighting enabled")
        val_games = load_optimized_game_pool(val_layout, cfg.eval_pool_games)
    else:
        train_dir, val_dir = resolve_data_dirs(cfg)
        train_dataset = WindowDataset(
            WindowDatasetConfig(
                data_dir=str(train_dir),
                max_seq_len=cfg.max_seq_len,
                max_segments=cfg.max_segments,
                p_single=cfg.p_single,
                p_few=cfg.p_few,
                masking=cfg.masking_config(),
            )
        )
        if cfg.freq_weighting:
            train_dataset.config.unigram_weights = inverse_frequency_weights(
                unigram_counts(train_dataset.games), cap=cfg.freq_cap
            )
            log("frequency-aware loss weighting enabled")
        val_games = _load_game_segments(Path(val_dir))
    val_dataset = WindowDataset(
        WindowDatasetConfig(
            games=val_games,
            max_seq_len=cfg.max_seq_len,
            max_segments=cfg.max_segments,
            p_single=cfg.p_single,
            p_few=cfg.p_few,
            masking=cfg.masking_config(),
            seed=cfg.seed,
        )
    )
    log(
        f"rank={world_rank} train games={len(train_dataset)} "
        f"val games={len(val_dataset)} device={device}"
    )
    if optimized_active:
        assert train_layout is not None and val_layout is not None
        log(
            f"rank={world_rank} optimized data "
            f"repo={train_layout.repo or cfg.optimized_dir} "
            f"source_revision={train_layout.source_revision} "
            f"schema={train_layout.motif_schema_hash} "
            f"read_features={train_layout.read_features} "
            f"train_shards={len(getattr(train_dataset, 'shards', []))} "
            f"val_games={len(val_games)}"
        )

    retrieval_benchmark = None
    if cfg.retrieval_benchmark is not None and world_rank == 0:
        retrieval_benchmark = load_benchmark(
            cfg.retrieval_benchmark, revision=cfg.retrieval_benchmark_revision
        )
        log(
            "retrieval benchmark "
            f"positions={len(retrieval_benchmark.positions)} "
            f"near_queries={len(retrieval_benchmark.near_queries)} "
            f"strategic_queries="
            f"{sum(ids.size for ids in retrieval_benchmark.strategic_queries.values())}"
        )

    model_config = cfg.model_config
    model = build_model(model_config).to(device)
    raw_model = model
    if cfg.compile:
        model = cast(nn.Module, torch.compile(model))
    model = train.torch.prepare_model(model)
    n_params = sum(p.numel() for p in raw_model.parameters())

    train_loader = DataLoader(
        train_dataset,
        batch_size=cfg.batch_size,
        shuffle=not optimized_active,
        num_workers=cfg.dataloader_workers,
        collate_fn=collate_windows,
        drop_last=True,
        persistent_workers=cfg.dataloader_workers > 0,
    )
    train_loader = train.torch.prepare_data_loader(train_loader)
    val_loader = DataLoader(
        val_dataset,
        batch_size=cfg.batch_size,
        shuffle=False,
        num_workers=cfg.dataloader_workers,
        collate_fn=collate_windows,
    )

    optimizer = torch.optim.AdamW(
        model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay
    )
    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer, lambda step: lr_lambda(step, cfg.warmup, cfg.steps)
    )

    def reduce_metric(value: float) -> float:
        tensor = torch.tensor([value], dtype=torch.float64, device=device)
        if world_size > 1:
            torch.distributed.all_reduce(tensor)
            tensor /= world_size
        return tensor.item()

    start_step = 0
    best_val_loss = float("inf")
    session_checkpoint = train.get_checkpoint()
    if session_checkpoint is not None:
        with session_checkpoint.as_directory() as checkpoint_path:
            checkpoint = torch.load(
                Path(checkpoint_path) / "checkpoint.pt",
                map_location="cpu",
                weights_only=False,
            )
        raw_model.load_state_dict(checkpoint["model_state"])
        start_step = checkpoint["step"]
        best_val_loss = checkpoint.get("best_val_loss", float("inf"))
        if "optimizer_state" in checkpoint:
            optimizer.load_state_dict(checkpoint["optimizer_state"])
        if "scheduler_state" in checkpoint:
            scheduler.load_state_dict(checkpoint["scheduler_state"])
        log(f"rank={world_rank} resumed from ray checkpoint step={start_step}")

    tracker = None
    if world_rank == 0:
        tracking_uri = cfg.mlflow_uri
        if tracking_uri is None:
            tracking_uri = resolve_tracking_uri(None)
        if tracking_uri:
            tracker = MLflowTracker(
                enabled=True,
                tracking_uri=tracking_uri,
                experiment=cfg.mlflow_experiment,
                run_name=cfg.run_name,
            )
            tracker.log_params(
                {
                    **cfg.to_dict(),
                    "train_games": len(train_dataset),
                    "val_games": len(val_dataset),
                }
            )

    optimized_metadata = None
    if optimized_active:
        assert train_layout is not None and val_layout is not None
        if optimized_remote:
            assert train_layout.repo is not None
            train_shards = list_optimized_shards(
                train_layout.repo,
                train_layout.source_revision,
                "train",
                motif_schema_hash=train_layout.motif_schema_hash,
                repo_revision=train_layout.repo_revision,
            )
            train_provenance = summarize_optimized_shards(train_shards)
        else:
            train_provenance = collect_optimized_provenance(train_layout)
        val_provenance = collect_optimized_provenance(val_layout)
        optimized_metadata = {
            "repo": train_layout.repo,
            "repo_revision": train_layout.repo_revision,
            "dir": cfg.optimized_dir,
            "source_revision": train_layout.source_revision,
            "motif_schema_hash": train_layout.motif_schema_hash,
            "read_features": train_layout.read_features,
            "train": train_provenance,
            "val": val_provenance,
        }
    else:
        train_provenance = collect_data_provenance(Path(train_dir))
        val_provenance = collect_data_provenance(Path(val_dir))
    git_commit = get_git_commit()

    def upload(path: Path, remote_name: str, step: int, best_loss: float) -> None:
        if not cfg.upload_bucket or world_rank != 0:
            return
        metadata = build_metadata(
            training_config=cfg.to_dict(),
            model_config=asdict(model_config),
            n_params=n_params,
            step=step,
            best_val_loss=best_loss,
            data_repo=cfg.data_repo,
            data_limit_gb=cfg.data_limit_gb,
            train_provenance=train_provenance,
            val_provenance=val_provenance,
            git_commit=git_commit,
            optimized=optimized_metadata,
        )
        upload_checkpoint(
            path,
            bucket_id=cfg.upload_bucket,
            remote_name=remote_name,
            metadata=metadata,
            prefix=cfg.upload_prefix,
        )
        if tracker is not None:
            tracker.log_artifact(path)
        log(
            f"rank={world_rank} uploaded {remote_name} to "
            f"{cfg.upload_bucket}/{cfg.upload_prefix}"
        )
        return

    checkpoint_dir = Path(cfg.checkpoint_dir)
    if world_rank == 0:
        checkpoint_dir.mkdir(parents=True, exist_ok=True)

    def autocast():
        return torch.autocast(
            device_type=device.type, dtype=torch.bfloat16, enabled=bf16
        )

    train_iter = iter(train_loader)
    model.train()
    running_loss = 0.0
    running_count = 0
    running_components: dict[str, float] = {}
    latest_eval: dict | None = None
    start = time.time()
    loss_config = cfg.auxiliary_config()
    if world_size > 1 and (loss_config.inv_weight > 0 or loss_config.nce_weight > 0):
        raise ValueError(
            "context-removal invariance/InfoNCE require num_training_workers=1; "
            "set inv_weight=0 and nce_weight=0 for multi-worker DDP"
        )
    target_generator = torch.Generator(device=device).manual_seed(cfg.seed)
    if world_rank == 0:
        log(
            "masking weights: "
            f"rect={cfg.p_rect:.2f} skip_gram={cfg.p_skip_gram:.2f} "
            f"random={cfg.p_random:.2f} board={cfg.p_board:.2f} "
            f"span={cfg.p_span:.2f}"
        )
        log(
            "loss weights: "
            f"mlm={loss_config.mlm_weight:.3f} inv={loss_config.inv_weight:.3f} "
            f"var={loss_config.var_weight:.3f} cov={loss_config.cov_weight:.3f} "
            f"alone_var={loss_config.alone_var_weight:.3f} "
            f"alone_cov={loss_config.alone_cov_weight:.3f} "
            f"nce={loss_config.nce_weight:.3f} warmup={loss_config.warmup_steps}"
        )
        if loss_config.nce_weight == 0:
            log("InfoNCE disabled (nce_weight=0)")

    for step in range(start_step + 1, cfg.steps + 1):
        try:
            batch = next(train_iter)
        except StopIteration:
            train_iter = iter(train_loader)
            batch = next(train_iter)

        batch = move_batch_to_device(batch, device)
        with autocast():
            loss, components = compute_training_loss(
                model,
                batch,
                loss_config,
                step=step,
                generator=target_generator,
            )
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip)
        optimizer.step()
        scheduler.step()

        running_loss += loss.item()
        running_count += 1
        for key, value in components.items():
            running_components[key] = running_components.get(key, 0.0) + value.item()

        if step % cfg.log_every == 0:
            elapsed = time.time() - start
            tokens_per_step = cfg.batch_size * cfg.max_seq_len
            avg_loss = reduce_metric(running_loss / running_count)
            component_means = {
                f"{key}_loss": reduce_metric(value / running_count)
                for key, value in sorted(running_components.items())
            }
            tokens_per_second = tokens_per_step * cfg.log_every / elapsed
            log(
                f"step={step} loss={avg_loss:.4f} "
                + " ".join(
                    f"{key}={value:.4f}"
                    for key, value in sorted(component_means.items())
                )
                + f" lr={scheduler.get_last_lr()[0]:.2e} "
                f"tokens/s={tokens_per_second:.0f}"
            )
            if tracker is not None:
                tracker.log_metrics(
                    {
                        "loss": avg_loss,
                        **component_means,
                        "lr": scheduler.get_last_lr()[0],
                        "tokens_per_second": tokens_per_second,
                    },
                    step=step,
                )

        extras: dict = {}
        if step % cfg.eval_every == 0 or step == cfg.steps:
            val_loss, val_acc = evaluate(
                model, val_loader, device, cfg.eval_batches, bf16
            )
            val_loss = reduce_metric(val_loss)
            val_acc = reduce_metric(val_acc)
            log(f"step={step} val_loss={val_loss:.4f} val_acc={val_acc:.4f}")
            extras = {"val_loss": val_loss, "val_acc": val_acc}
            if tracker is not None:
                tracker.log_metrics(
                    {"val_loss": val_loss, "val_acc": val_acc}, step=step
                )
            if world_rank == 0:
                token_rank = token_effective_rank(
                    raw_model,
                    val_loader,
                    device,
                    cfg.eval_batches,
                    bf16,
                    max_tokens=cfg.token_rank_tokens,
                    seed=cfg.seed,
                )
                log(f"step={step} token_rank_effective={token_rank:.2f}")
                extras["token_rank_effective"] = token_rank
                if tracker is not None:
                    tracker.log_metrics({"token_rank_effective": token_rank}, step=step)
                if retrieval_benchmark is not None:
                    retrieval_metrics = evaluate_retrieval(
                        raw_model,
                        retrieval_benchmark,
                        device,
                        batch_size=cfg.retrieval_batch_size,
                    )
                    log(
                        f"step={step} "
                        + " ".join(
                            f"retrieval_{key}={value:.4f}"
                            for key, value in sorted(retrieval_metrics.items())
                        )
                    )
                    extras.update(
                        {
                            f"retrieval_{key}": value
                            for key, value in retrieval_metrics.items()
                        }
                    )
                    if tracker is not None:
                        tracker.log_metrics(
                            {
                                f"retrieval_{key}": float(value)
                                for key, value in retrieval_metrics.items()
                            },
                            step=step,
                        )
            if cfg.full_eval and world_rank == 0:
                metrics = full_eval(
                    raw_model,
                    val_games,
                    device,
                    windows=cfg.eval_batches,
                    batch_size=cfg.batch_size,
                    max_seq_len=cfg.max_seq_len,
                    max_segments=cfg.n_segments,
                    pool_size=cfg.eval_pool_size,
                    counterfactual_n=cfg.eval_counterfactual,
                    seed=cfg.seed,
                    plot_dir=checkpoint_dir,
                    examples_dir=checkpoint_dir,
                )
                payload = {"step": step, **metrics}
                write_eval_artifacts(checkpoint_dir, payload)
                latest_eval = payload
                if tracker is not None:
                    tracker.log_metrics(
                        {
                            key: float(value)
                            for key, value in metrics.items()
                            if isinstance(value, (int, float))
                        },
                        step=step,
                    )
                extras["full_eval"] = metrics
            if val_loss < best_val_loss:
                best_val_loss = val_loss
                if world_rank == 0:
                    path = checkpoint_dir / "best.pt"
                    save_checkpoint(path, raw_model, model_config, step, extras)
                    log(f"saved best checkpoint to {path} (val_loss={val_loss:.4f})")
                    upload(path, f"best_step{step}", step, best_val_loss)

        if step % cfg.save_every == 0 or step == cfg.steps:
            avg_loss = running_loss / max(1, running_count)
            metrics = {"step": step, "train_loss": avg_loss}
            metrics.update(
                {
                    key: value
                    for key, value in extras.items()
                    if isinstance(value, (int, float))
                }
            )
            with tempfile.TemporaryDirectory() as tmpdir:
                checkpoint = None
                if world_rank == 0:
                    save_extra: dict = {
                        "optimizer_state": optimizer.state_dict(),
                        "scheduler_state": scheduler.state_dict(),
                        "best_val_loss": best_val_loss,
                    }
                    if latest_eval is not None:
                        save_extra["full_eval"] = {
                            key: value
                            for key, value in latest_eval.items()
                            if key != "step"
                        }
                    save_extra.update(
                        {
                            key: value
                            for key, value in extras.items()
                            if key != "full_eval"
                        }
                    )
                    save_checkpoint(
                        Path(tmpdir) / "checkpoint.pt",
                        raw_model,
                        model_config,
                        step,
                        save_extra,
                    )
                    local_last = checkpoint_dir / "last.pt"
                    save_checkpoint(
                        local_last, raw_model, model_config, step, save_extra
                    )
                    log(f"saved full checkpoint to {local_last}")
                    upload(local_last, "last", step, best_val_loss)
                    checkpoint = Checkpoint.from_directory(tmpdir)
                train.report(metrics, checkpoint=checkpoint)

        if step % cfg.log_every == 0:
            running_loss = 0.0
            running_count = 0
            running_components = {}
            start = time.time()

    if tracker is not None:
        tracker.end()
    return
