from __future__ import annotations

import argparse
import json
import os
import sys
import time
from collections.abc import Callable, Mapping
from dataclasses import asdict, replace
from pathlib import Path
from typing import cast

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader

from src.dataset.token_stream import (
    CLS,
    EMPTY,
    PIECE_BASE,
    TURN_WHITE,
    resolve_max_segments,
)
from src.evaluation.eval_suite import full_eval
from src.evaluation.retrieval import evaluate_retrieval, load_benchmark
from src.modeling.autoencoder.config import AttentionAutoencoderConfig
from src.modeling.factory import (
    ARCH_ATTENTION_AUTOENCODER,
    build_model,
    model_config_from_dict,
)
from src.modeling.masking import MaskingConfig
from src.modeling.perceiver.config import PerceiverIOConfig
from src.modeling.transformer import TransformerConfig
from src.modeling.varlen import FLASH_AVAILABLE, select_varlen_backend
from src.training.checkpoint_hub import (
    build_metadata,
    collect_data_provenance,
    collect_optimized_provenance,
    summarize_optimized_shards,
    upload_checkpoint,
    upload_file,
    upload_log,
)
from src.training.distributed import (
    LAUNCH_ENV,
    average_scalars,
    barrier,
    context_from_env,
    global_batch_size,
    gradient_sync_context,
    init_distributed,
    launched_by_torchrun,
    per_rank_batch_size,
    resolve_device_count,
    strip_devices_flag,
    torchrun_argv,
    wrap_ddp,
)
from src.training.hf_data import download_split
from src.training.optimized_data import (
    OptimizedLayout,
    list_optimized_shards,
    resolve_optimized_source,
)
from src.training.loop import (
    NceCollapseGuard,
    apply_compile,
    evaluate,
    format_system_snapshot,
    get_git_commit,
    latent_swap_delta,
    limit_gpu_memory,
    lr_lambda,
    make_logger,
    periodic_checkpoint_plan,
    reconstruction_breakdown,
    save_checkpoint,
    scheduler_start_epoch,
    system_snapshot,
    token_effective_rank,
    use_fused_adamw,
    write_eval_artifacts,
)
from src.training.mlflow_tracker import MLflowTracker, resolve_tracking_uri
from src.training.hard_negatives import (
    collect_hard_negatives,
    write_hard_negatives,
)
from src.training.grad_probe import gradient_balance
from src.training.motif_loss import MotifLossConfig
from src.training.motif_probe import motif_probe
from src.training.objectives import AuxiliaryLossConfig, compute_training_loss
from src.training.preflight import check_dependencies
from src.training.window_dataset import (
    StreamingWindowDataset,
    WindowDataset,
    WindowDatasetConfig,
    TOKEN_WEIGHT_PRESETS,
    load_game_pool,
    load_optimized_game_pool,
    collate_windows,
    move_batch_to_device,
    optimized_unigram_counts,
    remote_optimized_unigram_counts,
    remote_unigram_counts,
    streaming_unigram_counts,
    token_weights,
    unigram_counts,
)


_ARCH_MODEL_DEFAULTS = {
    "transformer": {
        "d_model": 512,
        "n_layers": 8,
        "n_heads": 16,
        "d_ff": 2048,
        "n_decoder_layers": None,
        "latent_dim": None,
    },
    "perceiver_io": {
        "d_model": 512,
        "n_layers": 8,
        "n_heads": 16,
        "d_ff": 2048,
        "n_decoder_layers": 2,
        "latent_dim": None,
    },
    ARCH_ATTENTION_AUTOENCODER: {
        "d_model": 512,
        "n_layers": 8,
        "n_heads": 8,
        "d_ff": 1024,
        "n_decoder_layers": 4,
        "latent_dim": 256,
        "dca": True,
        "dca_locations": "both",
        "dca_past_layers_k": 2,
        "dca_variant": "dca",
        "grad_checkpointing": True,
        "loss_chunks": 8,
    },
}


def resolve_model_args(args: argparse.Namespace) -> None:
    """Fill architecture-specific model sizes left unset on the CLI.

    Command-line values always win; unset flags fall back to the preset for
    the selected architecture, so ``--model-arch attention_autoencoder`` alone
    builds the 8:4 production recipe.
    """
    defaults = _ARCH_MODEL_DEFAULTS[args.model_arch]
    for name, value in defaults.items():
        if getattr(args, name) is None:
            setattr(args, name, value)
    return


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train masked stream transformer")
    parser.add_argument("--train-dir", default="data/processed/train")
    parser.add_argument("--val-dir", default="data/processed/test")
    parser.add_argument(
        "--data-repo",
        default=None,
        help="HuggingFace dataset repo id; when set, train/val data is "
        "snapshot-downloaded from it and the dirs above are ignored",
    )
    parser.add_argument(
        "--data-cache",
        default=None,
        help="Cache directory for hub downloads (default: HF cache)",
    )
    parser.add_argument(
        "--data-limit-gb",
        type=float,
        default=None,
        help="Size budget for the train split download (test split is always "
        "downloaded in full); only used with --data-repo",
    )
    parser.add_argument(
        "--stream-shards",
        action="store_true",
        help="Fetch train shards from --data-repo on demand and delete each "
        "after decoding, keeping disk use bounded (requires --streaming); "
        "ignores --data-limit-gb",
    )
    parser.add_argument(
        "--stream-shard-cache",
        default="data/hf-shards",
        help="Local directory for temporarily downloaded train shards in lazy "
        "shard mode (default: data/hf-shards)",
    )
    parser.add_argument(
        "--optimized-repo",
        default=None,
        help="Optimized token+feature dataset repo; enables optimized mode",
    )
    parser.add_argument(
        "--optimized-repo-revision",
        default=None,
        help="Pinned revision of the optimized repo (default: main)",
    )
    parser.add_argument(
        "--optimized-dir",
        default=None,
        help="Local optimized snapshot root; mutually exclusive with --optimized-repo",
    )
    parser.add_argument(
        "--optimized-cache",
        dest="optimized_cache_dir",
        default="data/hf-optimized",
        help="Local cache for streamed optimized shards (default: data/hf-optimized)",
    )
    parser.add_argument(
        "--source-revision",
        default=None,
        help="Source revision pinned in the optimized token/feature paths",
    )
    parser.add_argument(
        "--motif-schema-hash",
        default=None,
        help="Feature schema hash; required when features are read",
    )
    parser.add_argument(
        "--read-features",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Read motif features alongside tokens (default: enabled)",
    )
    parser.add_argument(
        "--upload-bucket",
        default=None,
        help="HF bucket id (e.g. patrickfrank1/chesspos-checkpoints); when "
        "set, checkpoints + metadata sidecars are uploaded there",
    )
    parser.add_argument(
        "--upload-prefix",
        default="checkpoints",
        help="Path prefix inside the upload bucket (default: checkpoints)",
    )
    parser.add_argument(
        "--mlflow-uri",
        default=None,
        help="MLflow tracking server URI; falls back to MLFLOW_TRACKING_URI "
        "env var; tracking is disabled when neither is set",
    )
    parser.add_argument(
        "--mlflow-experiment",
        default="chesspos",
        help="MLflow experiment name (default: chesspos)",
    )
    parser.add_argument(
        "--run-name",
        default=None,
        help="MLflow run name (default: auto-generated)",
    )
    parser.add_argument("--checkpoint-dir", default="data/models")
    parser.add_argument("--resume", default=None)
    parser.add_argument(
        "--no-resume-data-skip",
        action="store_true",
        help="On resume, start the data stream from the beginning instead of "
        "fast-forwarding it to the checkpoint step; useful when fast-forwarding "
        "would be expensive",
    )
    parser.add_argument("--steps", type=int, default=10_000)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--weight-decay", type=float, default=0.01)
    parser.add_argument("--warmup", type=int, default=500)
    parser.add_argument("--grad-clip", type=float, default=1.0)
    parser.add_argument(
        "--nce-guard-threshold",
        type=float,
        default=0.0,
        help="Stop when NCE exceeds this after a healthy period; 0 disables",
    )
    parser.add_argument(
        "--nce-guard-patience",
        type=int,
        default=2,
        help="Consecutive logged intervals above the NCE threshold before stopping",
    )
    parser.add_argument(
        "--nce-guard-arm-below",
        type=float,
        default=1.0,
        help="NCE must fall below this value before the collapse guard arms",
    )
    parser.add_argument(
        "--model-arch",
        choices=("transformer", "perceiver_io", ARCH_ATTENTION_AUTOENCODER),
        default="transformer",
        help="Foundation model architecture (default: transformer)",
    )
    parser.add_argument(
        "--d-model",
        type=int,
        default=None,
        help="Model width (default: 512)",
    )
    parser.add_argument(
        "--n-layers",
        type=int,
        default=None,
        help="Encoder layers (default: 8 transformer/perceiver, 6 autoencoder)",
    )
    parser.add_argument(
        "--n-heads",
        type=int,
        default=None,
        help="Attention heads (default: 16)",
    )
    parser.add_argument(
        "--d-ff",
        type=int,
        default=None,
        help="Feed-forward width (default: 2048 transformer/perceiver, "
        "1024 autoencoder)",
    )
    parser.add_argument("--dropout", type=float, default=0.1)
    parser.add_argument("--max-seq-len", type=int, default=2048)
    parser.add_argument(
        "--max-segments",
        type=int,
        default=None,
        help="Segment capacity; defaults to the maximum that fits in "
        "--max-seq-len and is clamped to that bound",
    )
    parser.add_argument("--n-content-latents", type=int, default=16)
    parser.add_argument("--n-state-latents", type=int, default=1)
    parser.add_argument("--n-local-latent-layers", type=int, default=2)
    parser.add_argument("--n-cross-segment-layers", type=int, default=2)
    parser.add_argument(
        "--n-decoder-layers",
        type=int,
        default=None,
        help="Decoder layers (default: 2 perceiver, 4 autoencoder)",
    )
    parser.add_argument(
        "--content-readout",
        choices=("attention", "first_latent"),
        default="attention",
    )
    parser.add_argument("--decoder-reconstruction-weight", type=float, default=0.0)
    parser.add_argument(
        "--latent-dim",
        type=int,
        default=None,
        help="Autoencoder window bottleneck width (default: 256)",
    )
    parser.add_argument(
        "--dca",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="DeepCrossAttention routing (default: on for the autoencoder)",
    )
    parser.add_argument(
        "--dca-locations",
        choices=("encoder", "decoder", "both"),
        default=None,
        help="Which module routes; 'both' is two independent stacks and no "
        "connection crosses the bottleneck",
    )
    parser.add_argument(
        "--dca-past-layers-k",
        type=int,
        default=None,
        help="Recent stack slots per block; 0 keeps the full stack",
    )
    parser.add_argument(
        "--dca-variant",
        choices=("dca", "grn"),
        default=None,
        help="'dca' composes q/k/v separately; 'grn' feeds one composed input",
    )
    parser.add_argument(
        "--grad-checkpointing",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Recompute block activations in backward (default: on for the "
        "autoencoder)",
    )
    parser.add_argument(
        "--grad-accum-steps",
        type=int,
        default=1,
        help="Micro-batches accumulated per optimizer step",
    )
    parser.add_argument(
        "--loss-chunks",
        type=int,
        default=None,
        help="Slices over supervised tokens when scoring the vocab head; bounds "
        "the largest reconstruction-loss activation (default: 8 for the "
        "autoencoder, 1 elsewhere)",
    )
    parser.add_argument(
        "--memory-fraction",
        type=float,
        default=0.95,
        help="Cap this process's share of the CUDA device so an OOM raises "
        "instead of killing the box (0 disables; default 0.95)",
    )
    parser.add_argument(
        "--require-flash",
        action="store_true",
        help="Fail at startup unless the flash-attn varlen kernel is usable",
    )
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument(
        "--devices",
        default="1",
        help="GPUs to train on: an integer, or 'auto' for every visible GPU. "
        "Values above 1 re-launch the process under torchrun; --batch-size is "
        "then the global batch, split evenly over the ranks",
    )
    parser.add_argument(
        "--ddp-find-unused-params",
        action="store_true",
        help="Let DDP tolerate parameters that miss a backward pass (slower)",
    )
    parser.add_argument("--log-every", type=int, default=20)
    parser.add_argument("--eval-every", type=int, default=1_000)
    parser.add_argument("--eval-batches", type=int, default=20)
    parser.add_argument("--save-every", type=int, default=2_000)
    parser.add_argument(
        "--full-eval", action=argparse.BooleanOptionalAction, default=True
    )
    parser.add_argument("--eval-pool-size", type=int, default=1024)
    parser.add_argument(
        "--eval-pool-games",
        type=int,
        default=8192,
        help="Maximum validation games retained in the bounded prefetched "
        "eval pool (the full test split is never materialized)",
    )
    parser.add_argument("--eval-counterfactual", type=int, default=256)
    parser.add_argument(
        "--prefetch-shards",
        type=int,
        default=2,
        help="Shards preloaded ahead for training and validation streaming "
        "(0 disables). Bounds the decoded-shard cache.",
    )
    parser.add_argument(
        "--prefetch-factor",
        type=int,
        default=4,
        help="Batches prefetched per DataLoader worker",
    )
    parser.add_argument(
        "--no-pin-memory",
        action="store_true",
        help="Disable pinned memory for host-to-device batch transfers",
    )
    parser.add_argument(
        "--no-freq-weighting",
        action="store_true",
        help="Disable inverse-unigram-frequency loss weighting",
    )
    parser.add_argument(
        "--streaming",
        action="store_true",
        help=(
            "Stream training windows shard by shard instead of preloading the "
            "whole train split into memory (validation uses a bounded, "
            "prefetched eval pool)"
        ),
    )
    parser.add_argument(
        "--shuffle-buffer",
        type=int,
        default=0,
        help="Number of games held in the streaming shuffle buffer (0 disables; "
        "only used with --streaming)",
    )
    parser.add_argument(
        "--freq-cap",
        type=float,
        default=100.0,
        help="Cap on inverse-frequency loss weights (most frequent token = 1.0)",
    )
    parser.add_argument(
        "--token-weight-preset",
        choices=TOKEN_WEIGHT_PRESETS,
        default="invfreq",
        help="Per-token loss weights: 'invfreq' uses unigram counts with "
        "--freq-cap; 'balanced-v1' uses the fixed empty/piece/state table and "
        "skips the count pass",
    )
    parser.add_argument("--bf16", action="store_true")
    parser.add_argument("--compile", action="store_true")
    parser.add_argument("--log-file", default=None)
    parser.add_argument("--seed", type=int, default=17)
    parser.add_argument(
        "--retrieval-benchmark",
        default=None,
        help="Frozen retrieval benchmark directory or HuggingFace dataset repo id",
    )
    parser.add_argument("--retrieval-benchmark-revision", default=None)
    parser.add_argument("--retrieval-batch-size", type=int, default=128)
    parser.add_argument("--token-rank-tokens", type=int, default=4096)
    _masking_defaults = MaskingConfig()
    parser.add_argument(
        "--p-random",
        type=float,
        default=0.0,
        help="Probability weight for random-token masking mode",
    )
    parser.add_argument(
        "--p-board",
        type=float,
        default=0.0,
        help="Probability weight for whole-board masking mode",
    )
    parser.add_argument(
        "--p-span",
        type=float,
        default=0.0,
        help="Probability weight for span masking mode",
    )
    parser.add_argument(
        "--p-single",
        type=float,
        default=0.15,
        help="Probability of sampling a one-position window (default 0.15)",
    )
    parser.add_argument(
        "--p-few",
        type=float,
        default=0.09,
        help="Probability of sampling a 2-12 position window (default 0.09); "
        "single + few windows below min_context_segments get the clean motif view",
    )
    parser.add_argument(
        "--p-rect",
        type=float,
        default=None,
        help="Probability weight for harder rectangle masking "
        "(default 0.3, mixed with 0.7 skip-gram)",
    )
    parser.add_argument(
        "--rect-min-rate",
        type=float,
        default=_masking_defaults.rect_min_rate,
        help="Minimum fraction of board squares masked by rectangles",
    )
    parser.add_argument(
        "--rect-max-rate",
        type=float,
        default=_masking_defaults.rect_max_rate,
        help="Maximum fraction of board squares masked by rectangles",
    )
    parser.add_argument(
        "--rect-min-side",
        type=int,
        default=_masking_defaults.rect_min_side,
    )
    parser.add_argument(
        "--rect-max-side",
        type=int,
        default=_masking_defaults.rect_max_side,
    )
    parser.add_argument(
        "--no-rect-sync",
        action="store_false",
        dest="rect_synchronize",
        help="Mask independent rectangles per segment instead of the same squares",
    )
    parser.add_argument(
        "--p-skip-gram",
        type=float,
        default=None,
        help="Probability weight for skip-gram style masking (default 0.7); "
        "hide 50-90%% of whole boards",
    )
    parser.add_argument(
        "--skip-gram-unmask-rate",
        type=float,
        default=None,
        help="Fixed fraction of boards left visible in skip-gram mode. "
        "Omit to sample uniformly from the visible range below",
    )
    parser.add_argument(
        "--skip-gram-min-visible",
        type=float,
        default=_masking_defaults.skip_gram_min_visible,
        help="Minimum fraction of boards left visible in skip-gram mode",
    )
    parser.add_argument(
        "--skip-gram-max-visible",
        type=float,
        default=_masking_defaults.skip_gram_max_visible,
        help="Maximum fraction of boards left visible in skip-gram mode",
    )
    parser.add_argument("--mlm-weight", type=float, default=1.0)
    parser.add_argument(
        "--visible-identity-weight",
        type=float,
        default=0.0,
        help="Weight for predicting visible content tokens from the isolated "
        "content trunk (practical alternative; 0 disables)",
    )
    parser.add_argument("--inv-weight", type=float, default=0.5)
    parser.add_argument("--var-weight", type=float, default=1.0)
    parser.add_argument("--cov-weight", type=float, default=0.1)
    parser.add_argument("--nce-weight", type=float, default=0.1)
    parser.add_argument("--nce-temperature", type=float, default=0.1)
    parser.add_argument("--alone-var-weight", type=float, default=1.0)
    parser.add_argument("--alone-cov-weight", type=float, default=0.1)
    parser.add_argument(
        "--alone-targets-per-window",
        type=int,
        default=4,
        help="Fully visible target segments per window for invariance/InfoNCE",
    )
    parser.add_argument("--vicreg-gamma", type=float, default=1.0)
    parser.add_argument("--vicreg-eps", type=float, default=1e-4)
    parser.add_argument(
        "--aux-warmup",
        type=int,
        default=200,
        help="Steps over which auxiliary loss weights ramp from 0 to target",
    )
    parser.add_argument(
        "--content-pooling",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Use square-token (content) pooling for retrieval and contrastive losses "
        "(default: enabled; disable with --no-content-pooling)",
    )
    parser.add_argument(
        "--supcon",
        action="store_true",
        help="Use multi-positive SupCon instead of window/alone InfoNCE",
    )
    parser.add_argument(
        "--temporal-radius",
        type=int,
        default=3,
        help=(
            "Ply radius for same-game SupCon positives and target clustering; "
            "farther pairs are ignored"
        ),
    )
    parser.add_argument(
        "--opening-ply-threshold",
        type=int,
        default=30,
        help="Segments before this ply are never selected as SupCon targets",
    )
    parser.add_argument("--hard-negative-top-k", type=int, default=100)
    parser.add_argument("--aux-material-weight", type=float, default=0.0)
    parser.add_argument("--aux-piece-count-weight", type=float, default=0.0)
    parser.add_argument("--aux-phase-weight", type=float, default=0.0)
    parser.add_argument("--aux-turn-weight", type=float, default=0.0)
    parser.add_argument("--aux-castle-weight", type=float, default=0.0)
    parser.add_argument("--aux-ep-weight", type=float, default=0.0)
    parser.add_argument(
        "--motif",
        action="store_true",
        help="Enable the P1 per-position motif readout and metadata heads",
    )
    parser.add_argument(
        "--motif-hidden",
        type=int,
        default=512,
        help="Width of the shared P1 trunk (default 512)",
    )
    parser.add_argument(
        "--motif-weight",
        type=float,
        default=0.9,
        help="Share of the auxiliary budget assigned to motifs (default 0.9)",
    )
    parser.add_argument(
        "--motif-meta-weight",
        type=float,
        default=0.1,
        help="Share of the auxiliary budget assigned to game metadata (default 0.1)",
    )
    parser.add_argument(
        "--motif-alpha",
        type=float,
        default=0.5,
        help="Final reconstruction/auxiliary share (default 0.5 = 50/50)",
    )
    parser.add_argument(
        "--motif-alpha-warmup",
        type=int,
        default=2_000,
        help="Steps over which the auxiliary share ramps to --motif-alpha",
    )
    parser.add_argument(
        "--motif-min-segments",
        type=int,
        default=8,
        help="Windows below this position count get the clean short-view pass",
    )
    parser.add_argument(
        "--motif-numeric-scale",
        type=float,
        default=10.0,
        help="Divisor applied to numeric motif targets before MSE",
    )
    parser.add_argument(
        "--motif-min-ply-result",
        type=int,
        default=10,
        help="Minimum window start ply before the result loss applies",
    )
    parser.add_argument(
        "--motif-calibrate-batches",
        type=int,
        default=4,
        help="Validation batches used to measure --motif-recon-scale and "
        "--motif-aux-scale before training (0 disables)",
    )
    parser.add_argument(
        "--motif-recon-scale",
        type=float,
        default=1.0,
        help="Frozen reconstruction-loss normaliser for the 50/50 split",
    )
    parser.add_argument(
        "--motif-aux-scale",
        type=float,
        default=1.0,
        help="Frozen auxiliary-loss normaliser for the 50/50 split",
    )
    parser.add_argument(
        "--motif-input",
        choices=("latent", "position"),
        default="latent",
        help="Motif readout features: the window latent or pooled per-position "
        "encoder hidden states (default: latent)",
    )
    parser.add_argument(
        "--motif-supervise-held-out",
        action="store_true",
        help="Train on the ten formerly held-out motifs instead of excluding "
        "them from the loss and the probe macro",
    )
    parser.add_argument(
        "--no-motif-short-clean",
        action="store_false",
        dest="motif_short_clean",
        help="Disable the clean second encoder pass for short windows",
    )
    parser.add_argument(
        "--grad-probe-every",
        type=int,
        default=0,
        help="Log the Gate G1 reconstruction/auxiliary gradient balance every N "
        "steps (0 disables)",
    )
    parser.add_argument(
        "--grad-probe-rows",
        type=int,
        default=8,
        help="Rows of the current batch used for the gradient probe",
    )
    parser.add_argument(
        "--motif-probe-batches",
        type=int,
        default=4,
        help="Validation batches scored by the motif AUC probe at each "
        "evaluation (0 disables)",
    )
    args = parser.parse_args()
    resolve_model_args(args)
    return args


def full_reconstruction_weights(args: argparse.Namespace) -> bool:
    """Whether the dataset should weight every position, not only masked ones."""
    return getattr(args, "model_arch", None) == ARCH_ATTENTION_AUTOENCODER


def dataset_token_weights(
    args: argparse.Namespace, *, counts_supplier: Callable[[], np.ndarray]
) -> np.ndarray | None:
    """Resolve the per-token loss weights for the training dataset.

    Returns ``None`` when weighting is disabled. ``balanced-v1`` is a fixed
    table, so its ``counts_supplier`` is never called — this skips the remote or
    streaming unigram pass entirely.
    """
    if args.no_freq_weighting:
        return None
    if args.token_weight_preset == "invfreq":
        return token_weights("invfreq", counts_supplier(), cap=args.freq_cap)
    return token_weights(args.token_weight_preset)


def describe_token_weights(preset: str, weights: np.ndarray) -> str:
    """Compact log line for the resolved per-token table."""
    return (
        f"per-token loss weighting: preset={preset} "
        f"empty={weights[EMPTY]:.1f} pawn={weights[PIECE_BASE]:.1f} "
        f"knight={weights[PIECE_BASE + 1]:.1f} "
        f"bishop={weights[PIECE_BASE + 2]:.1f} "
        f"rook={weights[PIECE_BASE + 3]:.1f} "
        f"queen={weights[PIECE_BASE + 4]:.1f} "
        f"king={weights[PIECE_BASE + 5]:.1f} "
        f"state={weights[TURN_WHITE]:.1f} cls={weights[CLS]:.1f}"
    )


def view_helpers(
    raw_model: nn.Module, args: argparse.Namespace
) -> tuple[Callable | None, Callable | None, Callable | None]:
    """Resolve the pooled-view callables used by the training objectives.

    Returns ``(content_hidden_fn, encode_views_fn, encode_views_alone_fn)``.
    The visible-identity objective trains on the content trunk and disables
    the view pools; architectures without ``encode_views`` (the window
    autoencoder) leave them unset so the reconstruction-only objective cannot
    call a missing helper.
    """
    encode_views = getattr(raw_model, "encode_views", None)
    content_hidden_fn = None
    if args.visible_identity_weight > 0:
        content_hidden = cast(Callable, raw_model.content_hidden_states)
        content_hidden_fn = (
            torch.compile(content_hidden, dynamic=True)
            if args.compile
            else content_hidden
        )
        encode_views_fn = None
    elif encode_views is None:
        encode_views_fn = None
    else:
        encode_views_fn = (
            torch.compile(encode_views, dynamic=True) if args.compile else encode_views
        )
    encode_views_alone_fn = getattr(raw_model, "encode_views_alone", encode_views)
    return content_hidden_fn, encode_views_fn, encode_views_alone_fn


def masking_config(args: argparse.Namespace) -> MaskingConfig:
    """Build the MaskingConfig implied by the parsed masking args.

    Defaults are the rect/skip-gram mixture. Setting either p_rect or
    p_skip_gram explicitly zeroes the other unless both are provided; legacy
    modes (random/board/span) zero both when selected on their own.
    """
    defaults = MaskingConfig()
    explicit_rect = args.p_rect is not None
    explicit_skip = args.p_skip_gram is not None
    legacy = bool(args.p_random or args.p_board or args.p_span)

    if explicit_rect:
        p_rect = args.p_rect
    elif legacy or explicit_skip:
        p_rect = 0.0
    else:
        p_rect = defaults.p_rect

    if explicit_skip:
        p_skip_gram = args.p_skip_gram
    elif legacy or explicit_rect:
        p_skip_gram = 0.0
    else:
        p_skip_gram = defaults.p_skip_gram

    args.p_rect = p_rect
    args.p_skip_gram = p_skip_gram
    return MaskingConfig(
        p_random=args.p_random,
        p_board=args.p_board,
        p_span=args.p_span,
        p_rect=p_rect,
        p_skip_gram=p_skip_gram,
        rect_min_rate=args.rect_min_rate,
        rect_max_rate=args.rect_max_rate,
        rect_min_side=args.rect_min_side,
        rect_max_side=args.rect_max_side,
        rect_synchronize=args.rect_synchronize,
        skip_gram_unmask_rate=args.skip_gram_unmask_rate,
        skip_gram_min_visible=args.skip_gram_min_visible,
        skip_gram_max_visible=args.skip_gram_max_visible,
    )


def restore_motif_scales(
    checkpoint: Mapping[str, object], args: argparse.Namespace
) -> bool:
    """Reuse the motif scales stored in a checkpoint after a resume.

    Recalibrating on resume would silently change the objective's balance
    mid-run, so a resumed run keeps the scales measured before training.
    """
    scales = checkpoint.get("motif_scales")
    if not isinstance(scales, dict):
        return False
    args.motif_recon_scale = float(scales["recon"])
    args.motif_aux_scale = float(scales["aux"])
    args.motif_calibrate_batches = 0
    return True


def validation_dataset_config(
    args: argparse.Namespace,
    games,
    feature_fields: dict,
) -> WindowDatasetConfig:
    """Validation windows must follow the same length sampling as training.

    The window-length probabilities are CLI settings; using the class defaults
    here silently evaluates a different distribution when a run changes
    ``--p-single`` or ``--p-few``.
    """
    return WindowDatasetConfig(
        games=games,
        max_seq_len=args.max_seq_len,
        max_segments=args.max_segments,
        p_single=args.p_single,
        p_few=args.p_few,
        masking=masking_config(args),
        seed=args.seed,
        full_reconstruction_weights=full_reconstruction_weights(args),
        **feature_fields,
    )


def auxiliary_config(args: argparse.Namespace) -> AuxiliaryLossConfig:
    """Build the weighted loss configuration from parsed args."""
    if getattr(args, "model_arch", None) == ARCH_ATTENTION_AUTOENCODER:
        # The autoencoder is trained by full-sequence reconstruction alone.
        # VICReg/InfoNCE need per-segment views the window bottleneck does not
        # produce, and a hard bottleneck already rules out trivial collapse.
        motif = None
        if getattr(args, "motif", False):
            motif = MotifLossConfig(
                motif_weight=args.motif_weight,
                metadata_weight=args.motif_meta_weight,
                alpha=args.motif_alpha,
                alpha_warmup=args.motif_alpha_warmup,
                short_clean=args.motif_short_clean,
                min_segments=args.motif_min_segments,
                numeric_scale=args.motif_numeric_scale,
                min_ply_for_result=args.motif_min_ply_result,
                recon_scale=args.motif_recon_scale,
                aux_scale=args.motif_aux_scale,
                supervise_held_out=getattr(args, "motif_supervise_held_out", False),
            )
        return AuxiliaryLossConfig(
            mlm_weight=args.mlm_weight,
            visible_identity_weight=0.0,
            inv_weight=0.0,
            var_weight=0.0,
            cov_weight=0.0,
            nce_weight=0.0,
            alone_var_weight=0.0,
            alone_cov_weight=0.0,
            material_weight=0.0,
            piece_count_weight=0.0,
            phase_weight=0.0,
            turn_weight=0.0,
            castle_weight=0.0,
            ep_weight=0.0,
            warmup_steps=0,
            content_pooling=False,
            motif=motif,
        )
    return AuxiliaryLossConfig(
        mlm_weight=args.mlm_weight,
        visible_identity_weight=args.visible_identity_weight,
        inv_weight=args.inv_weight,
        var_weight=args.var_weight,
        cov_weight=args.cov_weight,
        nce_weight=args.nce_weight,
        nce_temperature=args.nce_temperature,
        alone_var_weight=args.alone_var_weight,
        alone_cov_weight=args.alone_cov_weight,
        alone_targets_per_window=args.alone_targets_per_window,
        vicreg_gamma=args.vicreg_gamma,
        vicreg_eps=args.vicreg_eps,
        warmup_steps=args.aux_warmup,
        content_pooling=args.content_pooling,
        use_supcon=args.supcon,
        temporal_radius=args.temporal_radius,
        opening_ply_threshold=args.opening_ply_threshold,
        material_weight=args.aux_material_weight,
        piece_count_weight=args.aux_piece_count_weight,
        phase_weight=args.aux_phase_weight,
        turn_weight=args.aux_turn_weight,
        castle_weight=args.aux_castle_weight,
        ep_weight=args.aux_ep_weight,
    )


def calibrate_motif_scales(
    model: nn.Module,
    loader,
    config: AuxiliaryLossConfig,
    device: torch.device,
    batches: int,
    *,
    context=None,
    log=print,
) -> AuxiliaryLossConfig:
    """Measure reconstruction/auxiliary reference scales on a frozen batch.

    The 50/50 split is nominal until both terms start near 1.0. This runs the
    initial model over a few validation batches with the final ``alpha`` and
    replaces the two normalisers with the measured means.
    """
    if config.motif is None or batches <= 0 or config.motif.alpha <= 0:
        return config
    if config.motif.motif_weight + config.motif.metadata_weight <= 0:
        return config
    recon_total = 0.0
    aux_total = 0.0
    count = 0
    was_training = model.training
    model.train()
    with torch.no_grad():
        for batch in loader:
            if count >= batches:
                break
            batch = move_batch_to_device(batch, device)
            _, components = compute_training_loss(
                model,
                batch,
                config,
                step=config.motif.alpha_warmup,
            )
            recon_total += float(components["mlm"].item())
            aux_total += float(components["aux"].item())
            count += 1
    if was_training:
        model.train()
    else:
        model.eval()
    if count == 0:
        return config
    recon_scale = max(recon_total / count, 1e-6)
    aux_scale = max(aux_total / count, 1e-6)
    if context is not None and context.enabled:
        means = average_scalars(
            {"recon": recon_scale, "aux": aux_scale}, context, device
        )
        recon_scale = means["recon"]
        aux_scale = means["aux"]
    log(
        f"motif scale calibration batches={count} "
        f"recon={recon_scale:.4f} aux={aux_scale:.4f}"
    )
    return replace(
        config,
        motif=replace(
            config.motif,
            recon_scale=recon_scale,
            aux_scale=aux_scale,
        ),
    )


def streaming_train_config(
    args: argparse.Namespace,
    data_dir: str,
    start_step: int,
    batch_size: int | None = None,
    rank: int = 0,
    world_size: int = 1,
    optimized: OptimizedLayout | None = None,
) -> WindowDatasetConfig:
    """Build the streaming train dataset config, resuming the data stream.

    With ``start_step > 0`` each DataLoader worker fast-forwards its
    deterministic stream to the position the checkpoint left off, so a
    resumed run continues on fresh data instead of replaying from the start.
    ``--no-resume-data-skip`` disables the fast-forward and replays from the
    start.

    In lazy shard mode (``--stream-shards``) the train shards are listed from
    the Hub and fetched/deleted one at a time instead of being downloaded up
    front. In optimized mode the reader is pointed at the token and feature
    trees instead of the legacy ``packed`` split.
    """
    lazy = getattr(args, "stream_shards", False)
    optimized_fields: dict = {}
    if optimized is not None:
        remote = optimized.repo is not None
        optimized_fields = {
            "optimized_repo": optimized.repo if remote else None,
            "optimized_dir": "" if remote else str(optimized.root),
            "optimized_repo_revision": optimized.repo_revision,
            "optimized_cache_dir": getattr(
                args, "optimized_cache_dir", "data/hf-optimized"
            ),
            "source_revision": optimized.source_revision,
            "motif_schema_hash": optimized.motif_schema_hash,
            "read_features": optimized.read_features,
        }
    return WindowDatasetConfig(
        data_dir=data_dir,
        max_seq_len=args.max_seq_len,
        max_segments=args.max_segments,
        p_single=args.p_single,
        p_few=args.p_few,
        masking=masking_config(args),
        seed=args.seed,
        shuffle_buffer=args.shuffle_buffer,
        prefetch_shards=args.prefetch_shards,
        full_reconstruction_weights=full_reconstruction_weights(args),
        resume_step=0 if args.no_resume_data_skip else start_step,
        batch_size=args.batch_size if batch_size is None else batch_size,
        accum_steps=args.grad_accum_steps,
        num_workers=args.num_workers,
        rank=rank,
        world_size=world_size,
        remote_repo=args.data_repo if lazy and optimized is None else None,
        remote_split=optimized.split if optimized is not None else "train",
        remote_cache_dir=args.stream_shard_cache if lazy else "data/hf-shards",
        **optimized_fields,
    )


def optimized_requested(args: argparse.Namespace) -> bool:
    """True when the CLI selected the optimized token+feature dataset."""
    return bool(
        getattr(args, "optimized_repo", None) or getattr(args, "optimized_dir", None)
    )


def resolve_optimized_data(
    args: argparse.Namespace, log=None
) -> tuple[OptimizedLayout, OptimizedLayout, bool]:
    """Resolve optimized train/val layouts from the CLI args."""
    max_bytes = (
        None if args.data_limit_gb is None else int(args.data_limit_gb * 1024**3)
    )
    source = resolve_optimized_source(
        optimized_repo=args.optimized_repo,
        optimized_dir=args.optimized_dir,
        source_revision=args.source_revision,
        motif_schema_hash=args.motif_schema_hash,
        read_features=args.read_features,
        repo_revision=args.optimized_repo_revision,
        cache_dir=args.optimized_cache_dir,
        streaming=bool(args.streaming),
        max_bytes=max_bytes,
        log=log,
    )
    return source.train, source.val, source.remote


def resolve_data_dirs(args: argparse.Namespace, log=None) -> tuple[Path, Path]:
    """Resolve train/val data directories from args.

    With ``--data-repo`` both splits are snapshot-downloaded (train bounded
    by ``--data-limit-gb``, test always in full); otherwise the local
    ``--train-dir`` / ``--val-dir`` paths are used unchanged. With
    ``--stream-shards`` the train split is not downloaded: only the test
    split is fetched, and train data is streamed lazily from the Hub.
    """
    if getattr(args, "stream_shards", False):
        if args.data_repo is None:
            raise ValueError("--stream-shards requires --data-repo")
        if not getattr(args, "streaming", False):
            raise ValueError("--stream-shards requires --streaming")
        val_dir = download_split(
            args.data_repo, "test", cache_dir=args.data_cache, log=log
        )
        cache_dir = getattr(args, "stream_shard_cache", "data/hf-shards")
        return Path(cache_dir), val_dir
    if args.data_repo is None:
        return Path(args.train_dir), Path(args.val_dir)
    max_bytes = (
        None if args.data_limit_gb is None else int(args.data_limit_gb * 1024**3)
    )
    train_dir = download_split(
        args.data_repo,
        "train",
        cache_dir=args.data_cache,
        max_bytes=max_bytes,
        log=log,
    )
    val_dir = download_split(args.data_repo, "test", cache_dir=args.data_cache, log=log)
    return train_dir, val_dir


def main() -> None:
    args = parse_args()
    check_dependencies()
    args.max_segments = resolve_max_segments(
        args.max_seq_len, args.max_segments, clamp=True
    )
    if args.motif:
        if args.model_arch != ARCH_ATTENTION_AUTOENCODER:
            raise SystemExit("--motif is only supported by the attention autoencoder")
        if not args.read_features:
            raise SystemExit("--motif requires --read-features")
        if not (args.optimized_repo or args.optimized_dir):
            raise SystemExit(
                "--motif requires the optimized token+feature dataset "
                "(--optimized-repo or --optimized-dir)"
            )
    context = context_from_env()
    if not context.enabled:
        requested = resolve_device_count(args.devices)
        if requested > 1 and not launched_by_torchrun():
            if not torch.cuda.is_available():
                raise SystemExit("--devices > 1 requires CUDA")
            if requested > torch.cuda.device_count():
                raise SystemExit(
                    f"--devices {requested} requested but only "
                    f"{torch.cuda.device_count()} GPU(s) are visible"
                )
            env = {**os.environ, LAUNCH_ENV: "1"}
            argv = torchrun_argv(
                requested, passthrough=strip_devices_flag(sys.argv[1:])
            )
            os.execvpe(sys.executable, argv, env)
    context = init_distributed()
    if context.enabled:
        if not torch.cuda.is_available():
            raise SystemExit("multi-process training requires CUDA")
        torch.cuda.set_device(context.local_rank)

    device = (
        torch.device("cuda", context.local_rank)
        if torch.cuda.is_available()
        else torch.device("cpu")
    )
    rank_batch = per_rank_batch_size(args.batch_size, context.world_size)
    log = make_logger(args.log_file) if context.is_primary else (lambda message: None)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.set_float32_matmul_precision("high")
    bf16 = args.bf16 and device.type == "cuda"
    if limit_gpu_memory(args.memory_fraction, device):
        if context.is_primary:
            log(f"capping process memory at {args.memory_fraction:.0%} of {device}")
    if context.enabled:
        log(
            f"distributed rank={context.rank}/{context.world_size} "
            f"device={device} global_batch={args.batch_size} "
            f"per_rank_batch={rank_batch} accum={args.grad_accum_steps}"
        )

    start_step = 0
    best_val_loss = float("inf")
    aux_heads = any(
        weight > 0
        for weight in (
            args.aux_material_weight,
            args.aux_piece_count_weight,
            args.aux_phase_weight,
            args.aux_turn_weight,
            args.aux_castle_weight,
            args.aux_ep_weight,
        )
    )
    if args.resume:
        checkpoint = torch.load(args.resume, map_location="cpu", weights_only=False)
        model_config = model_config_from_dict(checkpoint["model_config"])
        args.model_arch = getattr(model_config, "arch", "transformer")
        start_step = checkpoint["step"]
        best_val_loss = checkpoint.get(
            "best_val_loss", checkpoint.get("val_loss", float("inf"))
        )
        log(
            f"resuming from {args.resume} step={start_step} "
            f"best_val_loss={best_val_loss:.4f}"
        )
        if restore_motif_scales(checkpoint, args):
            log(
                "restored motif scales: "
                f"recon={args.motif_recon_scale:.4f} "
                f"aux={args.motif_aux_scale:.4f}"
            )
    elif args.model_arch == "perceiver_io":
        model_config = PerceiverIOConfig(
            d_model=args.d_model,
            n_layers=args.n_layers,
            n_heads=args.n_heads,
            d_ff=args.d_ff,
            dropout=args.dropout,
            max_seq_len=args.max_seq_len,
            max_segments=args.max_segments,
            n_content_latents=args.n_content_latents,
            n_state_latents=args.n_state_latents,
            n_local_latent_layers=args.n_local_latent_layers,
            n_cross_segment_layers=args.n_cross_segment_layers,
            n_decoder_layers=args.n_decoder_layers,
            content_readout=args.content_readout,
            decoder_reconstruction_weight=args.decoder_reconstruction_weight,
            content_pooling=args.content_pooling,
            aux_heads=aux_heads,
        )
    elif args.model_arch == ARCH_ATTENTION_AUTOENCODER:
        model_config = AttentionAutoencoderConfig(
            d_model=args.d_model,
            n_layers=args.n_layers,
            n_heads=args.n_heads,
            d_ff=args.d_ff,
            dropout=args.dropout,
            max_seq_len=args.max_seq_len,
            max_segments=args.max_segments,
            latent_dim=args.latent_dim,
            n_decoder_layers=args.n_decoder_layers,
            dca=args.dca,
            dca_locations=args.dca_locations,
            dca_past_layers_k=args.dca_past_layers_k,
            dca_variant=args.dca_variant,
            grad_checkpointing=args.grad_checkpointing,
            loss_chunks=args.loss_chunks,
            motif_head=args.motif,
            motif_hidden=args.motif_hidden,
            motif_input=args.motif_input,
            motif_schema_hash=args.motif_schema_hash,
        )
    else:
        model_config = TransformerConfig(
            d_model=args.d_model,
            n_layers=args.n_layers,
            n_heads=args.n_heads,
            d_ff=args.d_ff,
            dropout=args.dropout,
            max_seq_len=args.max_seq_len,
            max_segments=args.max_segments,
            content_pooling=args.content_pooling,
            aux_heads=aux_heads,
        )

    if isinstance(model_config, AttentionAutoencoderConfig) and model_config.motif_head:
        args.motif = True

    model: nn.Module = build_model(model_config).to(device)
    raw_model: nn.Module = model
    model = apply_compile(model, args.compile)
    model = wrap_ddp(
        model,
        context,
        device=device,
        find_unused_parameters=args.ddp_find_unused_params,
    )
    # Keep dropout and auxiliary masking decorrelated across ranks now that the
    # model parameters have been constructed identically.
    torch.manual_seed(args.seed + context.rank)
    content_hidden_fn, encode_views_fn, encode_views_alone_fn = view_helpers(
        raw_model, args
    )
    n_params = sum(p.numel() for p in raw_model.parameters())
    attention_backend = select_varlen_backend(
        is_cuda=device.type == "cuda",
        dtype=torch.bfloat16 if bf16 else torch.float32,
        head_dim=args.d_model // args.n_heads,
    )
    log(
        f"device={device} params={n_params / 1e6:.2f}M bf16={bf16} "
        f"compile={args.compile} flash={FLASH_AVAILABLE} "
        f"attention={attention_backend} "
        f"grad_checkpointing={getattr(model_config, 'grad_checkpointing', False)} "
        f"loss_chunks={getattr(model_config, 'loss_chunks', 1)}"
    )
    if attention_backend == "native" and args.dropout > 0:
        log(
            f"note: native varlen attention ignores attention dropout "
            f"(dropout={args.dropout}); residual/FFN dropout still apply"
        )
    if args.require_flash and not (FLASH_AVAILABLE and device.type == "cuda"):
        raise SystemExit(
            "--require-flash needs CUDA and the flash-attn varlen kernel "
            f"(flash_available={FLASH_AVAILABLE}, device={device.type})"
        )

    optimized_active = optimized_requested(args)
    train_layout: OptimizedLayout | None = None
    val_layout: OptimizedLayout | None = None
    optimized_remote = False
    if optimized_active:
        if not args.streaming:
            raise ValueError("optimized data requires --streaming")
        train_layout, val_layout, optimized_remote = resolve_optimized_data(
            args, log=log
        )
        train_dataset = StreamingWindowDataset(
            streaming_train_config(
                args,
                data_dir="",
                start_step=start_step,
                batch_size=rank_batch,
                rank=context.rank,
                world_size=context.world_size,
                optimized=train_layout,
            )
        )
        if optimized_remote:
            assert train_layout.repo is not None
            repo_id = train_layout.repo
            weights = dataset_token_weights(
                args,
                counts_supplier=lambda: remote_optimized_unigram_counts(
                    repo_id,
                    train_layout.source_revision,
                    split="train",
                    motif_schema_hash=train_layout.motif_schema_hash,
                    repo_revision=train_layout.repo_revision,
                    read_features=train_layout.read_features,
                    cache_dir=train_layout.root.as_posix(),
                    log=log,
                    cache_path=train_layout.root / "unigram_counts.npz",
                ),
            )
        else:
            weights = dataset_token_weights(
                args,
                counts_supplier=lambda: optimized_unigram_counts(
                    train_layout.root,
                    train_layout.source_revision,
                    split="train",
                    motif_schema_hash=train_layout.motif_schema_hash,
                    read_features=train_layout.read_features,
                    log=log,
                ),
            )
        train_dataset.config.unigram_weights = weights
        if weights is not None:
            log(describe_token_weights(args.token_weight_preset, weights))
        log(f"loading optimized val split from {val_layout.root} ...")
        val_games = load_optimized_game_pool(
            val_layout,
            args.eval_pool_games,
            prefetch_shards=args.prefetch_shards,
        )
        log(
            f"optimized data repo={train_layout.repo or args.optimized_dir} "
            f"source_revision={train_layout.source_revision} "
            f"schema={train_layout.motif_schema_hash} "
            f"read_features={train_layout.read_features} "
            f"train_shards={len(getattr(train_dataset, 'shards', []))} "
            f"val_games={len(val_games)}"
        )
    else:
        train_dir, val_dir = resolve_data_dirs(args, log=log)
        if args.streaming:
            train_dataset = StreamingWindowDataset(
                streaming_train_config(
                    args,
                    data_dir=str(train_dir),
                    start_step=start_step,
                    batch_size=rank_batch,
                    rank=context.rank,
                    world_size=context.world_size,
                )
            )
            if getattr(args, "stream_shards", False):
                weights = dataset_token_weights(
                    args,
                    counts_supplier=lambda: remote_unigram_counts(
                        args.data_repo,
                        split="train",
                        cache_dir=args.stream_shard_cache,
                        log=log,
                        cache_path=Path(args.stream_shard_cache) / "unigram_counts.npz",
                    ),
                )
            else:
                weights = dataset_token_weights(
                    args,
                    counts_supplier=lambda: streaming_unigram_counts(
                        str(train_dir), log=log
                    ),
                )
            train_dataset.config.unigram_weights = weights
            if weights is not None:
                log(describe_token_weights(args.token_weight_preset, weights))
        else:
            train_dataset = WindowDataset(
                WindowDatasetConfig(
                    data_dir=str(train_dir),
                    max_seq_len=args.max_seq_len,
                    max_segments=args.max_segments,
                    p_single=args.p_single,
                    p_few=args.p_few,
                    masking=masking_config(args),
                    full_reconstruction_weights=full_reconstruction_weights(args),
                    rank=context.rank,
                    world_size=context.world_size,
                )
            )
            weights = dataset_token_weights(
                args, counts_supplier=lambda: unigram_counts(train_dataset.games)
            )
            train_dataset.config.unigram_weights = weights
            if weights is not None:
                log(describe_token_weights(args.token_weight_preset, weights))
        log(f"loading val split from {val_dir} ...")
        val_games = load_game_pool(
            Path(val_dir),
            args.eval_pool_games,
            prefetch_shards=args.prefetch_shards,
        )
        log(
            f"loaded {len(val_games)} val games "
            f"(pool cap={args.eval_pool_games}, "
            f"prefetch_shards={args.prefetch_shards})"
        )
    val_feature_fields: dict = {}
    if optimized_active:
        assert val_layout is not None
        val_feature_fields = {
            "motif_schema_hash": val_layout.motif_schema_hash,
            "read_features": val_layout.read_features,
        }
    val_dataset = WindowDataset(
        validation_dataset_config(args, val_games, val_feature_fields)
    )
    if optimized_active:
        log(
            f"optimized train shards={len(getattr(train_dataset, 'shards', []))} "
            f"val games={len(val_dataset)}"
        )
    elif getattr(args, "stream_shards", False):
        shards = getattr(train_dataset, "shards", [])
        log(f"train shards={len(shards)} (lazy fetch) val games={len(val_dataset)}")
    else:
        log(f"train games={len(train_dataset)} val games={len(val_dataset)}")

    retrieval_benchmark = None
    if args.retrieval_benchmark is not None:
        retrieval_benchmark = load_benchmark(
            args.retrieval_benchmark, revision=args.retrieval_benchmark_revision
        )
        log(
            "retrieval benchmark "
            f"positions={len(retrieval_benchmark.positions)} "
            f"near_queries={len(retrieval_benchmark.near_queries)} "
            f"strategic_queries="
            f"{sum(ids.size for ids in retrieval_benchmark.strategic_queries.values())}"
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
            "dir": args.optimized_dir,
            "source_revision": train_layout.source_revision,
            "motif_schema_hash": train_layout.motif_schema_hash,
            "read_features": train_layout.read_features,
            "train": train_provenance,
            "val": val_provenance,
        }
    elif getattr(args, "stream_shards", False):
        remote_shards = getattr(train_dataset, "remote_shards", [])
        train_provenance = {
            "remote_repo": args.data_repo,
            "remote_split": "train",
            "shards": [
                {"path": path, "size": size, "games": 0} for path, size in remote_shards
            ],
            "total_bytes": sum(size for _, size in remote_shards),
            "total_games": 0,
        }
        val_provenance = collect_data_provenance(Path(val_dir))
    else:
        train_provenance = collect_data_provenance(Path(train_dir))
        val_provenance = collect_data_provenance(Path(val_dir))
    git_commit = get_git_commit()

    tracking_uri = resolve_tracking_uri(args.mlflow_uri)
    tracker = MLflowTracker(
        enabled=tracking_uri is not None and context.is_primary,
        tracking_uri=tracking_uri,
        experiment=args.mlflow_experiment,
        run_name=args.run_name,
    )
    tracker.log_params(
        {**vars(args), "train_games": len(train_dataset), "val_games": len(val_dataset)}
    )

    def make_metadata(step: int, best_loss: float) -> dict:
        return build_metadata(
            training_config=dict(vars(args)),
            model_config=asdict(model_config),
            n_params=n_params,
            step=step,
            best_val_loss=best_loss,
            data_repo=args.data_repo,
            data_limit_gb=args.data_limit_gb,
            train_provenance=train_provenance,
            val_provenance=val_provenance,
            git_commit=git_commit,
            optimized=optimized_metadata,
        )

    def upload(path: Path, remote_name: str, step: int, best_loss: float) -> None:
        if not context.is_primary or not args.upload_bucket:
            return
        metadata = make_metadata(step, best_loss)
        upload_checkpoint(
            path,
            bucket_id=args.upload_bucket,
            remote_name=remote_name,
            metadata=metadata,
            prefix=args.upload_prefix,
        )
        if args.log_file and Path(args.log_file).exists():
            upload_log(
                Path(args.log_file),
                bucket_id=args.upload_bucket,
                prefix=args.upload_prefix,
            )
        tracker.log_artifact(path)
        log(f"uploaded {remote_name} to {args.upload_bucket}/{args.upload_prefix}")
        return

    pin_memory = not args.no_pin_memory and device.type == "cuda"
    train_loader = DataLoader(
        train_dataset,
        batch_size=rank_batch,
        shuffle=not args.streaming,
        num_workers=args.num_workers,
        collate_fn=collate_windows,
        drop_last=True,
        persistent_workers=args.num_workers > 0,
        pin_memory=pin_memory,
        prefetch_factor=args.prefetch_factor if args.num_workers > 0 else None,
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=rank_batch,
        shuffle=False,
        num_workers=args.num_workers,
        collate_fn=collate_windows,
        persistent_workers=args.num_workers > 0,
        pin_memory=pin_memory,
        prefetch_factor=args.prefetch_factor if args.num_workers > 0 else None,
    )

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=args.lr,
        weight_decay=args.weight_decay,
        fused=use_fused_adamw(device),
    )
    has_scheduler_state = bool(args.resume and "scheduler_state" in checkpoint)
    for group in optimizer.param_groups:
        group.setdefault("initial_lr", args.lr)
    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer,
        lambda step: lr_lambda(step, args.warmup, args.steps),
        last_epoch=scheduler_start_epoch(start_step, has_scheduler_state),
    )

    if args.resume:
        raw_model.load_state_dict(checkpoint["model_state"])
        if "optimizer_state" in checkpoint:
            optimizer.load_state_dict(checkpoint["optimizer_state"])
        if has_scheduler_state:
            scheduler.load_state_dict(checkpoint["scheduler_state"])
        log(
            f"lr schedule: peak={args.lr:.2e} total_steps={args.steps} "
            f"start_step={start_step}"
        )

    checkpoint_dir = Path(args.checkpoint_dir)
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
    latest_metrics: dict = {}

    def save_last_checkpoint(step: int) -> None:
        if not context.is_primary:
            return
        path = checkpoint_dir / "last.pt"
        save_extra = {
            "optimizer_state": optimizer.state_dict(),
            "scheduler_state": scheduler.state_dict(),
            "best_val_loss": best_val_loss,
            "token_weight_preset": args.token_weight_preset,
            "token_weights": None if weights is None else weights.tolist(),
            "motif_scales": (
                None
                if loss_config.motif is None
                else {
                    "recon": float(loss_config.motif.recon_scale),
                    "aux": float(loss_config.motif.aux_scale),
                }
            ),
        }
        if latest_eval is not None:
            save_extra["full_eval"] = {
                key: value for key, value in latest_eval.items() if key != "step"
            }
        save_extra.update(latest_metrics)
        save_checkpoint(
            path,
            raw_model,
            model_config,
            step,
            save_extra,
        )
        log(f"saved full checkpoint to {path}")
        upload(path, "last", step, best_val_loss)
        return

    start = time.time()
    loss_config = auxiliary_config(args)
    if args.motif and args.motif_calibrate_batches > 0:
        loss_config = calibrate_motif_scales(
            model,
            val_loader,
            loss_config,
            device,
            args.motif_calibrate_batches,
            context=context,
            log=log,
        )
    if loss_config.motif is not None:
        log(
            "motif scales: "
            f"recon={loss_config.motif.recon_scale:.4f} "
            f"aux={loss_config.motif.aux_scale:.4f} "
            f"alpha={loss_config.motif.alpha:.3f} "
            f"warmup={loss_config.motif.alpha_warmup}"
        )
    target_generator = torch.Generator(device=device).manual_seed(
        args.seed + context.rank
    )
    log(
        "masking weights: "
        f"rect={args.p_rect:.2f} skip_gram={args.p_skip_gram:.2f} "
        f"random={args.p_random:.2f} board={args.p_board:.2f} "
        f"span={args.p_span:.2f}"
    )
    log(
        "loss weights: "
        f"mlm={loss_config.mlm_weight:.3f} "
        f"visible_identity={loss_config.visible_identity_weight:.3f} "
        f"inv={loss_config.inv_weight:.3f} "
        f"var={loss_config.var_weight:.3f} cov={loss_config.cov_weight:.3f} "
        f"nce={loss_config.nce_weight:.3f} warmup={loss_config.warmup_steps}"
    )
    if loss_config.nce_weight == 0:
        log("InfoNCE disabled (nce_weight=0)")
    nce_guard = None
    if args.nce_guard_threshold > 0:
        nce_guard = NceCollapseGuard(
            threshold=args.nce_guard_threshold,
            patience=args.nce_guard_patience,
            arm_below=args.nce_guard_arm_below,
        )
        log(
            f"NCE collapse guard enabled: threshold={args.nce_guard_threshold} "
            f"patience={args.nce_guard_patience} "
            f"arm_below={args.nce_guard_arm_below}"
        )

    accum_steps = max(1, args.grad_accum_steps)
    for step in range(start_step + 1, args.steps + 1):
        micro_batches = []
        for _ in range(accum_steps):
            try:
                batch = next(train_iter)
            except StopIteration:
                train_iter = iter(train_loader)
                batch = next(train_iter)
            micro_batches.append(
                move_batch_to_device(batch, device, non_blocking=pin_memory)
            )

        optimizer.zero_grad(set_to_none=True)
        step_loss = 0.0
        for index, batch in enumerate(micro_batches):
            sync = gradient_sync_context(
                model,
                accumulate=context.enabled and index < len(micro_batches) - 1,
            )
            with sync, autocast():
                loss, components = compute_training_loss(
                    model,
                    batch,
                    loss_config,
                    step=step,
                    generator=target_generator,
                    encode_views_fn=encode_views_fn,
                    encode_views_alone_fn=encode_views_alone_fn,
                    content_hidden_fn=content_hidden_fn,
                )
            (loss / accum_steps).backward()
            step_loss += loss.item() / accum_steps
            for key, value in components.items():
                running_components[key] = (
                    running_components.get(key, 0.0) + value.item() / accum_steps
                )
        running_loss += step_loss
        running_count += 1

        torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
        optimizer.step()
        scheduler.step()

        if (
            args.grad_probe_every > 0
            and step % args.grad_probe_every == 0
            and context.is_primary
            and loss_config.motif is not None
            and loss_config.motif.alpha_at(step) > 0
        ):
            # The step already consumed these gradients; releasing them leaves
            # room for the probe's own graph.
            optimizer.zero_grad(set_to_none=True)
            probe_metrics = gradient_balance(
                raw_model,
                micro_batches[0],
                loss_config,
                step,
                max_rows=args.grad_probe_rows,
                bf16=bf16,
            )
            log(
                f"step={step} "
                + " ".join(
                    f"grad_{key}={value:.4g}"
                    for key, value in sorted(probe_metrics.items())
                )
            )
            tracker.log_metrics(
                {f"grad_{key}": value for key, value in probe_metrics.items()},
                step=step,
            )

        if step % args.log_every == 0:
            elapsed = time.time() - start
            tokens_per_step = (
                global_batch_size(args.batch_size, accum_steps) * args.max_seq_len
            )
            tokens_per_second = tokens_per_step * args.log_every / elapsed
            local_means = {
                "loss": running_loss / running_count,
                **{
                    f"{key}_loss": value / running_count
                    for key, value in running_components.items()
                },
            }
            means = average_scalars(local_means, context, device)
            avg_loss = means.pop("loss")
            component_means = means
            log(
                f"step={step} loss={avg_loss:.4f} "
                + " ".join(
                    f"{key}={value:.4f}"
                    for key, value in sorted(component_means.items())
                )
                + f" lr={scheduler.get_last_lr()[0]:.2e} "
                f"tokens/s={tokens_per_second:.0f}"
            )
            log(f"step={step} system {format_system_snapshot(system_snapshot())}")
            tracker.log_metrics(
                {
                    "loss": avg_loss,
                    **component_means,
                    "lr": scheduler.get_last_lr()[0],
                    "tokens_per_second": tokens_per_second,
                },
                step=step,
            )
            if nce_guard is not None and "nce_loss" in component_means:
                nce_value = component_means["nce_loss"]
                if nce_guard.update(nce_value):
                    if context.is_primary:
                        log(
                            f"step={step} NCE collapse guard tripped: "
                            f"nce_loss={nce_value:.4f} "
                            f"threshold={args.nce_guard_threshold} "
                            f"patience={args.nce_guard_patience}; stopping"
                        )
                        sentinel = checkpoint_dir / "NCE_COLLAPSE"
                        sentinel.write_text(
                            json.dumps(
                                {
                                    "step": step,
                                    "nce_loss": nce_value,
                                    "threshold": args.nce_guard_threshold,
                                    "patience": args.nce_guard_patience,
                                }
                            )
                            + "\n",
                            encoding="utf-8",
                        )
                        emergency = checkpoint_dir / "nce_guard.pt"
                        save_checkpoint(
                            emergency,
                            raw_model,
                            model_config,
                            step,
                            {
                                "optimizer_state": optimizer.state_dict(),
                                "scheduler_state": scheduler.state_dict(),
                                "best_val_loss": best_val_loss,
                            },
                        )
                        log(f"saved NCE guard checkpoint to {emergency}")
                        tracker.end()
                    barrier(context)
                    return
            running_loss = 0.0
            running_count = 0
            running_components = {}
            start = time.time()

        actions = periodic_checkpoint_plan(
            step,
            steps=args.steps,
            save_every=args.save_every,
            eval_every=args.eval_every,
        )
        if actions.save_before_eval:
            save_last_checkpoint(step)
        if actions.evaluate and not context.is_primary:
            barrier(context)
        if actions.evaluate and context.is_primary:
            val_loss, val_acc = evaluate(
                model,
                val_loader,
                device,
                args.eval_batches,
                bf16,
                full_reconstruction=args.model_arch == ARCH_ATTENTION_AUTOENCODER,
            )
            log(f"step={step} val_loss={val_loss:.4f} val_acc={val_acc:.4f}")
            extras = {"val_loss": val_loss, "val_acc": val_acc}
            extras["token_weight_preset"] = args.token_weight_preset
            extras["token_weights"] = None if weights is None else weights.tolist()
            tracker.log_metrics({"val_loss": val_loss, "val_acc": val_acc}, step=step)
            if args.model_arch == ARCH_ATTENTION_AUTOENCODER:
                breakdown = reconstruction_breakdown(
                    raw_model,
                    val_loader,
                    device,
                    args.eval_batches,
                    bf16,
                    token_weights=None if weights is None else weights.tolist(),
                )
                log(
                    f"step={step} "
                    + " ".join(f"{key}={value:.4f}" for key, value in breakdown.items())
                )
                extras.update(breakdown)
                tracker.log_metrics(breakdown, step=step)
                swap = latent_swap_delta(
                    raw_model, val_loader, device, args.eval_batches, bf16
                )
                log(
                    f"step={step} "
                    + " ".join(f"{key}={value:.4f}" for key, value in swap.items())
                )
                extras.update(swap)
                tracker.log_metrics(swap, step=step)
            token_rank = token_effective_rank(
                raw_model,
                val_loader,
                device,
                args.eval_batches,
                bf16,
                max_tokens=args.token_rank_tokens,
                seed=args.seed,
            )
            log(f"step={step} token_rank_effective={token_rank:.2f}")
            extras["token_rank_effective"] = token_rank
            tracker.log_metrics({"token_rank_effective": token_rank}, step=step)
            if loss_config.motif is not None and args.motif_probe_batches > 0:
                probe_batches = []
                for index, batch in enumerate(val_loader):
                    if index >= args.motif_probe_batches:
                        break
                    probe_batches.append(
                        move_batch_to_device(batch, device, non_blocking=pin_memory)
                    )
                motif_metrics = motif_probe(
                    raw_model,
                    probe_batches,
                    device,
                    bf16=bf16,
                    supervise_held_out=getattr(args, "motif_supervise_held_out", False),
                )
                log(
                    f"step={step} "
                    + " ".join(
                        f"motif_probe_{key}={value:.4f}"
                        for key, value in sorted(motif_metrics.items())
                    )
                )
                extras.update(
                    {
                        f"motif_probe_{key}": value
                        for key, value in motif_metrics.items()
                    }
                )
                tracker.log_metrics(
                    {
                        f"motif_probe_{key}": float(value)
                        for key, value in motif_metrics.items()
                    },
                    step=step,
                )
            if retrieval_benchmark is not None:
                retrieval_metrics = evaluate_retrieval(
                    raw_model,
                    retrieval_benchmark,
                    device,
                    batch_size=args.retrieval_batch_size,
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
                tracker.log_metrics(
                    {
                        f"retrieval_{key}": float(value)
                        for key, value in retrieval_metrics.items()
                    },
                    step=step,
                )
            if args.full_eval:
                metrics = full_eval(
                    raw_model,
                    val_games,
                    device,
                    windows=args.eval_batches,
                    batch_size=rank_batch,
                    max_seq_len=args.max_seq_len,
                    max_segments=args.max_segments,
                    pool_size=args.eval_pool_size,
                    counterfactual_n=args.eval_counterfactual,
                    seed=args.seed,
                    plot_dir=checkpoint_dir,
                    examples_dir=checkpoint_dir,
                    bf16=bf16,
                )
                examples_path = checkpoint_dir / "neighbor_examples.json"
                if examples_path.exists():
                    for example in json.loads(examples_path.read_text()):
                        top = example["neighbors"][0]
                        log(
                            f"step={step} neighbor query material="
                            f"{example['query_material']:+.0f} {example['query_fen']}"
                        )
                        log(
                            f"  top sim={top['similarity']:.3f} material="
                            f"{top['material']:+.0f} {top['fen']}"
                        )
                    log(
                        "step={step} neighbor board report saved to {path}".format(
                            step=step,
                            path=checkpoint_dir / "neighbor_examples.html",
                        )
                    )
                log(
                    f"step={step} eval plot saved to {checkpoint_dir / 'pca_phase.png'}"
                )
                payload = {"step": step, **metrics}
                write_eval_artifacts(checkpoint_dir, payload)
                latest_eval = payload
                tracker.log_metrics(
                    {
                        key: float(value)
                        for key, value in metrics.items()
                        if isinstance(value, (int, float))
                    },
                    step=step,
                )
                watch = [
                    "mlm_board_turn_acc",
                    "mlm_board_castle_acc",
                    "mlm_board_piece_acc",
                    "mlm_board_prior_baseline",
                    "mlm_random_piece_acc",
                    "mlm_span_piece_acc",
                    "mlm_rect_piece_acc",
                    "mlm_skip_gram_piece_acc",
                    "mean_top10_cosine",
                    "mean_random_pair_cosine",
                    "cos_to_move_child",
                    "cos_to_second_child",
                    "cos_to_corrupted",
                    "cos_to_random_position",
                    "test_r2_material",
                    "test_r2_material_ci_low",
                    "test_r2_material_ci_high",
                    "test_acc_side_to_move",
                    "pc1_piece_corr",
                    "pc1_piece_corr_ci_low",
                    "pc1_piece_corr_ci_high",
                    "pc2_piece_corr",
                    "pc2_piece_corr_ci_low",
                    "pc2_piece_corr_ci_high",
                ]
                log(
                    f"step={step} "
                    + " ".join(
                        f"{key}={metrics[key]:.4f}" for key in watch if key in metrics
                    )
                )
                extras["full_eval"] = metrics
            if args.model_arch != ARCH_ATTENTION_AUTOENCODER:
                hard_records = collect_hard_negatives(
                    raw_model,
                    batch,
                    loss_config,
                    step=step,
                    top_k=args.hard_negative_top_k,
                    generator=torch.Generator(device=device).manual_seed(
                        args.seed + step
                    ),
                )
                hard_path = write_hard_negatives(hard_records, checkpoint_dir, step)
                if hard_path is not None:
                    log(f"step={step} hard negatives saved to {hard_path}")
                    if args.upload_bucket:
                        upload_file(
                            hard_path,
                            bucket_id=args.upload_bucket,
                            remote_path=(
                                f"{args.upload_prefix}/hard_negatives/{hard_path.name}"
                            ),
                        )
            latest_metrics = {
                key: value for key, value in extras.items() if key != "full_eval"
            }
            if val_loss < best_val_loss:
                best_val_loss = val_loss
                path = checkpoint_dir / "best.pt"
                save_checkpoint(
                    path,
                    raw_model,
                    model_config,
                    step,
                    extras,
                )
                log(f"saved best checkpoint to {path} (val_loss={val_loss:.4f})")
                upload(path, f"best_step{step}", step, best_val_loss)
            barrier(context)

        if actions.save_after_eval:
            save_last_checkpoint(step)

    tracker.end()
    return


if __name__ == "__main__":
    main()
