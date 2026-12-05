"""Export fine-tuned puzzle-theme classifiers to browser-friendly ONNX.

The exported model keeps only the inference path used by the theme sweep:
the attention autoencoder encoder, its attention bottleneck, and the binary
classification head.  It takes one packed position per row:

    tokens: int64[batch, 69]   # CLS + 67 position tokens + SEP

and returns ``probability: float32[batch]``.

The model is deliberately exported through a dense-attention wrapper rather
than the training-time varlen path: varlen attention loops over Python lists of
sequence offsets, which is not traceable.  A single packed position has no
padding, so row-wise varlen attention is exactly dense attention.
"""

from __future__ import annotations

import argparse
import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import nn

from src.dataset.token_stream import CLS, SEP, SEGMENT_LEN
from src.modeling.factory import build_model, model_config_from_dict
from src.modeling.puzzle_classifier import PoolingClassifier, PoolingClassifierConfig

SEQ_LEN = SEGMENT_LEN + 2  # CLS + 67 position tokens + SEP
STRUCTURAL_SLOT = SEGMENT_LEN

THEMES = (
    "kingsideAttack",
    "crushing",
    "fork",
    "advancedPawn",
    "advantage",
    "hangingPiece",
    "discoveredAttack",
    "sacrifice",
)


@dataclass
class ExportContext:
    theme: str
    checkpoint: Path
    output_dir: Path
    calibration: Path | None = None


def single_position_ids() -> tuple[torch.Tensor, torch.Tensor]:
    """Constant segment and slot ids for a single packed position."""
    segment_ids = torch.zeros(SEQ_LEN, dtype=torch.long)
    segment_ids[-1] = 1
    slots = torch.full((SEQ_LEN,), STRUCTURAL_SLOT, dtype=torch.long)
    slots[1:-1] = torch.arange(SEGMENT_LEN, dtype=torch.long)
    return segment_ids, slots


class DenseClassifierExport(nn.Module):
    """Dense, traceable view of an autoencoder classifier.

    Parameters are shared with the loaded checkpoint modules; this wrapper only
    changes the attention implementation from varlen to dense.
    """

    def __init__(
        self,
        encoder: Any,
        head: PoolingClassifier,
        seq_len: int = SEQ_LEN,
    ) -> None:
        super().__init__()
        if seq_len != SEQ_LEN:
            raise ValueError(f"only seq_len={SEQ_LEN} is supported, got {seq_len}")
        self.encoder = encoder
        self.head = head
        segment_ids, slots = single_position_ids()
        self.register_buffer("segment_ids", segment_ids)
        self.register_buffer("slots", slots)
        return

    def forward(self, tokens: torch.Tensor) -> torch.Tensor:
        batch, seq_len = tokens.shape
        embedding = self.encoder.encoder.embedding
        x = embedding.token_embedding(tokens)
        x = x + embedding.segment_embedding(
            self.segment_ids.unsqueeze(0).expand(batch, -1)  # ty: ignore[not-callable]
        )
        x = x + embedding.slot_embedding(
            self.slots.unsqueeze(0).expand(batch, -1)  # ty: ignore[not-callable]
        )

        for block in self.encoder.encoder.blocks:
            x = self._block(block, x)

        x = self.encoder.encoder.ln_final(x)
        latent = self._bottleneck(x)
        logits = self.head(
            latent.unsqueeze(1),
            torch.ones((batch, 1), dtype=torch.bool, device=tokens.device),
        )
        return torch.sigmoid(logits)

    @staticmethod
    def _block(block: Any, x: torch.Tensor) -> torch.Tensor:
        batch, seq_len, d_model = x.shape
        h = block.ln_attn(x)
        qkv = block.qkv(h).view(batch, seq_len, 3, block.n_heads, block.head_dim)
        q, k, v = qkv.permute(2, 0, 3, 1, 4).unbind(0)
        scores = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(block.head_dim)
        weights = torch.softmax(scores, dim=-1)
        attended = (
            torch.matmul(weights, v).transpose(1, 2).reshape(batch, seq_len, d_model)
        )
        x = x + block.attn_out(attended)
        return x + block.ff(block.ln_ff(x))

    def _bottleneck(self, x: torch.Tensor) -> torch.Tensor:
        bottleneck = self.encoder.bottleneck
        gated = bottleneck.value(x) * torch.sigmoid(bottleneck.gate(x))
        scores = (bottleneck.key(x) * bottleneck.query).sum(dim=-1) / math.sqrt(
            bottleneck.d_model
        )
        weights = torch.softmax(scores, dim=-1)
        pooled = (weights.unsqueeze(-1) * gated).sum(dim=1)
        return bottleneck.norm(bottleneck.out(pooled))


def load_checkpoint(
    checkpoint: Path,
) -> tuple[DenseClassifierExport, dict[str, Any]]:
    payload = torch.load(checkpoint, map_location="cpu", weights_only=False)
    encoder = build_model(model_config_from_dict(payload["encoder_config"]))
    encoder.load_state_dict(payload["encoder_state"])
    head = PoolingClassifier(PoolingClassifierConfig(**payload["head_config"]))
    head.load_state_dict(payload["head_state"])
    model = DenseClassifierExport(encoder, head).eval()
    return model, payload


def random_tokens(count: int, seed: int = 17) -> torch.Tensor:
    """Synthetic but structurally valid single-position token rows."""
    generator = torch.Generator().manual_seed(seed)
    tokens = torch.empty((count, SEQ_LEN), dtype=torch.int32)
    tokens[:, 0] = CLS
    tokens[:, 1:-1] = torch.randint(
        4, 52, (count, SEGMENT_LEN), generator=generator, dtype=torch.int32
    )
    tokens[:, -1] = SEP
    return tokens


def sample_real_tokens(
    data_dir: Path,
    theme: str,
    count: int = 128,
    seed: int = 17,
) -> torch.Tensor:
    """Sample real single-position rows from the puzzle parquet shards."""
    import pyarrow.parquet as pq

    rows: list[np.ndarray] = []
    paths = sorted(data_dir.rglob("*.parquet"))
    if not paths:
        return random_tokens(count, seed)
    for path in paths:
        table = pq.read_table(path, columns=["packed", theme])
        values = table.column("packed").combine_chunks()
        offsets = np.asarray(values.offsets)
        flat = values.flatten().to_numpy(zero_copy_only=False).astype(np.int16)
        labels = table.column(theme).to_numpy(zero_copy_only=False)
        positives = np.flatnonzero(labels == 1)
        negatives = np.flatnonzero(labels == 0)
        rng = np.random.default_rng(seed)
        picks = np.concatenate(
            [
                rng.choice(positives, size=max(1, count // 4), replace=False)
                if positives.size
                else np.array([], dtype=np.int64),
                rng.choice(negatives, size=max(1, count - count // 4), replace=False)
                if negatives.size
                else np.array([], dtype=np.int64),
            ]
        )
        picks = rng.permutation(picks)
        for index in picks:
            stream = flat[offsets[index] : offsets[index + 1]]
            if stream.size < SEQ_LEN:
                continue
            rows.append(stream[:SEQ_LEN].astype(np.int16))
            if len(rows) >= count:
                return torch.from_numpy(np.stack(rows).astype(np.int32))
        if len(rows) >= count:
            break
    if not rows:
        return random_tokens(count, seed)
    return torch.from_numpy(np.stack(rows).astype(np.int32))


def torch_reference(model: nn.Module, tokens: torch.Tensor) -> np.ndarray:
    with torch.no_grad():
        return model(tokens).cpu().numpy()


def validate_onnx(
    path: Path,
    tokens: torch.Tensor,
    reference: np.ndarray,
    *,
    rtol: float,
    atol: float,
) -> dict[str, Any]:
    import onnxruntime as ort  # ty: ignore[import-not-found]

    session = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
    output = session.run(
        None, {session.get_inputs()[0].name: tokens.numpy().astype(np.int32)}
    )[0]
    output = np.asarray(output).reshape(-1)
    diff = np.abs(output - reference.reshape(-1))
    passed = bool(np.allclose(output, reference.reshape(-1), rtol=rtol, atol=atol))
    return {
        "passed": passed,
        "max_abs_diff": float(diff.max()) if diff.size else 0.0,
        "mean_abs_diff": float(diff.mean()) if diff.size else 0.0,
        "samples": int(diff.size),
    }


def export_fp32(model: nn.Module, path: Path) -> None:
    tokens = random_tokens(2)
    torch.onnx.export(
        model,
        (tokens,),
        str(path),
        input_names=["tokens"],
        output_names=["probability"],
        dynamic_axes={
            "tokens": {0: "batch"},
            "probability": {0: "batch"},
        },
        opset_version=17,
        do_constant_folding=True,
        dynamo=False,
    )
    return


def simplify(src: Path, dst: Path) -> bool:
    try:
        import onnx  # ty: ignore[import-not-found]
        from onnxsim import simplify as onnxsim_simplify  # ty: ignore[import-not-found]

        model = onnx.load(str(src))
        simplified, ok = onnxsim_simplify(model, check_n=0)
        if not ok:
            return False
        onnx.save(simplified, str(dst))
        return True
    except Exception as exc:  # pragma: no cover - depends on optional tooling
        print(f"  simplify skipped: {exc}")
        return False


def quantize_int8(src: Path, dst: Path) -> None:
    """Dynamic 8-bit quantization for the WASM CPU path.

    ``uint8`` activations are the ONNX Runtime Web recommendation.  The small
    classification head stays in float32: its pooling matmul has a 1-wide
    output that dynamic per-channel quantization cannot represent safely.
    """
    import onnx  # ty: ignore[import-not-found]
    from onnxruntime.quantization import (  # ty: ignore[import-not-found]
        QuantType,
        quantize_dynamic,
    )

    model = onnx.load(str(src))
    head_nodes = [
        node.name for node in model.graph.node if node.name.startswith("/head/")
    ]
    quantize_dynamic(
        str(src),
        str(dst),
        weight_type=QuantType.QUInt8,
        per_channel=True,
        reduce_range=False,
        nodes_to_exclude=head_nodes,
    )
    return


def convert_fp16(src: Path, dst: Path) -> None:
    import onnx  # ty: ignore[import-not-found]
    from onnxconverter_common import float16  # ty: ignore[import-not-found]

    model = onnx.load(str(src))
    converted = float16.convert_float_to_float16(model, keep_io_types=True)
    onnx.save(converted, str(dst))
    return


def load_calibration(path: Path | None) -> dict[str, Any] | None:
    if path is None or not path.exists():
        return None
    return json.loads(path.read_text())


def export_theme(context: ExportContext, args: argparse.Namespace) -> dict[str, Any]:
    theme_dir = context.output_dir / context.theme
    theme_dir.mkdir(parents=True, exist_ok=True)
    model, payload = load_checkpoint(context.checkpoint)

    real_tokens = sample_real_tokens(args.data_dir, context.theme, args.samples)
    random = random_tokens(args.samples)
    tokens = torch.cat([real_tokens, random], dim=0)
    reference = torch_reference(model, tokens)

    raw = theme_dir / f"{context.theme}.fp32.onnx"
    print(f"[{context.theme}] exporting {raw}")
    export_fp32(model, raw)

    optimized = theme_dir / f"{context.theme}.webgpu.fp32.onnx"
    if not simplify(raw, optimized):
        optimized.write_bytes(raw.read_bytes())

    artifacts: dict[str, Any] = {
        "theme": context.theme,
        "checkpoint": str(context.checkpoint),
        "checkpoint_metrics": payload.get("metrics"),
        "calibration": load_calibration(context.calibration),
        "input": {
            "name": "tokens",
            "dtype": "int32",
            "shape": ["batch", SEQ_LEN],
            "description": "CLS + 67 position tokens + SEP",
        },
        "output": {"name": "probability", "dtype": "float32", "shape": ["batch"]},
        "files": {},
    }

    fp32_check = validate_onnx(optimized, tokens, reference, rtol=1e-4, atol=1e-5)
    artifacts["files"][optimized.name] = {
        "backend": "webgpu",
        "precision": "fp32",
        "bytes": optimized.stat().st_size,
        "check": fp32_check,
    }

    fp16 = theme_dir / f"{context.theme}.webgpu.fp16.onnx"
    try:
        convert_fp16(optimized, fp16)
        fp16_check = validate_onnx(fp16, tokens, reference, rtol=1e-2, atol=2e-2)
        artifacts["files"][fp16.name] = {
            "backend": "webgpu",
            "precision": "fp16",
            "bytes": fp16.stat().st_size,
            "check": fp16_check,
        }
    except Exception as exc:  # pragma: no cover - optional tooling
        print(f"  fp16 skipped: {exc}")

    int8 = theme_dir / f"{context.theme}.wasm.uint8.onnx"
    try:
        quantize_int8(optimized, int8)
        int8_check = validate_onnx(int8, tokens, reference, rtol=1e-1, atol=1e-1)
        artifacts["files"][int8.name] = {
            "backend": "wasm",
            "precision": "uint8",
            "bytes": int8.stat().st_size,
            "check": int8_check,
        }
    except Exception as exc:  # pragma: no cover - optional tooling
        print(f"  int8 skipped: {exc}")

    raw.unlink(missing_ok=True)
    (theme_dir / "manifest.json").write_text(json.dumps(artifacts, indent=2) + "\n")
    return artifacts


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--checkpoints-root",
        type=Path,
        default=Path("data/models/theme_finetune_15ep_dropout01"),
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("data/onnx/theme_classifiers"),
    )
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=Path("data/processed/puzzles"),
    )
    parser.add_argument(
        "--calibration-root",
        type=Path,
        default=Path("data/eval/theme_finetune_15ep_dropout01"),
    )
    parser.add_argument("--themes", nargs="+", default=list(THEMES))
    parser.add_argument("--samples", type=int, default=128)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    summary: list[dict[str, Any]] = []
    for theme in args.themes:
        context = ExportContext(
            theme=theme,
            checkpoint=args.checkpoints_root / theme / "best.pt",
            output_dir=args.output_dir,
            calibration=args.calibration_root / theme / "calibration_prior.json",
        )
        if not context.checkpoint.exists():
            raise FileNotFoundError(context.checkpoint)
        summary.append(export_theme(context, args))

    args.output_dir.mkdir(parents=True, exist_ok=True)
    (args.output_dir / "manifest.json").write_text(json.dumps(summary, indent=2) + "\n")

    print("\nsummary")
    for item in summary:
        for name, info in item["files"].items():
            check = info["check"]
            print(
                f"  {item['theme']:<16} {name:<36} "
                f"{info['bytes'] / 1e6:6.2f} MB  "
                f"max|Δ|={check['max_abs_diff']:.2e}  "
                f"{'OK' if check['passed'] else 'FAIL'}"
            )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
