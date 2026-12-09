"""Measure retrieval quality loss from compressing position embeddings.

The script has two stages so the expensive encoder pass runs once:

1. ``embed`` caches L2-normalised embeddings for a deterministic subset of the
   retrieval benchmark.
2. ``evaluate`` fits scalar, binary, PQ and PCA codecs on a calibration split
   and reports storage bytes plus retrieval quality for each variant.

Example:

    python scripts/analysis/embedding_compression.py embed \
        --checkpoint /tmp/embq/128d_best.pt \
        --out /tmp/embq/emb_128d.npz --limit 6000 --threads 4

    python scripts/analysis/embedding_compression.py evaluate \
        --embeddings /tmp/embq/emb_128d.npz \
        --out /tmp/embq/compression_128d.json
"""

from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path
from typing import Sequence

import numpy as np
import torch

from src.evaluation.core.ranking import normalize, ranking_metrics
from src.evaluation.retrieval import (
    BenchPosition,
    RetrievalBenchmark,
    embed_positions,
    evaluate_near,
    load_benchmark,
    strategic_pool,
)
from src.modeling.factory import build_model, model_config_from_dict

DEFAULT_BENCHMARK = "patrickfrank1/chess-positions"
DEFAULT_CACHE = "data/hf-cache"
CALIBRATION_FRACTION = 0.5
SELF_QUERIES = 1000
SELF_K = 10


def _orthogonal(dim: int, rng: np.random.Generator) -> np.ndarray:
    matrix, triangular = np.linalg.qr(rng.normal(size=(dim, dim)))
    signs = np.sign(np.diag(triangular))
    signs[signs == 0] = 1.0
    return matrix * signs


def _pca_rotation(values: np.ndarray) -> np.ndarray:
    centered = values - values.mean(axis=0, keepdims=True)
    covariance = centered.T @ centered / max(1, len(centered) - 1)
    eigenvalues, eigenvectors = np.linalg.eigh(covariance)
    return eigenvectors[:, np.argsort(eigenvalues)[::-1]]


def _kmeans(
    values: torch.Tensor,
    clusters: int,
    *,
    iterations: int,
    seed: int,
) -> torch.Tensor:
    generator = torch.Generator().manual_seed(seed)
    clusters = min(clusters, int(values.shape[0]))
    order = torch.randperm(values.shape[0], generator=generator)[:clusters]
    centers = values[order].clone()
    for _ in range(iterations):
        distances = torch.cdist(values, centers)
        assignment = distances.argmin(dim=1)
        counts = torch.bincount(assignment, minlength=clusters)
        sums = torch.zeros_like(centers).index_add_(0, assignment, values)
        empty = counts == 0
        centers = sums / counts.clamp_min(1).unsqueeze(1)
        if bool(empty.any()):
            replacement = torch.randint(
                0,
                values.shape[0],
                (int(empty.sum()),),
                generator=generator,
            )
            centers[empty] = values[replacement]
    return centers


class Codec:
    """Base class for a vector codec with a fixed nominal size."""

    name = "codec"

    def fit(self, calibration: np.ndarray) -> None:
        del calibration
        return

    def encode(self, values: np.ndarray) -> np.ndarray:
        raise NotImplementedError

    def decode(self, codes: np.ndarray) -> np.ndarray:
        raise NotImplementedError

    def bytes_per_vector(self, count: int) -> float:
        raise NotImplementedError

    def overhead_bytes(self, count: int) -> float:
        del count
        return 0.0


class Fp16Codec(Codec):
    name = "fp16"

    def __init__(self) -> None:
        self.dimension = 0

    def fit(self, calibration: np.ndarray) -> None:
        self.dimension = int(calibration.shape[1])
        return

    def encode(self, values: np.ndarray) -> np.ndarray:
        return values.astype(np.float16)

    def decode(self, codes: np.ndarray) -> np.ndarray:
        return normalize(codes.astype(np.float32))

    def bytes_per_vector(self, count: int) -> float:
        del count
        return 2.0 * self.dimension


class CenteredFp16Codec(Codec):
    """Store the vector after subtracting the shared mean."""

    name = "fp16-centered"

    def __init__(self, restore_mean: bool = True) -> None:
        self.restore_mean = restore_mean
        self.name = "fp16-centered" if restore_mean else "fp16-centered-only"
        self.mean: np.ndarray | None = None
        self.dimension = 0

    def fit(self, calibration: np.ndarray) -> None:
        self.dimension = int(calibration.shape[1])
        self.mean = calibration.mean(axis=0, keepdims=True)
        return

    def encode(self, values: np.ndarray) -> np.ndarray:
        assert self.mean is not None
        return (values - self.mean).astype(np.float16)

    def decode(self, codes: np.ndarray) -> np.ndarray:
        assert self.mean is not None
        values = codes.astype(np.float32)
        if self.restore_mean:
            values = values + self.mean
        return normalize(values)

    def bytes_per_vector(self, count: int) -> float:
        del count
        return 2.0 * self.dimension

    def overhead_bytes(self, count: int) -> float:
        del count
        assert self.mean is not None
        return float(4 * self.mean.shape[1])


class Fp32Codec(Codec):
    name = "fp32"

    def __init__(self) -> None:
        self.dimension = 0

    def fit(self, calibration: np.ndarray) -> None:
        self.dimension = int(calibration.shape[1])
        return

    def encode(self, values: np.ndarray) -> np.ndarray:
        return values.astype(np.float32)

    def decode(self, codes: np.ndarray) -> np.ndarray:
        return normalize(codes.astype(np.float32))

    def bytes_per_vector(self, count: int) -> float:
        del count
        return 4.0 * self.dimension


class ScalarCodec(Codec):
    """Symmetric scalar quantisation with 4- or 8-bit levels."""

    def __init__(self, bits: int, mode: str) -> None:
        if bits not in (4, 8):
            raise ValueError("bits must be 4 or 8")
        if mode not in ("absmax", "perdim", "global"):
            raise ValueError("mode must be 'absmax', 'perdim' or 'global'")
        self.bits = bits
        self.mode = mode
        self.name = f"int{bits}-{mode}"
        self.qmax = float(2 ** (bits - 1) - 1)
        self.dimension = 0
        self.scale: np.ndarray | None = None

    def fit(self, calibration: np.ndarray) -> None:
        self.dimension = int(calibration.shape[1])
        if self.mode == "perdim":
            self.scale = np.abs(calibration).max(axis=0) / self.qmax
            self.scale = np.clip(self.scale, 1e-8, None)
        elif self.mode == "global":
            self.scale = np.asarray(
                [np.abs(calibration).max() / self.qmax], dtype=np.float32
            )
        return

    def encode(self, values: np.ndarray) -> tuple[np.ndarray, np.ndarray | None]:
        if self.mode == "perdim":
            assert self.scale is not None
            codes = np.clip(np.round(values / self.scale), -self.qmax, self.qmax)
            return codes.astype(np.int8), None
        if self.mode == "global":
            assert self.scale is not None
            codes = np.clip(np.round(values / self.scale), -self.qmax, self.qmax)
            return codes.astype(np.int8), None
        scales = (np.abs(values).max(axis=1, keepdims=True) / self.qmax).astype(
            np.float16
        )
        codes = np.clip(np.round(values / scales), -self.qmax, self.qmax)
        return codes.astype(np.int8), scales

    def decode(self, codes: tuple[np.ndarray, np.ndarray | None]) -> np.ndarray:
        values, scales = codes
        if self.mode in ("perdim", "global"):
            assert self.scale is not None
            restored = values.astype(np.float32) * self.scale
        else:
            assert scales is not None
            restored = values.astype(np.float32) * scales.astype(np.float32)
        return normalize(restored)

    def bytes_per_vector(self, count: int) -> float:
        del count
        payload = 1.0 if self.bits == 8 else 0.5
        total = payload * self.dimension
        if self.mode == "absmax":
            total += 2.0
        return total

    def overhead_bytes(self, count: int) -> float:
        del count
        if self.mode == "absmax" or self.scale is None:
            return 0.0
        return 4.0 * int(self.scale.shape[0])


class AffineCodec(Codec):
    """Asymmetric per-dimension scalar quantisation with min/max ranges."""

    def __init__(self, bits: int) -> None:
        if bits not in (4, 8):
            raise ValueError("bits must be 4 or 8")
        self.bits = bits
        self.name = f"int{bits}-affine"
        self.levels = 2**bits - 1
        self.dimension = 0
        self.low: np.ndarray | None = None
        self.scale: np.ndarray | None = None

    def fit(self, calibration: np.ndarray) -> None:
        self.dimension = int(calibration.shape[1])
        self.low = calibration.min(axis=0)
        high = calibration.max(axis=0)
        self.scale = np.clip((high - self.low) / self.levels, 1e-8, None)
        return

    def encode(self, values: np.ndarray) -> np.ndarray:
        assert self.low is not None and self.scale is not None
        codes = np.round((values - self.low) / self.scale)
        return np.clip(codes, 0, self.levels).astype(np.uint8)

    def decode(self, codes: np.ndarray) -> np.ndarray:
        assert self.low is not None and self.scale is not None
        return normalize(codes.astype(np.float32) * self.scale + self.low)

    def bytes_per_vector(self, count: int) -> float:
        del count
        payload = 1.0 if self.bits == 8 else 0.5
        return payload * self.dimension

    def overhead_bytes(self, count: int) -> float:
        del count
        assert self.low is not None
        return float(8 * self.low.shape[0])


class BinaryCodec(Codec):
    """1 bit per dimension after a learned or random orthogonal rotation."""

    def __init__(self, rotation: str, seed: int = 0, iterations: int = 30) -> None:
        if rotation not in ("random", "pca", "itq"):
            raise ValueError("rotation must be 'random', 'pca' or 'itq'")
        self.rotation = rotation
        self.seed = seed
        self.iterations = iterations
        self.name = f"binary-{rotation}"
        self.matrix: np.ndarray | None = None
        self.mean: np.ndarray | None = None
        self.dimension = 0

    def fit(self, calibration: np.ndarray) -> None:
        dimension = calibration.shape[1]
        self.dimension = dimension
        self.mean = calibration.mean(axis=0, keepdims=True)
        centered = calibration - self.mean
        rng = np.random.default_rng(self.seed)
        if self.rotation == "random":
            self.matrix = _orthogonal(dimension, rng)
            return
        matrix = _pca_rotation(centered)
        if self.rotation == "pca":
            self.matrix = matrix
            return
        for _ in range(self.iterations):
            codes = np.sign(centered @ matrix)
            codes[codes == 0] = 1.0
            left, _, right = np.linalg.svd(codes.T @ centered, full_matrices=False)
            matrix = left @ right
        self.matrix = matrix
        return

    def encode(self, values: np.ndarray) -> np.ndarray:
        assert self.matrix is not None and self.mean is not None
        bits = ((values - self.mean) @ self.matrix) > 0
        return np.packbits(bits, axis=1, bitorder="little")

    def decode(self, codes: np.ndarray) -> np.ndarray:
        # Hamming distance on the bits is cosine on the uncentred sign
        # direction, so the shared mean is deliberately not added back.
        assert self.matrix is not None
        bits = np.unpackbits(codes, axis=1, bitorder="little")
        signs = bits[:, : self.dimension].astype(np.float32) * 2.0 - 1.0
        return normalize(signs @ self.matrix.T)

    def bytes_per_vector(self, count: int) -> float:
        del count
        return math.ceil(self.dimension / 8)

    def overhead_bytes(self, count: int) -> float:
        del count
        assert self.matrix is not None
        matrix = self.matrix.shape[0] * self.matrix.shape[1] * 4
        return float(matrix + 4 * self.dimension)


class PQCodec(Codec):
    """Product quantisation with 4- or 8-bit codes per sub-vector."""

    def __init__(
        self,
        sub_vectors: int,
        *,
        bits: int = 8,
        rotation: str = "none",
        seed: int = 0,
        iterations: int = 20,
    ) -> None:
        if bits not in (4, 8):
            raise ValueError("bits must be 4 or 8")
        if rotation not in ("none", "random", "pca"):
            raise ValueError("rotation must be 'none', 'random' or 'pca'")
        self.sub_vectors = sub_vectors
        self.bits = bits
        self.clusters = 2**bits
        self.rotation = rotation
        self.seed = seed
        self.iterations = iterations
        suffix = "" if rotation == "none" else f"-{rotation}"
        bit_suffix = "" if bits == 8 else "-4bit"
        self.name = f"pq{sub_vectors}{bit_suffix}{suffix}"
        self.matrix: np.ndarray | None = None
        self.mean: np.ndarray | None = None
        self.dimension = 0
        self.centers: list[torch.Tensor] = []
        self.actual_clusters: list[int] = []

    def fit(self, calibration: np.ndarray) -> None:
        dimension = calibration.shape[1]
        if dimension % self.sub_vectors:
            raise ValueError(
                f"{dimension} dimensions cannot be split into "
                f"{self.sub_vectors} sub-vectors"
            )
        self.dimension = dimension
        self.mean = calibration.mean(axis=0, keepdims=True)
        values = calibration - self.mean
        if self.rotation != "none":
            rng = np.random.default_rng(self.seed)
            self.matrix = (
                _orthogonal(dimension, rng)
                if self.rotation == "random"
                else _pca_rotation(values)
            )
            values = values @ self.matrix
        width = dimension // self.sub_vectors
        tensor = torch.from_numpy(np.ascontiguousarray(values))
        self.centers = []
        for sub in range(self.sub_vectors):
            block = tensor[:, sub * width : (sub + 1) * width]
            centers = _kmeans(
                block,
                self.clusters,
                iterations=self.iterations,
                seed=self.seed + sub,
            )
            self.centers.append(centers)
            self.actual_clusters.append(int(centers.shape[0]))
        return

    def encode(self, values: np.ndarray) -> np.ndarray:
        assert self.mean is not None
        transformed = values - self.mean
        if self.matrix is not None:
            transformed = transformed @ self.matrix
        width = self.dimension // self.sub_vectors
        codes = np.empty((len(transformed), self.sub_vectors), dtype=np.uint8)
        tensor = torch.from_numpy(np.ascontiguousarray(transformed))
        for sub, centers in enumerate(self.centers):
            block = tensor[:, sub * width : (sub + 1) * width]
            codes[:, sub] = torch.cdist(block, centers).argmin(dim=1).numpy()
        return codes

    def decode(self, codes: np.ndarray) -> np.ndarray:
        assert self.mean is not None
        pieces = [
            self.centers[sub][torch.from_numpy(codes[:, sub].astype(np.int64))]
            for sub in range(self.sub_vectors)
        ]
        restored = torch.cat(pieces, dim=1).numpy()
        if self.matrix is not None:
            restored = restored @ self.matrix.T
        return normalize(restored + self.mean)

    def bytes_per_vector(self, count: int) -> float:
        del count
        return float(self.sub_vectors) * self.bits / 8.0

    def overhead_bytes(self, count: int) -> float:
        del count
        width = self.dimension // self.sub_vectors
        overhead = float(sum(self.actual_clusters) * width * 4)
        overhead += float(4 * self.dimension)
        if self.matrix is not None:
            overhead += float(self.matrix.shape[0] * self.matrix.shape[1] * 4)
        return overhead


class PCACodec(Codec):
    """Project onto the top principal components, optionally int8-quantised."""

    def __init__(self, components: int, inner: str = "fp16") -> None:
        if inner not in ("fp16", "int8"):
            raise ValueError("inner must be 'fp16' or 'int8'")
        self.components = components
        self.inner = inner
        self.name = f"pca{components}-{inner}"
        self.mean: np.ndarray | None = None
        self.matrix: np.ndarray | None = None
        self.scale: np.ndarray | None = None

    def fit(self, calibration: np.ndarray) -> None:
        self.mean = calibration.mean(axis=0, keepdims=True)
        centered = calibration - self.mean
        covariance = centered.T @ centered / max(1, len(centered) - 1)
        eigenvalues, eigenvectors = np.linalg.eigh(covariance)
        order = np.argsort(eigenvalues)[::-1][: self.components]
        self.matrix = eigenvectors[:, order]
        if self.inner == "int8":
            projected = centered @ self.matrix
            self.scale = np.abs(projected).max(axis=0) / 127.0
            self.scale = np.clip(self.scale, 1e-8, None)
        return

    def encode(self, values: np.ndarray) -> np.ndarray:
        assert self.mean is not None and self.matrix is not None
        projected = (values - self.mean) @ self.matrix
        if self.inner == "int8":
            assert self.scale is not None
            return np.clip(np.round(projected / self.scale), -127, 127).astype(np.int8)
        return projected.astype(np.float16)

    def decode(self, codes: np.ndarray) -> np.ndarray:
        assert self.mean is not None and self.matrix is not None
        restored = codes.astype(np.float32)
        if self.inner == "int8":
            assert self.scale is not None
            restored = restored * self.scale
        return normalize(restored @ self.matrix.T + self.mean)

    def bytes_per_vector(self, count: int) -> float:
        del count
        payload = 2.0 if self.inner == "fp16" else 1.0
        return payload * self.components

    def overhead_bytes(self, count: int) -> float:
        del count
        assert self.matrix is not None
        return float(self.matrix.shape[0] * self.matrix.shape[1] * 4)


def _subset_benchmark(
    benchmark: RetrievalBenchmark, position_ids: np.ndarray
) -> RetrievalBenchmark:
    ids = [int(value) for value in position_ids]
    remap = {global_id: local for local, global_id in enumerate(ids)}
    positions = tuple(
        BenchPosition(
            position_id=local,
            puzzle_id=benchmark.positions[global_id].puzzle_id,
            ply=benchmark.positions[global_id].ply,
            fen=benchmark.positions[global_id].fen,
            tokens=benchmark.positions[global_id].tokens,
            themes=benchmark.positions[global_id].themes,
        )
        for local, global_id in enumerate(ids)
    )
    near_queries = [
        remap[int(query)] for query in benchmark.near_queries if int(query) in remap
    ]
    near_relevance: dict[int, dict[int, int]] = {}
    for query, candidates in benchmark.near_relevance.items():
        local_query = remap.get(int(query))
        if local_query is None:
            continue
        local_candidates = {
            remap[int(candidate)]: grade
            for candidate, grade in candidates.items()
            if int(candidate) in remap
        }
        if local_candidates:
            near_relevance[local_query] = local_candidates
    # Use every themed position in the subset as a query instead of the
    # benchmark's 200-per-theme cap; this halves the bootstrap interval.
    strategic = {
        theme: np.asarray(
            [
                local
                for local, position in enumerate(positions)
                if theme in position.themes
            ],
            dtype=np.int64,
        )
        for theme in benchmark.strategic_queries
    }
    strategic = {theme: values for theme, values in strategic.items() if values.size}
    return RetrievalBenchmark(
        positions=positions,
        near_queries=np.asarray(near_queries, dtype=np.int64),
        near_relevance=near_relevance,
        strategic_queries=strategic,
        manifest={**benchmark.manifest, "subset_positions": len(positions)},
    )


def _self_agreement(
    reference: np.ndarray,
    candidate: np.ndarray,
    query_ids: np.ndarray,
    k: int,
) -> dict[str, float]:
    gallery = normalize(reference)
    reference_scores = gallery[query_ids] @ gallery.T
    reference_scores[np.arange(len(query_ids)), query_ids] = -np.inf
    reference_top = np.argsort(-reference_scores, axis=1)[:, :k]

    other = normalize(candidate)
    candidate_scores = other[query_ids] @ other.T
    candidate_scores[np.arange(len(query_ids)), query_ids] = -np.inf
    candidate_top = np.argsort(-candidate_scores, axis=1)[:, :k]

    overlap = []
    exact = []
    jaccard = []
    for row in range(len(query_ids)):
        reference_set = set(reference_top[row].tolist())
        candidate_set = set(candidate_top[row].tolist())
        intersection = reference_set & candidate_set
        union = reference_set | candidate_set
        overlap.append(len(intersection) / k)
        exact.append(1.0 if reference_set == candidate_set else 0.0)
        jaccard.append(len(intersection) / len(union))
    top1 = float(np.mean(reference_top[:, 0] == candidate_top[:, 0]))
    return {
        f"recall@{k}": float(np.mean(overlap)),
        "top1": top1,
        f"exact@{k}": float(np.mean(exact)),
        f"jaccard@{k}": float(np.mean(jaccard)),
    }


def _strategic_summary(
    benchmark: RetrievalBenchmark,
    values: np.ndarray,
    *,
    seed: int = 0,
    n_boot: int = 1_000,
) -> dict[str, object]:
    normalized = normalize(values)
    rows: list[dict[str, object]] = []
    for theme, query_ids in sorted(benchmark.strategic_queries.items()):
        for query in query_ids:
            gallery, relevance = strategic_pool(benchmark, theme, int(query))
            if not relevance or len(relevance) == len(gallery):
                continue
            scores = normalized[[int(query)]] @ normalized[gallery].T
            metrics = ranking_metrics(scores, [relevance])
            rows.append({"theme": theme, **metrics})
    empty = {
        "map": 0.0,
        "ndcg@10": 0.0,
        "recall@10": 0.0,
        "top1": 0.0,
        "n_queries": 0.0,
        "map_ci_low": 0.0,
        "map_ci_high": 0.0,
        "by_theme": {},
    }
    if not rows:
        return empty

    keys = ("map", "ndcg@10", "recall@10", "top1")
    summary: dict[str, object] = {
        key: float(np.mean([float(row[key]) for row in rows])) for key in keys
    }
    summary["n_queries"] = float(len(rows))

    rng = np.random.default_rng(seed)
    maps = np.asarray([float(row["map"]) for row in rows], dtype=np.float64)
    ndcgs = np.asarray([float(row["ndcg@10"]) for row in rows], dtype=np.float64)
    boot_map = np.empty(n_boot, dtype=np.float64)
    boot_ndcg = np.empty(n_boot, dtype=np.float64)
    for index in range(n_boot):
        sample = rng.integers(0, len(rows), size=len(rows))
        boot_map[index] = maps[sample].mean()
        boot_ndcg[index] = ndcgs[sample].mean()
    summary["map_ci_low"] = float(np.percentile(boot_map, 2.5))
    summary["map_ci_high"] = float(np.percentile(boot_map, 97.5))
    summary["ndcg@10_ci_low"] = float(np.percentile(boot_ndcg, 2.5))
    summary["ndcg@10_ci_high"] = float(np.percentile(boot_ndcg, 97.5))

    by_theme: dict[str, dict[str, float]] = {}
    for theme in sorted({str(row["theme"]) for row in rows}):
        theme_rows = [row for row in rows if row["theme"] == theme]
        by_theme[theme] = {
            "map": float(np.mean([float(row["map"]) for row in theme_rows])),
            "n_queries": float(len(theme_rows)),
        }
    summary["by_theme"] = by_theme
    return summary


def _evaluate_codec(
    benchmark: RetrievalBenchmark,
    values: np.ndarray,
    codec: Codec,
    calibration: np.ndarray,
    query_ids: np.ndarray,
) -> dict[str, object]:
    codec.fit(calibration)
    codes = codec.encode(values)
    decoded = codec.decode(codes)
    strategic = _strategic_summary(benchmark, decoded)
    near = evaluate_near(benchmark, decoded)
    agreement = _self_agreement(values, decoded, query_ids, SELF_K)
    reference = normalize(values)
    restored = normalize(decoded)
    metrics: dict[str, object] = {
        "codec": codec.name,
        "bytes": round(codec.bytes_per_vector(len(values)), 2),
        "overhead_bytes": round(codec.overhead_bytes(len(values)), 2),
        "mean_cosine": float((reference * restored).sum(axis=1).mean()),
        "rmse": float(np.sqrt(((reference - restored) ** 2).mean())),
        "self_recall@10": agreement["recall@10"],
        "self_top1": agreement["top1"],
        "self_top10_exact": agreement["exact@10"],
        "self_top10_jaccard": agreement["jaccard@10"],
        "strategic_map": strategic["map"],
        "strategic_map_ci_low": strategic["map_ci_low"],
        "strategic_map_ci_high": strategic["map_ci_high"],
        "strategic_ndcg@10": strategic["ndcg@10"],
        "strategic_ndcg@10_ci_low": strategic["ndcg@10_ci_low"],
        "strategic_ndcg@10_ci_high": strategic["ndcg@10_ci_high"],
        "strategic_recall@10": strategic["recall@10"],
        "strategic_top1": strategic["top1"],
        "strategic_n_queries": strategic["n_queries"],
        "strategic_by_theme": strategic["by_theme"],
        "near_map": near["map"],
        "near_recall@1": near["recall@1"],
        "near_recall@10": near["recall@10"],
        "near_n_queries": near["n_queries"],
    }
    return metrics


def _dimension_variants(dimension: int) -> list[Codec]:
    variants: list[Codec] = [
        Fp32Codec(),
        Fp16Codec(),
        CenteredFp16Codec(),
        CenteredFp16Codec(restore_mean=False),
        ScalarCodec(8, "absmax"),
        ScalarCodec(8, "perdim"),
        ScalarCodec(8, "global"),
        AffineCodec(8),
        ScalarCodec(4, "absmax"),
        ScalarCodec(4, "perdim"),
        ScalarCodec(4, "global"),
        AffineCodec(4),
        BinaryCodec("random"),
        BinaryCodec("itq"),
    ]
    for sub_vectors in (4, 8, 16, 32):
        if sub_vectors <= dimension and dimension % sub_vectors == 0:
            variants.append(PQCodec(sub_vectors))
            variants.append(PQCodec(sub_vectors, bits=4))
    if dimension >= 128:
        variants.append(PQCodec(16, rotation="random"))
        variants.append(PQCodec(16, rotation="pca"))
    for components in (dimension // 2, dimension // 4):
        if components >= 8:
            variants.append(PCACodec(components, "fp16"))
            variants.append(PCACodec(components, "int8"))
    return variants


def _load_model(checkpoint: Path, device: torch.device) -> tuple[torch.nn.Module, int]:
    state = torch.load(checkpoint, map_location="cpu", weights_only=False)
    model = build_model(model_config_from_dict(state["model_config"]))
    model.load_state_dict(state["model_state"])
    model.to(device).eval()
    return model, int(state.get("step", 0))


def _embed(args: argparse.Namespace) -> int:
    torch.set_num_threads(args.threads)
    device = torch.device(args.device)
    benchmark = load_benchmark(
        args.benchmark, revision=args.revision, cache_dir=args.cache_dir
    )
    order = np.random.default_rng(args.seed).permutation(len(benchmark.positions))
    limit = min(args.limit, len(order))
    selected = {int(index) for index in order[:limit]}
    selected.update(int(query) for query in benchmark.near_queries)
    for query, candidates in benchmark.near_relevance.items():
        selected.add(int(query))
        selected.update(int(candidate) for candidate in candidates)
    position_ids = np.asarray(sorted(selected), dtype=np.int64)
    model, step = _load_model(Path(args.checkpoint), device)
    tokens = [benchmark.positions[int(index)].tokens for index in position_ids]
    started = time.perf_counter()
    embeddings = embed_positions(model, tokens, device, batch_size=args.batch_size)
    elapsed = time.perf_counter() - started
    output = Path(args.out)
    output.parent.mkdir(parents=True, exist_ok=True)
    np.savez(
        output,
        embeddings=embeddings.astype(np.float32),
        position_ids=position_ids,
        checkpoint=str(args.checkpoint),
        step=step,
        latent_dim=embeddings.shape[1],
        benchmark=args.benchmark,
        benchmark_manifest=json.dumps(benchmark.manifest),
    )
    print(
        json.dumps(
            {
                "out": str(output),
                "positions": len(position_ids),
                "latent_dim": int(embeddings.shape[1]),
                "step": step,
                "device": str(device),
                "seconds": round(elapsed, 2),
                "positions_per_second": round(len(position_ids) / elapsed, 2),
            },
            indent=2,
        )
    )
    return 0


def _evaluate(args: argparse.Namespace) -> int:
    data = np.load(args.embeddings)
    embeddings = data["embeddings"].astype(np.float32)
    position_ids = data["position_ids"]
    benchmark = load_benchmark(
        args.benchmark, revision=args.revision, cache_dir=args.cache_dir
    )
    subset = _subset_benchmark(benchmark, position_ids)
    rng = np.random.default_rng(args.seed)
    calibration_count = max(256, int(len(embeddings) * CALIBRATION_FRACTION))
    calibration_ids = np.sort(rng.permutation(len(embeddings))[:calibration_count])
    calibration = embeddings[calibration_ids]
    query_count = min(SELF_QUERIES, len(embeddings))
    query_ids = np.sort(rng.permutation(len(embeddings))[:query_count])

    variants = _dimension_variants(embeddings.shape[1])
    if args.codecs:
        wanted = {name.strip() for name in args.codecs.split(",")}
        variants = [codec for codec in variants if codec.name in wanted]
        missing = wanted - {codec.name for codec in variants}
        if missing:
            raise ValueError(f"unknown codecs: {sorted(missing)}")

    results = []
    for codec in variants:
        results.append(
            _evaluate_codec(subset, embeddings, codec, calibration, query_ids)
        )
        print(json.dumps(results[-1], sort_keys=True), flush=True)

    payload = {
        "embeddings": str(args.embeddings),
        "checkpoint": str(data["checkpoint"]),
        "step": int(data["step"]),
        "latent_dim": int(data["latent_dim"]),
        "positions": len(embeddings),
        "calibration_positions": int(calibration_count),
        "self_query_count": int(query_count),
        "results": results,
    }
    output = Path(args.out)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(payload, indent=2))
    print(f"wrote {output}")
    return 0


def _self_test() -> int:
    rng = np.random.default_rng(7)
    values = normalize(rng.normal(size=(512, 64)).astype(np.float32))
    calibration = values[:128]
    queries = np.arange(32)
    for codec in _dimension_variants(64):
        codec.fit(calibration)
        codes = codec.encode(values)
        decoded = codec.decode(codes)
        assert decoded.shape == values.shape, codec.name
        assert np.isfinite(decoded).all(), codec.name
        agreement = _self_agreement(values, decoded, queries, 10)
        print(
            f"{codec.name:18s} bytes={codec.bytes_per_vector(len(values)):7.2f} "
            f"recall={agreement['recall@10']:.3f} "
            f"exact={agreement['exact@10']:.3f} "
            f"jaccard={agreement['jaccard@10']:.3f}"
        )
    return 0


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)

    embed = sub.add_parser("embed", help="Cache benchmark embeddings")
    embed.add_argument("--checkpoint", required=True)
    embed.add_argument("--out", required=True)
    embed.add_argument("--benchmark", default=DEFAULT_BENCHMARK)
    embed.add_argument("--revision", default=None)
    embed.add_argument("--cache-dir", default=DEFAULT_CACHE)
    embed.add_argument("--limit", type=int, default=6000)
    embed.add_argument("--batch-size", type=int, default=128)
    embed.add_argument("--threads", type=int, default=4)
    embed.add_argument("--device", default="cpu")
    embed.add_argument("--seed", type=int, default=0)

    evaluate = sub.add_parser("evaluate", help="Evaluate compression codecs")
    evaluate.add_argument("--embeddings", required=True)
    evaluate.add_argument("--out", required=True)
    evaluate.add_argument("--benchmark", default=DEFAULT_BENCHMARK)
    evaluate.add_argument("--revision", default=None)
    evaluate.add_argument("--cache-dir", default=DEFAULT_CACHE)
    evaluate.add_argument("--seed", type=int, default=0)
    evaluate.add_argument(
        "--codecs",
        default=None,
        help="Comma-separated codec names; default runs every variant",
    )

    sub.add_parser("self-test", help="Run the codecs on random vectors")
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    if args.command == "embed":
        return _embed(args)
    if args.command == "evaluate":
        return _evaluate(args)
    return _self_test()


if __name__ == "__main__":
    raise SystemExit(main())
