"""Scale textbook-generated motif vectors with the number of synthetic pairs.

Generates a pool of textbook positive/negative board pairs for five motifs
(fork, knight fork, pin, bishop pair, isolated pawn), fixes the embeddings,
then samples k pairs to derive mean-difference and positive-mean directions.
Evaluates held-out real-board classification, search steering and decoder
steering as k grows.

    PYTHONPATH=.:scripts/analysis uv run python \
        scripts/analysis/textbook_sample_scaling.py \
        --output-dir data/eval/motif_vectors
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score

from motif_vector_synthetics import generate_textbook
from motif_vectors import (
    board_motif_presence,
    build_motif_targets,
    motif_channels,
    normalize_rows,
    normalize_vector,
)
from src.app.embedding_interpolation.backend import CheckpointInterpolationBackend
from src.dataset.motifs import MotifSchema
from src.dataset.token_stream import TokenStreamEncoder

DEFAULT_CACHE = Path("data/eval/concept_vectors/cache.npz")
DEFAULT_FEATURES = Path("data/eval/concept_vectors/motif_features_f32.npy")
DEFAULT_OUTPUT_DIR = Path("data/eval/motif_vectors")
DEFAULT_CHECKPOINT = Path("data/models/foundation_64d_allmotifs/best_step16000.pt")

MOTIFS = ("TAC-14", "ACT-14", "LIN-18", "MAT-06", "PAW-02")
METHODS = ("textbook_mean_difference", "textbook_positive_mean")
KS = (5, 10, 20, 50, 100, 250, 500)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", default=str(DEFAULT_CACHE))
    parser.add_argument("--features", default=str(DEFAULT_FEATURES))
    parser.add_argument("--output-dir", default=str(DEFAULT_OUTPUT_DIR))
    parser.add_argument("--checkpoint", default=str(DEFAULT_CHECKPOINT))
    parser.add_argument("--device", default=None)
    parser.add_argument("--pool-pairs", type=int, default=500)
    parser.add_argument("--seeds", type=int, default=3)
    parser.add_argument("--search-bases", type=int, default=8)
    parser.add_argument("--search-pool", type=int, default=1500)
    parser.add_argument("--decode-bases", type=int, default=8)
    parser.add_argument("--seed", type=int, default=17)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    cache = np.load(args.cache, allow_pickle=True)
    splits = np.asarray(cache["split"], dtype=np.int8)
    features = np.load(args.features).astype(np.float32)
    schema = MotifSchema.default()
    mapping = motif_channels(schema)
    motif_ids, _, labels, _ = build_motif_targets(features, schema, splits, 100)
    id_to_index = {motif_id: index for index, motif_id in enumerate(motif_ids)}
    selected_ids = [motif_id for motif_id in MOTIFS if motif_id in id_to_index]
    selected_indices = [id_to_index[motif_id] for motif_id in selected_ids]
    presence_channels = [mapping[motif_id] for motif_id in motif_ids]
    backend = CheckpointInterpolationBackend(args.checkpoint, device=args.device)
    encoder = TokenStreamEncoder()
    raw = np.asarray(cache["raw_embeddings"], dtype=np.float32)
    units = normalize_rows(raw)
    train_indices = np.flatnonzero(splits == 0)
    val_indices = np.flatnonzero(splits == 1)
    unit_val = units[val_indices]
    raw_val = raw[val_indices]
    labels_val = labels[val_indices]
    rng = np.random.default_rng(args.seed)

    # Fixed search pool and bases.
    pool_indices = rng.choice(
        train_indices, size=min(args.search_pool, train_indices.size), replace=False
    )
    pool_units = units[pool_indices]
    pool_labels = labels[pool_indices]
    search_bases: dict[int, np.ndarray] = {}
    baseline_search: dict[int, float] = {}
    decode_bases: dict[int, np.ndarray] = {}
    decode_raw: dict[int, np.ndarray] = {}
    decode_unit: dict[int, np.ndarray] = {}
    baseline_decode_presence: dict[int, np.ndarray] = {}
    baseline_decode_valid: dict[int, float] = {}
    for motif_index in selected_indices:
        negative = np.flatnonzero(labels_val[:, motif_index] == 0)
        bases = rng.choice(
            negative, size=min(args.search_bases, negative.size), replace=False
        )
        search_bases[motif_index] = bases
        similarities = unit_val[bases] @ pool_units.T
        top = np.argpartition(-similarities, 20, axis=1)[:, :20]
        baseline_search[motif_index] = float(pool_labels[top, motif_index].mean())
        dec = rng.choice(
            negative, size=min(args.decode_bases, negative.size), replace=False
        )
        decode_bases[motif_index] = dec
        decode_raw[motif_index] = raw_val[dec]
        decode_unit[motif_index] = unit_val[dec]
        boards = backend.decode_latents(decode_raw[motif_index])
        presence, valid = board_motif_presence(boards, schema, presence_channels)
        baseline_decode_presence[motif_index] = presence
        baseline_decode_valid[motif_index] = valid

    # Generate and embed fixed textbook pools once.
    started = time.perf_counter()
    pools: dict[int, tuple[np.ndarray, np.ndarray]] = {}
    for motif_id, motif_index in zip(selected_ids, selected_indices):
        positives, negatives = generate_textbook(
            motif_id, rng, schema, mapping, args.pool_pairs
        )
        pos_units = normalize_rows(
            backend.encode_raw([encoder.encode(board) for board in positives])
        )
        neg_units = normalize_rows(
            backend.encode_raw([encoder.encode(board) for board in negatives])
        )
        pools[motif_index] = (pos_units, neg_units)
        print(
            f"pool {motif_id}: {args.pool_pairs} pairs "
            f"({time.perf_counter() - started:.1f}s)",
            flush=True,
        )

    curves: dict[str, dict[str, object]] = {}
    for k in KS:
        if k > args.pool_pairs:
            continue
        per_method: dict[str, list[dict[str, float]]] = {
            method: [] for method in METHODS
        }
        per_method_motif: dict[str, dict[int, list[dict[str, float]]]] = {
            method: {motif_index: [] for motif_index in selected_indices}
            for method in METHODS
        }
        for seed_offset in range(args.seeds):
            seed_rng = np.random.default_rng(args.seed + 1000 * k + seed_offset)
            samples: dict[int, tuple[np.ndarray, np.ndarray]] = {}
            for motif_index in selected_indices:
                pos_pool, neg_pool = pools[motif_index]
                pos = seed_rng.choice(pos_pool.shape[0], size=k, replace=False)
                neg = seed_rng.choice(neg_pool.shape[0], size=k, replace=False)
                samples[motif_index] = (pos_pool[pos], neg_pool[neg])
            for method in METHODS:
                aurocs = []
                aps = []
                search_deltas = []
                decode_deltas = []
                decode_valids = []
                for motif_index in selected_indices:
                    pos, neg = samples[motif_index]
                    if method == "textbook_mean_difference":
                        direction = normalize_vector(
                            pos.mean(axis=0) - neg.mean(axis=0)
                        )
                    else:
                        direction = normalize_vector(pos.mean(axis=0))
                    target = labels_val[:, motif_index].astype(np.int8)
                    scores = unit_val @ direction
                    auroc = float(roc_auc_score(target, scores))
                    ap = float(average_precision_score(target, scores))
                    bases = unit_val[search_bases[motif_index]]
                    steered = normalize_rows(bases + direction[None, :])
                    similarities = steered @ pool_units.T
                    top = np.argpartition(-similarities, 20, axis=1)[:, :20]
                    search_delta = float(
                        pool_labels[top, motif_index].mean()
                        - baseline_search[motif_index]
                    )
                    raw_base = decode_raw[motif_index]
                    norms = np.linalg.norm(raw_base, axis=1, keepdims=True)
                    steered_unit = normalize_rows(
                        decode_unit[motif_index] + direction[None, :]
                    )
                    steered_raw = (steered_unit * norms).astype(np.float32)
                    boards = backend.decode_latents(steered_raw)
                    presence, valid = board_motif_presence(
                        boards, schema, presence_channels
                    )
                    decode_delta = float(
                        presence[motif_index]
                        - baseline_decode_presence[motif_index][motif_index]
                    )
                    decode_valid = float(valid)
                    aurocs.append(auroc)
                    aps.append(ap)
                    search_deltas.append(search_delta)
                    decode_deltas.append(decode_delta)
                    decode_valids.append(decode_valid)
                    per_method_motif[method][motif_index].append(
                        {
                            "auroc": auroc,
                            "ap": ap,
                            "search_delta": search_delta,
                            "decode_delta": decode_delta,
                            "decode_valid": decode_valid,
                        }
                    )
                per_method[method].append(
                    {
                        "auroc": float(np.mean(aurocs)),
                        "ap": float(np.mean(aps)),
                        "search_delta": float(np.mean(search_deltas)),
                        "decode_delta": float(np.mean(decode_deltas)),
                        "decode_valid": float(np.mean(decode_valids)),
                    }
                )
        curve_k: dict[str, object] = {
            method: {
                key: [
                    float(np.mean([run[key] for run in per_method[method]])),
                    float(np.std([run[key] for run in per_method[method]])),
                ]
                for key in per_method[method][0]
            }
            for method in METHODS
        }
        curve_k["by_motif"] = {
            motif_id: {
                method: {
                    key: float(
                        np.mean(
                            [
                                run[key]
                                for run in per_method_motif[method][
                                    selected_indices[position]
                                ]
                            ]
                        )
                    )
                    for key in per_method[method][0]
                }
                for method in METHODS
            }
            for position, motif_id in enumerate(selected_ids)
        }
        curves[str(k)] = curve_k
        print(f"k={k} done ({time.perf_counter() - started:.1f}s)", flush=True)

    report = {
        "config": {
            "motifs": selected_ids,
            "ks": [k for k in KS if k <= args.pool_pairs],
            "methods": list(METHODS),
            "pool_pairs": args.pool_pairs,
            "seeds": args.seeds,
            "seed": args.seed,
        },
        "curves": curves,
        "elapsed_seconds": round(time.perf_counter() - started, 1),
    }
    path = output_dir / "textbook_scaling_report.json"
    path.write_text(json.dumps(report, indent=2) + "\n")
    print(f"wrote {path}")
    for metric in ("auroc", "ap", "search_delta", "decode_delta", "decode_valid"):
        print(f"\n=== textbook {metric} ===")
        print("k     " + "  ".join(f"{m:>26s}" for m in METHODS))
        for k in KS:
            if str(k) not in curves:
                continue
            row = curves[str(k)]
            print(
                f"{k:<5d} " + "  ".join(f"{row[m][metric][0]:26.4f}" for m in METHODS)  # type: ignore[index]
            )
    print("\n=== textbook mean-difference AUROC per motif ===")
    for motif_id in selected_ids:
        values = [
            curves[str(k)]["by_motif"][motif_id]["textbook_mean_difference"][  # type: ignore[index]
                "auroc"
            ]
            for k in KS
            if str(k) in curves
        ]
        print(motif_id, [round(float(value), 3) for value in values])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
