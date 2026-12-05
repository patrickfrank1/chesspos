from __future__ import annotations

import json
from collections.abc import Sequence
from pathlib import Path
from typing import Any, cast

import numpy as np
import torch
from torch import nn

from src.dataset.token_stream import (
    CASTLE_BASE,
    EMPTY,
    EP_BASE,
    PIECE_BASE,
    TURN_WHITE,
    VOCAB_SIZE,
    TokenStreamEncoder,
)
from src.evaluation.core.embeddings import embed_tokens
from src.modeling.interfaces import TrainableModel
from src.modeling.masking import IGNORE_INDEX, MaskingConfig
from src.modeling.shared.heads import chunked_argmax
from src.training.window_dataset import (
    WindowDataset,
    WindowDatasetConfig,
    collate_windows,
    game_segments,
    move_batch_to_device,
)

MODE_CONFIGS = {
    "random": MaskingConfig(
        p_random=1.0, p_board=0.0, p_span=0.0, p_rect=0.0, p_skip_gram=0.0
    ),
    "board": MaskingConfig(
        p_random=0.0, p_board=1.0, p_span=0.0, p_rect=0.0, p_skip_gram=0.0
    ),
    "span": MaskingConfig(
        p_random=0.0, p_board=0.0, p_span=1.0, p_rect=0.0, p_skip_gram=0.0
    ),
    # The two modes the training mixture actually draws, so a mixture change
    # can be read per mode instead of only through the aggregate.
    "rect": MaskingConfig(
        p_random=0.0, p_board=0.0, p_span=0.0, p_rect=1.0, p_skip_gram=0.0
    ),
    "skip_gram": MaskingConfig(
        p_random=0.0, p_board=0.0, p_span=0.0, p_rect=0.0, p_skip_gram=1.0
    ),
}
SCALAR_CLASS_BOUNDS = {
    "turn": (TURN_WHITE, CASTLE_BASE),
    "castle": (CASTLE_BASE, EP_BASE),
    "ep": (EP_BASE, VOCAB_SIZE),
}
SLOT_CONTENT_BOUNDS = (EMPTY, TURN_WHITE)


def token_prior(games: Sequence[Any]) -> np.ndarray:
    counts = np.zeros(VOCAB_SIZE, dtype=np.int64)
    for game in games:
        for segment in game_segments(game):
            counts += np.bincount(segment, minlength=VOCAB_SIZE)
    low, high = SLOT_CONTENT_BOUNDS
    total = counts[low:high].sum()
    prior = np.zeros(VOCAB_SIZE)
    prior[low:high] = counts[low:high] / max(1, total)
    return prior


@torch.no_grad()
def mlm_breakdown(
    model: nn.Module,
    games: Sequence[Any],
    device: torch.device,
    *,
    windows: int,
    batch_size: int,
    seed: int,
    max_seq_len: int,
    max_segments: int,
    prior: np.ndarray,
    bf16: bool | None = None,
) -> dict[str, dict[str, float]]:
    enabled = (device.type == "cuda") if bf16 is None else bf16
    results = {}
    for mode, masking in MODE_CONFIGS.items():
        dataset = WindowDataset(
            WindowDatasetConfig(
                games=games,
                max_seq_len=max_seq_len,
                max_segments=max_segments,
                masking=masking,
                seed=seed,
            )
        )
        rng = np.random.default_rng(seed)
        indices = rng.permutation(len(dataset))[:windows]
        counts = {
            "total": 0,
            "correct": 0,
            "piece": 0,
            "piece_correct": 0,
            "scalar": 0,
            "scalar_correct": 0,
            "turn": 0,
            "turn_correct": 0,
            "castle": 0,
            "castle_correct": 0,
            "ep": 0,
            "ep_correct": 0,
        }
        prior_score = 0.0
        for start in range(0, len(indices), batch_size):
            samples = [dataset[int(i)] for i in indices[start : start + batch_size]]
            batch = move_batch_to_device(collate_windows(samples), device)
            with torch.autocast(
                device_type=device.type, dtype=torch.bfloat16, enabled=enabled
            ):
                output = model(
                    batch["tokens"],
                    batch["segment_ids"],
                    padding_mask=batch["padding_mask"],
                    targets=batch["targets"],
                )
                valid = batch["targets"].ne(IGNORE_INDEX)
                predictions = chunked_argmax(
                    cast(TrainableModel, model).head,
                    output["hidden_states"][valid],
                )
            correct = predictions == batch["targets"][valid]
            targets = batch["targets"][valid]
            low, high = SLOT_CONTENT_BOUNDS
            piece = targets.ge(low) & targets.lt(high)
            scalar = ~piece
            counts["total"] += int(valid.sum())
            counts["correct"] += int(correct.sum())
            counts["piece"] += int(piece.sum())
            counts["piece_correct"] += int(correct[piece].sum())
            counts["scalar"] += int(scalar.sum())
            counts["scalar_correct"] += int(correct[scalar].sum())
            for name, (low, high) in SCALAR_CLASS_BOUNDS.items():
                member = targets.ge(low) & targets.lt(high)
                counts[name] += int(member.sum())
                counts[f"{name}_correct"] += int(correct[member].sum())
            for token, ok in zip(targets[piece].tolist(), correct[piece].tolist()):
                prior_score += float(prior[token]) if not ok else 1.0
        results[mode] = {
            "acc": counts["correct"] / max(1, counts["total"]),
            "piece_acc": counts["piece_correct"] / max(1, counts["piece"]),
            "scalar_acc": counts["scalar_correct"] / max(1, counts["scalar"]),
            "turn_acc": counts["turn_correct"] / max(1, counts["turn"]),
            "castle_acc": counts["castle_correct"] / max(1, counts["castle"]),
            "prior_baseline": prior_score / max(1, counts["piece"]),
        }
    return results


def sample_segments(games: Sequence[Any], n: int, seed: int) -> list[np.ndarray]:
    rng = np.random.default_rng(seed)
    segments: list[np.ndarray] = []
    while len(segments) < n:
        for index in rng.permutation(len(games)):
            game = game_segments(games[int(index)])
            segments.append(game[int(rng.integers(len(game)))])
            if len(segments) >= n:
                return segments
    return segments


def embed_segments(
    model: nn.Module,
    segments: list[np.ndarray],
    device: torch.device,
    batch_size: int = 256,
    bf16: bool | None = None,
) -> torch.Tensor:
    return embed_tokens(
        model,
        segments,
        device,
        batch_size=batch_size,
        bf16=bf16,
    )


def board_metadata(
    segments: list[np.ndarray],
) -> tuple[list, np.ndarray, np.ndarray]:
    import chess

    encoder = TokenStreamEncoder()
    boards = [encoder.decode(segment) for segment in segments]
    piece_values = {
        chess.PAWN: 1.0,
        chess.KNIGHT: 3.0,
        chess.BISHOP: 3.0,
        chess.ROOK: 5.0,
        chess.QUEEN: 9.0,
        chess.KING: 0.0,
    }
    piece_counts = np.array([len(board.piece_map()) for board in boards])
    materials = np.array(
        [
            sum(
                piece_values[piece.piece_type] * (1 if piece.color else -1)
                for piece in board.piece_map().values()
            )
            for board in boards
        ]
    )
    return boards, piece_counts, materials


def neighbor_stats(
    embeds: torch.Tensor,
    piece_counts: np.ndarray,
    materials: np.ndarray,
    seed: int,
    k: int = 10,
    max_pairs: int = 200_000,
) -> dict[str, float]:
    sims = (embeds @ embeds.T).numpy()
    np.fill_diagonal(sims, -np.inf)
    topk = min(k, len(sims) - 1)
    topk_mean = float(np.mean(np.sort(sims, axis=1)[:, -topk:]))
    rng = np.random.default_rng(seed)
    ii, jj = np.triu_indices(len(sims), k=1)
    if len(ii) > max_pairs:
        pick = rng.choice(len(ii), size=max_pairs, replace=False)
        ii, jj = ii[pick], jj[pick]
    top5 = np.argsort(-sims, axis=1)[:, :5]
    top5_material = float(
        np.mean(
            [
                np.mean(np.abs(materials[top5[i]] - materials[i]))
                for i in range(len(sims))
            ]
        )
    )
    return {
        f"mean_top{topk}_cosine": topk_mean,
        "mean_random_pair_cosine": float(np.mean(sims[ii, jj])),
        "top5_material_delta": top5_material,
        "random_pair_material_delta": float(
            np.mean(np.abs(materials[jj] - materials[ii]))
        ),
    }


def neighbor_examples(
    embeds: torch.Tensor,
    boards: list,
    materials: np.ndarray,
    seed: int,
    n_queries: int = 3,
    k: int = 5,
) -> list[dict]:
    sims = (embeds @ embeds.T).numpy()
    np.fill_diagonal(sims, -np.inf)
    rng = np.random.default_rng(seed)
    picks = rng.choice(len(boards), size=min(n_queries, len(boards)), replace=False)
    examples = []
    for q in picks:
        top = np.argsort(-sims[q])[:k]
        examples.append(
            {
                "query_fen": boards[int(q)].fen(),
                "query_material": float(materials[q]),
                "neighbors": [
                    {
                        "fen": boards[int(j)].fen(),
                        "similarity": float(sims[q][j]),
                        "material": float(materials[j]),
                    }
                    for j in top
                ],
            }
        )
    return examples


def write_neighbor_examples(examples: list[dict], out_dir: str | Path) -> Path:
    import chess
    import chess.svg

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    parts = [
        "<html><head><title>Neighbor examples</title>",
        "<style>",
        "body{font-family:sans-serif;background:#fff}",
        "table{border-collapse:collapse}",
        "td{padding:8px;text-align:center;vertical-align:top}",
        ".meta{font-size:13px;color:#444}",
        "</style></head><body>",
    ]
    for example in examples:
        query = chess.Board(example["query_fen"])
        parts.append(
            f"<h2>query &middot; material {example['query_material']:+.0f}</h2>"
        )
        parts.append(chess.svg.board(query, size=280))
        parts.append("<table><tr>")
        for neighbor in example["neighbors"]:
            board = chess.Board(neighbor["fen"])
            parts.append(
                f"<td>{chess.svg.board(board, size=200)}"
                f"<div class='meta'>sim={neighbor['similarity']:.3f} &middot; "
                f"material={neighbor['material']:+.0f}</div></td>"
            )
        parts.append("</tr></table>")
    parts.append("</body></html>")

    html_path = out_dir / "neighbor_examples.html"
    html_path.write_text("".join(parts))
    json_path = out_dir / "neighbor_examples.json"
    json_path.write_text(json.dumps(examples, indent=2))
    return html_path


def corrupt_segment(segment: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    low, high = SLOT_CONTENT_BOUNDS
    occupied = np.flatnonzero((segment >= low) & (segment < high) & (segment != EMPTY))
    picks = rng.choice(len(occupied), size=min(2, len(occupied)), replace=False)
    corrupted = segment.copy()
    for p in picks:
        corrupted[occupied[p]] = rng.integers(PIECE_BASE, TURN_WHITE)
    return corrupted


def random_child(board, rng: np.random.Generator):
    """Return a legal one-ply child, or None when the board is terminal."""
    moves = list(board.legal_moves)
    if not moves:
        return None
    child = board.copy()
    child.push(moves[int(rng.integers(len(moves)))])
    return child


def random_second_child(board, rng: np.random.Generator):
    """Return a legal two-ply descendant, so the side to move is unchanged."""
    child = random_child(board, rng)
    if child is None:
        return None
    return random_child(child, rng)


@torch.no_grad()
def counterfactual_stats(
    model: nn.Module,
    segments: list[np.ndarray],
    embeds: torch.Tensor,
    boards: list,
    device: torch.device,
    batch_size: int,
    n: int,
    seed: int,
) -> dict[str, float]:
    rng = np.random.default_rng(seed)
    picks = rng.choice(len(segments), size=min(n, len(segments)), replace=False)
    encoder = TokenStreamEncoder()
    children: list[np.ndarray] = []
    second_children: list[np.ndarray] = []
    corrupted: list[np.ndarray] = []
    used: list[int] = []
    for i in picks:
        board = boards[int(i)]
        child = random_child(board, rng)
        second_child = random_second_child(board, rng)
        if child is None or second_child is None:
            continue
        children.append(encoder.encode(child))
        second_children.append(encoder.encode(second_child))
        # corrupt_segment only changes piece slots, so the turn is preserved.
        corrupted.append(corrupt_segment(segments[int(i)], rng))
        used.append(int(i))
    if not used:
        return {}
    child_embeds = embed_segments(model, children, device, batch_size)
    second_child_embeds = embed_segments(model, second_children, device, batch_size)
    corrupted_embeds = embed_segments(model, corrupted, device, batch_size)
    base = embeds[torch.tensor(used)]
    used_t = torch.tensor(used)
    random_j = torch.randint(0, len(segments), (len(used),))
    clash = random_j == used_t
    while bool(clash.any()):
        random_j[clash] = torch.randint(0, len(segments), (int(clash.sum()),))
        clash = random_j == used_t
    return {
        "cos_to_move_child": torch.sum(base * child_embeds, dim=-1).mean().item(),
        "cos_to_second_child": torch.sum(base * second_child_embeds, dim=-1)
        .mean()
        .item(),
        "cos_to_corrupted": torch.sum(base * corrupted_embeds, dim=-1).mean().item(),
        "cos_to_random_position": torch.sum(base * embeds[random_j], dim=-1)
        .mean()
        .item(),
    }


def ridge_probe(
    embeds: torch.Tensor, targets: np.ndarray, seed: int
) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    indices = rng.permutation(len(embeds))
    split = int(0.8 * len(indices))
    train, test = indices[:split], indices[split:]
    x = embeds.numpy()
    y = targets
    x_mean, y_mean = x[train].mean(axis=0), y[train].mean()
    x_train = x[train] - x_mean
    x_test = x[test] - x_mean
    y_train = y[train] - y_mean
    gram = x_train.T @ x_train + 1e-2 * np.eye(x.shape[1])
    weights = np.linalg.solve(gram, x_train.T @ y_train)
    return x_test @ weights + y_mean, y[test]


def material_probe(
    embeds: torch.Tensor, materials: np.ndarray, seed: int
) -> dict[str, float]:
    predictions, y_test = ridge_probe(embeds, materials, seed)
    ss_res = float(np.sum((y_test - predictions) ** 2))
    ss_tot = float(np.sum((y_test - y_test.mean()) ** 2))
    return {"test_r2_material": 1.0 - ss_res / max(ss_tot, 1e-9)}


def material_probe_ci(
    embeds: torch.Tensor,
    materials: np.ndarray,
    seed: int,
    n_seeds: int = 5,
) -> dict[str, float]:
    """Ridge-probe R² aggregated over multiple train/test splits."""
    values = np.array(
        [
            material_probe(embeds, materials, seed + offset)["test_r2_material"]
            for offset in range(max(1, n_seeds))
        ],
        dtype=float,
    )
    mean = float(values.mean())
    std = float(values.std(ddof=1)) if values.size > 1 else 0.0
    margin = 1.96 * std / np.sqrt(values.size)
    return {
        "test_r2_material": mean,
        "test_r2_material_std": std,
        "test_r2_material_ci_low": mean - margin,
        "test_r2_material_ci_high": mean + margin,
    }


def side_to_move_probe(
    embeds: torch.Tensor, boards: list, seed: int
) -> dict[str, float]:
    import chess

    labels = np.array([1.0 if board.turn == chess.WHITE else -1.0 for board in boards])
    predictions, y_test = ridge_probe(embeds, labels, seed)
    accuracy = float(np.mean(np.sign(predictions) == np.sign(y_test)))
    return {"test_acc_side_to_move": accuracy}


def _svd_device(
    embeds: torch.Tensor, device: torch.device | str | None
) -> torch.device:
    """Resolve the device used for the PCA SVD."""
    if device is not None:
        return torch.device(device)
    return embeds.device if embeds.is_cuda else torch.device("cpu")


def phase_stats(
    embeds: torch.Tensor,
    piece_counts: np.ndarray,
    device: torch.device | str | None = None,
) -> tuple[np.ndarray, float, float]:
    """PCA phase correlation with a deterministic, non-negative sign.

    The sign of an SVD component is arbitrary; flipping each component so its
    correlation with the piece count is non-negative makes the value stable
    across samples and bootstrap resamples. The SVD runs on ``device`` (CUDA by
    default when the input is already there), which avoids the severe
    thread-oversubscription cost of small numpy SVDs on many-core hosts.
    """
    target = _svd_device(embeds, device)
    x = embeds.detach().to(device=target, dtype=torch.float32)
    x = x - x.mean(dim=0, keepdim=True)
    _, _, vt = torch.linalg.svd(x, full_matrices=False)
    projected = (x @ vt[:2].T).cpu().numpy()

    def safe_corr(values: np.ndarray, targets: np.ndarray) -> float:
        if np.std(values) == 0 or np.std(targets) == 0:
            return 0.0
        return float(np.corrcoef(values, targets)[0, 1])

    corr1 = safe_corr(projected[:, 0], piece_counts)
    corr2 = safe_corr(projected[:, 1], piece_counts)
    if corr1 < 0:
        projected[:, 0] *= -1
        corr1 = -corr1
    if corr2 < 0:
        projected[:, 1] *= -1
        corr2 = -corr2
    return projected, corr1, corr2


def phase_stats_ci(
    embeds: torch.Tensor,
    piece_counts: np.ndarray,
    seed: int,
    n_bootstrap: int = 20,
    device: torch.device | str | None = None,
) -> dict[str, float]:
    """Bootstrap confidence interval for the PCA phase correlations.

    The embedding matrix is moved to ``device`` once and each resample indexes
    it there, so every bootstrap SVD stays on the accelerator.
    """
    target = _svd_device(embeds, device)
    x = embeds.detach().to(device=target, dtype=torch.float32)
    _, corr1, corr2 = phase_stats(x, piece_counts, device=target)
    rng = np.random.default_rng(seed)
    n = x.shape[0]
    values = []
    for _ in range(max(2, n_bootstrap)):
        indices = rng.integers(0, n, n)
        index = torch.from_numpy(indices).to(target)
        _, c1, c2 = phase_stats(x[index], piece_counts[indices], device=target)
        values.append((c1, c2))
    array = np.asarray(values, dtype=float)
    pc1 = array[:, 0]
    pc2 = array[:, 1]
    metrics = {
        "pc1_piece_corr": corr1,
        "pc1_piece_corr_std": float(pc1.std(ddof=1)),
        "pc1_piece_corr_ci_low": float(np.percentile(pc1, 2.5)),
        "pc1_piece_corr_ci_high": float(np.percentile(pc1, 97.5)),
        "pc2_piece_corr": corr2,
        "pc2_piece_corr_std": float(pc2.std(ddof=1)),
        "pc2_piece_corr_ci_low": float(np.percentile(pc2, 2.5)),
        "pc2_piece_corr_ci_high": float(np.percentile(pc2, 97.5)),
    }
    return metrics


def plot_phase_projection(
    projected: np.ndarray, piece_counts: np.ndarray, out_dir: str | Path
) -> Path:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    out_path = Path(out_dir) / "pca_phase.png"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    plt.figure(figsize=(8, 6))
    scatter = plt.scatter(
        projected[:, 0], projected[:, 1], c=piece_counts, s=6, cmap="viridis"
    )
    plt.colorbar(scatter, label="pieces on board")
    plt.xlabel("PC1")
    plt.ylabel("PC2")
    plt.title("Position embeddings coloured by game phase")
    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close()
    return out_path


@torch.no_grad()
def full_eval(
    model: nn.Module,
    val_games: Sequence[Any],
    device: torch.device,
    *,
    windows: int = 20,
    batch_size: int = 8,
    max_seq_len: int = 2048,
    max_segments: int = 128,
    pool_size: int = 1024,
    counterfactual_n: int = 256,
    seed: int = 17,
    plot_dir: str | Path | None = None,
    examples_dir: str | Path | None = None,
    bf16: bool | None = None,
) -> dict[str, float]:
    was_training = model.training
    model.eval()
    metrics: dict[str, float] = {}
    prior = token_prior(val_games)
    for mode, stats in mlm_breakdown(
        model,
        val_games,
        device,
        windows=windows,
        batch_size=batch_size,
        seed=seed,
        max_seq_len=max_seq_len,
        max_segments=max_segments,
        prior=prior,
        bf16=bf16,
    ).items():
        for key, value in stats.items():
            metrics[f"mlm_{mode}_{key}"] = value
    segments = sample_segments(val_games, pool_size, seed)
    if len(segments) >= 8:
        embeds = embed_segments(model, segments, device, bf16=bf16)
        boards, piece_counts, materials = board_metadata(segments)
        metrics.update(neighbor_stats(embeds, piece_counts, materials, seed))
        if examples_dir is not None:
            examples = neighbor_examples(embeds, boards, materials, seed)
            write_neighbor_examples(examples, examples_dir)
        if counterfactual_n > 0:
            metrics.update(
                counterfactual_stats(
                    model,
                    segments,
                    embeds,
                    boards,
                    device,
                    batch_size,
                    counterfactual_n,
                    seed,
                )
            )
        metrics.update(material_probe_ci(embeds, materials, seed))
        metrics.update(side_to_move_probe(embeds, boards, seed))
        projected, _, _ = phase_stats(embeds, piece_counts, device=device)
        metrics.update(phase_stats_ci(embeds, piece_counts, seed, device=device))
        if plot_dir is not None:
            plot_phase_projection(projected, piece_counts, plot_dir)
    if was_training:
        model.train()
    return metrics
