"""Embed positions from one optimized token shard for geometry analysis.

Each position is embedded as its own single-position window
(``CLS + segment + SEP``) through the checkpoint's native bottleneck. The
script also decodes the boards to derive ply, material, phase, and an opening
signature from the first moves of each game.

Example:

    PYTHONPATH=. python3 scripts/analysis/embed_game_positions.py \
        --tokens-parquet data/hf-optimized/.../batch_0000.parquet \
        --checkpoint data/models/s20m_30k_d512_v4/last.pt \
        --output-dir data/eval/s20m_downstream/games_2023-01
"""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
from pathlib import Path

import chess
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import torch

from src.dataset.motif_features import decode_tokens, split_content_positions
from src.dataset.token_stream import TokenStreamEncoder
from src.evaluation.core.embeddings import embed_tokens
from src.evaluation.observability.loading import load_checkpoint

PIECE_VALUES = {
    chess.PAWN: 1,
    chess.KNIGHT: 3,
    chess.BISHOP: 3,
    chess.ROOK: 5,
    chess.QUEEN: 9,
}
OPENING_PLIES = 12
SIGNATURE_PLIES = 6


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tokens-parquet", required=True)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--max-games", type=int, default=1500)
    parser.add_argument("--per-game-cap", type=int, default=40)
    parser.add_argument("--max-positions", type=int, default=60000)
    parser.add_argument("--batch-size", type=int, default=1024)
    parser.add_argument("--device", default=None)
    parser.add_argument("--amp", choices=("none", "bf16"), default="bf16")
    parser.add_argument("--seed", type=int, default=17)
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args()


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _material(board: chess.Board) -> tuple[int, int, int]:
    balance = 0
    pieces = 0
    for square, piece in board.piece_map().items():
        value = PIECE_VALUES.get(piece.piece_type, 0)
        if piece.color == chess.WHITE:
            balance += value
        else:
            balance -= value
        if piece.piece_type != chess.KING:
            pieces += 1
    return balance, pieces, int(board.turn)


def _phase(ply: int) -> str:
    if ply <= 12:
        return "opening"
    if ply <= 40:
        return "middlegame"
    return "endgame"


def _next_move(board: chess.Board, target: chess.Board) -> chess.Move | None:
    target_key = target._transposition_key()
    for move in board.legal_moves:
        probe = board.copy(stack=False)
        probe.push(move)
        if probe._transposition_key() == target_key:
            return move
    return None


def _opening_signature(boards: list[chess.Board]) -> str:
    moves: list[str] = []
    for index in range(min(len(boards) - 1, OPENING_PLIES)):
        move = _next_move(boards[index], boards[index + 1])
        if move is None:
            break
        moves.append(move.uci())
        if len(moves) >= SIGNATURE_PLIES:
            break
    return " ".join(moves) if moves else "unknown"


def _sample_indices(count: int, cap: int, rng: np.random.Generator) -> np.ndarray:
    if count <= cap:
        return np.arange(count, dtype=np.int64)
    chosen = rng.choice(count, size=cap, replace=False)
    return np.sort(chosen).astype(np.int64)


def main() -> int:
    args = parse_args()
    device = torch.device(
        args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    )
    output_dir = Path(args.output_dir)
    if output_dir.exists():
        if not args.overwrite:
            raise SystemExit(f"{output_dir} exists; pass --overwrite to replace it")
        shutil.rmtree(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    model, info = load_checkpoint(args.checkpoint, device)
    latent_dim = int(getattr(model.config, "latent_dim", model.config.d_model))
    decoder = TokenStreamEncoder()
    rng = np.random.default_rng(args.seed)

    table = pq.read_table(
        args.tokens_parquet,
        columns=[
            "game_id",
            "n_positions",
            "tokens",
            "white_elo",
            "black_elo",
            "result",
            "row_index",
        ],
    )
    game_ids = table.column("game_id").to_pylist()
    positions = table.column("n_positions").to_pylist()
    blobs = table.column("tokens").to_pylist()
    white_elo = table.column("white_elo").to_pylist()
    black_elo = table.column("black_elo").to_pylist()
    results = table.column("result").to_pylist()
    row_index = table.column("row_index").to_pylist()

    segments: list[np.ndarray] = []
    rows: list[dict] = []
    used_games = 0
    for row in range(table.num_rows):
        if used_games >= args.max_games or len(segments) >= args.max_positions:
            break
        n_positions = int(positions[row])
        if n_positions <= 0:
            continue
        stream = decode_tokens(blobs[row], n_positions)
        parts = split_content_positions(stream)
        boards = [decoder.decode(part) for part in parts]
        signature = _opening_signature(boards)
        selected = _sample_indices(len(parts), args.per_game_cap, rng)
        remaining = args.max_positions - len(segments)
        selected = selected[:remaining]
        for position_index in selected:
            board = boards[int(position_index)]
            balance, pieces, turn = _material(board)
            segments.append(parts[int(position_index)])
            rows.append(
                {
                    "game_id": int(game_ids[row]),
                    "row_index": int(row_index[row]),
                    "ply": int(position_index) + 1,
                    "phase": _phase(int(position_index) + 1),
                    "result": int(results[row]),
                    "white_elo": int(white_elo[row]),
                    "black_elo": int(black_elo[row]),
                    "material": balance,
                    "pieces": pieces,
                    "turn": turn,
                    "opening": signature,
                    "fen": board.fen(),
                }
            )
        used_games += 1

    if not segments:
        raise SystemExit("no positions selected")
    print(
        f"selected {len(segments)} positions from {used_games} games "
        f"({len(set(row['opening'] for row in rows))} opening signatures)",
        flush=True,
    )
    vectors = embed_tokens(
        model,
        segments,
        device,
        batch_size=args.batch_size,
        bf16=args.amp == "bf16" and device.type == "cuda",
    ).numpy()
    np.save(output_dir / "embeddings_f16.npy", vectors.astype(np.float16))

    metadata = pa.table(
        {
            "game_id": pa.array([row["game_id"] for row in rows], pa.int64()),
            "row_index": pa.array([row["row_index"] for row in rows], pa.int64()),
            "ply": pa.array([row["ply"] for row in rows], pa.int32()),
            "phase": pa.array([row["phase"] for row in rows], pa.string()),
            "result": pa.array([row["result"] for row in rows], pa.int8()),
            "white_elo": pa.array([row["white_elo"] for row in rows], pa.int16()),
            "black_elo": pa.array([row["black_elo"] for row in rows], pa.int16()),
            "material": pa.array([row["material"] for row in rows], pa.int16()),
            "pieces": pa.array([row["pieces"] for row in rows], pa.int8()),
            "turn": pa.array([row["turn"] for row in rows], pa.int8()),
            "opening": pa.array([row["opening"] for row in rows], pa.string()),
            "fen": pa.array([row["fen"] for row in rows], pa.string()),
        }
    )
    pq.write_table(metadata, output_dir / "metadata.parquet", compression="zstd")

    manifest = {
        "checkpoint": args.checkpoint,
        "checkpoint_sha256": _sha256(Path(args.checkpoint)),
        "tokens_parquet": args.tokens_parquet,
        "positions": len(rows),
        "games": used_games,
        "latent_dim": latent_dim,
        "dtype": "float16",
        "embedding_file": "embeddings_f16.npy",
        "metadata_file": "metadata.parquet",
        "checkpoint_info": info,
    }
    (output_dir / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(f"wrote {len(rows)} embeddings to {output_dir}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
