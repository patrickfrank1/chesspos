#!/usr/bin/env bash
# Full-parameter fine-tune of the 8:4 / latent-256 attention autoencoder
# (`run_ae_d512l8d4_nodca_100k`) on the two downstream tasks.
#
#   score      White-POV game-result regression on patrickfrank1/chess-positions
#              (200k train games, 3 epochs, held-out 20k-game test eval).
#   sacrifice  sacrifice-theme classification on the full 6.16M Lichess puzzle
#              corpus (3 epochs, natural-prevalence validation).
#   sacrifice_position
#              sacrifice classification on one position per puzzle (the
#              critical position, packed[0]), for the input ablation.
#              POSITION_FEATURE=decoder puts the head on the decoder readout.
#   all        score, then sacrifice; writes <out>/score.done / sacrifice.done.
#
# The encoder blocks, the attention bottleneck and the task head all train
# (`--feature full --unfreeze-all`; `full` is the bottleneck recipe for this
# architecture). The decoder is not part of the downstream graph.
#
# Env overrides: CHECKPOINT, OUT_ROOT, DATA_DIR, TRAIN_GAMES, SCORE_EPOCHS,
# SACRIFICE_EPOCHS, BATCH_SCORE, BATCH_SACRIFICE, ENCODER_LR, HEAD_LR,
# NUM_WORKERS, POSITION_EPOCHS, BATCH_POSITION, POSITION_INDEX, POSITION_OUT,
# POSITION_FEATURE.
set -euo pipefail

# Plain ssh shells have no HF_TOKEN; the box keeps it in /root/.hf_token.
if [ -z "${HF_TOKEN:-}" ] && [ -f /root/.hf_token ]; then
    HF_TOKEN=$(cat /root/.hf_token)
    export HF_TOKEN
fi

TASK="${1:?usage: run_downstream_finetune.sh all|score|sacrifice|sacrifice_position}"
CHECKPOINT="${CHECKPOINT:-data/models/ae_8x4/best_step86000.pt}"
OUT_ROOT="${OUT_ROOT:-data/models/downstream_finetune/ae8x4}"
DATA_DIR="${DATA_DIR:-data/processed/puzzles}"
TRAIN_GAMES="${TRAIN_GAMES:-200000}"
SCORE_EPOCHS="${SCORE_EPOCHS:-3}"
SACRIFICE_EPOCHS="${SACRIFICE_EPOCHS:-3}"
POSITION_EPOCHS="${POSITION_EPOCHS:-1}"
POSITION_INDEX="${POSITION_INDEX:-0}"
POSITION_FEATURE="${POSITION_FEATURE:-full}"
BATCH_SCORE="${BATCH_SCORE:-256}"
BATCH_SACRIFICE="${BATCH_SACRIFICE:-128}"
BATCH_POSITION="${BATCH_POSITION:-256}"
ENCODER_LR="${ENCODER_LR:-1e-5}"
HEAD_LR="${HEAD_LR:-1e-3}"
NUM_WORKERS="${NUM_WORKERS:-12}"

mkdir -p "$OUT_ROOT"

if [ "$TASK" = "all" ]; then
    bash "$0" score
    touch "$OUT_ROOT/score.done"
    bash "$0" sacrifice
    touch "$OUT_ROOT/sacrifice.done"
    echo "all downstream fine-tunes complete"
    exit 0
fi

if [ "$TASK" = "score" ]; then
    if [ -f "$OUT_ROOT/score.done" ]; then
        echo "score fine-tune already complete"
        exit 0
    fi
    PYTHONPATH=. python3 src/run/train_score_probe.py \
        --checkpoint "$CHECKPOINT" \
        --remote-repo patrickfrank1/chess-positions \
        --remote-split train \
        --limit "$TRAIN_GAMES" \
        --epochs "$SCORE_EPOCHS" \
        --batch-size "$BATCH_SCORE" \
        --num-workers "$NUM_WORKERS" \
        --feature full \
        --unfreeze-all \
        --encoder-lr "$ENCODER_LR" \
        --lr "$HEAD_LR" \
        --amp bf16 \
        --log-every 500 \
        --output-dir "$OUT_ROOT/score"
    PYTHONPATH=. python3 src/run/eval_score_probe.py \
        --checkpoint "$OUT_ROOT/score/best.pt" \
        --remote-repo patrickfrank1/chess-positions \
        --remote-split test \
        --limit 20000 \
        --batch-size "$BATCH_SCORE" \
        --num-workers "$NUM_WORKERS" \
        --amp bf16 \
        --output-dir "$OUT_ROOT/score_test"
    exit 0
fi

if [ "$TASK" = "sacrifice" ]; then
    resume_args=()
    if [ -f "$OUT_ROOT/sacrifice/last.pt" ]; then
        done_epoch=$(python3 -c \
            'import sys, torch; print(torch.load(sys.argv[1], map_location="cpu", weights_only=False)["epoch"])' \
            "$OUT_ROOT/sacrifice/last.pt")
        if [ "$done_epoch" -ge "$SACRIFICE_EPOCHS" ]; then
            echo "sacrifice fine-tune already complete (epoch $done_epoch)"
            exit 0
        fi
        echo "resuming sacrifice fine-tune after epoch $done_epoch"
        resume_args=(--resume "$OUT_ROOT/sacrifice/last.pt")
    fi
    PYTHONPATH=. python3 src/run/train_puzzle_classifier.py \
        --data-dir "$DATA_DIR" \
        --theme sacrifice \
        --checkpoint "$CHECKPOINT" \
        --output-dir "$OUT_ROOT/sacrifice" \
        --epochs "$SACRIFICE_EPOCHS" \
        --batch-size "$BATCH_SACRIFICE" \
        --num-workers "$NUM_WORKERS" \
        --feature full \
        --unfreeze-all \
        --encoder-lr "$ENCODER_LR" \
        --lr "$HEAD_LR" \
        --amp bf16 \
        --log-every 500 \
        "${resume_args[@]}"
    exit 0
fi

if [ "$TASK" = "sacrifice_position" ]; then
    position_out="${POSITION_OUT:-$OUT_ROOT/sacrifice_position}"
    mkdir -p "$position_out"
    resume_args=()
    if [ -f "$position_out/last.pt" ]; then
        done_epoch=$(python3 -c \
            'import sys, torch; print(torch.load(sys.argv[1], map_location="cpu", weights_only=False)["epoch"])' \
            "$position_out/last.pt")
        if [ "$done_epoch" -ge "$POSITION_EPOCHS" ]; then
            echo "single-position fine-tune already complete (epoch $done_epoch)"
            exit 0
        fi
        echo "resuming single-position fine-tune after epoch $done_epoch"
        resume_args=(--resume "$position_out/last.pt")
    fi
    PYTHONPATH=. python3 src/run/train_puzzle_classifier.py \
        --data-dir "$DATA_DIR" \
        --theme sacrifice \
        --checkpoint "$CHECKPOINT" \
        --output-dir "$position_out" \
        --epochs "$POSITION_EPOCHS" \
        --batch-size "$BATCH_POSITION" \
        --num-workers "$NUM_WORKERS" \
        --feature "$POSITION_FEATURE" \
        --unfreeze-all \
        --encoder-lr "$ENCODER_LR" \
        --lr "$HEAD_LR" \
        --amp bf16 \
        --log-every 500 \
        --single-position \
        --position-index "$POSITION_INDEX" \
        "${resume_args[@]}"
    exit 0
fi

echo "unknown task: $TASK" >&2
exit 2
