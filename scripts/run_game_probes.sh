#!/usr/bin/env bash
# Six game-level probes on the 8:4 autoencoder bottleneck (20k-step cap).
#
# Targets: score (-1/0/+1), Elo pair, game length.
# Inputs:  one position (fixed early ply) or a 16-position sequence.
set -euo pipefail

cd /workspace/chesspos
export PYTHONPATH=/workspace/chesspos
export TORCHINDUCTOR_COMPILE_THREADS=1
if [ -z "${HF_TOKEN:-}" ] && [ -f /root/.hf_token ]; then
    HF_TOKEN=$(cat /root/.hf_token)
    export HF_TOKEN
fi

CHECKPOINT="${CHECKPOINT:-data/models/ae_8x4/best_step86000.pt}"
OUT_ROOT="${OUT_ROOT:-data/models/game_probes}"
MAX_STEPS="${MAX_STEPS:-20000}"
EVAL_EVERY="${EVAL_EVERY:-1000}"
EARLY_STOP_PATIENCE="${EARLY_STOP_PATIENCE:-5}"
EARLY_STOP_MIN_DELTA="${EARLY_STOP_MIN_DELTA:-0.0001}"
LIMIT="${LIMIT:-200000}"
TEST_LIMIT="${TEST_LIMIT:-20000}"
NUM_WORKERS="${NUM_WORKERS:-12}"
SEQ_WINDOW="${SEQ_WINDOW:-16}"
POS_BATCH="${POS_BATCH:-256}"
SEQ_BATCH="${SEQ_BATCH:-64}"
REMOTE_REPO="${REMOTE_REPO:-patrickfrank1/chess-positions}"
CACHE="${CACHE:-data/hf-shards}"

run_one() {
    local target="$1"
    local input="$2"
    local out="$OUT_ROOT/${target}_${input}"

    if [ -f "$out/metrics.json" ]; then
        echo "$(date -u +%FT%TZ) skip $target/$input (metrics.json exists)"
        return
    fi
    mkdir -p "$out"

    local window batch extra
    if [ "$input" = "sequence" ]; then
        window="$SEQ_WINDOW"
        batch="$SEQ_BATCH"
    else
        window=1
        batch="$POS_BATCH"
    fi
    extra=(--window "$window")

    local resume_args=()
    if [ -f "$out/last.pt" ]; then
        resume_args=(--resume "$out/last.pt")
        echo "$(date -u +%FT%TZ) resuming $target/$input"
    else
        echo "$(date -u +%FT%TZ) training $target/$input"
    fi

    PYTHONPATH=. python3 src/run/train_game_probe.py \
        --target "$target" \
        --input "$input" \
        --checkpoint "$CHECKPOINT" \
        --output-dir "$out" \
        --remote-repo "$REMOTE_REPO" \
        --remote-split train \
        --test-split test \
        --remote-cache-dir "$CACHE" \
        --limit "$LIMIT" \
        --test-limit "$TEST_LIMIT" \
        --max-steps "$MAX_STEPS" \
        --eval-every "$EVAL_EVERY" \
        --early-stop-patience "$EARLY_STOP_PATIENCE" \
        --early-stop-min-delta "$EARLY_STOP_MIN_DELTA" \
        --batch-size "$batch" \
        --num-workers "$NUM_WORKERS" \
        --amp bf16 \
        --log-every 100 \
        "${extra[@]}" \
        "${resume_args[@]}" 2>&1 | tee -a "$out/train.log"
}

# Score first, then Elo, then length; position before sequence per target.
run_one score position
run_one score sequence
run_one elo position
run_one elo sequence
run_one length position
run_one length sequence

echo "$(date -u +%FT%TZ) all game probes complete"
