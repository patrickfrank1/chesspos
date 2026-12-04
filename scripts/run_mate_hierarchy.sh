#!/usr/bin/env bash
# Mate hierarchy: parent `mate` is reused from the flat sweep; each named mate
# child is trained on mate-only puzzles with the other mate puzzles as
# negatives, initialized from the parent encoder.
set -uo pipefail

cd /workspace/chesspos
export PYTHONPATH=/workspace/chesspos
export TORCHINDUCTOR_COMPILE_THREADS=1
if [ -z "${HF_TOKEN:-}" ] && [ -f /root/.hf_token ]; then
    export HF_TOKEN=$(cat /root/.hf_token)
fi

CHECKPOINT="${CHECKPOINT:-data/models/ae_8x4/best_step86000.pt}"
PARENT_CHECKPOINT="${PARENT_CHECKPOINT:-data/models/theme_finetune_15ep_dropout01/mate/best.pt}"
PARENT_DIR="${PARENT_DIR:-data/models/theme_finetune_15ep_dropout01/mate}"
DATA_DIR="${DATA_DIR:-data/processed/puzzles}"
OUT_ROOT="${OUT_ROOT:-data/models/mate_hierarchy}"
EPOCHS="${EPOCHS:-15}"
BATCH_SIZE="${BATCH_SIZE:-256}"
ENCODER_LR="${ENCODER_LR:-1e-5}"
HEAD_LR="${HEAD_LR:-1e-3}"
NUM_WORKERS="${NUM_WORKERS:-12}"
EVAL_BATCH_SIZE="${EVAL_BATCH_SIZE:-512}"
EVAL_WORKERS="${EVAL_WORKERS:-8}"
VAL_LIMIT="${VAL_LIMIT:-100000}"
EARLY_STOP_PATIENCE="${EARLY_STOP_PATIENCE:-2}"
COMPILE="${COMPILE:-1}"
HF_BUCKET_PREFIX="${HF_BUCKET_PREFIX:-hf://buckets/patrickfrank1/chesspos-checkpoints/downstream/ae8x4_mate_hierarchy}"
THEMES="${THEMES:-balestraMate vukovicMate doubleBishopMate bodenMate dovetailMate killBoxMate mateIn5 blindSwineMate morphysMate anastasiaMate arabianMate triangleMate swallowstailMate hookMate cornerMate epauletteMate smotheredMate mateIn4 operaMate pillsburysMate mateIn3 backRankMate mateIn2 mateIn1}"

if [ ! -f "$PARENT_CHECKPOINT" ]; then
    echo "missing parent checkpoint: $PARENT_CHECKPOINT" >&2
    exit 2
fi

mkdir -p "$OUT_ROOT/parent"
cp -f "$PARENT_DIR/metrics.json" "$OUT_ROOT/parent/" 2>/dev/null || true
cp -f "$PARENT_DIR/scores.npz" "$OUT_ROOT/parent/" 2>/dev/null || true
cp -f "$PARENT_DIR/history.json" "$OUT_ROOT/parent/" 2>/dev/null || true

read -r -a theme_list <<< "$THEMES"
echo "$(date -u +%FT%TZ) mate hierarchy over ${#theme_list[@]} children"
for theme in "${theme_list[@]}"; do
    out="$OUT_ROOT/$theme"
    mkdir -p "$out"
    if [ -f "$out/metrics.json" ]; then
        echo "$(date -u +%FT%TZ) skip $theme (metrics.json exists)"
        continue
    fi

    resume_args=()
    if [ -f "$out/last.pt" ]; then
        resume_args=(--resume "$out/last.pt")
        echo "$(date -u +%FT%TZ) resuming $theme"
    else
        echo "$(date -u +%FT%TZ) training $theme"
    fi
    compile_args=()
    if [ "$COMPILE" = "1" ]; then
        compile_args=(--compile)
    fi

    start=$(date +%s)
    PYTHONPATH=. python3 src/run/train_puzzle_classifier.py \
        --data-dir "$DATA_DIR" \
        --theme "$theme" \
        --restrict-theme mate \
        --checkpoint "$CHECKPOINT" \
        --parent-checkpoint "$PARENT_CHECKPOINT" \
        --output-dir "$out" \
        --epochs "$EPOCHS" \
        --batch-size "$BATCH_SIZE" \
        --num-workers "$NUM_WORKERS" \
        --feature full \
        --unfreeze-all \
        --encoder-lr "$ENCODER_LR" \
        --lr "$HEAD_LR" \
        --amp bf16 \
        --dropout 0.1 \
        --log-every 200 \
        --balanced-single-position \
        --position-index 0 \
        --val-limit "$VAL_LIMIT" \
        --early-stop-patience "$EARLY_STOP_PATIENCE" \
        "${compile_args[@]}" \
        "${resume_args[@]}" 2>&1 | tee "$out/train.log"
    status=${PIPESTATUS[0]}
    if [ "$status" -ne 0 ]; then
        echo "$(date -u +%FT%TZ) training failed for $theme (status $status)"
        printf '%s\n' "$status" > "$out/train.failed"
        continue
    fi

    PYTHONPATH=. python3 scripts/eval/eval_sacrifice_positions.py \
        --data-dir "$DATA_DIR" \
        --theme "$theme" \
        --restrict-theme mate \
        --checkpoint "$out/best.pt" \
        --position-index 0 \
        --val-ratio 0.1 \
        --batch-size "$EVAL_BATCH_SIZE" \
        --num-workers "$EVAL_WORKERS" \
        --amp bf16 \
        --output "$out/scores.npz" \
        --metrics-output "$out/metrics.json" 2>&1 | tee "$out/eval.log"
    status=${PIPESTATUS[0]}
    if [ "$status" -ne 0 ]; then
        echo "$(date -u +%FT%TZ) evaluation failed for $theme (status $status)"
        printf '%s\n' "$status" > "$out/eval.failed"
        continue
    fi

    PYTHONPATH=. python3 scripts/analysis/plot_sacrifice_curves.py \
        --series "$theme=$out/scores.npz" \
        --output "$out/curves.png" \
        --output-pr "$out/pr_curve.png" \
        --output-roc "$out/auroc_curve.png" \
        --title "8:4 AE mate hierarchy - $theme (mate-only)" 2>&1 | tee -a "$out/eval.log"

    PYTHONPATH=. python3 scripts/analysis/plot_calibration.py \
        --calibration "$out/calibration.json" \
        --output "$out/calibration.png" \
        --title "8:4 AE mate hierarchy - $theme (mate-only)" 2>&1 | tee -a "$out/eval.log"

    elapsed=$(( $(date +%s) - start ))
    echo "$(date -u +%FT%TZ) finished $theme in ${elapsed}s"
    if [ -n "$HF_BUCKET_PREFIX" ]; then
        hf buckets sync "$out" "$HF_BUCKET_PREFIX/$theme/" \
            --exclude '*.tmp' 2>&1 | tee -a "$out/sync.log" || true
    fi
done

PYTHONPATH=. python3 scripts/analysis/summarize_theme_sweep.py \
    --root "$OUT_ROOT" \
    --output-dir "$OUT_ROOT/summary" 2>&1 | tee "$OUT_ROOT/summary.log"

if [ -n "$HF_BUCKET_PREFIX" ]; then
    hf buckets sync "$OUT_ROOT/summary" "$HF_BUCKET_PREFIX/summary/" \
        --exclude '*.tmp' 2>&1 || true
fi

echo "$(date -u +%FT%TZ) mate hierarchy complete"
