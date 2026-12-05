#!/usr/bin/env bash
# Sequential binary-classifier sweep over every puzzle theme.
#
# For each theme, fine-tunes the 8:4 / latent-256 attention autoencoder on the
# critical position (`packed[0]`) with every positive used once per epoch and
# an equal number of rolling negatives, then evaluates on the natural-
# prevalence validation split, saves PR/ROC curves, and syncs the run to the
# HuggingFace bucket.
#
# Env overrides: CHECKPOINT, DATA_DIR, OUT_ROOT, EPOCHS, BATCH_SIZE,
# ENCODER_LR, HEAD_LR, NUM_WORKERS, EVAL_BATCH_SIZE, EVAL_WORKERS,
# VAL_RATIO, VAL_LIMIT, EARLY_STOP_PATIENCE, DROPOUT, ORDER_BY, LOG_EVERY,
# COMPILE, THEMES_FILE, HF_BUCKET_PREFIX, THEMES.
set -uo pipefail

if [ -z "${HF_TOKEN:-}" ] && [ -f /root/.hf_token ]; then
    HF_TOKEN=$(cat /root/.hf_token)
    export HF_TOKEN
fi

CHECKPOINT="${CHECKPOINT:-data/models/ae_8x4/best_step86000.pt}"
DATA_DIR="${DATA_DIR:-data/processed/puzzles}"
OUT_ROOT="${OUT_ROOT:-data/models/downstream_finetune/ae8x4_themes}"
EPOCHS="${EPOCHS:-3}"
BATCH_SIZE="${BATCH_SIZE:-256}"
ENCODER_LR="${ENCODER_LR:-1e-5}"
HEAD_LR="${HEAD_LR:-1e-3}"
NUM_WORKERS="${NUM_WORKERS:-12}"
EVAL_BATCH_SIZE="${EVAL_BATCH_SIZE:-512}"
EVAL_WORKERS="${EVAL_WORKERS:-8}"
VAL_RATIO="${VAL_RATIO:-0.1}"
VAL_LIMIT="${VAL_LIMIT:-}"
EARLY_STOP_PATIENCE="${EARLY_STOP_PATIENCE:-}"
DROPOUT="${DROPOUT:-0.0}"
ORDER_BY="${ORDER_BY:-}"
LOG_EVERY="${LOG_EVERY:-200}"
COMPILE="${COMPILE:-1}"
THEMES_FILE="${THEMES_FILE:-$OUT_ROOT/themes.txt}"
HF_BUCKET_PREFIX="${HF_BUCKET_PREFIX:-hf://buckets/patrickfrank1/chesspos-checkpoints/downstream/ae8x4_themes}"

mkdir -p "$OUT_ROOT"

if [ -n "${THEMES:-}" ]; then
    read -r -a theme_list <<< "$THEMES"
elif [ -f "$THEMES_FILE" ]; then
    mapfile -t theme_list < "$THEMES_FILE"
else
    PYTHONPATH=. python3 - "$DATA_DIR" "$THEMES_FILE" "$ORDER_BY" <<'PY'
import sys
from pathlib import Path
import pyarrow.compute as pc
import pyarrow.parquet as pq

data_dir, output = Path(sys.argv[1]), Path(sys.argv[2])
order_by = sys.argv[3] if len(sys.argv) > 3 else ""
paths = sorted(data_dir.glob("*.parquet"))
if not paths:
    raise SystemExit(f"no parquet shards under {data_dir}")
schema = pq.read_schema(paths[0])
metadata = {"puzzle_id", "previous_position", "packed", "n_positions", "rating"}
themes = [name for name in schema.names if name not in metadata]
if order_by == "prevalence_asc":
    counts = {theme: 0 for theme in themes}
    for path in paths:
        table = pq.read_table(path, columns=themes)
        for theme in themes:
            counts[theme] += int(pc.sum(table[theme]).as_py() or 0)
    themes = sorted(themes, key=lambda theme: (counts[theme], theme))
    print("theme positive counts:", ", ".join(f"{t}={counts[t]}" for t in themes[:5]))
elif order_by:
    raise SystemExit(f"unknown ORDER_BY={order_by!r}")
output.parent.mkdir(parents=True, exist_ok=True)
output.write_text("\n".join(themes) + "\n")
print(f"wrote {len(themes)} themes to {output}")
PY
    mapfile -t theme_list < "$THEMES_FILE"
fi

echo "$(date -u +%FT%TZ) starting sweep over ${#theme_list[@]} themes"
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
    val_limit_args=()
    if [ -n "$VAL_LIMIT" ]; then
        val_limit_args=(--val-limit "$VAL_LIMIT")
    fi
    early_stop_args=()
    if [ -n "$EARLY_STOP_PATIENCE" ]; then
        early_stop_args=(--early-stop-patience "$EARLY_STOP_PATIENCE")
    fi

    start=$(date +%s)
    PYTHONPATH=. python3 src/run/train_puzzle_classifier.py \
        --data-dir "$DATA_DIR" \
        --theme "$theme" \
        --checkpoint "$CHECKPOINT" \
        --output-dir "$out" \
        --epochs "$EPOCHS" \
        --batch-size "$BATCH_SIZE" \
        --num-workers "$NUM_WORKERS" \
        --feature full \
        --unfreeze-all \
        --encoder-lr "$ENCODER_LR" \
        --lr "$HEAD_LR" \
        --amp bf16 \
        --dropout "$DROPOUT" \
        --log-every "$LOG_EVERY" \
        --balanced-single-position \
        --position-index 0 \
        "${compile_args[@]}" \
        "${val_limit_args[@]}" \
        "${early_stop_args[@]}" \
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
        --checkpoint "$out/best.pt" \
        --position-index 0 \
        --val-ratio "$VAL_RATIO" \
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
        --title "8:4 AE - $theme (critical position)" 2>&1 | tee -a "$out/eval.log"
    status=${PIPESTATUS[0]}
    if [ "$status" -ne 0 ]; then
        echo "$(date -u +%FT%TZ) curve plot failed for $theme (status $status)"
        printf '%s\n' "$status" > "$out/plot.failed"
    fi

    PYTHONPATH=. python3 scripts/analysis/plot_calibration.py \
        --calibration "$out/calibration.json" \
        --output "$out/calibration.png" \
        --title "8:4 AE - $theme (critical position)" 2>&1 | tee -a "$out/eval.log"
    status=${PIPESTATUS[0]}
    if [ "$status" -ne 0 ]; then
        echo "$(date -u +%FT%TZ) calibration plot failed for $theme (status $status)"
        printf '%s\n' "$status" > "$out/calibration.failed"
    fi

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

echo "$(date -u +%FT%TZ) sweep complete"
