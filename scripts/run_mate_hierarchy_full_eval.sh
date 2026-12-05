#!/usr/bin/env bash
# Score every mate-hierarchy child on the full validation set (not mate-only)
# so the end-to-end parent x child score can be compared with the flat child.
set -uo pipefail

cd /workspace/chesspos
export PYTHONPATH=/workspace/chesspos
export TORCHINDUCTOR_COMPILE_THREADS=1
if [ -z "${HF_TOKEN:-}" ] && [ -f /root/.hf_token ]; then
    export HF_TOKEN=$(cat /root/.hf_token)
fi

DATA_DIR="${DATA_DIR:-data/processed/puzzles}"
MODELS_ROOT="${MODELS_ROOT:-data/models/mate_hierarchy}"
OUT_ROOT="${OUT_ROOT:-data/models/mate_hierarchy_full}"
BATCH_SIZE="${BATCH_SIZE:-512}"
NUM_WORKERS="${NUM_WORKERS:-8}"
THEMES="${THEMES:-balestraMate vukovicMate doubleBishopMate bodenMate dovetailMate killBoxMate mateIn5 blindSwineMate morphysMate anastasiaMate arabianMate triangleMate swallowstailMate hookMate cornerMate epauletteMate smotheredMate mateIn4 operaMate pillsburysMate mateIn3 backRankMate mateIn2 mateIn1}"

read -r -a theme_list <<< "$THEMES"
for theme in "${theme_list[@]}"; do
    checkpoint="$MODELS_ROOT/$theme/best.pt"
    out="$OUT_ROOT/$theme"
    mkdir -p "$out"
    if [ -f "$out/metrics.json" ]; then
        echo "skip $theme"
        continue
    fi
    echo "$(date -u +%FT%TZ) full eval $theme"
    PYTHONPATH=. python3 scripts/eval/eval_sacrifice_positions.py \
        --data-dir "$DATA_DIR" \
        --theme "$theme" \
        --checkpoint "$checkpoint" \
        --position-index 0 \
        --val-ratio 0.1 \
        --batch-size "$BATCH_SIZE" \
        --num-workers "$NUM_WORKERS" \
        --amp bf16 \
        --output "$out/scores.npz" \
        --metrics-output "$out/metrics.json" 2>&1 | tee "$out/eval.log"
done
echo "$(date -u +%FT%TZ) full hierarchy eval complete"
