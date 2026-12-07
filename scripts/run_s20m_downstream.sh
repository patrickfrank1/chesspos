#!/usr/bin/env bash
# Run the s20m downstream evaluation stages on a GPU box.
#
# Usage:
#   bash scripts/run_s20m_downstream.sh geometry
#   bash scripts/run_s20m_downstream.sh puzzles
#   bash scripts/run_s20m_downstream.sh themes
#   bash scripts/run_s20m_downstream.sh index
#   bash scripts/run_s20m_downstream.sh all
#
# Environment overrides: CHECKPOINT, RUN_ROOT, INDEX_OUT, THEMES, EPOCHS.
set -euo pipefail

cd /workspace/chesspos
export PYTHONPATH=/workspace/chesspos
export TORCHINDUCTOR_COMPILE_THREADS=1
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-16}"

PYTHON_BIN="${PYTHON_BIN:-python3}"
CHECKPOINT="${CHECKPOINT:-data/models/s20m_30k_d512_v4/last.pt}"
RUN_ROOT="${RUN_ROOT:-data/s20m_downstream}"
INDEX_OUT="${INDEX_OUT:-data/vector/s20m-20k}"
GAMES_DIR="$RUN_ROOT/games_2023-01"
PUZZLE_EMBEDDINGS="$RUN_ROOT/puzzle_embeddings"
PUZZLE_ANALYSIS="$RUN_ROOT/puzzles"
THEMES_ROOT="$RUN_ROOT/themes"
THEMES="${THEMES:-masterVsMaster superGM equality sacrifice opening pawnEndgame}"
EPOCHS="${EPOCHS:-5}"
VAL_LIMIT="${VAL_LIMIT:-100000}"
BATCH_SIZE="${BATCH_SIZE:-256}"

mkdir -p "$RUN_ROOT"

run_geometry() {
    if [ ! -f "$GAMES_DIR/embeddings_f16.npy" ]; then
        "$PYTHON_BIN" scripts/analysis/embed_game_positions.py \
            --tokens-parquet data/val/tokens_2023-01.parquet \
            --checkpoint "$CHECKPOINT" \
            --output-dir "$GAMES_DIR" \
            --max-games 1500 \
            --per-game-cap 40 \
            --max-positions 60000 \
            --batch-size 512 \
            --device cuda \
            --amp bf16 \
            --overwrite
    fi
    "$PYTHON_BIN" scripts/analysis/analyze_game_embeddings.py \
        --embeddings-dir "$GAMES_DIR" \
        --output-dir "$GAMES_DIR/analysis" \
        --min-cluster-size 200 \
        --min-samples 20 \
        --umap-neighbors 30 \
        --overwrite
}

run_puzzles() {
    if [ ! -f "$PUZZLE_EMBEDDINGS/critical_f16.npy" ]; then
        "$PYTHON_BIN" scripts/analysis/extract_critical_embeddings.py \
            --checkpoint "$CHECKPOINT" \
            --output-dir "$PUZZLE_EMBEDDINGS" \
            --batch-size 1024 \
            --device cuda \
            --amp bf16 \
            --overwrite
    fi
    "$PYTHON_BIN" scripts/analysis/analyze_theme_clusters.py \
        --embeddings-dir "$PUZZLE_EMBEDDINGS" \
        --output-dir "$PUZZLE_ANALYSIS" \
        --discovery-size 200000 \
        --positives-per-theme 2000 \
        --profile-size 200000 \
        --pca-components 50 \
        --min-cluster-size 300 \
        --min-samples 30 \
        --kmeans-clusters 73,256 \
        --umap-sample 100000 \
        --umap-neighbors 30 \
        --overwrite
}

run_theme() {
    local theme="$1"
    local arm="$2"
    local output_dir="$THEMES_ROOT/$arm/$theme"
    local extra=()
    if [ "$arm" = "finetune" ]; then
        extra=(--unfreeze-all)
    fi
    mkdir -p "$output_dir"
    if [ -f "$output_dir/best.pt" ]; then
        echo "skip $arm/$theme (already done)"
        return
    fi
    echo "=== $arm / $theme ==="
    "$PYTHON_BIN" -m src.run.train_puzzle_classifier \
        --data-dir data/processed/puzzles \
        --theme "$theme" \
        --checkpoint "$CHECKPOINT" \
        --output-dir "$output_dir" \
        --epochs "$EPOCHS" \
        --early-stop-patience 2 \
        --batch-size "$BATCH_SIZE" \
        --lr 1e-3 \
        --encoder-lr 1e-5 \
        --weight-decay 0.01 \
        --dropout 0.1 \
        --head-hidden-dim 256 \
        --pooling attention \
        --feature native \
        --balanced-single-position \
        --position-index 0 \
        --val-limit "$VAL_LIMIT" \
        --loss bce \
        --amp bf16 \
        --num-workers 8 \
        --log-every 200 \
        --device cuda \
        --seed 17 \
        "${extra[@]}" 2>&1 | tee "$output_dir/train.log"
}

run_themes() {
    for theme in $THEMES; do
        run_theme "$theme" frozen
        run_theme "$theme" finetune
    done
}

run_index() {
    if [ -f "$INDEX_OUT/positions.manifest.json" ]; then
        echo "index already exists at $INDEX_OUT"
        return
    fi
    "$PYTHON_BIN" -m src.run.build_position_index \
        --data-dir data/source \
        --checkpoint "$CHECKPOINT" \
        --output "$INDEX_OUT" \
        --limit-games 20000 \
        --batch-games 32 \
        --partition-by year \
        --source-year 2021 \
        --device cuda
}

sync_artifacts() {
    if [ -z "${HF_TOKEN:-}" ] && [ -f /root/.hf_token ]; then
        export HF_TOKEN="$(cat /root/.hf_token)"
    fi
    hf buckets sync "$RUN_ROOT" \
        hf://buckets/patrickfrank1/chesspos-checkpoints/downstream/s20m_downstream \
        --exclude "puzzle_embeddings/*.npy"
}

case "${1:-all}" in
    geometry) run_geometry ;;
    puzzles) run_puzzles ;;
    themes) run_themes ;;
    index) run_index ;;
    sync) sync_artifacts ;;
    all)
        run_geometry
        run_puzzles
        run_themes
        run_index
        sync_artifacts
        ;;
    *)
        echo "unknown stage: $1" >&2
        exit 2
        ;;
esac
