#!/usr/bin/env bash
# Batch-size A/B with the final fine-tuning dropout.
#
# Runs the same balanced critical-position recipe for each batch size in
# BATCHES, on the same theme, seed, validation subset and epoch count. The
# default compares batch 256 (control) with batch 64 (treatment) on sacrifice
# for 5 epochs with dropout 0.1.
set -euo pipefail

cd /workspace/chesspos
export PYTHONPATH=/workspace/chesspos
export TORCHINDUCTOR_COMPILE_THREADS=1

EPOCHS="${EPOCHS:-5}"
BATCHES="${BATCHES:-256 64}"
THEMES="${THEMES:-sacrifice}"
DROPOUT="${DROPOUT:-0.1}"
VAL_LIMIT="${VAL_LIMIT:-200000}"
OUT_ROOT="${OUT_ROOT:-data/models/theme_batch_ab/dropout01}"
HF_BUCKET_PREFIX="${HF_BUCKET_PREFIX:-hf://buckets/patrickfrank1/chesspos-checkpoints/downstream/ae8x4_batch_ab/dropout01}"

for batch in $BATCHES; do
    echo "=== batch ${batch} ==="
    THEMES="$THEMES" \
    EPOCHS="$EPOCHS" \
    BATCH_SIZE="$batch" \
    DROPOUT="$DROPOUT" \
    OUT_ROOT="$OUT_ROOT/b$batch" \
    VAL_LIMIT="$VAL_LIMIT" \
    COMPILE=1 \
    HF_BUCKET_PREFIX="$HF_BUCKET_PREFIX/b$batch" \
    bash scripts/run_theme_sweep.sh
done
