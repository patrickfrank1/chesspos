#!/usr/bin/env bash
# Final 15-epoch, dropout-0.1 sweep over every puzzle theme.
#
# Themes are ordered by ascending positive count so the cheap rare classes run
# first. Per-theme evaluation writes PR/ROC curves, calibration curves and the
# false-positive / false-negative / hardest-10% datasets.
set -euo pipefail

cd /workspace/chesspos
export PYTHONPATH=/workspace/chesspos
export TORCHINDUCTOR_COMPILE_THREADS=1
if [ -z "${HF_TOKEN:-}" ] && [ -f /root/.hf_token ]; then
    export HF_TOKEN=$(cat /root/.hf_token)
fi

BATCH_SIZE="${BATCH_SIZE:?set BATCH_SIZE to the batch chosen by the A/B}"
OUT_ROOT="${OUT_ROOT:-data/models/theme_finetune_15ep_dropout01}"
HF_BUCKET_PREFIX="${HF_BUCKET_PREFIX:-hf://buckets/patrickfrank1/chesspos-checkpoints/downstream/ae8x4_themes_15ep_dropout01}"

ORDER_BY=prevalence_asc \
EPOCHS=15 \
DROPOUT=0.1 \
EARLY_STOP_PATIENCE=2 \
VAL_LIMIT="${VAL_LIMIT:-200000}" \
COMPILE="${COMPILE:-1}" \
BATCH_SIZE="$BATCH_SIZE" \
THEMES_FILE="$OUT_ROOT/themes_by_prevalence.txt" \
OUT_ROOT="$OUT_ROOT" \
HF_BUCKET_PREFIX="$HF_BUCKET_PREFIX" \
bash scripts/run_theme_sweep.sh
