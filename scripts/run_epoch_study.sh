#!/usr/bin/env bash
# 10-epoch epoch-selection study on representative themes.
#
# Runs the same balanced critical-position recipe as the full sweep, but with
# EPOCHS=10 and a bounded per-epoch validation set. The resulting
# history.json files are analysed by scripts/analysis/choose_epochs.py.
set -euo pipefail

cd /workspace/chesspos
export PYTHONPATH=/workspace/chesspos
export TORCHINDUCTOR_COMPILE_THREADS=1

THEMES="${THEMES:-sacrifice fork backRankMate smotheredMate underPromotion}" \
EPOCHS="${EPOCHS:-10}" \
OUT_ROOT="${OUT_ROOT:-data/models/theme_epoch_study}" \
VAL_LIMIT="${VAL_LIMIT:-200000}" \
COMPILE="${COMPILE:-1}" \
HF_BUCKET_PREFIX="${HF_BUCKET_PREFIX:-hf://buckets/patrickfrank1/chesspos-checkpoints/downstream/ae8x4_epoch_study}" \
bash scripts/run_theme_sweep.sh
