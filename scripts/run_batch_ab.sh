#!/usr/bin/env bash
# Batch-size A/B after the epoch-selection study.
#
# Runs the same balanced critical-position recipe as the study, but with
# BATCH_SIZE=64. The batch-256 control is the study's sacrifice arm, which uses
# the same seed, validation subset and epoch plan. Compare per-epoch PR-AUC /
# AUROC in both history.json files, and the full-validation metrics.json files.
set -euo pipefail

cd /workspace/chesspos
export PYTHONPATH=/workspace/chesspos
export TORCHINDUCTOR_COMPILE_THREADS=1

EPOCHS="${EPOCHS:?set EPOCHS to the chosen final training length (N + 1)}"
THEMES="${THEMES:-sacrifice}" \
EPOCHS="$EPOCHS" \
BATCH_SIZE="${BATCH_SIZE:-64}" \
OUT_ROOT="${OUT_ROOT:-data/models/theme_batch_ab/b64}" \
VAL_LIMIT="${VAL_LIMIT:-200000}" \
COMPILE="${COMPILE:-1}" \
HF_BUCKET_PREFIX="${HF_BUCKET_PREFIX:-hf://buckets/patrickfrank1/chesspos-checkpoints/downstream/ae8x4_batch_ab/b64}" \
bash scripts/run_theme_sweep.sh
