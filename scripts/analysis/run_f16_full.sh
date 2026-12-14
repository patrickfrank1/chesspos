#!/usr/bin/env bash
# Build the 60k-game float16 database from scratch and benchmark IVF_PQ.
# Usage: bash scripts/analysis/run_f16_full.sh [output-dir]
set -euo pipefail

cd /workspace/chesspos
export PATH=/opt/conda/envs/py311/bin:$PATH
export PYTHONPATH=/workspace/chesspos:/workspace/chesspos/scripts/analysis
export TOKENIZERS_PARALLELISM=false

OUT="${1:-/workspace/bench60k}"
DB="$OUT/f16_full"
mkdir -p "$OUT"

python scripts/analysis/bench_real_60k_f16.py \
  --pgn /workspace/bench60k/LumbrasGigabase_OTB_20k.pgn \
  --pgn /workspace/bench60k/LumbrasGigabase_Online_20k.pgn \
  --pgn /workspace/bench60k/chessmont_20k.pgn \
  --checkpoint data/models/foundation_64d_allmotifs/best_step16000.pt \
  --db "$DB" \
  --out "$OUT/results_float16.json" \
  --embed-batch 4096 \
  --write-chunk 50000 \
  --workers 16 \
  --queries 50 \
  --pools 500,2000,4000 \
  --nprobes 10,20,40,80 \
  --indexes ivf_pq \
  --sub-vectors 16 \
  --concurrency 1,4,16
