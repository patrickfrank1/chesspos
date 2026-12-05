#!/usr/bin/env bash
# End-to-end prototype nearest-neighbour experiment on the shared 8:4 encoder.
#
#   1. embed every critical position with the foundation checkpoint
#   2. build mean prototypes for k = 5, 10, 50, 100, 500 and several seeds
#   3. score validation positions and measure neighbour purity/stability
#   4. cluster the full pool and project prototypes for the overlay
set -euo pipefail

cd /workspace/chesspos
export PYTHONPATH=/workspace/chesspos
export TORCHINDUCTOR_COMPILE_THREADS=1

CHECKPOINT="${CHECKPOINT:-data/models/ae_8x4/best_step86000.pt}"
ROOT="${ROOT:-data/models/theme_prototypes}"
EMBEDDINGS="$ROOT/embeddings"
PROTOTYPES="$ROOT/prototypes"
EVAL="$ROOT/eval"
CLUSTERS="$ROOT/clusters"
KS="${KS:-5,10,50,100,500}"
SEEDS="${SEEDS:-5}"
BATCH_SIZE="${BATCH_SIZE:-1024}"
NEIGHBOUR_KS="${NEIGHBOUR_KS:-10,50,100}"
CLUSTER_KS="${CLUSTER_KS:-73,256}"
PLOT_SAMPLE="${PLOT_SAMPLE:-200000}"

mkdir -p "$ROOT"

if [ "${SKIP_EXTRACT:-0}" != "1" ]; then
    python3 scripts/analysis/extract_critical_embeddings.py \
        --checkpoint "$CHECKPOINT" \
        --output-dir "$EMBEDDINGS" \
        --batch-size "$BATCH_SIZE" \
        --overwrite
fi

python3 scripts/analysis/build_theme_prototypes.py \
    --embeddings-dir "$EMBEDDINGS" \
    --output-dir "$PROTOTYPES" \
    --ks "$KS" \
    --seeds "$SEEDS" \
    --overwrite

python3 scripts/analysis/evaluate_prototype_nn.py \
    --embeddings-dir "$EMBEDDINGS" \
    --prototypes-dir "$PROTOTYPES" \
    --output-dir "$EVAL" \
    --neighbour-ks "$NEIGHBOUR_KS" \
    --overwrite

python3 scripts/analysis/cluster_and_overlay.py \
    --embeddings-dir "$EMBEDDINGS" \
    --prototypes-dir "$PROTOTYPES" \
    --output-dir "$CLUSTERS" \
    --clusters "$CLUSTER_KS" \
    --plot-sample "$PLOT_SAMPLE" \
    --overwrite

echo "prototype experiment complete: $ROOT"
