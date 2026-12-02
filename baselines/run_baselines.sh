#!/usr/bin/env bash
# ============================================================================
# Train All Published Table 1 Baseline Models (Ridge, WGRMF, Simple MLP, GraphDRP)
# ============================================================================
# Usage:
#   bash baselines/run_baselines.sh
# ============================================================================

set -euo pipefail

BASEDIR="$(cd "$(dirname "$0")" && pwd)"
PROJDIR="$(dirname "$BASEDIR")"
RESULTSDIR="$BASEDIR/results"
PYTHON_BIN="${PYTHON_BIN:-python3}"

mkdir -p "$RESULTSDIR"

echo "=============================================="
echo "  Table 1 Baseline Training Pipeline"
echo "  Project: $PROJDIR"
echo "  Results: $RESULTSDIR"
echo "=============================================="
echo ""

echo "[1/4] Training Ridge Regression..."
"$PYTHON_BIN" "$BASEDIR/train_ridge.py" \
    --alpha 1.0 \
    --fp_bits 1024
echo ""

echo "[2/4] Training WGRMF..."
"$PYTHON_BIN" "$BASEDIR/train_wgrmf.py" \
    --n_factors 50 \
    --lambda_u 0.1 \
    --lambda_v 0.1 \
    --alpha 0.1 \
    --beta 0.1 \
    --n_neighbors 5 \
    --max_iter 100
echo ""

echo "[3/4] Training Simple MLP..."
"$PYTHON_BIN" "$BASEDIR/train_mlp.py" \
    --epochs 2048 \
    --batch_size 256 \
    --lr 1e-3 \
    --hidden_dim 512 \
    --device cuda
echo ""

echo "[4/4] Training GraphDRP..."
"$PYTHON_BIN" "$BASEDIR/train_graphdrp.py" \
    --epochs 2048 \
    --batch_size 128 \
    --lr 1e-3 \
    --hidden_dim 256 \
    --gcn_layers 3 \
    --gcn_dim 128 \
    --device cuda
echo ""

echo "Generating comparison summary..."
"$PYTHON_BIN" "$BASEDIR/evaluate_all.py"
