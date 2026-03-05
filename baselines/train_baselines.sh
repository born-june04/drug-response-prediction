#!/bin/bash
# ============================================================================
# Train All Baseline Models
# ============================================================================
# This script trains all baseline models on the same GDSC1 dataset
# with identical train/test splits for fair comparison.
#
# Usage: 
#   conda activate virtual
#   cd <project_root>  # e.g., cd ~/june/drug-response-prediction
#   bash baselines/train_baselines.sh
#
# Results will be saved to baselines/results/
# ============================================================================

set -e

BASEDIR="$(cd "$(dirname "$0")" && pwd)"
PROJDIR="$(dirname "$BASEDIR")"
RESULTSDIR="$BASEDIR/results"

mkdir -p "$RESULTSDIR"

echo "=============================================="
echo "  Baseline Training Pipeline"
echo "  Project: $PROJDIR"
echo "  Results: $RESULTSDIR"
echo "=============================================="
echo ""

# -----------------------------------------------
# 1. Ridge Regression (CPU, ~5 min)
# -----------------------------------------------
echo "[1/5] Training Ridge Regression..."
echo "----------------------------------------------"
python "$BASEDIR/train_ridge.py" \
    --alpha 1.0 \
    --fp_bits 1024
echo ""

# -----------------------------------------------
# 2. WGRMF (CPU, ~10-30 min)
# -----------------------------------------------
echo "[2/5] Training WGRMF..."
echo "----------------------------------------------"
python "$BASEDIR/train_wgrmf.py" \
    --n_factors 50 \
    --lambda_u 0.1 \
    --lambda_v 0.1 \
    --alpha 0.1 \
    --beta 0.1 \
    --n_neighbors 5 \
    --max_iter 100
echo ""

# -----------------------------------------------
# 3. Simple MLP (GPU, ~30 min)
# -----------------------------------------------
echo "[3/5] Training Simple MLP..."
echo "----------------------------------------------"
python "$BASEDIR/train_mlp.py" \
    --epochs 2048 \
    --batch_size 256 \
    --lr 1e-3 \
    --hidden_dim 512 \
    --device cuda
echo ""

# -----------------------------------------------
# 4. GraphDRP (GPU, ~1-2 hr)
# -----------------------------------------------
echo "[4/5] Training GraphDRP..."
echo "----------------------------------------------"
python "$BASEDIR/train_graphdrp.py" \
    --epochs 2048 \
    --batch_size 128 \
    --lr 1e-3 \
    --hidden_dim 256 \
    --gcn_layers 3 \
    --gcn_dim 128 \
    --device cuda
echo ""

# -----------------------------------------------
# 5. DeepTTA (GPU, ~1-2 hr)
# -----------------------------------------------
echo "[5/5] Training DeepTTA..."
echo "----------------------------------------------"
python "$BASEDIR/train_deeptta.py" \
    --epochs 2048 \
    --batch_size 256 \
    --lr 1e-3 \
    --d_model 128 \
    --nhead 4 \
    --num_layers 4 \
    --hidden_dim 256 \
    --device cuda
echo ""

# -----------------------------------------------
# Summary
# -----------------------------------------------
echo "Generating comparison summary..."
echo "----------------------------------------------"
python "$BASEDIR/evaluate_all.py"
echo ""

echo "=============================================="
echo "  ALL BASELINES COMPLETE!"
echo "  Results: $RESULTSDIR/"
echo "=============================================="
