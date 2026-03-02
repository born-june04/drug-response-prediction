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
# 1. WGRMF (CPU, ~10-30 min)
# -----------------------------------------------
echo "[1/4] Training WGRMF..."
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
# 2. GraphDRP (GPU recommended, ~30-60 min)
# -----------------------------------------------
echo "[2/4] Training GraphDRP..."
echo "----------------------------------------------"
python "$BASEDIR/train_graphdrp.py" \
    --epochs 100 \
    --batch_size 128 \
    --lr 1e-4 \
    --hidden_dim 256 \
    --gcn_layers 3 \
    --gcn_dim 128 \
    --device cuda
echo ""

# -----------------------------------------------
# 3. DeepTTA (GPU recommended, ~30-60 min)
# -----------------------------------------------
echo "[3/4] Training DeepTTA..."
echo "----------------------------------------------"
python "$BASEDIR/train_deeptta.py" \
    --epochs 100 \
    --batch_size 256 \
    --lr 1e-4 \
    --d_model 128 \
    --nhead 4 \
    --num_layers 4 \
    --hidden_dim 256 \
    --device cuda
echo ""

# -----------------------------------------------
# 4. Summary
# -----------------------------------------------
echo "[4/4] Generating comparison summary..."
echo "----------------------------------------------"
python "$BASEDIR/evaluate_all.py"
echo ""

echo "=============================================="
echo "  ALL BASELINES COMPLETE!"
echo "  Results: $RESULTSDIR/"
echo "=============================================="
