#!/usr/bin/env bash
set -euo pipefail

# ==============================================================================
# Script: run_13tissues_raw_vs_weighted.sh
# Purpose: Execute 13-Tissue Raw vs. Weighted MLP comparison (6 runs: 3 Raw, 3 Weighted)
# Architecture: SMILES Transformer + Concatenation-MLP
# Profile: Standard Retrained (AdamW lr=1e-4, wd=1e-4, MSELoss, ReduceLROnPlateau factor=0.3, pat=3, bs=64, pat=10)
# ==============================================================================

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"
PYTHON_BIN="${PYTHON_BIN:-python3}"

if [[ ! -x "${PYTHON_BIN}" ]]; then
  PYTHON_BIN="python3"
fi

OUTPUT_DIR="outputs/runs_13tissues_raw_vs_weighted"
LOG_DIR="${ROOT_DIR}/${OUTPUT_DIR}/logs"
mkdir -p "${LOG_DIR}"

LOG_FILE="${LOG_DIR}/execution_$(date +%Y%m%d_%H%M%S).log"

echo "=============================================================================="
echo "  LAUNCHING 13-TISSUE RAW VS WEIGHTED EXPERIMENT"
echo "  Start Time:  $(date '+%Y-%m-%d %H:%M:%S')"
echo "  Output Dir:  ${ROOT_DIR}/${OUTPUT_DIR}"
echo "  Log File:    ${LOG_FILE}"
echo "=============================================================================="

"${PYTHON_BIN}" "${ROOT_DIR}/experiments/controls_13tissue.py" \
  --output-dir "${OUTPUT_DIR}" \
  --seeds 42 43 44 \
  --epochs 128 \
  --patience 10 \
  --batch-size 64 \
  --lr 1e-4 \
  --weight-decay 1e-4 \
  --scheduler-factor 0.3 \
  --scheduler-patience 3 \
  --min-lr 1e-7 \
  2>&1 | tee "${LOG_FILE}"

echo "=============================================================================="
echo "  EXPERIMENT SUITE FINISHED SUCCESSFULLY"
echo "  End Time:    $(date '+%Y-%m-%d %H:%M:%S')"
echo "=============================================================================="
