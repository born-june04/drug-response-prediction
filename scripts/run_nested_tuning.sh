#!/usr/bin/env bash
set -euo pipefail

# ==============================================================================
# Script: run_nested_tuning.sh
# Purpose: Execute Nested Hyperparameter Tuning for Held-Out Evaluation
# ==============================================================================

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"
PYTHON_BIN="${PYTHON_BIN:-python3}"

if [[ ! -x "${PYTHON_BIN}" ]]; then
  PYTHON_BIN="python3"
fi

OUTPUT_DIR="runs_nested_tuning"
LOG_DIR="${ROOT_DIR}/${OUTPUT_DIR}/logs"
mkdir -p "${LOG_DIR}"

LOG_FILE="${LOG_DIR}/execution_$(date +%Y%m%d_%H%M%S).log"

echo "=============================================================================="
echo "  LAUNCHING NESTED HYPERPARAMETER TUNING EXPERIMENT"
echo "  Start Time:  $(date '+%Y-%m-%d %H:%M:%S')"
echo "  Output Dir:  ${ROOT_DIR}/${OUTPUT_DIR}"
echo "  Log File:    ${LOG_FILE}"
echo "=============================================================================="

"${PYTHON_BIN}" "${ROOT_DIR}/experiments/heldout_nested_tuning.py" \
  --output-dir "${ROOT_DIR}/${OUTPUT_DIR}" \
  --splits cell_held_out drug_held_out dual_held_out \
  --seed 42 \
  --epochs 50 \
  --patience 12 \
  --batch-size 64 \
  2>&1 | tee "${LOG_FILE}"

echo "=============================================================================="
echo "  NESTED HYPERPARAMETER TUNING EXPERIMENT COMPLETED SUCCESSFULLY"
echo "  End Time:    $(date '+%Y-%m-%d %H:%M:%S')"
echo "=============================================================================="
