#!/usr/bin/env bash
set -euo pipefail

# ==============================================================================
# Script: run_heldout_multiseed.sh
# Purpose: Execute Multi-Seed Held-Out Replication (Cold Splits: Cell, Drug, Dual Held-Out)
#          Replicates seeds 43 and 44 across all 4 stages, merges with seed 42,
#          and produces Table 5 3-seed Mean ± SD.
# ==============================================================================

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"
PYTHON_BIN="${PYTHON_BIN:-python3}"

if [[ ! -x "${PYTHON_BIN}" ]]; then
  PYTHON_BIN="python3"
fi

OUTPUT_DIR="runs_heldout_multiseed"
LOG_DIR="${ROOT_DIR}/${OUTPUT_DIR}/logs"
mkdir -p "${LOG_DIR}"

LOG_FILE="${LOG_DIR}/execution_$(date +%Y%m%d_%H%M%S).log"

echo "=============================================================================="
echo "  LAUNCHING HELD-OUT MULTI-SEED REPLICATION (SEEDS 43, 44)"
echo "  Start Time:  $(date '+%Y-%m-%d %H:%M:%S')"
echo "  Output Dir:  ${ROOT_DIR}/${OUTPUT_DIR}"
echo "  Log File:    ${LOG_FILE}"
echo "=============================================================================="

"${PYTHON_BIN}" "${ROOT_DIR}/experiments/heldout_multiseed.py" \
  --output-dir "${ROOT_DIR}/${OUTPUT_DIR}" \
  --seeds 43 44 \
  --splits cell_held_out drug_held_out dual_held_out \
  --epochs 50 \
  --patience 12 \
  --batch-size 64 \
  --lr 1e-4 \
  --weight-decay 1e-4 \
  2>&1 | tee "${LOG_FILE}"

echo "=============================================================================="
echo "  HELD-OUT MULTI-SEED REPLICATION FINISHED SUCCESSFULLY"
echo "  End Time:    $(date '+%Y-%m-%d %H:%M:%S')"
echo "=============================================================================="
