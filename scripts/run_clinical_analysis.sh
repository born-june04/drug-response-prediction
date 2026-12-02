#!/usr/bin/env bash
# ==============================================================================
# Script: run_clinical_analysis.sh
# Purpose: Run post-hoc practical & clinical significance analysis
#          (Headroom, Within-Drug Spearman rho, Win-Rates, AUROC, Severe Errors)
# Usage:
#   ./run_clinical_analysis.sh
# ==============================================================================

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"

PYTHON_BIN="${PYTHON_BIN:-python3}"

echo "================================================================================"
echo "  Running Clinical & Practical Significance Analysis (Zero GPU, CPU-only)"
echo "================================================================================"

"${PYTHON_BIN}" "${ROOT_DIR}/analysis/clinical_significance.py" \
    --pred-dir "${ROOT_DIR}/outputs/runs_all_controls_retrained/runs" \
    --output-dir "${ROOT_DIR}/outputs/runs_all_controls_retrained" \
    --manifest "${ROOT_DIR}/data/input_data.csv"

echo "================================================================================"
echo "  [Report Generated] outputs/runs_all_controls_retrained/CLINICAL_SIGNIFICANCE_REPORT.md"
echo "================================================================================"
