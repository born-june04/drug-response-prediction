#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"
cd "$ROOT_DIR"

PYTHON="${PYTHON_BIN:-python3}"
LOG="outputs/runs_13tissues_go_enrichment/run.log"

mkdir -p outputs/runs_13tissues_go_enrichment

echo "=============================================================================="
echo " Starting 13-Tissue GO Biological Process Enrichment Analysis"
echo " Final Model: weights/cross_attention_best.pt"
echo " Timestamp:   $(date)"
echo "=============================================================================="

"$PYTHON" "${ROOT_DIR}/analysis/attribution_go_enrichment_13tissue.py" 2>&1 | tee "$LOG"

echo "=============================================================================="
echo " 13-Tissue GO Enrichment Analysis Completed Successfully!"
echo " Timestamp:   $(date)"
echo "=============================================================================="
