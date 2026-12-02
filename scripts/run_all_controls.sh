#!/usr/bin/env bash
# ==============================================================================
# Script: run_all_controls.sh
# Purpose: Unified One-Click Runner for ALL Control Experiments (Exp 1 ~ Exp 5).
#
# Sections executed sequentially:
#   [Exp 1] Z-Score Controls:            zscore, zscore_scaled
#   [Exp 2] Gene Selection Controls:      gene_shuffled, random_sparsity
#   [Exp 3] Tissue Identity Controls:     tissue_onehot, tissue_embedding
#   [Exp 4] Permutation 5-Map Robustness: perm102, perm103, perm104, perm105 (perm101 already done)
#   [Exp 5] Within-Tissue Evaluation:     Crossed-cluster bootstrap CI calculation
#
# Profiles:
#   - retrained (DEFAULT): LR=1e-4, Epochs=128, Factor=0.3, MinLR=1e-7 (Retrained Benchmark)
#   - finetuned:           LR=1e-7, Epochs=40,  Factor=0.9, MinLR=1e-8 (Fine-Tuned)
#
# Usage:
#   ./scripts/run_all_controls.sh               # runs with default 'retrained' profile
#   ./scripts/run_all_controls.sh finetuned     # runs with 'finetuned' profile
# ==============================================================================

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"

# Load Parameter Profile (defaults to retrained)
source "${SCRIPT_DIR}/load_profile.sh" "$@"
if [ "${#REMAINING_ARGS[@]}" -gt 0 ]; then
  set -- "${REMAINING_ARGS[@]}"
fi

PYTHON_BIN="${PYTHON_BIN:-python3}"
GPU_ID="0"
export CUDA_VISIBLE_DEVICES="${GPU_ID}"

SEEDS=(42 43 44)
SPLIT_MODE="standard"
OUTPUT_DIR="runs_all_controls_${PROFILE_NAME}"
LOG_FILE="${ROOT_DIR}/${OUTPUT_DIR}/execution.log"

mkdir -p "${ROOT_DIR}/${OUTPUT_DIR}"

echo "================================================================================"
echo "  [ALL CONTROLS SUITE] Unified Execution Pipeline"
echo "  Profile:    ${PROFILE_NAME^^} (LR=${LEARNING_RATE}, Epochs=${MAX_EPOCHS}, Factor=${SCHEDULER_FACTOR})"
echo "  Seeds:      ${SEEDS[*]}"
echo "  Device:     GPU ${GPU_ID}"
echo "  Output Dir: ${OUTPUT_DIR}"
echo "  Log File:   ${LOG_FILE}"
echo "================================================================================"

# Define experimental arm groups with clear display labels
declare -A EXP_GROUPS=(
  ["Exp 1: Z-Score Normalization Controls"]="zscore zscore_scaled"
  ["Exp 2: Gene Selection & Sparsity Controls"]="gene_shuffled random_sparsity"
  ["Exp 3: Tissue Identity Shortcut Controls"]="tissue_onehot tissue_embedding"
  ["Exp 4: 5-Permutation Robustness Controls"]="perm102 perm103 perm104 perm105"
)

# Ordered list of experiments to run
EXP_ORDER=(
  "Exp 1: Z-Score Normalization Controls"
  "Exp 2: Gene Selection & Sparsity Controls"
  "Exp 3: Tissue Identity Shortcut Controls"
  "Exp 4: 5-Permutation Robustness Controls"
)

# ------------------------------------------------------------------------------
# Sequential Execution of Exp 1 ~ Exp 4
# ------------------------------------------------------------------------------
for EXP_TITLE in "${EXP_ORDER[@]}"; do
  ARMS_STR="${EXP_GROUPS[$EXP_TITLE]}"
  read -ra ARMS_ARR <<< "${ARMS_STR}"
  
  echo ""
  echo "################################################################################"
  echo "  >>> STARTING [${EXP_TITLE}]"
  echo "  >>> Target Arms: ${ARMS_ARR[*]}"
  echo "################################################################################"
  echo ""

  "${PYTHON_BIN}" "${ROOT_DIR}/experiments/controls_6tissue.py" \
      --arms "${ARMS_ARR[@]}" \
      --seeds "${SEEDS[@]}" \
      --epochs "${MAX_EPOCHS}" \
      --patience "${PATIENCE}" \
      --batch-size 64 \
      --lr "${LEARNING_RATE}" \
      --weight-decay "${WEIGHT_DECAY}" \
      --scheduler "${SCHEDULER}" \
      --scheduler-patience "${SCHEDULER_PATIENCE}" \
      --scheduler-factor "${SCHEDULER_FACTOR}" \
      --min-lr "${MIN_LR}" \
      --split "${SPLIT_MODE}" \
      --output-dir "${OUTPUT_DIR}"

  echo ""
  echo "--------------------------------------------------------------------------------"
  echo "  [COMPLETED] ${EXP_TITLE}"
  echo "--------------------------------------------------------------------------------"
done

# ------------------------------------------------------------------------------
# Exp 5: Automatic Within-Tissue Stratified Analysis
# ------------------------------------------------------------------------------
echo ""
echo "################################################################################"
echo "  >>> STARTING [Exp 5: Within-Tissue Stratified Analysis & 95% Bootstrap CI]"
echo "################################################################################"
echo ""

"${PYTHON_BIN}" "${ROOT_DIR}/analysis/within_tissue_contrasts.py" \
    --pred-dir "${ROOT_DIR}/${OUTPUT_DIR}/runs" \
    --bootstraps 2000

echo ""
echo "================================================================================"
echo "  [ALL CONTROLS COMPLETE] Unified Execution Finished Successfully!"
echo "  Master Benchmark Report: ${ROOT_DIR}/${OUTPUT_DIR}/REPORT.md"
echo "  Within-Tissue Analysis:  ${ROOT_DIR}/${OUTPUT_DIR}/runs/within_tissue_analysis.csv"
echo "================================================================================"
