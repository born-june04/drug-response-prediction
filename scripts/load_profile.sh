#!/usr/bin/env bash
# ==============================================================================
# Helper Script: load_profile.sh
# Purpose: Shared hyperparameter profile loader for control experiments.
#
# Profiles:
#   1) retrained (DEFAULT): Full retrained benchmark (LR=1e-4, Epochs=128, Factor=0.3, MinLR=1e-7)
#   2) finetuned:           Low-LR fine-tuned profile (LR=1e-7, Epochs=40, Factor=0.9, MinLR=1e-8)
# ==============================================================================

TARGET_PROFILE="retrained"
REMAINING_ARGS=()

while [[ $# -gt 0 ]]; do
  case "$1" in
    --profile)
      TARGET_PROFILE="$2"
      shift 2
      ;;
    finetuned*|retrained*)
      TARGET_PROFILE="$1"
      shift
      ;;
    *)
      REMAINING_ARGS+=("$1")
      shift
      ;;
  esac
done

if [[ "${TARGET_PROFILE}" == "finetuned"* ]]; then
  PROFILE_NAME="finetuned"
  LEARNING_RATE="1e-7"
  WEIGHT_DECAY="1e-4"
  MAX_EPOCHS=40
  PATIENCE=10
  SCHEDULER="plateau"
  SCHEDULER_PATIENCE=3
  SCHEDULER_FACTOR="0.9"
  MIN_LR="1e-8"
else
  PROFILE_NAME="retrained"
  LEARNING_RATE="1e-4"
  WEIGHT_DECAY="1e-4"
  MAX_EPOCHS=128
  PATIENCE=10
  SCHEDULER="plateau"
  SCHEDULER_PATIENCE=3
  SCHEDULER_FACTOR="0.3"
  MIN_LR="1e-7"
fi

export PROFILE_NAME
export LEARNING_RATE
export WEIGHT_DECAY
export MAX_EPOCHS
export PATIENCE
export SCHEDULER
export SCHEDULER_PATIENCE
export SCHEDULER_FACTOR
export MIN_LR
