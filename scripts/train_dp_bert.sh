#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"
PYTHON_BIN="${PYTHON_BIN:-python3}"

export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"
export OMP_NUM_THREADS=1

LOG_DIR="${ROOT_DIR}/logs"
mkdir -p "${LOG_DIR}"
TIMESTAMP=$(date +%Y%m%d_%H%M%S)
LOG_FILE="${LOG_DIR}/train_${TIMESTAMP}.log"

MASTER_PORT=$("${PYTHON_BIN}" -c "import socket; s=socket.socket(); s.bind(('',0)); print(s.getsockname()[1]); s.close()")
echo "Logging to: ${LOG_FILE} (master_port=${MASTER_PORT})"

cd "${ROOT_DIR}"
torchrun --nnodes=1 --nproc_per_node=1 --node_rank=0 --master_port="${MASTER_PORT}"     src/training/train_ddp.py     --model "bert"     --batch_size 64     --epochs 32     --loss "huber"     --optimizer "AdamW"     --learning_rate 1e-04     --maxlr 1e-04     --minlr 1e-06     --scheduler "cosinewarmlr_v2"     --gamma 1.0     -wd 5e-04     --ts_batch_size 16     --load "no"     "$@" | tee "${LOG_FILE}"
