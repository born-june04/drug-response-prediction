export CUDA_VISIBLE_DEVICES=1
export OMP_NUM_THREADS=1

# Log directory
LOG_DIR="logs"
mkdir -p $LOG_DIR
TIMESTAMP=$(date +%Y%m%d_%H%M%S)
LOG_FILE="${LOG_DIR}/train_${TIMESTAMP}.log"

echo "Logging to: ${LOG_FILE}"

# Find a free TCP port
MASTER_PORT=$(python -c "import socket; s=socket.socket(); s.bind(('',0)); print(s.getsockname()[1]); s.close()")
echo "Using master port: ${MASTER_PORT}"

torchrun --nnodes=1 --nproc_per_node=1 --node_rank=0 --master_port=${MASTER_PORT} ./workspace/main.py \
        --model "bert"\
        --batch_size 64 --epochs 32\
        --loss "huber"\
        --optimizer "AdamW"\
        --learning_rate 1e-04 --maxlr 1e-04 --minlr 1e-06\
        --scheduler "cosinewarmlr_v2"\
        --gamma 1.0\
        -wd 5e-04 --ts_batch_size 16\
        --load "yes" --test_model "bert_20260302_232401"\
        | tee "${LOG_FILE}"


