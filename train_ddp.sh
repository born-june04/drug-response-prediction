export CUDA_VISIBLE_DEVICES=0
export OMP_NUM_THREADS=1

# --master_addr="220.67.121.134"

torchrun --nnodes=1 --nproc_per_node=1 --node_rank=0 --master_port=2023 train_ddp.py \
        --model "bert"\
        --batch_size 16 --epochs 2048\
        --loss "mse"\
        --optimizer "Adam"\
        --learning_rate 1e-03 --minlr 1e-07\
        --scheduler "cosinewarmlr_v2"\
        --gamma 0.9\
        -wd 1e-04 --ts_batch_size 16\
        --load "no" --test_model "dazzling-terrain-22"\
        --wandb "no"

