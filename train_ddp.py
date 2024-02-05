from Trainer_ddp import Train
import torch
import torch.distributed as dist
import os
from arg import get_args
import datetime
import time


if __name__ == '__main__':

    args = get_args()
    args.global_rank = int(os.environ["RANK"])
    args.local_rank = int(os.environ["LOCAL_RANK"])
    args.world_size = int(os.environ["WORLD_SIZE"])

    n_gpu = int(os.environ["WORLD_SIZE"]) if "WORLD_SIZE" in os.environ else 1
    args.distributed = n_gpu >= 1
    if args.global_rank is not None and args.local_rank is not None:
        print(f"Use GPU {args.global_rank}: [{args.local_rank+1}/{args.world_size}] for training")

    if args.distributed:
        torch.cuda.set_device(args.local_rank)
        dist.init_process_group(backend="nccl", 
                                init_method="env://",
                                world_size=args.world_size, 
                                rank=args.global_rank)
        # dist.barrier()

    trainer = Train(args, args.local_rank)
    start = time.time()
    trainer.fit()

    if args.distributed:
        dist.destroy_process_group()

    end = time.time() - start
    print(f"Total Training duration : {end:.4f}")
    print("="*100)
    print("="*30,"Finished Training","="*30)