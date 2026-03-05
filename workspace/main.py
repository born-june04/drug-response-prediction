import os
import sys

# Add project root to path so utils/, networks/ are importable from workspace/
_WORKSPACE = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.dirname(_WORKSPACE)
for _p in [_WORKSPACE, _ROOT]:
    if _p not in sys.path:
        sys.path.insert(0, _p)

from Trainer import Train
from utils.utils import logger_setting
import torch
import torch.distributed as dist
from arg import get_args
import time


def main():
    args = get_args()
    args.global_rank = int(os.environ["RANK"])
    args.local_rank = int(os.environ["LOCAL_RANK"])
    args.world_size = int(os.environ["WORLD_SIZE"])

    '''logger'''
    save_dir = os.path.join(args.save_path, 'log')
    if not os.path.exists(save_dir):
        os.makedirs(save_dir)
    logger = logger_setting("noise_classification",save_dir, False, True if args.local_rank == 0 else False)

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

    trainer = Train(args, args.local_rank, logger)
    start = time.time()
    trainer.fit()

    if args.distributed:
        dist.destroy_process_group()

    end = time.time() - start
    logger.info("\033[41mFinish Training\033[0m")
    logger.info(f"Total Training duration : {end:.4f}")


if __name__ == '__main__':
    main()
