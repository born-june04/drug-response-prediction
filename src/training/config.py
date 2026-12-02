import os
import argparse
import torch
import torch.nn as nn
import torch.optim as optim
import json

parser = argparse.ArgumentParser(description="Deep Learning Hyper-parameter settings")

#######################################################################################
_ROOT_DIR = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
parser.add_argument("--save_path", "-path", default=os.path.join(_ROOT_DIR, "weights"))
parser.add_argument("--num_workers", type=int, default=4)
parser.add_argument("--world_size", type=int, default=1)
parser.add_argument("--local_rank", type=int)
parser.add_argument("--global_rank", type=int, default=0)
parser.add_argument("--distributed", type=int, default=0)
parser.add_argument("--wandb", type=str, default="no")
parser.add_argument("--load", type=str, default="yes")
parser.add_argument("--test_model", type=str, default="best_model")
#######################################################################################
parser.add_argument("--batch_size","-bs", type=int, default=8)
parser.add_argument("--ts_batch_size","-ts", type=int, default=8)
parser.add_argument("--learning_rate","-lr", type=float, default=1e-03)
parser.add_argument("--epochs", type=int, default=30)
parser.add_argument("--optimizer","-opt", type=str, default="Adam")
parser.add_argument("--loss","-l", type=str, default="mse")
parser.add_argument("--scheduler","-s", type=str, default="cosinewarmlr_v2")
parser.add_argument("--early_stop_threshold", type=int, default=10)
parser.add_argument("--valid_epoch", type=int, default=5)
#######################################################################################
parser.add_argument("--reduction","-r", type=str, default="mean")
parser.add_argument("--weight_decay","-wd", type=float, default=1e-04)
parser.add_argument("--momentum", type=float, default=0.99)
parser.add_argument("--step_size","-ss", type=int, default=10)
parser.add_argument("--gamma","-g", type=float, default=0.9)
parser.add_argument("--lr_lambda","-lrg", type=float, default=0.95)
parser.add_argument("--t_max","-tmax", type=int, default=5)
parser.add_argument("--minlr", type=float, default=1e-06)
parser.add_argument("--maxlr", type=float, default=1e-03)
parser.add_argument("--t_mult","-tmult", type=int, default=2)
#######################################################################################
parser.add_argument("--model","-m", type=str, default="mlp")

args = parser.parse_args()

def get_args():
    return args

def save_args(save_path):
    with open(save_path, 'w') as file:
        json.dump(args.__dict__, file)
