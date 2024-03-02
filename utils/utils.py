from typing import Any
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import numpy as np
import logging
import logging.config
from datetime import datetime
import os

import math
import warnings
warnings.filterwarnings(action='ignore')

import torch
import torch.nn as nn
import torch.functional as F
from torch.optim.lr_scheduler import _LRScheduler
from torchmetrics.regression import MeanAbsolutePercentageError,R2Score
from torch.utils.data import Sampler
import torch.distributed as dist



class NoOp:
    def __getattr__(self, *args):
        def no_op(*args, **kwargs):
            """Accept every signature by doing non-operation."""
            pass

        return no_op


class LevelFilter(logging.Filter):
    def __init__(self, level):
        self.level = level
    def filter(self, record): # logging specific level only
        return record.levelname == self.level

# dynamically add an attribute in the module
logging.LevelFilter = LevelFilter

logging.config.dictConfig({ 
    'version': 1,
    'formatters': {
        'cutomized-by-monitor': {
            'format': '[%(levelname)s] %(asctime)s > %(message)s',
            'datefmt': '%Y-%m-%d %H:%M:%S'
        }
    },
    'filters': {
        'info-only': {
            '()': 'logging.LevelFilter',
            'level': 'INFO' # an argument of init() method
        }
    },
    'handlers': {
        'out': { # pm2 logs to ~/.pm2/logs/<app-name>-out.log
            'class': 'logging.StreamHandler',
            'level': 'INFO',
            'stream': 'ext://sys.stdout', # default stream is std.stderr
            'formatter': 'cutomized-by-monitor',
            'filters': ['info-only'] # but to log INFO only
        },
        'error': { # pm2 logs to ~/.pm2/logs/<app-name>-error.log
            'class': 'logging.StreamHandler',
            'level': 'WARNING',
            'stream': 'ext://sys.stderr', # this logs to pm2 error
            'formatter': 'cutomized-by-monitor'
        }
    },
    'root': { # logging without getLogger() uses root
        'level': 'DEBUG', # root logger should track all the levels so that the handlers can work at their level
        'handlers': ['out', 'error']
    }
})


def logger_setting(log_name, save_dir, debug, is_rank=False):
    if is_rank:
        logger = logging.getLogger(log_name)
        # logger.propagate = False
        formatter = logging.Formatter('[%(name)s] [%(levelname)s]: %(asctime)s > %(message)s')

        log_out = os.path.join(save_dir, f"{log_name}.{datetime.now().strftime('%Y-%m-%d')}.log")
        file_handler = logging.FileHandler(log_out)

        file_handler.setFormatter(formatter)

        if (logger.hasHandlers()):
            logger.handlers.clear()
        logger.addHandler(file_handler)

        if debug:
            logger.setLevel(logging.DEBUG)
        else:
            logger.setLevel(logging.INFO)
    else:
        logger = NoOp()

    return logger



class WeightedDistributedSampler(Sampler):
    def __init__(self, dataset, weights, num_replicas=None, rank=None, replacement=True):
        if num_replicas is None:
            if not dist.is_available():
                raise RuntimeError("Requires distributed package to be available")
            num_replicas = dist.get_world_size()
        if rank is None:
            rank = dist.get_rank()

        self.dataset = dataset
        self.weights = weights
        self.num_replicas = num_replicas
        self.rank = rank
        self.epoch = 0
        self.replacement = replacement

        self.num_samples = int(math.ceil(len(self.dataset) * 1.0 / self.num_replicas))
        self.total_size = self.num_samples * self.num_replicas

    def __iter__(self):
        # Generate a weighted sample of indices.
        if self.replacement:
            indices = torch.multinomial(self.weights, self.total_size, self.replacement)
        else:
            # Without replacement, more complex logic might be required
            # to ensure equal distribution and honoring weights.
            raise NotImplementedError

        # Subsample for the specific distributed process
        indices = indices[self.rank:self.total_size:self.num_replicas]
        return iter(indices.tolist())

    def __len__(self):
        return self.num_samples

    def set_epoch(self, epoch):
        self.epoch = epoch


class CosineAnnealingWarmupRestarts(_LRScheduler):
    """
        optimizer (Optimizer): Wrapped optimizer.
        first_cycle_steps (int): First cycle step size.
        cycle_mult(float): Cycle steps magnification. Default: -1.
        max_lr(float): First cycle's max learning rate. Default: 0.1.
        min_lr(float): Min learning rate. Default: 0.001.
        warmup_steps(int): Linear warmup step size. Default: 0.
        gamma(float): Decrease rate of max learning rate by cycle. Default: 1.
        last_epoch (int): The index of last epoch. Default: -1.
    """
    
    def __init__(self,
                 optimizer : torch.optim.Optimizer,
                 first_cycle_steps : int=6,
                 cycle_mult : float = 1.5,
                 max_lr : float = 1e-03,
                 min_lr : float = 1e-06,
                 warmup_steps : int = 2,
                 gamma : float = 0.9,
                 last_epoch : int = -1
        ):
        assert warmup_steps < first_cycle_steps
        
        self.first_cycle_steps = first_cycle_steps # first cycle step size
        self.cycle_mult = cycle_mult # cycle steps magnification
        self.base_max_lr = max_lr # first max learning rate
        self.max_lr = max_lr # max learning rate in the current cycle
        self.min_lr = min_lr # min learning rate
        self.warmup_steps = warmup_steps # warmup step size
        self.gamma = gamma # decrease rate of max learning rate by cycle
        
        self.cur_cycle_steps = first_cycle_steps # first cycle step size
        self.cycle = 0 # cycle count
        self.step_in_cycle = last_epoch # step size of the current cycle
        
        super(CosineAnnealingWarmupRestarts, self).__init__(optimizer, last_epoch)
        
        # set learning rate min_lr
        self.init_lr()
    
    def init_lr(self):
        self.base_lrs = []
        for param_group in self.optimizer.param_groups:
            param_group['lr'] = self.min_lr
            self.base_lrs.append(self.min_lr)
    
    def get_lr(self):
        if self.step_in_cycle == -1:
            return self.base_lrs
        elif self.step_in_cycle < self.warmup_steps:
            return [(self.max_lr - base_lr)*self.step_in_cycle / self.warmup_steps + base_lr for base_lr in self.base_lrs]
        else:
            return [base_lr + (self.max_lr - base_lr) \
                    * (1 + math.cos(math.pi * (self.step_in_cycle-self.warmup_steps) \
                                    / (self.cur_cycle_steps - self.warmup_steps))) / 2
                    for base_lr in self.base_lrs]

    def step(self, epoch=None):
        if epoch is None:
            epoch = self.last_epoch + 1
            self.step_in_cycle = self.step_in_cycle + 1
            if self.step_in_cycle >= self.cur_cycle_steps:
                self.cycle += 1
                self.step_in_cycle = self.step_in_cycle - self.cur_cycle_steps
                self.cur_cycle_steps = int((self.cur_cycle_steps - self.warmup_steps) * self.cycle_mult) + self.warmup_steps
        else:
            if epoch >= self.first_cycle_steps:
                if self.cycle_mult == 1.:
                    self.step_in_cycle = epoch % self.first_cycle_steps
                    self.cycle = epoch // self.first_cycle_steps
                else:
                    n = int(math.log((epoch / self.first_cycle_steps * (self.cycle_mult - 1) + 1), self.cycle_mult))
                    self.cycle = n
                    self.step_in_cycle = epoch - int(self.first_cycle_steps * (self.cycle_mult ** n - 1) / (self.cycle_mult - 1))
                    self.cur_cycle_steps = self.first_cycle_steps * self.cycle_mult ** (n)
            else:
                self.cur_cycle_steps = self.first_cycle_steps
                self.step_in_cycle = epoch
                
        self.max_lr = self.base_max_lr * (self.gamma**self.cycle)
        self.last_epoch = math.floor(epoch)
        for param_group, lr in zip(self.optimizer.param_groups, self.get_lr()):
            param_group['lr'] = lr



class Focal_BCE(nn.Module):
    def __init__(self, num_label=23, gamma=2):
        super().__init__()
        self.gamma = gamma
        self.num_label = num_label
    
    def __call__(self, logits, targets):
        logits = logits.reshape(-1)
        targets = targets.reshape(-1)
        # p = torch.sigmoid(logits)
        p = torch.where(targets >= 0.5, logits, 1-logits)
        logp = - torch.log(torch.clamp(p, 1e-04, 1-1e-04))
        loss = logp*((1-p)**self.gamma)
        loss = self.num_label*loss.mean()
        return loss


class total_loss(nn.Module):
    def __init__(self):
        super(total_loss).__init__()
        self.r2 = R2Score()
        self.mape = MeanAbsolutePercentageError()
        self.mse = nn.MSELoss()
    
    def __call__(self, pred, target):
        r2_score = self.r2(pred, target)
        r2_loss = 1 - ((r2_score +1)/(1+1))
        mape = self.mape(pred,target)
        mse = self.mse(pred,target)

        return r2_loss+mape+mse
