from networks.MLP import *
from networks.Chem_BERT import DP_BERT

from utils.utils import CosineAnnealingWarmupRestarts
import numpy as np
import torch



def get_model(option):
    m = option.model

    if m == 'mlp':
        model = MLP()
        return model
    elif m == 'bert':
        model = DP_BERT()
        return model


def get_loss(option):
    l = option.loss
    
    if l == "mse":
        loss_function = torch.nn.MSELoss(reduction=option.reduction)
        return loss_function
    elif l == "l1":
        loss_function = torch.nn.L1Loss(reduction=option.reduction)
        return loss_function
    elif l == "ce":
        loss_function = torch.nn.CrossEntropyLoss(reduction=option.reduction)
        return loss_function
    

def get_optimizer(option, params):
    
    opt = option.optimizer
    if opt == "SGD":
        optimizer = torch.optim.SGD(params, 
                                    lr=option.learning_rate, 
                                    weight_decay=option.weight_decay,
                                    momentum=option.momentum)
        return optimizer
    elif opt == "Adam":
        optimizer = torch.optim.Adam(params, 
                                     lr=option.learning_rate, 
                                     weight_decay=option.weight_decay,)
        return optimizer
    elif opt == "AdamW":
        optimizer = torch.optim.AdamW(params, lr=option.learning_rate, weight_decay=option.weight_decay)
        return optimizer
    

def get_scheduler(option, optimizer):
    sch = option.scheduler
    if sch == "steplr":
        scheduler = torch.optim.lr_scheduler.StepLR(optimizer = optimizer,
                                                    step_size=option.step_size,
                                                    gamma=option.gamma)
        return scheduler
    elif sch == "lambdalr":
        scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer = optimizer,
                                                      lr_lambda=option.lr_lambda*option.epoch)
        return scheduler
    elif sch == "cosinelr":
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer = optimizer,
                                                               T_max=option.t_max,
                                                               eta_min=option.minlr)
        return scheduler
    elif sch == "cosinewarmlr" :
        scheduler = torch.optim.lr_scheduler.CosineAnnealingWarmRestarts(optimizer=optimizer,
                                                                         T_0=option.t_max,
                                                                         T_mult=option.t_mult,
                                                                         eta_min=option.minlr)
        return scheduler

    elif sch == "cosinewarmlr_v2":
        # Use total epochs as one full cycle so LR never resets mid-training.
        # warmup_steps = 5% of epochs (minimum 2).
        total_epochs = getattr(option, "epochs", 256)
        warmup = max(2, total_epochs // 20)
        scheduler = CosineAnnealingWarmupRestarts(optimizer=optimizer,
                                                  first_cycle_steps=total_epochs,
                                                  cycle_mult=1.0,
                                                  max_lr=option.maxlr,
                                                  min_lr=option.minlr,
                                                  warmup_steps=warmup,
                                                  gamma=option.gamma)
        return scheduler


