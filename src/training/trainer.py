from src.data.dataset import CustomDataset, Vocab
from src.training.builders import get_model, get_loss, get_optimizer, get_scheduler
from src.training.utils import *
from src.training.config import save_args
import numpy as np
import os
import pandas as pd
from tqdm import tqdm, trange
from setproctitle import setproctitle

import torch
import torch.multiprocessing as tp
tp.set_sharing_strategy("file_system")
import torch.nn as nn
from torch.utils.data import DataLoader
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data.distributed import DistributedSampler
from torchmetrics.regression import R2Score, PearsonCorrCoef, SpearmanCorrCoef



class Train(nn.Module):
    def __init__(self,
                 args,
                 rank,
                 logger):
        super().__init__()
        self.logger = logger
        self.logger.info("\033[41mStart Initialization\033[0m")
        torch.cuda.empty_cache()
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.rank = rank
        setproctitle(args.model)
        ##########################################################################
        ## Dataset & DataLoader
        self.args = args
        self.batch_size = args.batch_size
        self.world_size = args.world_size
        self.num_workers = args.num_workers
        self.tr_dataset = CustomDataset(states="train")
        self.tr_sampler = DistributedSampler(self.tr_dataset, num_replicas=args.world_size, shuffle=True)
        self.tr_dataloader = DataLoader(self.tr_dataset, shuffle=False, 
                                        batch_size=int(args.batch_size/args.world_size),
                                        sampler=self.tr_sampler,
                                        num_workers=int(args.num_workers/args.world_size),
                                        pin_memory=True)
        valid_dataset = CustomDataset(states="valid", load=self.tr_dataset.full_df)
        self.valid_sampler = DistributedSampler(valid_dataset, num_replicas=args.world_size, shuffle=False)
        self.valid_dataloader = DataLoader(valid_dataset, shuffle=False, 
                                           batch_size=int(args.ts_batch_size/args.world_size),
                                           sampler=self.valid_sampler,
                                           num_workers=int(args.num_workers/args.world_size),
                                           pin_memory=True)
        ##########################################################################
        ## run name: bert_YYYYMMDD_HHMMSS
        from datetime import datetime
        name = f"{args.model}_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
        self.w = "no"
        #########################################################################s
        self.save_path = os.path.join(args.save_path,f"{name}")
        if not os.path.exists(self.save_path):
            os.makedirs(self.save_path)
        arg_path = f"{self.save_path}/{name}.json"
        save_args(arg_path)
        self.model_save_path = f"{self.save_path}/{name}.pt"
        ##########################################################################
        ## Model initialization & GPU Parallel
        if args.load == "yes":
            wandb_name = args.test_model
            PATH = f"{args.save_path}/{wandb_name}/{wandb_name}.pt"
            self.logger.info(f"model : {args.model} | load from : \033[41m{wandb_name}\033[0m")
            model = get_model(args).to(self.device)
            model.load_state_dict(torch.load(PATH,map_location='cpu'))
            self.model = DDP(module=model, device_ids=[rank])
        else:
            self.logger.info(f"\033[46mmodel : {args.model} \033[0m")
            net = get_model(args).to(self.device)
            self.model = DDP(module=net, device_ids=[rank])
        ## Network Objective function + Optimizer
        self.loss_function = total_loss(loss_type=args.loss).to(self.device)
        self.r2_square = R2Score().to(self.device)
        self.pearson = PearsonCorrCoef().to(self.device)
        self.spearman = SpearmanCorrCoef().to(self.device)

        self.optimizer = get_optimizer(args, self.model.parameters())
        self.scheduler = get_scheduler(args, self.optimizer)

        ###Training
        self.logger.info("\033[41mFinished Initalization\033[0m")
        self.logger.info("\033[41mStart Training\033[0m")


        self.epochs = args.epochs
        self.name = name
        self.early_stop_threshold = args.early_stop_threshold
        self.valid_epoch = args.valid_epoch
        torch.save(self.model.module.state_dict(), self.model_save_path)

    
    def all_reduce_tensor(self, metrics):
        metrics = tuple(torch.tensor(m, device=self.device) if not isinstance(m, torch.Tensor) else m.to(self.device) for m in metrics)
        dst = 0
        dist.barrier()
        self.logger.info(f"Rank:{self.rank} is ready to exchange")
        [dist.reduce(m, dst=dst, op=dist.ReduceOp.SUM, async_op=False) for m in metrics]
        self.logger.info(f"All Reduce Complete | Destination : [{self.rank}->{dst}]")
        torch.cuda.synchronize()
        return tuple(m.detach().item()/self.world_size for m in metrics)



    def fit(self):
        best_r2 = 0
        early_stop_count = 0
        for epoch in tqdm(range(self.epochs)):
            self.model.train()
            self.r2_square.reset()
            self.pearson.reset()
            self.spearman.reset()
            tr_loss = 0.0
            all_preds, all_targets = [], []
            batch_iter = tqdm(enumerate(self.tr_dataloader), total=len(self.tr_dataloader))
            for idx, (x,smiles_input,y) in batch_iter:
                ######################
                self.optimizer.zero_grad(), self.model.zero_grad()
                '''Cuda'''
                x,smiles_input,y = x.to(self.device),smiles_input.to(self.device),y.unsqueeze(1).to(self.device)
                pos_num = torch.arange(188).repeat(x.shape[0],1).to(self.device)
                '''Model'''
                y_pred = self.model(x,smiles_input,pos_num)
                '''Loss'''
                loss = self.loss_function(y_pred, y)
                '''Metrics'''
                all_preds.append(y_pred.detach())
                all_targets.append(y.detach())
                '''Backprop'''
                loss.backward()
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=1.0, norm_type=2, error_if_nonfinite=False)
                self.optimizer.step()
                lr = self.optimizer.param_groups[0]["lr"]
                #######################
                tr_loss += loss.item()
                batch_iter.set_description(f"\033[92mRANK{self.rank}|train|{idx}| lr:{lr:.7f} loss:{loss.item():.4f}\033[0m")
                torch.cuda.empty_cache()
                #######################
            # Compute epoch-level metrics from all predictions
            all_preds = torch.cat(all_preds).squeeze()
            all_targets = torch.cat(all_targets).squeeze()
            tr_r2 = self.r2_square(all_preds, all_targets).item()
            tr_pearson = self.pearson(all_preds, all_targets).item()
            tr_spearman = self.spearman(all_preds, all_targets).item()
            self.scheduler.step()
            self.logger.info(f"\033[42mRANK{self.rank}|train|epoch:{epoch}| loss:{tr_loss/len(self.tr_dataloader):.4f} R2:{tr_r2:.4f} Pearson:{tr_pearson:.4f} Spearman:{tr_spearman:.4f}\033[0m")
            tr_loss, tr_r2 = self.all_reduce_tensor((tr_loss, tr_r2))
            self.logger.info(f"Training Finished [{epoch}/{self.epochs}]")
            if epoch%self.valid_epoch == 0:
                self.logger.info(f"Start Validation [{epoch}/{self.epochs}]")
                valid_loss = 0.0
                val_preds, val_targets = [], []
                self.model.eval()
                self.r2_square.reset()
                self.pearson.reset()
                self.spearman.reset()
                with torch.no_grad():
                    valid_iter = tqdm(enumerate(self.valid_dataloader), total=len(self.valid_dataloader))
                    for idx, (x,smiles_input,y) in valid_iter:
                        x,smiles_input,y = x.to(self.device),smiles_input.to(self.device),y.unsqueeze(1).to(self.device)
                        pos_num = torch.arange(188).repeat(x.shape[0],1).to(self.device)
                        y_pred = self.model(x,smiles_input,pos_num)
                        loss = self.loss_function(y_pred, y)
                        val_preds.append(y_pred.detach())
                        val_targets.append(y.detach())
                        #######################
                        valid_loss += loss.item()
                        valid_iter.set_description(f"\033[95mRANK{self.rank}|valid|{idx}| loss:{loss.item():.4f}\033[0m")
                        torch.cuda.empty_cache()
                        #######################
                    val_preds = torch.cat(val_preds).squeeze()
                    val_targets = torch.cat(val_targets).squeeze()
                    valid_r2 = self.r2_square(val_preds, val_targets).item()
                    val_pearson = self.pearson(val_preds, val_targets).item()
                    val_spearman = self.spearman(val_preds, val_targets).item()
                    self.logger.info(f"\033[45mRANK{self.rank}|valid|epoch:{epoch}| loss:{valid_loss/len(self.valid_dataloader):.4f} R2:{valid_r2:.4f} Pearson:{val_pearson:.4f} Spearman:{val_spearman:.4f}\033[0m")
                    valid_loss, valid_r2 = self.all_reduce_tensor((valid_loss, valid_r2))
                    if self.rank==0:
                        self.logger.info(f"Searching for possible Early Stopping in {self.rank}")
                        current_r2 = valid_r2
                        if best_r2 < current_r2:
                            self.logger.info(f"(Update) Best R2 : {best_r2:.4f} -> : {current_r2:.4f}")
                            best_r2 = current_r2
                            early_stop_count = 0
                            torch.save(self.model.module.state_dict(), self.model_save_path)
                        if best_r2 >= current_r2:
                                self.logger.info(f"(Patient) ({early_stop_count}/{self.early_stop_threshold}) Best R2:{best_r2:.4f} Current R2 : {current_r2:.4f} Delta : {best_r2 - current_r2:.4f}")
                                early_stop_count += 1
                        if early_stop_count >= self.early_stop_threshold:
                            self.logger.info("Early Stop")
                            break
                    self.logger.info(f"Validition in RANK:[{self.rank}] finished")
                    dist.barrier()
                    self.logger.info(f"Validation Finished [{epoch}/{self.epochs}]")
            


