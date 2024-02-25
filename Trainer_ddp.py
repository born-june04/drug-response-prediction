from dataset import *
from utils.transforms import *
from utils.utils import *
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
from torchmetrics.regression import MeanAbsolutePercentageError,R2Score
import wandb
from arg import save_args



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
        ## Data Path
        ref = pd.read_csv("/home/pjja2556/june/drug-response-prediction/pancacer.csv")
        # drug = pd.read_csv('/home/pjja2556/june/drug-response-prediction/drug_fp.csv')
        drug = pd.read_csv('/home/pjja2556/june/drug-response-prediction/smiles/classification_input.csv')
        gex = pd.read_csv('/home/pjja2556/june/drug-response-prediction/roku_hdm_scaled.csv')
        mut = pd.read_csv('/home/pjja2556/june/drug-response-prediction/ccle_mut_beforeROKU.csv')
        ## Dataset & DataLoader
        self.args = args
        self.batch_size = args.batch_size
        self.world_size = args.world_size
        self.num_workers = args.num_workers
        self.tr_dataset = CustomDataset(ref,drug,gex,mut,"train")
        self.tr_sampler = DistributedSampler(self.tr_dataset, num_replicas=args.num_workers, shuffle=False)
        self.tr_dataloader = DataLoader(self.tr_dataset, shuffle=False, 
                                        batch_size=int(args.batch_size/args.world_size),
                                        sampler=self.tr_sampler,
                                        num_workers=int(args.num_workers/args.world_size),
                                        pin_memory=True)
        valid_dataset = CustomDataset(ref,drug,gex,mut,"valid")
        self.valid_sampler = DistributedSampler(dataset=valid_dataset, shuffle=False)
        self.valid_dataloader = DataLoader(valid_dataset, shuffle=False, 
                                           batch_size=int(args.ts_batch_size/args.world_size),
                                           sampler=self.valid_sampler,
                                           num_workers=int(args.num_workers/args.world_size),
                                           pin_memory=True)
        ##########################################################################
        ## wandb
        self.w = args.wandb
        if self.w == "yes":
            wandb.init(
                        project = "Drug-Response-Prediction",
                        entity = "junhyeok_hufs",
                        notes = f"{args.model}",
                        config=args.__dict__,
                    )
            name = wandb.run.name
        else:
            name = "practice"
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
            PATH = f"/home/pjja2556/june/drug-response-prediction/weights/{wandb_name}/{wandb_name}.pt"
            self.logger.info(f"model : {args.model} | load from : \033[41m{wandb_name}\033[0m")
            model = get_model(args).to(self.device)
            model.load_state_dict(torch.load(PATH,map_location='cpu'))
            self.model = DDP(module=model, device_ids=[rank])
        else:
            self.logger.info(f"\033[46mmodel : {args.model} \033[0m")
            net = get_model(args).to(self.device)
            self.model = DDP(module=net, device_ids=[rank])
        ## Network Objective function + Optimizer
        self.loss_function = get_loss(args).to(self.device)
        self.mape = MeanAbsolutePercentageError().to(self.device)
        self.r2_square = R2Score().to(self.device)

        self.optimizer = get_optimizer(args, self.model.parameters())
        self.scheduler = get_scheduler(args, self.optimizer)

        ##########################################################################
        if args.load == "yes":
            weights = self.hard_mining(self.model)
            self.tr_sampler = WeightedDistributedSampler(dataset=self.tr_dataset, weights=weights, num_replicas=args.num_workers)
            self.tr_dataloader = DataLoader(self.tr_dataset, shuffle=False, 
                                            batch_size=int(args.batch_size/args.world_size),
                                            sampler=self.tr_sampler,
                                            num_workers=int(args.num_workers/args.world_size),
                                            pin_memory=True)

        ###Training
        self.logger.info("\033[41mFinished Initalization\033[0m")
        self.logger.info("\033[41mStart Training\033[0m")


        self.epochs = args.epochs
        self.name = name
        self.early_stop_threshold = args.early_stop_threshold
        self.valid_epoch = args.valid_epoch
        self.target_metrics = 0.90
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

    def tensor_size_in_bytes(self,tensor):
        return tensor.element_size() * tensor.nelement()
    
    def hard_mining(self, model, cls):
        self.logger.info("Setting WeightedSampler")
        model.eval(), cls.eval()
        scores = []
        with torch.no_grad():
            batch_iter = tqdm(enumerate(self.tr_dataloader), total=len(self.tr_dataloader), bar_format='{l_bar}{bar:150}{r_bar}')
            for idx, (img, label) in batch_iter:
                img,label = img.to(self.device), label.to(self.device)
                z = model(img)
                pred = cls(z)
                loss = nn.functional.binary_cross_entropy_with_logits(pred, label)
                scores.append(loss.item())
                batch_iter.set_description(f"\033[92mRANK-{self.rank} : train|{idx} BCE:{loss.item():.4f}\033[0m")
        weights = [1-score/2 for score in scores]
        self.logger.info("Weights all computed")
        return torch.as_tensor(weights, dtype=torch.double)



    def fit(self):
        best_r2 = 0
        early_stop_count = 0
        for epoch in tqdm(range(self.epochs)):
            self.model.train()
            tr_loss, tr_r2 = 0.0,0.0
            batch_iter = tqdm(enumerate(self.tr_dataloader), total=len(self.tr_dataloader))
            for idx, (x,smiles_input,y) in batch_iter:
                ######################
                self.optimizer.zero_grad(), self.model.zero_grad()
                '''Cuda'''
                x,smiles_input,y = x.to(self.device),smiles_input.to(self.device),y.unsqueeze(1).to(self.device)
                pos_num = torch.arange(256).repeat(self.batch_size,1).to(self.device)
                '''Model'''
                y_pred = self.model(x,smiles_input,pos_num)
                '''Loss'''
                loss = self.loss_function(y_pred, y)
                loss += self.mape(y_pred, y)
                '''Metrics'''
                r2 = self.r2_square(y_pred,y)
                '''Backprop'''
                loss.backward()
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=10.0, norm_type=2, error_if_nonfinite=False)
                self.optimizer.step()
                lr = self.optimizer.param_groups[0]["lr"]
                #######################
                tr_loss += loss.item()
                tr_r2 += r2.item()
                batch_iter.set_description(f"\033[92mRANK{self.rank}|train|{idx}| lr:{lr:.6f} loss:{loss.item():.4f} R2:{r2:.4f}\033[0m")
                torch.cuda.empty_cache()
                #######################
            self.scheduler.step()
            self.logger.info(f"\033[42mRANK{self.rank}|train|epoch:{epoch}| MSE:{tr_loss/len(self.tr_dataloader):.4f} R2:{tr_r2/len(self.tr_dataloader)}\033[0m")
            tr_loss, tr_r2 = self.all_reduce_tensor((tr_loss, tr_r2))
            if self.rank==0 and self.w == "yes":
                wandb.log({
                    "learning_rate" : lr,
                    "training_loss" : tr_loss/len(self.tr_dataloader),
                    "training_R2" : tr_r2/len(self.tr_dataloader),
                    },step = epoch)
            self.logger.info(f"Training Finished [{epoch}/{self.epochs}]")
            if epoch%self.valid_epoch == 0:
                self.logger.info(f"Start Validation [{epoch}/{self.epochs}]")
                valid_loss,valid_r2 = 0.0,0.0
                self.model.eval()
                with torch.no_grad():
                    valid_iter = tqdm(enumerate(self.valid_dataloader), total=len(self.valid_dataloader))
                    for idx, (x,smiles_input,y) in valid_iter:
                        x,smiles_input,y = x.to(self.device),smiles_input.to(self.device),y.unsqueeze(1).to(self.device)
                        pos_num = torch.arange(256).repeat(self.batch_size,1).to(self.device)
                        y_pred = self.model(x,smiles_input,pos_num)
                        loss = self.loss_function(y_pred, y)
                        loss += self.mape(y_pred, y)
                        r2 = self.r2_square(y_pred,y)
                        #######################
                        valid_loss += loss.item()
                        valid_r2 += r2.item()
                        valid_iter.set_description(f"\033[95mRANK{self.rank}|valid|{idx}| loss:{loss.item():.4f} R2:{r2:.4f}\033[0m")
                        torch.cuda.empty_cache()
                        #######################
                    self.logger.info(f"\033[45mRANK{self.rank}|valid|epoch:{epoch}| MSE:{valid_loss/len(self.valid_dataloader):.4f} R2:{valid_r2/len(self.valid_dataloader):.4f}\033[0m")
                    valid_loss, valid_r2 = self.all_reduce_tensor((valid_loss, valid_r2))
                    if self.rank==0:
                        self.logger.info(f"Searching for possible Early Stopping in {self.rank}")
                        current_r2 = valid_r2/len(self.valid_dataloader)
                        if best_r2 < current_r2:
                            self.logger.info(f"(Update) Best R2 : {best_r2:.4f} -> : {current_r2:.4f}")
                            best_r2 = current_r2
                            early_stop_count = 0
                            torch.save(self.model.module.state_dict(), self.model_save_path)
                        if best_r2 >= current_r2:
                            if best_r2 < self.target_metrics:
                                early_stop_count = 0
                            else:
                                self.logger.info(f"(Patient) ({early_stop_count}/{self.early_stop_threshold}) Best MS_SSIM:{best_r2:.4f} Current MS_SSIM : {current_r2:.4f} Delta : {best_r2 - current_r2:.4f}")
                                early_stop_count += 1
                        if early_stop_count >= self.early_stop_threshold:
                            self.logger.info("Early Stop")
                            break
                        if self.w == "yes":
                            self.logger.info(f"Logging in {self.rank}")
                            wandb.log({
                                "validation_loss" : valid_loss/len(self.tr_dataloader),
                                "validation_R2" : valid_r2/len(self.tr_dataloader),
                                },step = epoch)
                    self.logger.info(f"Validition in RANK:[{self.rank}] finished")
                    dist.barrier()
                    self.logger.info(f"Validation Finished [{epoch}/{self.epochs}]")
            
            ## re-initialize the Dataloader
            if epoch%50==0 and epoch!=0:
                weights = self.hard_mining(self.model)
                self.tr_sampler = WeightedDistributedSampler(dataset=self.tr_dataset, weights=weights, num_replicas=self.num_workers)
                self.tr_dataloader = DataLoader(self.tr_dataset, shuffle=False, 
                                                batch_size=int(self.batch_size/self.world_size),
                                                sampler=self.tr_sampler,
                                                num_workers=int(self.num_workers/self.world_size),
                                                pin_memory=True)
                self.scheduler = get_scheduler(self.args, self.optimizer)

        if self.w == "yes":
            wandb.finish()


