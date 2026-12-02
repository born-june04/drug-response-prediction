import argparse
import os
import sys
import json
import time
from pathlib import Path
import pandas as pd
import numpy as np
import torch
from torch.utils.data import DataLoader

BASE_DIR = Path(__file__).resolve().parents[1]
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

from experiments import stage_runner as runner
from src.models.ablation_model import TissueDrugModel
from src.data.dataset import Vocab


def parse_args():
    parser = argparse.ArgumentParser(description="Run 4-stage sequential held-out evaluation (seed 42)")
    parser.add_argument('--exp-dir', type=Path, default=BASE_DIR / 'outputs/heldout',
                        help='Experiment directory containing features.json, config.json, split_manifest.csv')
    parser.add_argument('--data-dir', type=Path, default=BASE_DIR / 'data',
                        help='Directory containing genomic CSV files (roku_hdm_scaled.csv, ccle_mut_beforeROKU.csv)')
    parser.add_argument('--expression', type=Path, default=None,
                        help='Optional explicit path to expression matrix CSV')
    return parser.parse_args()


def run_heldout_pipeline(args=None):
    if args is None:
        args = parse_args()
    EXP_DIR = str(args.exp_dir)
    SOURCE_DIR = EXP_DIR
    os.makedirs(EXP_DIR, exist_ok=True)

    # 1. Load feature order and vocabulary
    order = json.loads(open(os.path.join(SOURCE_DIR, 'features.json')).read())
    genes = order['expression']
    cells = order['cell_order']
    cfg = json.loads(open(os.path.join(SOURCE_DIR, 'config.json')).read())

    # Load canonical split_manifest.csv for drug & cell mapping and SMILES
    split_manifest = pd.read_csv(os.path.join(SOURCE_DIR, 'split_manifest.csv'))

    # Build genomic expression + mutation matrix
    exp_path = str(args.expression) if args.expression else cfg.get('expression', str(args.data_dir / 'roku_hdm_scaled.csv'))
    mut_path = str(args.data_dir / 'ccle_mut_beforeROKU.csv')
    arrays = []
    for p in [exp_path, mut_path]:
        d = pd.read_csv(p)
        assert d.columns[3:].tolist() == genes
        arrays.append(d.set_index(d.columns[1]).loc[cells, genes].to_numpy(np.float32))

    x = torch.from_numpy(np.concatenate(arrays, axis=1))
    assert torch.isfinite(x).all()
    
    # Build SMILES sequence tensor using canonicalsmiles from split_manifest
    t = torch.zeros(len(order['drug_order']), 188, dtype=torch.long)
    v = Vocab()
    
    smiles_map = split_manifest.drop_duplicates('Drug Name').set_index('Drug Name')['canonicalsmiles'].to_dict()
    
    for i, d in enumerate(order['drug_order']):
        sm = smiles_map[d]
        seq = [v.start_index] + runner.encode_smiles(sm, v, 'atom_aware')[:186] + [v.end_index]
        t[i, :len(seq)] = torch.tensor(seq)
        
    print(f"Genomic tensor shape: {x.shape}, SMILES tensor shape: {t.shape}")

    # Canonical base dataframe
    base_df = split_manifest[['Drug Name', 'Cell Line Name', 'Tissue', 'IC50', 'cell_index', 'drug_index', 'source_row']].copy()
    base_df['IC50'] = base_df['IC50'].astype(float)
    
    # Generate Held-out split manifests on base_df
    seed = 42
    np.random.seed(seed)
    
    # Cell-held-out
    unique_cells = np.array(sorted(base_df['Cell Line Name'].unique()))
    np.random.shuffle(unique_cells)
    n_c = len(unique_cells)
    c_tr, c_va = set(unique_cells[:int(n_c*0.8)]), set(unique_cells[int(n_c*0.8):int(n_c*0.9)])
    cell_splits = base_df['Cell Line Name'].apply(lambda c: 'train' if c in c_tr else ('valid' if c in c_va else 'test'))
    
    # Drug-held-out
    unique_drugs = np.array(sorted(base_df['Drug Name'].unique()))
    np.random.shuffle(unique_drugs)
    n_d = len(unique_drugs)
    d_tr, d_va = set(unique_drugs[:int(n_d*0.8)]), set(unique_drugs[int(n_d*0.8):int(n_d*0.9)])
    drug_splits = base_df['Drug Name'].apply(lambda d: 'train' if d in d_tr else ('valid' if d in d_va else 'test'))
    
    # Dual-held-out
    def get_dual(row):
        c, d = row['Cell Line Name'], row['Drug Name']
        if c in c_tr and d in d_tr: return 'train'
        elif c in c_va and d in d_va: return 'valid'
        elif c not in c_tr and c not in c_va and d not in d_tr and d not in d_va: return 'test'
        else: return 'excluded'
    dual_splits = base_df.apply(get_dual, axis=1)
    
    split_dict = {
        'cell_held_out': cell_splits,
        'drug_held_out': drug_splits,
        'dual_held_out': dual_splits
    }

    all_results = {}

    for split_id, splits_series in split_dict.items():
        print(f"\n=======================================================")
        print(f"       Running Pipeline for: {split_id}")
        print(f"=======================================================")
        
        split_out_dir = os.path.join(EXP_DIR, split_id)
        os.makedirs(split_out_dir, exist_ok=True)
        
        df_cur = base_df.copy()
        df_cur['split'] = splits_series
        
        df_cur.to_csv(os.path.join(split_out_dir, 'manifest.csv'), index=False)
        
        train_df = df_cur[df_cur['split'] == 'train'].copy()
        val_df = df_cur[df_cur['split'] == 'valid'].copy()
        test_df = df_cur[df_cur['split'] == 'test'].copy()
        
        print(f"Row counts - Train: {len(train_df)}, Val: {len(val_df)}, Test: {len(test_df)}")
        
        def make_loader(df_sub, shuffle=False):
            return DataLoader(runner.Pairs(df_sub, x, t), batch_size=64, shuffle=shuffle, collate_fn=runner.trim_collate, num_workers=0)
            
        val_loader = make_loader(val_df)
        test_loader = make_loader(test_df)
        
        stages = ['baseline', 'tissue_weighting', 'gene_tokens', 'cross_attention']
        stage_results = {}
        prev_model_state = None
        
        for stage in stages:
            print(f"\n--- [{split_id}] Training Stage: {stage} ---", flush=True)
            torch.manual_seed(42)
            torch.cuda.manual_seed_all(42)
            np.random.seed(42)
            
            model = TissueDrugModel(variant='paper', stage=stage).cuda()
            
            # Transfer compatible backbone weights if available
            if prev_model_state is not None:
                cur_state = model.state_dict()
                transferred = []
                for k, v in prev_model_state.items():
                    if k in cur_state and v.shape == cur_state[k].shape and not k.startswith('fusion.'):
                        cur_state[k] = v
                        transferred.append(k)
                model.load_state_dict(cur_state)
                print(f"Transferred {len(transferred)} tensor keys from previous stage.")
                
            # Scientific standard learning rate: 1e-4 with AdamW
            opt = torch.optim.AdamW(model.parameters(), lr=1e-4, weight_decay=1e-4)
            scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=50)
            
            best_val_mse = float('inf')
            best_model_path = os.path.join(split_out_dir, f"{stage}_best.pt")
            patience = 12
            bad_epochs = 0
            
            history = []
            
            for epoch in range(1, 51):
                start_t = time.time()
                model.train()
                gen = torch.Generator().manual_seed(42 + epoch)
                train_loader = DataLoader(runner.Pairs(train_df, x, t), batch_size=64, shuffle=True, generator=gen, collate_fn=runner.trim_collate, num_workers=0)
                
                loss_sum, count = 0.0, 0
                for xx, tt, yy in train_loader:
                    opt.zero_grad(set_to_none=True)
                    pred = model(xx.cuda(), tt.cuda())
                    loss = torch.nn.functional.mse_loss(pred, yy.cuda()) # Exact MSE loss matching paper
                    loss.backward()
                    opt.step()
                    loss_sum += float(loss.detach()) * len(yy)
                    count += len(yy)
                    
                scheduler.step()
                
                val_metrics, _, _ = runner.evaluate(model, val_loader, 'cuda')
                train_loss = loss_sum / count
                
                rec = {
                    'epoch': epoch,
                    'train_loss': train_loss,
                    'val_MSE': val_metrics['MSE'],
                    'val_R2': val_metrics['R2'],
                    'val_Pearson_r': val_metrics['Pearson_r'],
                    'sec': time.time() - start_t
                }
                history.append(rec)
                
                if val_metrics['MSE'] < best_val_mse:
                    best_val_mse = val_metrics['MSE']
                    bad_epochs = 0
                    torch.save({'model': model.state_dict(), 'epoch': epoch, 'val_metrics': val_metrics}, best_model_path)
                else:
                    bad_epochs += 1
                    
                if epoch % 5 == 0 or bad_epochs == 0:
                    print(f"Epoch {epoch:02d} | Train MSE: {train_loss:.4f} | Val MSE: {val_metrics['MSE']:.4f} | Val R2: {val_metrics['R2']:.4f} (Best Val MSE: {best_val_mse:.4f})", flush=True)
                    
                if bad_epochs >= patience:
                    print(f"Early stopping at epoch {epoch} (No improvement for {patience} epochs)", flush=True)
                    break
                    
            # Load best model and evaluate on Test set
            ck = torch.load(best_model_path, map_location='cpu')
            model.load_state_dict(ck['model'])
            prev_model_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
            
            test_metrics, y_true, y_pred = runner.evaluate(model, test_loader, 'cuda')
            print(f"==> [{split_id} | {stage}] TEST METRICS: MSE = {test_metrics['MSE']:.4f}, R2 = {test_metrics['R2']:.4f}, Pearson r = {test_metrics['Pearson_r']:.4f}", flush=True)
            
            # Save predictions
            pred_df = test_df[['Drug Name', 'Cell Line Name', 'Tissue', 'IC50']].copy()
            pred_df['pred_IC50'] = y_pred
            pred_df.to_csv(os.path.join(split_out_dir, f"{stage}_test_predictions.csv"), index=False)
            
            stage_results[stage] = {
                'best_epoch': ck['epoch'],
                'val_metrics': ck['val_metrics'],
                'test_metrics': test_metrics,
                'predictions_file': f"{stage}_test_predictions.csv"
            }
            
        all_results[split_id] = stage_results
        
    with open(os.path.join(EXP_DIR, 'summary_results.json'), 'w') as f:
        json.dump(all_results, f, indent=2)
        
    print("\n=======================================================")
    print("      ALL HELDOUT PIPELINE EXPERIMENTS COMPLETED!")
    print("=======================================================", flush=True)

if __name__ == '__main__':
    run_heldout_pipeline()
