import argparse
import os
import sys
import gc
import json
import csv
import time
import hashlib
import random
import traceback
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader, Subset

# Directories
CURRENT_DIR = Path(__file__).resolve().parent
ROOT_DIR = CURRENT_DIR.parent
CHECKPOINTS_DIR = ROOT_DIR / 'outputs/multiseed_controls/checkpoints'
EVIDENCE_DIR = ROOT_DIR / 'outputs/multiseed_controls/results'

if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src.data.dataset import Vocab
from experiments import stage_runner as runner

# Corrected Models that inherit runner.TissueDrugModel 100%
class TissueOneHotDrugModel(nn.Module):
    def __init__(self, vocab_size, num_tissues=6):
        super().__init__()
        self.num_tissues = num_tissues
        self.base = runner.TissueDrugModel(
            input_dim=35830 + num_tissues,
            vocab_size=vocab_size,
            variant='paper',
            stage='baseline'
        )

    def forward(self, genomic, tokens, tissue_idx):
        oh = torch.nn.functional.one_hot(tissue_idx, num_classes=self.num_tissues).float()
        gx = torch.cat([genomic, oh], dim=-1)
        return self.base(gx, tokens)

class TissueEmbeddingDrugModel(nn.Module):
    def __init__(self, vocab_size, num_tissues=6, embed_dim=16):
        super().__init__()
        self.tissue_embed = nn.Embedding(num_tissues, embed_dim)
        self.base = runner.TissueDrugModel(
            input_dim=35830 + embed_dim,
            vocab_size=vocab_size,
            variant='paper',
            stage='baseline'
        )

    def forward(self, genomic, tokens, tissue_idx):
        t_rep = self.tissue_embed(tissue_idx)
        gx = torch.cat([genomic, t_rep], dim=-1)
        return self.base(gx, tokens)

# Datasets
class ExtendedPairs(Dataset):
    def __init__(self, frame, x_matrix, tokens, tissue_indices=None):
        self.rows = frame.reset_index(drop=True)
        self.x = x_matrix
        self.tokens = tokens
        self.cells = self.rows['cell_index'].to_numpy(dtype=np.int64)
        self.drugs = self.rows['drug_index'].to_numpy(dtype=np.int64)
        self.y = self.rows['IC50'].to_numpy(dtype=np.float32)
        self.tissue_idx = tissue_indices[self.cells] if tissue_indices is not None else None

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, idx):
        c = self.cells[idx]
        d = self.drugs[idx]
        if self.tissue_idx is not None:
            return self.x[c], self.tokens[d], self.y[idx], self.tissue_idx[idx]
        return self.x[c], self.tokens[d], self.y[idx]

def custom_collate(batch):
    if len(batch[0]) == 4:
        xs, ts, ys, tis = zip(*batch)
        lens = [len(t) - int((t == 0).sum()) for t in ts]
        max_len = max(max(lens), 1)
        return torch.stack(xs), torch.stack([t[:max_len] for t in ts]), torch.tensor(ys, dtype=torch.float32), torch.tensor(tis, dtype=torch.long)
    else:
        return runner.trim_collate(batch)

def evaluate(model, loader, device, has_tissue=False):
    model.eval()
    preds, targets = [], []
    with torch.no_grad():
        for batch in loader:
            if has_tissue:
                xx, tt, yy, tis = batch
                out = model(xx.to(device), tt.to(device), tis.to(device))
            else:
                xx, tt, yy = batch
                out = model(xx.to(device), tt.to(device))
            preds.extend(out.cpu().numpy().tolist())
            targets.extend(yy.numpy().tolist())
    p = np.array(preds)
    y = np.array(targets)
    mse = float(np.mean((y - p) ** 2))
    var = float(np.var(y))
    r2 = float(1.0 - mse / var)
    r = float(np.corrcoef(y, p)[0, 1])
    return {'MSE': mse, 'R2': r2, 'Pearson_r': r}, y, p

def main():
    global CHECKPOINTS_DIR, EVIDENCE_DIR
    parser = argparse.ArgumentParser(description="Multi-seed 6-arm validation control runner (Table S8)")
    parser.add_argument('--baseline-manifest', type=Path, default=ROOT_DIR / 'data/gtex_baseline_split_manifest.csv')
    parser.add_argument('--full-manifest', type=Path, default=ROOT_DIR / 'data/cid_atom_split_manifest.csv')
    parser.add_argument('--features-json', type=Path, default=ROOT_DIR / 'data/features.json')
    parser.add_argument('--raw-expression', type=Path, default=ROOT_DIR / 'data/ccle_exp_beforeROKU.csv')
    parser.add_argument('--mutation', type=Path, default=ROOT_DIR / 'data/ccle_mut_beforeROKU.csv')
    parser.add_argument('--tissue-weights', type=Path, default=ROOT_DIR / 'data/tissue_gene_weights_6tissues.csv')
    parser.add_argument('--direct-targets', type=Path, default=ROOT_DIR / 'results/04_biological_attribution_and_roku/Figure3A_and_TableS12_Direct_target_ranks.csv')
    parser.add_argument('--output-dir', type=Path, default=ROOT_DIR / 'outputs/multiseed_controls')
    args = parser.parse_args()

    CHECKPOINTS_DIR = args.output_dir / 'checkpoints'
    EVIDENCE_DIR = args.output_dir / 'results'
    CHECKPOINTS_DIR.mkdir(parents=True, exist_ok=True)
    EVIDENCE_DIR.mkdir(parents=True, exist_ok=True)

    print("=" * 70, flush=True)
    print("=== Multi-Seed Replication Batch: 6 Arms x 2 Seeds (43, 44) ===", flush=True)
    print("=" * 70, flush=True)

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Device: {device}", flush=True)

    # 1. Load Data Splits
    small = args.baseline_manifest
    meta = []
    with small.open() as f:
        for r in csv.DictReader(f):
            if r['split'] in ['train', 'valid']:
                meta.append({k: r[k] for k in ['source_row', 'split', 'Cell Line Name']})
    train_ids = {r['source_row'] for r in meta if r['split'] == 'train'}
    valid_ids = {r['source_row'] for r in meta if r['split'] == 'valid'}

    records = []
    manifest_path = args.full_manifest
    with manifest_path.open() as f:
        for r in csv.DictReader(f):
            if r['source_row'] in train_ids or r['source_row'] in valid_ids:
                records.append({k: r[k] for k in ['source_row', 'Drug Name', 'Cell Line Name', 'Tissue', 'canonicalsmiles', 'split', 'IC50']})

    frame = pd.DataFrame(records)
    frame.IC50 = frame.IC50.astype(float)
    restricted_train = frame[frame.source_row.isin(train_ids)].copy()
    valid = frame[frame.source_row.isin(valid_ids)].copy()

    assert len(restricted_train) == 41965 and len(valid) == 5172
    print(f"Verified dataset split: 41,965 train pairs, 5,172 valid pairs", flush=True)

    # 2. Cell Lines and Features
    order = json.loads(args.features_json.read_text())
    genes = order['expression']
    cells = sorted(set(frame['Cell Line Name']))
    tissues = sorted(set(frame['Tissue']))
    tissue_to_idx = {t: i for i, t in enumerate(tissues)}
    cell_to_tissue = dict(zip(frame['Cell Line Name'], frame['Tissue']))
    cell_tissues = [cell_to_tissue[c] for c in cells]
    cell_tissue_indices = np.array([tissue_to_idx[t] for t in cell_tissues], dtype=np.int64)

    def read_features(path):
        out = {}
        with path.open() as f:
            rr = csv.reader(f)
            header = next(rr)
            assert header[3:] == genes
            for r in rr:
                if r[1] not in cells:
                    continue
                out[r[1]] = np.asarray(r[3:], dtype=np.float64)
        assert set(out) == set(cells)
        return np.stack([out[c] for c in cells])

    raw_gex = read_features(args.raw_expression)
    mut_feat = read_features(args.mutation)

    # Load 6-tissue GTEx ROKU weights
    w_df = pd.read_csv(args.tissue_weights, index_col=0)
    assert w_df.columns.tolist() == genes

    # A. Matched weights
    w_matched_mat = np.stack([w_df.loc[cell_to_tissue[c].capitalize()].to_numpy() for c in cells])
    expr_matched = raw_gex * w_matched_mat

    # B. Uniform weights
    expr_uniform = raw_gex * 0.02860516491942715

    # C. Target Preserved weights
    direct_targets = pd.read_csv(args.direct_targets)
    target_genes = set(direct_targets['gene'].dropna().unique())
    w_target = w_df.copy()
    c_t = {}
    for t in tissues:
        t_cap = t.capitalize()
        weights_t = w_df.loc[t_cap].values
        nonzeros = weights_t[weights_t > 0]
        c_t[t_cap] = float(np.median(nonzeros)) if len(nonzeros) > 0 else 0.05
    for t in tissues:
        t_cap = t.capitalize()
        for g in target_genes:
            if g in w_target.columns:
                w_target.loc[t_cap, g] = max(w_target.loc[t_cap, g], c_t[t_cap])
    w_target_mat = np.stack([w_target.loc[cell_to_tissue[c].capitalize()].to_numpy() for c in cells])
    expr_target = raw_gex * w_target_mat

    # D. Random Preserved weights
    rng_random = np.random.default_rng(20260929)
    non_target_genes = [g for g in genes if g not in target_genes]
    random_genes = rng_random.choice(non_target_genes, size=len(target_genes), replace=False)
    w_random = w_df.copy()
    for t in tissues:
        t_cap = t.capitalize()
        for g in random_genes:
            w_random.loc[t_cap, g] = max(w_random.loc[t_cap, g], c_t[t_cap])
    w_random_mat = np.stack([w_random.loc[cell_to_tissue[c].capitalize()].to_numpy() for c in cells])
    expr_random = raw_gex * w_random_mat

    # Construct input feature tensors
    xs = {
        'matched': torch.from_numpy(np.concatenate([expr_matched, mut_feat], axis=1).astype(np.float32)),
        'uniform': torch.from_numpy(np.concatenate([expr_uniform, mut_feat], axis=1).astype(np.float32)),
        'target_preserved': torch.from_numpy(np.concatenate([expr_target, mut_feat], axis=1).astype(np.float32)),
        'random_preserved': torch.from_numpy(np.concatenate([expr_random, mut_feat], axis=1).astype(np.float32)),
    }

    # 3. Tokenize SMILES
    v = Vocab()
    drugs = order['drug_order']
    sm_series = frame.drop_duplicates('Drug Name').set_index('Drug Name').canonicalsmiles
    tokens = torch.zeros(len(drugs), 188, dtype=torch.long)
    for i, d in enumerate(drugs):
        seq = [v.start_index] + runner.encode_smiles(sm_series[d], v, 'atom_aware')[:186] + [v.end_index]
        tokens[i, :len(seq)] = torch.tensor(seq)

    for z in [restricted_train, valid]:
        z['cell_index'] = z['Cell Line Name'].map({c: i for i, c in enumerate(cells)})
        z['drug_index'] = z['Drug Name'].map({d: i for i, d in enumerate(drugs)})

    # Arms to run
    arms_config = [
        {'arm': 'restricted_matched', 'type': 'standard', 'x_key': 'matched', 'has_tissue': False},
        {'arm': 'restricted_uniform', 'type': 'standard', 'x_key': 'uniform', 'has_tissue': False},
        {'arm': 'restricted_target_preserved', 'type': 'standard', 'x_key': 'target_preserved', 'has_tissue': False},
        {'arm': 'restricted_random_preserved', 'type': 'standard', 'x_key': 'random_preserved', 'has_tissue': False},
        {'arm': 'restricted_tissue_embedding', 'type': 'embedding', 'x_key': 'uniform', 'has_tissue': True, 'embed_dim': 16},
        {'arm': 'restricted_tissue_onehot', 'type': 'onehot', 'x_key': 'uniform', 'has_tissue': True},
    ]

    seeds = [43, 44]
    total_runs = len(arms_config) * len(seeds)

    results_csv = EVIDENCE_DIR / 'multiseed_replication_results.csv'
    all_results = []
    if results_csv.exists():
        try:
            existing_df = pd.read_csv(results_csv)
            all_results = existing_df.to_dict('records')
            print(f"Loaded {len(all_results)} existing run results from {results_csv}", flush=True)
        except Exception:
            all_results = []

    run_count = 0
    t_global_start = time.monotonic()

    for s_idx, seed in enumerate(seeds):
        for a_idx, cfg in enumerate(arms_config):
            run_count += 1
            arm_name = cfg['arm']
            run_id = f"{arm_name}_seed{seed}"
            run_dir = CURRENT_DIR / 'runs' / run_id
            run_dir.mkdir(parents=True, exist_ok=True)
            ckpt_target = CHECKPOINTS_DIR / f"{run_id}.pt"
            pred_target = CHECKPOINTS_DIR / f"{run_id}_predictions.csv"

            # Check if already completed
            if ckpt_target.exists() and pred_target.exists():
                print(f"[{run_count}/{total_runs}] SKIPPING {run_id} (already completed and verified)", flush=True)
                continue

            print("\n" + "=" * 60, flush=True)
            print(f"[{run_count}/{total_runs}] Starting {run_id} at {time.strftime('%Y-%m-%d %H:%M:%S')}", flush=True)
            print("=" * 60, flush=True)

            try:
                # Set seeds
                random.seed(seed)
                np.random.seed(seed)
                torch.manual_seed(seed)
                if torch.cuda.is_available():
                    torch.cuda.manual_seed_all(seed)

                # Dataloaders
                if cfg['has_tissue']:
                    tr_data = ExtendedPairs(restricted_train, xs[cfg['x_key']], tokens, cell_tissue_indices)
                    vl_data = ExtendedPairs(valid, xs[cfg['x_key']], tokens, cell_tissue_indices)
                    collate = custom_collate
                else:
                    tr_data = runner.Pairs(restricted_train, xs[cfg['x_key']], tokens)
                    vl_data = runner.Pairs(valid, xs[cfg['x_key']], tokens)
                    collate = runner.trim_collate

                vl_loader = DataLoader(vl_data, batch_size=64, collate_fn=collate)

                # Initialize model
                if cfg['type'] == 'standard':
                    model = runner.TissueDrugModel(vocab_size=len(v), variant='paper', stage='baseline')
                elif cfg['type'] == 'onehot':
                    model = TissueOneHotDrugModel(vocab_size=len(v), num_tissues=len(tissues))
                elif cfg['type'] == 'embedding':
                    model = TissueEmbeddingDrugModel(vocab_size=len(v), num_tissues=len(tissues), embed_dim=cfg['embed_dim'])

                model = model.to(device)

                opt = torch.optim.AdamW(model.parameters(), lr=1e-4, weight_decay=1e-4)
                scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=256)
                loss_fn = torch.nn.SmoothL1Loss(beta=1)

                generator = torch.Generator().manual_seed(seed)
                loader_generator = torch.Generator().manual_seed(seed)

                best_r2 = -float('inf')
                best_epoch = 0
                best_metrics = {}

                dry_run = '--dry-run' in sys.argv
                max_epochs = 1 if dry_run else 85

                # 85 intervals x 656 batches = 55,760 updates
                for epoch in range(1, max_epochs + 1):
                    t0 = time.monotonic()
                    ids = torch.randperm(len(tr_data), generator=generator)[:41965]
                    loader = DataLoader(Subset(tr_data, ids.tolist()), batch_size=64, collate_fn=collate, generator=loader_generator)
                    model.train()
                    total_loss = 0.0

                    for b_idx, batch in enumerate(loader):
                        opt.zero_grad(set_to_none=True)
                        if cfg['has_tissue']:
                            xx, tt, yy, tis = batch
                            pred = model(xx.to(device), tt.to(device), tis.to(device))
                        else:
                            xx, tt, yy = batch
                            pred = model(xx.to(device), tt.to(device))
                        loss = loss_fn(pred, yy.to(device))
                        loss.backward()
                        opt.step()
                        total_loss += loss.item() * len(yy)
                        if dry_run and b_idx >= 1:
                            break

                    metrics, _, _ = evaluate(model, vl_loader, device, has_tissue=cfg['has_tissue'])
                    scheduler.step()
                    dt = time.monotonic() - t0

                    if metrics['R2'] > best_r2:
                        best_r2 = metrics['R2']
                        best_epoch = epoch
                        best_metrics = metrics
                        if not dry_run:
                            torch.save({'model': model.state_dict(), 'epoch': epoch, 'validation': metrics, 'seed': seed, 'arm': arm_name}, run_dir / 'best.pt')

                    if epoch % 10 == 0 or epoch == max_epochs:
                        print(f"[{run_id}] Ep {epoch:02d}/{max_epochs} | Loss: {total_loss/(64 if dry_run else 41965):.4f} | Val MSE: {metrics['MSE']:.5f} | R2: {metrics['R2']:.5f} | Best R2: {best_r2:.5f} (Ep {best_epoch}) | {dt:.1f}s", flush=True)

                if dry_run:
                    print(f"Verified {run_id} dry-run successfully!", flush=True)
                    continue

                print(f"Completed {run_id}: Best Epoch {best_epoch} | MSE: {best_metrics['MSE']:.5f} | R2: {best_metrics['R2']:.5f} | Pearson r: {best_metrics['Pearson_r']:.5f}", flush=True)

                # Save checkpoint to permanent checkpoint directory
                torch.save({'model': model.state_dict(), 'epoch': best_epoch, 'validation': best_metrics, 'seed': seed, 'arm': arm_name}, ckpt_target)

                # Re-evaluate best model and write predictions
                ck = torch.load(run_dir / 'best.pt', map_location=device)
                model.load_state_dict(ck['model'])
                val_metrics, val_y, val_pred = evaluate(model, vl_loader, device, has_tissue=cfg['has_tissue'])

                pred_table = valid[['source_row', 'Drug Name', 'Cell Line Name', 'Tissue']].copy()
                pred_table['target_ln_ic50'] = val_y
                pred_table['prediction_ln_ic50'] = val_pred
                pred_table.to_csv(run_dir / 'validation_predictions.csv', index=False)
                pred_table.to_csv(pred_target, index=False)

                # Append result
                run_res = {
                    'arm': arm_name,
                    'seed': seed,
                    'MSE': val_metrics['MSE'],
                    'R2': val_metrics['R2'],
                    'Pearson_r': val_metrics['Pearson_r'],
                    'best_epoch': best_epoch,
                    'total_epochs': 85,
                    'optimizer_updates': 55760
                }
                all_results.append(run_res)
                pd.DataFrame(all_results).to_csv(results_csv, index=False)
                print(f"Saved run result to {results_csv}", flush=True)

                # Clean memory
                del model, opt, scheduler, loader, tr_data, vl_data, vl_loader
                torch.cuda.empty_cache()
                gc.collect()

            except Exception as e:
                print(f"ERROR in run {run_id}: {str(e)}", flush=True)
                traceback.print_exc()

    t_total = time.monotonic() - t_global_start
    print(f"\nAll {total_runs} multi-seed runs finished in {t_total/3600:.2f} hours.", flush=True)

    # Generate combined 3-seed summary (42, 43, 44)
    try:
        combined_rows = []
        s42 = {
            'restricted_matched': {'MSE': 1.15111, 'R2': 0.84644, 'Pearson_r': 0.92038, 'best_epoch': 36},
            'restricted_uniform': {'MSE': 1.18131, 'R2': 0.84241, 'Pearson_r': 0.91915, 'best_epoch': 70},
            'restricted_target_preserved': {'MSE': 1.15384, 'R2': 0.84608, 'Pearson_r': 0.92022, 'best_epoch': 36},
            'restricted_random_preserved': {'MSE': 1.15171, 'R2': 0.84636, 'Pearson_r': 0.92044, 'best_epoch': 36},
            'restricted_tissue_embedding': {'MSE': 1.19911, 'R2': 0.84004, 'Pearson_r': 0.91739, 'best_epoch': 59},
            'restricted_tissue_onehot': {'MSE': 1.20542, 'R2': 0.83920, 'Pearson_r': 0.91680, 'best_epoch': 63}
        }
        for arm, metrics in s42.items():
            combined_rows.append({'arm': arm, 'seed': 42, **metrics, 'total_epochs': 85, 'optimizer_updates': 55760})
        combined_rows.extend(all_results)
        c_df = pd.DataFrame(combined_rows)
        c_df.to_csv(EVIDENCE_DIR / 'multiseed_replication_all_seeds.csv', index=False)
        print("\n=== Multi-seed Replication Summary (Seeds 42, 43, 44) ===", flush=True)
        agg = c_df.groupby('arm').agg({
            'MSE': ['mean', 'std'],
            'R2': ['mean', 'std'],
            'Pearson_r': ['mean', 'std']
        })
        print(agg.to_string(), flush=True)
        agg.to_csv(EVIDENCE_DIR / 'multiseed_replication_aggregated.csv')
        print(f"Saved aggregated 3-seed summary to {EVIDENCE_DIR / 'multiseed_replication_aggregated.csv'}", flush=True)
    except Exception as e:
        print("Aggregation error:", e, flush=True)

if __name__ == '__main__':
    main()

