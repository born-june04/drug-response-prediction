#!/usr/bin/env python3
"""
13-Tissue Raw vs. Tissue-Weighted MLP Evaluation Suite (Figure 4B, Figure S3)
Identical SMILES Transformer + Concatenation-MLP architecture and standard retrained benchmark hyperparameters:
- Optimizer: AdamW (lr=1e-4, weight_decay=1e-4)
- Criterion: MSELoss
- Scheduler: ReduceLROnPlateau (mode='min', factor=0.3, patience=3, min_lr=1e-7)
- Batch Size: 64, Max Epochs: 128, Early Stopping Patience: 10
- Best Checkpoint: Lowest Validation MSE
- Seeds: 42, 43, 44 (6 runs total: 3 Raw, 3 Weighted)
- Cohort: 13 tissues, 13,079 test pairs
"""

import os
import sys
import gc
import json
import time
import random
import re
import argparse
from pathlib import Path
from datetime import datetime

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from tqdm import tqdm

ROOT_DIR = Path(__file__).resolve().parents[1]

# ---------------------------------------------------------------------------
# Architecture: TissueDrugModel (Exact SMILES Transformer + Concatenation MLP)
# ---------------------------------------------------------------------------
class TissueDrugModel(nn.Module):
    def __init__(self, input_dim=35830, vocab_size=53, max_len=188,
                 dim=256, gene_tokens=16, hidden=512, heads=4, dropout=0.1,
                 variant='paper', stage='tissue_weighting'):
        super().__init__()
        if stage not in {'baseline', 'tissue_weighting', 'gene_tokens', 'cross_attention'}:
            raise ValueError(stage)
        if variant != 'paper':
            raise ValueError('Only paper variant supported')
        self.stage = stage
        self.dim = dim
        self.token = nn.Embedding(vocab_size, dim, padding_idx=0)
        self.position = nn.Embedding(max_len, dim)
        self.drug_blocks = nn.ModuleList([
            nn.ModuleList([nn.TransformerEncoderLayer(
                dim, heads, dim, dropout=dropout, activation='gelu', batch_first=True
            ) for _ in range(2)]) for _ in range(2)
        ])
        # Concatenation MLP fusion
        self.fusion = nn.Sequential(
            nn.Linear(input_dim + dim, hidden),
            nn.GELU(),
            nn.Linear(hidden, dim)
        )
        self.head = nn.Sequential(
            nn.LayerNorm(dim),
            nn.Linear(dim, 1)
        )

    def forward(self, genomic, tokens):
        padding = tokens.eq(0)
        positions = torch.arange(tokens.shape[1], device=tokens.device)
        drug = self.token(tokens) + self.position(positions)[None]
        for block in self.drug_blocks:
            for layer in block:
                drug = layer(drug, src_key_padding_mask=padding)
        keep = (~padding).unsqueeze(-1)
        drug = (drug * keep).sum(1) / keep.sum(1).clamp_min(1)
        fused = self.fusion(torch.cat([genomic, drug], dim=-1))
        return self.head(fused).squeeze(-1)


# ---------------------------------------------------------------------------
# Dataset & Collate
# ---------------------------------------------------------------------------
class FastPairs(Dataset):
    def __init__(self, frame, x_matrix, tokens_tensor):
        self.rows = frame.reset_index(drop=True)
        self.x = x_matrix
        self.tokens = tokens_tensor
        self.cells = self.rows['cell_index'].to_numpy(dtype=np.int64)
        self.drugs = self.rows['drug_index'].to_numpy(dtype=np.int64)
        self.y = self.rows['IC50'].to_numpy(dtype=np.float32)

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, idx):
        return self.x[self.cells[idx]], self.tokens[self.drugs[idx]], self.y[idx]


def trim_collate(batch):
    x, t, y = torch.utils.data.dataloader.default_collate(batch)
    length = int(t.ne(0).sum(1).max())
    return x, t[:, :length].contiguous(), y


# ---------------------------------------------------------------------------
# Metrics
# ---------------------------------------------------------------------------
def compute_metrics(y_true, y_pred):
    y = np.asarray(y_true, dtype=np.float64)
    p = np.asarray(y_pred, dtype=np.float64)
    n = len(y)
    if n == 0:
        return {'n': 0, 'MSE': np.nan, 'R2': np.nan, 'Pearson_r': np.nan}
    mse = float(np.mean((y - p) ** 2))
    var = float(np.var(y))
    r2 = float(1.0 - mse / var) if var > 1e-12 else 0.0
    r = float(np.corrcoef(y, p)[0, 1]) if (np.std(p) > 1e-12 and np.std(y) > 1e-12) else 0.0
    return {'n': n, 'MSE': mse, 'R2': r2, 'Pearson_r': r}


def evaluate_loader(model, loader, device, desc="Evaluating"):
    model.eval()
    preds, targets = [], []
    with torch.no_grad():
        for xx, tt, yy in tqdm(loader, desc=desc, leave=False, dynamic_ncols=True):
            out = model(xx.to(device), tt.to(device))
            preds.extend(out.cpu().numpy().tolist())
            targets.extend(yy.numpy().tolist())
    p = np.array(preds, dtype=np.float64)
    y = np.array(targets, dtype=np.float64)
    m = compute_metrics(y, p)
    return m, y, p


# ---------------------------------------------------------------------------
# SMILES Tokenization
# ---------------------------------------------------------------------------
def encode_smiles(smiles, vocab, mode='atom_aware'):
    vocabulary = dict(vocab.dict)
    if mode == 'atom_aware':
        vocabulary.update({'Cl': 5, 'Br': 6, 'Pt': 7, 'Si': 8, 'Na': 9})
        pieces = re.findall(r'Cl|Br|Pt|Si|Na|.', smiles)
    else:
        pieces = list(smiles)
    return [vocabulary.get(piece, vocab.unk_index) for piece in pieces]


# ---------------------------------------------------------------------------
# Single Run Training
# ---------------------------------------------------------------------------
def train_single_run(
    run_name,
    condition,
    x_tensor,
    tokens_tensor,
    manifest_df,
    seed,
    device,
    runs_dir,
    batch_size=64,
    epochs=128,
    patience=10,
    lr=1e-4,
    weight_decay=1e-4,
    scheduler_patience=3,
    scheduler_factor=0.3,
    min_lr=1e-7,
    num_workers=0
):
    run_dir = runs_dir / run_name
    run_dir.mkdir(parents=True, exist_ok=True)

    # Deterministic seeding
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    train_df = manifest_df[manifest_df['split'] == 'train'].copy()
    valid_df = manifest_df[manifest_df['split'] == 'valid'].copy()
    test_df = manifest_df[manifest_df['split'] == 'test'].copy()

    train_loader = DataLoader(
        FastPairs(train_df, x_tensor, tokens_tensor),
        batch_size=batch_size,
        shuffle=True,
        collate_fn=trim_collate,
        num_workers=num_workers
    )
    valid_loader = DataLoader(
        FastPairs(valid_df, x_tensor, tokens_tensor),
        batch_size=batch_size,
        shuffle=False,
        collate_fn=trim_collate,
        num_workers=num_workers
    )
    test_loader = DataLoader(
        FastPairs(test_df, x_tensor, tokens_tensor),
        batch_size=batch_size,
        shuffle=False,
        collate_fn=trim_collate,
        num_workers=num_workers
    )

    stage_to_use = 'baseline' if condition == 'raw' else 'tissue_weighting'
    model = TissueDrugModel(input_dim=x_tensor.shape[1], stage=stage_to_use).to(device)

    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    criterion = nn.MSELoss()
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode='min', factor=scheduler_factor, patience=scheduler_patience, min_lr=min_lr
    )

    best_valid_mse = float('inf')
    best_epoch = 0
    best_state = None
    patience_cnt = 0
    history = []

    t_start = time.time()
    print(f"\n[{datetime.now().strftime('%Y-%m-%d %H:%M:%S')}] Launching Run: {run_name} (Condition: {condition}, Seed: {seed})", flush=True)

    for epoch in range(1, epochs + 1):
        t0 = time.time()
        model.train()
        train_preds, train_targets = [], []
        total_loss, n_batches = 0.0, 0

        train_pbar = tqdm(
            train_loader,
            desc=f"  Epoch {epoch:2d}/{epochs} [Train: {condition}]",
            leave=False,
            dynamic_ncols=True
        )
        for xx, tt, yy in train_pbar:
            optimizer.zero_grad(set_to_none=True)
            pred = model(xx.to(device), tt.to(device))
            loss = criterion(pred, yy.to(device))
            loss.backward()
            optimizer.step()

            total_loss += loss.item()
            n_batches += 1
            train_preds.extend(pred.detach().cpu().numpy().tolist())
            train_targets.extend(yy.numpy().tolist())

            train_pbar.set_postfix({
                'loss': f"{loss.item():.4f}",
                'train_mse': f"{total_loss / n_batches:.4f}"
            })

        tr_metrics = compute_metrics(train_targets, train_preds)
        val_metrics, _, _ = evaluate_loader(model, valid_loader, device, desc=f"  Epoch {epoch:2d}/{epochs} [Valid: {condition}]")
        ep_duration = time.time() - t0

        curr_lr = optimizer.param_groups[0]['lr']
        scheduler.step(val_metrics['MSE'])
        new_lr = optimizer.param_groups[0]['lr']
        lr_changed = f" [LR -> {new_lr:.1e}]" if new_lr != curr_lr else ""

        is_best = val_metrics['MSE'] < best_valid_mse
        if is_best:
            best_valid_mse = val_metrics['MSE']
            best_epoch = epoch
            best_state = {k: v.cpu() for k, v in model.state_dict().items()}
            patience_cnt = 0
            mark = " (*best*)"
        else:
            patience_cnt += 1
            mark = ""

        ep_record = {
            'epoch': epoch,
            'lr': curr_lr,
            'train_mse': tr_metrics['MSE'],
            'train_r2': tr_metrics['R2'],
            'train_r': tr_metrics['Pearson_r'],
            'val_mse': val_metrics['MSE'],
            'val_r2': val_metrics['R2'],
            'val_r': val_metrics['Pearson_r'],
            'duration_sec': round(ep_duration, 2),
            'is_best': is_best
        }
        history.append(ep_record)

        print(
            f"  Epoch {epoch:2d}/{epochs} (lr={curr_lr:.1e}) | "
            f"Train [MSE: {tr_metrics['MSE']:.4f}, R²: {tr_metrics['R2']:.4f}, r: {tr_metrics['Pearson_r']:.4f}] | "
            f"Val [MSE: {val_metrics['MSE']:.4f}, R²: {val_metrics['R2']:.4f}, r: {val_metrics['Pearson_r']:.4f}] "
            f"({ep_duration:.1f}s){mark}{lr_changed}",
            flush=True
        )

        if patience_cnt >= patience:
            print(f"  --> Early stopping triggered at epoch {epoch} (Patience: {patience})", flush=True)
            break

    # Load best checkpoint
    model.load_state_dict(best_state)
    torch.save(
        {'model': best_state, 'best_epoch': best_epoch, 'best_val_mse': best_valid_mse},
        run_dir / 'best.pt'
    )

    # Save history
    with open(run_dir / 'history.jsonl', 'w') as f:
        for rec in history:
            f.write(json.dumps(rec) + '\n')

    # Final evaluation on validation and test sets using best model
    val_metrics, val_y, val_pred = evaluate_loader(model, valid_loader, device, desc=f"  Final Valid [{condition}]")
    test_metrics, test_y, test_pred = evaluate_loader(model, test_loader, device, desc=f"  Final Test [{condition}]")
    elapsed_sec = round(time.time() - t_start, 2)

    # Save test predictions matching exact schema required:
    # row_id, tissue, cell_line, drug, y_true, y_pred
    test_out = pd.DataFrame({
        'row_id': test_df['source_row'].to_numpy(),
        'tissue': test_df['Tissue'].to_numpy(),
        'cell_line': test_df['Cell Line Name'].to_numpy(),
        'drug': test_df['Drug Name'].to_numpy(),
        'y_true': test_y,
        'y_pred': test_pred
    })
    test_out.to_csv(run_dir / 'test_predictions.csv', index=False)

    val_out = pd.DataFrame({
        'row_id': valid_df['source_row'].to_numpy(),
        'tissue': valid_df['Tissue'].to_numpy(),
        'cell_line': valid_df['Cell Line Name'].to_numpy(),
        'drug': valid_df['Drug Name'].to_numpy(),
        'y_true': val_y,
        'y_pred': val_pred
    })
    val_out.to_csv(run_dir / 'val_predictions.csv', index=False)

    # Save run config
    config = {
        'run_name': run_name,
        'condition': condition,
        'seed': seed,
        'cohort': '13_tissues_13079_test_pairs',
        'architecture': 'TissueDrugModel (SMILES Transformer + Concatenation-MLP)',
        'input_dim': x_tensor.shape[1],
        'batch_size': batch_size,
        'epochs': epochs,
        'patience': patience,
        'lr': lr,
        'weight_decay': weight_decay,
        'scheduler': 'ReduceLROnPlateau',
        'scheduler_factor': scheduler_factor,
        'scheduler_patience': scheduler_patience,
        'min_lr': min_lr,
        'best_epoch': best_epoch,
        'best_val_mse': best_valid_mse,
        'final_test_mse': test_metrics['MSE'],
        'final_test_r2': test_metrics['R2'],
        'final_test_r': test_metrics['Pearson_r'],
        'elapsed_sec': elapsed_sec
    }
    with open(run_dir / 'config.json', 'w') as f:
        json.dump(config, f, indent=2)

    print(
        f"  --> [Run Finished] {condition.upper()} (Seed {seed}) in {elapsed_sec:.1f}s | Best Ep: {best_epoch} | "
        f"Val MSE: {val_metrics['MSE']:.4f} | "
        f"Test MSE: {test_metrics['MSE']:.4f} (R²: {test_metrics['R2']:.4f}, r: {test_metrics['Pearson_r']:.4f})",
        flush=True
    )
    return test_out, config


# ---------------------------------------------------------------------------
# Per-Tissue Analysis and Aggregation
# ---------------------------------------------------------------------------
def compute_cohort_breakdown(predictions_dict, manifest_df, output_dir):
    """
    Computes overall and per-tissue metrics for Raw and Weighted conditions across 3 seeds.
    predictions_dict: { 'raw': {seed: df}, 'weighted': {seed: df} }
    """
    test_df = manifest_df[manifest_df['split'] == 'test']
    tissues = sorted(test_df['Tissue'].unique().tolist())
    cohorts = ['ALL'] + tissues

    results = []
    per_seed_records = []

    for cohort in cohorts:
        if cohort == 'ALL':
            sub_test = test_df
        else:
            sub_test = test_df[test_df['Tissue'] == cohort]

        n_obs = len(sub_test)
        n_cells = sub_test['Cell Line Name'].nunique()
        n_drugs = sub_test['Drug Name'].nunique()

        raw_mses, raw_r2s, raw_rs = [], [], []
        wt_mses, wt_r2s, wt_rs = [], [], []

        for seed in [42, 43, 44]:
            # Raw
            df_raw = predictions_dict['raw'][seed]
            if cohort != 'ALL':
                df_raw = df_raw[df_raw['tissue'] == cohort]
            m_raw = compute_metrics(df_raw['y_true'], df_raw['y_pred'])
            raw_mses.append(m_raw['MSE'])
            raw_r2s.append(m_raw['R2'])
            raw_rs.append(m_raw['Pearson_r'])

            per_seed_records.append({
                'cohort': cohort,
                'condition': 'raw',
                'seed': seed,
                'n_obs': n_obs,
                'MSE': m_raw['MSE'],
                'R2': m_raw['R2'],
                'Pearson_r': m_raw['Pearson_r']
            })

            # Weighted
            df_wt = predictions_dict['weighted'][seed]
            if cohort != 'ALL':
                df_wt = df_wt[df_wt['tissue'] == cohort]
            m_wt = compute_metrics(df_wt['y_true'], df_wt['y_pred'])
            wt_mses.append(m_wt['MSE'])
            wt_r2s.append(m_wt['R2'])
            wt_rs.append(m_wt['Pearson_r'])

            per_seed_records.append({
                'cohort': cohort,
                'condition': 'weighted',
                'seed': seed,
                'n_obs': n_obs,
                'MSE': m_wt['MSE'],
                'R2': m_wt['R2'],
                'Pearson_r': m_wt['Pearson_r']
            })

        raw_mse_mean, raw_mse_sd = float(np.mean(raw_mses)), float(np.std(raw_mses, ddof=1))
        raw_r2_mean, raw_r2_sd = float(np.mean(raw_r2s)), float(np.std(raw_r2s, ddof=1))
        raw_r_mean, raw_r_sd = float(np.mean(raw_rs)), float(np.std(raw_rs, ddof=1))

        wt_mse_mean, wt_mse_sd = float(np.mean(wt_mses)), float(np.std(wt_mses, ddof=1))
        wt_r2_mean, wt_r2_sd = float(np.mean(wt_r2s)), float(np.std(wt_r2s, ddof=1))
        wt_r_mean, wt_r_sd = float(np.mean(wt_rs)), float(np.std(wt_rs, ddof=1))

        # Improvements: Raw - Weighted for MSE (positive means weighted is lower error)
        delta_mse = raw_mse_mean - wt_mse_mean
        delta_mse_pct = (delta_mse / raw_mse_mean) * 100.0
        delta_r2 = wt_r2_mean - raw_r2_mean
        delta_r = wt_r_mean - raw_r_mean

        if delta_mse > 0.01:
            verdict = "Improved"
        elif delta_mse < -0.01:
            verdict = "Degraded"
        else:
            verdict = "Minimal / Neutral"

        results.append({
            'tissue': cohort,
            'n_obs': n_obs,
            'n_cells': n_cells,
            'n_drugs': n_drugs,
            'raw_mse_mean': raw_mse_mean,
            'raw_mse_sd': raw_mse_sd,
            'raw_r2_mean': raw_r2_mean,
            'raw_r2_sd': raw_r2_sd,
            'raw_r_mean': raw_r_mean,
            'raw_r_sd': raw_r_sd,
            'weighted_mse_mean': wt_mse_mean,
            'weighted_mse_sd': wt_mse_sd,
            'weighted_r2_mean': wt_r2_mean,
            'weighted_r2_sd': wt_r2_sd,
            'weighted_r_mean': wt_r_mean,
            'weighted_r_sd': wt_r_sd,
            'delta_mse': delta_mse,
            'delta_mse_pct': delta_mse_pct,
            'delta_r2': delta_r2,
            'delta_r': delta_r,
            'verdict': verdict
        })

    summary_df = pd.DataFrame(results)
    per_seed_df = pd.DataFrame(per_seed_records)

    summary_df.to_csv(output_dir / 'tissue_comparison.csv', index=False)
    per_seed_df.to_csv(output_dir / 'three_metrics_per_seed.csv', index=False)

    return summary_df, per_seed_df


def generate_markdown_report(summary_df, output_dir):
    md = []
    md.append("# 13-Tissue Raw vs. Tissue-Weighted Evaluation Report")
    md.append(f"\n- **Generated**: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    md.append("- **Cohort**: 13 Tissues, 13,079 Test Pairs (`cid_atom_split_manifest.csv`)")
    md.append("- **Architecture**: SMILES Transformer + Concatenation-MLP (`TissueDrugModel`)")
    md.append("- **Training Setting**: Standard Retrained Benchmark Profile (AdamW lr=1e-4, weight_decay=1e-4, MSELoss, ReduceLROnPlateau factor=0.3 patience=3, batch=64, max_epochs=128, patience=10)")
    md.append("- **Seeds**: 42, 43, 44 (6 complete runs: 3 Raw, 3 Weighted)")
    md.append("\n> [!NOTE]")
    md.append("> This evaluation tests the exact causal effect of tissue weighting across all 13 GDSC/CCLE tissues under identical model architecture and training hyperparameters. The test cohort consists of 13,079 test observations (held separate from the original manuscript 9,638-row benchmark).")
    md.append("\n## Overall & Per-Tissue Comparison Table (Mean ± SD across 3 Seeds)\n")

    md.append("| Tissue | N Obs | Cells | Drugs | Raw MSE | Raw R² | Raw r | Weighted MSE | Weighted R² | Weighted r | ΔMSE (Raw - Wt) | % ΔMSE | ΔR² | Status |")
    md.append("| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |")

    for _, r in summary_df.iterrows():
        t_name = f"**{r['tissue']}**" if r['tissue'] == 'ALL' else r['tissue']
        raw_mse_str = f"{r['raw_mse_mean']:.4f} ± {r['raw_mse_sd']:.4f}"
        raw_r2_str = f"{r['raw_r2_mean']:.4f} ± {r['raw_r2_sd']:.4f}"
        raw_r_str = f"{r['raw_r_mean']:.4f} ± {r['raw_r_sd']:.4f}"

        wt_mse_str = f"{r['weighted_mse_mean']:.4f} ± {r['weighted_mse_sd']:.4f}"
        wt_r2_str = f"{r['weighted_r2_mean']:.4f} ± {r['weighted_r2_sd']:.4f}"
        wt_r_str = f"{r['weighted_r_mean']:.4f} ± {r['weighted_r_sd']:.4f}"

        delta_mse_str = f"{r['delta_mse']:+.4f}"
        delta_pct_str = f"{r['delta_mse_pct']:+.2f}%"
        delta_r2_str = f"{r['delta_r2']:+.4f}"

        status = r['verdict']

        md.append(
            f"| {t_name} | {r['n_obs']:,} | {r['n_cells']} | {r['n_drugs']} | "
            f"{raw_mse_str} | {raw_r2_str} | {raw_r_str} | "
            f"{wt_mse_str} | {wt_r2_str} | {wt_r_str} | "
            f"{delta_mse_str} | {delta_pct_str} | {delta_r2_str} | {status} |"
        )

    # Breakdown section
    improved = summary_df[(summary_df['tissue'] != 'ALL') & (summary_df['verdict'] == 'Improved')]
    neutral = summary_df[(summary_df['tissue'] != 'ALL') & (summary_df['verdict'] == 'Minimal / Neutral')]
    degraded = summary_df[(summary_df['tissue'] != 'ALL') & (summary_df['verdict'] == 'Degraded')]

    md.append("\n## Summary of Tissue-Level Patterns\n")
    md.append(f"- **Improved Tissues ({len(improved)}/13)**: {', '.join(improved['tissue'].tolist()) if len(improved) else 'None'}")
    md.append(f"- **Neutral / Minimal Difference Tissues ({len(neutral)}/13)**: {', '.join(neutral['tissue'].tolist()) if len(neutral) else 'None'}")
    md.append(f"- **Degraded Tissues ({len(degraded)}/13)**: {', '.join(degraded['tissue'].tolist()) if len(degraded) else 'None'}")

    report_text = "\n".join(md)
    (output_dir / 'REPORT.md').write_text(report_text)
    return report_text


# ---------------------------------------------------------------------------
# Main Routine
# ---------------------------------------------------------------------------
def main():
    parser = argparse.ArgumentParser(description="13-Tissue Raw vs Weighted Suite")
    parser.add_argument('--output-dir', type=str, default='outputs/runs_13tissues_raw_vs_weighted',
                        help="Output directory name")
    parser.add_argument('--seeds', type=int, nargs='+', default=[42, 43, 44],
                        help="Random seeds (default: 42 43 44)")
    parser.add_argument('--batch-size', type=int, default=64, help="Batch size (default: 64)")
    parser.add_argument('--epochs', type=int, default=128, help="Max epochs (default: 128)")
    parser.add_argument('--patience', type=int, default=10, help="Patience (default: 10)")
    parser.add_argument('--lr', type=float, default=1e-4, help="Learning rate (default: 1e-4)")
    parser.add_argument('--weight-decay', type=float, default=1e-4, help="Weight decay (default: 1e-4)")
    parser.add_argument('--scheduler-factor', type=float, default=0.3, help="Scheduler factor (default: 0.3)")
    parser.add_argument('--scheduler-patience', type=int, default=3, help="Scheduler patience (default: 3)")
    parser.add_argument('--min-lr', type=float, default=1e-7, help="Minimum learning rate (default: 1e-7)")
    parser.add_argument('--manifest', type=str, default='data/cid_atom_split_manifest.csv',
                        help="Path to 13-tissue split manifest CSV")
    parser.add_argument('--features-json', type=str, default='data/features.json',
                        help="Path to features.json ordering")
    parser.add_argument('--raw-expression', type=str, default='data/ccle_exp_beforeROKU.csv',
                        help="Path to unweighted raw CCLE expression CSV")
    parser.add_argument('--weighted-expression', type=str, default='data/roku_hdm_scaled.csv',
                        help="Path to ROKU tissue-weighted expression CSV")
    parser.add_argument('--mutation', type=str, default='data/ccle_mut_beforeROKU.csv',
                        help="Path to CCLE mutation CSV")
    parser.add_argument('--device', type=str, default=None, help="Device (default: cuda if available)")
    args = parser.parse_args()

    def resolve_path(p_str):
        p = Path(p_str)
        return p if p.is_absolute() else ROOT_DIR / p

    device = torch.device(args.device if args.device else ('cuda' if torch.cuda.is_available() else 'cpu'))
    output_dir = resolve_path(args.output_dir)
    runs_dir = output_dir / 'runs'
    runs_dir.mkdir(parents=True, exist_ok=True)

    print("=" * 80)
    print("  13-TISSUE RAW vs. WEIGHTED MLP EVALUATION SUITE")
    print(f"  Device:       {device} ({torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU'})")
    print(f"  Output Dir:   {output_dir}")
    print(f"  Seeds:        {args.seeds}")
    print(f"  Epochs / Pat: {args.epochs} / {args.patience}")
    print(f"  Batch / LR:   {args.batch_size} / {args.lr}")
    print("=" * 80, flush=True)

    # 1. Load Split Manifest
    manifest_path = resolve_path(args.manifest)
    print(f"Loading split manifest: {manifest_path}...", flush=True)
    manifest = pd.read_csv(manifest_path)
    manifest['IC50'] = manifest['IC50'].astype(float)

    # Copy manifest into output dir for complete reproducibility
    manifest.to_csv(output_dir / 'split_manifest.csv', index=False)

    # 2. Load Feature Ordering
    ref_features_path = resolve_path(args.features_json)
    print(f"Loading feature ordering: {ref_features_path}...", flush=True)
    with open(ref_features_path) as f:
        order = json.load(f)

    cell_order = order['cell_order']
    drug_order = order['drug_order']
    genes = order['expression']

    # Ensure manifest indices match feature ordering
    cell_to_idx = {c: i for i, c in enumerate(cell_order)}
    drug_to_idx = {d: i for i, d in enumerate(drug_order)}
    manifest['cell_index'] = manifest['Cell Line Name'].map(cell_to_idx).astype(int)
    manifest['drug_index'] = manifest['Drug Name'].map(drug_to_idx).astype(int)

    # 3. Load Raw Expression, Weighted Expression, and Mutations
    raw_exp_path = resolve_path(args.raw_expression)
    wt_exp_path = resolve_path(args.weighted_expression)
    mut_path = resolve_path(args.mutation)

    print(f"Loading Raw Expression:      {raw_exp_path}...", flush=True)
    raw_df = pd.read_csv(raw_exp_path)
    raw_df = raw_df.set_index(raw_df.columns[1])
    print(f"Loading Weighted Expression: {wt_exp_path}...", flush=True)
    wt_df = pd.read_csv(wt_exp_path)
    wt_df = wt_df.set_index(wt_df.columns[1])
    print(f"Loading Mutations:           {mut_path}...", flush=True)
    mut_df = pd.read_csv(mut_path)
    mut_df = mut_df.set_index(mut_df.columns[1])

    raw_mat = raw_df.loc[cell_order, genes].to_numpy(np.float32)
    wt_mat = wt_df.loc[cell_order, genes].to_numpy(np.float32)
    mut_mat = mut_df.loc[cell_order, genes].to_numpy(np.float32)

    assert not np.isnan(raw_mat).any(), "NaNs detected in Raw Expression!"
    assert not np.isnan(wt_mat).any(), "NaNs detected in Weighted Expression!"
    assert not np.isnan(mut_mat).any(), "NaNs detected in Mutations!"

    x_raw = torch.from_numpy(np.concatenate([raw_mat, mut_mat], axis=1))
    x_weighted = torch.from_numpy(np.concatenate([wt_mat, mut_mat], axis=1))

    print(f"Constructed x_raw tensor:      {x_raw.shape}", flush=True)
    print(f"Constructed x_weighted tensor: {x_weighted.shape}", flush=True)

    # 4. Tokenize SMILES
    print("Tokenizing SMILES for 209 drugs...", flush=True)
    if str(ROOT_DIR) not in sys.path:
        sys.path.insert(0, str(ROOT_DIR))
    from src.data.dataset import Vocab
    vocab = Vocab()
    drug_smiles_map = manifest.drop_duplicates('Drug Name').set_index('Drug Name')['canonicalsmiles'].to_dict()

    tokens = torch.zeros(len(drug_order), 188, dtype=torch.long)
    for i, d in enumerate(drug_order):
        s = drug_smiles_map[d]
        raw_toks = encode_smiles(s, vocab, mode='atom_aware')
        ids = [vocab.start_index] + raw_toks[:186] + [vocab.end_index]
        tokens[i, :len(ids)] = torch.tensor(ids, dtype=torch.long)

    print(f"Constructed tokens tensor: {tokens.shape}", flush=True)

    # 5. Training Loop for 6 runs
    conditions = [
        ('raw', x_raw),
        ('weighted', x_weighted)
    ]

    predictions_dict = {'raw': {}, 'weighted': {}}

    for cond_name, x_mat in conditions:
        for seed in args.seeds:
            run_name = f"standard_{cond_name}_seed{seed}"
            test_preds_file = runs_dir / run_name / 'test_predictions.csv'

            # If already executed and valid, allow reuse
            if test_preds_file.is_file():
                print(f"\n[Found Existing Results] Loading {test_preds_file} for {run_name}...", flush=True)
                test_out = pd.read_csv(test_preds_file)
                predictions_dict[cond_name][seed] = test_out
                continue

            test_out, _ = train_single_run(
                run_name=run_name,
                condition=cond_name,
                x_tensor=x_mat,
                tokens_tensor=tokens,
                manifest_df=manifest,
                seed=seed,
                device=device,
                runs_dir=runs_dir,
                batch_size=args.batch_size,
                epochs=args.epochs,
                patience=args.patience,
                lr=args.lr,
                weight_decay=args.weight_decay,
                scheduler_patience=args.scheduler_patience,
                scheduler_factor=args.scheduler_factor,
                min_lr=args.min_lr
            )
            predictions_dict[cond_name][seed] = test_out

    # 6. Aggregation and Report Generation
    print("\nComputing per-tissue breakdowns across seeds...", flush=True)
    summary_df, per_seed_df = compute_cohort_breakdown(predictions_dict, manifest, output_dir)

    print("Generating REPORT.md...", flush=True)
    report_text = generate_markdown_report(summary_df, output_dir)
    print("\n" + report_text)
    print(f"\n[COMPLETE] All 6 runs and reports saved in: {output_dir}\n", flush=True)


if __name__ == '__main__':
    main()
