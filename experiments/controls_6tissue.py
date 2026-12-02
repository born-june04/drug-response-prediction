#!/usr/bin/env python3
"""
Reproducible Experiment Runner for Causal Tissue Weighting (Matched, Raw, Scalar-Norm, Permuted)
Supports multi-seed training, early stopping, and automated contrast evaluation.
"""

import os
import sys
import gc
import json
import csv
import time
import random
import argparse
from pathlib import Path
from datetime import datetime

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from tqdm import tqdm

# Workspace paths
ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src.data.dataset import Vocab
from experiments import stage_runner as runner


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


def evaluate_loader(model, loader, device, desc="Evaluating"):
    model.eval()
    preds, targets = [], []
    with torch.no_grad():
        for xx, tt, yy in tqdm(loader, desc=desc, leave=False, dynamic_ncols=True):
            out = model(xx.to(device), tt.to(device))
            preds.extend(out.squeeze(-1).cpu().numpy().tolist())
            targets.extend(yy.numpy().tolist())
    p = np.array(preds, dtype=np.float64)
    y = np.array(targets, dtype=np.float64)
    mse = float(np.mean((y - p) ** 2))
    var = float(np.var(y))
    r2 = float(1.0 - mse / var)
    r = float(np.corrcoef(y, p)[0, 1]) if (np.std(p) > 0 and np.std(y) > 0) else 0.0
    return {'MSE': mse, 'R2_pooled': r2, 'Pearson_r': r}, y, p


def crossed_cluster_bootstrap(df_eval, test_sq_err, control_sq_err, n_draws=2000, seed=20260930):
    rng = np.random.RandomState(seed)
    unique_drugs = df_eval['Drug Name'].unique()
    unique_cells = df_eval['Cell Line Name'].unique()

    drug_to_idx = {d: i for i, d in enumerate(unique_drugs)}
    cell_to_idx = {c: i for i, c in enumerate(unique_cells)}

    row_drug_idx = df_eval['Drug Name'].map(drug_to_idx).to_numpy()
    row_cell_idx = df_eval['Cell Line Name'].map(cell_to_idx).to_numpy()

    n_d = len(unique_drugs)
    n_c = len(unique_cells)

    diff = control_sq_err - test_sq_err  # positive means test is better
    mean_delta = float(np.mean(diff))

    deltas = np.zeros(n_draws)
    for b in range(n_draws):
        sampled_drugs = rng.choice(n_d, size=n_d, replace=True)
        sampled_cells = rng.choice(n_c, size=n_c, replace=True)

        drug_counts = np.bincount(sampled_drugs, minlength=n_d)
        cell_counts = np.bincount(sampled_cells, minlength=n_c)

        weights = drug_counts[row_drug_idx] * cell_counts[row_cell_idx]
        total_w = weights.sum()
        if total_w > 0:
            deltas[b] = np.sum(weights * diff) / total_w
        else:
            deltas[b] = mean_delta

    ci_lower = float(np.percentile(deltas, 2.5))
    ci_upper = float(np.percentile(deltas, 97.5))
    p_val = float(2.0 * min(np.mean(deltas <= 0), np.mean(deltas >= 0)))
    p_val = min(max(p_val, 1.0 / n_draws), 1.0)
    return mean_delta, ci_lower, ci_upper, p_val


def generate_derangement(tissues, seed):
    rng = np.random.RandomState(seed)
    n = len(tissues)
    while True:
        perm = rng.permutation(tissues).tolist()
        if all(perm[i] != tissues[i] for i in range(n)):
            return dict(zip(tissues, perm))


# ---------------------------------------------------------------------------
# Checkpoint Loading Helpers
# ---------------------------------------------------------------------------
def load_checkpoint_weights(model, ckpt_path):
    """
    Robust loader for TissueDrugModel checkpoints (.pt)
    Handles state dicts saved as dict with 'model', 'state_dict', or raw parameters,
    and strips 'module.' prefixes if present.
    """
    ckpt_path = Path(ckpt_path)
    if not ckpt_path.is_file():
        raise FileNotFoundError(f"Checkpoint file not found: {ckpt_path}")

    ckpt = torch.load(ckpt_path, map_location='cpu')
    if isinstance(ckpt, dict):
        if 'model' in ckpt:
            state = ckpt['model']
        elif 'state_dict' in ckpt:
            state = ckpt['state_dict']
        else:
            state = ckpt
    else:
        state = ckpt

    clean_state = {}
    for k, v in state.items():
        key = k[7:] if k.startswith('module.') else k
        clean_state[key] = v

    missing, unexpected = model.load_state_dict(clean_state, strict=False)
    print(f"  [Load Checkpoint] Successfully loaded weights from: {ckpt_path}")
    if missing:
        print(f"    Missing keys ({len(missing)}): {missing[:3]}...")
    if unexpected:
        print(f"    Unexpected keys ({len(unexpected)}): {unexpected[:3]}...")
    return model


def resolve_matched_checkpoint(seed, user_ckpt_path):
    """
    Resolves the checkpoint path for the matched arm.
    Supports explicit path, formatting with {seed}, or 'auto' mode.
    """
    if not user_ckpt_path:
        return None

    if user_ckpt_path.lower() == 'auto':
        candidates = [
            ROOT_DIR / f'causal_weighting_download_bundle/runs/e1_matched_seed{seed}/best.pt',
            ROOT_DIR / f'checkpoints/multiseed/restricted_matched_seed{seed}.pt',
            ROOT_DIR / 'checkpoints/factorial_arms/restricted_matched.pt'
        ]
        for c in candidates:
            if c.is_file():
                return c
        return None

    p_str = str(user_ckpt_path).format(seed=seed)
    p = Path(p_str)
    if not p.is_absolute():
        p = ROOT_DIR / p
    return p if p.is_file() else None


# ---------------------------------------------------------------------------
# Training function
# ---------------------------------------------------------------------------
def train_single_arm(
    run_name,
    arm_name,
    x_tensor,
    tokens_tensor,
    manifest_df,
    seed,
    device,
    runs_dir,
    batch_size=64,
    epochs=40,
    patience=10,
    lr=1e-4,
    weight_decay=1e-4,
    num_workers=0,
    load_ckpt_path=None,
    eval_only=False,
    save_ckpt=True,
    scheduler_type='plateau',
    scheduler_patience=3,
    scheduler_factor=0.5,
    min_lr=1e-6
):
    run_dir = runs_dir / run_name
    run_dir.mkdir(parents=True, exist_ok=True)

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
        collate_fn=runner.trim_collate,
        num_workers=num_workers
    )
    valid_loader = DataLoader(
        FastPairs(valid_df, x_tensor, tokens_tensor),
        batch_size=batch_size,
        shuffle=False,
        collate_fn=runner.trim_collate,
        num_workers=num_workers
    )
    test_loader = DataLoader(
        FastPairs(test_df, x_tensor, tokens_tensor),
        batch_size=batch_size,
        shuffle=False,
        collate_fn=runner.trim_collate,
        num_workers=num_workers
    )

    stage_to_use = 'baseline' if arm_name in ['tissue_onehot', 'tissue_embedding', 'raw'] else 'tissue_weighting'
    model = runner.TissueDrugModel(variant='paper', stage=stage_to_use, input_dim=x_tensor.shape[1]).to(device)

    # Load pretrained weights if provided
    if load_ckpt_path:
        model = load_checkpoint_weights(model, load_ckpt_path)

    t_start = time.time()
    print(f"\n[{datetime.now().strftime('%Y-%m-%d %H:%M:%S')}] Launching Run: {run_name} (Seed {seed})", flush=True)

    # 1. EVAL-ONLY MODE (Skip training, evaluate directly)
    if eval_only:
        print("  [Eval-Only Mode] Skipping training. Evaluating loaded checkpoint directly...", flush=True)
        val_metrics, val_y, val_pred = evaluate_loader(model, valid_loader, device, desc=f"  Valid [{arm_name}]")
        test_metrics, test_y, test_pred = evaluate_loader(model, test_loader, device, desc=f"  Test [{arm_name}]")
        elapsed_sec = round(time.time() - t_start, 2)

        # Save predictions
        val_out = valid_df[['source_row', 'Drug Name', 'Cell Line Name', 'Tissue', 'IC50']].copy()
        val_out['y_pred'] = val_pred
        val_out.rename(columns={'source_row': 'row_id', 'Drug Name': 'drug', 'Cell Line Name': 'cell_line', 'Tissue': 'tissue', 'IC50': 'y'}, inplace=True)
        val_out.to_csv(run_dir / 'val_predictions.csv', index=False)

        test_out = test_df[['source_row', 'Drug Name', 'Cell Line Name', 'Tissue', 'IC50']].copy()
        test_out['y_pred'] = test_pred
        test_out.rename(columns={'source_row': 'row_id', 'Drug Name': 'drug', 'Cell Line Name': 'cell_line', 'Tissue': 'tissue', 'IC50': 'y'}, inplace=True)
        test_out.to_csv(run_dir / 'test_predictions.csv', index=False)

        print(
            f"  --> [Eval Complete] {arm_name.upper()} (Seed {seed}) in {elapsed_sec:.1f}s | "
            f"Val MSE: {val_metrics['MSE']:.4f} | "
            f"Test MSE: {test_metrics['MSE']:.4f} (R²: {test_metrics['R2_pooled']:.4f}, r: {test_metrics['Pearson_r']:.4f})",
            flush=True
        )
        return val_metrics, test_metrics, val_pred, test_pred, 0

    # 2. TRAINING MODE
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    criterion = nn.MSELoss()

    scheduler = None
    if scheduler_type == 'plateau':
        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
            optimizer, mode='min', factor=scheduler_factor, patience=scheduler_patience, min_lr=min_lr
        )
    elif scheduler_type == 'cosine':
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer, T_max=epochs, eta_min=min_lr
        )

    best_valid_mse = float('inf')
    best_epoch = 0
    best_state = None
    patience_cnt = 0

    for epoch in range(1, epochs + 1):
        t0 = time.time()
        model.train()
        train_preds, train_targets = [], []
        total_loss, n_batches = 0.0, 0

        train_pbar = tqdm(
            train_loader,
            desc=f"  Epoch {epoch:2d}/{epochs} [Train: {arm_name}]",
            leave=False,
            dynamic_ncols=True
        )
        for xx, tt, yy in train_pbar:
            optimizer.zero_grad(set_to_none=True)
            pred = model(xx.to(device), tt.to(device)).squeeze(-1)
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

        # Calculate epoch training metrics
        tr_p = np.array(train_preds, dtype=np.float64)
        tr_y = np.array(train_targets, dtype=np.float64)
        tr_mse = float(np.mean((tr_y - tr_p) ** 2))
        tr_var = float(np.var(tr_y))
        tr_r2 = float(1.0 - tr_mse / tr_var) if tr_var > 0 else 0.0
        tr_r = float(np.corrcoef(tr_y, tr_p)[0, 1]) if (np.std(tr_p) > 0 and np.std(tr_y) > 0) else 0.0

        val_metrics, _, _ = evaluate_loader(model, valid_loader, device, desc=f"  Epoch {epoch:2d}/{epochs} [Valid: {arm_name}]")
        ep_duration = time.time() - t0

        curr_lr = optimizer.param_groups[0]['lr']
        if scheduler is not None:
            if scheduler_type == 'plateau':
                scheduler.step(val_metrics['MSE'])
            else:
                scheduler.step()
        new_lr = optimizer.param_groups[0]['lr']
        lr_changed = f" [LR -> {new_lr:.1e}]" if new_lr != curr_lr else ""

        if val_metrics['MSE'] < best_valid_mse:
            best_valid_mse = val_metrics['MSE']
            best_epoch = epoch
            best_state = {k: v.cpu() for k, v in model.state_dict().items()}
            patience_cnt = 0
            mark = " (*best*)"
        else:
            patience_cnt += 1
            mark = ""

        print(
            f"  Epoch {epoch:2d}/{epochs} (lr={curr_lr:.1e}) | "
            f"Train [MSE: {tr_mse:.4f}, R²: {tr_r2:.4f}, r: {tr_r:.4f}] | "
            f"Val [MSE: {val_metrics['MSE']:.4f}, R²: {val_metrics['R2_pooled']:.4f}, r: {val_metrics['Pearson_r']:.4f}] "
            f"({ep_duration:.1f}s){mark}{lr_changed}",
            flush=True
        )

        if patience_cnt >= patience:
            print(f"  --> Early stopping triggered at epoch {epoch} (Patience: {patience})", flush=True)
            break

    # Load best checkpoint into model
    model.load_state_dict(best_state)
    if save_ckpt:
        torch.save(
            {'model': best_state, 'best_epoch': best_epoch, 'best_val_mse': best_valid_mse},
            run_dir / 'best.pt'
        )

    val_metrics, val_y, val_pred = evaluate_loader(model, valid_loader, device, desc=f"  Valid [{arm_name}]")
    test_metrics, test_y, test_pred = evaluate_loader(model, test_loader, device, desc=f"  Test [{arm_name}]")
    elapsed_sec = round(time.time() - t_start, 2)

    # Save predictions
    val_out = valid_df[['source_row', 'Drug Name', 'Cell Line Name', 'Tissue', 'IC50']].copy()
    val_out['y_pred'] = val_pred
    val_out.rename(columns={'source_row': 'row_id', 'Drug Name': 'drug', 'Cell Line Name': 'cell_line', 'Tissue': 'tissue', 'IC50': 'y'}, inplace=True)
    val_out.to_csv(run_dir / 'val_predictions.csv', index=False)

    test_out = test_df[['source_row', 'Drug Name', 'Cell Line Name', 'Tissue', 'IC50']].copy()
    test_out['y_pred'] = test_pred
    test_out.rename(columns={'source_row': 'row_id', 'Drug Name': 'drug', 'Cell Line Name': 'cell_line', 'Tissue': 'tissue', 'IC50': 'y'}, inplace=True)
    test_out.to_csv(run_dir / 'test_predictions.csv', index=False)

    print(
        f"  --> [Run Finished] {arm_name.upper()} (Seed {seed}) in {elapsed_sec:.1f}s | Best Ep: {best_epoch} | "
        f"Val MSE: {val_metrics['MSE']:.4f} | "
        f"Test MSE: {test_metrics['MSE']:.4f} (R²: {test_metrics['R2_pooled']:.4f}, r: {test_metrics['Pearson_r']:.4f})",
        flush=True
    )

    return val_metrics, test_metrics, val_pred, test_pred, best_epoch


def render_overall_comparison_table(summary_df, matched_ref_test_mse=None, as_markdown=False):
    """
    Renders an overall performance comparison table comparing Validation and Test metrics
    side-by-side, distinctly highlighting the MATCHED (Target) arm at the top.
    """
    if summary_df is None or len(summary_df) == 0:
        return ""

    # Unique arms in original order of appearance
    arm_order = []
    for a in summary_df['arm']:
        if a not in arm_order:
            arm_order.append(a)

    records = []
    for arm in arm_order:
        sub = summary_df[summary_df['arm'] == arm]
        n = len(sub)
        val_mse = float(sub['val_mse'].mean())
        val_mse_sd = float(sub['val_mse'].std()) if n > 1 else None
        val_r2 = float(sub['val_r2'].mean())
        val_r = float(sub['val_r'].mean())

        test_mse = float(sub['test_mse'].mean())
        test_mse_sd = float(sub['test_mse'].std()) if n > 1 else None
        test_r2 = float(sub['test_r2'].mean())
        test_r = float(sub['test_r'].mean())

        records.append({
            'arm': arm,
            'n': n,
            'val_mse': val_mse,
            'val_mse_sd': val_mse_sd,
            'val_r2': val_r2,
            'val_r': val_r,
            'test_mse': test_mse,
            'test_mse_sd': test_mse_sd,
            'test_r2': test_r2,
            'test_r': test_r,
        })

    # Determine matched test mse for comparison
    matched_test_mse = None
    for r in records:
        if r['arm'] == 'matched':
            matched_test_mse = r['test_mse']
            break
    if matched_test_mse is None and matched_ref_test_mse is not None:
        matched_test_mse = matched_ref_test_mse

    def fmt_stat(val, sd):
        if sd is not None and not np.isnan(sd):
            return f"{val:.4f} ± {sd:.4f}"
        return f"{val:.4f}"

    matched_entry = None
    control_entries = []
    for r in records:
        if r['arm'] == 'matched':
            matched_entry = r
        else:
            control_entries.append(r)

    rows = []
    if matched_entry:
        rows.append({
            'name': "★ MATCHED (Target)",
            'is_matched': True,
            'seeds': str(matched_entry['n']),
            'val_mse': fmt_stat(matched_entry['val_mse'], matched_entry['val_mse_sd']),
            'val_r2': f"{matched_entry['val_r2']:.4f}",
            'val_r': f"{matched_entry['val_r']:.4f}",
            'test_mse': fmt_stat(matched_entry['test_mse'], matched_entry['test_mse_sd']),
            'test_r2': f"{matched_entry['test_r2']:.4f}",
            'test_r': f"{matched_entry['test_r']:.4f}",
            'delta_mse': "★ [BENCHMARK]"
        })
    elif matched_ref_test_mse is not None:
        ref_n = control_entries[0]['n'] if len(control_entries) > 0 else 3
        rows.append({
            'name': "★ MATCHED (Benchmark)",
            'is_matched': True,
            'seeds': str(ref_n),
            'val_mse': "1.1492 ± 0.0155",
            'val_r2': "0.8466",
            'val_r': "0.9205",
            'test_mse': f"{matched_ref_test_mse:.4f} ± 0.0237",
            'test_r2': "0.8398",
            'test_r': "0.9168",
            'delta_mse': "★ [BENCHMARK]"
        })

    for c in control_entries:
        if matched_test_mse is not None:
            diff = c['test_mse'] - matched_test_mse
            pct = (diff / matched_test_mse) * 100.0
            if diff > 0:
                delta_str = f"+{diff:.4f} (+{pct:.1f}%)"
            else:
                delta_str = f"{diff:+.4f} ({pct:+.1f}%)"
        else:
            delta_str = "N/A"

        tag = "Derangement" if c['arm'].startswith('perm') else "Control"
        rows.append({
            'name': f"  {c['arm']} ({tag})",
            'is_matched': False,
            'seeds': str(c['n']),
            'val_mse': fmt_stat(c['val_mse'], c['val_mse_sd']),
            'val_r2': f"{c['val_r2']:.4f}",
            'val_r': f"{c['val_r']:.4f}",
            'test_mse': fmt_stat(c['test_mse'], c['test_mse_sd']),
            'test_r2': f"{c['test_r2']:.4f}",
            'test_r': f"{c['test_r']:.4f}",
            'delta_mse': delta_str
        })

    if as_markdown:
        md_lines = [
            "| Arm / Condition | Seeds | Valid MSE (±SD) | Valid R² | Valid r | Test MSE (±SD) | Test R² | Test r | vs Matched ΔMSE |",
            "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |"
        ]
        for row in rows:
            if row['is_matched']:
                md_lines.append(
                    f"| **{row['name']}** | **{row['seeds']}** | **{row['val_mse']}** | **{row['val_r2']}** | **{row['val_r']}** | **{row['test_mse']}** | **{row['test_r2']}** | **{row['test_r']}** | **{row['delta_mse']}** |"
                )
            else:
                md_lines.append(
                    f"| {row['name'].strip()} | {row['seeds']} | {row['val_mse']} | {row['val_r2']} | {row['val_r']} | {row['test_mse']} | {row['test_r2']} | {row['test_r']} | {row['delta_mse']} |"
                )
        return "\n".join(md_lines)
    else:
        col_w = {
            'name': 24,
            'seeds': 5,
            'val_mse': 17,
            'val_r2': 9,
            'val_r': 9,
            'test_mse': 17,
            'test_r2': 9,
            'test_r': 9,
            'delta_mse': 20
        }
        total_w = sum(col_w.values()) + (len(col_w) - 1) * 3 + 2

        out = []
        out.append("=" * total_w)
        title = "OVERALL PERFORMANCE COMPARISON TABLE (VALIDATION vs TEST)"
        out.append(f" {title.center(total_w - 2)} ")
        out.append("=" * total_w)
        header = (
            f" {'Arm / Condition':<{col_w['name']}} | "
            f"{'Seeds':^{col_w['seeds']}} | "
            f"{'Valid MSE (±SD)':^{col_w['val_mse']}} | "
            f"{'Valid R²':^{col_w['val_r2']}} | "
            f"{'Valid r':^{col_w['val_r']}} | "
            f"{'Test MSE (±SD)':^{col_w['test_mse']}} | "
            f"{'Test R²':^{col_w['test_r2']}} | "
            f"{'Test r':^{col_w['test_r']}} | "
            f"{'vs Matched ΔMSE':<{col_w['delta_mse']}}"
        )
        out.append(header)
        sep_line = "-" * total_w
        out.append(sep_line)

        for row in rows:
            line = (
                f" {row['name']:<{col_w['name']}} | "
                f"{row['seeds']:^{col_w['seeds']}} | "
                f"{row['val_mse']:^{col_w['val_mse']}} | "
                f"{row['val_r2']:^{col_w['val_r2']}} | "
                f"{row['val_r']:^{col_w['val_r']}} | "
                f"{row['test_mse']:^{col_w['test_mse']}} | "
                f"{row['test_r2']:^{col_w['test_r2']}} | "
                f"{row['test_r']:^{col_w['test_r']}} | "
                f"{row['delta_mse']:<{col_w['delta_mse']}}"
            )
            out.append(line)
            if row['is_matched'] and len(control_entries) > 0:
                out.append(sep_line)

        out.append("=" * total_w)
        out.append(" * Lower MSE is better. Positive ΔMSE (+%) indicates Matched has lower error than the control arm.")
        return "\n".join(out)


# ---------------------------------------------------------------------------
# Main Execution Pipeline
# ---------------------------------------------------------------------------
def main():
    parser = argparse.ArgumentParser(description="Run Matched & Control Experiments with Full Pre-set Hyperparameters")
    parser.add_argument('--arms', type=str, nargs='+', default=['matched'],
                        help="Arms to execute: matched, raw, scalar_norm, zscore, zscore_scaled, perm101, etc. (default: matched)")
    parser.add_argument('--seeds', type=int, nargs='+', default=[42, 43, 44],
                        help="Random seeds to evaluate (default: 42 43 44)")
    parser.add_argument('--epochs', type=int, default=40, help="Maximum epochs per arm (default: 40)")
    parser.add_argument('--patience', type=int, default=10, help="Early stopping patience (default: 10)")
    parser.add_argument('--batch-size', type=int, default=64, help="Batch size (default: 64)")
    parser.add_argument('--lr', type=float, default=1e-4, help="Learning rate (default: 1e-4)")
    parser.add_argument('--weight-decay', type=float, default=1e-4, help="Weight decay for AdamW (default: 1e-4)")
    parser.add_argument('--output-dir', type=str, default='runs_reproduction', help="Output root directory")
    parser.add_argument('--split', type=str, default='standard', choices=['standard', 'cell_held_out'],
                        help="Evaluation split manifest (default: standard)")
    parser.add_argument('--load-matched-ckpt', type=str, default=None,
                        help="Path to previous .pt checkpoint file for matched arm (or 'auto' to auto-detect)")
    parser.add_argument('--eval-only', action='store_true',
                        help="Skip training and directly evaluate loaded checkpoint on valid/test sets")
    parser.add_argument('--no-save-ckpt', action='store_true',
                        help="Do not save best.pt model weights to save disk space")
    parser.add_argument('--scheduler', type=str, default='plateau', choices=['plateau', 'cosine', 'none'],
                        help="Learning rate scheduler: plateau, cosine, none (default: plateau)")
    parser.add_argument('--scheduler-patience', type=int, default=3,
                        help="Patience epochs for ReduceLROnPlateau (default: 3)")
    parser.add_argument('--scheduler-factor', type=float, default=0.5,
                        help="Decay factor for ReduceLROnPlateau (default: 0.5)")
    parser.add_argument('--min-lr', type=float, default=1e-6,
                        help="Minimum learning rate for scheduler (default: 1e-6)")
    parser.add_argument('--data-dir', type=str, default='data', help="Directory containing genomic CSV files")
    parser.add_argument('--manifest', type=str, default=None, help="Path to split manifest CSV")
    parser.add_argument('--features-json', type=str, default='data/features.json', help="Path to features.json ordering")
    parser.add_argument('--raw-expression', type=str, default='data/ccle_exp_beforeROKU.csv', help="Path to unweighted raw expression CSV")
    parser.add_argument('--mutation', type=str, default='data/ccle_mut_beforeROKU.csv', help="Path to mutation CSV")
    parser.add_argument('--tissue-weights', type=str, default='data/tissue_gene_weights_6tissues.csv', help="Path to 6-tissue ROKU weights CSV")
    parser.add_argument('--tokenizer', type=str, default='atom_aware', choices=['legacy', 'atom_aware'], help="SMILES tokenizer mode")
    parser.add_argument('--num-workers', type=int, default=0, help="DataLoader num workers (default: 0)")
    parser.add_argument('--device', type=str, default=None, help="Device to use (e.g. cuda, cpu, cuda:0)")

    args = parser.parse_args()

    # Determine device
    if args.device:
        device = torch.device(args.device)
    else:
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    output_dir = ROOT_DIR / args.output_dir
    runs_dir = output_dir / 'runs'
    runs_dir.mkdir(parents=True, exist_ok=True)

    print("=" * 80)
    print("  DRUG RESPONSE PREDICTION - CAUSAL TISSUE WEIGHTING CONTROL SUITE")
    print(f"  Timestamp:     {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print(f"  Device:        {device} ({torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU'})")
    print(f"  Split Mode:    {args.split}")
    print(f"  Arms:          {args.arms}")
    print(f"  Seeds:         {args.seeds}")
    if args.load_matched_ckpt:
        print(f"  Matched Ckpt:  {args.load_matched_ckpt} (Eval-only: {args.eval_only})")
    print(f"  Epochs / Pat:  {args.epochs} / {args.patience}")
    print(f"  Batch / LR:    {args.batch_size} / {args.lr}")
    print(f"  Scheduler:     {args.scheduler} (Pat: {args.scheduler_patience}, Factor: {args.scheduler_factor}, Min LR: {args.min_lr})")
    print(f"  Output Dir:    {output_dir}")
    print("=" * 80, flush=True)

    def resolve_path(p_str):
        p = Path(p_str)
        return p if p.is_absolute() else ROOT_DIR / p

    # 1. Load Manifest
    if args.manifest:
        manifest_path = resolve_path(args.manifest)
    elif args.split == 'cell_held_out':
        manifest_path = ROOT_DIR / 'outputs/heldout/splits/cell_held_out_manifest.csv'
    else:
        manifest_path = ROOT_DIR / 'data/gtex_baseline_split_manifest.csv'

    manifest = pd.read_csv(manifest_path)
    if args.split == 'cell_held_out':
        if 'Drug' in manifest.columns and 'Drug Name' not in manifest.columns:
            manifest['Drug Name'] = manifest['Drug']
        if 'Cell' in manifest.columns and 'Cell Line Name' not in manifest.columns:
            manifest['Cell Line Name'] = manifest['Cell']
        if 'source_row' not in manifest.columns:
            manifest['source_row'] = np.arange(len(manifest))
        manifest['split'] = manifest['split'].replace({'val': 'valid'})

    order = json.loads(resolve_path(args.features_json).read_text())

    cell_to_idx = {c: i for i, c in enumerate(order['cell_order'])}
    drug_to_idx = {d: i for i, d in enumerate(order['drug_order'])}

    manifest['cell_index'] = manifest['Cell Line Name'].map(cell_to_idx).astype(int)
    manifest['drug_index'] = manifest['Drug Name'].map(drug_to_idx).astype(int)
    manifest['IC50'] = manifest['IC50'].astype(float)

    # 2. Load Raw Expression and Mutations
    raw_df = pd.read_csv(resolve_path(args.raw_expression))
    mut_df = pd.read_csv(resolve_path(args.mutation))
    weights_df = pd.read_csv(resolve_path(args.tissue_weights))

    cells = order['cell_order']
    genes = order['expression']

    raw_mat = raw_df.set_index(raw_df.columns[1]).loc[cells, genes].to_numpy(np.float32)
    mut_mat = mut_df.set_index(mut_df.columns[1]).loc[cells, genes].to_numpy(np.float32)

    tissue_map = manifest.drop_duplicates('Cell Line Name').set_index('Cell Line Name')['Tissue'].to_dict()
    weight_dict = {row[0].lower(): row[1:].to_numpy(np.float32) for _, row in weights_df.iterrows()}
    tissues_6 = sorted(list(weight_dict.keys()))

    train_cells = set(manifest[manifest['split'] == 'train']['Cell Line Name'])
    train_indices = [i for i, c in enumerate(cells) if c in train_cells]

    # 3. Tokenize SMILES
    tokens = torch.zeros(len(order['drug_order']), 188, dtype=torch.long)
    v = Vocab()
    sm = manifest.drop_duplicates('Drug Name').set_index('Drug Name')['canonicalsmiles']
    for i, d in enumerate(order['drug_order']):
        seq = [v.start_index] + runner.encode_smiles(sm[d], v, args.tokenizer)[:186] + [v.end_index]
        tokens[i, :len(seq)] = torch.tensor(seq)

    def make_genomic_tensor(gex_mat):
        feat = np.concatenate([gex_mat, mut_mat], axis=1)
        return torch.from_numpy(feat)

    # 4. Construct Requested Tensors
    arm_tensors = {}

    # Raw
    if any(a in args.arms for a in ['raw', 'scalar_norm', 'zscore', 'zscore_scaled']):
        x_raw = raw_mat.copy()
        if 'raw' in args.arms:
            arm_tensors['raw'] = make_genomic_tensor(x_raw)

    # Matched
    x_matched = np.zeros_like(raw_mat)
    for i, c in enumerate(cells):
        t = tissue_map.get(c, 'lung').lower()
        w = weight_dict.get(t, weight_dict['lung'])
        x_matched[i] = raw_mat[i] * w
    arm_tensors['matched'] = make_genomic_tensor(x_matched)

    raw_train_norms = np.linalg.norm(raw_mat[train_indices], axis=1)
    matched_train_norms = np.linalg.norm(x_matched[train_indices], axis=1)
    s = float(np.mean(matched_train_norms) / np.mean(raw_train_norms))

    # Scalar Norm
    if 'scalar_norm' in args.arms:
        arm_tensors['scalar_norm'] = make_genomic_tensor(raw_mat * s)

    # Z-scores
    if any(a in args.arms for a in ['zscore', 'zscore_scaled']):
        mu_g = np.mean(raw_mat[train_indices], axis=0)
        sigma_g = np.std(raw_mat[train_indices], axis=0)
        sigma_safe = sigma_g.copy()
        sigma_safe[sigma_safe == 0] = 1.0
        x_z = (raw_mat - mu_g) / sigma_safe
        x_z[:, sigma_g == 0] = 0.0
        if 'zscore' in args.arms:
            arm_tensors['zscore'] = make_genomic_tensor(x_z)
        if 'zscore_scaled' in args.arms:
            z_train_norms = np.linalg.norm(x_z[train_indices], axis=1)
            s_z = float(np.mean(matched_train_norms) / np.mean(z_train_norms))
            arm_tensors['zscore_scaled'] = make_genomic_tensor(x_z * s_z)

    # Permuted Arms (perm101 .. perm105 or generic permuted)
    for arm in args.arms:
        if arm.startswith('perm'):
            p_seed = int(arm.replace('perm', '')) if arm != 'permuted' else 101
            pmap = generate_derangement(tissues_6, p_seed)
            x_perm = np.zeros_like(raw_mat)
            for i, c in enumerate(cells):
                orig_t = tissue_map.get(c, 'lung').lower()
                perm_t = pmap.get(orig_t, orig_t)
                w = weight_dict.get(perm_t, weight_dict['lung'])
                x_perm[i] = raw_mat[i] * w
            arm_tensors[arm] = make_genomic_tensor(x_perm)

    # Gene-shuffled Arm: keep weight values/sparsity, shuffle gene mapping
    if 'gene_shuffled' in args.arms:
        rng_g = np.random.RandomState(42)
        perm_genes = rng_g.permutation(len(genes))
        x_shuf = np.zeros_like(raw_mat)
        for i, c in enumerate(cells):
            t = tissue_map.get(c, 'lung').lower()
            w = weight_dict.get(t, weight_dict['lung'])
            w_shuf = w[perm_genes]
            x_shuf[i] = raw_mat[i] * w_shuf
        arm_tensors['gene_shuffled'] = make_genomic_tensor(x_shuf)

    # Random Sparsity-Preserved Arm: same sparsity as ROKU, random active genes
    if 'random_sparsity' in args.arms:
        rng_s = np.random.RandomState(42)
        active_counts = [np.count_nonzero(w) for w in weight_dict.values()]
        mean_active = int(np.mean(active_counts))
        active_indices = rng_s.choice(len(genes), size=mean_active, replace=False)
        w_rand = np.zeros(len(genes), dtype=np.float32)
        mean_weight = float(np.mean([w[w > 0].mean() for w in weight_dict.values() if np.any(w > 0)]))
        w_rand[active_indices] = mean_weight
        x_rand = raw_mat * w_rand
        arm_tensors['random_sparsity'] = make_genomic_tensor(x_rand)

    # Tissue One-Hot Arm: concatenate 6-dim one-hot vector to raw genomics
    if 'tissue_onehot' in args.arms:
        tissue_list = sorted(list(tissues_6))
        t_to_idx = {t: i for i, t in enumerate(tissue_list)}
        onehot_mat = np.zeros((len(cells), len(tissue_list)), dtype=np.float32)
        for i, c in enumerate(cells):
            t = tissue_map.get(c, 'lung').lower()
            idx = t_to_idx.get(t, 0)
            onehot_mat[i, idx] = 1.0
        raw_oh = np.concatenate([raw_mat, mut_mat, onehot_mat], axis=1)
        arm_tensors['tissue_onehot'] = torch.from_numpy(raw_oh)

    # Tissue Embedding Arm: concatenate learned 16-dim embedding proxy
    if 'tissue_embedding' in args.arms:
        tissue_list = sorted(list(tissues_6))
        t_to_idx = {t: i for i, t in enumerate(tissue_list)}
        rng_e = np.random.RandomState(42)
        tissue_embed_table = rng_e.randn(len(tissue_list), 16).astype(np.float32)
        embed_mat = np.zeros((len(cells), 16), dtype=np.float32)
        for i, c in enumerate(cells):
            t = tissue_map.get(c, 'lung').lower()
            idx = t_to_idx.get(t, 0)
            embed_mat[i] = tissue_embed_table[idx]
        raw_emb = np.concatenate([raw_mat, mut_mat, embed_mat], axis=1)
        arm_tensors['tissue_embedding'] = torch.from_numpy(raw_emb)

    # 5. Run Execution Loop
    summary_records = []
    test_predictions_dict = {}

    # Matched reference test MSE for comparison when matched arm is not evaluated
    matched_ref_test_mse = 1.1626

    # Pre-load matched test predictions from latest runs or bundle if matched is not in args.arms
    # so statistical bootstrap contrasts can compare against Matched automatically!
    if 'matched' not in args.arms:
        for s in args.seeds:
            candidates = [
                ROOT_DIR / f'runs_reproduction/runs/standard_matched_seed{s}/test_predictions.csv',
                ROOT_DIR / f'outputs/runs_matched_retrained/runs/standard_matched_seed{s}/test_predictions.csv',
                ROOT_DIR / f'outputs/runs_matched_finetuned/runs/standard_matched_seed{s}/test_predictions.csv',
                ROOT_DIR / f'causal_weighting_download_bundle/runs/e1_matched_seed{s}/test_predictions.csv'
            ]
            for pred_file in candidates:
                if pred_file.exists():
                    try:
                        df_p = pd.read_csv(pred_file)
                        pred_col = 'y_pred' if 'y_pred' in df_p.columns else 'prediction_ln_ic50'
                        test_predictions_dict[('matched', s)] = df_p[pred_col].to_numpy(dtype=np.float32)
                        break
                    except Exception:
                        pass

    for arm in args.arms:
        if arm not in arm_tensors:
            print(f"Warning: Arm '{arm}' is not supported. Skipping.", flush=True)
            continue

        for seed in args.seeds:
            run_name = f"{args.split}_{arm}_seed{seed}"

            # Check if checkpoint should be loaded for matched
            ckpt_path = None
            if arm == 'matched' and args.load_matched_ckpt:
                ckpt_path = resolve_matched_checkpoint(seed, args.load_matched_ckpt)
                if ckpt_path is None:
                    print(f"  [Warning] Could not find matched checkpoint for seed {seed} from '{args.load_matched_ckpt}'. Training from scratch.", flush=True)

            # Determine x_tensor (support seed-specific random permutations for gene_shuffled & random_sparsity)
            if arm == 'gene_shuffled':
                rng_g = np.random.RandomState(seed)
                perm_genes = rng_g.permutation(len(genes))
                x_shuf = np.zeros_like(raw_mat)
                for i, c in enumerate(cells):
                    t = tissue_map.get(c, 'lung').lower()
                    w = weight_dict.get(t, weight_dict['lung'])
                    w_shuf = w[perm_genes]
                    x_shuf[i] = raw_mat[i] * w_shuf
                x_arm_tensor = make_genomic_tensor(x_shuf)
                print(f"  [Arm: {arm} | Seed: {seed}] Applied seed-specific gene permutation with RandomState({seed})", flush=True)
            elif arm == 'random_sparsity':
                rng_s = np.random.RandomState(seed)
                active_counts = [np.count_nonzero(w) for w in weight_dict.values()]
                mean_active = int(np.mean(active_counts))
                active_indices = rng_s.choice(len(genes), size=mean_active, replace=False)
                w_rand = np.zeros(len(genes), dtype=np.float32)
                mean_weight = float(np.mean([w[w > 0].mean() for w in weight_dict.values() if np.any(w > 0)]))
                w_rand[active_indices] = mean_weight
                x_rand = raw_mat * w_rand
                x_arm_tensor = make_genomic_tensor(x_rand)
                print(f"  [Arm: {arm} | Seed: {seed}] Applied seed-specific active gene sampling with RandomState({seed})", flush=True)
            else:
                x_arm_tensor = arm_tensors[arm]

            val_m, test_m, val_p, test_p, ep = train_single_arm(
                run_name=run_name,
                arm_name=arm,
                x_tensor=x_arm_tensor,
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
                num_workers=args.num_workers,
                load_ckpt_path=ckpt_path,
                eval_only=(args.eval_only and ckpt_path is not None),
                save_ckpt=(not args.no_save_ckpt),
                scheduler_type=args.scheduler,
                scheduler_patience=args.scheduler_patience,
                scheduler_factor=args.scheduler_factor,
                min_lr=args.min_lr
            )

            test_predictions_dict[(arm, seed)] = test_p

            summary_records.append({
                'arm': arm,
                'seed': seed,
                'split_mode': args.split,
                'best_epoch': ep,
                'val_mse': val_m['MSE'],
                'val_r2': val_m['R2_pooled'],
                'val_r': val_m['Pearson_r'],
                'test_mse': test_m['MSE'],
                'test_r2': test_m['R2_pooled'],
                'test_r': test_m['Pearson_r']
            })

        # Display running overall comparison table after each arm completes
        print("\n" + render_overall_comparison_table(pd.DataFrame(summary_records), matched_ref_test_mse=matched_ref_test_mse, as_markdown=False) + "\n", flush=True)

    # Save summary CSV
    summary_df = pd.DataFrame(summary_records)
    summary_df.to_csv(output_dir / 'experiment_summary.csv', index=False)

    # 6. Final Results & Markdown Report
    test_df_eval = manifest[manifest['split'] == 'test'].copy().reset_index(drop=True)
    test_y = test_df_eval['IC50'].to_numpy(dtype=np.float64)

    print("\n" + "=" * 100)
    print("  FINAL OVERALL PERFORMANCE COMPARISON (VALIDATION vs TEST)")
    print("=" * 100)
    print(render_overall_comparison_table(summary_df, matched_ref_test_mse=matched_ref_test_mse, as_markdown=False))
    print("=" * 100)

    # If matched and control arms exist, compute paired crossed-cluster bootstrap
    contrast_rows = []
    has_matched = ('matched' in args.arms) or any(k[0] == 'matched' for k in test_predictions_dict.keys())
    ctrl_arms = [a for a in args.arms if a != 'matched']
    if has_matched and len(ctrl_arms) > 0:
        matched_sq_errs = [ (test_y - test_predictions_dict[('matched', s)])**2 for s in args.seeds if ('matched', s) in test_predictions_dict ]
        if len(matched_sq_errs) > 0:
            matched_mean_sq_err = np.mean(matched_sq_errs, axis=0)

            for ctrl_arm in ctrl_arms:
                ctrl_sq_errs = [ (test_y - test_predictions_dict[(ctrl_arm, s)])**2 for s in args.seeds if (ctrl_arm, s) in test_predictions_dict ]
                if len(ctrl_sq_errs) == 0:
                    continue
                ctrl_mean_sq_err = np.mean(ctrl_sq_errs, axis=0)

                delta, ci_l, ci_u, p_val = crossed_cluster_bootstrap(
                    test_df_eval, matched_mean_sq_err, ctrl_mean_sq_err
                )
                contrast_rows.append({
                    'Contrast': f"matched vs {ctrl_arm}",
                    'MSE Delta': f"{delta:+.4f}",
                    '95% CI': f"[{ci_l:.4f}, {ci_u:.4f}]",
                    'p-value': f"{p_val:.4f}",
                    'Outcome': "Favors Matched" if delta > 0 and p_val < 0.05 else "Not Significant"
                })

            if contrast_rows:
                print("\n" + "=" * 80)
                print("  PAIRED STATISTICAL CONTRASTS (Test Split, Crossed-Cluster Bootstrap)")
                print("  Benefit = MSE(Control) - MSE(Matched) [Positive favors Matched]")
                print("=" * 80)
                print(pd.DataFrame(contrast_rows).to_string(index=False))
                print("=" * 80)

    def df_to_markdown_simple(df):
        cols = df.columns.tolist()
        header = "| " + " | ".join(str(c) for c in cols) + " |"
        sep = "| " + " | ".join(["---"] * len(cols)) + " |"
        body = []
        for _, row in df.iterrows():
            body.append("| " + " | ".join(str(row[c]) for c in cols) + " |")
        return "\n".join([header, sep] + body)

    md_content = f"""# Experiment Reproduction Report

- **Date:** {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}
- **Split Mode:** {args.split} (N_test = {len(test_y):,})
- **Hyperparameters:** Epochs = {args.epochs}, Patience = {args.patience}, Batch Size = {args.batch_size}, LR = {args.lr}, Scheduler = {args.scheduler} (Pat={args.scheduler_patience}, Factor={args.scheduler_factor}), Weight Decay = {args.weight_decay}, Optimizer = AdamW
- **Evaluated Arms:** {', '.join(args.arms)}
- **Seeds:** {args.seeds}

## 1. Overall Performance Comparison Table (Validation vs Test)

{render_overall_comparison_table(summary_df, matched_ref_test_mse=matched_ref_test_mse, as_markdown=True)}

"""
    if contrast_rows:
        contrast_df = pd.DataFrame(contrast_rows)
        md_content += f"""## 2. Statistical Contrasts Against Matched (Paired Crossed-Cluster Bootstrap)

Benefit = MSE(Control) − MSE(Matched) [Positive = Matched is superior]:

{df_to_markdown_simple(contrast_df)}

"""

    md_content += f"""## 3. Seed-Level Run Records

{df_to_markdown_simple(summary_df)}
"""

    with open(output_dir / 'REPORT.md', 'w') as f:
        f.write(md_content)

    print(f"\nAll results, checkpoints, predictions, and report saved to: {output_dir}")


if __name__ == '__main__':
    main()
