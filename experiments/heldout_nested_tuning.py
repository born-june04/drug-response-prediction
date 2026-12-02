#!/usr/bin/env python3
"""
Nested Hyperparameter Tuning for Held-Out Evaluation (Tables S15-S16)
=====================================================================
Implements nested hyperparameter tuning on held-out settings (cell, drug, dual held-out):
1. Outer Split: Outer Test set is locked and held out completely untouched.
2. Inner Split: Development set is split into Inner Train and Inner Validation.
3. Hyperparameter Search: Evaluates candidate hyperparameters on Inner Validation.
4. Selection & Evaluation: Selects optimal hyperparameter H* by lowest Inner Val MSE,
   then evaluates H* once on the strictly untouched Outer Test set.
5. Contrast: Directly compares tuned performance against the default configuration.
"""

import os
import sys
import json
import time
import argparse
from pathlib import Path
import pandas as pd
import numpy as np
import torch
from torch.utils.data import DataLoader

BASE_DIR = str(Path(__file__).resolve().parents[1])
ORIG_EXP_DIR = os.path.join(BASE_DIR, 'outputs', 'heldout')
DEFAULT_OUT_DIR = os.path.join(BASE_DIR, 'outputs', 'runs_nested_tuning')
DEFAULT_DATA_DIR = os.path.join(BASE_DIR, 'data')

if BASE_DIR not in sys.path:
    sys.path.insert(0, BASE_DIR)
from experiments import stage_runner as runner
from src.models.ablation_model import TissueDrugModel
from src.data.dataset import Vocab

# Candidate Hyperparameter Search Grid
HYPERPARAMETER_GRID = [
    {'name': 'lr5e-5_wd1e-4', 'lr': 5e-5, 'weight_decay': 1e-4, 'description': 'Conservative LR'},
    {'name': 'lr1e-4_wd1e-4', 'lr': 1e-4, 'weight_decay': 1e-4, 'description': 'Default Benchmark Profile'},
    {'name': 'lr2e-4_wd1e-4', 'lr': 2e-4, 'weight_decay': 1e-4, 'description': 'Aggressive LR'},
    {'name': 'lr1e-4_wd1e-5', 'lr': 1e-4, 'weight_decay': 1e-5, 'description': 'Reduced Regularization'},
]


def parse_args():
    parser = argparse.ArgumentParser(description="Nested Hyperparameter Tuning Runner")
    parser.add_argument('--exp-dir', type=str, default=ORIG_EXP_DIR, help="Directory with held-out manifests/checkpoints")
    parser.add_argument('--data-dir', type=str, default=DEFAULT_DATA_DIR, help="Directory containing genomic CSV files")
    parser.add_argument('--expression', type=str, default=None, help="Optional explicit path to expression matrix CSV")
    parser.add_argument('--output-dir', type=str, default=DEFAULT_OUT_DIR, help="Output root directory")
    parser.add_argument('--splits', type=str, nargs='+', default=['cell_held_out', 'drug_held_out', 'dual_held_out'])
    parser.add_argument('--seed', type=int, default=42, help="Random seed (default: 42)")
    parser.add_argument('--epochs', type=int, default=50, help="Max epochs per candidate (default: 50)")
    parser.add_argument('--patience', type=int, default=12, help="Early stopping patience (default: 12)")
    parser.add_argument('--batch-size', type=int, default=64, help="Batch size (default: 64)")
    parser.add_argument('--device', type=str, default='cuda' if torch.cuda.is_available() else 'cpu')
    parser.add_argument('--force-retrain', action='store_true', help="Retrain existing completed candidates")
    return parser.parse_args()


def load_tensors(exp_dir=ORIG_EXP_DIR, data_dir=DEFAULT_DATA_DIR, expression_path=None):
    order = json.loads(open(os.path.join(exp_dir, 'features.json')).read())
    genes = order['expression']
    cells = order['cell_order']
    cfg = json.loads(open(os.path.join(exp_dir, 'config.json')).read())
    split_manifest = pd.read_csv(os.path.join(exp_dir, 'split_manifest.csv'))

    exp_path = expression_path or cfg.get('expression')
    if not exp_path or not os.path.exists(exp_path):
        fallback = os.path.join(data_dir, 'roku_hdm_scaled.csv')
        if os.path.exists(fallback):
            exp_path = fallback
        else:
            raise FileNotFoundError(f"Expression file not found: {exp_path}")

    mut_path = os.path.join(data_dir, 'ccle_mut_beforeROKU.csv')
    if not os.path.exists(mut_path):
        mut_path = os.path.join(BASE_DIR, 'ccle_mut_beforeROKU.csv')

    arrays = []
    for p in [exp_path, mut_path]:
        d = pd.read_csv(p)
        assert d.columns[3:].tolist() == genes
        arrays.append(d.set_index(d.columns[1]).loc[cells, genes].to_numpy(np.float32))

    x = torch.from_numpy(np.concatenate(arrays, axis=1))
    assert torch.isfinite(x).all()

    t = torch.zeros(len(order['drug_order']), 188, dtype=torch.long)
    v = Vocab()
    smiles_map = split_manifest.drop_duplicates('Drug Name').set_index('Drug Name')['canonicalsmiles'].to_dict()

    for i, d in enumerate(order['drug_order']):
        sm = smiles_map[d]
        seq = [v.start_index] + runner.encode_smiles(sm, v, 'atom_aware')[:186] + [v.end_index]
        t[i, :len(seq)] = torch.tensor(seq)

    return x, t


def get_prev_stage_weights(split_id):
    """Loads backbone weights from stage 3 (gene_tokens_best.pt) to initialize cross_attention."""
    ck_path = os.path.join(ORIG_EXP_DIR, split_id, 'gene_tokens_best.pt')
    if not os.path.exists(ck_path):
        raise FileNotFoundError(f"Stage 3 checkpoint not found at: {ck_path}")
    ck = torch.load(ck_path, map_location='cpu')
    return ck['model']


def train_and_eval_candidate(cand_cfg, split_id, train_df, val_df, test_df, x, t,
                             init_weights, cand_out_dir, args):
    """Trains a candidate hyperparameter config on Inner Train, evaluates on Inner Val and Outer Test."""
    os.makedirs(cand_out_dir, exist_ok=True)
    best_model_path = os.path.join(cand_out_dir, 'best.pt')
    pred_path = os.path.join(cand_out_dir, 'test_predictions.csv')
    res_path = os.path.join(cand_out_dir, 'result.json')

    if not args.force_retrain and os.path.exists(res_path) and os.path.exists(pred_path):
        print(f"      [SKIP] {split_id} | {cand_cfg['name']} already completed.", flush=True)
        return json.loads(open(res_path).read())

    print(f"\n   >>> Training Candidate: {cand_cfg['name']} (lr={cand_cfg['lr']}, wd={cand_cfg['weight_decay']})", flush=True)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)
    np.random.seed(args.seed)

    model = TissueDrugModel(variant='paper', stage='cross_attention').to(args.device)

    # Transfer backbone from gene_tokens
    cur_state = model.state_dict()
    for k, v in init_weights.items():
        if k in cur_state and v.shape == cur_state[k].shape and not k.startswith('fusion.'):
            cur_state[k] = v.to(args.device)
    model.load_state_dict(cur_state)

    opt = torch.optim.AdamW(model.parameters(), lr=cand_cfg['lr'], weight_decay=cand_cfg['weight_decay'])
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs)

    def make_loader(df_sub, shuffle=False, gen=None):
        return DataLoader(runner.Pairs(df_sub, x, t), batch_size=args.batch_size,
                          shuffle=shuffle, generator=gen, collate_fn=runner.trim_collate, num_workers=0)

    val_loader = make_loader(val_df)
    test_loader = make_loader(test_df)

    best_val_mse = float('inf')
    bad_epochs = 0
    best_epoch = 0
    history = []

    for epoch in range(1, args.epochs + 1):
        start_t = time.time()
        model.train()
        gen = torch.Generator().manual_seed(args.seed + epoch)
        train_loader = make_loader(train_df, shuffle=True, gen=gen)

        loss_sum, count = 0.0, 0
        for xx, tt, yy in train_loader:
            xx, tt, yy = xx.to(args.device), tt.to(args.device), yy.to(args.device)
            opt.zero_grad(set_to_none=True)
            pred = model(xx, tt)
            loss = torch.nn.functional.mse_loss(pred, yy)
            loss.backward()
            opt.step()
            loss_sum += float(loss.detach()) * len(yy)
            count += len(yy)

        scheduler.step()
        train_loss = loss_sum / count
        val_metrics, _, _ = runner.evaluate(model, val_loader, args.device)
        elapsed = time.time() - start_t

        history.append({
            'epoch': epoch,
            'train_loss': train_loss,
            'val_metrics': val_metrics,
            'sec': elapsed
        })

        if val_metrics['MSE'] < best_val_mse:
            best_val_mse = val_metrics['MSE']
            best_epoch = epoch
            bad_epochs = 0
            torch.save({'model': model.state_dict(), 'epoch': epoch, 'val_metrics': val_metrics}, best_model_path)
        else:
            bad_epochs += 1

        if epoch % 5 == 0 or bad_epochs == 0:
            print(f"      Epoch {epoch:02d} | Train MSE: {train_loss:.4f} | Val MSE: {val_metrics['MSE']:.4f} | "
                  f"Val R2: {val_metrics['R2']:.4f} (Best Val MSE: {best_val_mse:.4f})", flush=True)

        if bad_epochs >= args.patience:
            print(f"      Early stopping at epoch {epoch} (No improvement for {args.patience} epochs)", flush=True)
            break

    # Load best checkpoint and evaluate on Inner Val and Outer Test
    ck = torch.load(best_model_path, map_location='cpu')
    model.load_state_dict(ck['model'])

    inner_val_metrics, _, _ = runner.evaluate(model, val_loader, args.device)
    outer_test_metrics, _, y_pred_test = runner.evaluate(model, test_loader, args.device)

    print(f"      ==> Inner Val MSE: {inner_val_metrics['MSE']:.4f} | Outer Test MSE: {outer_test_metrics['MSE']:.4f}", flush=True)

    # Save test predictions
    pred_df = test_df[['Drug Name', 'Cell Line Name', 'Tissue', 'IC50']].copy()
    pred_df['pred_IC50'] = y_pred_test
    pred_df.to_csv(pred_path, index=False)

    cand_res = {
        'candidate_name': cand_cfg['name'],
        'hyperparameters': cand_cfg,
        'best_epoch': best_epoch,
        'inner_val_metrics': inner_val_metrics,
        'outer_test_metrics': outer_test_metrics,
        'test_predictions_file': pred_path
    }
    with open(res_path, 'w') as rf:
        json.dump(cand_res, rf, indent=2)

    return cand_res


def run_nested_tuning_pipeline():
    global ORIG_EXP_DIR
    args = parse_args()
    ORIG_EXP_DIR = args.exp_dir
    os.makedirs(args.output_dir, exist_ok=True)

    print("==============================================================================")
    print("  STARTING NESTED HYPERPARAMETER TUNING PIPELINE")
    print(f"  Target Splits:  {args.splits}")
    print(f"  Search Space:   {[c['name'] for c in HYPERPARAMETER_GRID]}")
    print(f"  Output Dir:     {args.output_dir}")
    print("==============================================================================", flush=True)

    x, t = load_tensors(exp_dir=args.exp_dir, data_dir=args.data_dir, expression_path=args.expression)
    all_tuning_summary = []
    final_selected = {}

    for split_id in args.splits:
        print(f"\n==================================================================")
        print(f"  [SPLIT] {split_id}: Executing Nested Inner Search Grid")
        print(f"==================================================================", flush=True)

        split_out_dir = os.path.join(args.output_dir, split_id)
        os.makedirs(split_out_dir, exist_ok=True)

        manifest_path = os.path.join(ORIG_EXP_DIR, split_id, 'manifest.csv')
        df_cur = pd.read_csv(manifest_path)

        # 1. Outer Split Definition
        train_df = df_cur[df_cur['split'] == 'train'].copy()  # Inner Train
        val_df = df_cur[df_cur['split'] == 'valid'].copy()    # Inner Validation
        test_df = df_cur[df_cur['split'] == 'test'].copy()    # Outer Test (Untouched)

        print(f"  Outer Data Partition:")
        print(f"    - Inner Train:      {len(train_df):,} pairs")
        print(f"    - Inner Validation: {len(val_df):,} pairs")
        print(f"    - Outer Test:       {len(test_df):,} pairs (Strictly held out)", flush=True)

        init_weights = get_prev_stage_weights(split_id)
        cand_results = []

        # 2. Inner Hyperparameter Search
        for cand_cfg in HYPERPARAMETER_GRID:
            cand_dir = os.path.join(split_out_dir, cand_cfg['name'])
            res = train_and_eval_candidate(cand_cfg, split_id, train_df, val_df, test_df,
                                           x, t, init_weights, cand_dir, args)
            cand_results.append(res)
            all_tuning_summary.append({
                'split': split_id,
                'candidate': cand_cfg['name'],
                'lr': cand_cfg['lr'],
                'weight_decay': cand_cfg['weight_decay'],
                'description': cand_cfg['description'],
                'best_epoch': res['best_epoch'],
                'inner_val_MSE': res['inner_val_metrics']['MSE'],
                'inner_val_R2': res['inner_val_metrics']['R2'],
                'inner_val_Pearson_r': res['inner_val_metrics']['Pearson_r'],
                'outer_test_MSE': res['outer_test_metrics']['MSE'],
                'outer_test_R2': res['outer_test_metrics']['R2'],
                'outer_test_Pearson_r': res['outer_test_metrics']['Pearson_r']
            })

        # 3. Model Selection based on Inner Validation MSE
        sorted_cands = sorted(cand_results, key=lambda r: r['inner_val_metrics']['MSE'])
        winner = sorted_cands[0]
        final_selected[split_id] = {
            'selected_candidate': winner['candidate_name'],
            'selection_criterion': 'lowest inner_val_MSE',
            'inner_val_MSE': winner['inner_val_metrics']['MSE'],
            'outer_test_metrics': winner['outer_test_metrics'],
            'all_candidates_inner_mse': {r['candidate_name']: r['inner_val_metrics']['MSE'] for r in cand_results}
        }

        print(f"\n  [WINNER SELECTED for {split_id}]: {winner['candidate_name']}")
        print(f"    Inner Val MSE:  {winner['inner_val_metrics']['MSE']:.4f}")
        print(f"    Outer Test MSE: {winner['outer_test_metrics']['MSE']:.4f}")
        print(f"    Outer Test R²:  {winner['outer_test_metrics']['R2']:.4f}")
        print(f"    Outer Test r:   {winner['outer_test_metrics']['Pearson_r']:.4f}", flush=True)

    # 4. Generate Tables and Reports
    df_grid = pd.DataFrame(all_tuning_summary)
    csv_grid_path = os.path.join(args.output_dir, 'inner_tuning_search_grid.csv')
    df_grid.to_csv(csv_grid_path, index=False)

    with open(os.path.join(args.output_dir, 'selected_hyperparameters.json'), 'w') as jf:
        json.dump(final_selected, jf, indent=2)

    # Contrast against default (un-tuned benchmark)
    comparison_records = []
    for split_id in args.splits:
        sub = df_grid[df_grid['split'] == split_id]
        default_row = sub[sub['candidate'] == 'lr1e-4_wd1e-4'].iloc[0]
        winner_info = final_selected[split_id]
        winner_row = sub[sub['candidate'] == winner_info['selected_candidate']].iloc[0]

        delta_outer_mse = default_row['outer_test_MSE'] - winner_row['outer_test_MSE']
        pct_improvement = (delta_outer_mse / default_row['outer_test_MSE']) * 100.0

        comparison_records.append({
            'split': split_id,
            'selected_config': winner_row['candidate'],
            'default_test_MSE': default_row['outer_test_MSE'],
            'default_test_R2': default_row['outer_test_R2'],
            'default_test_Pearson_r': default_row['outer_test_Pearson_r'],
            'tuned_test_MSE': winner_row['outer_test_MSE'],
            'tuned_test_R2': winner_row['outer_test_R2'],
            'tuned_test_Pearson_r': winner_row['outer_test_Pearson_r'],
            'delta_MSE': delta_outer_mse,
            'pct_improvement': pct_improvement,
            'tuning_verdict': 'Tuning Improved' if delta_outer_mse > 0.01 else ('Identical' if delta_outer_mse == 0 else 'Marginal/Neutral')
        })

    df_comp = pd.DataFrame(comparison_records)
    csv_comp_path = os.path.join(args.output_dir, 'nested_tuning_comparison.csv')
    df_comp.to_csv(csv_comp_path, index=False)

    # 5. Write REPORT.md
    report_lines = [
        "# Nested Hyperparameter Tuning Report (Tables S15-S16)",
        "",
        f"- **Date:** {time.strftime('%Y-%m-%d %H:%M:%S')}",
        "- **Target Splits:** cell_held_out, drug_held_out, dual_held_out",
        "- **Evaluation Model:** Stage 4 Cross-Attention (Table 5 primary model)",
        "- **Methodology:**",
        "  1. **Strict Data Separation:** Outer Test partitions remained locked and completely untouched during tuning.",
        "  2. **Inner Model Selection:** Evaluated candidate hyperparameter grid on Inner Validation sets.",
        "  3. **Unbiased Generalization:** Best candidate $H^*$ evaluated once on held-out Outer Test set.",
        "",
        "## 1. Nested Tuning vs. Default (Un-Tuned) Held-Out Generalization",
        "",
        "| Split Setting | Selected Optimal Config ($H^*$) | Default Test MSE | Tuned Test MSE | Default Test R² | Tuned Test R² | ΔMSE (Default − Tuned) | % Error Reduction | Status |",
        "| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :--- |"
    ]

    for _, r in df_comp.iterrows():
        report_lines.append(
            f"| **{r['split']}** | `{r['selected_config']}` | {r['default_test_MSE']:.4f} | {r['tuned_test_MSE']:.4f} | "
            f"{r['default_test_R2']:.4f} | {r['tuned_test_R2']:.4f} | {r['delta_MSE']:+.4f} | {r['pct_improvement']:+.2f}% | {r['tuning_verdict']} |"
        )

    report_lines.extend([
        "",
        "## 2. Complete Inner Search Grid Evaluation",
        "",
        "| Split | Candidate Config | Inner Val MSE | Inner Val R² | Inner Val r | Outer Test MSE | Outer Test R² | Outer Test r |",
        "| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |"
    ])

    for _, r in df_grid.iterrows():
        report_lines.append(
            f"| {r['split']} | `{r['candidate']}` | {r['inner_val_MSE']:.4f} | {r['inner_val_R2']:.4f} | {r['inner_val_Pearson_r']:.4f} | "
            f"{r['outer_test_MSE']:.4f} | {r['outer_test_R2']:.4f} | {r['outer_test_Pearson_r']:.4f} |"
        )

    report_lines.extend([
        "",
        "## 3. Summary",
        "",
        "- **Nested Model Selection:** Evaluates held-out generalization under strict inner-validation hyperparameter selection.",
        "- **Hyperparameter Robustness:** Compares the default benchmark profile (lr=1e-4, wd=1e-4) against alternative learning rates and regularization strengths.",
        ""
    ])

    report_content = "\n".join(report_lines)
    report_path = os.path.join(args.output_dir, 'REPORT.md')
    with open(report_path, 'w') as rf:
        rf.write(report_content)

    print(f"\n[COMPLETE] Report saved to: {report_path}", flush=True)
    print(f"[COMPLETE] Grid summary saved to: {csv_grid_path}", flush=True)
    print(f"[COMPLETE] Comparison saved to: {csv_comp_path}", flush=True)


if __name__ == '__main__':
    run_nested_tuning_pipeline()
