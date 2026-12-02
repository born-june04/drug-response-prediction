#!/usr/bin/env python3
"""
analyze_within_tissue.py
Calculates tissue-stratified test performance (MSE, Pearson r, R2) and paired
bootstrap confidence intervals (95% CI) comparing Matched vs Controls (raw, scalar_norm, perm101, etc.).
"""

import argparse
from pathlib import Path
import numpy as np
import pandas as pd

ROOT_DIR = Path(__file__).resolve().parents[1]

def compute_within_tissue_contrasts(pred_dir, matched_pred_file=None, n_bootstraps=2000, seed=42):
    pred_dir = Path(pred_dir)
    rng = np.random.default_rng(seed)

    # Locate matched test predictions
    if matched_pred_file and Path(matched_pred_file).exists():
        matched_path = Path(matched_pred_file)
    else:
        candidates = list(pred_dir.glob("*matched*/test_predictions.csv"))
        if not candidates:
            raise FileNotFoundError(
                f"Could not find matched test_predictions.csv in {pred_dir}. "
                "Specify --matched-pred explicitly."
            )
        matched_path = candidates[0]
        
    df_matched = pd.read_csv(matched_path)
    required_cols = {'tissue', 'y', 'y_pred', 'drug', 'cell_line'}
    if not required_cols.issubset(set(df_matched.columns)):
        # Normalize column names
        col_map = {'Tissue': 'tissue', 'IC50': 'y', 'Drug Name': 'drug', 'Cell Line Name': 'cell_line', 'prediction_ln_ic50': 'y_pred'}
        df_matched.rename(columns=col_map, inplace=True)
        
    print(f"Loaded Matched Baseline: {matched_path} (N={len(df_matched)})")
    
    # Find all control prediction files
    ctrl_files = list(pred_dir.glob("*/test_predictions.csv"))
    if not ctrl_files:
        ctrl_files = list(pred_dir.glob("*_predictions.csv"))
        
    results = []
    
    tissues = sorted(df_matched['tissue'].unique())
    print(f"\nAnalyzing within-tissue contrasts across {len(tissues)} tissues...")
    
    for c_file in ctrl_files:
        run_name = c_file.parent.name if c_file.name == 'test_predictions.csv' else c_file.stem
        if 'matched' in run_name:
            continue
            
        df_ctrl = pd.read_csv(c_file)
        if not required_cols.issubset(set(df_ctrl.columns)):
            col_map = {'Tissue': 'tissue', 'IC50': 'y', 'Drug Name': 'drug', 'Cell Line Name': 'cell_line', 'prediction_ln_ic50': 'y_pred'}
            df_ctrl.rename(columns=col_map, inplace=True)
            
        for tissue in tissues:
            m_sub = df_matched[df_matched['tissue'] == tissue].reset_index(drop=True)
            c_sub = df_ctrl[df_ctrl['tissue'] == tissue].reset_index(drop=True)
            
            n = len(m_sub)
            if n < 5:
                continue
                
            y = m_sub['y'].to_numpy(dtype=np.float64)
            p_m = m_sub['y_pred'].to_numpy(dtype=np.float64)
            p_c = c_sub['y_pred'].to_numpy(dtype=np.float64)
            
            m_mse = float(np.mean((y - p_m)**2))
            c_mse = float(np.mean((y - p_c)**2))
            delta_mse = c_mse - m_mse  # positive means matched is better
            
            r_m = float(np.corrcoef(y, p_m)[0, 1]) if np.std(p_m) > 0 and np.std(y) > 0 else 0.0
            r_c = float(np.corrcoef(y, p_c)[0, 1]) if np.std(p_c) > 0 and np.std(y) > 0 else 0.0
            
            # Paired crossed-cluster bootstrap
            di = pd.factorize(m_sub['drug'])[0]
            ci = pd.factorize(m_sub['cell_line'])[0]
            nd = di.max() + 1
            nc = ci.max() + 1
            
            diff_sq = (y - p_c)**2 - (y - p_m)**2
            draws = []
            for _ in range(n_bootstraps):
                w = rng.multinomial(nd, np.ones(nd)/nd)[di] * rng.multinomial(nc, np.ones(nc)/nc)[ci]
                if w.sum() > 0:
                    draws.append(np.dot(w, diff_sq) / w.sum())
                    
            if draws:
                ci_lo, ci_hi = np.quantile(draws, [0.025, 0.975])
                p_val = float(np.mean(np.array(draws) <= 0))
            else:
                ci_lo, ci_hi, p_val = np.nan, np.nan, np.nan
                
            results.append({
                'control_run': run_name,
                'tissue': tissue,
                'N_pairs': n,
                'N_drugs': int(nd),
                'N_cells': int(nc),
                'matched_mse': round(m_mse, 4),
                'control_mse': round(c_mse, 4),
                'delta_mse (benefit)': round(delta_mse, 4),
                'ci_95_low': round(ci_lo, 4) if not np.isnan(ci_lo) else None,
                'ci_95_high': round(ci_hi, 4) if not np.isnan(ci_hi) else None,
                'p_value': round(p_val, 4) if not np.isnan(p_val) else None,
                'matched_r': round(r_m, 4),
                'control_r': round(r_c, 4)
            })
            
    res_df = pd.DataFrame(results)
    out_file = pred_dir / "within_tissue_analysis.csv"
    res_df.to_csv(out_file, index=False)
    print(f"\n[Saved] Within-tissue results saved to: {out_file}")
    
    # Print formatted summary table
    print("\n" + "=" * 110)
    print("                      WITHIN-TISSUE STRATIFIED PERFORMANCE & BENEFIT (95% CI)")
    print("=" * 110)
    cols_show = ['control_run', 'tissue', 'N_pairs', 'matched_mse', 'control_mse', 'delta_mse (benefit)', 'ci_95_low', 'ci_95_high', 'p_value']
    print(res_df[cols_show].to_string(index=False))
    print("=" * 110)
    return res_df

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description="Evaluate within-tissue performance & bootstrap CI")
    parser.add_argument("--pred-dir", type=str, default="runs_controls/runs", help="Directory containing run test predictions")
    parser.add_argument("--matched-pred", type=str, default="", help="Path to matched predictions CSV")
    parser.add_argument("--bootstraps", type=int, default=2000, help="Number of bootstrap iterations")
    parser.add_argument("--seed", type=int, default=42, help="Random seed for bootstrap")
    args = parser.parse_args()
    
    compute_within_tissue_contrasts(args.pred_dir, args.matched_pred, args.bootstraps, args.seed)
