"""
Unified data loader for all baseline models.
Loads input_data.csv and provides consistent train/val/test splits and feature matrices.
"""
import os
import sys
import numpy as np
import pandas as pd
from sklearn.metrics import mean_squared_error, r2_score
from scipy.stats import pearsonr, spearmanr

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def parse_array_string(s):
    """Parse a numpy array string like '[0.1 0.2 ... 0.3]' into a numpy array."""
    s = str(s).strip()
    if s.startswith('[') and s.endswith(']'):
        s = s[1:-1]
    # Handle '...' in compressed numpy strings
    if '...' in s:
        parts = s.replace('\n', ' ').split()
        vals = [float(x) for x in parts if x != '...']
        return np.array(vals)
    else:
        parts = s.replace('\n', ' ').split()
        return np.array([float(x) for x in parts])


def _resolve_data(filename):
    in_data = os.path.join(PROJECT_ROOT, 'data', filename)
    return in_data if os.path.exists(in_data) else os.path.join(PROJECT_ROOT, filename)


def load_data(csv_path=None):
    """
    Load and parse input_data.csv.
    Returns a dict with:
      - df: full DataFrame
      - train/val/test: sub-DataFrames
      - drug_smiles: dict {drug_name: SMILES}
      - ic50_min, ic50_max: for scaling
    """
    if csv_path is None:
        csv_path = _resolve_data('input_data.csv')
    
    df = pd.read_csv(csv_path)
    
    train_df = df[df['split'] == 'train'].reset_index(drop=True)
    val_df = df[df['split'] == 'valid'].reset_index(drop=True)
    test_df = df[df['split'] == 'test'].reset_index(drop=True)
    
    # Drug SMILES mapping
    drug_smiles = {}
    for _, row in df.drop_duplicates('Drug').iterrows():
        drug_smiles[row['Drug']] = row['Smiles']
    
    ic50_min = df['IC50'].min()
    ic50_max = df['IC50'].max()
    ic50_mean = df['IC50'].mean()
    ic50_std = df['IC50'].std()
    
    return {
        'df': df,
        'train': train_df,
        'val': val_df,
        'test': test_df,
        'drug_smiles': drug_smiles,
        'ic50_min': ic50_min,
        'ic50_max': ic50_max,
        'ic50_mean': ic50_mean,
        'ic50_std': ic50_std,
    }


def build_gene_expression_matrix(df):
    """
    Build gene expression matrix from the full dataset.
    Returns: dict {cell_name: np.array}
    """
    roku_path = _resolve_data('roku_hdm_scaled.csv')
    if os.path.exists(roku_path):
        gex = pd.read_csv(roku_path)
        exp_dic = {}
        for i in range(len(gex)):
            key = gex.iloc[i, 1]  # cell name in column "1"
            value = gex.iloc[i, 3:].values.astype(np.float32)
            if key not in exp_dic:
                exp_dic[key] = value
        return exp_dic
    else:
        raise FileNotFoundError(f"ROKU gene expression file not found: {roku_path}")


def build_mutation_matrix(df):
    """Build mutation feature matrix from source file."""
    mut_path = _resolve_data('ccle_mut_beforeROKU.csv')
    if os.path.exists(mut_path):
        mut = pd.read_csv(mut_path)
        mut_dic = {}
        for i in range(len(mut)):
            key = mut.iloc[i, 1]
            value = mut.iloc[i, 3:].values.astype(np.float32)
            if key not in mut_dic:
                mut_dic[key] = value
        return mut_dic
    else:
        raise FileNotFoundError(f"Mutation file not found: {mut_path}")


def normalize_ic50(ic50, ic50_mean, ic50_std):
    """Z-score standardization of IC50 values."""
    return (ic50 - ic50_mean) / (ic50_std + 1e-60)


def denormalize_ic50(y_norm, ic50_mean, ic50_std):
    """Reverse z-score standardization."""
    return y_norm * (ic50_std + 1e-60) + ic50_mean


def compute_metrics(y_true, y_pred):
    """Compute all evaluation metrics."""
    mse = mean_squared_error(y_true, y_pred)
    rmse = np.sqrt(mse)
    r2 = r2_score(y_true, y_pred)
    pearson_r, pearson_p = pearsonr(y_true, y_pred)
    spearman_r, spearman_p = spearmanr(y_true, y_pred)
    return {
        'MSE': mse,
        'RMSE': rmse,
        'R2': r2,
        'Pearson_r': pearson_r,
        'Pearson_p': pearson_p,
        'Spearman_r': spearman_r,
        'Spearman_p': spearman_p,
    }


def print_metrics(name, metrics):
    """Pretty-print metrics."""
    print(f"\n{'='*50}")
    print(f"  {name} Results")
    print(f"{'='*50}")
    print(f"  MSE:        {metrics['MSE']:.4f}")
    print(f"  RMSE:       {metrics['RMSE']:.4f}")
    print(f"  R²:         {metrics['R2']:.4f}")
    print(f"  Pearson r:  {metrics['Pearson_r']:.4f} (p={metrics['Pearson_p']:.2e})")
    print(f"  Spearman ρ: {metrics['Spearman_r']:.4f} (p={metrics['Spearman_p']:.2e})")
    print(f"{'='*50}\n")
