import argparse
import os
import json
import pandas as pd
import numpy as np


def generate_heldout_splits(input_csv='./data/input_data.csv', out_dir='./outputs/heldout/splits', seed=42):
    os.makedirs(out_dir, exist_ok=True)
    df = pd.read_csv(input_csv)
    print(f"Loaded {len(df)} total rows from {input_csv}")
    
    np.random.seed(seed)
    
    # 1. Cell-held-out (80% Train cell lines, 10% Valid cell lines, 10% Test cell lines)
    unique_cells = np.array(sorted(df['Cell'].unique()))
    np.random.shuffle(unique_cells)
    
    n_cells = len(unique_cells)
    n_train_c = int(n_cells * 0.8)
    n_val_c = int(n_cells * 0.1)
    
    train_cells = set(unique_cells[:n_train_c])
    val_cells = set(unique_cells[n_train_c:n_train_c + n_val_c])
    test_cells = set(unique_cells[n_train_c + n_val_c:])
    
    df_cell = df.copy()
    def get_cell_split(cell):
        if cell in train_cells:
            return 'train'
        elif cell in val_cells:
            return 'val'
        else:
            return 'test'
            
    df_cell['split'] = df_cell['Cell'].apply(get_cell_split)
    df_cell_manifest = df_cell[['Drug', 'Cell', 'Tissue', 'IC50', 'split']].copy()
    df_cell_manifest['split_id'] = 'cell_held_out'
    df_cell_manifest['seed'] = seed
    df_cell_manifest.to_csv(os.path.join(out_dir, 'cell_held_out_manifest.csv'), index=False)
    print(f"Cell-held-out split created: {df_cell['split'].value_counts().to_dict()}")
    
    # 2. Drug-held-out (80% Train drugs, 10% Valid drugs, 10% Test drugs)
    unique_drugs = np.array(sorted(df['Drug'].unique()))
    np.random.shuffle(unique_drugs)
    
    n_drugs = len(unique_drugs)
    n_train_d = int(n_drugs * 0.8)
    n_val_d = int(n_drugs * 0.1)
    
    train_drugs = set(unique_drugs[:n_train_d])
    val_drugs = set(unique_drugs[n_train_d:n_train_d + n_val_d])
    test_drugs = set(unique_drugs[n_train_d + n_val_d:])
    
    df_drug = df.copy()
    def get_drug_split(drug):
        if drug in train_drugs:
            return 'train'
        elif drug in val_drugs:
            return 'val'
        else:
            return 'test'
            
    df_drug['split'] = df_drug['Drug'].apply(get_drug_split)
    df_drug_manifest = df_drug[['Drug', 'Cell', 'Tissue', 'IC50', 'split']].copy()
    df_drug_manifest['split_id'] = 'drug_held_out'
    df_drug_manifest['seed'] = seed
    df_drug_manifest.to_csv(os.path.join(out_dir, 'drug_held_out_manifest.csv'), index=False)
    print(f"Drug-held-out split created: {df_drug['split'].value_counts().to_dict()}")
    
    # 3. Dual-held-out (Unseen Cell AND Unseen Drug)
    # Train: train_cells x train_drugs
    # Val: val_cells x val_drugs
    # Test: test_cells x test_drugs
    df_dual = df.copy()
    def get_dual_split(row):
        c, d = row['Cell'], row['Drug']
        if c in train_cells and d in train_drugs:
            return 'train'
        elif c in val_cells and d in val_drugs:
            return 'val'
        elif c in test_cells and d in test_drugs:
            return 'test'
        else:
            return 'excluded' # Partially unseen pairs excluded from strict dual evaluation to maintain clear setup
            
    df_dual['split'] = df_dual.apply(get_dual_split, axis=1)
    df_dual_manifest = df_dual[['Drug', 'Cell', 'Tissue', 'IC50', 'split']].copy()
    df_dual_manifest['split_id'] = 'dual_held_out'
    df_dual_manifest['seed'] = seed
    df_dual_manifest.to_csv(os.path.join(out_dir, 'dual_held_out_manifest.csv'), index=False)
    print(f"Dual-held-out split created: {df_dual['split'].value_counts().to_dict()}")
    
    summary = {
        "seed": seed,
        "total_rows": len(df),
        "cell_held_out": df_cell['split'].value_counts().to_dict(),
        "drug_held_out": df_drug['split'].value_counts().to_dict(),
        "dual_held_out": df_dual['split'].value_counts().to_dict(),
        "train_cell_count": len(train_cells),
        "val_cell_count": len(val_cells),
        "test_cell_count": len(test_cells),
        "train_drug_count": len(train_drugs),
        "val_drug_count": len(val_drugs),
        "test_drug_count": len(test_drugs),
    }
    
    with open(os.path.join(out_dir, 'split_summary.json'), 'w') as f:
        json.dump(summary, f, indent=2)
        
    print(f"Saved all manifests and summary to {out_dir}")

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description="Generate cell-, drug-, and dual-held-out split manifests")
    parser.add_argument('--input-csv', default='./data/input_data.csv', help='Path to merged input_data.csv')
    parser.add_argument('--out-dir', default='./outputs/heldout/splits', help='Output directory for split manifests')
    parser.add_argument('--seed', type=int, default=42, help='Random seed (default: 42)')
    args = parser.parse_args()
    generate_heldout_splits(input_csv=args.input_csv, out_dir=args.out_dir, seed=args.seed)

