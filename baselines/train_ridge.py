"""
Ridge Regression baseline for drug response prediction.
Uses Morgan fingerprints (drug) + gene expression + mutation features.

Reference: Geeleher et al., "Clinical drug response can be predicted
using baseline gene expression levels and in vitro drug sensitivity
in cell lines", Genome Biology, 2014.
"""
import os
import sys
import argparse
import numpy as np
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from data_loader import (load_data, build_gene_expression_matrix,
                         build_mutation_matrix, compute_metrics, print_metrics)

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def smiles_to_fingerprint(smiles, nbits=1024):
    """Convert SMILES to Morgan fingerprint bit vector."""
    try:
        from rdkit import Chem
        from rdkit.Chem import AllChem
        mol = Chem.MolFromSmiles(smiles)
        if mol is None:
            return np.zeros(nbits, dtype=np.float32)
        fp = AllChem.GetMorganFingerprintAsBitVect(mol, 2, nBits=nbits)
        return np.array(fp, dtype=np.float32)
    except ImportError:
        # Fallback: character-level encoding
        fp = np.zeros(nbits, dtype=np.float32)
        for i, ch in enumerate(smiles):
            fp[ord(ch) % nbits] = 1.0
        return fp


def main():
    parser = argparse.ArgumentParser(description='Ridge Regression Baseline')
    parser.add_argument('--alpha', type=float, default=1.0, help='Regularization strength')
    parser.add_argument('--fp_bits', type=int, default=1024, help='Morgan fingerprint bits')
    args = parser.parse_args()

    print("=" * 60)
    print("  Ridge Regression Baseline")
    print("  (Geeleher et al., 2014)")
    print("=" * 60)

    # 1. Load data
    print("\n[1/4] Loading data...")
    data = load_data()
    exp_dic = build_gene_expression_matrix(data['df'])
    mut_dic = build_mutation_matrix(data['df'])

    # 2. Build drug fingerprints
    print("\n[2/4] Building features...")
    drug_fp = {}
    for drug, smiles in data['drug_smiles'].items():
        drug_fp[drug] = smiles_to_fingerprint(smiles, args.fp_bits)

    # Build feature matrices
    def build_features(df):
        X, y = [], []
        for _, row in df.iterrows():
            drug, cell = row['Drug'], row['Cell']
            if drug in drug_fp and cell in exp_dic and cell in mut_dic:
                fp = drug_fp[drug]
                exp = exp_dic[cell].astype(np.float32)
                mut = mut_dic[cell].astype(np.float32)
                feat = np.concatenate([fp, exp, mut])
                X.append(feat)
                y.append(row['IC50'])
        return np.array(X), np.array(y)

    X_train, y_train = build_features(data['train'])
    X_test, y_test = build_features(data['test'])
    print(f"  Train: {X_train.shape}, Test: {X_test.shape}")
    print(f"  Feature dim: {X_train.shape[1]} (fp={args.fp_bits} + exp + mut)")

    # 3. Train
    print("\n[3/4] Training Ridge Regression...")
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    model = Ridge(alpha=args.alpha, solver='lsqr')
    model.fit(X_train_scaled, y_train)
    print("  Training complete.")

    # 4. Evaluate
    print("\n[4/4] Evaluating...")
    y_pred = model.predict(X_test_scaled)

    metrics = compute_metrics(y_test, y_pred)
    print_metrics("Ridge Regression", metrics)

    # Save results
    results_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'results')
    os.makedirs(results_dir, exist_ok=True)
    np.savez(os.path.join(results_dir, 'ridge_results.npz'),
             y_true=y_test, y_pred=y_pred, **metrics)
    print(f"Results saved to {results_dir}/ridge_results.npz")


if __name__ == '__main__':
    main()
