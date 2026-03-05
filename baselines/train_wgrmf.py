"""
WGRMF: Weighted Graph Regularized Matrix Factorization
Reimplementation based on Guan et al. (2019).

Algorithm: ALS-based matrix factorization with drug/cell line similarity graph regularization.
"""
import os
import sys
import argparse
import numpy as np
import pandas as pd
from scipy.spatial.distance import pdist, squareform
from sklearn.metrics.pairwise import cosine_similarity

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from data_loader import (load_data, build_gene_expression_matrix, 
                         normalize_ic50, denormalize_ic50, 
                         compute_metrics, print_metrics)

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def tanimoto_similarity(smiles_list):
    """Compute drug-drug Tanimoto similarity using Morgan fingerprints."""
    try:
        from rdkit import Chem
        from rdkit.Chem import AllChem
        from rdkit import DataStructs
        
        fps = []
        for smi in smiles_list:
            mol = Chem.MolFromSmiles(smi)
            if mol is None:
                fp = AllChem.GetMorganFingerprintAsBitVect(Chem.MolFromSmiles('C'), 2, nBits=1024)
            else:
                fp = AllChem.GetMorganFingerprintAsBitVect(mol, 2, nBits=1024)
            fps.append(fp)
        
        n = len(fps)
        sim_matrix = np.zeros((n, n))
        for i in range(n):
            for j in range(i, n):
                sim = DataStructs.TanimotoSimilarity(fps[i], fps[j])
                sim_matrix[i, j] = sim
                sim_matrix[j, i] = sim
        return sim_matrix
    except ImportError:
        # Fallback: use SMILES string similarity (Jaccard on character sets)
        print("WARNING: rdkit not available, using character-level Jaccard similarity for drugs")
        n = len(smiles_list)
        sim_matrix = np.zeros((n, n))
        for i in range(n):
            set_i = set(smiles_list[i])
            for j in range(i, n):
                set_j = set(smiles_list[j])
                jaccard = len(set_i & set_j) / max(len(set_i | set_j), 1)
                sim_matrix[i, j] = jaccard
                sim_matrix[j, i] = jaccard
        return sim_matrix


def cell_similarity(exp_matrix):
    """Compute cell-cell similarity using Pearson correlation on gene expression."""
    # exp_matrix: (n_cells, n_genes)
    sim = np.corrcoef(exp_matrix)
    sim = np.nan_to_num(sim, nan=0.0)
    sim = np.clip(sim, 0, 1)  # keep only positive correlations
    return sim


def knn_graph(sim_matrix, k=5):
    """Construct k-nearest neighbor graph from similarity matrix."""
    n = sim_matrix.shape[0]
    W = np.zeros_like(sim_matrix)
    for i in range(n):
        neighbors = np.argsort(sim_matrix[i])[::-1][1:k+1]  # top-k excluding self
        for j in neighbors:
            W[i, j] = sim_matrix[i, j]
            W[j, i] = sim_matrix[j, i]
    return W


def graph_laplacian(W):
    """Compute graph Laplacian L = D - W."""
    D = np.diag(W.sum(axis=1))
    L = D - W
    return L


class WGRMF:
    """
    Weighted Graph Regularized Matrix Factorization.
    
    min_{U,V} ||W * (R - U @ V.T)||_F^2 + λ_u||U||_F^2 + λ_v||V||_F^2 
              + α * tr(U.T @ L_drug @ U) + β * tr(V.T @ L_cell @ V)
    """
    def __init__(self, n_drugs, n_cells, n_factors=50, 
                 lambda_u=0.1, lambda_v=0.1, alpha=0.1, beta=0.1,
                 n_neighbors=5, max_iter=100, tol=1e-4):
        self.n_factors = n_factors
        self.lambda_u = lambda_u
        self.lambda_v = lambda_v
        self.alpha = alpha
        self.beta = beta
        self.n_neighbors = n_neighbors
        self.max_iter = max_iter
        self.tol = tol
        
        # Initialize latent factors
        self.U = np.random.normal(0, 0.01, (n_drugs, n_factors))
        self.V = np.random.normal(0, 0.01, (n_cells, n_factors))
    
    def fit(self, R, W_mask, L_drug, L_cell):
        """
        Train WGRMF using Alternating Least Squares.
        
        R: (n_drugs, n_cells) response matrix
        W_mask: (n_drugs, n_cells) weight/mask matrix (1 for observed, w0 for missing)
        L_drug: graph Laplacian for drugs
        L_cell: graph Laplacian for cells
        """
        prev_loss = float('inf')
        
        for iteration in range(self.max_iter):
            # Update U (fix V)
            for i in range(R.shape[0]):
                W_i = np.diag(W_mask[i])
                A = self.V.T @ W_i @ self.V + self.lambda_u * np.eye(self.n_factors) + self.alpha * L_drug[i, i] * np.eye(self.n_factors)
                b = self.V.T @ W_i @ R[i]
                # Add graph regularization from neighbors
                for j in range(R.shape[0]):
                    if j != i and L_drug[i, j] != 0:
                        b -= self.alpha * L_drug[i, j] * self.U[j]
                self.U[i] = np.linalg.solve(A, b)
            
            # Update V (fix U)
            for j in range(R.shape[1]):
                W_j = np.diag(W_mask[:, j])
                A = self.U.T @ W_j @ self.U + self.lambda_v * np.eye(self.n_factors) + self.beta * L_cell[j, j] * np.eye(self.n_factors)
                b = self.U.T @ W_j @ R[:, j]
                for k in range(R.shape[1]):
                    if k != j and L_cell[j, k] != 0:
                        b -= self.beta * L_cell[j, k] * self.V[k]
                self.V[j] = np.linalg.solve(A, b)
            
            # Compute loss
            pred = self.U @ self.V.T
            loss = np.sum(W_mask * (R - pred) ** 2)
            loss += self.lambda_u * np.sum(self.U ** 2)
            loss += self.lambda_v * np.sum(self.V ** 2)
            loss += self.alpha * np.trace(self.U.T @ L_drug @ self.U)
            loss += self.beta * np.trace(self.V.T @ L_cell @ self.V)
            
            if iteration % 10 == 0:
                print(f"  Iteration {iteration}/{self.max_iter}, Loss: {loss:.4f}")
            
            if abs(prev_loss - loss) < self.tol:
                print(f"  Converged at iteration {iteration}")
                break
            prev_loss = loss
    
    def predict(self):
        return self.U @ self.V.T


def main():
    parser = argparse.ArgumentParser(description='WGRMF Baseline')
    parser.add_argument('--n_factors', type=int, default=50, help='Latent factor dimension')
    parser.add_argument('--lambda_u', type=float, default=0.1)
    parser.add_argument('--lambda_v', type=float, default=0.1)
    parser.add_argument('--alpha', type=float, default=0.1)
    parser.add_argument('--beta', type=float, default=0.1)
    parser.add_argument('--n_neighbors', type=int, default=5)
    parser.add_argument('--max_iter', type=int, default=100)
    args = parser.parse_args()
    
    print("=" * 60)
    print("  WGRMF: Weighted Graph Regularized Matrix Factorization")
    print("  (Guan et al., 2019)")
    print("=" * 60)
    
    # 1. Load data
    print("\n[1/6] Loading data...")
    data = load_data()
    df = data['df']
    
    drugs = sorted(df['Drug'].unique())
    cells = sorted(df['Cell'].unique())
    drug_idx = {d: i for i, d in enumerate(drugs)}
    cell_idx = {c: i for i, c in enumerate(cells)}
    n_drugs, n_cells = len(drugs), len(cells)
    print(f"  Drugs: {n_drugs}, Cell lines: {n_cells}")
    
    # 2. Build response matrix
    print("\n[2/6] Building response matrix...")
    R = np.zeros((n_drugs, n_cells))
    W_mask = np.zeros((n_drugs, n_cells))
    
    train_entries = []
    test_entries = []
    
    for _, row in df.iterrows():
        di = drug_idx[row['Drug']]
        ci = cell_idx[row['Cell']]
        R[di, ci] = row['IC50']
        if row['split'] == 'train':
            W_mask[di, ci] = 1.0
            train_entries.append((di, ci))
        elif row['split'] == 'test':
            test_entries.append((di, ci, row['IC50']))
    
    # Normalize
    ic50_mean, ic50_std = data['ic50_mean'], data['ic50_std']
    R_norm = normalize_ic50(R, ic50_mean, ic50_std)
    
    print(f"  Response matrix: {R.shape}")
    print(f"  Train entries: {len(train_entries)}")
    print(f"  Test entries: {len(test_entries)}")
    
    # 3. Build drug similarity  
    print("\n[3/6] Computing drug similarity...")
    drug_smiles = [data['drug_smiles'][d] for d in drugs]
    S_drug = tanimoto_similarity(drug_smiles)
    W_drug = knn_graph(S_drug, k=args.n_neighbors)
    L_drug = graph_laplacian(W_drug)
    print(f"  Drug similarity matrix: {S_drug.shape}")
    
    # 4. Build cell line similarity
    print("\n[4/6] Computing cell line similarity...")
    exp_dic = build_gene_expression_matrix(df)
    exp_matrix = []
    for c in cells:
        if c in exp_dic:
            exp_matrix.append(exp_dic[c])
        else:
            exp_matrix.append(np.zeros_like(next(iter(exp_dic.values()))))
    exp_matrix = np.array(exp_matrix)
    
    S_cell = cell_similarity(exp_matrix)
    W_cell = knn_graph(S_cell, k=args.n_neighbors)
    L_cell = graph_laplacian(W_cell)
    print(f"  Cell similarity matrix: {S_cell.shape}")
    
    # 5. Train WGRMF
    print("\n[5/6] Training WGRMF...")
    model = WGRMF(n_drugs, n_cells, 
                  n_factors=args.n_factors,
                  lambda_u=args.lambda_u,
                  lambda_v=args.lambda_v,
                  alpha=args.alpha,
                  beta=args.beta,
                  n_neighbors=args.n_neighbors,
                  max_iter=args.max_iter)
    model.fit(R_norm, W_mask, L_drug, L_cell)
    
    # 6. Evaluate on test set
    print("\n[6/6] Evaluating...")
    R_pred_norm = model.predict()
    R_pred = denormalize_ic50(R_pred_norm, ic50_mean, ic50_std)
    
    y_true = []
    y_pred = []
    for di, ci, true_ic50 in test_entries:
        y_true.append(true_ic50)
        y_pred.append(R_pred[di, ci])
    
    y_true = np.array(y_true)
    y_pred = np.array(y_pred)
    
    metrics = compute_metrics(y_true, y_pred)
    print_metrics("WGRMF", metrics)
    
    # Save results
    results_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'results')
    os.makedirs(results_dir, exist_ok=True)
    np.savez(os.path.join(results_dir, 'wgrmf_results.npz'),
             y_true=y_true, y_pred=y_pred, **metrics)
    print(f"Results saved to {results_dir}/wgrmf_results.npz")


if __name__ == '__main__':
    main()
