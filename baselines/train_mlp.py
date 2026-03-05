"""
Simple MLP baseline for drug response prediction.
Concatenation-based fusion: Morgan fingerprint + gene expression + mutation → MLP → IC50.

This serves as a "naive deep learning" baseline without any sophisticated
fusion mechanism (no cross-attention, no graph convolution).
"""
import os
import sys
import argparse
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.optim.lr_scheduler import CosineAnnealingWarmRestarts
from torch.utils.data import Dataset, DataLoader

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from data_loader import (load_data, build_gene_expression_matrix,
                         build_mutation_matrix, normalize_ic50,
                         denormalize_ic50, compute_metrics, print_metrics)


# ============================================================================
# Drug Fingerprint
# ============================================================================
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
        fp = np.zeros(nbits, dtype=np.float32)
        for i, ch in enumerate(smiles):
            fp[ord(ch) % nbits] = 1.0
        return fp


# ============================================================================
# Dataset
# ============================================================================
class MLPDataset(Dataset):
    def __init__(self, df, exp_dic, mut_dic, drug_fp, ic50_mean, ic50_std):
        self.ic50_mean = ic50_mean
        self.ic50_std = ic50_std
        self.data = []
        for _, row in df.iterrows():
            drug, cell = row['Drug'], row['Cell']
            if drug in drug_fp and cell in exp_dic and cell in mut_dic:
                fp = drug_fp[drug]
                exp = exp_dic[cell].astype(np.float32)
                mut = mut_dic[cell].astype(np.float32)
                feat = np.concatenate([fp, exp, mut])
                ic50 = normalize_ic50(row['IC50'], ic50_mean, ic50_std)
                self.data.append((feat, ic50))

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        feat, ic50 = self.data[idx]
        return torch.tensor(feat, dtype=torch.float32), torch.tensor(ic50, dtype=torch.float32)


# ============================================================================
# Model
# ============================================================================
class SimpleMLP(nn.Module):
    """
    Drug (fingerprint) + Cell (expression + mutation) → Concat → MLP → IC50
    """
    def __init__(self, input_dim, hidden_dim=512):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.BatchNorm1d(hidden_dim),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.BatchNorm1d(hidden_dim // 2),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(hidden_dim // 2, hidden_dim // 4),
            nn.BatchNorm1d(hidden_dim // 4),
            nn.ReLU(),
            nn.Linear(hidden_dim // 4, 1),
        )

    def forward(self, x):
        return self.net(x)


# ============================================================================
# Training
# ============================================================================
def train_epoch(model, loader, optimizer, criterion, device):
    model.train()
    total_loss = 0
    n = 0
    for feat, y in loader:
        feat, y = feat.to(device), y.to(device).unsqueeze(1)
        optimizer.zero_grad()
        pred = model(feat)
        loss = criterion(pred, y)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=10.0)
        optimizer.step()
        total_loss += loss.item() * len(y)
        n += len(y)
    return total_loss / n


def evaluate(model, loader, device, ic50_mean, ic50_std):
    model.eval()
    y_true_list, y_pred_list = [], []
    with torch.no_grad():
        for feat, y in loader:
            feat = feat.to(device)
            pred = model(feat).cpu().numpy().flatten()
            y_pred_list.extend(denormalize_ic50(pred, ic50_mean, ic50_std))
            y_true_list.extend(denormalize_ic50(y.numpy().flatten(), ic50_mean, ic50_std))
    return np.array(y_true_list), np.array(y_pred_list)


def main():
    parser = argparse.ArgumentParser(description='Simple MLP Baseline')
    parser.add_argument('--epochs', type=int, default=256)
    parser.add_argument('--batch_size', type=int, default=256)
    parser.add_argument('--lr', type=float, default=1e-3)
    parser.add_argument('--hidden_dim', type=int, default=512)
    parser.add_argument('--fp_bits', type=int, default=1024)
    parser.add_argument('--device', type=str, default='cuda' if torch.cuda.is_available() else 'cpu')
    args = parser.parse_args()

    print("=" * 60)
    print("  Simple MLP Baseline")
    print("  (Concatenation fusion, no cross-attention)")
    print("=" * 60)

    # Load data
    print("\n[1/4] Loading data...")
    data = load_data()
    exp_dic = build_gene_expression_matrix(data['df'])
    mut_dic = build_mutation_matrix(data['df'])

    # Build drug fingerprints
    print("\n[2/4] Building drug fingerprints...")
    drug_fp = {}
    for drug, smiles in data['drug_smiles'].items():
        drug_fp[drug] = smiles_to_fingerprint(smiles, args.fp_bits)

    # Determine input dimension
    sample_exp = next(iter(exp_dic.values()))
    sample_mut = next(iter(mut_dic.values()))
    input_dim = args.fp_bits + len(sample_exp) + len(sample_mut)
    print(f"  Input dim: {input_dim} (fp={args.fp_bits}, exp={len(sample_exp)}, mut={len(sample_mut)})")

    # Build datasets
    print("\n[3/4] Building datasets...")
    train_ds = MLPDataset(data['train'], exp_dic, mut_dic, drug_fp, data['ic50_mean'], data['ic50_std'])
    val_ds = MLPDataset(data['val'], exp_dic, mut_dic, drug_fp, data['ic50_mean'], data['ic50_std'])
    test_ds = MLPDataset(data['test'], exp_dic, mut_dic, drug_fp, data['ic50_mean'], data['ic50_std'])

    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, num_workers=4)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False, num_workers=4)
    test_loader = DataLoader(test_ds, batch_size=args.batch_size, shuffle=False, num_workers=4)
    print(f"  Train: {len(train_ds)}, Val: {len(val_ds)}, Test: {len(test_ds)}")

    # Build model
    device = torch.device(args.device)
    model = SimpleMLP(input_dim=input_dim, hidden_dim=args.hidden_dim).to(device)
    total_params = sum(p.numel() for p in model.parameters())
    print(f"  Total parameters: {total_params:,}")

    optimizer = optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    scheduler = CosineAnnealingWarmRestarts(optimizer, T_0=5, T_mult=2, eta_min=1e-7)
    criterion = nn.MSELoss()

    # Train
    print("\n[4/4] Training...")
    results_dir = os.path.join(os.path.dirname(__file__), 'results')
    os.makedirs(results_dir, exist_ok=True)

    best_val_loss = float('inf')
    patience = 50
    patience_counter = 0

    for epoch in range(args.epochs):
        train_loss = train_epoch(model, train_loader, optimizer, criterion, device)

        model.eval()
        val_loss = 0
        n = 0
        with torch.no_grad():
            for feat, y in val_loader:
                feat, y = feat.to(device), y.to(device).unsqueeze(1)
                val_loss += criterion(model(feat), y).item() * len(y)
                n += len(y)
        val_loss /= n
        scheduler.step()

        if epoch % 10 == 0:
            print(f"  Epoch {epoch:3d}/{args.epochs} | Train Loss: {train_loss:.6f} | Val Loss: {val_loss:.6f}")

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            patience_counter = 0
            torch.save(model.state_dict(), os.path.join(results_dir, 'mlp_best.pt'))
        else:
            patience_counter += 1
            if patience_counter >= patience:
                print(f"  Early stopping at epoch {epoch}")
                break

    # Evaluate
    model.load_state_dict(torch.load(os.path.join(results_dir, 'mlp_best.pt')))
    y_true, y_pred = evaluate(model, test_loader, device, data['ic50_mean'], data['ic50_std'])

    metrics = compute_metrics(y_true, y_pred)
    print_metrics("Simple MLP", metrics)

    np.savez(os.path.join(results_dir, 'mlp_results.npz'),
             y_true=y_true, y_pred=y_pred, **metrics)
    print(f"Results saved to {results_dir}/mlp_results.npz")


if __name__ == '__main__':
    main()
