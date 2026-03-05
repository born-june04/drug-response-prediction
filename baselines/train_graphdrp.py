"""
GraphDRP: Graph Convolutional Network for Drug Response Prediction.
Reimplemented based on Nguyen et al., IEEE/ACM TCB, 2022.

Architecture: GNN (drug molecular graph) + MLP (cell features) → FC predictor.
Uses a simplified GCN since torch_geometric may not be available.
"""
import os
import sys
import argparse
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.optim.lr_scheduler import CosineAnnealingWarmRestarts
from torch.utils.data import Dataset, DataLoader

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from data_loader import (load_data, build_gene_expression_matrix, build_mutation_matrix,
                         normalize_ic50, denormalize_ic50, compute_metrics, print_metrics)

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


# ============================================================================
# Molecular Graph Feature Extraction
# ============================================================================
def smiles_to_graph(smiles, max_atoms=100):
    """
    Convert SMILES to a simple molecular graph representation.
    Returns: node_features (max_atoms, feat_dim), adjacency (max_atoms, max_atoms), n_atoms
    """
    try:
        from rdkit import Chem
        mol = Chem.MolFromSmiles(smiles)
        if mol is None:
            return _fallback_graph(smiles, max_atoms)
        
        n_atoms = min(mol.GetNumAtoms(), max_atoms)
        
        # Node features: atom type (one-hot among common atoms)
        atom_types = ['C', 'N', 'O', 'S', 'F', 'Cl', 'Br', 'I', 'P', 'B', 'Si', 'Se']
        feat_dim = len(atom_types) + 6  # atom type + degree(6)
        node_features = np.zeros((max_atoms, feat_dim), dtype=np.float32)
        
        for i in range(n_atoms):
            atom = mol.GetAtomWithIdx(i)
            symbol = atom.GetSymbol()
            # One-hot atom type
            if symbol in atom_types:
                node_features[i, atom_types.index(symbol)] = 1.0
            # Degree features
            degree = min(atom.GetDegree(), 5)
            node_features[i, len(atom_types) + degree] = 1.0
        
        # Adjacency matrix
        adj = np.zeros((max_atoms, max_atoms), dtype=np.float32)
        for bond in mol.GetBonds():
            i = bond.GetBeginAtomIdx()
            j = bond.GetEndAtomIdx()
            if i < max_atoms and j < max_atoms:
                adj[i, j] = 1.0
                adj[j, i] = 1.0
        # Self-loops
        for i in range(n_atoms):
            adj[i, i] = 1.0
        
        return node_features, adj, n_atoms
    
    except ImportError:
        return _fallback_graph(smiles, max_atoms)


def _fallback_graph(smiles, max_atoms=100):
    """Fallback: encode SMILES characters as pseudo-graph nodes."""
    char_set = list("CNOSFclBrIPsie()[]=#+-/\\@123456789%0.:")
    feat_dim = len(char_set) + 6
    node_features = np.zeros((max_atoms, feat_dim), dtype=np.float32)
    n_atoms = min(len(smiles), max_atoms)
    
    for i, c in enumerate(smiles[:max_atoms]):
        if c in char_set:
            node_features[i, char_set.index(c)] = 1.0
    
    # Sequential adjacency
    adj = np.zeros((max_atoms, max_atoms), dtype=np.float32)
    for i in range(n_atoms - 1):
        adj[i, i+1] = 1.0
        adj[i+1, i] = 1.0
    for i in range(n_atoms):
        adj[i, i] = 1.0
    
    return node_features, adj, n_atoms


# ============================================================================
# Dataset
# ============================================================================
class GraphDRPDataset(Dataset):
    def __init__(self, df, exp_dic, mut_dic, drug_graphs, ic50_mean, ic50_std):
        self.ic50_mean = ic50_mean
        self.ic50_std = ic50_std
        
        self.data = []
        for _, row in df.iterrows():
            drug = row['Drug']
            cell = row['Cell']
            ic50 = row['IC50']
            
            if cell in exp_dic and cell in mut_dic and drug in drug_graphs:
                exp = exp_dic[cell].astype(np.float32)
                mut = mut_dic[cell].astype(np.float32)
                cell_feat = np.concatenate([exp, mut])
                node_feat, adj, n_atoms = drug_graphs[drug]
                self.data.append((node_feat, adj, n_atoms, cell_feat, ic50))
    
    def __len__(self):
        return len(self.data)
    
    def __getitem__(self, idx):
        node_feat, adj, n_atoms, cell_feat, ic50 = self.data[idx]
        y = normalize_ic50(ic50, self.ic50_mean, self.ic50_std)
        return (torch.tensor(node_feat), torch.tensor(adj),
                torch.tensor(n_atoms), torch.tensor(cell_feat),
                torch.tensor(y, dtype=torch.float32))


# ============================================================================
# GCN Model
# ============================================================================
class GCNLayer(nn.Module):
    def __init__(self, in_dim, out_dim):
        super().__init__()
        self.weight = nn.Linear(in_dim, out_dim)
        self.bn = nn.BatchNorm1d(out_dim)
    
    def forward(self, x, adj):
        # x: (batch, n_atoms, in_dim), adj: (batch, n_atoms, n_atoms)
        # Normalize adjacency
        deg = adj.sum(dim=-1, keepdim=True).clamp(min=1)
        adj_norm = adj / deg
        
        # Message passing
        h = torch.bmm(adj_norm, x)
        h = self.weight(h)
        # BatchNorm on feature dim
        batch, n, d = h.shape
        h = self.bn(h.reshape(-1, d)).reshape(batch, n, d)
        h = F.relu(h)
        return h


class GraphDRPModel(nn.Module):
    """
    Drug: Molecular Graph → GCN layers → Global mean pooling
    Cell: Gene expression + Mutation → MLP
    Fusion: Concat → FC → IC50
    """
    def __init__(self, node_feat_dim=18, cell_input_dim=35830, hidden_dim=256, 
                 gcn_layers=3, gcn_dim=128):
        super().__init__()
        
        # Drug encoder (GCN)
        self.gcn_layers = nn.ModuleList()
        self.gcn_layers.append(GCNLayer(node_feat_dim, gcn_dim))
        for _ in range(gcn_layers - 1):
            self.gcn_layers.append(GCNLayer(gcn_dim, gcn_dim))
        self.drug_fc = nn.Linear(gcn_dim, hidden_dim)
        
        # Cell encoder
        self.cell_encoder = nn.Sequential(
            nn.Linear(cell_input_dim, 1024),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(1024, hidden_dim),
            nn.ReLU(),
            nn.Dropout(0.2),
        )
        
        # Predictor
        self.predictor = nn.Sequential(
            nn.Linear(hidden_dim * 2, hidden_dim),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(hidden_dim, 64),
            nn.ReLU(),
            nn.Linear(64, 1),
        )
    
    def forward(self, node_feat, adj, n_atoms, cell_feat):
        # GCN encoding
        h = node_feat
        for gcn in self.gcn_layers:
            h = gcn(h, adj)
        
        # Masked mean pooling
        mask = torch.arange(h.size(1), device=h.device).unsqueeze(0) < n_atoms.unsqueeze(1)
        mask = mask.unsqueeze(-1).float()
        drug_repr = (h * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1)
        drug_repr = F.relu(self.drug_fc(drug_repr))
        
        # Cell encoding
        cell_repr = self.cell_encoder(cell_feat)
        
        # Fusion
        combined = torch.cat([drug_repr, cell_repr], dim=1)
        out = self.predictor(combined)
        return out.squeeze(-1)


# ============================================================================
# Training
# ============================================================================
def train_epoch(model, loader, optimizer, criterion, device):
    model.train()
    total_loss = 0
    n = 0
    for node_feat, adj, n_atoms, cell_feat, y in loader:
        node_feat = node_feat.to(device)
        adj = adj.to(device)
        n_atoms = n_atoms.to(device)
        cell_feat = cell_feat.to(device)
        y = y.to(device)
        
        optimizer.zero_grad()
        pred = model(node_feat, adj, n_atoms, cell_feat)
        loss = criterion(pred, y)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        total_loss += loss.item() * len(y)
        n += len(y)
    return total_loss / n


def evaluate(model, loader, device, ic50_mean, ic50_std):
    model.eval()
    y_true_all, y_pred_all = [], []
    with torch.no_grad():
        for node_feat, adj, n_atoms, cell_feat, y in loader:
            node_feat = node_feat.to(device)
            adj = adj.to(device)
            n_atoms = n_atoms.to(device)
            cell_feat = cell_feat.to(device)
            
            pred = model(node_feat, adj, n_atoms, cell_feat)
            y_true = denormalize_ic50(y.numpy(), ic50_mean, ic50_std)
            y_pred = denormalize_ic50(pred.cpu().numpy(), ic50_mean, ic50_std)
            y_true_all.extend(y_true)
            y_pred_all.extend(y_pred)
    return np.array(y_true_all), np.array(y_pred_all)


def main():
    parser = argparse.ArgumentParser(description='GraphDRP Baseline')
    parser.add_argument('--epochs', type=int, default=2048)
    parser.add_argument('--batch_size', type=int, default=128)
    parser.add_argument('--lr', type=float, default=1e-3)
    parser.add_argument('--hidden_dim', type=int, default=256)
    parser.add_argument('--gcn_layers', type=int, default=3)
    parser.add_argument('--gcn_dim', type=int, default=128)
    parser.add_argument('--max_atoms', type=int, default=100)
    parser.add_argument('--device', type=str, default='cuda' if torch.cuda.is_available() else 'cpu')
    args = parser.parse_args()
    
    print("=" * 60)
    print("  GraphDRP: Graph Convolutional Drug Response Prediction")
    print("  (Nguyen et al., 2022)")
    print("=" * 60)
    
    # Load data
    print("\n[1/5] Loading data...")
    data = load_data()
    exp_dic = build_gene_expression_matrix(data['df'])
    mut_dic = build_mutation_matrix(data['df'])
    
    sample_cell = next(iter(exp_dic.values()))
    sample_mut = next(iter(mut_dic.values()))
    cell_dim = len(sample_cell) + len(sample_mut)
    
    # Build drug graphs
    print("\n[2/5] Building drug molecular graphs...")
    drug_graphs = {}
    for drug, smiles in data['drug_smiles'].items():
        drug_graphs[drug] = smiles_to_graph(smiles, args.max_atoms)
    
    # Determine node feature dimension
    node_feat_dim = drug_graphs[list(drug_graphs.keys())[0]][0].shape[1]
    print(f"  Drugs: {len(drug_graphs)}, Node feat dim: {node_feat_dim}, Cell feat dim: {cell_dim}")
    
    # Build datasets
    print("\n[3/5] Building datasets...")
    train_ds = GraphDRPDataset(data['train'], exp_dic, mut_dic, drug_graphs, data['ic50_mean'], data['ic50_std'])
    val_ds = GraphDRPDataset(data['val'], exp_dic, mut_dic, drug_graphs, data['ic50_mean'], data['ic50_std'])
    test_ds = GraphDRPDataset(data['test'], exp_dic, mut_dic, drug_graphs, data['ic50_mean'], data['ic50_std'])
    
    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, num_workers=4)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False, num_workers=4)
    test_loader = DataLoader(test_ds, batch_size=args.batch_size, shuffle=False, num_workers=4)
    print(f"  Train: {len(train_ds)}, Val: {len(val_ds)}, Test: {len(test_ds)}")
    
    # Build model
    print("\n[4/5] Building model...")
    device = torch.device(args.device)
    model = GraphDRPModel(
        node_feat_dim=node_feat_dim,
        cell_input_dim=cell_dim,
        hidden_dim=args.hidden_dim,
        gcn_layers=args.gcn_layers,
        gcn_dim=args.gcn_dim,
    ).to(device)
    
    total_params = sum(p.numel() for p in model.parameters())
    print(f"  Total parameters: {total_params:,}")
    
    optimizer = optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    scheduler = CosineAnnealingWarmRestarts(optimizer, T_0=5, T_mult=2, eta_min=1e-7)
    criterion = nn.MSELoss()
    
    # Train
    print("\n[5/5] Training...")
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
            for node_feat, adj, n_atoms, cell_feat, y in val_loader:
                node_feat = node_feat.to(device)
                adj = adj.to(device)
                n_atoms = n_atoms.to(device)
                cell_feat = cell_feat.to(device)
                y = y.to(device)
                pred = model(node_feat, adj, n_atoms, cell_feat)
                val_loss += criterion(pred, y).item() * len(y)
                n += len(y)
        val_loss /= n
        scheduler.step()
        
        if epoch % 5 == 0:
            print(f"  Epoch {epoch:3d}/{args.epochs} | Train Loss: {train_loss:.6f} | Val Loss: {val_loss:.6f}")
        
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            patience_counter = 0
            torch.save(model.state_dict(), os.path.join(results_dir, 'graphdrp_best.pt'))
        else:
            patience_counter += 1
            if patience_counter >= patience:
                print(f"  Early stopping at epoch {epoch}")
                break
    
    # Evaluate
    model.load_state_dict(torch.load(os.path.join(results_dir, 'graphdrp_best.pt')))
    y_true, y_pred = evaluate(model, test_loader, device, data['ic50_mean'], data['ic50_std'])
    
    metrics = compute_metrics(y_true, y_pred)
    print_metrics("GraphDRP", metrics)
    
    np.savez(os.path.join(results_dir, 'graphdrp_results.npz'),
             y_true=y_true, y_pred=y_pred, **metrics)
    print(f"Results saved to {results_dir}/graphdrp_results.npz")


if __name__ == '__main__':
    main()
