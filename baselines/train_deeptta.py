"""
DeepTTA: Transformer-based model for drug response prediction.
Reimplemented based on Jiang et al., Briefings in Bioinformatics, 2022.

Architecture: Transformer encoder for drug SMILES + MLP for gene expression → FC predictor.
"""
import os
import sys
import argparse
import math
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.optim.lr_scheduler import CosineAnnealingWarmRestarts
from torch.utils.data import Dataset, DataLoader

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from data_loader import (load_data, build_gene_expression_matrix, build_mutation_matrix,
                         normalize_ic50, denormalize_ic50, compute_metrics, print_metrics)

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


# ============================================================================
# SMILES Vocabulary (same as our model for fair comparison)
# ============================================================================
class SMILESVocab:
    def __init__(self):
        self.pad_index = 0
        self.unk_index = 1
        self.start_index = 2
        self.end_index = 3
        self.voca_list = ['C', '[', '@', 'H', ']', '1', 'O', '(', 'n', '2', 'c', 'F', 
                          ')', '=', 'N', '3', 'S', '/', 's', '-', '+', 'o', 'P', 'R', 
                          '\\', 'L', '#', 'X', '6', 'B', '7', '4', 'I', '5', 'i', 'p', 
                          '8', '9', '%', '0', '.', ':', 'A']
        self.dict = {s: i + 4 for i, s in enumerate(self.voca_list)}
    
    def __len__(self):
        return len(self.voca_list) + 4
    
    def tokenize(self, smiles, max_len=188):
        tokens = [self.start_index]
        for c in smiles:
            tokens.append(self.dict.get(c, self.unk_index))
        tokens.append(self.end_index)
        if len(tokens) > max_len:
            tokens = tokens[:max_len]
        tokens += [self.pad_index] * (max_len - len(tokens))
        return tokens


# ============================================================================
# Dataset
# ============================================================================
class DeepTTADataset(Dataset):
    def __init__(self, df, exp_dic, mut_dic, vocab, ic50_min, ic50_max, max_smiles_len=188):
        self.vocab = vocab
        self.max_smiles_len = max_smiles_len
        self.ic50_min = ic50_min
        self.ic50_max = ic50_max
        
        self.data = []
        for _, row in df.iterrows():
            drug = row['Drug']
            cell = row['Cell']
            smiles = row['Smiles']
            ic50 = row['IC50']
            
            if cell in exp_dic and cell in mut_dic:
                exp = exp_dic[cell].astype(np.float32)
                mut = mut_dic[cell].astype(np.float32)
                cell_feat = np.concatenate([exp, mut])
                self.data.append((smiles, cell_feat, ic50))
        
    def __len__(self):
        return len(self.data)
    
    def __getitem__(self, idx):
        smiles, cell_feat, ic50 = self.data[idx]
        tokens = self.vocab.tokenize(smiles, self.max_smiles_len)
        smiles_tensor = torch.tensor(tokens, dtype=torch.long)
        cell_tensor = torch.tensor(cell_feat, dtype=torch.float32)
        y = normalize_ic50(ic50, self.ic50_min, self.ic50_max)
        y_tensor = torch.tensor(y, dtype=torch.float32)
        return smiles_tensor, cell_tensor, y_tensor


# ============================================================================
# DeepTTA Model (Transformer encoder for SMILES + MLP for cell features)
# ============================================================================
class PositionalEncoding(nn.Module):
    def __init__(self, d_model, max_len=200):
        super().__init__()
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model))
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        pe = pe.unsqueeze(0)
        self.register_buffer('pe', pe)
    
    def forward(self, x):
        return x + self.pe[:, :x.size(1)]


class DeepTTAModel(nn.Module):
    """
    Drug: SMILES → Embedding → Transformer Encoder → Pooling
    Cell: Gene expression + Mutation → MLP Encoder
    Fusion: Concat → FC → IC50 prediction
    """
    def __init__(self, vocab_size, d_model=128, nhead=4, num_layers=4, 
                 cell_input_dim=35830, hidden_dim=256, max_smiles_len=188):
        super().__init__()
        
        # Drug encoder (Transformer)
        self.embedding = nn.Embedding(vocab_size, d_model, padding_idx=0)
        self.pos_encoder = PositionalEncoding(d_model, max_smiles_len)
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model, nhead=nhead, dim_feedforward=d_model*4, 
            dropout=0.1, batch_first=True
        )
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)
        self.drug_fc = nn.Linear(d_model, hidden_dim)
        
        # Cell encoder (MLP)
        self.cell_encoder = nn.Sequential(
            nn.Linear(cell_input_dim, 1024),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(1024, hidden_dim),
            nn.ReLU(),
            nn.Dropout(0.2),
        )
        
        # Prediction head
        self.predictor = nn.Sequential(
            nn.Linear(hidden_dim * 2, hidden_dim),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(hidden_dim, 64),
            nn.ReLU(),
            nn.Linear(64, 1),
        )
    
    def forward(self, smiles_tokens, cell_features):
        # Drug representation
        padding_mask = (smiles_tokens == 0)
        drug_emb = self.embedding(smiles_tokens)
        drug_emb = self.pos_encoder(drug_emb)
        drug_enc = self.transformer(drug_emb, src_key_padding_mask=padding_mask)
        drug_repr = drug_enc.mean(dim=1)  # mean pooling
        drug_repr = self.drug_fc(drug_repr)
        
        # Cell representation
        cell_repr = self.cell_encoder(cell_features)
        
        # Fusion & prediction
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
    for smiles, cell_feat, y in loader:
        smiles, cell_feat, y = smiles.to(device), cell_feat.to(device), y.to(device)
        optimizer.zero_grad()
        pred = model(smiles, cell_feat)
        loss = criterion(pred, y)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        total_loss += loss.item() * len(y)
        n += len(y)
    return total_loss / n


def evaluate(model, loader, device, ic50_min, ic50_max):
    model.eval()
    y_true_all, y_pred_all = [], []
    with torch.no_grad():
        for smiles, cell_feat, y in loader:
            smiles, cell_feat = smiles.to(device), cell_feat.to(device)
            pred = model(smiles, cell_feat)
            y_true = denormalize_ic50(y.numpy(), ic50_min, ic50_max)
            y_pred = denormalize_ic50(pred.cpu().numpy(), ic50_min, ic50_max)
            y_true_all.extend(y_true)
            y_pred_all.extend(y_pred)
    return np.array(y_true_all), np.array(y_pred_all)


def main():
    parser = argparse.ArgumentParser(description='DeepTTA Baseline')
    parser.add_argument('--epochs', type=int, default=2048)
    parser.add_argument('--batch_size', type=int, default=256)
    parser.add_argument('--lr', type=float, default=1e-3)
    parser.add_argument('--d_model', type=int, default=128)
    parser.add_argument('--nhead', type=int, default=4)
    parser.add_argument('--num_layers', type=int, default=4)
    parser.add_argument('--hidden_dim', type=int, default=256)
    parser.add_argument('--device', type=str, default='cuda' if torch.cuda.is_available() else 'cpu')
    args = parser.parse_args()
    
    print("=" * 60)
    print("  DeepTTA: Transformer-based Drug Response Prediction")
    print("  (Jiang et al., 2022)")
    print("=" * 60)
    
    # Load data
    print("\n[1/4] Loading data...")
    data = load_data()
    exp_dic = build_gene_expression_matrix(data['df'])
    mut_dic = build_mutation_matrix(data['df'])
    vocab = SMILESVocab()
    
    # Determine cell feature dimension
    sample_cell = next(iter(exp_dic.values()))
    sample_mut = next(iter(mut_dic.values()))
    cell_dim = len(sample_cell) + len(sample_mut)
    print(f"  Cell feature dim: {cell_dim} (exp={len(sample_cell)}, mut={len(sample_mut)})")
    
    # Build datasets
    print("\n[2/4] Building datasets...")
    train_ds = DeepTTADataset(data['train'], exp_dic, mut_dic, vocab, data['ic50_min'], data['ic50_max'])
    val_ds = DeepTTADataset(data['val'], exp_dic, mut_dic, vocab, data['ic50_min'], data['ic50_max'])
    test_ds = DeepTTADataset(data['test'], exp_dic, mut_dic, vocab, data['ic50_min'], data['ic50_max'])
    
    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, num_workers=4)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False, num_workers=4)
    test_loader = DataLoader(test_ds, batch_size=args.batch_size, shuffle=False, num_workers=4)
    
    print(f"  Train: {len(train_ds)}, Val: {len(val_ds)}, Test: {len(test_ds)}")
    
    # Build model
    print("\n[3/4] Building model...")
    device = torch.device(args.device)
    model = DeepTTAModel(
        vocab_size=len(vocab),
        d_model=args.d_model,
        nhead=args.nhead,
        num_layers=args.num_layers,
        cell_input_dim=cell_dim,
        hidden_dim=args.hidden_dim,
    ).to(device)
    
    total_params = sum(p.numel() for p in model.parameters())
    print(f"  Total parameters: {total_params:,}")
    
    optimizer = optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    scheduler = CosineAnnealingWarmRestarts(optimizer, T_0=5, T_mult=2, eta_min=1e-7)
    criterion = nn.MSELoss()
    
    # Train
    print("\n[4/4] Training...")
    best_val_loss = float('inf')
    patience = 50
    patience_counter = 0
    
    for epoch in range(args.epochs):
        train_loss = train_epoch(model, train_loader, optimizer, criterion, device)
        
        # Validation
        model.eval()
        val_loss = 0
        n = 0
        with torch.no_grad():
            for smiles, cell_feat, y in val_loader:
                smiles, cell_feat, y = smiles.to(device), cell_feat.to(device), y.to(device)
                pred = model(smiles, cell_feat)
                val_loss += criterion(pred, y).item() * len(y)
                n += len(y)
        val_loss /= n
        scheduler.step()
        
        if epoch % 5 == 0:
            print(f"  Epoch {epoch:3d}/{args.epochs} | Train Loss: {train_loss:.6f} | Val Loss: {val_loss:.6f}")
        
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            patience_counter = 0
            torch.save(model.state_dict(), os.path.join(os.path.dirname(__file__), 'results', 'deeptta_best.pt'))
        else:
            patience_counter += 1
            if patience_counter >= patience:
                print(f"  Early stopping at epoch {epoch}")
                break
    
    # Load best model and evaluate
    model.load_state_dict(torch.load(os.path.join(os.path.dirname(__file__), 'results', 'deeptta_best.pt')))
    y_true, y_pred = evaluate(model, test_loader, device, data['ic50_min'], data['ic50_max'])
    
    metrics = compute_metrics(y_true, y_pred)
    print_metrics("DeepTTA", metrics)
    
    # Save results
    results_dir = os.path.join(os.path.dirname(__file__), 'results')
    os.makedirs(results_dir, exist_ok=True)
    np.savez(os.path.join(results_dir, 'deeptta_results.npz'),
             y_true=y_true, y_pred=y_pred, **metrics)
    print(f"Results saved to {results_dir}/deeptta_results.npz")


if __name__ == '__main__':
    main()
