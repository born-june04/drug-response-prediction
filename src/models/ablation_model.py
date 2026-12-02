"""Four-stage TissueDrugModel used across cumulative ablation, weighting controls,
and held-out generalization evaluations:
  1. baseline         : SMILES Transformer + concatenation MLP (unweighted expression)
  2. tissue_weighting : SMILES Transformer + concatenation MLP (ROKU-weighted expression)
  3. gene_tokens      : SMILES Transformer + 16 learned genomic tokens + MLP fusion
  4. cross_attention  : SMILES Transformer + 16 genomic tokens + multi-head cross-attention
"""
import torch
from torch import nn


class TissueDrugModel(nn.Module):
    def __init__(self, input_dim=35830, vocab_size=53, max_len=188,
                 dim=256, gene_tokens=16, hidden=512, heads=4, dropout=.1,
                 variant='paper', stage='cross_attention'):
        super().__init__()
        if stage not in {'baseline', 'tissue_weighting', 'gene_tokens', 'cross_attention'}:
            raise ValueError(stage)
        if variant != 'paper':
            raise ValueError('Only the standard paper architecture variant is supported')
        self.stage, self.dim, self.gene_tokens = stage, dim, gene_tokens
        self.token = nn.Embedding(vocab_size, dim, padding_idx=0)
        self.position = nn.Embedding(max_len, dim)
        self.drug_blocks = nn.ModuleList([
            nn.ModuleList([nn.TransformerEncoderLayer(
                dim, heads, dim, dropout=dropout, activation='gelu', batch_first=True
            ) for _ in range(2)]) for _ in range(2)
        ])
        if stage in {'baseline', 'tissue_weighting'}:
            # Concatenation-MLP fusion block
            self.fusion = nn.Sequential(nn.Linear(input_dim + dim, hidden), nn.LayerNorm(hidden, elementwise_affine=False), nn.GELU(),
                                        nn.Linear(hidden, dim), nn.LayerNorm(dim, elementwise_affine=False), nn.GELU())
        else:
            self.genomic = nn.Sequential(nn.Linear(input_dim, hidden), nn.LayerNorm(hidden, elementwise_affine=False), nn.GELU(),
                                         nn.Linear(hidden, gene_tokens * dim),
                                         nn.LayerNorm(gene_tokens * dim, elementwise_affine=False), nn.GELU())
            if stage == 'gene_tokens':
                # Flatten all 16 tokens rather than discard token information.
                self.fusion = nn.Sequential(nn.Linear((gene_tokens + 1) * dim, hidden), nn.LayerNorm(hidden, elementwise_affine=False),
                                            nn.GELU(), nn.Linear(hidden, dim), nn.LayerNorm(dim, elementwise_affine=False), nn.GELU())
            else:
                self.cross_attention = nn.MultiheadAttention(dim, heads, batch_first=True)
        self.head = nn.Sequential(nn.LayerNorm(dim), nn.Linear(dim, 1))

    def forward(self, genomic, tokens):
        padding = tokens.eq(0)
        positions = torch.arange(tokens.shape[1], device=tokens.device)
        drug = self.token(tokens) + self.position(positions)[None]
        for block in self.drug_blocks:
            for layer in block:
                drug = layer(drug, src_key_padding_mask=padding)
        keep = (~padding).unsqueeze(-1)
        drug = (drug * keep).sum(1) / keep.sum(1).clamp_min(1)
        if self.stage in {'baseline', 'tissue_weighting'}:
            fused = self.fusion(torch.cat([genomic, drug], dim=-1))
        else:
            genes = self.genomic(genomic).reshape(-1, self.gene_tokens, self.dim)
            if self.stage == 'gene_tokens':
                fused = self.fusion(torch.cat([genes.flatten(1), drug], dim=-1))
            else:
                attended, _ = self.cross_attention(drug[:, None], genes, genes,
                                                    need_weights=False)
                fused = attended[:, 0]
        return self.head(fused).squeeze(-1)
