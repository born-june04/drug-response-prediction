import math
import torch
import torch.nn as nn
from .cross_attention import MCA



class Smiles_embedding(nn.Module):
	def __init__(self, vocab_size, embed_size, max_len):
		super().__init__()
		self.token = nn.Embedding(vocab_size, embed_size, padding_idx=0)
		self.position = nn.Embedding(max_len, embed_size)

	def forward(self, sequence, pos_num):
		x = self.token(sequence) + self.position(pos_num)
		return x


class classification_layer(nn.Module):
	def __init__(self, feature_dim, n_classes, dropout=0.1):
		super().__init__()
		self.linear = nn.Sequential(
			nn.LayerNorm(feature_dim),
			nn.Dropout(dropout),
			nn.Linear(feature_dim, n_classes),
        )
	def forward(self, x):
		return self.linear(x)


def linear_block(in_features, out_features):
	return nn.Sequential(
		nn.Linear(in_features, out_features),
		nn.LayerNorm(out_features),
		nn.GELU(),
	)


class Genomics_layer(nn.Module):
    """
    Encodes 35,830-dim genomic features into a sequence of gene tokens.
    Each token represents a learned gene group, enabling meaningful
    cross-attention with drug representations.
    
    Output: [B, num_tokens, embed_dim]
    """
    def __init__(self, input_dim=35830, num_tokens=16, embed_dim=256, dropout=0.2):
        super(Genomics_layer, self).__init__()
        self.num_tokens = num_tokens
        self.embed_dim = embed_dim
        self.projection = nn.Sequential(
            nn.Linear(input_dim, 512),
            nn.LayerNorm(512),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(512, num_tokens * embed_dim),
            nn.LayerNorm(num_tokens * embed_dim),
            nn.GELU(),
            nn.Dropout(dropout),
        )

        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.kaiming_normal_(m.weight, nonlinearity='linear')
                nn.init.zeros_(m.bias)
			
    def forward(self, x):
        # x: [B, 35830]
        x = self.projection(x)                                    # [B, num_tokens * embed_dim]
        x = x.view(x.size(0), self.num_tokens, self.embed_dim)    # [B, num_tokens, embed_dim]
        return x


class Smiles_BERT(nn.Module):
	def __init__(self, vocab_size, max_len=256, feature_dim=256, nhead=4, feedforward_dim=256, nlayers=2, dropout_rate=0.1, depth=2):
		super(Smiles_BERT, self).__init__()
		self.embedding = Smiles_embedding(vocab_size, feature_dim, max_len)
		trans_layer = nn.TransformerEncoderLayer(feature_dim, nhead, feedforward_dim, activation='gelu', dropout=dropout_rate)
		self.transformer_encoder = nn.ModuleList([nn.TransformerEncoder(trans_layer, num_layers=nlayers, norm=nn.LayerNorm(feature_dim)) for _ in range(depth)])
		self.depth = depth

	def forward(self, src, pos_num):
		mask = src.eq(0)  # True = padding positions to ignore
		x = self.embedding(src, pos_num)
		x = self.transformer_encoder[0](x.transpose(0,1), src_key_padding_mask=mask)
		for encoder in self.transformer_encoder[1:]:
			x = encoder(x, src_key_padding_mask=mask)
		x = x.transpose(0,1)
		return x


class DP_BERT(nn.Module):
	def __init__(self, vocab_size=53, max_len=188, n_classes=1, num_gene_tokens=16, **kwargs):
		super(DP_BERT,self).__init__()
		self.bert = Smiles_BERT(vocab_size=vocab_size, max_len=max_len, **kwargs)
		self.avgpool = nn.AdaptiveAvgPool1d(1)
		self.flatten = nn.Flatten()
		self.gx = Genomics_layer(num_tokens=num_gene_tokens, embed_dim=256)
		'''Cross Attention: Drug (query) x Gene Tokens (key/value)'''
		self.mca = MCA(dim1=256, dim2=256, dim=256, num_heads=4, attn_drop=0.1, proj_drop=0.1)
		self.classification = classification_layer(feature_dim=256, n_classes=n_classes)
	
	def forward(self, gex, src, pos_num):
		# Drug encoding: SMILES → Transformer → pooled vector
		x1 = self.bert(src, pos_num)                    # [B, 188, 256]
		x1 = x1.transpose(1, 2)                          # [B, 256, 188]
		x1 = self.flatten(self.avgpool(x1))               # [B, 256]
		x1 = x1.unsqueeze(1)                              # [B, 1, 256] — drug query

		# Genomics encoding: gene features → gene token sequence
		x2 = self.gx(gex)                           # [B, num_gene_tokens, 256] — gene tokens

		# Cross-attention: which gene groups matter for this drug?
		x = self.mca(x1, x2, x2)                    # [B, 1, 256]
		x = x.squeeze(1)                             # [B, 256]

		# Classification
		x = self.classification(x)
		return x


if __name__ == "__main__":
	model = DP_BERT()
	B = 1
	x = torch.randn((B,35830))
	sm = torch.randint(low=0, high=53, size=(B,188))
	pos_num = torch.arange(188).repeat(x.shape[0],1)
	out = model(x, sm, pos_num)
	print(f"Output shape: {out.shape}")
	print(f"Total params: {sum(p.numel() for p in model.parameters()):,}")
