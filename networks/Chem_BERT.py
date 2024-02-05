import math
import torch
import torch.nn as nn



class Smiles_embedding(nn.Module):
	def __init__(self, vocab_size, embed_size, max_len):
		super().__init__()
		self.token = nn.Embedding(vocab_size, embed_size, padding_idx=0)
		self.position = nn.Embedding(max_len, embed_size)

	def forward(self, sequence, pos_num):
		x = self.token(sequence) + self.position(pos_num)
		return x


class classification_layer(nn.Module):
	def __init__(self, feature_dim, hidden, n_classes):
		super().__init__()
		self.linear = nn.Sequential(
			nn.LayerNorm(feature_dim),
			nn.AdaptiveAvgPool1d(1),
			nn.Flatten(),
			nn.Linear(hidden, n_classes),
			nn.Sigmoid(),
        )
	def forward(self, x):
		return self.linear(x)


class Smiles_BERT(nn.Module):
	def __init__(self, vocab_size, max_len=256, feature_dim=1024, nhead=4, feedforward_dim=1024, nlayers=6, dropout_rate=0, depth=12):
		super(Smiles_BERT, self).__init__()
		self.embedding = Smiles_embedding(vocab_size, feature_dim, max_len)
		trans_layer = nn.TransformerEncoderLayer(feature_dim, nhead, feedforward_dim, activation='gelu', dropout=dropout_rate)
		self.transformer_encoder = nn.ModuleList([nn.TransformerEncoder(trans_layer, num_layers=nlayers) for _ in range(depth)])
		self.depth = depth

	def forward(self, src, pos_num):
		mask = src.ge(0.5)
		x = self.embedding(src, pos_num)
		x = self.transformer_encoder[0](x.transpose(0,1), src_key_padding_mask=mask)
		for encoder in self.transformer_encoder[1:]:
			x = encoder(x, src_key_padding_mask=mask)
		x = x.transpose(0,1)
		return x


class Mariee(nn.Module):
	def __init__(self, vocab_size, max_len, n_classes, **kwargs):
		super(Mariee,self).__init__()
		self.bert = Smiles_BERT(vocab_size=vocab_size, max_len=max_len, depth=12, **kwargs)
		self.classification = classification_layer(feature_dim=1024, hidden=max_len, n_classes=n_classes)
	
	def forward(self, src, pos_num):
		x = self.bert(src, pos_num)
		x = self.classification(x)
		return x


