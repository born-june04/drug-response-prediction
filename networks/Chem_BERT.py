import math
import torch
import torch.nn as nn
from .CrossAttention import MCA



class Smiles_embedding(nn.Module):
	def __init__(self, vocab_size, embed_size, max_len):
		super().__init__()
		self.token = nn.Embedding(vocab_size, embed_size, padding_idx=0)
		self.position = nn.Embedding(max_len, embed_size)

	def forward(self, sequence, pos_num):
		x = self.token(sequence) + self.position(pos_num)
		return x


class classification_layer(nn.Module):
	def __init__(self, feature_dim, n_classes):
		super().__init__()
		self.linear = nn.Sequential(
			nn.LayerNorm(feature_dim),
			nn.AdaptiveMaxPool1d(feature_dim),
			nn.Flatten(),
			nn.Linear(feature_dim, n_classes),
			nn.Sigmoid(),
        )
	def forward(self, x):
		return self.linear(x)


def linear_block(in_features, out_features, pool=False):
	if pool:
		return nn.Sequential(
			nn.InstanceNorm1d(out_features),
			nn.AdaptiveMaxPool1d(out_features),
		)
	else:
		return nn.Sequential(
			nn.Linear(in_features, out_features),
			nn.InstanceNorm1d(out_features),
			nn.GELU(),
		)

class residual(nn.Module):
	def __init__(self, in_features, out_features):
		super(residual,self).__init__()
		self.fc = nn.Sequential(
			linear_block(in_features, in_features),
			linear_block(in_features, out_features)
		)
		self.res = linear_block(in_features, out_features, pool=True)

	
	def forward(self, x):
		return self.fc(x) + self.res(x)


class Genomics_layer(nn.Module):
    def __init__(self):
        super(Genomics_layer,self).__init__()
        self.linear = nn.Sequential(
            linear_block(35830, 10000),
			residual(10000, 5000),
			residual(5000, 1024),
			residual(1024, 256),
        )

        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.normal_(m.weight)
                nn.init.zeros_(m.bias)
			
    def forward(self, x):
        return self.linear(x)


class Smiles_BERT(nn.Module):
	def __init__(self, vocab_size, max_len=256, feature_dim=256, nhead=4, feedforward_dim=256, nlayers=4, dropout_rate=0, depth=14):
		super(Smiles_BERT, self).__init__()
		self.embedding = Smiles_embedding(vocab_size, feature_dim, max_len)
		trans_layer = nn.TransformerEncoderLayer(feature_dim, nhead, feedforward_dim, activation='gelu', dropout=dropout_rate)
		self.transformer_encoder = nn.ModuleList([nn.TransformerEncoder(trans_layer, num_layers=nlayers, norm=nn.InstanceNorm1d(128)) for _ in range(depth)])
		self.depth = depth

	def forward(self, src, pos_num):
		mask = src.ge(0.5)
		x = self.embedding(src, pos_num)
		x = self.transformer_encoder[0](x.transpose(0,1), src_key_padding_mask=mask)
		for encoder in self.transformer_encoder[1:]:
			x = encoder(x, src_key_padding_mask=mask)
		x = x.transpose(0,1)
		return x


class DP_BERT(nn.Module):
	def __init__(self, vocab_size=53, max_len=188, n_classes=1, **kwargs):
		super(DP_BERT,self).__init__()
		self.bert = Smiles_BERT(vocab_size=vocab_size, max_len=max_len, **kwargs)
		self.avgpool = nn.AdaptiveMaxPool1d(1)
		self.flatten = nn.Flatten()
		self.gx = Genomics_layer()
		'''Cross Attention for Genomics and Drug feature Fusion'''
		self.mca = MCA(dim1=188, dim2=256, dim=256)
		# self.classification = classification_layer(feature_dim=444, n_classes=n_classes)
		self.classification = classification_layer(feature_dim=256, n_classes=n_classes)
	
	def forward(self, gex, src, pos_num):
		x1 = self.bert(src, pos_num)
		x1 = self.flatten(self.avgpool(x1))
		x2 = self.gx(gex)
		# x = torch.cat([x1,x2],dim=1)
		x = self.mca(x1.unsqueeze(0), x2.unsqueeze(0), x2.unsqueeze(0))
		x = self.classification(x[0])
		return x


if __name__ == "__main__":
	model = DP_BERT()
	B = 1
	x = torch.randn((B,35830))
	sm = torch.randint(low=0, high=53, size=(B,188))
	pos_num = torch.arange(188).repeat(x.shape[0],1)
	out = model(x, sm, pos_num)

