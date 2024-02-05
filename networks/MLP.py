import torch
import torch.nn as nn


def linear_block(in_features, out_features):
    return nn.Sequential(
        nn.Linear(in_features, out_features),
        nn.BatchNorm1d(out_features),
        nn.ELU(),
    )

class MLP(nn.Module):
    def __init__(self):
        super(MLP,self).__init__()
        self.linear = nn.Sequential(
            linear_block(36072, 2048),
            linear_block(2048, 1024),
            linear_block(1024, 512),
            linear_block(512, 128),
            linear_block(128, 16),
            nn.AdaptiveAvgPool1d(1),
            nn.Sigmoid(),
        )

        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.normal_(m.weight)
                nn.init.zeros_(m.bias)
            elif isinstance(m, nn.BatchNorm1d):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)
    
    def forward(self, x):
        return self.linear(x)
