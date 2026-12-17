"""Full-body multi-view pose regressor extracted from the frozen runtime."""

import torch
from torch import nn


class FullBodyNet(nn.Module):
    def __init__(self, input_features=1186):
        super().__init__()
        self.view = nn.Sequential(nn.Linear(input_features, 192), nn.LayerNorm(192), nn.SiLU(), nn.Linear(192, 128), nn.SiLU())
        self.head = nn.Sequential(nn.Linear(256, 192), nn.SiLU(), nn.Linear(192, 69))
        nn.init.zeros_(self.head[-1].weight)
        nn.init.zeros_(self.head[-1].bias)

    def forward(self, tokens):
        views = self.view(tokens)
        return self.head(torch.cat((views.mean(1), views.amax(1)), 1))
