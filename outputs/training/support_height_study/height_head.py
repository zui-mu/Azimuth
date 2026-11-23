"""Condition one pose update on support flags and floor-relative foot heights."""
import torch
from torch import nn


HEIGHT_SCALE_M = .05


def conditioning(support, initial, desired, *, use_height, valid=None):
    """Build six pose conditions in metres before the common training scale."""
    delta = (desired - initial) / HEIGHT_SCALE_M
    if valid is not None:
        delta = torch.where(valid, delta, 0.)
    if not use_height:
        delta = torch.zeros_like(delta)
    return torch.cat((support.to(delta) - .5, delta), dim=1)


class HeightPoseHead(nn.Module):
    def __init__(self, width, normalized_width, pose_channels):
        super().__init__()
        self.normalized_width = normalized_width
        self.normalize = nn.LayerNorm(normalized_width)
        self.encode = nn.Sequential(nn.Linear(width, 80), nn.SiLU())
        self.pose = nn.Sequential(nn.Linear(86, 80), nn.SiLU(), nn.Linear(80, pose_channels))
        nn.init.zeros_(self.pose[-1].weight)
        nn.init.zeros_(self.pose[-1].bias)

    def forward(self, features, targets):
        core = self.normalize(features[:, :self.normalized_width])
        encoded = self.encode(torch.cat((core, features[:, self.normalized_width:]), dim=1))
        return self.pose(torch.cat((encoded, targets), dim=1))
