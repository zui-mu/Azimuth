"""Equal-width pose heads with an optional two-foot support input."""
import torch
from torch import nn
from torch.nn import functional as F


class SupportStateHead(nn.Module):
    def __init__(self, width, normalized_width, pose_channels, feedback):
        super().__init__()
        self.feedback = feedback
        self.normalized_width = normalized_width
        self.normalize = nn.LayerNorm(normalized_width)
        self.encode = nn.Sequential(nn.Linear(width, 80), nn.SiLU())
        self.support = nn.Linear(80, 2)
        self.pose = nn.Linear(82, pose_channels)
        nn.init.zeros_(self.pose.weight)
        nn.init.zeros_(self.pose.bias)

    def forward(self, features, *, override=None):
        core = self.normalize(features[:, :self.normalized_width])
        hidden = self.encode(torch.cat((core, features[:, self.normalized_width:]), dim=1))
        logits = self.support(hidden)
        probabilities = logits.sigmoid() if override is None else override.to(logits)
        feedback = probabilities - .5 if self.feedback else torch.zeros_like(probabilities)
        delta = self.pose(torch.cat((hidden, feedback), dim=1))
        return delta, logits


def balanced_role_loss(logits, supported):
    loss = F.binary_cross_entropy_with_logits(logits, supported.to(logits), reduction="none")
    mask = torch.stack((supported, ~supported))
    sizes = mask.sum(dim=(1, 2))
    means = (loss * mask).sum(dim=(1, 2)) / sizes.clamp_min(1)
    return means.sum() / (sizes > 0).sum().clamp_min(1)
