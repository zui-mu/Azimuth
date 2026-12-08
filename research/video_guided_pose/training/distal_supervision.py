"""Small supervised head for homologous palm/sole geometry and support evidence."""

import torch
from torch import nn
from torch.nn import functional as F


PARTS = ("left_palm", "right_palm", "left_sole", "right_sole")
SEED = 1701
STEPS = 600
POSITION_CAP_M = .15


def surface_height(points, origin, normal, minimum):
    """Preserve tangential coordinates and raise only points below the local limit."""
    height = ((points - origin) * normal).sum(dim=-1)
    return points + (minimum - height).clamp_min(0.)[..., None] * normal


class DistalModel(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.head = nn.Sequential(nn.Linear(width, 48), nn.SiLU(), nn.Linear(48, 48),
                                  nn.SiLU(), nn.Linear(48, 16))

    def forward(self, features):
        values = self.head(features)
        offsets = POSITION_CAP_M * values[..., :12].tanh().unflatten(-1, (4, 3))
        return offsets, F.normalize(values[..., 12:15], dim=-1), values[..., 15]


def masked_mean(values, mask):
    return (values * mask).sum() / mask.sum().clamp_min(1)


def supervised_loss(prediction, offsets, directions, support, position_mask, direction_mask, support_mask):
    pos, direction, logits = prediction
    xyz = F.smooth_l1_loss(pos / .03, offsets / .03, reduction="none")
    angular = 1. - (direction * directions).sum(dim=-1).clamp(-1., 1.)
    contact = F.binary_cross_entropy_with_logits(logits, support, reduction="none")
    return masked_mean(xyz, position_mask) + .5 * masked_mean(angular, direction_mask) + .25 * masked_mean(
        contact, support_mask)
