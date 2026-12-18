"""Planted-sole and seat margin losses for the historical support-margin study.

R3-D migrated pure loss functions only; model loading, file paths, dynamic path
insertion and training data access are not migrated. Provenance is recorded in
the package README and migration registry.
"""

import torch
from torch.nn import functional as F


def margin_loss(gaps):
    excess = (0.0008 - gaps).relu() + (gaps - 0.004).relu()
    scaled = excess / 0.006
    return F.smooth_l1_loss(scaled, torch.zeros_like(scaled), beta=0.35, reduction="none")


def planted_loss(gaps, side):
    active = torch.stack((side != 1, side != -1), dim=-1)
    return (margin_loss(gaps) * active).sum() / active.sum().clamp_min(1)
