"""Frozen inference subset of upper_ik.py."""

import torch

from torch.nn import functional as F

from .unified_kinematic import _axis_angle

SHOULDERS = (16, 17)

ELBOWS = (18, 19)

WRISTS = (20, 21)

ARM_JOINTS = (*SHOULDERS, *ELBOWS, *WRISTS)

def _rotation_near(rotation, reference):
    """Choose an equivalent axis-angle with the shortest move from the input pose."""
    candidate = _axis_angle(rotation)
    axis = F.normalize(candidate, dim=-1)
    alternatives = torch.stack((candidate, candidate - 2.0 * torch.pi * axis, candidate + 2.0 * torch.pi * axis), dim=-2)
    nearest = (alternatives - reference[..., None, :]).square().sum(dim=-1).argmin(dim=-1)
    return alternatives.gather(-2, nearest[..., None, None].expand(*nearest.shape, 1, 3)).squeeze(-2)
