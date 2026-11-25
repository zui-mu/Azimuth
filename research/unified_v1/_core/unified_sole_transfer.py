"""Frozen inference subset of unified_sole_transfer.py."""

import torch

from torch import nn

from torch.nn import functional as F

def _unit(vector, fallback):
    length = vector.norm(dim=-1, keepdim=True)
    return torch.where(length > 1e-06, vector / length.clamp_min(1e-06), fallback)

def _station_geometry(stations, floor):
    if stations.ndim != 4 or stations.shape[1:] != (2, 2, 3) or floor.shape != (len(stations),):
        raise ValueError('Expected heel/forefoot stations [B, 2, 2, 3] and a floor [B]')
    if not stations.is_floating_point():
        raise ValueError('Expected floating-point scene coordinates in metres')
    delta = stations[:, :, 1] - stations[:, :, 0]
    midpoint = stations.mean(dim=2)
    forward = _unit(delta, stations.new_tensor([0.0, 1.0, 0.0]))
    x = stations.new_tensor([1.0, 0.0, 0.0]).expand_as(forward)
    z = stations.new_tensor([0.0, 0.0, 1.0]).expand_as(forward)
    lateral_fallback = F.normalize(x - (x * forward).sum(-1, keepdim=True) * forward, dim=-1)
    lateral = _unit(torch.linalg.cross(forward, z), lateral_fallback)
    up = torch.linalg.cross(lateral, forward)
    basis = torch.stack((lateral, forward, up), dim=-1)
    slope = torch.atan2(delta[..., 2], delta[..., :2].norm(dim=-1).clamp_min(1e-06))
    features = torch.stack((delta.norm(dim=-1), slope, midpoint[..., 2] - floor.to(stations)[:, None]), dim=-1)
    return (midpoint, basis, features)

def _rotation(two_columns):
    raw_first, raw_second = two_columns.unflatten(-1, (3, 2)).unbind(dim=-1)
    first = _unit(raw_first, two_columns.new_tensor([1.0, 0.0, 0.0]))
    second = raw_second - (raw_second * first).sum(dim=-1, keepdim=True) * first
    fallback = F.one_hot(first.abs().argmin(dim=-1), num_classes=3).to(first)
    fallback = F.normalize(fallback - (fallback * first).sum(dim=-1, keepdim=True) * first, dim=-1)
    second = _unit(second, fallback)
    return torch.stack((first, second, torch.linalg.cross(first, second)), dim=-1)

def _design(features, center, scale):
    return torch.cat((torch.ones_like(features[..., :1]), (features - center) / scale), dim=-1)

class SoleTransfer(nn.Module):
    """A ridge-calibrated transfer with gradients to observed stations in forward.

    Heel and forefoot give a direction, but their line does not measure roll. The
    fitted local rotation estimates the remaining orientation from reference poses.
    """

    def __init__(self, center, scale, coefficients):
        super().__init__()
        self.register_buffer('center', center)
        self.register_buffer('scale', scale)
        self.register_buffer('coefficients', coefficients)

    def forward(self, stations, floor):
        """Return scene ankle positions [B, 2, 3] and proper frames [B, 2, 3, 3]."""
        midpoint, basis, features = _station_geometry(stations, floor)
        design = _design(features, self.center.to(features), self.scale.to(features))
        values = torch.einsum('bsi,sio->bso', design, self.coefficients.to(features))
        offset = (basis @ values[..., :3, None]).squeeze(-1)
        return (midpoint + offset, basis @ _rotation(values[..., 3:]))
