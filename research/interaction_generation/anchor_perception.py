"""Single-view contact observations and furniture-frame placement primitives."""

import numpy as np
import torch
from scipy.spatial.transform import Rotation
from torch import nn
from torch.nn import functional as F


PARTS = ("left_palm", "right_palm", "left_sole", "right_sole", "pelvis")
GRID = 32


def finite_hits(camera, pixels, triangles):
    """Intersect pixel rays with original triangles, keeping the first positive hit."""
    k, r, t = (np.asarray(camera[key]) for key in ("K", "R", "t"))
    center = -r.T @ t
    rays = np.c_[pixels, np.ones(len(pixels))] @ np.linalg.inv(k).T @ r
    a, b, c = np.asarray(triangles, dtype=float).transpose(1, 0, 2)
    ab, ac = b - a, c - a
    p = np.cross(rays[:, None, :], ac)
    det = np.einsum("nki,ki->nk", p, ab)
    keep = np.abs(det) > 1e-10
    det = np.where(keep, det, 1.)
    offset = center - a
    u = np.einsum("nki,ki->nk", p, offset) / det
    q = np.cross(offset, ab)
    v = rays @ q.T / det
    distance = np.sum(ac * q, axis=1) / det
    distance = np.where(keep & (u >= -1e-8) & (v >= -1e-8) & (u + v <= 1.00000001)
                        & (distance > 0), distance, np.inf)
    best = distance.min(axis=1)
    result = np.full((len(rays), 3), np.nan)
    valid = np.isfinite(best)
    result[valid] = center + best[valid, None] * rays[valid]
    return result


def placement(points, targets, weights, allow_yaw):
    """Fit a world translation and, with sufficient leverage, a bounded yaw."""
    source_center = np.average(points, axis=0, weights=weights)
    target_center = np.average(targets, axis=0, weights=weights)
    source = (points - source_center)[:, :2]
    target = (targets - target_center)[:, :2]
    yaw = 0.
    if allow_yaw and np.max(np.linalg.norm(source, axis=1)) >= .04:
        cross = source[:, 0] * target[:, 1] - source[:, 1] * target[:, 0]
        dot = (source * target).sum(axis=1)
        yaw = float(np.clip(np.arctan2(weights @ cross, weights @ dot), -.26, .26))
    rotation = Rotation.from_rotvec([0, 0, yaw])
    return target_center - rotation.apply(source_center), yaw


def localization_loss(logits, targets, supervised):
    pixel = F.binary_cross_entropy_with_logits(logits.float(), targets.float(), reduction="none")
    per_part = (pixel * (1 + 12 * targets)).mean(dim=(-1, -2))
    return (per_part * supervised).sum() / supervised.sum().clamp_min(1)


class AnchorHead(nn.Module):
    """Shared local encoder and heads for each anatomical part."""

    def __init__(self, channels, context, surfaces):
        super().__init__()
        self.part = nn.Embedding(len(PARTS), 8)
        self.context = nn.Sequential(nn.Linear(context + 8, 64), nn.ReLU(), nn.Linear(64, 32))
        self.local = nn.Sequential(nn.Conv2d(channels, 32, 3, padding=1), nn.GroupNorm(4, 32), nn.ReLU(),
                                   nn.Conv2d(32, 32, 3, padding=1), nn.GroupNorm(4, 32), nn.ReLU())
        self.summary = nn.Sequential(nn.Linear(32 * 3, 64), nn.ReLU())
        self.visibility = nn.Linear(64, 3)
        self.relation = nn.Linear(64, 3)
        self.surface = nn.Linear(64, surfaces)
        self.heat = nn.Sequential(nn.Conv2d(64, 32, 3, padding=1), nn.ReLU(), nn.Conv2d(32, 1, 1))

    def forward(self, local, context, part):
        visual = self.local(local)
        context = self.context(torch.cat([context, self.part(part)], dim=1))
        summary = self.summary(torch.cat([visual.mean((2, 3)), visual.amax((2, 3)), context], dim=1))
        tiled = context[:, :, None, None].expand_as(visual)
        return dict(visibility=self.visibility(summary), relation=self.relation(summary),
                    surface=self.surface(summary), heat=self.heat(torch.cat([visual, tiled], dim=1))[:, 0])
