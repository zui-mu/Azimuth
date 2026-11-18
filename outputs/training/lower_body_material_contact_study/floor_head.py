"""Per-foot contact and height prediction for a calibrated three-view mesh."""

from itertools import combinations

import torch
from torch import nn
from torch.nn import functional as F

from azimuth.training.geometry_pose_net import project_joints, triangulate_joints


HEIGHT_SCALE = .05
LIFT_HEIGHT_M = .005


def sole_geometry(leg, prior, floor_z):
    """Read the left heel/toe and right heel/toe from the triangulation features."""
    joints = leg.reshape(-1, 10, 4)[:, 6:]
    points = prior[6:] + joints[..., :3] * .10
    heights = points[..., 2] - floor_z
    valid = joints[..., 3].bool() & (joints[..., :3].abs() < 3.).all(-1)
    return points, heights, valid


class FloorHead(nn.Module):
    """Predict normalized foot heights and decode unilateral lift categories."""

    def __init__(self, floor_z: float):
        super().__init__()
        self.floor_z = float(floor_z)
        self.features = nn.Sequential(
            nn.Linear(48 + 40 + 8, 64), nn.SiLU(), nn.Linear(64, 32), nn.SiLU(),
        )
        self.lift_score = nn.Linear(32, 2)
        self.height_residual = nn.Linear(32, 2)

    def forward(self, arm, leg, prior):
        _, height_m, valid = sole_geometry(leg, prior, self.floor_z)
        points = (height_m / HEIGHT_SCALE).clamp(-1., 2.)
        inputs = torch.cat((arm, leg, torch.where(valid, points, 0.), valid.to(leg.dtype)), dim=1)
        feature = self.features(inputs)
        foot_valid = valid.reshape(-1, 2, 2)
        lowest = points.masked_fill(~valid, torch.inf).reshape(-1, 2, 2).amin(-1)
        measured = torch.where(foot_valid.any(dim=-1), lowest, 0.)
        height = self.height_residual(feature) + .5 * measured
        lift_logits = self.lift_score(feature) + 4. * (height - LIFT_HEIGHT_M / HEIGHT_SCALE)
        categories = torch.cat((torch.zeros_like(lift_logits[:, :1]), lift_logits), dim=1)
        return categories, height

    def training_loss(self, arm, leg, prior, labels, heights_m):
        logits, height = self(arm, leg, prior)
        lifted = (heights_m > LIFT_HEIGHT_M).to(height.dtype)
        contact_loss = F.binary_cross_entropy_with_logits(logits[:, 1:], lifted)
        height_loss = F.smooth_l1_loss(height, heights_m / HEIGHT_SCALE, beta=.20)
        return F.cross_entropy(logits, labels) + .5 * contact_loss + 4. * height_loss


@torch.no_grad()
def floor_agreement(logits, normalized_height, leg, ankle_valid, pixels, confidence, cameras, prior, floor_z):
    """Check lift decisions against independent camera rays and the floor plane.

    Each raised foot needs evidence at both the heel and forefoot. A grounded
    foot needs a measured contact point. The metric margin combines a fixed
    3 mm floor with the spread from valid camera pairs and the second-best
    reprojection residual in metres. It is a consistency tolerance rather
    than a calibrated confidence interval.
    """
    if cameras.shape[1] < 2:
        return torch.zeros(len(logits), device=logits.device, dtype=torch.bool)
    points, clearance, valid = sole_geometry(leg, prior, floor_z)
    pixels = pixels[:, :, 6:]
    confidence = confidence[:, :, 6:]
    projected, depth = project_joints(points, cameras)
    offset = projected - pixels
    support = ((confidence >= .20) & ((pixels >= 0.) & (pixels < 1.)).all(-1)
               & (depth > .02) & (offset.norm(dim=-1) < .022))
    metric = (offset / cameras[:, :, None, 12:14]).norm(dim=-1) * depth
    two_ray_error = metric.masked_fill(~support, torch.inf).sort(dim=1).values[:, 1]
    pair_spread = torch.zeros_like(clearance)
    triangulated = torch.zeros_like(valid)
    for pair in combinations(range(cameras.shape[1]), 2):
        select = list(pair)
        weights = torch.where(support[:, select], confidence[:, select].square(), 0.)
        independent, ok = triangulate_joints(pixels[:, select], cameras[:, select], weights)
        deviation = (independent[..., 2] - points[..., 2]).abs()
        pair_spread = torch.maximum(pair_spread, torch.where(ok, deviation, 0.))
        triangulated |= ok
    tolerance = .003 + torch.maximum(two_ray_error, pair_spread)
    reliable = (valid & triangulated & (tolerance <= .020)).reshape(-1, 2, 2)
    clearance = clearance.reshape(-1, 2, 2)
    tolerance = tolerance.reshape(-1, 2, 2)
    grounded = (reliable & (clearance - tolerance <= LIFT_HEIGHT_M)
                & (clearance + tolerance >= -.010)).any(-1) & ankle_valid
    lifted = (reliable & (clearance - tolerance > LIFT_HEIGHT_M)).all(-1) & ankle_valid
    candidate_height = normalized_height * HEIGHT_SCALE
    measured_height, closest = clearance.min(dim=-1)
    measured_tolerance = tolerance.gather(-1, closest.unsqueeze(-1)).squeeze(-1)
    height_ok = ((candidate_height > LIFT_HEIGHT_M)
                 & ((candidate_height - measured_height).abs() <= .008 + measured_tolerance))
    agreements = torch.stack((grounded.all(-1),
                              lifted[:, 0] & grounded[:, 1] & height_ok[:, 0],
                              grounded[:, 0] & lifted[:, 1] & height_ok[:, 1]), dim=1)
    probability, category = logits.softmax(dim=-1).max(dim=-1)
    return agreements.gather(1, category[:, None]).squeeze(1) & (probability >= .50)
