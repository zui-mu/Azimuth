"""Calibrated spatial evidence for the three-view SMPL-X pose initializer."""

from math import cos, radians

import torch
from torch import nn
from torch.nn import functional as F

from azimuth.training.pose_net import MultiViewPose, OUTPUT_DIM
from azimuth.training.pose_train import EVAL_JOINTS


def _camera_parameters(cameras):
    rotation = cameras[..., :9].reshape(*cameras.shape[:-1], 3, 3)
    translation = cameras[..., 9:12]
    focal = cameras[..., 12:14]
    principal_point = cameras[..., 14:16]
    return rotation, translation, focal, principal_point


def project_joints(joints, cameras):
    """Project B×J×3 chair-frame joints to B×V×J×2 normalized image coordinates."""
    rotation, translation, focal, principal_point = _camera_parameters(cameras)
    camera_points = torch.einsum('bvcd,bjd->bvjc', rotation, joints) + translation[:, :, None]
    depth = camera_points[..., 2]
    epsilon = 1e-6
    safe_depth = torch.where(depth < 0, depth.clamp_max(-epsilon), depth.clamp_min(epsilon))
    pixels = focal[:, :, None] * (camera_points[..., :2] / safe_depth[..., None]) + principal_point[:, :, None]
    return pixels, depth


def triangulate_joints(pixels, cameras, confidence, *, min_parallax_deg=2.0):
    """Fit chair-frame points to weighted viewing rays, treating zero weights as absent.

    Return finite zeros for points with insufficient supporting views, near-parallel
    rays, or a nonpositive depth in any of their supporting cameras.
    """
    rotation, translation, focal, principal_point = _camera_parameters(cameras)
    finite_pixels = torch.isfinite(pixels).all(dim=-1)
    usable = finite_pixels & torch.isfinite(confidence) & (confidence > 0)
    weights = torch.where(usable, confidence, 0.)
    weights = weights / weights.sum(dim=1, keepdim=True).clamp_min(1e-6)
    pixels = torch.where(finite_pixels[..., None], pixels, principal_point[:, :, None])

    xy = (pixels - principal_point[:, :, None]) / focal[:, :, None]
    camera_rays = torch.cat((xy, torch.ones_like(xy[..., :1])), dim=-1)
    chair_rays = F.normalize(torch.einsum('bvcd,bvjc->bvjd', rotation, camera_rays), dim=-1)
    centers = -torch.einsum('bvcd,bvc->bvd', rotation, translation)

    paired = usable[:, :, None] & usable[:, None, :]
    ray_cosines = torch.einsum('bvjc,bwjc->bvwj', chair_rays, chair_rays).abs()
    separated = (paired & (ray_cosines < cos(radians(min_parallax_deg)))).any(dim=(1, 2))

    # I - d d^T removes the component along a unit ray d. The least-squares
    # system minimizes the weighted perpendicular distances to the rays.
    identity = torch.eye(3, device=pixels.device, dtype=pixels.dtype)
    projectors = identity - chair_rays[..., :, None] * chair_rays[..., None, :]
    weighted = projectors * weights[..., None, None]
    normal = weighted.sum(dim=1) + 1e-5 * identity
    target = torch.einsum('bvjcd,bvd->bjc', weighted, centers)
    points = torch.linalg.solve(normal, target[..., None]).squeeze(-1)

    depths = torch.einsum('bvc,bjc->bvj', rotation[:, :, 2], points) + translation[:, :, 2, None]
    valid = separated & ((depths > .02) | ~usable).all(dim=1) & torch.isfinite(points).all(dim=-1)
    return torch.where(valid[..., None], points, 0.), valid


class GeometryPose(MultiViewPose):
    """Regress SMPL-X parameters from RGB and triangulated image observations."""

    def __init__(self):
        super().__init__()
        joints = len(EVAL_JOINTS)
        self.heatmaps = nn.Sequential(
            nn.Conv2d(28, 48, kernel_size=3, padding=1),
            nn.GELU(),
            nn.Conv2d(48, joints, kernel_size=1),
        )
        self.visibility = nn.Linear(96, joints)
        self.geometry_residual = nn.Sequential(nn.Linear(joints * 4, 96), nn.GELU(), nn.Linear(96, OUTPUT_DIM))
        nn.init.zeros_(self.geometry_residual[-1].weight)
        nn.init.zeros_(self.geometry_residual[-1].bias)

    def forward(self, images, cameras, *, return_geometry=False):
        batch, views = images.shape[:2]
        spatial = self.encoder[:6](images.flatten(0, 1))
        features = self.encoder[6:](spatial).reshape(batch, views, -1)
        fused = self.view(torch.cat((features, cameras), dim=-1)).mean(dim=1)
        raw = self.regressor(fused)

        heatmap_logits = self.heatmaps(spatial).unflatten(0, (batch, views))
        height, width = heatmap_logits.shape[-2:]
        probabilities = heatmap_logits.flatten(-2).softmax(dim=-1).unflatten(-1, (height, width))
        x_centers = (torch.arange(width, dtype=probabilities.dtype, device=images.device) + .5) / width
        y_centers = (torch.arange(height, dtype=probabilities.dtype, device=images.device) + .5) / height
        x = (probabilities.sum(dim=-2) * x_centers).sum(dim=-1)
        y = (probabilities.sum(dim=-1) * y_centers).sum(dim=-1)
        pixels = torch.stack((x, y), dim=-1)
        confidence_logits = self.visibility(features)
        confidence = confidence_logits.sigmoid()
        points, valid = triangulate_joints(pixels, cameras, torch.where(confidence >= .2, confidence, 0.))

        geometry_features = torch.cat((points.clamp(-2., 2.), valid[..., None].to(points.dtype)), dim=-1)
        residual = self.geometry_residual(geometry_features.flatten(1))
        raw = raw + torch.where(valid.any(dim=-1, keepdim=True), residual, 0.)
        if not return_geometry:
            return raw
        return raw, {
            'heatmap_logits': heatmap_logits,
            'pixels': pixels,
            'confidence_logits': confidence_logits,
            'joints': points,
            'valid': valid,
        }
