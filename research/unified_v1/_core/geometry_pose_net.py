"""Frozen inference subset of geometry_pose_net.py."""

from math import cos, radians

import torch

from torch.nn import functional as F

def _camera_parameters(cameras):
    rotation = cameras[..., :9].reshape(*cameras.shape[:-1], 3, 3)
    translation = cameras[..., 9:12]
    focal = cameras[..., 12:14]
    principal_point = cameras[..., 14:16]
    return (rotation, translation, focal, principal_point)

def triangulate_joints(pixels, cameras, confidence, *, min_parallax_deg=2.0):
    """Fit chair-frame points to weighted viewing rays, treating zero weights as absent.

    Return finite zeros for points with insufficient supporting views, near-parallel
    rays, or a nonpositive depth in any of their supporting cameras.
    """
    rotation, translation, focal, principal_point = _camera_parameters(cameras)
    finite_pixels = torch.isfinite(pixels).all(dim=-1)
    usable = finite_pixels & torch.isfinite(confidence) & (confidence > 0)
    weights = torch.where(usable, confidence, 0.0)
    weights = weights / weights.sum(dim=1, keepdim=True).clamp_min(1e-06)
    pixels = torch.where(finite_pixels[..., None], pixels, principal_point[:, :, None])
    xy = (pixels - principal_point[:, :, None]) / focal[:, :, None]
    camera_rays = torch.cat((xy, torch.ones_like(xy[..., :1])), dim=-1)
    chair_rays = F.normalize(torch.einsum('bvcd,bvjc->bvjd', rotation, camera_rays), dim=-1)
    centers = -torch.einsum('bvcd,bvc->bvd', rotation, translation)
    paired = usable[:, :, None] & usable[:, None, :]
    ray_cosines = torch.einsum('bvjc,bwjc->bvwj', chair_rays, chair_rays).abs()
    separated = (paired & (ray_cosines < cos(radians(min_parallax_deg)))).any(dim=(1, 2))
    identity = torch.eye(3, device=pixels.device, dtype=pixels.dtype)
    projectors = identity - chair_rays[..., :, None] * chair_rays[..., None, :]
    weighted = projectors * weights[..., None, None]
    normal = weighted.sum(dim=1) + 1e-05 * identity
    target = torch.einsum('bvjcd,bvd->bjc', weighted, centers)
    points = torch.linalg.solve(normal, target[..., None]).squeeze(-1)
    depths = torch.einsum('bvc,bjc->bvj', rotation[:, :, 2], points) + translation[:, :, 2, None]
    valid = separated & ((depths > 0.02) | ~usable).all(dim=1) & torch.isfinite(points).all(dim=-1)
    return (torch.where(valid[..., None], points, 0.0), valid)
