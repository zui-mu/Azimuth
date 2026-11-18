"""Training-only metric supervision for matched sets of landmark heatmaps."""

import torch
from torch.nn import functional as F

from azimuth.training.geometry_pose_net import project_joints, triangulate_joints
from azimuth.training.upper_body_net import decode_pixels


METRIC_WEIGHT = .20
REPROJECTION_WEIGHT = .10
MIN_PARALLAX_DEG = 5.


def multiview_loss(logits, cameras, world_points, ray_support):
    """Compare triangulated heatmap positions with metric labels and their own rays.

    Coordinates are normalized to each calibrated image crop. ``world_points``
    are in chair-frame metres. ``ray_support`` is a supervised visibility mask
    and does not depend on predicted visibility or its learned confidence.
    """
    if (logits.ndim != 5 or logits.shape[1:3] != (3, 10)
            or cameras.shape != (*logits.shape[:2], 16)
            or world_points.shape != (logits.shape[0], 10, 3)
            or ray_support.shape != logits.shape[:3]):
        raise ValueError('Expected B×3×10 heatmaps, B×3 cameras, and ten labelled world points')

    # Keep the training decoder aligned to the checkpoint's inference decoder.
    pixels = decode_pixels(logits)
    with torch.no_grad():
        truth, depth = project_joints(world_points, cameras)
        in_frame = ((truth >= 0.) & (truth < 1.)).all(dim=-1) & (depth > .02)
        supported = ray_support.bool() & in_frame
        weights = supported.to(pixels.dtype)
        _, label_valid = triangulate_joints(truth, cameras, weights, min_parallax_deg=MIN_PARALLAX_DEG)

    first, _ = triangulate_joints(pixels, cameras, weights, min_parallax_deg=MIN_PARALLAX_DEG)
    projected, _ = project_joints(first, cameras)
    residuals = (projected - pixels).norm(dim=-1).detach()
    robust = weights * (.025 / residuals.clamp_min(.025))
    points, valid = triangulate_joints(pixels, cameras, robust, min_parallax_deg=MIN_PARALLAX_DEG)
    usable = label_valid & valid

    # Heel and forefoot stations matter most for contact. Tighten the vertical scale.
    station_weights = pixels.new_tensor([1.] * 6 + [2.] * 4)
    metric_weights = station_weights * usable
    metric_residual = torch.where(usable[..., None], points - world_points, 0.)
    metric_residual = (metric_residual / pixels.new_tensor([.05, .05, .025])).clamp(-8., 8.)
    metric_error = F.smooth_l1_loss(metric_residual, torch.zeros_like(metric_residual),
                                    beta=.2, reduction='none').mean(-1)
    metric = (metric_error * metric_weights).sum() / metric_weights.sum().clamp_min(1.)

    projected, _ = project_joints(points, cameras)
    useful_rays = supported & usable[:, None]
    reprojection_weights = useful_rays * station_weights
    reprojection_residual = torch.where(useful_rays[..., None], projected - pixels, 0.)
    reprojection_residual = (reprojection_residual / .02).clamp(-8., 8.)
    reprojection_error = F.smooth_l1_loss(reprojection_residual, torch.zeros_like(reprojection_residual),
                                          beta=.2, reduction='none').mean(-1)
    reprojection = (reprojection_error * reprojection_weights).sum() / reprojection_weights.sum().clamp_min(1.)
    loss = METRIC_WEIGHT * metric + REPROJECTION_WEIGHT * reprojection
    return loss, {'metric': metric, 'reprojection': reprojection, 'triangulated': usable.sum()}
