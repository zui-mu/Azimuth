"""Contact and root supervision for normal registered three-view inputs."""

from math import radians, sin

import torch
from torch.nn import functional as F

from azimuth.body import axis_angle_to_matrix


HEIGHT_SCALE_M = .025
UP_SCALE = sin(radians(3.))


def _absolute_error(error, scale, weights=None):
    normalized = error / scale
    if weights is None:
        return F.smooth_l1_loss(normalized, torch.zeros_like(normalized), beta=.5)
    chosen = normalized[weights]
    total = F.smooth_l1_loss(chosen, torch.zeros_like(chosen), reduction="sum", beta=.5)
    return total / max(chosen.numel(), 1)


def relative_height_loss(predicted_pads, reference_pads, predicted_pelvis_z, reference_pelvis_z, support):
    """Match pelvis-to-pad heights and bilateral pad-height differences, in chair Z."""
    if predicted_pads.ndim != 3 or predicted_pads.shape[1:] != (4, 3):
        raise ValueError("Expected N×4×3 predicted pads in registered chair coordinates.")
    count = len(predicted_pads)
    if (reference_pads.shape != predicted_pads.shape
            or predicted_pelvis_z.shape != (count,) or reference_pelvis_z.shape != (count,)):
        raise ValueError("Expected matching pad batches and one scene-Z pelvis height per case.")
    if support.dtype != torch.bool or support.shape != (count, 2):
        raise ValueError("Expected an N×2 left/right support mask.")

    height_error = predicted_pads[..., 2] - reference_pads[..., 2].detach()
    pelvis_error = predicted_pelvis_z - reference_pelvis_z.detach()
    support = support.to(height_error.device)
    supported_pads = support.repeat_interleave(2, dim=1)
    pelvis_to_pad = _absolute_error(height_error - pelvis_error[:, None], HEIGHT_SCALE_M, supported_pads)
    bilateral = _absolute_error(height_error[:, :2] - height_error[:, 2:], HEIGHT_SCALE_M, support.all(dim=1))
    return .5 * (pelvis_to_pad + bilateral)


def root_anchor_loss(predicted_q, reference_q, predicted_t, reference_t, model_to_chair):
    """Match the root's tilt and registered translation while ignoring scene yaw."""
    count = len(predicted_q)
    if (not count or predicted_q.shape != (count, 55, 3) or reference_q.shape != predicted_q.shape
            or predicted_t.shape != (count, 3) or reference_t.shape != predicted_t.shape
            or model_to_chair.shape != (3, 3)):
        raise ValueError("Expected matching nonempty native SMPL-X poses, translations and a 3×3 chair basis.")

    basis = model_to_chair.to(predicted_q)
    world_up = basis[2]
    actual = axis_angle_to_matrix(predicted_q[:, 0])
    target = axis_angle_to_matrix(reference_q[:, 0].detach())
    tilt = _absolute_error(world_up @ (actual - target), UP_SCALE)
    translation = (predicted_t - reference_t.detach()) @ basis.T
    position = _absolute_error(translation, HEIGHT_SCALE_M)
    return .5 * (tilt + position)
