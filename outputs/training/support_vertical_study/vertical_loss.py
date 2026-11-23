"""Supervise fixed-foot heel and forefoot heights during a paired pose change."""

import torch
from torch.nn import functional as F


HEIGHT_SCALE_M = 0.025


def support_height_loss(predicted_pads, reference_pads, moving_right):
    """Match fixed-foot heights, with pads ordered left heel/toe, right heel/toe."""
    if predicted_pads.ndim != 3 or predicted_pads.shape[1:] != (4, 3) or not len(predicted_pads):
        raise ValueError("Expected nonempty N×4×3 predicted pads.")
    if reference_pads.shape != predicted_pads.shape:
        raise ValueError("Reference pads must match the predicted pad batch shape.")
    if moving_right.dtype != torch.bool or moving_right.shape != (len(predicted_pads),):
        raise ValueError("Expected one boolean for the moving side in each paired example.")

    # Both poses share the registered floor, so subtracting their scene Z
    # coordinates gives the ground-relative height error.
    z_error = predicted_pads[..., 2] - reference_pads[..., 2].detach()
    fixed_error = torch.where(moving_right.to(z_error.device)[:, None], z_error[:, :2], z_error[:, 2:])
    return F.smooth_l1_loss(fixed_error / HEIGHT_SCALE_M, torch.zeros_like(fixed_error), beta=.5)
