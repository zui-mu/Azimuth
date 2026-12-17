"""Support-vertical independent loss symbol (R3-D migrated pure function).

Pure PyTorch function; provenance is recorded in the package README and
migration registry, with no I/O or historical module dependency.
"""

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

    z_error = predicted_pads[..., 2] - reference_pads[..., 2].detach()
    fixed_error = torch.where(moving_right.to(z_error.device)[:, None], z_error[:, :2], z_error[:, 2:])
    return F.smooth_l1_loss(fixed_error / HEIGHT_SCALE_M, torch.zeros_like(fixed_error), beta=.5)
