"""Alternative fixed-foot supervision for the locked height experiment."""
from pathlib import Path
import sys

import torch
from torch.nn import functional as F

HEIGHT_STUDY = Path(__file__).resolve().parent.with_name("support_height_study")
sys.path.insert(0, str(HEIGHT_STUDY))

from interventions import _DISPLACEMENT_SCALE_M, _movement, pair_penalty


def absolute_pair_penalty(base_pads, swapped_pads, reference_from, reference_to, side):
    """Keep the lift displacement term and anchor the other heel and forefoot."""
    moving, target, _ = _movement(base_pads, swapped_pads, reference_from, reference_to, side)
    moved_error = F.smooth_l1_loss(moving / _DISPLACEMENT_SCALE_M,
                                   target / _DISPLACEMENT_SCALE_M, beta=.5)
    right_pad = torch.arange(4, device=swapped_pads.device) >= 2
    fixed_pad = side.to(swapped_pads.device)[:, None] != right_pad
    error = (swapped_pads - reference_to)[fixed_pad] / _DISPLACEMENT_SCALE_M
    fixed_error = F.smooth_l1_loss(error, torch.zeros_like(error), beta=.5)
    return moved_error + fixed_error
