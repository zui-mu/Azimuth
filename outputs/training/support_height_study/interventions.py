"""Teach the changed foot to follow its target while preserving the other foot."""
from statistics import median

import torch
from torch.nn import functional as F


_DISPLACEMENT_SCALE_M = 0.025
_MIN_REFERENCE_M = 0.010
_PASS_RATIO = 0.5


def _movement(base_pads, swapped_pads, reference_from, reference_to, side):
    """Extract the intended and fixed feet from paired scene-frame pad coordinates."""
    if base_pads.ndim != 3 or base_pads.shape[1:] != (4, 3) or not len(base_pads):
        raise ValueError("Expected a nonempty N×4×3 batch of left and right foot pads.")
    if any(pads.shape != base_pads.shape for pads in (swapped_pads, reference_from, reference_to)):
        raise ValueError("Each pad batch must match the base batch shape.")
    if side.dtype != torch.bool or side.shape != (len(base_pads),):
        raise ValueError("Expected one boolean side per pair (False=left, True=right).")
    moving_pad = side.to(base_pads.device)[:, None] == (torch.arange(4, device=base_pads.device) >= 2)
    movement = swapped_pads - base_pads
    reference = reference_to - reference_from
    return (movement[moving_pad].reshape(-1, 2, 3),
            reference[moving_pad].reshape(-1, 2, 3),
            movement[~moving_pad].reshape(-1, 2, 3))


def pair_penalty(base_pads, swapped_pads, reference_from, reference_to, side):
    """Equal-weight Smooth L1 losses for intended displacement and fixed-pad drift."""
    moving, target, fixed = _movement(base_pads, swapped_pads, reference_from, reference_to, side)
    moved_error = F.smooth_l1_loss(moving / _DISPLACEMENT_SCALE_M, target / _DISPLACEMENT_SCALE_M, beta=.5)
    fixed_error = F.smooth_l1_loss(fixed / _DISPLACEMENT_SCALE_M, torch.zeros_like(fixed), beta=.5)
    return moved_error + fixed_error


@torch.no_grad()
def response_metrics(base_pads, swapped_pads, reference_from, reference_to, side):
    """Score response using its signed projection onto the reference displacement."""
    moving, target, fixed = _movement(base_pads, swapped_pads, reference_from, reference_to, side)
    observed_m = moving.norm(dim=-1).mean(1)
    reference_m = target.norm(dim=-1).mean(1)
    drift_m = fixed.norm(dim=-1).mean(1)
    error_m = (moving - target).norm(dim=-1).mean(1)
    eligible = reference_m > _MIN_REFERENCE_M
    reference_energy = target.square().sum(dim=(1, 2))
    ratios = (moving * target).sum(dim=(1, 2)) / reference_energy.masked_fill(~eligible, 1.)
    passes = eligible & (ratios >= _PASS_RATIO)
    cases = [
        dict(side="right" if right else "left", eligible=usable, passes=passed,
             ratio=ratio if usable else None, reference_mm=1000. * ref,
             changed_pad_response_mm=1000. * changed, fixed_pad_drift_mm=1000. * drift,
             changed_pad_error_mm=1000. * error)
        for right, usable, passed, ratio, ref, changed, drift, error in zip(
            side.tolist(), eligible.tolist(), passes.tolist(), ratios.tolist(), reference_m.tolist(),
            observed_m.tolist(), drift_m.tolist(), error_m.tolist(), strict=True,
        )
    ]
    scored = ratios[eligible].tolist()
    return dict(pairs=len(cases), eligible=int(eligible.sum()), passes=int(passes.sum()),
                median_ratio=median(scored) if scored else None,
                reference_mm=float(reference_m.mean()) * 1000.,
                changed_pad_response_mm=float(observed_m.mean()) * 1000.,
                fixed_pad_drift_mm=float(drift_m.mean()) * 1000.,
                changed_pad_error_mm=float(error_m.mean()) * 1000.,
                cases=cases)
