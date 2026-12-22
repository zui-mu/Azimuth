"""Local Correction exact supervision loss and difference losses."""

from __future__ import annotations

import torch
from torch.nn import functional as F

from azimuth.prediction.unified._core.local_calibration import OUTPUTS


def difference_loss(actual, expected, mask, pairs, scale):
    if not pairs:
        return actual.sum() * 0.
    start, end = (list(x) for x in zip(*pairs, strict=True))
    common = mask[start] & mask[end]
    expected = torch.where(torch.isfinite(expected), expected, 0.)
    error = ((actual[end] - actual[start]) - (expected[end] - expected[start])) / scale
    penalty = F.smooth_l1_loss(error, torch.zeros_like(error), reduction="none", beta=0.5)
    if penalty.ndim > common.ndim:
        penalty = penalty.mean(-1)
    return torch.where(common, penalty, 0.).sum() / common.sum().clamp_min(1)


def supervision(predictions, data, pairs=(), palm_pairs=(), weights=None):
    weights = {
        "foot_m": 1.0, "hand_m": 1.0, "palm_normal": 0.35, "pelvis_z_m": 0.65,
        "foot_pair_vertical": 0.45, "hand_pairs": 0.25,
    } if weights is None else weights
    masks, terms = {}, {}
    for key in OUTPUTS:
        actual, expected = predictions[key], data["target"][key]
        finite = torch.isfinite(expected)
        mask = data["coverage"][key] & (finite.all(dim=-1) if key != "pelvis_z_m" else finite)
        masks[key] = mask
        target = torch.where(finite, expected, 0.)
        if key == "palm_normal":
            error = 1. - (actual * target).sum(-1).clamp(-1., 1.)
        else:
            scale = {"foot_m": 0.012, "hand_m": 0.020, "pelvis_z_m": 0.015}[key]
            err = (actual - target) / scale
            error = F.smooth_l1_loss(err, torch.zeros_like(err), reduction="none", beta=0.5)
            if key == "foot_m":
                error = (error[..., 0] + error[..., 1] + 2. * error[..., 2]) / 4.
            elif key == "hand_m":
                error = error.mean(-1)
        terms[key] = torch.where(mask, error, 0.).sum() / mask.sum().clamp_min(1)
    foot_pair_loss = difference_loss(predictions["foot_m"][..., 2], data["target"]["foot_m"][..., 2],
                                     masks["foot_m"], pairs, 0.008)
    palm_pair_loss = difference_loss(predictions["hand_m"], data["target"]["hand_m"],
                                     masks["hand_m"], palm_pairs, 0.015)
    loss = (weights["foot_m"] * terms["foot_m"] + weights["hand_m"] * terms["hand_m"]
            + weights["palm_normal"] * terms["palm_normal"]
            + weights["pelvis_z_m"] * terms["pelvis_z_m"]
            + weights["foot_pair_vertical"] * foot_pair_loss
            + weights["hand_pairs"] * palm_pair_loss)
    details = {f"{name}_loss": float(value.detach()) for name, value in terms.items()}
    details.update(
        foot_count=int(masks["foot_m"].sum()), hand_count=int(masks["hand_m"].sum()),
        normal_count=int(masks["palm_normal"].sum()), pelvis_count=int(masks["pelvis_z_m"].sum()),
        pair_count=len(pairs), pair_loss=float(foot_pair_loss.detach()),
        palm_pair_count=len(palm_pairs), palm_pair_loss=float(palm_pair_loss.detach()),
    )
    return loss, details
