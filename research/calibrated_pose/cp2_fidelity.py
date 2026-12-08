"""Fixed-support geometry and a fidelity-regularized CP2 training loop."""

from __future__ import annotations

from copy import deepcopy

import numpy as np
import torch
from torch.nn import functional as F

from azimuth.geometry import dlt
from calibrated_pose.cp2 import SharedCalibrator, apply_predictions


def apply_fidelity_offsets(contract, frames, prediction, cap=.10):
    """Use only bounded 2-D offsets; preserve detector weights for G1."""
    prediction = np.array(prediction, dtype=float, copy=True)
    prediction[..., :2] = np.clip(prediction[..., :2], -cap, cap)
    return apply_predictions(contract, frames, prediction, offset=True, weight=False)


def fixed_refit_joint(cameras, pixels, weights, support, min_parallax_deg=2.5):
    """Refit corrected pixels on Raw_A's exact support, without re-voting."""
    result = {"status": "insufficient_views", "point_m": None,
              "support": [], "parallax_deg": None, "rmse_px": None,
              "fixed_support": list(support), "max_support_residual_px": None}
    if len(support) < 2:
        return result
    by_id = {c.id: c for c in cameras}
    if any(name not in by_id or name not in pixels or name not in weights
           or not np.isfinite(pixels[name]).all() or not np.isfinite(weights[name])
           or weights[name] <= 0 for name in support):
        result["status"] = "invalid_fixed_support"
        return result
    used = [(by_id[name], np.asarray(pixels[name], dtype=float)) for name in support]
    rays = [camera.ray(pixel) for camera, pixel in used]
    angles = [float(np.degrees(np.arccos(np.clip(abs(a @ b), -1, 1))))
              for i, a in enumerate(rays) for b in rays[i + 1:]]
    angle = max(angles)
    if angle < min_parallax_deg:
        result["status"] = "low_parallax"
        return result
    point = dlt(used, weights)
    if point is None or not np.isfinite(point).all():
        result["status"] = "singular_fixed_support"
        return result
    residuals = []
    for camera, pixel in used:
        projected, depth = camera.project(point)
        if depth <= 0 or not np.isfinite(projected).all():
            result["status"] = "nonpositive_depth"
            return result
        residuals.append(float(np.linalg.norm(projected - pixel)))
    result.update(status="observed", point_m=point.tolist(), support=list(support),
                  parallax_deg=angle,
                  rmse_px=float(np.sqrt(np.mean(np.square(residuals)))),
                  max_support_residual_px=max(residuals))
    return result


def fixed_refit_all(cameras, xy, raw_conf, valid, raw_results, names):
    out = {}
    for joint, name in enumerate(names):
        support = raw_results[name]["support"]
        per_pixel = {c.id: xy[i, joint] for i, c in enumerate(cameras) if valid[i, joint]}
        per_weight = {c.id: float(raw_conf[i, joint]) for i, c in enumerate(cameras)
                      if valid[i, joint]}
        out[name] = fixed_refit_joint(cameras, per_pixel, per_weight, support)
    return out


def refit_or_raw(cameras, original_xy, corrected_xy, raw_conf, valid,
                 raw_results, names):
    """Preserve Raw_A exactly at zero offset; otherwise refit its fixed support.

    Raw_A conditionally keeps its pair-consensus point if a DLT refit changes
    the voting set. Repeating DLT at zero offset would silently change A.
    """
    if np.array_equal(original_xy, corrected_xy):
        return raw_results
    return fixed_refit_all(cameras, corrected_xy, raw_conf, valid, raw_results, names)


def select_checkpoint(scores, raw_pelvis_median, raw_relative21_median):
    eligible = {step: item for step, item in scores.items() if item["completed"] == 20}
    if not eligible:
        raise ValueError("no 20/20 OOF checkpoint")
    return min(eligible, key=lambda step: (
        eligible[step]["pelvis_median"] / raw_pelvis_median +
        eligible[step]["relative21_median"] / raw_relative21_median +
        0.5 * max(0, eligible[step]["max_relative21_regression"]) / 20,
        step))


def train_one(features, targets, masks, names, train_cases, *, steps=150, seed=1701):
    """One fixed CPU FP32 run; returns 0/50/150 snapshots and loss trace."""
    torch.manual_seed(seed)
    np.random.seed(seed)
    valid = np.isin(names, list(train_cases)) & masks[:, 2]
    indices = np.flatnonzero(valid)
    if len(indices) == 0:
        raise ValueError("no supervised train slots")
    model = SharedCalibrator()
    optimizer = torch.optim.AdamW(model.parameters(), lr=.001, weight_decay=.05)
    x = torch.from_numpy(features[indices]).float()
    y = torch.from_numpy(targets[indices]).float()
    m = torch.from_numpy(masks[indices]).float()
    rng = np.random.default_rng(seed)
    snapshots = {0: deepcopy(model.state_dict())}
    trace = []
    for step in range(1, steps + 1):
        batch = rng.choice(len(indices), size=min(128, len(indices)), replace=False)
        model.train()
        pred = model(x[batch])
        mask = m[batch]
        offsets = F.smooth_l1_loss(pred[:, :2], y[batch, :2], reduction="none", beta=.03)
        denom = mask[:, :2].sum().clamp(min=1)
        offset_loss = (offsets * mask[:, :2]).sum() / denom
        quality = F.binary_cross_entropy_with_logits(pred[:, 2], y[batch, 2], reduction="none")
        quality_loss = (quality * mask[:, 2]).sum() / mask[:, 2].sum().clamp(min=1)
        fidelity = (pred[:, :2].square() * mask[:, :2]).sum() / denom
        loss = offset_loss + .2 * quality_loss + .25 * fidelity
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        if step in (1, 50, 150):
            trace.append({"step": step, "total": float(loss.detach()),
                          "offset": float(offset_loss.detach()),
                          "quality": float(quality_loss.detach()),
                          "fidelity": float(fidelity.detach())})
        if step in (50, 150):
            snapshots[step] = deepcopy(model.state_dict())
    return snapshots, trace
