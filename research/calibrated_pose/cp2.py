"""Checkpoint-2 runtime features, shared calibration and grouped training."""

from __future__ import annotations

from collections import defaultdict

import numpy as np
import torch
from torch import nn

from calibrated_pose.contract import ObservationContract
from calibrated_pose.features import (
    cad_depth_feature, depth_sigma_mm, epipolar_distance, leave_one_view_out,
    offset_coordinates, offset_pixels, torso_frame,
)
from video_guided_pose.geometry.coarse import triangulate
from video_guided_pose.observations.keypoints import POINT_NAMES

FEATURE_DIM = 26
OFFSET_CAP = 0.20


def group_folds(rows, count=5):
    families = defaultdict(list)
    for row in rows:
        families[row["source_family"]].append(row["pose_id"])
    folds = [[] for _ in range(count)]
    for index, family in enumerate(sorted(families)):
        folds[index % count].extend(sorted(families[family]))
    return folds


class SharedCalibrator(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(FEATURE_DIM, 32), nn.GELU(),
                                 nn.Dropout(0.25), nn.Linear(32, 3))
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)

    def forward(self, features):
        raw = self.net(features)
        return torch.cat((OFFSET_CAP * torch.tanh(raw[..., :2]), raw[..., 2:]), dim=-1)


def simple_offset(local_targets, masks):
    """Training-only per-joint local mean, ignoring unsupported components."""
    targets = np.asarray(local_targets, dtype=float)
    valid = np.asarray(masks, dtype=bool)
    if targets.shape != valid.shape or targets.shape[-1] != 2:
        raise ValueError("local targets and masks must match (..., joints, 2)")
    numerator = np.where(valid, targets, 0).sum(axis=tuple(range(targets.ndim - 2)))
    denominator = valid.sum(axis=tuple(range(valid.ndim - 2)))
    return np.clip(np.divide(numerator, denominator, out=np.zeros_like(numerator),
                             where=denominator > 0), -OFFSET_CAP, OFFSET_CAP)


def apply_predictions(contract: ObservationContract, frames, prediction, *, offset=True, weight=True):
    """One immutable observation update shared by A triangulation and G1 fit."""
    prediction = np.asarray(prediction, dtype=float)
    if prediction.shape != (*contract.valid.shape, 3):
        raise ValueError("prediction shape mismatch")
    xy = contract.uv_px.copy()
    reliability = contract.raw_confidence.copy()
    for view in range(len(frames)):
        frame = frames[view]
        for joint in range(len(POINT_NAMES)):
            if not contract.valid[view, joint]:
                reliability[view, joint] = 0
                continue
            if offset and frame["axis_valid"]:
                local = prediction[view, joint, :2].copy()
                local[0] = np.clip(local[0], -OFFSET_CAP, OFFSET_CAP)
                local[1] = np.clip(local[1], -OFFSET_CAP, OFFSET_CAP) if frame["sign_valid"] else 0
                xy[view, joint] += offset_pixels(frame, local)
            if weight:
                logit = float(np.clip(prediction[view, joint, 2], -20, 20))
                factor = 0.25 + 1.5 / (1 + np.exp(-logit))
                reliability[view, joint] = np.clip(contract.raw_confidence[view, joint] * factor,
                                                    0.05, 1.0)
    return ObservationContract(contract.cameras, xy, contract.valid.copy(),
                               contract.raw_confidence.copy(), reliability)


def runtime_features(contract, vertices, faces):
    """Compile a single case from detector, camera, and original CAD only."""
    cameras = contract.cameras
    raw = triangulate(list(cameras), contract.uv_px, contract.final_reliability,
                      contract.effective_valid())
    frames = [torso_frame(contract.uv_px[v], contract.valid[v])
              for v in range(len(cameras))]
    features = np.zeros((*contract.valid.shape, FEATURE_DIM), dtype=np.float32)
    for view, camera in enumerate(cameras):
        for joint, name in enumerate(POINT_NAMES):
            vector = features[view, joint]
            vector[joint] = 1
            if not contract.valid[view, joint]:
                continue
            frame = frames[view]
            if frame["axis_valid"]:
                from calibrated_pose.features import frame_coordinates
                along, across = frame_coordinates(frame, contract.uv_px[view, joint])
                vector[12:14] = np.clip([along, across], -3, 3)
            vector[14:17] = [frame["axis_valid"], frame["sign_valid"],
                             contract.raw_confidence[view, joint]]
            loo = leave_one_view_out(contract, view, joint)
            vector[17:20] = [loo["status"] == "observed",
                             loo["status"] == "degenerate_predictor",
                             loo["status"] == "insufficient_predictors"]
            vector[20] = np.clip((loo["residual_px"] or 0) / 50, 0, 5)
            vector[21] = np.clip((loo["sigma3d_mm"] or 0) / 150, 0, 5)
            vector[22] = np.clip((loo["epipolar_px"] or 0) / 20, 0, 5)
            point = raw[name]["point_m"]
            support = [c for c in cameras if c.id in raw[name]["support"]]
            sigma = depth_sigma_mm(support, point, camera)
            depth = cad_depth_feature(camera, contract.uv_px[view, joint], point,
                                      vertices, faces, sigma)
            if depth["valid"]:
                vector[23:26] = [np.clip(depth["delta_mm"] / 100, -5, 5),
                                 np.clip(depth["sigma_depth_mm"] / 150, 0, 5), 1]
    return features, frames, raw


def supervised_targets(contract, frames, truth_joints, joint_ids):
    """Training/scoring side only. Never called by runtime inference."""
    target = np.zeros((*contract.valid.shape, 3), dtype=np.float32)
    mask = np.zeros_like(target, dtype=bool)
    pixel_errors = np.full(contract.valid.shape, np.nan, dtype=float)
    reference_uv = np.full_like(contract.uv_px, np.nan, dtype=float)
    capped = 0
    for view, camera in enumerate(contract.cameras):
        frame = frames[view]
        for joint, body_joint in enumerate(joint_ids):
            if not contract.valid[view, joint]:
                continue
            projected, depth = camera.project(truth_joints[body_joint])
            if depth <= 0 or not np.isfinite(projected).all():
                continue
            delta = projected - contract.uv_px[view, joint]
            reference_uv[view, joint] = projected
            error = float(np.linalg.norm(delta))
            pixel_errors[view, joint] = error
            target[view, joint, 2] = np.clip(1 / (1 + error / 9), 0.05, 1)
            mask[view, joint, 2] = True
            if frame["axis_valid"]:
                local = offset_coordinates(frame, delta)
                capped += int(np.any(np.abs(local) > OFFSET_CAP))
                target[view, joint, :2] = np.clip(local, -OFFSET_CAP, OFFSET_CAP)
                mask[view, joint, 0] = True
                mask[view, joint, 1] = frame["sign_valid"]
    return target, mask, pixel_errors, capped, reference_uv


def train_model(features, targets, masks, pose_ids, selected_poses, *, seed, steps,
                batch_slots=128):
    torch.manual_seed(seed)
    np.random.seed(seed)
    selected = np.isin(pose_ids, list(selected_poses))
    valid = selected & masks[:, 2]
    indices = np.flatnonzero(valid)
    if len(indices) == 0:
        raise ValueError("no supervised observations")
    model = SharedCalibrator()
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.001, weight_decay=0.05)
    tensor_x = torch.from_numpy(features[indices]).float()
    tensor_y = torch.from_numpy(targets[indices]).float()
    tensor_m = torch.from_numpy(masks[indices]).float()
    rng = np.random.default_rng(seed)
    snapshots = {0: {key: value.detach().clone() for key, value in model.state_dict().items()}}
    trace = []
    for step in range(1, steps + 1):
        batch = rng.choice(len(indices), size=min(batch_slots, len(indices)), replace=False)
        model.train()
        pred = model(tensor_x[batch])
        m = tensor_m[batch]
        offset_loss = torch.nn.functional.smooth_l1_loss(pred[:, :2], tensor_y[batch, :2],
                                                         reduction="none", beta=0.03)
        offset_loss = (offset_loss * m[:, :2]).sum() / m[:, :2].sum().clamp(min=1)
        q_loss = torch.nn.functional.binary_cross_entropy_with_logits(
            pred[:, 2], tensor_y[batch, 2], reduction="none")
        q_loss = (q_loss * m[:, 2]).sum() / m[:, 2].sum().clamp(min=1)
        loss = offset_loss + 0.2 * q_loss
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        if step in (1, 50, 150, 300) or step == steps:
            trace.append({"step": step, "loss": float(loss.detach()),
                          "offset_loss": float(offset_loss.detach()),
                          "quality_loss": float(q_loss.detach())})
        if step in (50, 150, 300):
            snapshots[step] = {key: value.detach().clone()
                               for key, value in model.state_dict().items()}
    return snapshots, trace
