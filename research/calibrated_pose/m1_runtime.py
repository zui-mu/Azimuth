"""M1 online pose solver: Raw_A anchor plus a guarded calibration candidate.

The contour stage picks one of two candidate poses with a single observable
quantity: the visible mask IoU against the case silhouette. The Raw_A branch is
the frozen baseline and is also the explicit rollback target; the calibration
branch is the guarded, bounded-offset candidate.

Nothing here reads a ground-truth joint, mesh, or score. The receipt is designed
so an auditor can reconstruct the decision without any scoring data.
"""

from __future__ import annotations

import hashlib
import os
import time
from pathlib import Path

import numpy as np
import torch

from azimuth.fit import optimize
from azimuth.silhouette import SilhouetteFitter
from calibrated_pose.cp2 import apply_predictions, runtime_features
from calibrated_pose.cp2_run import predict
from calibrated_pose.cp2_revote_guard import (
    IOU_WIDTH, TIE_EPSILON, guarded_triangulation, mask_iou,
)
from calibrated_pose.features import torso_frame
from video_guided_pose.assets.roundtrip import forward
from video_guided_pose.geometry.coarse import initial_pose, triangulate
from video_guided_pose.observations.keypoints import JOINT_IDS, POINT_NAMES

POLICIES = ("raw_a", "m1")
DEFAULT_POLICY = "m1"
ENV_POLICY = "AZIMUTH_POSE_POLICY"
ASSET_DIR = Path(__file__).resolve().parent / "assets"
ASSET = ASSET_DIR / "calibrator_cp2_final.pt"
EXPECTED_WEIGHTS_SHA = "f2faaac3a673761c54e87e25b813db6217aaa1cc076ff870b77265bd80eaca0b"
HIP_JOINTS = (JOINT_IDS[POINT_NAMES.index("left_hip")],
              JOINT_IDS[POINT_NAMES.index("right_hip")])


def sha256_file(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def resolve_policy(policy=None, *, contour=True):
    """Resolve the pose policy.

    An explicit argument always wins. Explicit ``m1`` without a contour stage is
    an error, because arbitration needs masks. Without an explicit argument,
    geometry-only callers default to ``raw_a`` regardless of the module default
    or the environment, so no existing geometry-only path can change behaviour.
    """
    if policy is not None:
        if policy not in POLICIES:
            raise ValueError(f"unknown pose policy: {policy!r}")
        if policy == "m1" and not contour:
            raise ValueError("policy 'm1' requires the contour stage (mask arbitration)")
        return policy
    if not contour:
        return "raw_a"
    env = os.environ.get(ENV_POLICY)
    if env:
        if env not in POLICIES:
            raise ValueError(f"unknown {ENV_POLICY}: {env!r}")
        return env
    return DEFAULT_POLICY


def load_calibrator(path=ASSET, expected_sha=EXPECTED_WEIGHTS_SHA):
    """Load the single registered final model after verifying its hash."""
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"calibrator weights missing: {path}")
    digest = sha256_file(path)
    if digest != expected_sha:
        raise ValueError(f"calibrator weight hash mismatch: {digest} != {expected_sha}")
    return torch.load(path, map_location="cpu", weights_only=True), digest


def _weighted_targets(contract, results, *, hip_unbind):
    targets = contract.fitting_targets(results)
    if hip_unbind:
        chosen = torch.zeros_like(targets.joint_indices, dtype=torch.bool)
        for joint in HIP_JOINTS:
            chosen |= targets.joint_indices == joint
        with torch.no_grad():
            targets.weights[chosen] = targets.weights[chosen] * (1.0 / 0.12)
    return targets


def _image_stage(body, targets, q, t):
    fitted, shift = optimize(body, targets, torch.from_numpy(np.asarray(q, np.float32)),
                             torch.from_numpy(np.asarray(t, np.float32)),
                             mode="image_only")
    return fitted.numpy(), shift.numpy()


def _contour_stage(body, targets, q, t, fitter):
    fitted, shift = optimize(body, targets, torch.from_numpy(np.asarray(q, np.float32)),
                             torch.from_numpy(np.asarray(t, np.float32)),
                             silhouette=fitter, silhouette_weight=1.0, silhouette_only=True)
    return fitted.numpy(), shift.numpy()


def _vertices(body, q, t):
    return np.asarray(forward(body, np.asarray(q, np.float32),
                              np.asarray(t, np.float32), np.eye(4))["vertices"])


def _package(body, branch, q, t, receipt):
    # float32 matches the pipeline: optimiser output, save_pose and forward()
    # all work in float32, and BodyModel rejects a float64 pose.
    q32 = np.asarray(q, dtype=np.float32)
    t32 = np.asarray(t, dtype=np.float32)
    geom = forward(body, q32, t32, np.eye(4))
    return {"branch": branch,
            "q": q32.copy(),
            "t": t32.copy(),
            "vertices": np.asarray(geom["vertices"]),
            "joints": np.asarray(geom["joints"]),
            "receipt": receipt}


def solve(contract, masks, cad, body, *, policy=None, state=None, prediction=None,
          weights_sha256=None, fitter=None):
    """Solve one case and return the pose plus an auditable receipt.

    ``policy='raw_a'`` reproduces the historical baseline exactly: same
    triangulation, same targets, same two optimizer calls in the same order.
    """
    policy = resolve_policy(policy)
    if fitter is None and masks:
        fitter = SilhouetteFitter([c for c in contract.cameras if c.id in masks],
                                  masks, body.faces, cad_mesh=cad)
    timings = {}

    raw = triangulate(list(contract.cameras), contract.uv_px,
                      contract.final_reliability, contract.effective_valid())
    raw_targets = _weighted_targets(contract, raw, hip_unbind=False)
    q0, t0 = initial_pose(body, raw)
    if q0 is None:
        raise ValueError("Raw_A anchor has insufficient evidence")
    tic = time.perf_counter()
    q0, t0 = _image_stage(body, raw_targets, q0, t0)
    timings["raw_g1_s"] = time.perf_counter() - tic

    iou_r0 = None
    if fitter is not None:
        tic = time.perf_counter()
        q0, t0 = _contour_stage(body, raw_targets, q0, t0, fitter)
        timings["raw_contour_s"] = time.perf_counter() - tic
        tic = time.perf_counter()
        iou_r0, _ = mask_iou(fitter, _vertices(body, q0, t0), width=IOU_WIDTH)
        timings["iou_raw_s"] = time.perf_counter() - tic

    receipt = {
        "policy": policy,
        "selected_branch": "raw_a",
        "iou_width_px": IOU_WIDTH,
        "iou_r0": iou_r0,
        "iou_calib": None,
        "fallback_reason": None,
        "weights_sha256": weights_sha256,
        "timings_s": timings,
        "pose": {"raw_a": [q0, t0]},
    }
    if policy == "raw_a":
        return _package(body, "raw_a", q0, t0, receipt)
    if fitter is None:
        receipt["fallback_reason"] = "no_mask"
        return _package(body, "raw_a", q0, t0, receipt)
    if state is None and prediction is None:
        raise ValueError("policy 'm1' requires calibrator state or a prediction array")

    tic = time.perf_counter()
    frames = [torso_frame(contract.uv_px[v], contract.valid[v])
              for v in range(len(contract.cameras))]
    if prediction is None:
        features, frames, _ = runtime_features(contract, *cad)
        prediction = predict(state, features.reshape(-1, 26)).reshape(*features.shape[:2], 3)
    updated = apply_predictions(contract, frames, prediction, offset=True, weight=True)
    results, _ = guarded_triangulation(
        contract.cameras, contract.uv_px, contract.final_reliability,
        contract.effective_valid(), updated.uv_px, updated.final_reliability,
        updated.effective_valid(), contract.raw_confidence, tier=1)
    timings["calib_triangulation_s"] = time.perf_counter() - tic

    candidate_targets = _weighted_targets(updated, results, hip_unbind=True)
    q1, t1 = initial_pose(body, results)
    if q1 is None:
        receipt["fallback_reason"] = "candidate_failed"
        return _package(body, "raw_a", q0, t0, receipt)
    tic = time.perf_counter()
    q1, t1 = _image_stage(body, candidate_targets, q1, t1)
    timings["calib_g1_s"] = time.perf_counter() - tic
    tic = time.perf_counter()
    q1, t1 = _contour_stage(body, candidate_targets, q1, t1, fitter)
    timings["calib_contour_s"] = time.perf_counter() - tic
    tic = time.perf_counter()
    iou_calib, _ = mask_iou(fitter, _vertices(body, q1, t1), width=IOU_WIDTH)
    timings["iou_calib_s"] = time.perf_counter() - tic

    receipt["iou_calib"] = iou_calib
    receipt["pose"] = {"raw_a": [q0, t0], "a2_t1": [q1, t1]}
    if iou_calib > (iou_r0 or 0.0) + TIE_EPSILON:
        receipt["selected_branch"] = "a2_t1"
        return _package(body, "a2_t1", q1, t1, receipt)
    receipt["fallback_reason"] = ("iou_tie" if abs(iou_calib - (iou_r0 or 0.0)) < TIE_EPSILON
                                  else "iou_lower")
    return _package(body, "raw_a", q0, t0, receipt)


def jsonable(value):
    """Convert a receipt (which may hold numpy arrays) into JSON-safe data."""
    if isinstance(value, dict):
        return {key: jsonable(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [jsonable(item) for item in value]
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    return value
