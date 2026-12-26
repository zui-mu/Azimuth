# Azimuth inference subset, pilot 5a0d358. No research imports.
import math
import numpy as np
import torch
from torch import nn
from .g1 import dlt, ObservationContract, triangulate, POINT_NAMES, JOINT_IDS
PIXEL_NOISE_PX = 5.0
SIGMA_CAP_MM = 400.0
THIRD_RESIDUAL_CAP_PX = 150.0
THIRD_WEIGHT = 0.5
CONF_WEIGHT = 1e-3
MIN_EFFECTIVE_ANGLE_DEG = 2.5
MAX_CONDITION = 1e6


def _projection_jacobian(camera, point):
    """2x3 Jacobian of the pixel projection with respect to the 3-D point."""
    local = camera.R @ np.asarray(point, dtype=float) + camera.t
    x, y, z = local
    if z <= 1e-9:
        return None
    fx, fy = camera.K[0, 0], camera.K[1, 1]
    camera_jacobian = np.array([
        [fx / z, 0.0, -fx * x / (z * z)],
        [0.0, fy / z, -fy * y / (z * z)],
    ], dtype=float)
    return camera_jacobian @ camera.R


def sigma3d_mm(cameras, point, pixel_noise=PIXEL_NOISE_PX):
    """Marginal 3-D position uncertainty (mm) of a pair triangulation.

    ``sigma3d_mm = pixel_noise * sqrt(trace(inv(J^T J))) * 1000`` where ``J``
    stacks the 4x3 projection Jacobians of the pair at the triangulated point.
    Returns ``(sigma_mm, condition_number)``; ``(inf, inf)`` marks a degenerate
    geometry (near-parallel or near-antiparallel rays, or a point behind a
    camera).
    """
    if len(cameras) != 2:
        raise ValueError("sigma3d_mm expects exactly two cameras")
    rows = []
    for camera in cameras:
        block = _projection_jacobian(camera, point)
        if block is None:
            return math.inf, math.inf
        rows.append(block)
    jac = np.vstack(rows)
    normal = jac.T @ jac
    singular = np.linalg.svd(normal, compute_uv=False)
    if singular[-1] <= 1e-18 or not np.isfinite(singular).all():
        return math.inf, math.inf
    condition = float(singular[0] / singular[-1])
    covariance = np.linalg.inv(normal)
    sigma = float(pixel_noise * math.sqrt(max(float(np.trace(covariance)), 0.0)) * 1000.0)
    return sigma, condition



PIXEL_NOISE_PX = 5.0
AXIS_MIN_LENGTH_PX = 20.0
SIGN_MIN_ABS_COS = 0.20
LOO_SIGMA_UNKNOWN_MM = 150.0
LOO_MIN_EFFECTIVE_ANGLE_DEG = 10.0

_U = {name: index for index, name in enumerate(POINT_NAMES)}


def _mid(uv, valid, group):
    """Midpoint of a left/right pair, or None when either side is unusable."""
    left, right = _U[f"left_{group}"], _U[f"right_{group}"]
    if not (valid[left] and valid[right]):
        return None
    return 0.5 * (np.asarray(uv[left], dtype=float) + np.asarray(uv[right], dtype=float))


def torso_frame(uv, valid):
    """Local torso frame in one view.

    Pixels use u right, v down. The vertical axis points from the hip midpoint
    toward the shoulder midpoint (so it points "up" for an upright subject and
    flips automatically for an inverted subject). The horizontal axis is the
    vertical axis rotated by +90 degrees in image coordinates, ``r = (-v_y, v_x)``.

    The anatomical sign is decided by the subject's own left/right shoulder
    landmarks, so it is invariant to image mirroring when the landmarks are
    mirrored too. When that signal is ambiguous only the vertical component is
    usable.
    """
    uv = np.asarray(uv, dtype=float)
    valid = np.asarray(valid, dtype=bool)
    hips = _mid(uv, valid, "hip")
    shoulders = _mid(uv, valid, "shoulder")
    frame = {"origin": None, "axis": None, "up": None, "right": None, "length_px": None,
             "axis_valid": False, "sign_valid": False, "faces_camera": None,
             "reason": None}
    if hips is None or shoulders is None:
        frame["reason"] = "missing_landmark"
        return frame
    delta = shoulders - hips
    length = float(np.linalg.norm(delta))
    frame["length_px"] = length
    if not np.isfinite(length) or length < AXIS_MIN_LENGTH_PX:
        frame["reason"] = "axis_too_short"
        return frame
    up = delta / length
    right = np.array([-up[1], up[0]], dtype=float)
    frame.update(origin=hips, axis=delta, up=up, right=right, axis_valid=True)
    cosines = []
    for group in ("shoulder", "hip"):
        lateral = np.asarray(uv[_U[f"left_{group}"]], dtype=float) - np.asarray(
            uv[_U[f"right_{group}"]], dtype=float)
        norm = float(np.linalg.norm(lateral))
        cosines.append(float((lateral @ right) / norm) if norm > 1e-9 else None)
    frame["lateral_cosines"] = cosines
    if any(value is None or abs(value) < SIGN_MIN_ABS_COS for value in cosines):
        frame["reason"] = "sign_ambiguous"
    elif cosines[0] * cosines[1] < 0:
        frame["reason"] = "lateral_conflict"
    else:
        frame["faces_camera"] = bool(cosines[0] > 0)
        frame["sign_valid"] = True
    return frame


def frame_coordinates(frame, uv):
    """Express a pixel relative to the hip midpoint in torso-length units."""
    if not frame["axis_valid"]:
        raise ValueError("frame is not valid")
    offset = np.asarray(uv, dtype=float) - frame["origin"]
    return float(offset @ frame["up"] / frame["length_px"]), float(offset @ frame["right"] / frame["length_px"])


def offset_coordinates(frame, delta_px):
    """Encode reference projection minus detection as dimensionless local offset."""
    if not frame["axis_valid"]:
        raise ValueError("frame is not valid")
    delta = np.asarray(delta_px, dtype=float)
    return np.array([delta @ frame["up"], delta @ frame["right"]]) / frame["length_px"]


def offset_pixels(frame, local_offset):
    """Invert the local offset transform, including mirror and inverted views."""
    if not frame["axis_valid"]:
        raise ValueError("frame is not valid")
    along, across = np.asarray(local_offset, dtype=float)
    return frame["length_px"] * (along * frame["up"] + across * frame["right"])


def depth_sigma_mm(support_cameras, coarse_point, target_camera):
    """Linearized one-sigma camera-depth uncertainty from runtime support only."""

    if len(support_cameras) < 2 or coarse_point is None:
        return None
    jacobians = [_projection_jacobian(camera, coarse_point) for camera in support_cameras]
    if any(jac is None for jac in jacobians):
        return None
    jac = np.vstack(jacobians)
    normal = jac.T @ jac
    singular = np.linalg.svd(normal, compute_uv=False)
    if singular[-1] <= 1e-12 or singular[0] / singular[-1] > 1e6:
        return None
    covariance = np.linalg.inv(normal) * PIXEL_NOISE_PX ** 2
    optical_axis = target_camera.R[2]
    variance = float(optical_axis @ covariance @ optical_axis)
    return 1000.0 * math.sqrt(max(variance, 0.0)) if np.isfinite(variance) else None


def cad_depth_feature(camera, pixel, coarse_point, vertices, faces, sigma_depth_mm):
    """Depth of frozen coarse point relative to nearest original CAD triangle.

    Positive delta means the coarse point is behind the furniture in this view.
    The uncertainty is a conservative positional sigma from runtime triangulation.
    """
    unknown = {"valid": False, "delta_mm": None, "sigma_depth_mm": None,
               "confidently_behind": False, "reason": None}
    if coarse_point is None:
        return {**unknown, "reason": "no_coarse_point"}
    pixel = np.asarray(pixel, dtype=float)
    point = np.asarray(coarse_point, dtype=float)
    if not np.isfinite(pixel).all() or not np.isfinite(point).all():
        return {**unknown, "reason": "nonfinite_input"}
    if not (0 <= pixel[0] < camera.width and 0 <= pixel[1] < camera.height):
        return {**unknown, "reason": "pixel_outside_image"}
    projected, z_joint = camera.project(point)
    if z_joint <= 0 or not np.isfinite(projected).all():
        return {**unknown, "reason": "point_behind_camera"}
    if sigma_depth_mm is None or not np.isfinite(sigma_depth_mm) or sigma_depth_mm < 0:
        return {**unknown, "reason": "unknown_uncertainty"}
    vertices = np.asarray(vertices, dtype=float)
    faces = np.asarray(faces, dtype=int)
    if len(faces) == 0:
        return {**unknown, "reason": "no_cad_hit"}
    origin = -camera.R.T @ camera.t
    ray = camera.ray(pixel)
    tri = vertices[faces]
    edge1, edge2 = tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0]
    h = np.cross(np.broadcast_to(ray, edge2.shape), edge2)
    det = np.einsum("ij,ij->i", edge1, h)
    safe = np.abs(det) > 1e-12
    inv = np.zeros_like(det)
    inv[safe] = 1.0 / det[safe]
    s = origin - tri[:, 0]
    u = inv * np.einsum("ij,ij->i", s, h)
    q = np.cross(s, edge1)
    v = inv * (q @ ray)
    distance = inv * np.einsum("ij,ij->i", edge2, q)
    hits = safe & (u >= -1e-9) & (v >= -1e-9) & (u + v <= 1 + 1e-9) & (distance > 1e-9)
    if not hits.any():
        return {**unknown, "reason": "no_cad_hit"}
    cad_point = origin + ray * float(distance[hits].min())
    z_cad = camera.project(cad_point)[1]
    delta_mm = (z_joint - z_cad) * 1000.0
    return {"valid": True, "delta_mm": float(delta_mm),
            "sigma_depth_mm": float(sigma_depth_mm),
            "confidently_behind": bool(delta_mm > 2 * sigma_depth_mm), "reason": None}


def contract_frames(contract):
    """Per-view frames and aggregate validity statistics for one case."""
    frames = []
    for index, camera in enumerate(contract.cameras):
        frames.append({"camera": camera.id,
                       "frame": torso_frame(contract.uv_px[index], contract.valid[index])})
    total = len(frames)
    too_short = sum(1 for row in frames if row["frame"]["reason"] == "axis_too_short")
    sign_unreliable = sum(1 for row in frames
                          if row["frame"]["axis_valid"] and not row["frame"]["sign_valid"])
    missing = sum(1 for row in frames if row["frame"]["reason"] == "missing_landmark")
    return {
        "views": frames,
        "views_total": total,
        "axis_too_short": too_short,
        "sign_unreliable": sign_unreliable,
        "missing_landmark": missing,
        "vertical_usable": sum(1 for row in frames if row["frame"]["axis_valid"]),
    }


def _fundamental(camera_a, camera_b):
    """Fundamental matrix mapping pixels in A to epipolar lines in B."""
    center_a = -camera_a.R.T @ camera_a.t
    epipole, depth = camera_b.project(center_a)
    if depth <= 1e-9 or not np.isfinite(epipole).all():
        return None
    ex, ey = epipole
    skew = np.array([[0.0, -1.0, ey], [1.0, 0.0, -ex], [-ey, ex, 0.0]])
    return skew @ camera_b.matrix @ np.linalg.pinv(camera_a.matrix)


def epipolar_distance(camera_a, camera_b, pixel_a, pixel_b):
    """Symmetric distance (px) between the point in B and the epipolar line from A."""
    fundamental = _fundamental(camera_a, camera_b)
    if fundamental is None:
        return None
    x = np.array([pixel_a[0], pixel_a[1], 1.0])
    line = fundamental @ x
    denominator = math.hypot(line[0], line[1])
    if denominator <= 1e-12:
        return None
    numerator = abs(line @ np.array([pixel_b[0], pixel_b[1], 1.0]))
    return float(numerator / denominator)


def leave_one_view_out(contract, view_index, joint):
    """Predict one view's joint from the other views and score the residual.

    The predicting pair's own geometric uncertainty is reported alongside; when
    that pair is degenerate the residual is marked unknown so a bad pair cannot
    masquerade as a bad view.
    """

    joint_index = joint if isinstance(joint, int) else _U[joint]
    effective = contract.effective_valid()
    others = [index for index in range(len(contract.cameras))
              if index != view_index and effective[index, joint_index]]
    out = {"view": contract.cameras[view_index].id, "joint": POINT_NAMES[joint_index],
           "status": None, "residual_px": None, "sigma3d_mm": None,
           "raw_residual_px": None, "epipolar_px": None,
           "predicting_pair": [], "effective_angle_deg": None}
    if not effective[view_index, joint_index]:
        out["status"] = "unobserved_target"
        return out
    if len(others) < 2:
        out["status"] = "insufficient_predictors"
        return out
    pair = others[:2]
    weights = {contract.cameras[index].id: float(contract.final_reliability[index, joint_index])
               for index in pair}
    point = dlt([(contract.cameras[index], contract.uv_px[index, joint_index]) for index in pair],
                weights)
    if point is None:
        out["status"] = "degenerate_predictor"
        return out
    sigma, condition = sigma3d_mm([contract.cameras[index] for index in pair], point)
    out["predicting_pair"] = [contract.cameras[index].id for index in pair]
    out["sigma3d_mm"] = None if not np.isfinite(sigma) else float(sigma)
    out["condition_number"] = None if not np.isfinite(condition) else float(condition)
    ray_a = contract.cameras[pair[0]].ray(contract.uv_px[pair[0], joint_index])
    ray_b = contract.cameras[pair[1]].ray(contract.uv_px[pair[1], joint_index])
    angle = math.degrees(math.acos(float(np.clip(abs(ray_a @ ray_b), 0.0, 1.0))))
    out["effective_angle_deg"] = angle
    out["epipolar_px"] = epipolar_distance(
        contract.cameras[pair[0]], contract.cameras[view_index],
        contract.uv_px[pair[0], joint_index], contract.uv_px[view_index, joint_index])
    projected, depth = contract.cameras[view_index].project(point)
    if depth > 0 and np.isfinite(projected).all():
        out["raw_residual_px"] = float(np.linalg.norm(
            projected - contract.uv_px[view_index, joint_index]))
    if (not np.isfinite(sigma) or sigma > LOO_SIGMA_UNKNOWN_MM
            or angle < LOO_MIN_EFFECTIVE_ANGLE_DEG):
        out["status"] = "degenerate_predictor"
        return out
    if depth <= 0 or not np.isfinite(projected).all():
        out["status"] = "degenerate_predictor"
        return out
    out["residual_px"] = out["raw_residual_px"]
    out["status"] = "observed"
    return out

FEATURE_DIM = 26
OFFSET_CAP = 0.20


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
ARM_LANDMARKS = ("left_shoulder", "right_shoulder", "left_elbow", "right_elbow")
MIN_PARALLAX_DROP_DEG = 5.0
STRUCTURAL_ARM_GAP = 2
TIER2_JUMP_MM = 200.0
TIER2_RELIABILITY_MAX = 0.5

TIER1_REASONS = ("raw_unobserved", "revote_failed", "structural_arm_gap",
                 "parallax_collapse")
TIER2_REASONS = ("tier2_unreliable_jump",)


def structural_arm_gap(raw_results):
    """True when at least two of the four arm landmarks failed on Raw_A."""
    missing = [name for name in ARM_LANDMARKS
               if raw_results[name]["status"] != "observed"]
    return len(missing) >= STRUCTURAL_ARM_GAP, missing


def decide(name, raw, full, tier, arm_gap, cameras, reliability, joint,
           arm_gap_enabled=True):
    """Return (allowed, reason, features) for one joint's revote."""
    index = {camera.id: i for i, camera in enumerate(cameras)}
    features = {"raw_status": raw["status"], "revote_status": full["status"],
                "raw_support": list(raw["support"]), "revote_support": list(full["support"]),
                "raw_parallax_deg": raw.get("parallax_deg"),
                "revote_parallax_deg": full.get("parallax_deg"),
                "jump_mm": None, "revote_reliability": None}
    if raw["point_m"] is not None and full["point_m"] is not None:
        features["jump_mm"] = float(np.linalg.norm(
            np.asarray(raw["point_m"], dtype=float)
            - np.asarray(full["point_m"], dtype=float)) * 1000.0)
    covered = [index[camera_id] for camera_id in full["support"] if camera_id in index]
    if covered:
        features["revote_reliability"] = float(np.mean(
            [reliability[i, joint] for i in covered]))
    if raw["status"] != "observed":
        return False, "raw_unobserved", features
    if full["status"] != "observed":
        return False, "revote_failed", features
    if arm_gap_enabled and arm_gap:
        return False, "structural_arm_gap", features
    if full["parallax_deg"] < raw["parallax_deg"] - MIN_PARALLAX_DROP_DEG:
        return False, "parallax_collapse", features
    if tier >= 2 and arm_gap_enabled and len(raw["support"]) == 2 and len(full["support"]) == 2:
        jump = features["jump_mm"] or 0.0
        rel = features["revote_reliability"]
        if jump > TIER2_JUMP_MM and (rel is None or rel < TIER2_RELIABILITY_MAX):
            return False, "tier2_unreliable_jump", features
    return True, "allowed", features


def guarded_triangulation(cameras, raw_uv, raw_reliability, raw_valid,
                          corrected_uv, corrected_reliability, corrected_valid,
                          raw_confidence, tier, arm_gap_enabled=True):
    """Raw_A vs full revote, bound by the guard; returns results + decisions.

    An allowed joint keeps the full revote (corrected pixels, new support). A
    rejected joint refits the corrected pixels on Raw_A's support with the raw
    detector confidence, mirroring the fixed-support arm. Raw_A never gains a
    point it did not have.
    """
    cameras = list(cameras)
    raw = triangulate(cameras, raw_uv, raw_reliability, raw_valid)
    full = triangulate(cameras, corrected_uv, corrected_reliability, corrected_valid)
    gap, missing = structural_arm_gap(raw)
    results, decisions = {}, {}
    for joint, name in enumerate(POINT_NAMES):
        allowed, reason, features = decide(
            name, raw[name], full[name], tier, gap, cameras, corrected_reliability,
            joint, arm_gap_enabled=arm_gap_enabled)
        if allowed:
            results[name] = full[name]
        else:
            per_pixel = {camera.id: corrected_uv[i, joint]
                         for i, camera in enumerate(cameras) if corrected_valid[i, joint]}
            per_weight = {camera.id: float(raw_confidence[i, joint])
                          for i, camera in enumerate(cameras) if corrected_valid[i, joint]}
            results[name] = fixed_refit_joint(cameras, per_pixel, per_weight,
                                              raw[name]["support"])
        decisions[name] = {"joint": name, "tier": tier, "allowed": bool(allowed),
                           "reason": reason, "structural_arm_gap": bool(gap),
                           "missing_arm_landmarks": missing, **features}
    return results, decisions
