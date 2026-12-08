"""Feature contract for the next round: local torso frame and leave-one-view-out.

Both features are computed from the frozen observation contract only. They are
defined here, unit-tested here, and consumed by the next round's model; this
round trains nothing.
"""

from __future__ import annotations

import math

import numpy as np

from video_guided_pose.observations.keypoints import POINT_NAMES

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
    from calibrated_pose.candidate_b import _projection_jacobian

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
    from azimuth.geometry import dlt
    from calibrated_pose.candidate_b import sigma3d_mm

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
