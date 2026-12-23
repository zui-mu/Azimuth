"""Runtime three-view 2D observation fidelity for candidate comparison.

Uses only the frozen DWPose observations from the current input and the
registered raw cameras. Reference landmarks, manual marks and reference meshes
never enter this module.
"""

from __future__ import annotations

import math

import numpy as np
import torch

from azimuth.prediction.unified._core.collision import _body_regions

SIDES = ("left", "right")
JOINT_OBSERVATIONS = (
    ("left_hip", 1), ("right_hip", 2),
    ("left_knee", 4), ("right_knee", 5),
    ("left_ankle", 7), ("right_ankle", 8),
    ("left_shoulder", 16), ("right_shoulder", 17),
    ("left_elbow", 18), ("right_elbow", 19),
    ("left_body_wrist", 20), ("right_body_wrist", 21),
)
FOOT_OBSERVATIONS = (
    ("left_heel", "left", "heel"), ("left_forefoot", "left", "forefoot"),
    ("right_heel", "right", "heel"), ("right_forefoot", "right", "forefoot"),
)
PALM_OBSERVATIONS = (
    ("left_hand_wrist", "left", "heel"), ("left_index_mcp", "left", "radial"),
    ("left_pinky_mcp", "left", "ulnar"),
    ("right_hand_wrist", "right", "heel"), ("right_index_mcp", "right", "radial"),
    ("right_pinky_mcp", "right", "ulnar"),
)
HUBER_DELTA_PX = 30.0
MIN_VISIBILITY = 0.2
MIN_POINTS = 6
BEHIND_CAMERA_PX = 500.0


def build_visual_context(observations, cameras, world_from_furniture, camera_ids=None):
    """Compact JSON-like context consumed by visual_fidelity()."""
    camera_records = []
    for record in cameras:
        distortion = np.asarray(record.get("distortion", 0.0), dtype=float)
        if np.any(distortion != 0.0):
            raise ValueError("Runtime visual fidelity expects undistorted pinhole cameras")
        camera_records.append({
            "id": record["id"],
            "width": int(record["width"]),
            "height": int(record["height"]),
            "K": np.asarray(record["K"], dtype=float).tolist(),
            "R": np.asarray(record["R"], dtype=float).tolist(),
            "t": np.asarray(record["t"], dtype=float).tolist(),
        })
    if camera_ids is not None:
        order = list(camera_ids)
        camera_records = sorted(camera_records, key=lambda row: order.index(row["id"]))
        observations = sorted(observations, key=lambda row: order.index(row["camera_id"]))
    return {
        "cameras": camera_records,
        "world_from_furniture": np.asarray(world_from_furniture, dtype=float).tolist(),
        "observations": [
            {"camera_id": row["camera_id"],
             "points": {name: {"pixel": point.get("pixel"), "visibility": point.get("visibility"),
                               "valid": bool(point.get("valid", False))}
                        for name, point in row["points"].items()}}
            for row in observations
        ],
    }


def _project(camera, point_furniture, world):
    rotation = np.asarray(camera["R"], dtype=float)
    translation = np.asarray(camera["t"], dtype=float)
    intrinsics = np.asarray(camera["K"], dtype=float)
    point_world = world[:3, :3] @ np.asarray(point_furniture, dtype=float) + world[:3, 3]
    camera_point = rotation @ point_world + translation
    if camera_point[2] <= 1e-6 or not np.isfinite(camera_point).all():
        return None
    homogeneous = intrinsics @ camera_point
    return homogeneous[:2] / homogeneous[2]


def _huber(error):
    delta = HUBER_DELTA_PX
    return np.where(error <= delta, 0.5 * error * error / delta, error - 0.5 * delta)


def _palm_centers(vertices, regions):
    result = {}
    for i, side in enumerate(SIDES):
        for patch in ("heel", "radial", "ulnar"):
            ids = regions[side][patch]
            result[side, patch] = np.asarray(vertices, dtype=np.float32)[np.asarray(ids)].mean(axis=0)
    return result


def _foot_stations(vertices, template):
    regions = _body_regions(template)
    result = {}
    for i, side in enumerate(SIDES):
        for part in ("heel", "forefoot"):
            points = np.asarray(vertices, dtype=np.float32)[regions[side][part]]
            ids = np.argsort(points[:, 2])[:6]
            result[side, part] = points[ids].mean(axis=0)
    return result


def visual_fidelity(joints, vertices, model, context, *, point_names=None):
    """Weighted robust reprojection error against fixed DWPose 2D observations."""
    if not context:
        return {"status": "unavailable", "reason": "no visual context"}
    cameras = context.get("cameras", [])
    observations = {row["camera_id"]: row["points"] for row in context.get("observations", [])}
    world = np.asarray(context["world_from_furniture"], dtype=float)
    if not cameras or not observations:
        return {"status": "unavailable", "reason": "missing cameras or observations"}
    joints_np = np.asarray(joints, dtype=float)
    foot_points = _foot_stations(vertices, model.body.template)
    palm_points = _palm_centers(vertices, model.regions)
    points_3d = {}
    for name, index in JOINT_OBSERVATIONS:
        points_3d[name] = joints_np[index]
    for name, side, part in FOOT_OBSERVATIONS:
        points_3d[name] = foot_points[side, part]
    for name, side, patch in PALM_OBSERVATIONS:
        points_3d[name] = palm_points[side, patch]
    total_weight = 0.0
    total_raw = 0.0
    total_robust = 0.0
    count = 0
    per_view = {}
    per_point = {}
    for camera in cameras:
        marks = observations.get(camera["id"], {})
        diagonal = math.hypot(camera["width"], camera["height"])
        view_errors = []
        for name, point_3d in points_3d.items():
            mark = marks.get(name)
            if not mark or not mark.get("valid") or mark.get("pixel") is None:
                continue
            visibility = float(mark.get("visibility") or 0.0)
            if not np.isfinite(visibility) or visibility < MIN_VISIBILITY:
                continue
            observed = np.asarray(mark["pixel"], dtype=float)
            if observed.shape != (2,) or not np.isfinite(observed).all():
                continue
            projected = _project(camera, point_3d, world)
            if projected is None:
                error = BEHIND_CAMERA_PX
                normalized = error / diagonal
            else:
                error = float(np.linalg.norm(projected - observed))
                normalized = error / diagonal
            weight = min(visibility, 1.0)
            total_weight += weight
            total_raw += weight * error
            total_robust += weight * float(_huber(error))
            count += 1
            view_errors.append(error)
            per_point.setdefault(name, []).append(error)
        if view_errors:
            per_view[camera["id"]] = {
                "count": len(view_errors), "mean_px": float(np.mean(view_errors)),
                "mean_normalized": float(np.mean(view_errors) / diagonal),
            }
    if count < MIN_POINTS or total_weight <= 0.0:
        return {"status": "unavailable", "reason": "insufficient valid observations",
                "count": count, "weight": total_weight}
    return {
        "status": "available",
        "raw_mean_px": float(total_raw / total_weight),
        "robust_mean_px": float(total_robust / total_weight),
        "count": count,
        "weight": float(total_weight),
        "per_view": per_view,
        "per_point_px": {name: float(np.mean(values)) for name, values in sorted(per_point.items())},
    }


def visual_score(metrics):
    """Comparable scalar for ranking; unavailable comparisons are neutral."""
    if metrics.get("status") != "available":
        return 0.0
    return float(metrics["robust_mean_px"])
