"""Features computed solely from the three calibrated 2D observations."""
from itertools import combinations
from math import hypot
from random import Random

import numpy as np

from ..geometry import dlt


JOINT_TYPES = ("shoulder", "elbow", "wrist", "hip", "knee", "ankle")
FEATURE_NAMES = ("visibility", "presence", "epipolar_min", "epipolar_max",
                 "other_pair_epipolar", "loo_reprojection", "other_pair_parallax_deg",
                 *JOINT_TYPES)
MIN_PARALLAX_DEG = 1.0


def epipolar_error(camera_a, pixel_a, camera_b, pixel_b):
    rotation = camera_b.R @ camera_a.R.T
    x, y, z = camera_b.t - rotation @ camera_a.t
    skew = np.array([[0, -z, y], [z, 0, -x], [-y, x, 0]])
    fundamental = np.linalg.inv(camera_b.K).T @ skew @ rotation @ np.linalg.inv(camera_a.K)
    a, b = np.r_[pixel_a, 1.0], np.r_[pixel_b, 1.0]
    line_b, line_a = fundamental @ a, fundamental.T @ b
    scale = np.linalg.norm(np.r_[line_a[:2], line_b[:2]])
    if scale <= 1e-12:
        return None
    return float(abs(b @ line_b) / scale / np.mean([hypot(c.width, c.height)
                                                    for c in (camera_a, camera_b)]))


def feature_rows(cameras, views, joint_name):
    """Score a view only when the other pair has enough parallax and positive depth."""
    records = [(c, views[c.id].get(joint_name, {})) for c in sorted(cameras, key=lambda item: item.id)]
    if len(records) != 3 or not all(row.get("valid") and row["pixel"] is not None for _, row in records):
        return {}
    pairs = {}
    for (a, p), (b, q) in combinations(records, 2):
        a_ray, b_ray = a.ray(p["pixel"]), b.ray(q["pixel"])
        angle = float(np.degrees(np.arccos(np.clip(abs(a_ray @ b_ray), 0, 1))))
        error = epipolar_error(a, p["pixel"], b, q["pixel"])
        if error is None:
            return {}
        point = None
        if angle >= MIN_PARALLAX_DEG:
            point = dlt([(a, p["pixel"]), (b, q["pixel"])])
            if point is not None and min(a.project(point)[1], b.project(point)[1]) <= 0:
                point = None
        pairs[frozenset((a.id, b.id))] = (error, angle, point)
    result = {}
    kind = joint_name.split("_", 1)[1]
    for camera, observation in records:
        other_error, angle, point = pairs[frozenset(c.id for c, _ in records if c.id != camera.id)]
        if point is None:
            continue
        pixel, depth = camera.project(point)
        if depth <= 0 or not np.isfinite(pixel).all():
            continue
        self_errors = sorted(value[0] for pair, value in pairs.items() if camera.id in pair)
        # Caps keep pathological misses from dominating feature standardization.
        result[camera.id] = {
            "visibility": float(observation["visibility"]),
            "presence": float(observation["presence"] if observation["presence"] is not None
                              else observation["visibility"]),
            "epipolar_min": min(self_errors[0], 0.25),
            "epipolar_max": min(self_errors[1], 0.25),
            "other_pair_epipolar": min(other_error, 0.25),
            "loo_reprojection": min(float(np.linalg.norm(pixel - observation["pixel"]) /
                                          hypot(camera.width, camera.height)), 0.25),
            "other_pair_parallax_deg": angle,
            **{name: float(kind == name) for name in JOINT_TYPES},
        }
    return result


def split_poses(pose_ids, seed):
    ids = sorted(set(pose_ids))
    if len(ids) < 6:
        raise ValueError("Expected at least six distinct base poses")
    Random(seed).shuffle(ids)
    n = max(1, round(len(ids) * 0.15))
    return {"train": ids[:-2*n], "validation": ids[-2*n:-n], "test": ids[-n:]}


def vector(features):
    return [features[name] for name in FEATURE_NAMES]

