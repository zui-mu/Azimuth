"""Weighted pair consensus extracted from legacy geometry, using R4-A cameras."""
from itertools import combinations
from types import MappingProxyType
from typing import NamedTuple

import numpy as np

from azimuth.camera.calibration import camera_from_record
from azimuth.perception.observations import digest
from azimuth.reconstruction.observations import Observations


class Profile(NamedTuple):
    algorithm: str
    min_angle_deg: float
    max_error_px: float
    min_depth_m: float
    diagonal_factor: float
    support: str


PAIR = "weighted-dlt/1"
ORDER = "count,weight,-weighted_sse,acute_angle,first;refit_same_set;eps=1e-12"
PROFILES = MappingProxyType({
    "geometry": Profile(PAIR, 1., 3., 0., 0., ORDER),
    "reconstruct": Profile(PAIR, 1., 10., 0., 0., ORDER),
    "pilot_g1": Profile(PAIR, 2.5, 9., 0., 0., ORDER),
    "unified_v1": Profile("frozen-ray/1", 8., 4., .05, .0125, "external-iterative"),
})


def result_key(obs, profile):
    return digest("triangulation/1", obs.key, profile, PROFILES[profile]._asdict())


def triangulate(obs: Observations, *, profile):
    config = PROFILES[profile]
    if config.algorithm != PAIR:
        raise ValueError("Unified uses its independent frozen solver")
    cameras = [camera_from_record(view.to_record(), strict=False) for view in obs.raw.views]
    active = obs.active
    points = {}
    for j, name in enumerate(obs.raw.names):
        pairs = [(cam, obs.uv_px[i, j]) for i, cam in enumerate(cameras) if active[i, j]]
        weights = {cam.camera_id: float(obs.final_reliability[i, j])
                   for i, cam in enumerate(cameras) if active[i, j]}
        result = _consensus(pairs, weights, config.min_angle_deg, config.max_error_px)
        result["visible_views"] = list(weights)
        point = result["point_m"]
        if point is not None:
            result["reproj_px"] = {}
            for cam, pixel in pairs:
                projected, _, ok = cam.project_pixels(point, near_clip=1e-12)
                result["reproj_px"][cam.camera_id] = float(np.linalg.norm(projected - pixel)) if ok else None
        points[name] = result
    return {"profile": profile, "parameters": config._asdict(), "key": result_key(obs, profile),
            "observation_key": obs.key, "points": points}


def dlt(observations, weights=None):
    observations = tuple(observations)
    if len(observations) < 2:
        raise ValueError("DLT requires two views")
    if len({camera.camera_id for camera, _ in observations}) != len(observations):
        raise ValueError("duplicate camera IDs")
    rows = []
    for camera, pixel in observations:
        if np.shape(pixel) != (2,) or not np.isfinite(pixel).all():
            raise ValueError("invalid DLT pixel")
        if weights is not None and camera.camera_id not in weights:
            raise ValueError("missing DLT weight")
        weight = 1.0 if weights is None else weights[camera.camera_id]
        if np.asarray(weight).dtype.kind not in "fiu" or np.ndim(weight) or not np.isfinite(weight) or weight <= 0:
            raise ValueError("invalid DLT weight")
        projection = camera.projection_matrix()
        scale = np.sqrt(weight)
        rows.extend((scale * (pixel[0] * projection[2] - projection[0]),
                     scale * (pixel[1] * projection[2] - projection[1])))
    _, singular, vt = np.linalg.svd(rows, full_matrices=False)
    if singular[-2] <= 1e-12 * singular[0] or abs(vt[-1, 3]) <= 1e-12:
        return None
    return vt[-1, :3] / vt[-1, 3]


def _consensus(observations, weights, min_parallax_deg, max_error_px):
    result = {"status": "insufficient_views", "point_m": None,
              "support": [], "parallax_deg": None, "rmse_px": None}

    def angle_between(pair):
        (camera_a, pixel_a), (camera_b, pixel_b) = pair
        dot = np.clip(camera_a.ray_from_pixel(pixel_a)[1] @ camera_b.ray_from_pixel(pixel_b)[1], -1, 1)
        return float(np.degrees(np.arccos(abs(dot))))

    def supporting(candidate):
        votes = []
        for camera, pixel in observations:
            projected, depth, _ = camera.project_pixels(candidate, near_clip=1e-12)
            residual = float(np.linalg.norm(projected - pixel))
            if depth > 0 and residual <= max_error_px:
                votes.append((camera, pixel, residual))
        return votes

    if len(observations) < 2:
        return result
    result["status"] = "low_parallax"
    best = None
    for pair in combinations(observations, 2):
        angle = angle_between(pair)
        if angle < min_parallax_deg:
            continue
        result["status"] = "inconsistent_views"
        point = dlt(pair, weights)
        if point is None:
            continue
        votes = supporting(point)
        if len(votes) < 2:
            continue
        score = (len(votes), sum(weights[camera.camera_id] for camera, _, _ in votes),
                 -sum(weights[camera.camera_id] * error**2 for camera, _, error in votes), angle)
        if best is None or score > best[0]:
            best = (score, point, votes)
    if best is None:
        return result
    _, point, votes = best
    used = [(camera, pixel) for camera, pixel, _ in votes]
    refined = dlt(used, weights)
    if refined is not None:
        refined_votes = supporting(refined)
        if {v[0].camera_id for v in refined_votes} == {v[0].camera_id for v in votes}:
            point = refined
            votes = refined_votes
    parallax = max(angle_between(pair) for pair in combinations(used, 2))
    if parallax < min_parallax_deg:
        result["status"] = "low_parallax"
        return result
    return {"status": "observed", "point_m": point.tolist(),
            "support": [camera.camera_id for camera, _, _ in votes],
            "parallax_deg": parallax,
            "rmse_px": float(np.sqrt(np.mean([error ** 2 for _, _, error in votes])))}
