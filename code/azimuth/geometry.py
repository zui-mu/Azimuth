"""Metric chair-space geometry and undistorted OpenCV pinhole cameras."""

from dataclasses import dataclass
from itertools import combinations

import numpy as np


@dataclass(frozen=True)
class Camera:
    id: str
    K: np.ndarray
    R: np.ndarray
    t: np.ndarray
    width: int
    height: int

    @property
    def matrix(self):
        return self.K @ np.column_stack((self.R, self.t))

    def project(self, point):
        camera_point = self.R @ np.asarray(point, dtype=float) + self.t
        depth = float(camera_point[2])
        if abs(depth) <= 1e-12:
            return np.full(2, np.nan), depth
        pixel = self.K @ camera_point
        return pixel[:2] / pixel[2], depth

    def ray(self, pixel):
        local = np.linalg.solve(self.K, [pixel[0], pixel[1], 1.0])
        ray = self.R.T @ local
        return ray / np.linalg.norm(ray)

    def calibration(self):
        return {"id": self.id, "image": f"overlay_{self.id}.png", "width": self.width,
                "height": self.height, "K": self.K.tolist(), "R": self.R.tolist(),
                "t": self.t.tolist(), "distortion": [0] * 5}


def look_at(camera_id, position, aim, width=1280, height=720, focal_length=950):
    """Create a camera with image x right, y down and z forward."""
    position = np.asarray(position, dtype=float)
    forward = np.asarray(aim, dtype=float) - position
    forward /= np.linalg.norm(forward)
    right = np.cross(forward, [0., 0., 1.])
    right /= np.linalg.norm(right)
    down = np.cross(forward, right)
    rotation = np.stack((right, down, forward))
    intrinsics = np.array([[focal_length, 0, width / 2], [0, focal_length, height / 2],
                          [0, 0, 1.]])
    return Camera(camera_id, intrinsics, rotation, -rotation @ position, width, height)


def dlt(observations, weights=None):
    rows = []
    for camera, pixel in observations:
        projection = camera.matrix
        scale = np.sqrt(weights[camera.id]) if weights else 1.0
        rows.extend((scale * (pixel[0] * projection[2] - projection[0]),
                     scale * (pixel[1] * projection[2] - projection[1])))
    _, singular, vt = np.linalg.svd(rows, full_matrices=False)
    if singular[-2] <= 1e-12 * singular[0] or abs(vt[-1, 3]) <= 1e-12:
        return None
    return vt[-1, :3] / vt[-1, 3]


def reconstruct_joint(cameras, pixels, min_parallax_deg=1.0, max_error_px=3.0, *,
                      observation_weights=None, pair_policy=None):
    """Triangulate with pair consensus, then refit on supporting views.

    ``pair_policy`` is an optional, default-off hook used by the calibrated
    observation study. When it is None the procedure is exactly the historical
    baseline. A policy receives the eligible candidate list and may return an
    index to override the historical ranking, or None to keep it.
    """
    observations = [
        (camera, pixels[camera.id]) for camera in cameras
        if camera.id in pixels and np.isfinite(pixels[camera.id]).all()
    ]
    weights = {camera.id: float((observation_weights or {}).get(camera.id, 1.0))
               for camera, _ in observations}
    if any(not np.isfinite(w) or w <= 0 for w in weights.values()):
        raise ValueError("Observation weights must be positive and finite")
    result = {"status": "insufficient_views", "point_m": None,
              "support": [], "parallax_deg": None, "rmse_px": None}

    def angle_between(pair):
        (camera_a, pixel_a), (camera_b, pixel_b) = pair
        dot = np.clip(camera_a.ray(pixel_a) @ camera_b.ray(pixel_b), -1, 1)
        return float(np.degrees(np.arccos(abs(dot))))

    def supporting(candidate):
        votes = []
        for camera, pixel in observations:
            projected, depth = camera.project(candidate)
            residual = float(np.linalg.norm(projected - pixel))
            if depth > 0 and residual <= max_error_px:
                votes.append((camera, pixel, residual))
        return votes

    if len(observations) < 2:
        return result
    result["status"] = "low_parallax"
    best = None
    candidates = [] if pair_policy is not None else None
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
        score = (len(votes), sum(weights[camera.id] for camera, _, _ in votes),
                 -sum(weights[camera.id] * error**2 for camera, _, error in votes), angle)
        if candidates is not None:
            candidates.append({"pair": pair, "point": point, "votes": votes,
                               "angle": angle, "score": score})
        if best is None or score > best[0]:
            best = (score, point, votes)
    if best is None:
        return result
    if pair_policy is not None and candidates:
        chosen = pair_policy(candidates, observations, weights)
        if chosen is not None:
            best = (candidates[chosen]["score"], candidates[chosen]["point"],
                    candidates[chosen]["votes"])
    _, point, votes = best
    used = [(camera, pixel) for camera, pixel, _ in votes]
    refined = dlt(used, weights)
    if refined is not None:
        refined_votes = supporting(refined)
        if {v[0].id for v in refined_votes} == {v[0].id for v in votes}:
            point = refined
            votes = refined_votes
    parallax = max(angle_between(pair) for pair in combinations(used, 2))
    if parallax < min_parallax_deg:
        result["status"] = "low_parallax"
        return result
    return {"status": "observed", "point_m": point.tolist(),
            "support": [camera.id for camera, _, _ in votes],
            "parallax_deg": parallax,
            "rmse_px": float(np.sqrt(np.mean([error ** 2 for _, _, error in votes])))}


def box_signed_distance(points, box):
    """Euclidean signed distance to a chair component AABB."""
    lo, hi = np.asarray(box["min"]), np.asarray(box["max"])
    delta = np.abs(np.asarray(points) - (lo + hi) / 2) - (hi - lo) / 2
    return np.linalg.norm(np.maximum(delta, 0), axis=-1) + np.minimum(delta.max(axis=-1), 0)


def diagnose_points(surface_points, contact_points, chair, contact_tol_m=0.005,
                    penetration_tol_m=0.001):
    """Measure surface proxy samples against component boxes and the finite seat."""
    points = np.asarray(surface_points, dtype=float).reshape(-1, 3)
    contact = np.asarray(contact_points, dtype=float).reshape(-1, 3)
    seat = chair["seat_contact"]
    component_depths = {
        box["name"]: np.maximum(0., -box_signed_distance(points, box))
        for box in chair["collision_boxes"]
    }
    depths = np.max(list(component_depths.values()), axis=0)
    in_seat = ((contact[:, 0] >= seat["x"][0]) & (contact[:, 0] <= seat["x"][1]) &
               (contact[:, 1] >= seat["y"][0]) & (contact[:, 1] <= seat["y"][1]))
    gaps = contact[in_seat, 2] - seat["z"]
    gap = float(gaps.min()) if len(gaps) else None
    deepest = float(depths.max()) if len(depths) else None
    if deepest is not None and deepest > penetration_tol_m:
        status = "penetration"
    elif not len(contact):
        status = "unassessed"
    elif gap is None:
        status = "outside_seat"
    elif gap < -penetration_tol_m:
        status = "below_seat"
    elif gap > contact_tol_m:
        status = "gap"
    else:
        status = "contact"
    return {"status": status, "seat_gap_mm": None if gap is None else 1000 * gap,
            "maximum_penetration_mm": None if deepest is None else 1000 * deepest,
            "penetrating_sample_fraction": float(np.mean(depths > penetration_tol_m))
            if len(depths) else None,
            "by_component_mm": {name: float(d.max()) * 1000 if len(d) else None
                                for name, d in component_depths.items()}}
