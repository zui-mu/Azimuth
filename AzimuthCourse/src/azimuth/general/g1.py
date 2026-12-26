# Azimuth inference subset, pilot 5a0d358. No research imports.
from dataclasses import dataclass, replace
from itertools import combinations
import torch
import numpy as np
import cv2
from ..prediction.unified._core.body import BodyModel, MODEL_TO_CHAIR, JOINT_INDEX
from ..prediction.unified._core.geometry import Camera

POINT_NAMES = (
    "left_shoulder", "right_shoulder", "left_elbow", "right_elbow", "left_wrist", "right_wrist",
    "left_hip", "right_hip", "left_knee", "right_knee", "left_ankle", "right_ankle",
)
JOINT_IDS = [JOINT_INDEX[name] for name in POINT_NAMES]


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


def image_targets(camera_ids, views, triangulated, joint_map, joint_weights=None):
    rows = []
    for c, camera_id in enumerate(camera_ids):
        for name, item in views[camera_id].items():
            if name not in joint_map or not item["valid"]:
                continue
            support = triangulated.get(name, {}).get("support", [])
            if support and camera_id not in support:
                continue
            # MediaPipe's hip landmarks differ systematically from internal joints.
            by_view = (joint_weights or {}).get(name) or {}
            weight = by_view.get(camera_id, item["visibility"]) * (0.12 if name.endswith("_hip") else 1.0)
            if weight > 0:
                rows.append((c, joint_map[name], item["pixel"], weight))
    return rows


@dataclass
class FittingInputs:
    cameras: list
    camera_indices: object
    joint_indices: object
    pixels: object
    weights: object
    projections: object

    @classmethod
    def from_observations(cls, cameras, observations, triangulated, joint_map, joint_weights=None):
        import torch

        rows = image_targets([c.id for c in cameras], observations["views"], triangulated, joint_map, joint_weights)
        if len(rows) < 6 or len({row[1] for row in rows}) < 4:
            raise ValueError("Need at least six valid observations spanning four joints")
        camera_indices, joint_indices, pixels, weights = zip(*rows)
        return cls(cameras, torch.tensor(camera_indices), torch.tensor(joint_indices),
                   torch.tensor(np.stack(pixels), dtype=torch.float32),
                   torch.tensor(weights, dtype=torch.float32),
                   torch.tensor(np.stack([c.matrix for c in cameras]), dtype=torch.float32))

    def residuals(self, joints):
        import torch

        points = joints[self.joint_indices]
        hom = torch.cat((points, torch.ones_like(points[:, :1])), dim=1)
        uvw = (self.projections[self.camera_indices] @ hom[..., None]).squeeze(-1)
        return uvw[:, :2] / uvw[:, 2:3].clamp_min(0.01) - self.pixels, uvw[:, 2]

    def loss(self, joints):
        import torch

        residual, depth = self.residuals(joints)
        # Pseudo-Huber robust penalty with 8 px scale; retain positive depth.
        squared_error = residual.square().sum(dim=1)
        penalty = 2 * 8**2 * (torch.sqrt(1 + squared_error / 8**2) - 1)
        return (self.weights * penalty).sum() / self.weights.sum() + 10000 * (0.1 - depth).relu().square().mean()


MIN_PARALLAX_DEG, INNER_PX = 2.5, 9.
NATIVE_AXIS = MODEL_TO_CHAIR.astype(float)
MAPPING = dict(zip(POINT_NAMES, JOINT_IDS, strict=True))


def triangulate_point(cameras, xy, weights, valid):
    visible = {cam.id: i for i, cam in enumerate(cameras) if valid[i]}
    result = reconstruct_joint(cameras, {name: xy[i] for name, i in visible.items()},
                               MIN_PARALLAX_DEG, INNER_PX,
                               observation_weights={name: float(weights[i]) for name, i in visible.items()})
    result["visible_views"] = list(visible)
    if result["point_m"] is not None:
        result["reproj_px"] = {
            cam.id: float(np.linalg.norm(cam.project(result["point_m"])[0] - xy[visible[cam.id]]))
            for cam in cameras if cam.id in visible
        }
    return result


def triangulate(cameras, xy, confidence, valid):
    return {name: triangulate_point(cameras, xy[:, i], confidence[:, i], valid[:, i])
            for i, name in enumerate(POINT_NAMES)}


def joints_at(body, pose):
    with torch.inference_mode():
        return body(torch.from_numpy(pose), torch.zeros(3), mesh=False)[1].numpy().astype(float)


def align(a, b):
    a, b = a / np.linalg.norm(a), b / np.linalg.norm(b)
    cross = np.cross(a, b)
    sin = np.linalg.norm(cross)
    cos = np.clip(a @ b, -1., 1.)
    if sin < 1e-9:
        if cos > 0:
            return np.eye(3)
        cross = np.cross(a, np.eye(3)[int(np.argmin(np.abs(a)))])
    return cv2.Rodrigues(cross / np.linalg.norm(cross) * np.arctan2(sin, cos))[0]


def direct_bone(body, pose, joint, origin, end, aim):
    current = end - origin
    if min(np.linalg.norm(current), np.linalg.norm(aim)) < .04:
        return
    parents = []
    cursor = joint
    while cursor:
        cursor = body.parents[cursor-1]
        parents.append(cursor)
    world = NATIVE_AXIS
    for parent in reversed(parents):
        world = world @ cv2.Rodrigues(pose[parent].astype(float))[0]
    delta = world.T @ align(current, aim) @ world
    rotation = delta @ cv2.Rodrigues(pose[joint].astype(float))[0]
    pose[joint] = cv2.Rodrigues(rotation)[0].ravel()


def initial_pose(body, results):
    good = {name: np.asarray(row["point_m"]) for name, row in results.items()
            if row["point_m"] is not None}
    torso = [f"{side}_{part}" for part in ("shoulder", "hip") for side in ("left", "right")]
    usable = [name for name in torso if name in good]
    complete = [pair for pair in (torso[:2], torso[2:]) if all(name in good for name in pair)]
    if len(usable) < 3 or not complete or len(good) < 4:
        return None, None
    left, right = complete[0]
    target = good[right] - good[left]
    if np.linalg.norm(target[:2]) < .08:
        return None, None
    pose = np.zeros((55, 3), dtype=np.float32)
    rest = joints_at(body, pose)
    origin = rest[MAPPING[right]] - rest[MAPPING[left]]
    yaw = np.arctan2(target[1], target[0]) - np.arctan2(origin[1], origin[0])
    yaw = np.arctan2(np.sin(yaw), np.cos(yaw))
    pose[0] = NATIVE_AXIS.T @ [0., 0., yaw]
    if len(usable) == 4:
        j = joints_at(body, pose)
        direction = (good[torso[0]] + good[torso[1]] - good[torso[2]] - good[torso[3]]) / 2
        direct_bone(body, pose, 3, j[[1, 2]].mean(axis=0), j[[16, 17]].mean(axis=0), direction)
    for side in ("left", "right"):
        for first, second in (("hip", "knee"), ("knee", "ankle"), ("shoulder", "elbow"), ("elbow", "wrist")):
            first, second = f"{side}_{first}", f"{side}_{second}"
            if first in good and second in good:
                j = joints_at(body, pose)
                a, b = MAPPING[first], MAPPING[second]
                direct_bone(body, pose, a, j[a], j[b], good[second]-good[first])
    j = joints_at(body, pose)
    offset = np.median([good[name]-j[MAPPING[name]] for name in usable], axis=0)
    return pose, (NATIVE_AXIS.T @ offset).astype(np.float32)


ZERO_RELIABILITY_POLICY = "a slot with reliability <= 0 is treated as not observed"


@dataclass(frozen=True)
class ObservationContract:
    cameras: tuple
    uv_px: np.ndarray            # (views, joints, 2)
    valid: np.ndarray            # (views, joints) bool
    raw_confidence: np.ndarray   # (views, joints)
    final_reliability: np.ndarray  # (views, joints)

    def __post_init__(self):
        views, joints = self.valid.shape
        if len(self.cameras) != views:
            raise ValueError("camera count does not match observation views")
        if joints != len(POINT_NAMES):
            raise ValueError(f"expected {len(POINT_NAMES)} joints, got {joints}")
        for name, array in (("uv_px", self.uv_px), ("raw_confidence", self.raw_confidence),
                            ("final_reliability", self.final_reliability)):
            if array.shape[:2] != (views, joints):
                raise ValueError(f"{name} shape mismatch")
        if not (np.isfinite(self.uv_px[self.valid]).all()
                and np.isfinite(self.raw_confidence).all()
                and np.isfinite(self.final_reliability).all()):
            raise ValueError("non-finite observation values")
        if (self.final_reliability < 0).any() or (self.raw_confidence < 0).any():
            raise ValueError("confidences and reliabilities must be non-negative")

    # ---- constructors -------------------------------------------------
    @classmethod
    def identity(cls, cameras, xy, confidence, valid):
        """Round-1 contract: reliability equals the raw detector confidence."""
        xy = np.asarray(xy, dtype=float)
        confidence = np.asarray(confidence, dtype=float)
        valid = np.asarray(valid, dtype=bool)
        return cls(tuple(cameras), xy, valid, confidence, confidence.copy())

    def with_reliability(self, reliability):
        reliability = np.asarray(reliability, dtype=float)
        if reliability.shape != self.valid.shape:
            raise ValueError("reliability shape mismatch")
        return replace(self, final_reliability=reliability.copy())

    # ---- derived views ------------------------------------------------
    def effective_valid(self):
        """Detector-valid slots that also carry positive reliability."""
        return self.valid & (self.final_reliability > 0)

    def observation_weights(self, view_index):
        """Weights handed to ``reconstruct_joint`` for one view."""
        weights = {}
        for index, camera in enumerate(self.cameras):
            if index != view_index:
                continue
            for joint, name in enumerate(POINT_NAMES):
                if self.effective_valid()[index, joint]:
                    weights[name] = float(self.final_reliability[index, joint])
        return weights

    def joint_weights(self):
        """Per-joint, per-camera weights for the G1 2-D term."""
        effective = self.effective_valid()
        out = {}
        for joint, name in enumerate(POINT_NAMES):
            per_view = {}
            for index, camera in enumerate(self.cameras):
                if effective[index, joint]:
                    per_view[camera.id] = float(self.final_reliability[index, joint])
            out[name] = per_view
        return out

    def fitting_targets(self, results):
        """Build the G1 inputs using the same reliability as triangulation."""
        effective = self.effective_valid()
        views = {}
        for index, camera in enumerate(self.cameras):
            slots = {}
            for joint, name in enumerate(POINT_NAMES):
                usable = bool(effective[index, joint]) and camera.id in results[name]["support"]
                slots[name] = {
                    "valid": usable,
                    "pixel": self.uv_px[index, joint].tolist() if usable else None,
                    "visibility": float(self.raw_confidence[index, joint]),
                }
            views[camera.id] = slots
        return FittingInputs.from_observations(
            list(self.cameras), {"views": views}, results, MAPPING,
            joint_weights=self.joint_weights(),
        )

    def receipt(self):
        """Auditable summary of the contract's reliability state."""
        effective = self.effective_valid()
        return {
            "views": [camera.id for camera in self.cameras],
            "slots": int(self.valid.size),
            "valid_slots": int(self.valid.sum()),
            "zero_reliability_valid_slots": int((self.valid & ~effective).sum()),
            "policy": ZERO_RELIABILITY_POLICY,
            "raw_confidence_sum": float(self.raw_confidence.sum()),
            "reliability_sum": float(self.final_reliability.sum()),
        }
