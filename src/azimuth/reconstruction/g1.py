"""Frozen Pilot body12 initialization and image/contour objectives (5a0d358)."""
from dataclasses import dataclass

import cv2
import numpy as np
import torch

from azimuth.human.body import MODEL_TO_CHAIR
from azimuth.reconstruction.landmarks import mapping, require_body12

NATIVE_AXIS = MODEL_TO_CHAIR.astype(float)
MAPPING = {p.name: p.native_index for p in mapping("pilot")}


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


def targets(obs, results, *, calibrated):
    require_body12(obs)
    cameras = obs.cameras
    active = obs.active
    rows = []
    for i, cam in enumerate(cameras):
        for j, name in enumerate(MAPPING):
            if active[i, j] and cam.camera_id in results[name]["support"]:
                weight = float(obs.final_reliability[i, j]) * (.12 if name.endswith("_hip") else 1.)
                rows.append((i, MAPPING[name], obs.uv_px[i, j], weight))
    if len(rows) < 6 or len({row[1] for row in rows}) < 4:
        raise ValueError("Need at least six valid observations spanning four joints")
    views, joints, pixels, weights = zip(*rows)
    w = torch.tensor(weights, dtype=torch.float32)
    indices = torch.tensor(joints)
    if calibrated:
        hips = (indices == MAPPING["left_hip"]) | (indices == MAPPING["right_hip"])
        w[hips] = w[hips] * (1.0 / .12)
    return FittingInputs(cameras, torch.tensor(views), indices, torch.tensor(np.stack(pixels), dtype=torch.float32),
                         w, torch.tensor(np.stack([c.projection_matrix() for c in cameras]), dtype=torch.float32))


@dataclass
class FittingInputs:
    cameras: list
    camera_indices: object
    joint_indices: object
    pixels: object
    weights: object
    projections: object

    def residuals(self, joints):
        points = joints[self.joint_indices]
        hom = torch.cat((points, torch.ones_like(points[:, :1])), dim=1)
        uvw = (self.projections[self.camera_indices] @ hom[..., None]).squeeze(-1)
        return uvw[:, :2] / uvw[:, 2:3].clamp_min(0.01) - self.pixels, uvw[:, 2]

    def loss(self, joints):
        residual, depth = self.residuals(joints)
        # Pseudo-Huber robust penalty with 8 px scale; retain positive depth.
        squared_error = residual.square().sum(dim=1)
        penalty = 2 * 8**2 * (torch.sqrt(1 + squared_error / 8**2) - 1)
        return (self.weights * penalty).sum() / self.weights.sum() + 10000 * (0.1 - depth).relu().square().mean()


def optimize(model, targets, pose, transl, *, silhouette=None):
    torch.set_num_threads(2)
    cv2.setNumThreads(2)
    pose_start = pose.clone()
    transl_start = transl.clone()
    active = torch.zeros_like(pose)
    # Unobserved axial twists and hand articulation use the prior.
    active[[0, 1, 2, 3, 6, 9, 16, 17, 18, 19]] = 1.
    active[[4,5,7,8,10,11], 0] = 1.
    delta = torch.zeros_like(pose, requires_grad=True)
    t = transl_start.clone().requires_grad_()

    def step(parameters, include_pose, steps):
        solver = torch.optim.LBFGS(parameters, lr=0.7, max_iter=steps,
                                   tolerance_grad=1e-6, line_search_fn="strong_wolfe")

        def closure():
            solver.zero_grad()
            p = pose_start + delta * active if include_pose else pose_start
            v, j = model.forward(p, t, mesh=silhouette is not None)
            prior = delta.square().sum() if include_pose else 0.
            loss = targets.loss(j) + 7.0 * prior + 35.0 * (t - transl_start).square().sum()
            if silhouette is not None:
                loss = loss + 1.0 * silhouette.loss(v)
            loss.backward()
            return loss

        solver.step(closure)

    if silhouette is None:
        step([t], False, 30)
        step([delta, t], True, 80)
    else:
        for _ in range(4):
            with torch.no_grad():
                mesh, _ = model.forward(pose_start + delta * active, t)
            silhouette.refresh(mesh.numpy())
            step([delta, t], True, 25)
    return (pose_start + delta.detach() * active).numpy(), t.detach().numpy()
