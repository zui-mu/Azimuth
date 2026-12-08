"""Estimate the first metric SMPL-X pose from the four registered fit views."""

import argparse
from pathlib import Path

import cv2
import numpy as np
import torch

from azimuth.body import BodyModel, MODEL_TO_CHAIR, load_pose, save_pose
from azimuth.fit import FittingInputs, optimize
from azimuth.geometry import reconstruct_joint
from ..asset_contract import sha256
from ..assets.roundtrip import forward, position_error, write_json
from ..observations.keypoints import JOINT_IDS, POINT_NAMES, load_observations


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


def fit_arm(observations, template, output, *, weight_views=None):
    return fit_calibrated(observations, template, output, load_observations(observations),
                          weight_views=weight_views)


def fitting_targets(cameras, xy, confidence, results):
    views = {cam.id: {name: {"valid": cam.id in results[name]["support"],
                            "pixel": xy[i, j].tolist() if cam.id in results[name]["support"] else None,
                            "visibility": float(confidence[i, j])}
                      for j, name in enumerate(POINT_NAMES)}
             for i, cam in enumerate(cameras)}
    return FittingInputs.from_observations(cameras, {"views": views}, results, MAPPING)


def fit_calibrated(observations, template, output, camera_observations, *, weight_views=None):
    """Fit once from validated camera-aligned 2D coordinates and detector confidences."""
    cameras, xy, confidence, valid = camera_observations
    weights = confidence
    if weight_views is not None:
        weights, trace = weight_views(cameras, xy, confidence, valid)
        write_json(output / "triangulation-weights.json", trace)
    results = triangulate(cameras, xy, weights, valid)
    write_json(output / "triangulation.json", results)
    body = BodyModel(template)
    q, t = initial_pose(body, results)
    receipt = {"status": "insufficient_depth_evidence", "observations_sha256": sha256(observations),
               "template_sha256": sha256(template),
               "triangulated": sum(row["point_m"] is not None for row in results.values()),
               "fit_frame_ids": [cam.id for cam in cameras], "budget_iterations": [30, 80]}
    if q is None:
        write_json(output / "fit.json", receipt)
        return receipt
    target = fitting_targets(cameras, xy, confidence, results)
    pose, translation = optimize(body, target, torch.from_numpy(q), torch.from_numpy(t), mode="image_only")
    pose, translation = pose.numpy(), translation.numpy()
    save_pose(output / "coarse_pose.npz", pose, translation)
    geom = forward(body, pose, translation, np.eye(4))
    np.savez_compressed(output / "coarse_geometry.npz", **geom, faces=body.faces, q_native=pose, t_native_m=translation)
    receipt.update(status="fit", coarse_pose_sha256=sha256(output / "coarse_pose.npz"))
    write_json(output / "fit.json", receipt)
    return receipt


def verify_pose(template, output):
    body = BodyModel(template)
    q, t = load_pose(output / "coarse_pose.npz")
    expected = forward(body, q, t, np.eye(4))
    with np.load(output / "coarse_geometry.npz", allow_pickle=False) as mesh:
        params = np.array_equal(mesh["q_native"], q) and np.array_equal(mesh["t_native_m"], t)
        topology = np.array_equal(mesh["faces"], body.faces)
        errors = {key: position_error(mesh[key], values) for key, values in expected.items()}
    passed = params and topology and all(item["max_mm"] <= .001 for item in errors.values())
    write_json(output / "pose_readback.json", {"status": "pass" if passed else "fail",
               "native_params_exact": params, "topology_exact": topology, "geometry": errors})
    return 0 if passed else 1


def main(argv):
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("observations", "template", "output"):
        parser.add_argument("--" + name, type=lambda value: Path(value).resolve(), required=name != "observations")
    parser.add_argument("--verify", action="store_true")
    args = parser.parse_args(argv)
    torch.set_num_threads(2)
    if args.verify:
        if args.observations:
            parser.error("Readback accepts only pose, geometry and template files")
        return verify_pose(args.template, args.output)
    if not args.observations:
        parser.error("Fitting requires an observation manifest")
    args.output.mkdir(parents=True, exist_ok=False)
    fit_arm(args.observations, args.template, args.output)
    return 0
