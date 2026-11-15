"""Compare body landmarks, head landmarks and visible silhouettes on the same case."""

import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np
from PIL import Image
import torch

from .body import BodyModel, JOINT_INDEX, MODEL_TO_CHAIR, load_pose, save_pose
from .case import decode_camera, load_cameras, read_json, write_json
from .collision import ChairConstraints, assess_mesh
from .detect import detect_case
from .evaluate import summarize
from .fit import FittingInputs, initial_guess, optimize
from .head import HEAD_VERTICES, head_angles, head_direction, head_observations
from .reconstruct import triangulate_observations


VARIANTS = ("body", "head", "head_silhouette")
HEAD_LOSS_WEIGHT = 0.55
SILHOUETTE_LOSS_WEIGHT = 1.0


def direction_error_deg(a, b):
    a, b = np.asarray(a), np.asarray(b)
    return float(np.degrees(np.arctan2(np.linalg.norm(np.cross(a, b)), np.dot(a, b))))


class HeadTargets:
    def __init__(self, cameras, observations):
        self.vertex_indices = torch.tensor(list(HEAD_VERTICES.values()), dtype=torch.long)
        indices = {name: index for index, name in enumerate(HEAD_VERTICES)}
        rows = []
        for camera in cameras:
            for name, row in observations["views"][camera.id].items():
                if row["valid"]:
                    rows.append((indices[name], camera.matrix, row["pixel"], row["visibility"]))
        if len({row[0] for row in rows}) < 2 or len(rows) < 4:
            raise ValueError("Head fitting needs at least two distinct head landmarks and four observations")
        indices, projection, pixel, weights = zip(*rows)
        self.point_indices = torch.tensor(indices)
        self.projection = torch.tensor(np.stack(projection), dtype=torch.float32)
        self.pixel = torch.tensor(pixel, dtype=torch.float32)
        self.weight = torch.tensor(weights, dtype=torch.float32)

    def loss(self, points):
        xyz = points[self.point_indices]
        homog = torch.cat((xyz, torch.ones_like(xyz[:, :1])), dim=1)
        uvd = (self.projection @ homog[..., None]).squeeze(-1)
        residual = uvd[:, :2] / uvd[:, 2:3].clamp_min(0.01) - self.pixel
        penalty = 2 * 8**2 * (torch.sqrt(1 + residual.square().sum(1) / 8**2) - 1)
        return HEAD_LOSS_WEIGHT * (penalty * self.weight).sum() / self.weight.sum()


def read_masks(directory, cameras):
    masks = {}
    for camera in cameras:
        with Image.open(directory / f"{camera.id}.png") as image:
            masks[camera.id] = np.array(image.convert("L"))
    return masks


def reference_mesh(project, body, case):
    if case.name == "synth_001":
        pose, translation = load_pose(project / "model" / "seated_pose.npz")
    else:
        path = case / "reference" / "pose.npz"
        if not path.is_file():
            path = project / "data" / "training" / "pilot_geometry" / f"{case.name}_pose.npz"
        pose, translation = load_pose(path)
    with torch.no_grad():
        return body(torch.from_numpy(pose), torch.from_numpy(translation))[0].numpy()


def chair_summary(geometry):
    chair_hits = sum(geometry["intersecting_triangles_by_component"].values())
    seat = geometry["seat_gap_mm"]
    contact = all(gap is not None and 0 <= gap <= 5 for gap in seat.values())
    return {"chair_intersecting_triangles": chair_hits,
            "enclosed_chair_components": geometry["components_enclosed_by_human_mesh"],
            "sampled_penetration_mm": geometry["maximum_sampled_penetration_mm"],
            "seat_gap_mm": seat, "ground_penetration_mm": geometry["ground_penetration_mm"],
            "feet_gap_mm": geometry["feet_gap_mm"],
            "seat_within_5mm": contact}


def compare_case(project, case, mask_dir, output):
    from .silhouette import SilhouetteFitter

    cameras = load_cameras(case)
    chair = read_json(project / "model" / "chair.json")
    body = BodyModel(project / "model" / "smplx" / "SMPLX_NEUTRAL.npz")
    constraints = ChairConstraints(chair, body.template)
    detector = project / "model" / "pose_landmarker_lite.task"
    observations = detect_case(case, detector)
    head_data = head_observations(case, detector)
    triangulated = triangulate_observations(cameras, observations)
    initial_pose, initial_translation = initial_guess(body, triangulated, JOINT_INDEX, MODEL_TO_CHAIR)
    body_targets = FittingInputs.from_observations(cameras, observations, triangulated, JOINT_INDEX)
    head_targets = HeadTargets(cameras, head_data)
    mask_data = read_masks(mask_dir, cameras)
    fit_masks = SilhouetteFitter(cameras, mask_data, body.faces, chair)

    # All fits complete before reading the reference pose or accessing the side view.
    solved = {}
    for variant in VARIANTS:
        start = perf_counter()
        pose, translation = optimize(
            body, body_targets, initial_pose, initial_translation, constraints, "contact",
            head=head_targets if variant != "body" else None,
            silhouette=fit_masks if variant == "head_silhouette" else None,
            silhouette_weight=SILHOUETTE_LOSS_WEIGHT,
        )
        with torch.no_grad():
            vertices, joints = body(pose, translation)
            residual, depth = body_targets.residuals(joints)
        if not torch.isfinite(vertices).all() or not torch.isfinite(joints).all() or (depth <= 0).any():
            raise ValueError(f"Non-finite or invalid pose for {case.name}/{variant}")
        solved[variant] = (pose, translation, vertices.numpy(), joints.numpy(),
                           float(torch.linalg.vector_norm(residual, dim=1).mean()),
                           perf_counter() - start)

    ref = read_json(case / "reference" / "points.json")
    side = decode_camera(case, read_json(case / "reference" / "eval_camera.json"), "reference")
    original = reference_mesh(project, body, case)
    original_direction = head_direction(original)
    side_masks = SilhouetteFitter([side], read_masks(mask_dir, [side]), body.faces, chair)
    summary = {
        "case_id": case.name,
        "input_camera_ids": [camera.id for camera in cameras],
        "evaluation_camera_id": side.id,
        "contour_input": "Exact 2D visible-human masks rendered by Blender, with chair occlusion",
        "body_observation_count": len(body_targets.pixels),
        "head_observation_count": len(head_targets.pixel),
        "head_loss_weight": HEAD_LOSS_WEIGHT,
        "silhouette_loss_weight": SILHOUETTE_LOSS_WEIGHT,
        "silhouette_refresh_rounds": 4,
        "ref_head_angles": head_angles(original),
        "fits": {},
    }
    output.mkdir(parents=True, exist_ok=True)
    write_json(output / "head_observations.json", head_data)
    for variant, (pose, translation, v, j, image_px, elapsed) in solved.items():
        destination = output / variant
        destination.mkdir(exist_ok=True)
        mesh_path = destination / "mesh.npz"
        np.savez_compressed(mesh_path, vertices=v, faces=body.faces)
        save_pose(destination / "fit.npz", pose.numpy(), translation.numpy())
        joints_m = {name: j[JOINT_INDEX[name]].tolist() for name in ref["joints_m"]}
        write_json(destination / "joints.json", joints_m)
        input_mask_metrics = fit_masks.metrics(v, width=640)
        side_mask_metrics = side_masks.metrics(v, destination, width=640)[side.id]
        distances = [1000 * np.linalg.norm(np.asarray(xyz) - ref["joints_m"][name])
                     for name, xyz in joints_m.items()]
        side_px = [np.linalg.norm(side.project(xyz)[0] - ref["pixels"][side.id][name])
                   for name, xyz in joints_m.items()]
        result = {
            "head_angles": head_angles(v),
            "head_direction_error_deg": direction_error_deg(head_direction(v), original_direction),
            "reference_joint_error_mm": summarize(distances),
            "held_out_joint_error_px": summarize(side_px),
            "input_detector_mean_px": image_px,
            "input_contour": input_mask_metrics,
            "held_out_contour": side_mask_metrics,
            "geometry": chair_summary(assess_mesh(v, body.faces, chair, body.template)),
            "fitting_seconds": elapsed,
        }
        write_json(destination / "metrics.json", result)
        summary["fits"][variant] = result
    write_json(output / "summary.json", summary)
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project", type=Path, required=True)
    parser.add_argument("--masks", type=Path, required=True, help="Root containing <case-id>/masks")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--cases", nargs="+", default=["synth_001", "pilot_002", "pilot_006"])
    args = parser.parse_args()
    torch.set_num_threads(4)
    project = args.project.resolve()
    for case_id in args.cases:
        summary = compare_case(project, project / "data" / "cases" / case_id,
                               args.masks / case_id / "masks", args.output / case_id)
        print(json.dumps({"case": case_id, "metrics": {
            mode: {"head_deg": data["head_direction_error_deg"],
                   "side_iou": data["held_out_contour"]["iou"],
                   "joint_mm": data["reference_joint_error_mm"]["mean"],
                   "chair_hits": data["geometry"]["chair_intersecting_triangles"]}
            for mode, data in summary["fits"].items()}}, indent=2), flush=True)


if __name__ == "__main__":
    main()
