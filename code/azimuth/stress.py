"""Controlled missing-observation and penetration trials for synth_001."""
import argparse
from copy import deepcopy
from pathlib import Path

import numpy as np
import torch

from .body import BodyModel, JOINT_INDEX, MODEL_TO_CHAIR, load_pose, save_pose
from .case import decode_camera, load_cameras, read_json, write_json
from .collision import ChairConstraints, assess_mesh
from .detect import JOINT_NAMES
from .evaluate import draw_comparison
from .fit import FittingInputs, initial_guess, observed_error, optimize
from .reconstruct import triangulate_observations


def named_points(joints):
    return {name: joints[JOINT_INDEX[name]] for name in JOINT_NAMES}


def shifted_observations(cameras, points):
    views = {}
    for camera in cameras:
        per_view = {}
        for name, point in points.items():
            pixel, depth = camera.project(point)
            if depth <= 0:
                raise ValueError(f"Synthetic point {name} is behind {camera.id}")
            per_view[name] = {
                "pixel": pixel.tolist(), "valid": True,
                "visibility": 1., "presence": 1.,
            }
        views[camera.id] = per_view
    return {"model": "exact_shifted_smplx_projection", "views": views, "min_visibility": 0.}


def hide_observations(observations, joint_name, view_ids):
    masked = deepcopy(observations)
    for view_id in view_ids:
        masked["views"][view_id][joint_name] = {
            "pixel": None, "visibility": None, "presence": None, "valid": False,
        }
    return masked


def prepare(cameras, body, observations):
    triangulated = triangulate_observations(
        cameras, observations, observations.get("max_reprojection_error_px", 10.)
    )
    pose, translation = initial_guess(body, triangulated, JOINT_INDEX, MODEL_TO_CHAIR)
    targets = FittingInputs.from_observations(cameras, observations, triangulated, JOINT_INDEX)
    return triangulated, pose, translation, targets


def solve(body, constraints, prepared, mode):
    _, initial_pose, initial_translation, targets = prepared
    pose, translation = optimize(body, targets, initial_pose, initial_translation, constraints, mode)
    with torch.no_grad():
        vertices, joints = body.forward(pose, translation)
    return pose.numpy(), translation.numpy(), vertices.numpy(), named_points(joints.numpy())


def geometry_summary(vertices, body, chair):
    info = assess_mesh(vertices, body.faces, chair, body.template)
    hits = info["intersecting_triangles_by_component"]
    return {
        "triangle_inset_tolerance_mm": info["triangle_inset_tolerance_mm"],
        "intersecting_triangles": sum(hits.values()),
        "hits_by_component": {name: count for name, count in hits.items() if count},
        "maximum_sampled_penetration_mm": info["maximum_sampled_penetration_mm"],
        "seat_gap_mm": info["seat_gap_mm"],
        "feet_gap_mm": info["feet_gap_mm"],
        "ground_penetration_mm": info["ground_penetration_mm"],
        "enclosed_components": info["components_enclosed_by_human_mesh"],
    }


def controlled_penetration(project, output, cameras, body, chair, constraints):
    pose, translation = load_pose(project / "model" / "seated_pose.npz")
    with torch.no_grad():
        reference_v, _ = body.forward(torch.from_numpy(pose), torch.from_numpy(translation))
    diagnostic_shift = 0.012
    shifted_v = reference_v.numpy() - np.array([0., 0., diagnostic_shift])
    diagnostic = geometry_summary(shifted_v, body, chair)
    if not diagnostic["hits_by_component"].get("seat"):
        raise RuntimeError("Synthetic vertex shift did not penetrate the seat as intended")

    forced_shift = 0.028
    # Native SMPL-X +Y is mapped to chair +Z.
    bad_translation = torch.from_numpy(translation.copy())
    bad_translation[1] -= forced_shift
    with torch.no_grad():
        _, joints = body.forward(torch.from_numpy(pose), bad_translation, mesh=False)
    observations = shifted_observations(cameras, named_points(joints.numpy()))
    prepared = prepare(cameras, body, observations)
    modes = {}
    for mode in ("image_only", "collision", "contact"):
        fitted_pose, fitted_translation, vertices, points = solve(body, constraints, prepared, mode)
        modes[mode] = {
            "geometry": geometry_summary(vertices, body, chair),
            "mean_observation_error_px": observed_error(cameras, points, observations)["all"]["mean"],
        }
        destination = output / "penetration" / mode
        destination.mkdir(parents=True, exist_ok=True)
        save_pose(destination / "fit.npz", fitted_pose, fitted_translation)
        np.savez_compressed(destination / "mesh.npz", vertices=vertices, faces=body.faces)
    write_json(output / "penetration" / "observations.json", observations)
    baseline = modes["image_only"]["geometry"]
    constrained = modes["contact"]["geometry"]
    if not baseline["hits_by_component"].get("seat"):
        raise RuntimeError("Conflicting synthetic observations did not induce seat penetration")
    if constrained["maximum_sampled_penetration_mm"] >= baseline["maximum_sampled_penetration_mm"]:
        raise RuntimeError("Seat penetration did not improve with constraints")
    return {
        "direct_mesh_shift_mm": diagnostic_shift * 1000,
        "direct_mesh_shift_geometry": diagnostic,
        "observation_shift_mm": forced_shift * 1000,
        "observation_source": "Exact projections of intentionally lowered reference joints, not image detections",
        "initial_pose": "Same generic pose, initialized from the shifted observing cameras for all modes",
        "fits": modes,
    }


def joint_distance(estimate, truth):
    if estimate is None:
        return None
    return float(np.linalg.norm(np.asarray(estimate) - truth) * 1000)


def fitted_provenance(result):
    if result["point_m"] is not None:
        return "image_supported"
    if result["valid_view_count"] > 1:
        return "multiple_2d_views_and_prior"
    if result["valid_view_count"] == 1:
        return "single_view_and_prior"
    return "pose_prior_and_contact"


def controlled_occlusion(project, case, output, cameras, body, chair, constraints):
    observations = read_json(project / "outputs" / "synth_001" / "mediapipe_lite" / "observations.json")
    refs = read_json(case / "reference" / "points.json")
    side_info = read_json(case / "reference" / "eval_camera.json")
    side = decode_camera(case, side_info, "reference")
    baseline = triangulate_observations(cameras, observations, observations["max_reprojection_error_px"])
    full = {
        name: np.asarray(value, dtype=float) for name, value in
        read_json(project / "outputs" / "synth_001" / "contact" / "joints.json").items()
    }
    destination = output / "occlusion"
    destination.mkdir(parents=True, exist_ok=True)
    cases = {}
    for label, name, view_ids in (
        ("knee_missing_one_view", "left_knee", ["right"]),
        ("ankle_missing_all_views", "right_ankle", [cam.id for cam in cameras]),
    ):
        hidden = hide_observations(observations, name, view_ids)
        prepared = prepare(cameras, body, hidden)
        result = prepared[0][name]
        _, _, vertices, points = solve(body, constraints, prepared, "contact")
        expected = np.asarray(refs["joints_m"][name])
        cases[label] = {
            "joint": name,
            "masked_camera_ids": view_ids,
            "triangulation": result,
            "triangulated_error_mm": joint_distance(result["point_m"], expected),
            "full_view_triangulated_error_mm": joint_distance(baseline[name]["point_m"], expected),
            "fitted_joint_m": points[name].tolist(),
            "fitted_error_mm": joint_distance(points[name], expected),
            "full_view_fitted_error_mm": joint_distance(full[name], expected),
            "fitted_provenance": fitted_provenance(result),
            "geometry": geometry_summary(vertices, body, chair),
        }
        refs_pixels = {joint: refs["pixels"][side.id][joint] for joint in points}
        reprojection = {joint: side.project(point)[0] for joint, point in points.items()}
        draw_comparison(
            case / side_info["image"], destination / f"{label}.png", side.id,
            refs_pixels, reprojection, {}, True,
            estimate_label="SMPL-X fitted with masked detections",
        )
        write_json(destination / f"{label}_joints.json", {
            joint: {
                "point_m": point.tolist(),
                "source": fitted_provenance(prepared[0][joint]),
            }
            for joint, point in points.items()
        })
    knee = cases["knee_missing_one_view"]["triangulation"]
    ankle = cases["ankle_missing_all_views"]["triangulation"]
    if knee["status"] != "observed" or len(knee["support"]) != 2:
        raise RuntimeError("The visible two-view knee was not recovered")
    if ankle["status"] != "insufficient_views" or ankle["point_m"] is not None:
        raise RuntimeError("Expected no triangulated ankle from fully masked views")
    return {
        "observation_source": "MediaPipe detections with selected observation entries removed",
        "evaluation_view": side.id,
        "fits": cases,
    }


def pilot_scan(project, pilot_cases, output, body, chair, constraints):
    """Look for chair penetration on actual detector outputs for rendered poses."""
    from .detect import detect_case

    cases = sorted(path for path in pilot_cases.glob("pilot_*") if (path / "cameras.json").is_file())
    if not cases:
        raise ValueError(f"No rendered pilot cases found in {pilot_cases}")
    model = project / "model" / "pose_landmarker_lite.task"
    output.mkdir(parents=True, exist_ok=True)
    summary = {}
    for case in cases:
        cameras = load_cameras(case)
        observations = detect_case(case, model)
        try:
            prepared = prepare(cameras, body, observations)
        except ValueError as err:
            summary[case.name] = {"status": "fit_unavailable", "reason": str(err)}
            continue
        pose, translation, vertices, points = solve(body, constraints, prepared, "image_only")

        def metrics(v, points):
            return {
                "geometry": geometry_summary(v, body, chair),
                "mean_observation_error_px": observed_error(cameras, points, observations)["all"]["mean"],
            }

        baseline = metrics(vertices, points)
        record = {"status": "fit", "image_only": baseline}
        summary[case.name] = record
        geometry = baseline["geometry"]
        if geometry["intersecting_triangles"] or geometry["enclosed_components"]:
            for mode in ("image_only", "collision", "contact"):
                if mode != "image_only":
                    pose, translation, vertices, points = solve(body, constraints, prepared, mode)
                    record[mode] = metrics(vertices, points)
                destination = output / case.name / mode
                destination.mkdir(parents=True, exist_ok=True)
                save_pose(destination / "fit.npz", pose, translation)
                np.savez_compressed(destination / "mesh.npz", vertices=vertices, faces=body.faces)
            write_json(output / case.name / "observations.json", observations)
        write_json(output / "scan.json", summary)
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--pilot-cases", type=Path, help="Optional directory with rendered pilot cases")
    args = parser.parse_args()
    torch.set_num_threads(4)
    project, output = args.project.resolve(), args.output.resolve()
    case = project / "data" / "cases" / "synth_001"
    cameras = load_cameras(case)
    body = BodyModel(project / "model" / "smplx" / "SMPLX_NEUTRAL.npz")
    chair = read_json(project / "model" / "chair.json")
    constraints = ChairConstraints(chair, body.template)
    result = {
        "penetration": controlled_penetration(project, output, cameras, body, chair, constraints),
        "occlusion": controlled_occlusion(project, case, output, cameras, body, chair, constraints),
    }
    write_json(output / "metrics.json", result)
    if args.pilot_cases:
        pilot_scan(project, args.pilot_cases, output / "natural_pilot", body, chair, constraints)
    print(f"Saved controlled trials to {output / 'metrics.json'}")


if __name__ == "__main__":
    main()
