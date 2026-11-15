"""Compare observation weights on held-out poses using identical triangulation."""
import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

from ..case import decode_camera, load_cameras, read_json, write_json
from ..detect import JOINT_NAMES
from ..geometry import reconstruct_joint
from .reliability import FEATURE_NAMES, feature_rows, vector


def score(checkpoint, features):
    standardized = (np.asarray(vector(features)) - checkpoint["mean"]) / checkpoint["scale"]
    logit = np.clip(standardized @ checkpoint["weights"] + checkpoint["bias"], -40, 40)
    return float(1 / (1 + np.exp(-logit)))


def geometry_reliability(features):
    # Two cues in image-diagonal units, plus an unweighted visibility prior.
    error = features["epipolar_min"] + 0.5 * features["loo_reprojection"]
    return max(.05, features["visibility"] / (1 + 100*error))


def observation_weights(cameras, views, joint, method, checkpoint=None):
    if method == "equal":
        return None
    if method not in ("geometric_rule", "learned"):
        raise ValueError(f"Unknown weighting method: {method}")
    features = feature_rows(cameras, views, joint)
    weights = {}
    for camera in cameras:
        record = views[camera.id][joint]
        if not record["valid"]:
            continue
        item = features.get(camera.id)
        if item is None:
            weights[camera.id] = max(.05, record["visibility"])
        elif method == "learned":
            weights[camera.id] = max(.05, score(checkpoint, item))
        else:
            weights[camera.id] = geometry_reliability(item)
    return weights


def reconstruction_methods(cameras, views, joint, checkpoint):
    pixels = {cam.id: views[cam.id][joint]["pixel"] for cam in cameras
              if views[cam.id][joint]["valid"]}
    return {
        method: reconstruct_joint(
            cameras, pixels, max_error_px=10.,
            observation_weights=observation_weights(cameras, views, joint, method, checkpoint),
        )
        for method in ("equal", "geometric_rule", "learned")
    }


def evaluate(cases_root, training_data, weights_path, output):
    observations = read_json(training_data / "observations.json")
    manifest = read_json(training_data / "manifest.json")
    checkpoint = read_json(weights_path)
    if checkpoint["feature_names"] != list(FEATURE_NAMES):
        raise ValueError("Unexpected checkpoint feature order")
    test_cases = manifest["split"]["test"]
    errors, side_errors = defaultdict(list), defaultdict(list)
    by_joint = defaultdict(lambda: defaultdict(list))
    per_case = {}
    for case_id in test_cases:
        case = (cases_root / case_id).resolve()
        cameras = load_cameras(case)
        side = decode_camera(case, read_json(case / "reference" / "eval_camera.json"), "reference")
        views = observations[case_id]["views"]
        reference = read_json(case / "reference" / "points.json")
        per_case[case_id] = {}
        for name in JOINT_NAMES:
            true = np.asarray(reference["joints_m"][name])
            methods = reconstruction_methods(cameras, views, name, checkpoint)
            per_case[case_id][name] = {}
            for method, result in methods.items():
                point = result["point_m"]
                error = None if point is None else float(np.linalg.norm(point - true) * 1000)
                per_case[case_id][name][method] = {"error_mm": error, "support": result["support"]}
                if error is not None:
                    errors[method].append(error)
                    by_joint[method][name.split("_",1)[1]].append(error)
                    projection, depth = side.project(point)
                    if depth > 0:
                        side_errors[method].append(float(np.linalg.norm(projection -
                                                       reference["pixels"][side.id][name])))
    total = len(test_cases) * len(JOINT_NAMES)
    summary = {"test_poses": test_cases, "total_joints": total,
               "estimator": "same robust calibrated DLT; only weights change",
               "methods": {}}
    for name in ("equal", "geometric_rule", "learned"):
        found = errors[name]
        summary["methods"][name] = {
            "estimated": len(found),
            "coverage": len(found) / total,
            "mean_mm": float(np.mean(found)) if found else None,
            "median_mm": float(np.median(found)) if found else None,
            "p90_mm": float(np.quantile(found, .9)) if found else None,
            "mean_held_out_px": float(np.mean(side_errors[name])) if side_errors[name] else None,
            "mean_mm_by_joint_type": {joint: float(np.mean(distances))
                                      for joint, distances in by_joint[name].items()}
        }
    output.mkdir(parents=True, exist_ok=True)
    write_json(output / "weight_comparison.json", summary)
    write_json(output / "weight_comparison_by_case.json", per_case)
    return summary


def compare_fitted(cases_root, training_data, checkpoint, project):
    import torch
    from ..body import BodyModel, JOINT_INDEX, MODEL_TO_CHAIR
    from ..collision import ChairConstraints, assess_mesh
    from ..fit import FittingInputs, initial_guess, optimize
    from ..reconstruct import triangulate_observations

    torch.set_num_threads(4)
    body = BodyModel(project / "model" / "smplx" / "SMPLX_NEUTRAL.npz")
    chair = read_json(project / "model" / "chair.json")
    constraints = ChairConstraints(chair, body.template)
    observations = read_json(training_data / "observations.json")
    test_ids = read_json(training_data / "manifest.json")["split"]["test"]
    methods = ("equal", "geometric_rule", "learned")
    records = {name: {} for name in methods}
    for case_id in test_ids:
        case = (cases_root / case_id).resolve()
        cameras = load_cameras(case)
        side = decode_camera(case, read_json(case / "reference" / "eval_camera.json"), "reference")
        observation = observations[case_id]
        views = observation["views"]
        reference = read_json(case / "reference" / "points.json")
        unweighted = triangulate_observations(cameras, observation)
        initial_pose, initial_t = initial_guess(body, unweighted, JOINT_INDEX, MODEL_TO_CHAIR)
        for method in methods:
            weights = {joint: ({camera.id: 1. for camera in cameras} if method == "equal"
                               else observation_weights(cameras, views, joint, method, checkpoint))
                       for joint in JOINT_NAMES}
            triangulated = triangulate_observations(cameras, observation, joint_weights=weights)
            targets = FittingInputs.from_observations(cameras, observation, triangulated, JOINT_INDEX, weights)
            pose, translation = optimize(body, targets, initial_pose, initial_t, constraints, "contact")
            with torch.no_grad():
                vertices, joints = body(pose, translation)
            if not torch.isfinite(vertices).all():
                raise ValueError(f"Non-finite fitted mesh: {case_id}/{method}")
            j = joints.numpy()
            errors_mm, errors_px = [], []
            for name in JOINT_NAMES:
                point = j[JOINT_INDEX[name]]
                errors_mm.append(float(np.linalg.norm(point - reference["joints_m"][name]) * 1000))
                pixel, depth = side.project(point)
                if depth > 0:
                    errors_px.append(float(np.linalg.norm(pixel - reference["pixels"][side.id][name])))
            geometry = assess_mesh(vertices.numpy(), body.faces, chair, body.template)
            records[method][case_id] = {
                "mean_joint_error_mm": float(np.mean(errors_mm)),
                "mean_held_out_error_px": float(np.mean(errors_px)) if errors_px else None,
                "support_count": sum(row["point_m"] is not None for row in triangulated.values()),
                "seat_gap_mm": geometry["seat_gap_mm"],
                "ground_penetration_mm": geometry["ground_penetration_mm"],
                "chair_intersecting_triangles": sum(geometry["intersecting_triangles_by_component"].values()),
                "maximum_sampled_penetration_mm": geometry["maximum_sampled_penetration_mm"],
            }
    return {method: {
        "mean_joint_error_mm": float(np.mean([r["mean_joint_error_mm"] for r in cases.values()])),
        "mean_held_out_error_px": float(np.mean([value for r in cases.values()
                                               if (value := r["mean_held_out_error_px"]) is not None]))
        if any(r["mean_held_out_error_px"] is not None for r in cases.values()) else None,
        "by_pose": cases,
    } for method, cases in records.items()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cases", type=Path, required=True)
    parser.add_argument("--training-data", type=Path, required=True)
    parser.add_argument("--weights", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--fit-project", type=Path, help="Also compare full SMPL-X contact fits")
    args = parser.parse_args()
    result = evaluate(args.cases, args.training_data, args.weights, args.output)
    if args.fit_project:
        result["smplx_contact_fits"] = compare_fitted(
            args.cases, args.training_data, read_json(args.weights), args.fit_project
        )
        write_json(args.output / "weight_comparison.json", result)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
