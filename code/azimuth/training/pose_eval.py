"""Score direct RGB pose predictions and optional per-case geometric refinement."""

from pathlib import Path

import numpy as np
import torch

from ..body import BodyModel, JOINT_INDEX, MODEL_TO_CHAIR, load_pose, save_pose
from ..case import decode_camera, load_cameras, read_json, write_json
from ..collision import ChairConstraints, assess_mesh
from ..detect import JOINT_NAMES, LANDMARK_INDICES, detect_case
from ..fit import FittingInputs, initial_guess, optimize
from ..head import HEAD_LANDMARK_INDICES, head_direction_error_deg
from ..pose_evidence import HeadTargets
from ..reconstruct import triangulate_observations


BODY_NAMES = (*JOINT_NAMES, "pelvis")


def _as_initial_pose(pose, translation):
    pose = torch.as_tensor(pose, dtype=torch.float32, device="cpu").detach()
    translation = torch.as_tensor(translation, dtype=torch.float32, device="cpu").detach()
    if pose.shape != (55, 3) or translation.shape != (3,):
        raise ValueError("Expected native SMPL-X axis angles (55,3) and translation (3,)")
    if not torch.isfinite(pose).all() or not torch.isfinite(translation).all():
        raise ValueError("Pose and translation must be finite")
    return pose, translation


def _assets(project):
    model_dir = Path(project) / "model"
    body = BodyModel(model_dir / "smplx" / "SMPLX_NEUTRAL.npz")
    chair = read_json(model_dir / "chair.json")
    return body, chair, model_dir / "pose_landmarker_lite.task"


def _observations(case, detector):
    cameras = load_cameras(case)
    detections = detect_case(
        case, detector, landmark_indices={**LANDMARK_INDICES, **HEAD_LANDMARK_INDICES}
    )
    body_views = {
        camera.id: {
            name: detections["views"][camera.id][name] for name in JOINT_NAMES
        } for camera in cameras
    }
    head_views = {
        camera.id: {
            name: detections["views"][camera.id][name] for name in HEAD_LANDMARK_INDICES
        } for camera in cameras
    }
    observations = {**detections, "views": body_views}
    triangulated = triangulate_observations(cameras, observations)
    targets = FittingInputs.from_observations(cameras, observations, triangulated, JOINT_INDEX)
    seen_head = [
        name for camera_view in head_views.values()
        for name, observation in camera_view.items() if observation["valid"]
    ]
    head = None
    if len(seen_head) >= 4 and len(set(seen_head)) >= 2:
        head = HeadTargets(cameras, {"views": head_views})
    return cameras, triangulated, targets, head


def _mesh(body, parameters):
    with torch.no_grad():
        vertices, joints = body(*parameters)
    if not torch.isfinite(vertices).all() or not torch.isfinite(joints).all():
        raise ValueError("SMPL-X returned non-finite geometry")
    return vertices.numpy(), joints.numpy()


def _export(body, parameters, vertices, directory):
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    save_pose(directory / "pose.npz", *(value.numpy() for value in parameters))
    np.savez_compressed(directory / "mesh.npz", vertices=vertices, faces=body.faces)


def _contact_metrics(vertices, body, chair):
    geometry = assess_mesh(vertices, body.faces, chair, body.template)
    return {
        "seat_gap_mm": geometry["seat_gap_mm"],
        "feet_gap_mm": geometry["feet_gap_mm"],
        "chair_intersecting_triangles": sum(geometry["intersecting_triangles_by_component"].values()),
        "intersecting_triangles_by_component": geometry["intersecting_triangles_by_component"],
        "enclosed_chair_components": geometry["components_enclosed_by_human_mesh"],
        "maximum_sampled_penetration_mm": geometry["maximum_sampled_penetration_mm"],
        "ground_penetration_mm": geometry["ground_penetration_mm"],
        "triangle_inset_tolerance_mm": geometry["triangle_inset_tolerance_mm"],
    }


def _scores(vertices, joints, actual_vertices, actual_joints, body, chair, side_camera):
    indices = [JOINT_INDEX[name] for name in BODY_NAMES]
    point_errors = 1000 * np.linalg.norm(joints[indices] - actual_joints[indices], axis=1)
    held_out = []
    if side_camera is not None:
        for index in indices[:-1]:
            ours, ours_depth = side_camera.project(joints[index])
            target, reference_depth = side_camera.project(actual_joints[index])
            if ours_depth > 0 and reference_depth > 0:
                held_out.append(float(np.linalg.norm(ours - target)))
    return {
        "joint_mpjpe_mm": float(point_errors[:-1].mean()),
        "pelvis_error_mm": float(point_errors[-1]),
        "mesh_mpvpe_mm": float(1000 * np.linalg.norm(vertices - actual_vertices, axis=1).mean()),
        "joint_error_by_name_mm": dict(zip(BODY_NAMES, point_errors.tolist())),
        "head_direction_error_deg": float(head_direction_error_deg(vertices, actual_vertices)),
        "held_out_reprojection_px": float(np.mean(held_out)) if held_out else None,
        "held_out_joint_count": len(held_out),
        "contact": _contact_metrics(vertices, body, chair),
    }


def evaluate_predictions(project, case_dir, pose_path, predicted_pose, predicted_transl,
                         mean_pose, mean_transl, output_dir, refine=True, *,
                         camera_pose=None, camera_transl=None):
    """Compare initializers fairly, then score against the untouched reference."""
    case_dir, output_dir = Path(case_dir).resolve(), Path(output_dir)
    body, chair, detector = _assets(project)
    cameras, triangulated, targets, head = _observations(case_dir, detector)
    geometric = initial_guess(body, triangulated, JOINT_INDEX, MODEL_TO_CHAIR)
    learned = _as_initial_pose(predicted_pose, predicted_transl)
    mean = _as_initial_pose(mean_pose, mean_transl)
    parameter_sets = {
        "training_mean": mean,
        "learned": learned,
        "geometry_initial": geometric,
    }
    if (camera_pose is None) != (camera_transl is None):
        raise ValueError("Pass both camera-only pose and translation together")
    if camera_pose is not None:
        parameter_sets["camera_only"] = _as_initial_pose(camera_pose, camera_transl)
    if refine:
        constraints = ChairConstraints(chair, body.template)
        refinement_initializers = {"learned_refined": learned, "geometry_refined": geometric,
                                   "mean_refined": mean}
        for name, initial in refinement_initializers.items():
            parameter_sets[name] = optimize(body, targets, *initial, constraints, "contact", head=head)

    # Ground-truth labels and the fourth view are loaded only after fitting.
    actual = _as_initial_pose(*load_pose(pose_path))
    actual_vertices, actual_joints = _mesh(body, actual)
    side_path = case_dir / "reference" / "eval_camera.json"
    side = decode_camera(case_dir, read_json(side_path), "reference") if side_path.is_file() else None
    if side is not None and side.id in {camera.id for camera in cameras}:
        raise ValueError("The evaluation camera cannot also be an input camera")
    result = {
        "case_id": case_dir.name,
        "input_camera_ids": [camera.id for camera in cameras],
        "held_out_camera_id": side.id if side is not None else None,
        "refinement": {
            "enabled": bool(refine),
            "head_keypoints_used": bool(refine and head is not None),
            "mode": "regular seated contact" if refine else None,
        },
        "variants": {},
    }
    for name, parameters in parameter_sets.items():
        vertices, joints = _mesh(body, parameters)
        metrics = _scores(vertices, joints, actual_vertices, actual_joints, body, chair, side)
        destination = output_dir / name
        _export(body, parameters, vertices, destination)
        write_json(destination / "metrics.json", metrics)
        result["variants"][name] = metrics
    write_json(output_dir / "metrics.json", result)
    return result


def refine_prediction(project, case_dir, predicted_pose, predicted_transl, output_dir):
    """Refine a new prediction without loading any reference data."""
    case_dir, output_dir = Path(case_dir).resolve(), Path(output_dir)
    body, chair, detector = _assets(project)
    cameras, _, targets, head = _observations(case_dir, detector)
    initial = _as_initial_pose(predicted_pose, predicted_transl)
    constraints = ChairConstraints(chair, body.template)
    fitted = optimize(body, targets, *initial, constraints, "contact", head=head)
    vertices, _ = _mesh(body, fitted)
    _export(body, fitted, vertices, output_dir)
    result = {
        "input_camera_ids": [camera.id for camera in cameras],
        "refinement": {"head_keypoints_used": head is not None, "mode": "regular seated contact"},
        "contact": _contact_metrics(vertices, body, chair),
    }
    write_json(output_dir / "metrics.json", result)
    return result
