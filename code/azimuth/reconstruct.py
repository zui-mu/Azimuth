"""Reconstruct chair-space joints from image observations."""
from collections import Counter
from pathlib import Path
from math import isfinite

from .case import load_cameras, write_json
from .detect import JOINT_NAMES, detect_case
from .geometry import reconstruct_joint


def triangulate_observations(cameras, observations, max_error_px=10.0, min_parallax_deg=1.0,
                             *, joint_weights=None):
    """Use only valid image observations for the input cameras."""
    if not isfinite(max_error_px) or max_error_px <= 0:
        raise ValueError("max_error_px must be finite and positive")
    if not isfinite(min_parallax_deg) or not 0 < min_parallax_deg <= 90:
        raise ValueError("min_parallax_deg must be in (0, 90]")
    views = observations["views"]
    if views.keys() != {camera.id for camera in cameras}:
        raise ValueError("Observation IDs must match the input cameras")
    results = {}
    for name in JOINT_NAMES:
        pixels = {
            camera.id: item["pixel"]
            for camera in cameras
            if (item := views[camera.id][name])["valid"]
        }
        result = reconstruct_joint(cameras, pixels, min_parallax_deg, max_error_px,
                                   observation_weights=(joint_weights or {}).get(name))
        result["valid_view_count"] = len(pixels)
        results[name] = result
    return results


def reconstruct_case(case_dir, model_path, output_dir, min_visibility, max_error_px):
    """Run the detector and triangulation with no access to reference labels."""
    case_dir, output_dir = Path(case_dir), Path(output_dir)
    cameras = load_cameras(case_dir)
    observations = detect_case(case_dir, model_path, min_visibility)
    joints = triangulate_observations(cameras, observations, max_error_px)
    output_dir.mkdir(parents=True, exist_ok=True)
    observations["max_reprojection_error_px"] = max_error_px
    write_json(output_dir / "observations.json", observations)
    write_json(output_dir / "joints.json", joints)
    return observations, joints


def summarize(observations, joints):
    counts = Counter(item["status"] for item in joints.values())
    return {
        "input_camera_ids": list(observations["views"]),
        "joint_count": len(joints),
        "status_counts": dict(counts),
    }
