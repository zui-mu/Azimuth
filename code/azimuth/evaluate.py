"""Evaluate automatic pose estimates against a synthetic Blender reference."""

from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from .case import BONES, decode_camera, finite_array, load_cameras, read_json, write_json


CYAN = "#67e5dd"
GOLD = "#ffda85"
ORANGE = "#fa9b58"
INK = "#122229"


def summarize(errors):
    points = list(errors)
    if not points:
        return {"count": 0, "mean": None, "median": None, "max": None}
    return {
        "count": len(points),
        "mean": float(np.mean(points)),
        "median": float(np.median(points)),
        "max": float(max(points)),
    }


def draw_comparison(source, destination, camera_id, reference, estimate, rejected, held_out, *, estimate_label=None,
                    reference_label="Blender joint projection"):
    with Image.open(source) as original:
        image = original.convert("RGB")
    draw = ImageDraw.Draw(image)
    for name, point in (estimate | rejected).items():
        draw.line((tuple(reference[name]), tuple(point)), fill=INK, width=2)
    for a, b in BONES:
        if a in estimate and b in estimate:
            endpoints = (tuple(estimate[a]), tuple(estimate[b]))
            draw.line(endpoints, fill=INK, width=4)
            draw.line(endpoints, fill=CYAN, width=2)
    for x, y in reference.values():
        draw.line((x - 4, y, x + 4, y), fill=INK, width=3)
        draw.line((x, y - 4, x, y + 4), fill=INK, width=3)
        draw.line((x - 4, y, x + 4, y), fill=GOLD)
        draw.line((x, y - 4, x, y + 4), fill=GOLD)
    for points, color in ((estimate, CYAN), (rejected, ORANGE)):
        for x, y in points.values():
            draw.ellipse((x - 3, y - 3, x + 3, y + 3), fill=color, outline=INK)

    # The legend stays away from the centered subject in the synthetic photo.
    font = ImageFont.load_default(size=15)
    title = font if image.width < 420 else ImageFont.load_default(size=19)
    labels = [(reference_label, GOLD)]
    if held_out:
        labels.append((estimate_label or "Points recovered from 3 input views", CYAN))
    else:
        labels.append((estimate_label or "Accepted MediaPipe detection", CYAN))
        if estimate_label is None:
            labels.append(("Rejected detection", ORANGE))
    heading = f"{camera_id.upper()}  /  " + ("HELD OUT" if held_out else "INPUT VIEW")
    width = max(draw.textlength(heading, font=title),
                *(draw.textlength(label, font=font) + 16 for label, _ in labels))
    if image.width >= width + 48 and image.height >= 130:
        draw.rounded_rectangle((16, 16, 16 + width + 28, 60 + 22 * len(labels)),
                               radius=8, fill=INK)
        draw.text((30, 26), heading, font=title, fill="#ffffff")
        for row, (label, color) in enumerate(labels):
            y = 55 + 22 * row
            draw.ellipse((30, y + 5, 37, y + 12), fill=color)
            draw.text((46, y), label, font=font, fill="#e6efee")
    image.save(destination)


def evaluate_detection(case_dir, output_dir, observations, joints):
    """Compare observed 2D points and recovered 3D joints to matching landmarks."""
    case_dir, output_dir = Path(case_dir).resolve(), Path(output_dir)
    inputs = load_cameras(case_dir)
    input_ids = [camera.id for camera in inputs]
    side_camera = read_json(case_dir / "reference" / "eval_camera.json")
    side = decode_camera(case_dir, side_camera, "reference")
    if side.id in input_ids:
        raise ValueError("The held-out camera must have a distinct ID.")
    if set(observations["views"]) != set(input_ids):
        raise ValueError("Detection views must match the three input cameras.")
    targets = read_json(case_dir / "reference" / "points.json")
    world = {name: finite_array(point, (3,), name) for name, point in targets["joints_m"].items()}
    if not world:
        raise ValueError("The case has no reference joints.")
    pixels = {
        camera_id: {
            name: finite_array(targets["pixels"][camera_id][name], (2,), f"{camera_id}/{name}")
            for name in world
        }
        for camera_id in [*input_ids, side.id]
    }
    per_joint = {name: {"detector_error_px": {}, "joint_error_mm": None,
                        "held_out_error_px": None} for name in world}
    all_detected, all_accepted, by_view = [], [], {}
    overlays = []
    for camera in inputs:
        accepted, rejected, raw_errors, valid_errors = {}, {}, [], []
        for name, observation in observations["views"][camera.id].items():
            if name not in world or observation["pixel"] is None:
                continue
            point = finite_array(observation["pixel"], (2,), f"{camera.id}/{name}")
            error = float(np.linalg.norm(point - pixels[camera.id][name]))
            valid = observation["valid"]
            per_joint[name]["detector_error_px"][camera.id] = {"value": error, "accepted": valid}
            raw_errors.append(error)
            if valid:
                accepted[name] = point
                valid_errors.append(error)
            else:
                rejected[name] = point
        all_detected.extend(raw_errors)
        all_accepted.extend(valid_errors)
        by_view[camera.id] = {
            "all_detected": summarize(raw_errors),
            "accepted": summarize(valid_errors),
            "expected_joint_count": len(world),
            "accepted_coverage": len(valid_errors) / len(world),
        }
        overlays.append((case_dir / "images" / f"{camera.id}.png", camera.id, accepted, rejected, False))

    held_out, errors_mm, held_out_errors = {}, [], []
    support_counts = {str(n): 0 for n in range(len(inputs) + 1)}
    for name, target in world.items():
        result = joints.get(name, {})
        point = result.get("point_m")
        support = result.get("support", [])
        if not set(support) <= set(input_ids) or len(support) != len(set(support)):
            raise ValueError(f"Invalid input camera support for {name}.")
        per_joint[name]["support"] = support
        support_counts[str(len(support))] += 1
        if point is None:
            continue
        point = finite_array(point, (3,), name)
        error = float(np.linalg.norm(point - target) * 1000)
        errors_mm.append(error)
        per_joint[name]["joint_error_mm"] = error
        projection, depth = side.project(point)
        if depth > 1e-12:
            held_out[name] = projection
            error_px = float(np.linalg.norm(projection - pixels[side.id][name]))
            held_out_errors.append(error_px)
            per_joint[name]["held_out_error_px"] = error_px
    overlays.append((case_dir / side_camera["image"], side.id, held_out, {}, True))

    output_dir.mkdir(parents=True, exist_ok=True)
    for source, camera_id, estimate, rejected, is_held_out in overlays:
        draw_comparison(source, output_dir / f"overlay_{camera_id}.png", camera_id,
                        pixels[camera_id], estimate, rejected, is_held_out)
    metrics = {
        "model": observations["model"],
        "min_visibility": observations["min_visibility"],
        "max_reprojection_error_px": observations.get("max_reprojection_error_px"),
        "comparison_reference": "Blender SMPL-X joint centers, including occluded points",
        "input_camera_ids": input_ids,
        "evaluation_camera_id": side.id,
        "joint_count": len(world),
        "recovered_joint_count": len(errors_mm),
        "reconstruction_coverage": len(errors_mm) / len(world),
        "detector_error_px": {
            "all_detected": summarize(all_detected),
            "accepted": summarize(all_accepted),
            "by_view": by_view,
        },
        "joint_error_mm": summarize(errors_mm),
        "held_out_error_px": summarize(held_out_errors),
        "support_counts": support_counts,
        "per_joint": per_joint,
    }
    write_json(output_dir / "metrics.json", metrics)
    return metrics
