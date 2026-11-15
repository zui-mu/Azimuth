"""Load a calibrated photo case and verify a synthetic reference."""
import json
from pathlib import Path, PurePosixPath

import numpy as np
from PIL import Image, ImageDraw

from .geometry import Camera, reconstruct_joint


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path, data):
    path.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def finite_array(value, shape, name):
    try:
        array = np.asarray(value, dtype=float)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"Invalid {name}") from exc
    if array.shape != shape or not np.isfinite(array).all():
        raise ValueError(f"Invalid {name}: expected finite values with shape {shape}")
    return array


def decode_camera(case_dir, item, image_directory):
    if not isinstance(item, dict):
        raise ValueError("Each camera must be an object")
    required_fields = ("id", "image", "width", "height", "K", "R", "t", "distortion")
    if not all(key in item for key in required_fields):
        raise ValueError("Camera calibration fields are missing")
    name, image = item["id"], item["image"]
    if not isinstance(name, str) or not name or not isinstance(image, str) or "\\" in image:
        raise ValueError("Invalid camera ID or image path")
    relative = PurePosixPath(image)
    if relative.parts != (image_directory, f"{name}.png"):
        raise ValueError(f"Expected {image_directory}/<camera-id>.png for {name}")
    path = case_dir / relative
    if path.resolve().parent != (case_dir / image_directory).absolute():
        raise ValueError(f"Image path must stay inside {image_directory}: {image}")
    width, height = item["width"], item["height"]
    if type(width) is not int or type(height) is not int or min(width, height) < 1:
        raise ValueError(f"Invalid calibrated image dimensions for {name}")
    K = finite_array(item["K"], (3, 3), f"{name}.K")
    R = finite_array(item["R"], (3, 3), f"{name}.R")
    t = finite_array(item["t"], (3,), f"{name}.t")
    distortion = finite_array(item["distortion"], (5,), f"{name}.distortion")
    if min(K[0, 0], K[1, 1]) <= 0 or not np.allclose(K[2], (0., 0., 1.)) or abs(K[1,0]) > 1e-8:
        raise ValueError(f"Invalid pinhole intrinsics for {name}")
    if not np.allclose(R @ R.T, np.eye(3), atol=1e-5) or not np.isclose(np.linalg.det(R), 1.):
        raise ValueError(f"Invalid proper rotation for {name}")
    if np.any(distortion):
        raise ValueError(f"Synthetic pinhole case requires zero lens distortion for {name}")
    with Image.open(path) as rgb:
        rgb.load()
        if rgb.format != "PNG" or rgb.size != (width, height):
            raise ValueError(f"PNG dimensions do not match calibration for {name}")
    return Camera(name, K, R, t, width, height)


def load_cameras(case_dir):
    """Load the three input cameras without accessing any reference data."""
    case_dir = Path(case_dir).resolve()
    items = read_json(case_dir / "cameras.json")
    if not isinstance(items, list) or len(items) != 3:
        raise ValueError("Expected three input cameras")
    cameras = [decode_camera(case_dir, item, "images") for item in items]
    if len({cam.id for cam in cameras}) != len(cameras):
        raise ValueError("Input camera IDs must be unique")
    return cameras


BONES = tuple((f"{side}_{a}", f"{side}_{b}") for side in ("left", "right") for a, b in
              (("shoulder", "elbow"), ("elbow", "wrist"), ("shoulder", "hip"),
               ("hip", "knee"), ("knee", "ankle"))) + (
                   ("left_shoulder", "right_shoulder"), ("left_hip", "right_hip")
               )


def draw_overlay(source, destination, projected, observed, joints, corners):
    with Image.open(source) as original:
        image = original.convert("RGB")
    draw = ImageDraw.Draw(image)
    for a, b in BONES:
        if a in projected and b in projected:
            draw.line([tuple(projected[a]), tuple(projected[b])], fill="#182932", width=4)
            draw.line([tuple(projected[a]), tuple(projected[b])], fill="#5dd6d1", width=2)
    for name, (x, y) in projected.items():
        color = "#ffcd76" if name in corners else "#5dd6d1"
        draw.ellipse((x-4, y-4, x+4, y+4), fill=color, outline="#182932", width=1)
        u, v = observed[name]
        draw.line([(u-2, v), (u+2, v)], fill="white")
        draw.line([(u, v-2), (u, v+2)], fill="white")
        if name in joints and name.endswith(("knee", "ankle")):
            side, joint = name.split("_")
            opposite = ("right" if side == "left" else "left") + "_" + joint
            other_x = projected.get(opposite, (image.width / 2,))[0]
            label = f"{side[0].upper()} {joint}"
            offset = -draw.textlength(label) - 7 if x < other_x else 7
            draw.text((x+offset, y-5), label, fill="white",
                      stroke_width=2, stroke_fill="#182932")
    image.save(destination)


def verify_case(case_dir, output_dir):
    """Compare the Python projection with Blender references and triangulate clean inputs."""
    case_dir, output_dir = Path(case_dir).resolve(), Path(output_dir)
    inputs = load_cameras(case_dir)
    side_item = read_json(case_dir / "reference" / "eval_camera.json")
    side = decode_camera(case_dir, side_item, "reference")
    if side.id in {cam.id for cam in inputs}:
        raise ValueError("The evaluation camera ID must differ from the input IDs")
    targets = read_json(case_dir / "reference" / "points.json")
    joints, corners = targets["joints_m"], targets["chair_points_m"]
    if not joints or not corners or joints.keys() & corners.keys():
        raise ValueError("Expected named joints and disjoint chair reference points")
    world = {name: finite_array(point, (3,), name) for name, point in (joints | corners).items()}
    pixels = targets["pixels"]
    if set(pixels) != {cam.id for cam in [*inputs, side]}:
        raise ValueError("Reference projections must match the four cameras")
    projections, observations, max_pixels = {}, {}, {}
    for cam in [*inputs, side]:
        if set(pixels[cam.id]) != world.keys():
            raise ValueError(f"Missing or unexpected reference points for {cam.id}")
        observed = {name: finite_array(point, (2,), f"{cam.id}/{name}")
                    for name, point in pixels[cam.id].items()}
        projected = {}
        for name, point in world.items():
            xy, depth = cam.project(point)
            if depth <= 0 or not (0 <= xy[0] < cam.width and 0 <= xy[1] < cam.height):
                raise ValueError(f"{name} is not inside {cam.id}'s forward image frustum")
            projected[name] = xy
        max_error = max(float(np.linalg.norm(projected[name] - observed[name])) for name in world)
        if max_error >= 1.0:
            raise ValueError(f"{cam.id}: maximum projection error {max_error:.4f} px exceeds tolerance")
        projections[cam.id], observations[cam.id], max_pixels[cam.id] = projected, observed, max_error

    recovered = {}
    for name in joints:
        observed = {cam.id: observations[cam.id][name] for cam in inputs}
        result = reconstruct_joint(inputs, observed)
        if result["status"] != "observed" or len(result["support"]) != len(inputs):
            raise ValueError(f"Clean observations failed to triangulate for {name}")
        result["error_mm"] = 1000 * float(np.linalg.norm(result["point_m"] - world[name]))
        recovered[name] = result
    max_mm = max(result["error_mm"] for result in recovered.values())
    if max_mm >= 0.05:
        raise ValueError(f"Maximum joint error {max_mm:.4f} mm exceeds tolerance")

    output_dir.mkdir(parents=True, exist_ok=True)
    for cam, directory in [*((cam, "images") for cam in inputs), (side, "reference")]:
        draw_overlay(case_dir / directory / f"{cam.id}.png", output_dir / f"overlay_{cam.id}.png",
                     projections[cam.id], observations[cam.id], joints, corners)
    metrics = {
        "observation_source": "exact_blender_projection",
        "input_camera_ids": [cam.id for cam in inputs],
        "evaluation_camera_id": side.id,
        "joint_count": len(joints),
        "chair_point_count": len(corners),
        "maximum_projection_error_px": max(max_pixels.values()),
        "maximum_projection_error_by_view_px": max_pixels,
        "maximum_joint_error_mm": max_mm,
        "mean_joint_error_mm": sum(result["error_mm"] for result in recovered.values()) / len(recovered),
    }
    write_json(output_dir / "joints.json", recovered)
    write_json(output_dir / "metrics.json", metrics)
    return metrics


