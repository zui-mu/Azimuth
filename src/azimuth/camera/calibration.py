"""Camera calibration validation, loading, features and registration adapters."""

from __future__ import annotations

import json
import os
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from azimuth.camera.model import CameraModel
from azimuth.core.coordinates import FURNITURE, WORLD, validate_frame
from azimuth.core.transforms import RigidTransform


def _finite_array(value, shape, name):
    array = np.asarray(value, dtype=float)
    if array.shape != shape or not np.isfinite(array).all():
        raise ValueError(f"Invalid camera {name}")
    return array


def validate_calibration_record(record, *, strict=False, allow_skew=True, allow_distortion=False,
                                rotation_atol=None):
    """Validate a camera record; strict mode is explicit, legacy mode preserves expanded behavior."""
    if not isinstance(record, dict):
        raise ValueError("Each camera must be an object")
    required = ("id", "image", "width", "height", "K", "R", "t")
    if strict:
        required = required + ("distortion",)
    if not all(key in record for key in required):
        raise ValueError("Camera calibration fields are missing")
    if not isinstance(record["id"], str) or not record["id"] or not isinstance(record["image"], str) or not record["image"]:
        raise ValueError("Invalid camera id or image name")
    if strict:
        image = record["image"]
        if "\\" in image or Path(image).is_absolute() or ".." in Path(image).parts:
            raise ValueError("Invalid camera image path")
    width, height = record["width"], record["height"]
    if type(width) is not int or type(height) is not int or width < 1 or height < 1:
        raise ValueError("Invalid camera dimensions")
    k = _finite_array(record["K"], (3, 3), "K")
    rotation = _finite_array(record["R"], (3, 3), "R")
    _finite_array(record["t"], (3,), "t")
    if min(k[0, 0], k[1, 1]) <= 0 or not np.allclose(k[2], (0.0, 0.0, 1.0)) or abs(k[1, 0]) > 1e-8:
        raise ValueError("Invalid pinhole intrinsics")
    if not strict and not allow_skew:
        if abs(k[0, 1]) > 1e-6:
            raise ValueError("Invalid pinhole intrinsics")
    if strict and not allow_skew and abs(k[0, 1]) > 1e-6:
        raise ValueError("Invalid pinhole intrinsics: skew not representable by this camera feature")
    tolerance = rotation_atol if rotation_atol is not None else (1e-6 if strict else 1e-5)
    if not np.allclose(rotation @ rotation.T, np.eye(3), atol=tolerance, rtol=0.0) or not np.isclose(
            np.linalg.det(rotation), 1.0, atol=tolerance, rtol=0.0):
        raise ValueError("Invalid proper camera rotation")
    if "distortion" in record:
        distortion = _finite_array(record["distortion"], (5,), "distortion")
        if strict and np.any(distortion != 0.0) and not allow_distortion:
            raise ValueError("Pinhole camera model does not support nonzero lens distortion")
    elif strict:
        raise ValueError("Camera calibration fields are missing")
    if "input_frame" in record:
        validate_frame(record["input_frame"])
    return record


def validate_camera_input_frame(record, *, required_frame=None):
    frame = record.get("input_frame", FURNITURE) if isinstance(record, dict) else FURNITURE
    validate_frame(frame)
    if required_frame is not None and frame != required_frame:
        raise ValueError(f"Camera input_frame={frame!r} is incompatible with required frame {required_frame!r}")
    return frame


def require_furniture_camera_frame(record):
    return validate_camera_input_frame(record, required_frame=FURNITURE)


def _is_link(path):
    path = Path(path)
    if path.is_symlink():
        return True
    isjunction = getattr(os.path, "isjunction", None)
    if isjunction is not None:
        try:
            return bool(isjunction(path))
        except OSError:
            return False
    return False


def validate_calibrated_image(folder, record, *, image_directory=None):
    folder = Path(folder).resolve()
    image = record.get("image")
    if not isinstance(image, str) or not image or "\\" in image:
        raise ValueError("Invalid camera image path")
    relative = Path(image)
    if relative.is_absolute() or ".." in relative.parts:
        raise ValueError("Camera image path must stay inside input directory")
    if image_directory is not None and relative.parts != (image_directory, f"{record.get('id')}.png"):
        raise ValueError(f"Expected {image_directory}/<camera-id>.png")
    path = (folder / relative).resolve()
    if not path.is_relative_to(folder):
        raise ValueError("Camera image path escapes input directory")
    current = folder
    for part in relative.parts:
        current = current / part
        if _is_link(current):
            raise ValueError(f"Camera image path contains symlink or junction: {image}")
    if not path.is_file():
        raise ValueError(f"Camera image file missing: {image}")
    with Image.open(path) as picture:
        picture.load()
        if picture.format != "PNG":
            raise ValueError(f"Camera image must be PNG: {image}")
        if picture.size != (record["width"], record["height"]):
            raise ValueError(f"Camera image dimensions differ from calibration: {image}")
    return path


def load_camera_records(folder, *, camera_ids=None, sort_by_id=False, require_count=None,
                        strict=True, check_images=None, legacy_errors=False,
                        expected_image_directory=None):
    folder = Path(folder)
    try:
        raw = json.loads((folder / "cameras.json").read_text(encoding="utf-8"))
    except FileNotFoundError as exc:
        raise ValueError(f"Missing cameras.json in {folder}") from exc
    except Exception as exc:
        raise ValueError(f"Invalid cameras.json: {exc}") from exc
    if not isinstance(raw, list) or not all(isinstance(item, dict) for item in raw):
        raise ValueError("Camera records must be a list of objects")
    if legacy_errors and len(raw) != 3:
        raise ValueError("Expected exactly three different calibrated views")
    if not raw:
        raise ValueError("Camera records must not be empty")
    ids = []
    for item in raw:
        if not strict and not all(key in item for key in ("id", "image", "width", "height", "K", "R", "t")):
            raise ValueError("Camera calibration fields are missing")
        if not isinstance(item.get("id"), str) or not item.get("id"):
            raise ValueError("Invalid camera id or image name")
        ids.append(item["id"])
    if len(set(ids)) != len(ids):
        if legacy_errors:
            raise ValueError("Expected exactly three different calibrated views")
        raise ValueError("Camera IDs must be unique")
    if strict and "distortion" not in raw[0]:
        raise ValueError("Camera calibration fields are missing")
    if camera_ids is not None:
        if isinstance(camera_ids, str):
            raise ValueError("Explicit camera order must be a sequence of unique camera IDs")
        try:
            order = list(camera_ids)
        except TypeError as exc:
            raise ValueError("Explicit camera order must be a sequence of unique camera IDs") from exc
        if len(order) != len(raw) or len(set(order)) != len(order) or set(order) != set(ids):
            raise ValueError("Explicit camera order must list every camera ID exactly once")
        by_id = {item["id"]: item for item in raw}
        records = [by_id[cid] for cid in order]
    elif sort_by_id:
        records = sorted(raw, key=lambda item: item["id"])
    else:
        records = list(raw)
    if require_count is not None and len(records) != require_count:
        if legacy_errors:
            raise ValueError("Expected exactly three different calibrated views")
        raise ValueError(f"Expected {require_count} calibrated cameras, got {len(records)}")
    if not legacy_errors and require_count is not None and len({r["id"] for r in records}) != require_count:
        raise ValueError(f"Expected exactly {require_count} different calibrated cameras")
    check_images = strict if check_images is None else check_images
    seen_images = set()
    for record in records:
        validate_calibration_record(record, strict=strict)
        if check_images:
            image_path = validate_calibrated_image(folder, record, image_directory=expected_image_directory)
            if image_path in seen_images:
                raise ValueError(f"Duplicate camera image binding: {record.get('image')}")
            seen_images.add(image_path)
    return records


def normalized_camera_feature(record, *, strict=False):
    """Build the frozen 16-channel normalized feature; strict rejects unrepresentable parameters."""
    if strict:
        validate_calibration_record(record, strict=True, allow_skew=False, allow_distortion=False)
    require_furniture_camera_frame(record)
    k = np.asarray(record["K"])
    w, h = record["width"], record["height"]
    return torch.tensor(np.r_[np.asarray(record["R"]).flatten(), record["t"],
                              k[0, 0] / w, k[1, 1] / h, k[0, 2] / w, k[1, 2] / h],
                        dtype=torch.float32)


def crop_camera_feature(record, bounds):
    from azimuth.camera.crop import crop_intrinsics
    left, top, right, bottom = bounds
    k = crop_intrinsics(record["K"], bounds)
    return normalized_camera_feature(dict(record, K=k, width=right - left, height=bottom - top), strict=False)


def camera_from_record(record, *, strict=True, rotation_atol=1e-6):
    if strict:
        validate_calibration_record(record, strict=True, allow_skew=True, allow_distortion=False,
                                    rotation_atol=rotation_atol)
    input_frame = validate_camera_input_frame(record)
    model = CameraModel(
        record["id"], record["width"], record["height"], record["K"], record["R"], record["t"],
        distortion=record.get("distortion"), image=record.get("image"), input_frame=input_frame,
        rotation_atol=rotation_atol,
    )
    return model


def register_camera(camera, world_from_furniture, *, rotation_atol=1e-6):
    if not isinstance(camera, CameraModel):
        raise ValueError("camera must be a CameraModel")
    if not isinstance(world_from_furniture, RigidTransform):
        raise ValueError("world_from_furniture must be a RigidTransform")
    if camera.input_frame == FURNITURE:
        raise ValueError("Camera is already in furniture frame; refusing double registration")
    if camera.input_frame != WORLD:
        raise ValueError("Camera must be expressed in world frame before furniture registration")
    if world_from_furniture.from_frame not in (None, FURNITURE) or world_from_furniture.to_frame not in (None, WORLD):
        raise ValueError("Expected world_from_furniture registration")
    rotation = camera.R @ world_from_furniture.rotation
    translation = camera.R @ world_from_furniture.translation + camera.t
    return CameraModel(
        camera.camera_id, camera.width, camera.height, camera.K, rotation, translation,
        distortion=camera.distortion, image=camera.image, input_frame=FURNITURE,
        rotation_atol=rotation_atol,
    )


def look_at_camera(camera_id, position, aim, width=1280, height=720, focal_length=950, *,
                   up=(0.0, 0.0, 1.0), input_frame=FURNITURE, image=None,
                   position_aim_tolerance=1e-12, parallel_tolerance=1e-8):
    validate_frame(input_frame)
    if type(width) is not int or type(height) is not int or width < 1 or height < 1:
        raise ValueError("Invalid camera dimensions")
    try:
        focal = float(focal_length)
    except (TypeError, ValueError) as exc:
        raise ValueError("focal_length must be finite positive") from exc
    if not np.isfinite(focal) or focal <= 0.0:
        raise ValueError("focal_length must be finite positive")
    position = np.asarray(position, dtype=float)
    aim = np.asarray(aim, dtype=float)
    up_array = np.asarray(up, dtype=float)
    if position.shape != (3,) or aim.shape != (3,) or up_array.shape != (3,):
        raise ValueError("position, aim and up must have shape (3,)")
    if not (np.isfinite(position).all() and np.isfinite(aim).all() and np.isfinite(up_array).all()):
        raise ValueError("position, aim and up must be finite")
    forward = aim - position
    forward_norm = np.linalg.norm(forward)
    if forward_norm <= position_aim_tolerance:
        raise ValueError("Camera position and aim point must be distinct")
    forward = forward / forward_norm
    up_norm = np.linalg.norm(up_array)
    if up_norm <= 1e-12:
        raise ValueError("up vector must be nonzero")
    up_unit = up_array / up_norm
    right = np.cross(forward, up_unit)
    if np.linalg.norm(right) <= parallel_tolerance:
        chosen = None
        for candidate in (np.array([0.0, 1.0, 0.0]), np.array([1.0, 0.0, 0.0]), np.array([0.0, 0.0, 1.0])):
            trial = np.cross(forward, candidate)
            if np.linalg.norm(trial) > parallel_tolerance:
                chosen = trial
                break
        if chosen is None:
            raise ValueError("Unable to construct nondegenerate camera basis")
        right = chosen
    right = right / np.linalg.norm(right)
    down = np.cross(forward, right)
    down = down / np.linalg.norm(down)
    rotation = np.stack((right, down, forward), axis=0)
    intrinsics = np.array([[focal, 0.0, width / 2.0], [0.0, focal, height / 2.0], [0.0, 0.0, 1.0]])
    translation = -rotation @ position
    return CameraModel(camera_id, width, height, intrinsics, rotation, translation,
                       distortion=np.zeros(5), image=image, input_frame=input_frame)


__all__ = [
    "validate_calibration_record", "validate_calibrated_image", "load_camera_records",
    "normalized_camera_feature", "crop_camera_feature", "camera_from_record",
    "register_camera", "look_at_camera", "validate_camera_input_frame",
    "require_furniture_camera_frame",
]
