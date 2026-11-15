"""Detect 2D body landmarks in the three calibrated input images."""

from math import isfinite
from pathlib import Path

import numpy as np
from PIL import Image

from .case import load_cameras


# MediaPipe Pose Landmarker indexes, with left/right from the person's perspective.
LANDMARK_INDICES = {
    "left_shoulder": 11,
    "right_shoulder": 12,
    "left_elbow": 13,
    "right_elbow": 14,
    "left_wrist": 15,
    "right_wrist": 16,
    "left_hip": 23,
    "right_hip": 24,
    "left_knee": 25,
    "right_knee": 26,
    "left_ankle": 27,
    "right_ankle": 28,
}
JOINT_NAMES = tuple(LANDMARK_INDICES)


def finite_float(value):
    if value is None:
        return None
    value = float(value)
    return value if isfinite(value) else None


def observation(landmark, camera, min_visibility):
    if landmark is None:
        return {"pixel": None, "visibility": None, "presence": None, "valid": False}

    x = finite_float(landmark.x)
    y = finite_float(landmark.y)
    visibility = finite_float(landmark.visibility)
    presence = finite_float(landmark.presence)
    pixel = None if x is None or y is None else [x * camera.width, y * camera.height]
    valid = (
        pixel is not None
        and 0 <= x < 1
        and 0 <= y < 1
        and visibility is not None
        and visibility >= min_visibility
    )
    return {"pixel": pixel, "visibility": visibility, "presence": presence, "valid": valid}


def detect_case(case_dir, model_path, min_visibility=0.5, *, landmark_indices=LANDMARK_INDICES):
    """Return image-space observations using only the calibrated input views."""
    if not 0 <= min_visibility <= 1:
        raise ValueError("Minimum visibility must be between 0 and 1")

    case_dir = Path(case_dir)
    model_path = Path(model_path).resolve()
    if not model_path.is_file():
        raise FileNotFoundError(f"MediaPipe task model not found: {model_path}")
    cameras = load_cameras(case_dir)

    import mediapipe as mp

    vision = mp.tasks.vision
    options = vision.PoseLandmarkerOptions(
        base_options=mp.tasks.BaseOptions(model_asset_path=str(model_path)),
        running_mode=vision.RunningMode.IMAGE,
        num_poses=1,
    )
    views = {}
    with vision.PoseLandmarker.create_from_options(options) as detector:
        for camera in cameras:
            image_path = case_dir / "images" / f"{camera.id}.png"
            with Image.open(image_path) as image:
                rgb = np.array(image.convert("RGB"))
            frame = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
            poses = detector.detect(frame).pose_landmarks
            landmarks = poses[0] if poses else None
            if landmarks is not None and len(landmarks) != 33:
                raise ValueError(f"Expected 33 pose landmarks for {camera.id}")
            views[camera.id] = {
                name: observation(
                    landmarks[index] if landmarks is not None else None, camera, min_visibility
                )
                for name, index in landmark_indices.items()
            }

    return {"model": model_path.name, "min_visibility": float(min_visibility), "views": views}
